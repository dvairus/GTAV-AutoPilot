// AutoPilotMod.cs — GTA V AutoPilot state broadcaster
// Requires ScriptHookVDotNet v3 (SHVDN3)
// Broadcasts 76-float state vector over UDP localhost:9877 at 10 TPS

using System;
using System.Net;
using System.Net.Sockets;
using System.Text;
using GTA;
using GTA.Math;
using GTA.Native;

namespace AutoPilot
{
    public class AutoPilotMod : Script
    {
        // --- Config ---
        private const int    UDP_PORT         = 9877;
        private const int    CMD_PORT         = 9878;
        private const int    COORD_PORT       = 9879;
        private const int    TICK_MS          = 100;   // 10 TPS
        private const int    N_WAYPOINTS      = 4;
        private const int    K_ENTITIES       = 3;     // vehicles + peds
        private const int    K_OBJECTS        = 3;     // static props
        private const float  WAYPOINT_SPACING = 5.0f;

        // Packet layout (29 floats = 116 bytes, prefixed by 4-byte magic):
        //   [0]     speed (m/s, signed — negative when reversing)
        //   [1]     steering_angle (degrees)
        //   [2]     yaw_rate (deg/s)
        //   [3]     road_center_offset (m)
        //   [4]     lane_heading_error (radians, derived from wp0→wp1 segment)
        //   [5..12] road_waypoints: 4 × (lateral_m, forward_m)
        //   [13..18] vehicle/ped entities: 3 × (lat_m, lon_m), sorted by distance
        //   [19..24] prop/object entities: 3 × (lat_m, lon_m), ahead only, sorted by distance
        //   [25]    collision (1.0 if HasCollidedWithAnything this tick, else 0.0)
        //   [26]    action_steering  (-1..1)
        //   [27]    action_throttle  (0..1)
        //   [28]    action_brake     (0..1)
        //   [29]    off_road (1.0 if vehicle position is not on a road, else 0.0) — reward only, not a model input
        private const uint   MAGIC            = 0x47544150;  // "GTAP"
        private const int    N_FLOATS         = 30;

        // --- Spawn points for episode resets (safe road positions in Los Santos) ---
        private static readonly Vector3[] SpawnPoints = new[]
        {
            new Vector3(-800f,  -1200f, 10f),
            new Vector3( 200f,   -900f, 30f),
            new Vector3(-200f,    200f, 66f),
            new Vector3(1200f,  -1500f, 35f),
            new Vector3(-1500f,   100f, 56f),
        };
        private int _spawnIdx = 0;

        // --- State ---
        private UdpClient  _udp;
        private IPEndPoint _endpoint;
        private IPEndPoint _coordEndpoint;
        private UdpClient  _cmdSocket;
        private int        _lastTickMs = 0;

        private float    _prevYaw        = float.NaN;
        private DateTime _prevYawTime    = DateTime.MinValue;
        private bool     _collisionLatch = false;
        private Vehicle  _lastVehicle    = null;

        public AutoPilotMod()
        {
            _udp           = new UdpClient();
            _endpoint      = new IPEndPoint(IPAddress.Loopback, UDP_PORT);
            _coordEndpoint = new IPEndPoint(IPAddress.Loopback, COORD_PORT);

            try
            {
                _cmdSocket = new UdpClient(CMD_PORT);
                _cmdSocket.Client.Blocking = false;
            }
            catch { _cmdSocket = null; }

            Tick     += OnTick;
            Interval  = 20; // run GTA tick every 20 ms, rate-limit internally
        }

        private void OnTick(object sender, EventArgs e)
        {
            Ped player = Game.Player.Character;

            // Keep player alive and locked in vehicle every frame
            Game.Player.IsInvincible = true;
            Game.Player.WantedLevel  = 0;
            Function.Call(Hash.SET_PED_CONFIG_FLAG, player, 32, false);  // no knockoff
            Function.Call(Hash.SET_PED_CONFIG_FLAG, player, 78, false);  // no drag-out

            // If player was ejected, warp back into last vehicle
            if (!player.IsInVehicle())
            {
                if (_lastVehicle != null && _lastVehicle.Exists())
                {
                    player.SetIntoVehicle(_lastVehicle, VehicleSeat.Driver);
                }
                return;
            }

            Vehicle vehicle = player.CurrentVehicle;
            if (vehicle == null) return;
            _lastVehicle = vehicle;

            // Latch collision on every game frame (~60 fps) so brief impacts
            // between 10 TPS broadcast ticks are never missed.
            if (Function.Call<bool>(Hash.HAS_ENTITY_COLLIDED_WITH_ANYTHING, vehicle))
                _collisionLatch = true;

            // Check for incoming Python commands (non-blocking)
            if (_cmdSocket != null)
            {
                try
                {
                    if (_cmdSocket.Available > 0)
                    {
                        IPEndPoint ep = new IPEndPoint(IPAddress.Any, 0);
                        byte[] data = _cmdSocket.Receive(ref ep);
                        string cmd = Encoding.ASCII.GetString(data).Trim();
                        if (cmd == "RESET" || cmd.StartsWith("RESET:")) HandleReset(vehicle, cmd);
                    }
                }
                catch { }
            }

            int now = Environment.TickCount;
            if (now - _lastTickMs < TICK_MS) return;
            _lastTickMs = now;

            float[] state = BuildState(vehicle);
            SendPacket(state);
            SendCoords(vehicle);
        }

        // -----------------------------------------------------------------------
        //  State construction
        // -----------------------------------------------------------------------

        private float[] BuildState(Vehicle vehicle)
        {
            float[] s = new float[N_FLOATS];

            // Ego dynamics
            s[0] = Vector3.Dot(vehicle.Velocity, vehicle.ForwardVector); // signed: negative when reversing
            s[1] = vehicle.SteeringAngle;
            s[2] = ComputeYawRate(vehicle);

            // Road waypoints + derived lane fields
            FillWaypoints(vehicle, s);

            // Nearby entities
            FillEntities(vehicle, s);

            // Collision flag — latched across game frames, cleared after broadcast
            s[25] = _collisionLatch ? 1.0f : 0.0f;
            _collisionLatch = false;

            // Action targets (BC training labels) — raw normalized controller inputs
            s[26] = Game.GetControlValueNormalized(Control.VehicleMoveLeftRight);
            s[27] = Game.GetControlValueNormalized(Control.VehicleAccelerate);
            s[28] = Game.GetControlValueNormalized(Control.VehicleBrake);

            // Off-road flag — reward signal only, not a model input
            Vector3 pos = vehicle.Position;
            s[29] = Function.Call<bool>(Hash.IS_POINT_ON_ROAD, pos.X, pos.Y, pos.Z, 0) ? 0.0f : 1.0f;

            return s;
        }

        private float ComputeYawRate(Vehicle vehicle)
        {
            float    yaw = vehicle.Rotation.Z;
            DateTime now = DateTime.UtcNow;
            float yawRate = 0f;

            if (!float.IsNaN(_prevYaw) && _prevYawTime != DateTime.MinValue)
            {
                float dt = (float)(now - _prevYawTime).TotalSeconds;
                if (dt > 0.001f)
                {
                    float delta = yaw - _prevYaw;
                    if (delta >  180f) delta -= 360f;
                    if (delta < -180f) delta += 360f;
                    yawRate = delta / dt;
                }
            }

            _prevYaw     = yaw;
            _prevYawTime = now;
            return yawRate;
        }

        // Road waypoints: project forward along vehicle heading, snap each point to the
        // nearest road node. Require strictly increasing forward distance so we never
        // oscillate backward or get stuck on intersection cross-nodes.
        private void FillWaypoints(Vehicle vehicle, float[] s)
        {
            Vector3 vpos       = vehicle.Position;
            Vector3 forward    = vehicle.ForwardVector;
            Vector3 searchPos  = vpos;
            float   minFwd     = 0f; // each accepted node must exceed this

            for (int i = 0; i < N_WAYPOINTS; i++)
            {
                Vector3 snapped = Vector3.Zero;
                bool    found   = false;

                float step = WAYPOINT_SPACING;
                for (int attempt = 0; attempt < 10; attempt++)
                {
                    Vector3 projected = searchPos + forward * step;
                    Vector3 candidate;
                    float   _;
                    if (TryGetClosestRoadNode(projected, out candidate, out _))
                    {
                        float candFwd = Vector3.Dot(candidate - vpos, forward);
                        if (candFwd > minFwd + 1.0f) // must be further ahead than last
                        {
                            snapped = candidate;
                            minFwd  = candFwd;
                            found   = true;
                            break;
                        }
                    }
                    step += WAYPOINT_SPACING;
                }

                if (!found)
                {
                    // Fallback: raw projection (no snap)
                    snapped = vpos + forward * (minFwd + WAYPOINT_SPACING);
                    minFwd += WAYPOINT_SPACING;
                }

                searchPos = snapped;

                Vector2 local = WorldToLocal(vehicle, snapped);
                s[5 + i * 2]     = local.X; // lateral  (right positive)
                s[5 + i * 2 + 1] = local.Y; // forward  (ahead positive)

                if (i == 0)
                {
                    s[3] = local.X; // road_center_offset
                }
                if (i == 1)
                {
                    // Heading error = direction of wp0→wp1 segment in vehicle local frame.
                    // More stable than atan2 to a single node — cross-street snaps on wp0
                    // don't cause a heading spike because the segment averages them out.
                    float dLat = s[7] - s[5]; // wp1_lat - wp0_lat
                    float dFwd = s[8] - s[6]; // wp1_fwd - wp0_fwd
                    s[4] = (float)Math.Atan2(dLat, dFwd); // lane_heading_error
                }
            }
        }

        private bool TryGetClosestRoadNode(Vector3 pos, out Vector3 result, out float heading)
        {
            result  = Vector3.Zero;
            heading = 0f;
            try
            {
                var outPos     = new OutputArgument();
                var outHeading = new OutputArgument();
                bool found = Function.Call<bool>(
                    Hash.GET_CLOSEST_VEHICLE_NODE_WITH_HEADING,
                    pos.X, pos.Y, pos.Z,
                    outPos, outHeading,
                    1,     // nodeType (1 = any drivable node)
                    3.0f,
                    0);
                if (found)
                {
                    result  = outPos.GetResult<Vector3>();
                    heading = outHeading.GetResult<float>();
                    return true;
                }
            }
            catch { }
            return false;
        }

        // Nearby vehicles + peds: K nearest, all directions, sorted by distance.
        // Nearby objects / props: K nearest that are ahead of the vehicle, sorted by distance.
        // Each entity is packed as (lat_m, lon_m) — 2 floats. Zero-padded if fewer than K found.
        private void FillEntities(Vehicle vehicle, float[] s)
        {
            Vector3 vpos    = vehicle.Position;
            Vector3 forward = vehicle.ForwardVector;

            // --- Vehicles + peds [13..18] ---
            var vehList = new System.Collections.Generic.List<(float dist, Entity e)>();
            foreach (Vehicle v in World.GetNearbyVehicles(vpos, 80f))
                if (v != vehicle)
                    vehList.Add((vpos.DistanceTo(v.Position), v));
            foreach (Ped p in World.GetNearbyPeds(vpos, 80f))
                if (p != Game.Player.Character)
                    vehList.Add((vpos.DistanceTo(p.Position), p));
            vehList.Sort((a, b) => a.dist.CompareTo(b.dist));

            for (int i = 0; i < K_ENTITIES; i++)
            {
                if (i < vehList.Count)
                {
                    Vector2 rel     = WorldToLocal(vehicle, vehList[i].e.Position);
                    s[13 + i * 2]   = rel.X; // lat
                    s[13 + i * 2 + 1] = rel.Y; // lon
                }
                // else: zero-padded (float[] initialised to 0)
            }

            // --- Props / objects [19..24] — ahead only ---
            var objList = new System.Collections.Generic.List<(float dist, Prop obj)>();
            foreach (Prop obj in World.GetNearbyProps(vpos, 80f))
            {
                Vector3 diff = obj.Position - vpos;
                if (Vector3.Dot(diff, forward) > 0f)
                    objList.Add((diff.Length(), obj));
            }
            objList.Sort((a, b) => a.dist.CompareTo(b.dist));

            for (int i = 0; i < K_OBJECTS; i++)
            {
                if (i < objList.Count)
                {
                    Vector2 rel       = WorldToLocal(vehicle, objList[i].obj.Position);
                    s[19 + i * 2]     = rel.X; // lat
                    s[19 + i * 2 + 1] = rel.Y; // lon
                }
            }
        }

        // Teleport vehicle to next spawn point and reset its state.
        // cmd is "RESET", "RESET:x,y,z", or "RESET:x,y,z:h"
        private void HandleReset(Vehicle vehicle, string cmd)
        {
            Vector3 spawn;
            float?  explicitHeading = null;

            string coordPart = cmd.Length > 6 ? cmd.Substring(6) : "";  // after "RESET:"
            // Try splitting on ':' to separate coords from heading
            string[] sections = coordPart.Split(':');
            string[] parts = sections[0].Split(',');

            if (parts.Length == 3 &&
                float.TryParse(parts[0], System.Globalization.NumberStyles.Float,
                               System.Globalization.CultureInfo.InvariantCulture, out float px) &&
                float.TryParse(parts[1], System.Globalization.NumberStyles.Float,
                               System.Globalization.CultureInfo.InvariantCulture, out float py) &&
                float.TryParse(parts[2], System.Globalization.NumberStyles.Float,
                               System.Globalization.CultureInfo.InvariantCulture, out float pz))
            {
                spawn = new Vector3(px, py, pz);
                if (sections.Length > 1 &&
                    float.TryParse(sections[1], System.Globalization.NumberStyles.Float,
                                   System.Globalization.CultureInfo.InvariantCulture, out float h))
                    explicitHeading = h;
            }
            else
            {
                spawn = SpawnPoints[_spawnIdx % SpawnPoints.Length];
                _spawnIdx++;
            }

            vehicle.Repair();
            vehicle.Position              = spawn;
            vehicle.Velocity              = Vector3.Zero;
            vehicle.LocalRotationVelocity = Vector3.Zero;
            _collisionLatch               = false;

            if (explicitHeading.HasValue)
            {
                vehicle.Heading = explicitHeading.Value;
            }
            else
            {
                Vector3 roadNode;
                float   roadHeading;
                if (TryGetClosestRoadNode(spawn, out roadNode, out roadHeading))
                    vehicle.Heading = roadHeading;
            }
        }

        // Transform world-space position to vehicle local frame.
        // Returns (lateral, longitudinal). Right = +lateral, Ahead = +longitudinal.
        private Vector2 WorldToLocal(Vehicle vehicle, Vector3 worldPos)
        {
            Vector3 diff = worldPos - vehicle.Position;
            float lat = Vector3.Dot(diff, vehicle.RightVector);
            float lon = Vector3.Dot(diff, vehicle.ForwardVector);
            return new Vector2(lat, lon);
        }

        // -----------------------------------------------------------------------
        //  UDP send
        // -----------------------------------------------------------------------

        // Coord packet: 4-byte magic + 4 floats (X, Y, Z, heading) = 20 bytes
        private void SendCoords(Vehicle vehicle)
        {
            byte[] buf = new byte[20];
            buf[0] = (byte)((MAGIC >> 24) & 0xFF);
            buf[1] = (byte)((MAGIC >> 16) & 0xFF);
            buf[2] = (byte)((MAGIC >>  8) & 0xFF);
            buf[3] = (byte)( MAGIC        & 0xFF);
            Buffer.BlockCopy(BitConverter.GetBytes(vehicle.Position.X), 0, buf,  4, 4);
            Buffer.BlockCopy(BitConverter.GetBytes(vehicle.Position.Y), 0, buf,  8, 4);
            Buffer.BlockCopy(BitConverter.GetBytes(vehicle.Position.Z), 0, buf, 12, 4);
            Buffer.BlockCopy(BitConverter.GetBytes(vehicle.Heading),    0, buf, 16, 4);
            try { _udp.Send(buf, buf.Length, _coordEndpoint); }
            catch { }
        }

        private void SendPacket(float[] state)
        {
            byte[] buf = new byte[4 + N_FLOATS * 4];
            buf[0] = (byte)((MAGIC >> 24) & 0xFF);
            buf[1] = (byte)((MAGIC >> 16) & 0xFF);
            buf[2] = (byte)((MAGIC >>  8) & 0xFF);
            buf[3] = (byte)( MAGIC        & 0xFF);
            Buffer.BlockCopy(state, 0, buf, 4, N_FLOATS * 4);
            try { _udp.Send(buf, buf.Length, _endpoint); }
            catch { }
        }
    }
}
