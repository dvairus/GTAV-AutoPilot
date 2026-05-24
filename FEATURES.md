# GTA AutoPilot — Feature List (v2)

---

## State Vector — 26 floats

### Ego dynamics
- `speed` — signed forward speed (m/s, negative when reversing)
- `steering_angle`
- `yaw_rate`

### Road geometry
- `road_center_offset` — lateral offset to road centerline (m)
- `lane_heading_error` — heading error relative to lane direction (rad), computed from wp0→wp1 segment

### Road waypoints (N=4)
- `wp0_lat`, `wp0_fwd`
- `wp1_lat`, `wp1_fwd`
- `wp2_lat`, `wp2_fwd`
- `wp3_lat`, `wp3_fwd`

### Nearby vehicles + peds (K=3, sorted by distance, zero-padded)
- `veh0_lat`, `veh0_lon`
- `veh1_lat`, `veh1_lon`
- `veh2_lat`, `veh2_lon`

### Nearby objects / props (K=3, ahead only, sorted by distance, zero-padded)
- `obj0_lat`, `obj0_lon`
- `obj1_lat`, `obj1_lon`
- `obj2_lat`, `obj2_lon`

### Safety
- `collision` — 1.0 if vehicle collided this tick, else 0.0

---

## Actions — 3 floats
- `action_steering` — [-1, 1]
- `action_throttle` — [0, 1]
- `action_brake`    — [0, 1]

---

## Packet layout (mod → Python, 30 floats = 124 bytes including 4-byte magic)

| Index | Field |
|-------|-------|
| 0 | speed |
| 1 | steering_angle |
| 2 | yaw_rate |
| 3 | road_center_offset |
| 4 | lane_heading_error |
| 5–12 | wp0–wp3 (lat, fwd each) |
| 13–18 | veh0–veh2 (lat, lon each) |
| 19–24 | obj0–obj2 (lat, lon each) |
| 25 | collision |
| 26 | action_steering |
| 27 | action_throttle |
| 28 | action_brake |
| 29 | off_road (reward signal only — not a model input) |

State features = indices 0–25 (26 floats). Actions = indices 26–28.
