#!/usr/bin/env python3
"""
reward_viewer.py — Live display of every value that feeds into the reward function.

Listens on UDP 127.0.0.1:9877 (same port as the mod state stream).
Shows raw packet values for speed, road_center_offset, lane_heading_error,
and collision — plus the derived reward terms computed the same way
GTALiveEnv does — so you can verify the mod is sending sane data before
or during a training run.

Usage:
    python capture/reward_viewer.py
"""

import math
import socket
import struct
import sys
import time
import os

UDP_PORT    = 9877
MAGIC       = 0x47544150  # "GTAP"
N_FLOATS    = 30
PACKET_SIZE = 4 + N_FLOATS * 4  # 124 bytes

# Packet indices (mirrors FEATURES.md v2)
IDX_SPEED         = 0
IDX_STEERING      = 1
IDX_ROAD_OFFSET   = 3
IDX_LANE_HEADING  = 4
IDX_VEH0_LAT      = 13
IDX_VEH0_LON      = 14
IDX_OBJ0_LAT      = 19
IDX_OBJ0_LON      = 20
IDX_COLLISION     = 25
IDX_ACT_THROTTLE  = 27
IDX_ACT_BRAKE     = 28
IDX_OFF_ROAD      = 29

TARGET_SPEED            = 6.7   # 15 mph in m/s
MIN_SPEED               = 2.0   # m/s
PROXIMITY_LAT_THRESHOLD = 1.5   # m
VEHICLE_HALF_LENGTH     = 4.0   # m — center-to-center to bumper-to-bumper offset
PROXIMITY_WEIGHT        = 10.0


def parse(data: bytes):
    if len(data) != PACKET_SIZE:
        return None
    if struct.unpack_from(">I", data, 0)[0] != MAGIC:
        return None
    return struct.unpack_from(f"{N_FLOATS}f", data, 4)


def bar(value: float, lo: float, hi: float, width: int = 20, center: bool = False) -> str:
    """ASCII progress bar. center=True draws from the midpoint."""
    clamped = max(lo, min(hi, value))
    if center:
        mid = width // 2
        frac = (clamped - lo) / (hi - lo)
        pos = int(frac * width)
        bar_chars = [" "] * width
        if pos >= mid:
            for i in range(mid, pos):
                bar_chars[i] = "█"
        else:
            for i in range(pos, mid):
                bar_chars[i] = "█"
        bar_chars[mid] = "|"
        return "[" + "".join(bar_chars) + "]"
    else:
        frac = (clamped - lo) / (hi - lo)
        filled = int(frac * width)
        return "[" + "█" * filled + "░" * (width - filled) + "]"


BRAKING_HORIZON = 15.0  # m bumper-to-bumper at which full speed is still rewarded


def compute_reward_terms(speed, road_offset, lane_heading, collision_severity,
                         veh0_lat, veh0_lon, obj0_lat, obj0_lon,
                         off_road, prev_steer, steer, throttle, brake):
    steer_jerk = steer - prev_steer

    # Closest entity ahead in lateral path
    closest_lon = None
    for lon, lat in [(veh0_lon, veh0_lat), (obj0_lon, obj0_lat)]:
        if lon > 0 and abs(lat) < PROXIMITY_LAT_THRESHOLD:
            if closest_lon is None or lon < closest_lon:
                closest_lon = lon
    entity_ahead = closest_lon is not None

    # Adaptive speed cap
    if entity_ahead:
        effective_lon   = max(closest_lon - VEHICLE_HALF_LENGTH, 0.5)
        adaptive_target = TARGET_SPEED * min(effective_lon / BRAKING_HORIZON, 1.0)
    else:
        effective_lon   = None
        adaptive_target = TARGET_SPEED

    capped_progress = min(speed, adaptive_target) * math.cos(lane_heading)

    offset_w  = 0.5 * (0.6 if entity_ahead else 1.0)
    heading_w = 0.3 * (0.6 if entity_ahead else 1.0)

    r_progress  =  1.0 * capped_progress
    r_min_speed = -0.5 * (MIN_SPEED - speed) if speed < MIN_SPEED else 0.0
    r_offset    = -offset_w  * math.tanh(abs(road_offset) / 2.0)
    r_heading   = -heading_w * abs(lane_heading)
    r_proximity = -PROXIMITY_WEIGHT / effective_lon if entity_ahead else 0.0
    r_collision = -5.0 * collision_severity if collision_severity > 0.3 else 0.0
    r_off_road  = -2.0 if off_road else 0.0
    r_jerk      = -0.1 * abs(steer_jerk)
    r_pedals    = -0.5 * min(throttle, brake)
    total       = r_progress + r_min_speed + r_offset + r_heading + r_proximity + r_collision + r_off_road + r_jerk + r_pedals
    terminate   = collision_severity > 0.7

    return dict(
        capped_progress=capped_progress,
        adaptive_target=adaptive_target,
        steer_jerk=steer_jerk,
        entity_ahead=entity_ahead,
        closest_lon=closest_lon,
        r_progress=r_progress,
        r_min_speed=r_min_speed,
        r_offset=r_offset,
        r_heading=r_heading,
        r_proximity=r_proximity,
        r_collision=r_collision,
        r_off_road=r_off_road,
        r_jerk=r_jerk,
        r_pedals=r_pedals,
        total=total,
        terminate=terminate,
    )


def clear():
    os.system("cls" if os.name == "nt" else "clear")


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", UDP_PORT))
    sock.settimeout(1.0)

    print("Reward viewer — waiting for mod packets on port 9877 ...")
    print("(get in a vehicle in GTA V, then drive around)\n")
    print("Press Ctrl+C to quit.\n")

    prev_steer  = 0.0
    pkt_count   = 0
    last_update = time.time()

    while True:
        try:
            data, _ = sock.recvfrom(2048)
        except socket.timeout:
            print("\r  [no packets — is GTA V running with the mod?]", end="", flush=True)
            continue
        except KeyboardInterrupt:
            break

        floats = parse(data)
        if floats is None:
            continue

        pkt_count += 1
        now = time.time()
        hz  = 1.0 / max(now - last_update, 1e-6)
        last_update = now

        speed        = floats[IDX_SPEED]
        steering     = floats[IDX_STEERING]
        road_offset  = floats[IDX_ROAD_OFFSET]
        lane_heading = floats[IDX_LANE_HEADING]
        veh0_lat  = floats[IDX_VEH0_LAT]
        veh0_lon  = floats[IDX_VEH0_LON]
        obj0_lat  = floats[IDX_OBJ0_LAT]
        obj0_lon  = floats[IDX_OBJ0_LON]
        collision = floats[IDX_COLLISION]
        throttle  = floats[IDX_ACT_THROTTLE]
        brake     = floats[IDX_ACT_BRAKE]
        off_road  = floats[IDX_OFF_ROAD] > 0.5

        t = compute_reward_terms(speed, road_offset, lane_heading, collision,
                                 veh0_lat, veh0_lon, obj0_lat, obj0_lon,
                                 off_road, prev_steer, steering, throttle, brake)
        prev_steer = steering

        # ── render ───────────────────────────────────────────────────────────
        clear()
        print("━" * 62)
        print(f"  GTA AutoPilot — Reward Viewer          pkt #{pkt_count:>6}  {hz:4.1f} Hz")
        print("━" * 62)

        print("\n  ── RAW STATE ─────────────────────────────────────────────")
        print(f"  speed          {speed:8.2f} m/s  {bar(speed, -5, 20)}  (cap={TARGET_SPEED:.1f})")
        print(f"  steering_angle {steering:+8.3f}     {bar(steering, -1, 1, center=True)}")
        print(f"  road_offset    {road_offset:+8.3f} m   {bar(road_offset, -5, 5, center=True)}")
        print(f"  lane_heading   {lane_heading:+8.3f} rad {bar(lane_heading, -math.pi, math.pi, center=True)}")
        print(f"  veh0_lat       {veh0_lat:+8.2f} m   {bar(veh0_lat, -20, 20, center=True)}")
        print(f"  veh0_lon       {veh0_lon:8.2f} m   {bar(veh0_lon, 0, 80)}")
        print(f"  obj0_lat       {obj0_lat:+8.2f} m   {bar(obj0_lat, -20, 20, center=True)}")
        print(f"  obj0_lon       {obj0_lon:8.2f} m   {bar(obj0_lon, 0, 80)}")
        print(f"  collision      {collision:8.3f}     {'  *** COLLISION ***' if collision > 0 else ''}")
        print(f"  off_road       {'YES  ***' if off_road else 'no      ':8}")

        print("\n  ── DERIVED ───────────────────────────────────────────────")
        print(f"  capped_progress {t['capped_progress']:+7.3f} m/step")
        print(f"  adaptive_target {t['adaptive_target']:7.3f} m/s   {bar(t['adaptive_target'], 0, TARGET_SPEED)}  (speed cap)")
        print(f"  steer_jerk      {t['steer_jerk']:+7.3f}         (Δsteering this step)")
        lon_str    = f"{t['closest_lon']:.1f}m" if t['entity_ahead'] else "—"
        entity_str = f"YES  lon={lon_str}  (offset+heading ×0.6)" if t['entity_ahead'] else "no"
        print(f"  entity_ahead    {entity_str}")

        print("\n  ── REWARD TERMS ──────────────────────────────────────────")
        terms = [
            ("progress ",  t["r_progress"],   (-3,  3)),
            ("min_speed",  t["r_min_speed"],  (-2,  0)),
            ("offset   ",  t["r_offset"],     (-1,  0)),
            ("heading  ",  t["r_heading"],    (-1,  0)),
            ("proximity",  t["r_proximity"],  (-5,  0)),
            ("collision",  t["r_collision"],  (-5,  0)),
            ("off_road ",  t["r_off_road"],   (-3,  0)),
            ("jerk     ",  t["r_jerk"],       (-1,  0)),
            ("pedals   ",  t["r_pedals"],     (-1,  0)),
        ]
        for name, val, (lo, hi) in terms:
            marker = "  !" if val < -0.5 and name.strip() in ("collision", "proximity") else ""
            print(f"  {name}   {val:+7.4f}    {bar(val, lo, hi)}{marker}")

        print(f"\n  {'TOTAL':8}   {t['total']:+7.4f}")
        if t["terminate"]:
            print("\n  *** EPISODE WOULD TERMINATE (collision_severity > 0.7) ***")

        print("\n" + "━" * 62)
        print("  Ctrl+C to quit")

    sock.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
