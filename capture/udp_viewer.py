#!/usr/bin/env python3
"""
udp_viewer.py — Live display of GTA AutoPilot state packets.

Usage:
    python capture/udp_viewer.py

Listens on UDP 127.0.0.1:9877. Displays the state vector in real-time.
Run this while GTA V is running with the AutoPilot mod loaded.
"""

import socket
import struct
import os
import time

UDP_PORT  = 9877
MAGIC     = 0x47544150  # "GTAP"
N_FLOATS  = 30
N_WAYPOINTS = 4
K_ENTITIES  = 3   # vehicles + peds
K_OBJECTS   = 3   # static props
PACKET_SIZE = 4 + N_FLOATS * 4  # 4 magic + 120 data = 124 bytes

# Field layout within the float array (matches AutoPilotMod.cs)
IDX_SPEED        = 0
IDX_STEERING     = 1
IDX_YAW_RATE     = 2
IDX_ROAD_OFFSET  = 3
IDX_LANE_HEADING = 4
IDX_WAYPOINTS    = 5    # 5..12  (4 × lat/fwd)
IDX_ENTITIES     = 13   # 13..18 (3 × lat/lon, veh+ped)
IDX_OBJECTS      = 19   # 19..24 (3 × lat/lon, props, ahead only)
IDX_COLLISION    = 25
IDX_ACT_STEERING = 26
IDX_ACT_THROTTLE = 27
IDX_ACT_BRAKE    = 28
IDX_OFF_ROAD     = 29


def parse_packet(data: bytes):
    if len(data) != PACKET_SIZE:
        return None

    magic = struct.unpack_from(">I", data, 0)[0]
    if magic != MAGIC:
        return None

    floats = struct.unpack_from(f"{N_FLOATS}f", data, 4)
    return floats


def format_state(f):
    lines = []

    lines.append("=" * 52)
    lines.append("  GTA AutoPilot — State Vector")
    lines.append("=" * 52)

    # Ego dynamics
    speed_kmh = f[IDX_SPEED] * 3.6
    lines.append(
        f"  Speed:      {f[IDX_SPEED]:6.2f} m/s  ({speed_kmh:5.1f} km/h)"
    )
    lines.append(f"  Steering:   {f[IDX_STEERING]:+7.2f} deg")
    lines.append(f"  Yaw rate:   {f[IDX_YAW_RATE]:+7.2f} deg/s")
    lines.append(f"  Road off:   {f[IDX_ROAD_OFFSET]:+7.3f} m")
    lines.append(
        f"  Lane head:  {f[IDX_LANE_HEADING]:+7.4f} rad"
        f"  ({f[IDX_LANE_HEADING] * 57.296:.1f} deg)"
    )
    collision = f[IDX_COLLISION]
    lines.append(f"  Collision:  {'*** YES ***' if collision else 'no'}")

    # Action targets
    lines.append("")
    lines.append("  Actions (controller inputs):")
    steer = f[IDX_ACT_STEERING]
    bar_w = 20
    steer_pos = int((steer + 1) / 2 * bar_w)
    steer_bar = "[" + "-" * steer_pos + "|" + "-" * (bar_w - steer_pos) + "]"
    lines.append(f"  Steer:    {steer:+6.3f}  {steer_bar}")
    lines.append(f"  Throttle: {f[IDX_ACT_THROTTLE]:6.3f}  [{'#' * int(f[IDX_ACT_THROTTLE] * bar_w):<{bar_w}}]")
    lines.append(f"  Brake:    {f[IDX_ACT_BRAKE]:6.3f}  [{'#' * int(f[IDX_ACT_BRAKE] * bar_w):<{bar_w}}]")

    # Road waypoints
    lines.append("")
    lines.append("  Road waypoints (lateral, forward)  [m]:")
    for i in range(N_WAYPOINTS):
        lat = f[IDX_WAYPOINTS + i * 2]
        lon = f[IDX_WAYPOINTS + i * 2 + 1]
        lines.append(f"    WP{i+1:02d}:  lat={lat:+6.2f}  fwd={lon:6.2f}")

    # Vehicle / ped entities
    lines.append("")
    lines.append("  Nearby vehicles/peds:")
    any_veh = False
    for i in range(K_ENTITIES):
        lat = f[IDX_ENTITIES + i * 2]
        lon = f[IDX_ENTITIES + i * 2 + 1]
        if lat == 0.0 and lon == 0.0:
            continue
        dist = (lat**2 + lon**2) ** 0.5
        lines.append(f"    [{i}]  dist={dist:5.1f}m  lat={lat:+6.1f}  lon={lon:+6.1f}")
        any_veh = True
    if not any_veh:
        lines.append("    (none)")

    # Object / prop entities
    lines.append("")
    lines.append("  Nearby props (ahead only):")
    any_obj = False
    for i in range(K_OBJECTS):
        lat = f[IDX_OBJECTS + i * 2]
        lon = f[IDX_OBJECTS + i * 2 + 1]
        if lat == 0.0 and lon == 0.0:
            continue
        dist = (lat**2 + lon**2) ** 0.5
        lines.append(f"    [{i}]  dist={dist:5.1f}m  lat={lat:+6.1f}  lon={lon:+6.1f}")
        any_obj = True
    if not any_obj:
        lines.append("    (none)")

    off_road = f[IDX_OFF_ROAD]
    lines.append(f"\n  Off-road:   {'*** YES ***' if off_road else 'no'}")

    lines.append("=" * 52)
    return "\n".join(lines)


def clear():
    os.system("cls" if os.name == "nt" else "clear")


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", UDP_PORT))
    sock.settimeout(2.0)

    print(f"Listening on UDP 127.0.0.1:{UDP_PORT} ...")
    print("Start GTA V with the AutoPilot mod and get in a vehicle.\n")

    packets_received = 0
    last_packet_time = None

    while True:
        try:
            data, _ = sock.recvfrom(2048)
        except socket.timeout:
            age = (time.time() - last_packet_time) if last_packet_time else None
            if age is None:
                print("Waiting for packets...", end="\r")
            else:
                print(f"No packets for {age:.1f}s — are you in a vehicle?", end="\r")
            continue

        floats = parse_packet(data)
        if floats is None:
            print(f"Bad packet ({len(data)} bytes), ignoring.", end="\r")
            continue

        packets_received += 1
        last_packet_time = time.time()

        clear()
        print(format_state(floats))
        print(f"\n  Packets received: {packets_received}   ({len(data)} bytes each)")


if __name__ == "__main__":
    main()
