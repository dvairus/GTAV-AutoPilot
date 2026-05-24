#!/usr/bin/env python3
"""
capture.py — GTA AutoPilot data capture pipeline.

Usage:
    python capture/capture.py
    python capture/capture.py --spawnpoints   # auto-reset on crash + Enter to cycle spawns

Listens on UDP 127.0.0.1:9877, writes one session to:
    data/session_YYYYMMDD_HHMMSS/telemetry.csv
    data/session_YYYYMMDD_HHMMSS/metadata.json

Press Ctrl+C to end the session.
"""

import argparse
import csv
import json
import os
import socket
import struct
import threading
import time
from datetime import datetime, timezone

# --- Config ---
UDP_PORT    = 9877
CMD_PORT    = 9878
CAPTURE_TPS = int(os.environ.get("CAPTURE_TPS", 10))
DATA_DIR    = os.path.join(os.path.dirname(__file__), "..", "data")

# --- Packet format (must match AutoPilotMod.cs) ---
MAGIC       = 0x47544150  # "GTAP"
N_FLOATS    = 30
PACKET_SIZE = 4 + N_FLOATS * 4  # 124 bytes

IDX_COLLISION = 25  # within the 30-float payload

# Packet layout:
#   [0-4]   speed, steering_angle, yaw_rate, road_center_offset, lane_heading_error
#   [5-12]  waypoints: 4 × (lat, fwd)
#   [13-18] vehicle/ped entities: 3 × (lat, lon)
#   [19-24] object entities: 3 × (lat, lon)
#   [25]    collision
#   [26-28] action_steering, action_throttle, action_brake
#   [29]    off_road (reward-only, not captured)

# --- CSV columns (matches FEATURES.md v2) ---
COLUMNS = (
    ["timestamp_s", "speed", "steering_angle", "yaw_rate",
     "road_center_offset", "lane_heading_error"]
    + [f"wp{i}_{ax}"  for i in range(4) for ax in ("lat", "fwd")]
    + [f"veh{i}_{ax}" for i in range(3) for ax in ("lat", "lon")]
    + [f"obj{i}_{ax}" for i in range(3) for ax in ("lat", "lon")]
    + ["collision", "action_steering", "action_throttle", "action_brake"]
)

FLOAT_INDICES = list(range(29))  # 0-28; index 29 (off_road) is reward-only, not captured

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.json")
with open(_CONFIG_PATH) as _f:
    _CONFIG = json.load(_f)
SPAWN_POINTS = [tuple(pt) for pt in _CONFIG["spawn_points"]]

CRASH_RESET_DELAY = 2.0  # seconds to wait after crash before resetting


def parse_packet(data: bytes):
    if len(data) != PACKET_SIZE:
        return None
    if struct.unpack_from(">I", data, 0)[0] != MAGIC:
        return None
    return struct.unpack_from(f"{N_FLOATS}f", data, 4)


def floats_to_row(ts: float, f) -> list:
    return [round(ts, 4)] + [round(f[i], 6) for i in FLOAT_INDICES]


def make_session_dir() -> str:
    tag  = datetime.now().strftime("session_%Y%m%d_%H%M%S")
    path = os.path.join(DATA_DIR, tag)
    os.makedirs(path, exist_ok=True)
    return path


def write_metadata(session_dir: str, meta: dict):
    with open(os.path.join(session_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)


class Resetter:
    def __init__(self, state_sock: socket.socket):
        self._cmd_sock   = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._state_sock = state_sock
        self._spawn_idx  = 0
        self._pending    = threading.Event()

    def request(self):
        self._pending.set()

    def execute_if_pending(self) -> bool:
        if not self._pending.is_set():
            return False
        self._pending.clear()

        x, y, z, h = SPAWN_POINTS[self._spawn_idx % len(SPAWN_POINTS)]
        self._spawn_idx += 1
        self._cmd_sock.sendto(
            f"RESET:{x},{y},{z}:{h}".encode(), ("127.0.0.1", CMD_PORT)
        )

        time.sleep(1.0)

        # Drain stale packets accumulated during teleport
        self._state_sock.settimeout(0.05)
        while True:
            try:
                self._state_sock.recvfrom(2048)
            except socket.timeout:
                break
        self._state_sock.settimeout(2.0)
        return True

    def close(self):
        self._cmd_sock.close()


def _keyboard_thread(resetter: Resetter):
    while True:
        try:
            input()
            resetter.request()
        except EOFError:
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spawnpoints", action="store_true",
                        help="Auto-reset on crash and cycle spawn points on Enter")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", UDP_PORT))
    sock.settimeout(2.0)

    resetter = Resetter(sock) if args.spawnpoints else None

    if args.spawnpoints:
        threading.Thread(target=_keyboard_thread, args=(resetter,), daemon=True).start()
        print(f"Spawn points enabled — Enter to cycle, auto-reset on crash.")

    print(f"Listening on UDP 127.0.0.1:{UDP_PORT} ...")
    print("Get in a vehicle in GTA V, then drive. Press Ctrl+C to end session.\n")

    while True:
        try:
            data, _ = sock.recvfrom(2048)
            if parse_packet(data) is not None:
                break
            print("Bad packet — is the mod installed and GTA V running?", end="\r")
        except socket.timeout:
            print("Waiting for packets...", end="\r")

    session_dir   = make_session_dir()
    csv_path      = os.path.join(session_dir, "telemetry.csv")
    session_start = time.time()
    start_utc     = datetime.now(timezone.utc).isoformat()

    print(f"\nSession started → {session_dir}\n")

    packets      = 0
    bad          = 0
    t_last_print = 0.0
    crash_time   = None  # set when collision detected

    try:
        with open(csv_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(COLUMNS)

            floats = parse_packet(data)
            writer.writerow(floats_to_row(time.time() - session_start, floats))
            packets += 1

            while True:
                if resetter and resetter.execute_if_pending():
                    crash_time = None
                    continue

                try:
                    data, _ = sock.recvfrom(2048)
                except socket.timeout:
                    now = time.time()
                    if now - t_last_print > 2.0:
                        print(
                            f"  {packets:>6} packets  |  {now - session_start:6.1f}s  |  no signal",
                            end="\r"
                        )
                        t_last_print = now
                    continue

                floats = parse_packet(data)
                if floats is None:
                    bad += 1
                    continue

                # Crash detection
                if resetter and floats[IDX_COLLISION] == 1.0 and crash_time is None:
                    crash_time = time.time()

                if crash_time is not None:
                    if time.time() - crash_time >= CRASH_RESET_DELAY:
                        resetter.request()
                    continue  # don't capture frames during post-crash pause

                writer.writerow(floats_to_row(time.time() - session_start, floats))
                packets += 1

                now = time.time()
                if now - t_last_print >= 1.0:
                    size_kb = os.path.getsize(csv_path) / 1024
                    print(
                        f"  {packets:>6} packets  |  {now - session_start:6.1f}s  |  {size_kb:7.1f} KB",
                        end="\r"
                    )
                    t_last_print = now

    except KeyboardInterrupt:
        pass
    finally:
        if resetter:
            resetter.close()

    elapsed = time.time() - session_start
    size_kb = os.path.getsize(csv_path) / 1024

    write_metadata(session_dir, {
        "session_dir":    os.path.basename(session_dir),
        "start_utc":      start_utc,
        "end_utc":        datetime.now(timezone.utc).isoformat(),
        "duration_s":     round(elapsed, 2),
        "packets":        packets,
        "bad_packets":    bad,
        "capture_tps":    CAPTURE_TPS,
        "n_floats":       N_FLOATS,
        "columns":        COLUMNS,
        "csv_size_kb":    round(size_kb, 1),
        "spawnpoints":    args.spawnpoints,
    })

    print(f"\n\nSession ended.")
    print(f"  Packets:  {packets}")
    print(f"  Duration: {elapsed:.1f}s")
    print(f"  CSV:      {size_kb:.1f} KB → {csv_path}")


if __name__ == "__main__":
    main()
