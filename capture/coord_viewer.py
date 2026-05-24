#!/usr/bin/env python3
"""
coord_viewer.py — Display live vehicle coordinates from the AutoPilot mod.

Listens on UDP 127.0.0.1:9879 for coordinate packets (16 bytes: magic + X, Y, Z).
Use this to find spawn point coordinates to pass to GTALiveEnv.

Usage:
    python capture/coord_viewer.py

Press Enter to save current coords. Press Ctrl+C to quit and print the final list.
"""

import socket
import struct
import threading
import time

UDP_PORT    = 9879
MAGIC       = 0x47544150  # "GTAP"
PACKET_SIZE = 20           # 4 magic + 4 floats (X, Y, Z, heading)

current = None  # updated by receiver thread
saved   = []


def parse_packet(data: bytes):
    if len(data) != PACKET_SIZE:
        return None
    if struct.unpack_from(">I", data, 0)[0] != MAGIC:
        return None
    return struct.unpack_from("4f", data, 4)  # X, Y, Z, heading


def receiver():
    global current
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", UDP_PORT))
    sock.settimeout(0.5)
    while True:
        try:
            data, _ = sock.recvfrom(64)
            result = parse_packet(data)
            if result:
                current = result
        except socket.timeout:
            pass


def print_loop():
    while True:
        if current:
            x, y, z, h = current
            print(f"\r  X={x:10.3f}  Y={y:10.3f}  Z={z:8.3f}  H={h:6.1f}°  — press Enter to save  ", end="", flush=True)
        else:
            print("\r  Waiting for packets (get in a vehicle in GTA V)...          ", end="", flush=True)
        time.sleep(0.1)


def main():
    threading.Thread(target=receiver,   daemon=True).start()
    threading.Thread(target=print_loop, daemon=True).start()

    print("Coord viewer — drive to a spawn location and press Enter to record it.")
    print("Ctrl+C to quit and print the final list.\n")

    while True:
        try:
            input()  # blocks until Enter
        except KeyboardInterrupt:
            break

        if current is None:
            print("\n  No coords yet — is GTA V running with the mod?")
            continue

        x, y, z, h = current
        pt = (round(x, 1), round(y, 1), round(z, 1), round(h, 1))
        saved.append(pt)
        print(f"\n  Saved #{len(saved)}: {pt}\n")

    print("\n\nspawn_points = [")
    for pt in saved:
        print(f"    {pt},")
    print("]")


if __name__ == "__main__":
    main()
