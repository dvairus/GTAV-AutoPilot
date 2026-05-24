#!/usr/bin/env python3
"""
infer.py — GTA AutoPilot live inference loop.

Listens for UDP state packets from the mod, runs the policy, and sends
steering/throttle/brake to GTA V via vgamepad.

Usage:
    PYTHONPATH=. python control/infer.py --checkpoint checkpoints/best_bc.pt

Options:
    --checkpoint    Path to .pt checkpoint (BC). Default: checkpoints/best_bc.pt
    --scaler        Path to scaler.joblib. Inferred from checkpoint if not set.
    --ema           EMA smoothing factor for outputs (0 = off, 0.8 = heavy). Default: 0.5
    --no-gamepad    Dry run — print outputs without sending to gamepad.
"""

import argparse
import socket
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import torch
import vgamepad as vg

from dataset import STATE_COLS
from model import create_policy

# --- Packet format (must match mod) ---
UDP_PORT    = 9877
MAGIC       = 0x47544150  # "GTAP"
N_FLOATS    = 30
PACKET_SIZE = 4 + N_FLOATS * 4  # 124 bytes

STATE_DIM = len(STATE_COLS)  # 26

# State features are the first 26 floats in the packet
STATE_INDICES = list(range(26))


def parse_packet(data: bytes):
    if len(data) != PACKET_SIZE:
        return None
    if struct.unpack_from(">I", data, 0)[0] != MAGIC:
        return None
    return struct.unpack_from(f"{N_FLOATS}f", data, 4)


def load_model_and_scaler(checkpoint: str, scaler_path: str | None):
    ckpt = torch.load(checkpoint, map_location="cpu")
    model = create_policy()
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    if scaler_path is None:
        scaler_path = ckpt.get("scaler_path", "checkpoints/scaler.joblib")
    scaler = joblib.load(scaler_path)

    return model, scaler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_bc.pt")
    parser.add_argument("--scaler", type=str, default=None)
    parser.add_argument("--ema", type=float, default=0.5,
                        help="EMA smoothing factor (0=off, higher=smoother/laggier)")
    parser.add_argument("--no-gamepad", action="store_true",
                        help="Dry run — don't send inputs to gamepad")
    args = parser.parse_args()

    print(f"Loading checkpoint: {args.checkpoint}")
    model, scaler = load_model_and_scaler(args.checkpoint, args.scaler)
    device = torch.device("cpu")  # inference is <1ms on CPU
    model = model.to(device)
    print("Model loaded.")

    gamepad = None
    if not args.no_gamepad:
        gamepad = vg.VX360Gamepad()
        gamepad.reset()
        gamepad.update()
        print("Gamepad connected.")
    else:
        print("Dry run mode — no gamepad output.")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", UDP_PORT))
    sock.settimeout(2.0)
    print(f"Listening on UDP 127.0.0.1:{UDP_PORT} ...")
    print("Get in a vehicle in GTA V. Press Ctrl+C to stop.\n")

    ema = args.ema
    prev_out = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # steer, throttle, brake

    packets = 0
    t_start = time.time()

    try:
        while True:
            try:
                data, _ = sock.recvfrom(2048)
            except socket.timeout:
                print("Waiting for packets...", end="\r")
                continue

            floats = parse_packet(data)
            if floats is None:
                continue

            state_raw = np.array([floats[i] for i in STATE_INDICES], dtype=np.float32)
            state_norm = scaler.transform(state_raw.reshape(1, -1))
            state_t = torch.from_numpy(state_norm).float().to(device)

            with torch.no_grad():
                action = model.predict(state_t).cpu().numpy()[0]

            if ema > 0:
                action = ema * prev_out + (1 - ema) * action
                prev_out = action.copy()

            steer    = float(np.clip(action[0], -1.0, 1.0))
            throttle = float(np.clip(action[1],  0.0, 1.0))
            brake    = float(np.clip(action[2],  0.0, 1.0))

            if gamepad is not None:
                gamepad.left_joystick_float(x_value_float=steer, y_value_float=0.0)
                gamepad.right_trigger_float(value_float=throttle)
                gamepad.left_trigger_float(value_float=brake)
                gamepad.update()

            packets += 1
            elapsed = time.time() - t_start
            fps = packets / elapsed if elapsed > 0 else 0
            print(
                f"  steer={steer:+.3f}  throttle={throttle:.3f}  brake={brake:.3f}"
                f"  | {fps:.1f} Hz",
                end="\r"
            )

    except KeyboardInterrupt:
        print("\nStopped.")

    finally:
        if gamepad is not None:
            gamepad.reset()
            gamepad.update()
            print("Gamepad released.")


if __name__ == "__main__":
    main()
