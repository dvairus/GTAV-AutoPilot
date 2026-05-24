#!/usr/bin/env python3
"""
demo.py — Let a trained model drive around in GTA V.

Supports both BC checkpoints (.pt) and PPO checkpoints (.zip).
Scaler is inferred from the checkpoint directory if not specified.

Resets to a spawn point on launch. Press Enter at any time to reset again
(cycles through spawn points). Press Ctrl+C to quit.

Usage:
    python demo.py checkpoints/best_bc.pt
    python demo.py checkpoints/ppo_live_final.zip
    python demo.py checkpoints/best_bc.pt --scaler checkpoints/scaler.joblib
    python demo.py checkpoints/best_bc.pt --ema 0.3 --no-gamepad
    python demo.py checkpoints/best_bc.pt --waypoints 4
    python demo.py checkpoints/best_bc.pt --no-reset
"""

import argparse
import json
import socket
import struct
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import torch
import vgamepad as vg

from model import create_policy

UDP_PORT    = 9877
CMD_PORT    = 9878
MAGIC       = 0x47544150  # "GTAP"
N_FLOATS    = 30
PACKET_SIZE = 4 + N_FLOATS * 4  # 124 bytes

_CONFIG = json.loads((Path(__file__).resolve().parent / "config.json").read_text())
SPAWN_POINTS = [tuple(pt) for pt in _CONFIG["spawn_points"]]

STATE_INDICES = list(range(26))

_WP_START = 5
_WP_TOTAL = 4


def parse_packet(data: bytes):
    if len(data) != PACKET_SIZE:
        return None
    if struct.unpack_from(">I", data, 0)[0] != MAGIC:
        return None
    return struct.unpack_from(f"{N_FLOATS}f", data, 4)


def find_scaler(checkpoint: Path) -> Path:
    candidates = [
        checkpoint.parent / "scaler.joblib",
        Path("checkpoints/scaler.joblib"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Could not find scaler.joblib. Pass --scaler explicitly.")


def load_bc(checkpoint: Path, scaler_path: Path | None):
    ckpt = torch.load(str(checkpoint), map_location="cpu")
    model = create_policy()
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    if scaler_path is None:
        embedded = ckpt.get("scaler_path")
        scaler_path = Path(embedded) if embedded else find_scaler(checkpoint)
    scaler = joblib.load(str(scaler_path))
    return model, scaler


def load_ppo(checkpoint: Path, scaler_path: Path | None):
    from stable_baselines3 import PPO
    from rl.bc_feature_extractor import BCFeatureExtractor

    # Override policy_kwargs so the feature extractor is reconstructed without
    # loading BC weights — SB3 overwrites all weights from the zip anyway, so
    # the BC load that normally happens here is just noise.
    custom_objects = {
        "policy_kwargs": {
            "features_extractor_class": BCFeatureExtractor,
            "features_extractor_kwargs": {"features_dim": 128},
            "net_arch": dict(pi=[], vf=[256, 128]),
        }
    }
    model = PPO.load(str(checkpoint), device="cpu", custom_objects=custom_objects)
    if scaler_path is None:
        scaler_path = find_scaler(checkpoint)
    scaler = joblib.load(str(scaler_path))
    return model, scaler


def clamp_waypoints(state_norm: np.ndarray, keep: int) -> np.ndarray:
    """Repeat waypoint N-1 into all slots beyond N, instead of zeroing them."""
    if keep < _WP_TOTAL:
        last = _WP_START + (keep - 1) * 2
        val  = state_norm[..., last : last + 2]
        for i in range(keep, _WP_TOTAL):
            idx = _WP_START + i * 2
            state_norm[..., idx : idx + 2] = val
    return state_norm


def predict_bc(model, scaler, floats, ema, prev_out, keep_wps):
    state_raw  = np.array([floats[i] for i in STATE_INDICES], dtype=np.float32)
    state_norm = clamp_waypoints(scaler.transform(state_raw.reshape(1, -1)), keep_wps)
    with torch.no_grad():
        action = model.predict(torch.from_numpy(state_norm).float()).cpu().numpy()[0]
    if ema > 0:
        action = ema * prev_out + (1 - ema) * action
    return action


def predict_ppo(model, scaler, floats, ema, prev_out, keep_wps):
    state_raw  = np.array([floats[i] for i in STATE_INDICES], dtype=np.float32)
    state_norm = clamp_waypoints(
        scaler.transform(state_raw.reshape(1, -1)), keep_wps
    )[0].astype(np.float32)
    action, _ = model.predict(state_norm, deterministic=True)
    if ema > 0:
        action = ema * prev_out + (1 - ema) * action
    return action


class Resetter:
    """Sends RESET commands to the mod and drains the state socket afterwards."""

    def __init__(self, state_sock: socket.socket):
        self._cmd_sock   = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._state_sock = state_sock
        self._spawn_idx  = 0
        self._pending    = threading.Event()

    def request(self):
        """Call from any thread to queue a reset."""
        self._pending.set()

    def execute_if_pending(self, gamepad) -> bool:
        """Call from the main loop. Returns True if a reset was performed."""
        if not self._pending.is_set():
            return False
        self._pending.clear()

        if gamepad is not None:
            gamepad.reset()
            gamepad.update()

        idx = self._spawn_idx % len(SPAWN_POINTS)
        pt  = SPAWN_POINTS[idx]
        self._spawn_idx += 1
        x, y, z = pt[0], pt[1], pt[2]
        print(f"\n  Spawning at point {idx + 1}/{len(SPAWN_POINTS)}  ({x}, {y}, {z})")
        cmd = (f"RESET:{x},{y},{z}:{pt[3]}" if len(pt) == 4 else f"RESET:{x},{y},{z}").encode()
        self._cmd_sock.sendto(cmd, ("127.0.0.1", CMD_PORT))

        time.sleep(1.0)

        # Drain stale packets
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
    """Background thread — press Enter to trigger a reset."""
    while True:
        try:
            input()
            resetter.request()
        except EOFError:
            break


def main():
    parser = argparse.ArgumentParser(description="Let a trained model drive in GTA V.")
    parser.add_argument("model",           type=Path, help="Path to .pt (BC) or .zip (PPO) checkpoint")
    parser.add_argument("--scaler",        type=Path, default=None)
    parser.add_argument("--ema",           type=float, default=0.5,
                        help="EMA smoothing (0=off). Default: 0.5")
    parser.add_argument("--waypoints",     type=int, default=4, metavar="N",
                        help="Keep first N waypoints, repeat the rest (1-4). Default: 4")
    parser.add_argument("--no-gamepad",    action="store_true",
                        help="Dry run — print outputs without sending to gamepad")
    parser.add_argument("--no-reset",      action="store_true",
                        help="Skip the initial spawn reset")
    parser.add_argument("--crash-delay",   type=float, default=2.0, metavar="SEC",
                        help="Seconds to wait after a crash before resetting. Default: 2.0")
    args = parser.parse_args()

    if not 1 <= args.waypoints <= 4:
        print("Error: --waypoints must be between 1 and 4")
        sys.exit(1)

    checkpoint = args.model.resolve()
    if not checkpoint.exists():
        print(f"Error: checkpoint not found: {checkpoint}")
        sys.exit(1)

    is_ppo     = checkpoint.suffix == ".zip"
    model_type = "PPO" if is_ppo else "BC"

    print(f"Loading {model_type} checkpoint: {checkpoint}")
    if is_ppo:
        model, scaler = load_ppo(checkpoint, args.scaler)
        predict = lambda f, p: predict_ppo(model, scaler, f, args.ema, p, args.waypoints)
    else:
        model, scaler = load_bc(checkpoint, args.scaler)
        predict = lambda f, p: predict_bc(model, scaler, f, args.ema, p, args.waypoints)

    if args.waypoints < 4:
        print(f"Waypoint masking: keeping first {args.waypoints}/4.")

    gamepad = None
    if not args.no_gamepad:
        gamepad = vg.VX360Gamepad()
        gamepad.reset()
        gamepad.update()
        print("Gamepad connected.")
    else:
        print("Dry run — no gamepad output.")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", UDP_PORT))
    sock.settimeout(2.0)

    resetter = Resetter(sock)

    if not args.no_reset:
        resetter.request()

    threading.Thread(target=_keyboard_thread, args=(resetter,), daemon=True).start()

    print(f"\nListening on UDP port {UDP_PORT}.")
    print("Press Enter to reset to the next spawn point. Press Ctrl+C to quit.\n")

    prev_out     = np.zeros(3, dtype=np.float32)
    packets      = 0
    t_start      = time.time()
    crash_time   = None  # set when collision detected, reset after delay

    try:
        while True:
            if resetter.execute_if_pending(gamepad):
                prev_out   = np.zeros(3, dtype=np.float32)
                packets    = 0
                t_start    = time.time()
                crash_time = None
                continue

            try:
                data, _ = sock.recvfrom(2048)
            except socket.timeout:
                print("  Waiting for packets...", end="\r")
                continue

            floats = parse_packet(data)
            if floats is None:
                continue

            collision = floats[25]  # index 25 = last state float in v2 30-float packet

            # Crash detected — freeze inputs and wait before resetting
            if collision > 0.3 and crash_time is None:
                crash_time = time.time()
                if gamepad is not None:
                    gamepad.reset()
                    gamepad.update()

            if crash_time is not None:
                if time.time() - crash_time >= args.crash_delay:
                    resetter.request()
                continue  # don't feed the model during the post-crash pause

            action   = predict(floats, prev_out)
            prev_out = action.copy()

            steer    = float(np.clip(action[0], -1.0,  1.0))
            throttle = float(np.clip(action[1],  0.0,  1.0))
            brake    = float(np.clip(action[2],  0.0,  1.0))

            if gamepad is not None:
                gamepad.left_joystick_float(x_value_float=steer, y_value_float=0.0)
                gamepad.right_trigger_float(value_float=throttle)
                gamepad.left_trigger_float(value_float=brake)
                gamepad.update()

            packets += 1
            hz = packets / max(time.time() - t_start, 1e-6)
            print(
                f"  [{model_type}]  steer={steer:+.3f}  throttle={throttle:.3f}"
                f"  brake={brake:.3f}  | {hz:.1f} Hz  — Enter to reset",
                end="\r",
            )

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if gamepad is not None:
            gamepad.reset()
            gamepad.update()
            print("Gamepad released.")
        resetter.close()
        sock.close()


if __name__ == "__main__":
    main()
