#!/usr/bin/env python3
"""
GTALiveEnv — Gymnasium environment for live GTA V online RL.

Receives state from the AutoPilot mod via UDP (port 9877).
Sends RESET commands to the mod via UDP (port 9878).
Sends driving actions to GTA V via vgamepad.

Must be run as Administrator (vgamepad + ViGEmBus requirement).
"""

import socket
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box
import vgamepad as vg

from rl.reward import compute_reward

# --- Packet constants (must match mod) ---
UDP_STATE_PORT = 9877
UDP_CMD_PORT   = 9878
MAGIC          = 0x47544150  # "GTAP"
N_FLOATS       = 30
PACKET_SIZE    = 4 + N_FLOATS * 4  # 124 bytes

# State features are the first 26 floats in the packet
STATE_INDICES = list(range(26))

# Indices within the 26-feature state vector for reward computation
_IDX_SPEED        = 0
_IDX_ROAD_OFFSET  = 3
_IDX_LANE_HEADING = 4
_IDX_VEH0_LAT     = 13
_IDX_VEH0_LON     = 14
_IDX_OBJ0_LAT     = 19
_IDX_OBJ0_LON     = 20
_IDX_COLLISION    = 25
_IDX_OFF_ROAD     = 29


class GTALiveEnv(gym.Env):
    """
    Live Gymnasium environment for online PPO against GTA V.

    One step = one 10 TPS packet from the mod (~100ms of real time).
    Episode terminates on collision or after episode_steps steps.
    """

    metadata = {}

    observation_space = Box(
        low=-np.inf, high=np.inf, shape=(26,), dtype=np.float32
    )
    action_space = Box(
        low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
        high=np.array([ 1.0, 1.0, 1.0], dtype=np.float32),
        dtype=np.float32,
    )

    def __init__(
        self,
        scaler,
        episode_steps: int = 1200,
        spawn_points: list[tuple[float, float, float]] | None = None,
    ):
        super().__init__()
        self.scaler = scaler
        self.episode_steps = episode_steps
        self._spawn_points = spawn_points  # None = use mod's built-in list
        self._spawn_idx = 0

        # Receive state packets from mod
        self._state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._state_sock.bind(("127.0.0.1", UDP_STATE_PORT))
        self._state_sock.settimeout(2.0)

        # Send RESET commands to mod
        self._cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        # Virtual gamepad
        self._gamepad = vg.VX360Gamepad()
        self._gamepad.reset()
        self._gamepad.update()

        self._steps = 0
        self._prev_steer = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Zero inputs so the car doesn't keep driving during teleport
        self._gamepad.reset()
        self._gamepad.update()

        # Tell the mod to teleport — include coordinates (and optional heading) if provided
        if self._spawn_points:
            pt = self._spawn_points[self._spawn_idx % len(self._spawn_points)]
            self._spawn_idx += 1
            if len(pt) == 4:
                x, y, z, h = pt
                cmd = f"RESET:{x},{y},{z}:{h}".encode()
            else:
                x, y, z = pt
                cmd = f"RESET:{x},{y},{z}".encode()
        else:
            cmd = b"RESET"
        self._cmd_sock.sendto(cmd, ("127.0.0.1", UDP_CMD_PORT))

        # Give the mod time to execute the teleport
        time.sleep(1.0)

        # Drain stale packets accumulated during the sleep
        self._state_sock.settimeout(0.05)
        while True:
            try:
                self._state_sock.recvfrom(2048)
            except socket.timeout:
                break
        self._state_sock.settimeout(2.0)

        obs, _, _ = self._recv_obs()
        self._steps = 0
        self._prev_steer = 0.0
        return obs, {}

    def step(self, action: np.ndarray):
        steer    = float(np.clip(action[0], -1.0,  1.0))
        throttle = float(np.clip(action[1],  0.0,  1.0))
        brake    = float(np.clip(action[2],  0.0,  1.0))

        self._gamepad.left_joystick_float(x_value_float=steer, y_value_float=0.0)
        self._gamepad.right_trigger_float(value_float=throttle)
        self._gamepad.left_trigger_float(value_float=brake)
        self._gamepad.update()

        obs, state_raw, floats = self._recv_obs()

        speed        = float(state_raw[_IDX_SPEED])  # signed: negative when reversing
        lane_heading = float(state_raw[_IDX_LANE_HEADING])
        steer_jerk   = steer - self._prev_steer

        reward, reward_terminate = compute_reward(
            speed=speed,
            road_offset=float(state_raw[_IDX_ROAD_OFFSET]),
            lane_heading=lane_heading,
            collision_severity=float(state_raw[_IDX_COLLISION]),
            veh0_lon=float(state_raw[_IDX_VEH0_LON]),
            veh0_lat=float(state_raw[_IDX_VEH0_LAT]),
            obj0_lon=float(state_raw[_IDX_OBJ0_LON]),
            obj0_lat=float(state_raw[_IDX_OBJ0_LAT]),
            off_road=bool(floats[_IDX_OFF_ROAD]),
            steer_jerk=steer_jerk,
            throttle=throttle,
            brake=brake,
        )

        self._steps += 1
        self._prev_steer = steer

        terminated = reward_terminate
        truncated  = self._steps >= self.episode_steps

        info = {
            "speed":       speed,
            "road_offset": float(state_raw[_IDX_ROAD_OFFSET]),
            "veh0_lon":    float(state_raw[_IDX_VEH0_LON]),
            "obj0_lon":    float(state_raw[_IDX_OBJ0_LON]),
            "collision":   float(state_raw[_IDX_COLLISION]),
        }

        return obs, reward, terminated, truncated, info

    def close(self):
        self._gamepad.reset()
        self._gamepad.update()
        self._state_sock.close()
        self._cmd_sock.close()

    # ------------------------------------------------------------------

    def _recv_obs(self):
        """Block until a valid packet arrives; return (norm_obs, raw_state_26, full_floats)."""
        while True:
            try:
                data, _ = self._state_sock.recvfrom(2048)
            except socket.timeout:
                zeros = np.zeros(26, dtype=np.float32)
                return zeros, zeros, [0.0] * N_FLOATS

            floats = _parse_packet(data)
            if floats is None:
                continue

            state_raw  = np.array([floats[i] for i in STATE_INDICES], dtype=np.float32)
            state_norm = self.scaler.transform(state_raw.reshape(1, -1))[0].astype(np.float32)
            return state_norm, state_raw, floats


def _parse_packet(data: bytes):
    if len(data) != PACKET_SIZE:
        return None
    if struct.unpack_from(">I", data, 0)[0] != MAGIC:
        return None
    return struct.unpack_from(f"{N_FLOATS}f", data, 4)


# ------------------------------------------------------------------
# Smoke test: python rl/gta_live_env.py --steps 5
# ------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import joblib

    parser = argparse.ArgumentParser()
    parser.add_argument("--scaler", default="checkpoints/scaler.joblib")
    parser.add_argument("--steps",  type=int, default=5)
    args = parser.parse_args()

    scaler = joblib.load(args.scaler)
    env    = GTALiveEnv(scaler=scaler)

    print("Resetting environment (GTA V must be running with mod)...")
    obs, _ = env.reset()
    print(f"Initial obs shape: {obs.shape}, mean: {obs.mean():.4f}")

    for i in range(args.steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(
            f"  step {i+1:>2}: reward={reward:+.4f}  speed={info['speed']:5.1f}"
            f"  offset={info['road_offset']:+.2f}"
            f"  collision={info['collision']:.0f}"
        )
        if terminated or truncated:
            print("Episode ended early.")
            break

    env.close()
    print("Smoke test complete.")
