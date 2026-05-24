"""
GTA AutoPilot Gymnasium environment.
Replays from recorded telemetry for offline RL; structured for future live UDP.
"""

import numpy as np
from gymnasium import Env, spaces

from dataset import STATE_COLS, ACTION_COLS, load_sessions


class GTAReplayEnv(Env):
    """
    Replay environment: step through recorded sessions.
    Reward: +speed along lane, -lane offset, -heading error, -collision.
    """

    def __init__(
        self,
        data_dir: str,
        scaler=None,
        episode_len: int = 500,
        reward_scale: float = 1.0,
        seed: int | None = None,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.episode_len = episode_len
        self.reward_scale = reward_scale
        self.scaler = scaler

        sessions = load_sessions(data_dir)
        if not sessions:
            raise FileNotFoundError(f"No sessions in {data_dir}")
        all_states = []
        all_states_raw = []
        for df in sessions:
            s_raw = df[STATE_COLS].values.astype(np.float32)
            all_states_raw.append(s_raw)
            s = scaler.transform(s_raw) if scaler is not None else s_raw.copy()
            all_states.append(s)
        self.states = np.vstack(all_states)
        self.states_raw = np.vstack(all_states_raw)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(len(STATE_COLS),), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array([-1, 0, 0], dtype=np.float32),
            high=np.array([1, 1, 1], dtype=np.float32),
            dtype=np.float32
        )

        self._rng = np.random.default_rng(seed)
        self._idx = 0
        self._ep_len = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        # Random start index
        max_start = max(0, len(self.states) - self.episode_len - 1)
        self._idx = self._rng.integers(0, max_start + 1) if max_start > 0 else 0
        self._ep_len = 0
        obs = self.states[self._idx]
        return obs, {}

    def step(self, action):
        self._idx += 1
        self._ep_len += 1
        if self._idx >= len(self.states) - 1:
            obs = self.states[-1]
            terminated = True
            truncated = True
        else:
            obs = self.states[self._idx]
            terminated = False
            truncated = self._ep_len >= self.episode_len

        # Reward from raw state (speed m/s, offset m, heading rad)
        s_raw = self.states_raw[self._idx]
        speed = s_raw[0]
        road_offset = s_raw[3]
        lane_heading = s_raw[4]
        collision = s_raw[-1]

        reward = 0.0
        reward += 0.1 * speed
        reward -= 0.5 * abs(road_offset)
        reward -= 0.3 * abs(lane_heading)
        if collision > 0.5:
            reward -= 10.0
        reward *= self.reward_scale

        return obs, reward, terminated, truncated, {}
