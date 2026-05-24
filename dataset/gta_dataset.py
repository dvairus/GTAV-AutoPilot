"""
GTA AutoPilot Dataset — loads telemetry CSVs, splits by session.
State vector: 26 floats (matches FEATURES.md v2). Actions: steering, throttle, brake.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

# Columns for state (inputs) and actions (targets) — matches FEATURES.md v2
STATE_COLS = [
    "speed", "steering_angle", "yaw_rate", "road_center_offset", "lane_heading_error",
    "wp0_lat", "wp0_fwd", "wp1_lat", "wp1_fwd",
    "wp2_lat", "wp2_fwd", "wp3_lat", "wp3_fwd",
    "veh0_lat", "veh0_lon", "veh1_lat", "veh1_lon", "veh2_lat", "veh2_lon",
    "obj0_lat", "obj0_lon", "obj1_lat", "obj1_lon", "obj2_lat", "obj2_lon",
    "collision",
]
ACTION_COLS = ["action_steering", "action_throttle", "action_brake"]

STATE_DIM  = len(STATE_COLS)   # 26
ACTION_DIM = len(ACTION_COLS)  # 3


def load_sessions(data_dir: str | Path) -> list[pd.DataFrame]:
    """Load all session telemetry CSVs from data_dir."""
    data_dir = Path(data_dir)
    sessions = []
    for sess_dir in sorted(data_dir.iterdir()):
        if not sess_dir.is_dir():
            continue
        csv_path = sess_dir / "telemetry.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            missing = set(STATE_COLS + ACTION_COLS) - set(df.columns)
            if missing:
                continue
            sessions.append(df)
    return sessions


class GTAStateDataset(Dataset):
    """
    PyTorch Dataset for GTA telemetry.
    Splits by session (no train/val data leakage within same session).
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        train_frac: float = 0.85,
        scaler: StandardScaler | None = None,
        augment: bool = False,
        seed: int = 42,
    ):
        self.data_dir = Path(data_dir)
        self.split    = split
        self.augment  = augment

        sessions = load_sessions(self.data_dir)
        if not sessions:
            raise FileNotFoundError(f"No sessions found in {self.data_dir}")

        rng = np.random.default_rng(seed)
        rng.shuffle(sessions)
        n_train       = max(1, int(len(sessions) * train_frac))
        train_sessions = sessions[:n_train]
        val_sessions   = sessions[n_train:]

        self.df = pd.concat(
            train_sessions if split == "train" else val_sessions,
            ignore_index=True,
        )

        # Drop near-stopped idle frames — they bias throttle toward 0 and the
        # model never sees speed=0 at inference anyway (spawns into moving traffic).
        self.df = self.df[~((self.df["speed"] < 2.0) & (self.df["action_throttle"] < 0.15))].reset_index(drop=True)

        self.states  = self.df[STATE_COLS].values.astype(np.float32)
        self.actions = self.df[ACTION_COLS].values.astype(np.float32)

        if scaler is None:
            self.scaler = StandardScaler()
            self.scaler.fit(self.states)
        else:
            self.scaler = scaler
        self.states = self.scaler.transform(self.states)

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        state  = self.states[idx].copy()
        action = self.actions[idx].copy()

        if self.augment and self.split == "train":
            if np.random.random() < 0.5:
                state, action = self._mirror(state, action)
            state = state + np.random.randn(*state.shape).astype(np.float32) * 0.02

        return state, action

    def _mirror(self, state: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mirror lateral dimensions and negate steering."""
        s = state.copy()
        a = action.copy()

        s[3] = -s[3]  # road_center_offset
        s[4] = -s[4]  # lane_heading_error

        for i in range(4):             # wp0–wp3 lat at 5,7,9,11
            s[5 + i * 2] = -s[5 + i * 2]

        for i in range(3):             # veh0–veh2 lat at 13,15,17
            s[13 + i * 2] = -s[13 + i * 2]

        for i in range(3):             # obj0–obj2 lat at 19,21,23
            s[19 + i * 2] = -s[19 + i * 2]

        a[0] = -a[0]  # steering
        return s, a

    def get_scaler(self) -> StandardScaler:
        return self.scaler
