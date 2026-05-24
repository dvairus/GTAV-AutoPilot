"""SB3 custom feature extractor initialized from a BC checkpoint backbone."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from model.policy import create_policy


class BCFeatureExtractor(BaseFeaturesExtractor):
    """
    Wraps the DrivingPolicy backbone (26→256→ReLU→256→ReLU→128→ReLU) for SB3.
    features_dim=128 matches the backbone output size.
    If bc_checkpoint is provided, loads pre-trained BC weights.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        bc_checkpoint: str | None = None,
        features_dim: int = 128,
    ):
        super().__init__(observation_space, features_dim=features_dim)
        policy = create_policy()
        if bc_checkpoint and Path(bc_checkpoint).exists():
            ckpt = torch.load(bc_checkpoint, map_location="cpu")
            policy.load_state_dict(ckpt["model_state"])
            print(f"[BCFeatureExtractor] Loaded BC weights from {bc_checkpoint}")
        self.backbone = policy.backbone

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.backbone(observations)
