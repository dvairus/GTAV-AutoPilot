"""
GTA AutoPilot Policy Network.
MLP: 26 → 256 → 256 → 128 → 3 (steering, throttle, brake).
"""

import math

import torch
import torch.nn as nn

STATE_DIM = 26
ACTION_DIM = 3  # steering (-1..1), throttle (0..1), brake (0..1)


class DrivingPolicy(nn.Module):
    """
    Policy network: state → (steering, throttle, brake).
    26 → 256 → 256 → 128 → 3
    steering: tanh → [-1, 1], throttle/brake: sigmoid → [0, 1]
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        hidden: tuple = (256, 256, 128),
    ):
        super().__init__()
        layers = []
        in_dim = state_dim
        for h in hidden:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU()])
            in_dim = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(hidden[-1], action_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        features = self.backbone(state)
        logits = self.head(features)
        steer = torch.tanh(logits[:, 0:1])
        throttle = torch.sigmoid(logits[:, 1:2])
        brake = torch.sigmoid(logits[:, 2:3])
        return torch.cat([steer, throttle, brake], dim=1)

    def predict(self, state: torch.Tensor) -> torch.Tensor:
        """Inference with clamping."""
        out = self.forward(state)
        out[:, 0].clamp_(-1.0, 1.0)
        out[:, 1:].clamp_(0.0, 1.0)
        return out


def create_policy(state_dim: int = STATE_DIM) -> DrivingPolicy:
    return DrivingPolicy(state_dim=state_dim)
