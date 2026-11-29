import torch
from torch import nn


class TinyMLP(nn.Module):
    """Placeholder per-pixel MLP: input features -> RGB."""

    def __init__(self, in_features: int = 9, hidden: int = 32, out_features: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
