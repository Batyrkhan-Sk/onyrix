"""LAION "improved aesthetic predictor": an MLP on CLIP ViT-L/14 image embeddings -> score ~1..10.

Source: https://github.com/christophschuhmann/improved-aesthetic-predictor
Weights: sac+logos+ava1-l14-linearMSE.pth (trained on SAC + LAION-Logos + AVA ratings).

Known bias: it rewards polished, saturated, "pretty" images. Onyrix uses it only to cut the
dull bottom of the distribution (mundane snapshots), never to rank the top — ranking by it
would push the dataset toward the glossy AI look the project wants to avoid.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

DEFAULT_WEIGHTS = Path("models/aesthetic/sac_logos_ava1_l14_linearMSE.pth")


class AestheticMLP(nn.Module):
    def __init__(self, dim: int = 768):
        super().__init__()
        # layer indices must match the checkpoint: 0,2,4,6,7 are Linear; 1,3,5 Dropout
        self.layers = nn.Sequential(
            nn.Linear(dim, 1024), nn.Dropout(0.2),
            nn.Linear(1024, 128), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def load_predictor(weights: Path = DEFAULT_WEIGHTS) -> AestheticMLP:
    model = AestheticMLP()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def score(model: AestheticMLP, normalized_clip_embeddings: torch.Tensor) -> torch.Tensor:
    """Embeddings must be L2-normalized CLIP ViT-L/14 image features, shape [N, 768]."""
    return model(normalized_clip_embeddings.float()).squeeze(-1)
