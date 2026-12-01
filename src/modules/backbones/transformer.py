import torch
from torch import nn
from typing import Sequence
from jaxtyping import Float

import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.modules.components.blocks import Attention, LinearBlock  # noqa


class TransformerBlock(nn.Module):

    def __init__(self, d: int, h: int):
        super().__init__()

        self.attention = Attention(d, h)
        self.layerNorm1 = nn.LayerNorm(d)

        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Linear(4 * d, d),
        )
        self.layerNorm2 = nn.LayerNorm(d)

    def forward(self, x: Float[torch.Tensor, "B T D"]) -> Float[torch.Tensor, "B T D"]:
        x = x + self.attention(self.layerNorm1(x))
        return x + self.mlp(self.layerNorm2(x))


if __name__ == "__main__":
    t = TransformerBlock(256, 1)
    x = torch.randn(32, 100, 256)

    print(t(x).shape)
    print()
