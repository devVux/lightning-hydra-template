import torch
from torch import nn
import torch.nn.functional as F
from jaxtyping import Float

import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.modules.components.blocks import TransformerBlock, LinearBlock  # noqa


class TransformerEncoder(nn.Module):

    def __init__(self, n: int, d: int, h: int):
        super().__init__()

        self.model = nn.Sequential(
            # PatchEmbedding(in_channels=n, embed_dim=d, patch_size=4),
            # positional encoding
            *[TransformerBlock(d, h)] * n
        )

    def forward(self, x: Float[torch.Tensor, "batch seq_len d"]) -> Float[torch.Tensor, "batch seq_len d"]:

        return self.model(x)


if __name__ == "__main__":
    enc = TransformerEncoder(1, 128, 1)
    mlp = LinearBlock(49 * 128, 10)

    x = torch.randint(0, 1, (32, 1, 28, 28), dtype=torch.float)
    x = enc(x)

    y = mlp(nn.Flatten()(x))

    print(torch.argmax(F.softmax(y), dim=-1))
