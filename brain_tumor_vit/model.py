import torch.nn as nn
from vit_pytorch import ViT

from .config import ModelConfig


class TumorClassifierViT(nn.Module):
    """Vision Transformer classifier for brain tumor MRI classes."""

    def __init__(
        self,
        num_classes: int,
        image_size: int = 224,
        patch_size: int = 32,
        dim: int = 1024,
        depth: int = 6,
        heads: int = 16,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        emb_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vit = ViT(
            image_size=image_size,
            patch_size=patch_size,
            num_classes=num_classes,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
            emb_dropout=emb_dropout,
        )

    @classmethod
    def from_config(cls, config: ModelConfig) -> "TumorClassifierViT":
        return cls(
            num_classes=config.num_classes,
            image_size=config.image_size,
            patch_size=config.patch_size,
            dim=config.dim,
            depth=config.depth,
            heads=config.heads,
            mlp_dim=config.mlp_dim,
            dropout=config.dropout,
            emb_dropout=config.emb_dropout,
        )

    def forward(self, inputs):
        return self.vit(inputs)

