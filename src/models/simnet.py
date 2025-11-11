from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torch.utils.data import DataLoader

from src.features.simnet_dataset import SimNetDataset


class SimilarityEncoder(nn.Module):
    def __init__(self, input_dim: int, embedding_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        z = self.net(x)
        return F.normalize(z, dim=-1)


@dataclass
class SimNetConfig:
    embedding_dim: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 512
    temperature: float = 0.2
    margin: float = 0.2
    loss: str = "ntxent"


class SimNetModule(LightningModule):
    def __init__(self, config: SimNetConfig, input_dim: int):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = config
        self.encoder = SimilarityEncoder(input_dim, config.embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def _compute_loss(self, batch) -> torch.Tensor:
        anchor = self.encoder(batch.anchor)
        positive = self.encoder(batch.positive)
        negative = self.encoder(batch.negative)
        if self.cfg.loss == "triplet":
            loss = F.triplet_margin_loss(anchor, positive, negative, margin=self.cfg.margin)
        else:
            logits = torch.matmul(anchor, torch.cat([positive, negative], dim=0).t()) / self.cfg.temperature
            labels = torch.arange(anchor.size(0), device=self.device)
            loss = F.cross_entropy(logits, labels)
        return loss

    def training_step(self, batch, batch_idx):  # type: ignore[override]
        loss = self._compute_loss(batch)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):  # type: ignore[override]
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
        return [optimizer], [scheduler]


def build_dataloader(dataset: SimNetDataset, cfg: SimNetConfig) -> DataLoader:
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
