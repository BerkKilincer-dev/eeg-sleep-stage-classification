"""Two-branch CNN epoch encoder (DeepSleepNet-style) + bidirectional GRU over the epoch sequence."""
from __future__ import annotations

import torch
from torch import nn

from .data import EPOCH_LEN


def _branch(kernel: int, stride: int, pool1: int, conv_kernel: int, pool2: int, dropout: float) -> nn.Sequential:
    def conv(i, o, k, s=1, p="same"):
        return [nn.Conv1d(i, o, k, s, padding=p, bias=False), nn.BatchNorm1d(o), nn.ReLU(inplace=True)]

    return nn.Sequential(
        *conv(1, 64, kernel, stride, kernel // 2),
        nn.MaxPool1d(pool1, pool1),
        nn.Dropout(dropout),
        *conv(64, 128, conv_kernel),
        *conv(128, 128, conv_kernel),
        *conv(128, 128, conv_kernel),
        nn.MaxPool1d(pool2, pool2),
    )


class EpochEncoder(nn.Module):
    """Small filters capture waveform shape (spindles, K-complexes); large filters capture frequency content."""

    def __init__(self, dropout: float = 0.5):
        super().__init__()
        # Odd kernels for the "same"-padded convs (DeepSleepNet uses 8 and 6).
        self.fine = _branch(kernel=50, stride=6, pool1=8, conv_kernel=7, pool2=4, dropout=dropout)
        self.coarse = _branch(kernel=400, stride=50, pool1=4, conv_kernel=5, pool2=2, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        with torch.no_grad():
            self.out_dim = self._features(torch.zeros(1, 1, EPOCH_LEN)).shape[1]

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.fine(x).flatten(1), self.coarse(x).flatten(1)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self._features(x))


class SleepStager(nn.Module):
    """Input (B, L, 3000) sequences of 30-s epochs -> logits (B, L, n_classes)."""

    def __init__(self, n_classes: int = 5, hidden: int = 128, dropout: float = 0.5):
        super().__init__()
        self.encoder = EpochEncoder(dropout)
        self.proj = nn.Sequential(nn.Linear(self.encoder.out_dim, 256), nn.ReLU(inplace=True))
        self.gru = nn.GRU(256, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, t = x.shape
        feats = self.proj(self.encoder(x.reshape(b * l, 1, t))).reshape(b, l, -1)
        out, _ = self.gru(feats)
        return self.head(out)
