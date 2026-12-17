"""
Baseline Models for Empirical Performance Comparison.
Includes:
1. SingleFrameMLP: Single-frame multilayer perceptron (no temporal dynamics).
2. PureCNN: 1D Temporal Convolutional Neural Network.
3. PureLSTM: Recurrent LSTM without convolutional spatial feature extraction.
"""
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleFrameMLP(nn.Module):
    """
    Baseline (a): Single-Frame MLP.
    Extracts the central frame (T // 2) from (B, T, 126) and classifies statically.
    """
    def __init__(self, in_features: int = 126, num_classes: int = 51, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: (B, T, 126)
        # Select middle frame to represent the sign
        mid_idx = x.shape[1] // 2
        mid_frame = x[:, mid_idx, :]  # (B, 126)
        return self.net(mid_frame)


class PureCNN(nn.Module):
    """
    Baseline (b): Pure 1D-CNN.
    Treats the temporal window as 1D sequence and hand coordinates as channels.
    """
    def __init__(self, in_features: int = 126, num_classes: int = 51, dropout: float = 0.3):
        super().__init__()
        self.conv_net = nn.Sequential(
            nn.Conv1d(in_features, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: (B, T, 126) -> permute to (B, 126, T) for 1D convolution
        x_perm = x.permute(0, 2, 1)
        feats = self.conv_net(x_perm).squeeze(-1)  # (B, 256)
        return self.classifier(feats)


class PureLSTM(nn.Module):
    """
    Baseline (c): Pure Bidirectional LSTM without per-frame convolutional extraction.
    """
    def __init__(
        self,
        in_features: int = 126,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 51,
        dropout: float = 0.3
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: (B, T, 126)
        lstm_out, _ = self.lstm(x)  # (B, T, hidden*2)
        # Global temporal average pooling
        pooled = torch.mean(lstm_out, dim=1)  # (B, hidden*2)
        return self.classifier(pooled)
