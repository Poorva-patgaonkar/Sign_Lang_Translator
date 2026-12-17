"""
CNN-LSTM Architecture v4 — Anatomically Aware, CPU-Fast, High-Accuracy Model for ISL.

Design highlights:
1. Pure-PyTorch Anatomical & Kinematic Feature Extraction inside forward() (ONNX-native):
   - Preserves exact joint identity (unlike global average pooling over 126 coords).
   - Extracts rotation-invariant wrist-to-joint distances, pairwise fingertip spreads,
     finger straightness/curl cosines, dual-hand presence flags, and frame-to-frame velocity.
2. TimeDistributed Spatial Residual MLP: maps 334 geometric+kinematic features -> spatial embedding.
3. Multi-Scale Temporal 1D-CNN (kernel sizes 3 & 5 along time T=30) with residual connection.
4. 2-Layer Bidirectional LSTM + Learned Temporal Attention Pooling -> Classification Head.
5. Preserves constructor defaults & `classifier[-1]` contract for incremental learning & evaluate.py.
"""
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class GeometricHandFeatures(nn.Module):
    """
    Computes rich anatomical and kinematic features from (B, T, 126) landmark sequences
    using ONNX-safe elementary tensor operations.
    """
    # Indices for fingertips and middle (PIP/IP) joints in 21-point hand topology
    TIP_IDX = [4, 8, 12, 16, 20]
    PIP_IDX = [3, 6, 10, 14, 18]
    MCP_IDX = [1, 5, 9, 13, 17]

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # Precompute 10 unique pairs (i < j) among the 5 fingertips
        pairs_i, pairs_j = [], []
        for i in range(5):
            for j in range(i + 1, 5):
                pairs_i.append(self.TIP_IDX[i])
                pairs_j.append(self.TIP_IDX[j])
        self.register_buffer("pair_i", torch.tensor(pairs_i, dtype=torch.long))
        self.register_buffer("pair_j", torch.tensor(pairs_j, dtype=torch.long))
        self.register_buffer("tip_idx", torch.tensor(self.TIP_IDX, dtype=torch.long))
        self.register_buffer("pip_idx", torch.tensor(self.PIP_IDX, dtype=torch.long))
        self.register_buffer("mcp_idx", torch.tensor(self.MCP_IDX, dtype=torch.long))
        self.out_dim = 334  # 126 + 20 + 20 + 30 + 10 + 2 + 126

    def _safe_dist(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        diff = a - b
        return torch.sqrt(torch.sum(diff * diff, dim=-1) + self.eps)

    def _extract_hand_geom(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        h: (B, T, 21, 3)
        Returns: (geom_feats (B, T, 40), presence_flag (B, T, 1))
        """
        wrist = h[:, :, 0:1, :]                        # (B, T, 1, 3)
        tips = h[:, :, self.tip_idx, :]                # (B, T, 5, 3)
        pips = h[:, :, self.pip_idx, :]                # (B, T, 5, 3)
        mcps = h[:, :, self.mcp_idx, :]                # (B, T, 5, 3)

        # 1. Wrist-to-tip & wrist-to-PIP distances (10 features, rotation-invariant)
        d_wrist_tip = self._safe_dist(tips, wrist)     # (B, T, 5)
        d_wrist_pip = self._safe_dist(pips, wrist)     # (B, T, 5)

        # 2. Pairwise fingertip distances (10 features, separates O/F/U/V/W/L/Y)
        p_a = h[:, :, self.pair_i, :]                  # (B, T, 10, 3)
        p_b = h[:, :, self.pair_j, :]                  # (B, T, 10, 3)
        d_tip_pairs = self._safe_dist(p_a, p_b)        # (B, T, 10)

        # 3. MCP-to-tip direction vectors (15 features) & finger curl cosine (5 features)
        v_mcp_tip = tips - mcps                        # (B, T, 5, 3)
        v_prox = pips - mcps                           # (B, T, 5, 3)
        v_dist = tips - pips                           # (B, T, 5, 3)
        dot = torch.sum(v_prox * v_dist, dim=-1)
        norm_prod = self._safe_dist(pips, mcps) * self._safe_dist(tips, pips) + self.eps
        curl_cos = dot / norm_prod                     # (B, T, 5): +1=straight, -1=curled

        # 4. Smooth hand presence flag (1 feature)
        hand_energy = torch.sum(torch.abs(h), dim=(-1, -2), keepdim=False).unsqueeze(-1)
        present = torch.clamp(hand_energy * 10.0, 0.0, 1.0)  # (B, T, 1)

        geom = torch.cat([
            d_wrist_tip,
            d_wrist_pip,
            d_tip_pairs,
            v_mcp_tip.reshape(h.shape[0], h.shape[1], 15),
            curl_cos,
        ], dim=-1)  # 5 + 5 + 10 + 15 + 5 = 40
        return geom, present

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 126)
        B, T, _ = x.shape
        lh = x[:, :, :63].reshape(B, T, 21, 3)
        rh = x[:, :, 63:].reshape(B, T, 21, 3)

        l_geom, l_pres = self._extract_hand_geom(lh)
        r_geom, r_pres = self._extract_hand_geom(rh)

        # Frame-to-frame temporal velocity (zero at t=0)
        zeros = torch.zeros_like(x[:, :1, :])
        dx = torch.cat([zeros, x[:, 1:, :] - x[:, :-1, :]], dim=1)  # (B, T, 126)

        return torch.cat([x, l_geom, r_geom, l_pres, r_pres, dx], dim=-1)  # (B, T, 334)


class TimeDistributedSpatialEncoder(nn.Module):
    """
    Per-frame TimeDistributed residual spatial encoder (preserves joint identity).
    """
    def __init__(self, in_dim: int = 334, out_dim: int = 160, dropout: float = 0.15):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        return h + self.res_block(h)


class MultiScaleTemporalCNN(nn.Module):
    """
    Multi-scale 1D-Conv over temporal sequence T=30 with residual skip connection.
    """
    def __init__(self, channels: int = 160, dropout: float = 0.15):
        super().__init__()
        half = channels // 2
        self.conv_k3 = nn.Conv1d(channels, half, kernel_size=3, padding=1)
        self.conv_k5 = nn.Conv1d(channels, channels - half, kernel_size=5, padding=2)
        self.bn = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> (B, C, T)
        xt = x.transpose(1, 2)
        c3 = self.conv_k3(xt)
        c5 = self.conv_k5(xt)
        out = F.gelu(self.bn(torch.cat([c3, c5], dim=1)))
        out = self.dropout(out).transpose(1, 2)
        return x + out


class SignLanguageCNNLSTM(nn.Module):
    """
    Anatomically aware, CPU-fast CNN-LSTM architecture for ISL sign recognition (v4).
    Input:  (B, T=30, 126)
    Output: (B, num_classes) logits
    """
    def __init__(
        self,
        in_features: int = 126,
        num_classes: int = 51,
        conv_out_dim: int = 160,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.bidirectional = bidirectional
        self.lstm_hidden = lstm_hidden

        # Stage 0: Anatomical + kinematic feature augmentation
        self.geom_extractor = GeometricHandFeatures()

        # Stage 1: TimeDistributed per-frame spatial encoder
        self.spatial_extractor = TimeDistributedSpatialEncoder(
            in_dim=self.geom_extractor.out_dim,
            out_dim=conv_out_dim,
            dropout=dropout * 0.6,
        )

        # Stage 2: Multi-scale temporal 1D-CNN along sequence T
        self.temporal_cnn = MultiScaleTemporalCNN(
            channels=conv_out_dim,
            dropout=dropout * 0.6,
        )

        # Stage 3: Bidirectional LSTM temporal sequence modeler
        self.lstm = nn.LSTM(
            input_size=conv_out_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        lstm_out = lstm_hidden * (2 if bidirectional else 1)

        # Stage 4: Learned temporal attention pooling
        self.attention = nn.Sequential(
            nn.Linear(lstm_out, lstm_out // 4),
            nn.Tanh(),
            nn.Linear(lstm_out // 4, 1),
        )

        # Stage 5: Classification head (last layer MUST remain nn.Linear for rehearsal.py)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.geom_extractor(x)                 # (B, T, 334)
        spatial = self.spatial_extractor(feats)        # (B, T, conv_out_dim)
        conv_feats = self.temporal_cnn(spatial)        # (B, T, conv_out_dim)
        lstm_out, _ = self.lstm(conv_feats)            # (B, T, lstm_out)

        attn_w = F.softmax(self.attention(lstm_out), dim=1)  # (B, T, 1)
        context = torch.sum(lstm_out * attn_w, dim=1)        # (B, lstm_out)
        return self.classifier(context)                      # (B, num_classes)

    @torch.no_grad()
    def predict_with_confidence(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        probs = F.softmax(self.forward(x), dim=-1)
        conf, preds = torch.max(probs, dim=-1)
        return preds, conf
