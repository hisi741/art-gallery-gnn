"""
GNN モデル — JK-Net (Jumping Knowledge) アーキテクチャ

特徴:
  1. JK-Net: 全層の出力を concat → over-smoothing 防止 + 広い受容野
  2. GraphNorm: 大きいグラフでの正規化安定性向上
  3. Skip connection: 入力特徴量との結合
  4. 補助ヘッド: カバレッジ率回帰
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GraphNorm
import numpy as np


class ArtGalleryGNN(nn.Module):
    def __init__(
        self,
        in_channels: int = 16,
        hidden_channels: int = 64,
        num_layers: int = 4,
        conv_type: str = "gat",
        dropout: float = 0.3,
        heads: int = 4,
        jk_mode: str = "cat",
    ):
        super().__init__()
        self.dropout = dropout
        self.num_layers = num_layers
        self.jk_mode = jk_mode
        self.use_edge_attr = (conv_type == "gat")

        self.input_proj = nn.Linear(in_channels, hidden_channels)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            if conv_type == "gat":
                self.convs.append(GATConv(
                    hidden_channels, hidden_channels,
                    heads=heads, concat=False, edge_dim=1,
                ))
            elif conv_type == "sage":
                self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            else:
                self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.norms.append(GraphNorm(hidden_channels))

        if jk_mode == "cat":
            jk_channels = hidden_channels * num_layers
        else:
            jk_channels = hidden_channels

        head_in = jk_channels + in_channels
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_channels // 2, 1),
        )

        self.coverage_head = nn.Sequential(
            nn.Linear(head_in, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, data, return_coverage=False):
        x_in, edge_index = data.x, data.edge_index
        edge_attr = data.edge_attr if self.use_edge_attr and hasattr(data, 'edge_attr') else None

        x = F.relu(self.input_proj(x_in))

        layer_outputs = []
        for conv, norm in zip(self.convs, self.norms):
            residual = x
            if edge_attr is not None:
                x = conv(x, edge_index, edge_attr=edge_attr)
            else:
                x = conv(x, edge_index)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = x + residual
            layer_outputs.append(x)

        if self.jk_mode == "cat":
            x = torch.cat(layer_outputs, dim=-1)
        elif self.jk_mode == "max":
            x = torch.stack(layer_outputs, dim=0).max(dim=0)[0]
        else:
            x = layer_outputs[-1]

        feat = torch.cat([x, x_in], dim=-1)
        logits = self.head(feat).squeeze(-1)

        if return_coverage:
            cov_pred = self.coverage_head(feat).squeeze(-1)
            return logits, cov_pred
        return logits

    @torch.no_grad()
    def predict_probs(self, data):
        self.eval()
        return torch.sigmoid(self.forward(data))


class MLPBaseline(nn.Module):
    def __init__(self, in_channels=16, hidden_channels=64, dropout=0.3, **kwargs):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 1),
        )

    def forward(self, data, return_coverage=False):
        logits = self.net(data.x).squeeze(-1)
        if return_coverage:
            return logits, torch.zeros_like(logits)
        return logits

    @torch.no_grad()
    def predict_probs(self, data):
        self.eval()
        return torch.sigmoid(self.forward(data))


# ============================================================
#  Greedy 後処理
# ============================================================

def greedy_post_process(probs, vis_matrix):
    n = len(probs)
    uncovered = set(range(n))
    guards = []
    order = np.argsort(-probs)
    for idx in order:
        if not uncovered:
            break
        covers = set(np.where(vis_matrix[idx] == 1)[0]) & uncovered
        if covers:
            guards.append(int(idx))
            uncovered -= covers
    if uncovered:
        for v in list(uncovered):
            guards.append(v)
            uncovered -= set(np.where(vis_matrix[v] == 1)[0])
    return guards


def greedy_post_process_adaptive(probs, vis_matrix, alpha=0.5):
    n = len(probs)
    uncovered = set(range(n))
    guards = []
    candidates = set(range(n))
    while uncovered and candidates:
        best_v, best_score = -1, -1
        for v in candidates:
            marginal = len(set(np.where(vis_matrix[v] == 1)[0]) & uncovered)
            if marginal == 0:
                continue
            score = (probs[v] ** alpha) * (marginal ** (1 - alpha))
            if score > best_score:
                best_score = score
                best_v = v
        if best_v < 0:
            break
        guards.append(best_v)
        uncovered -= set(np.where(vis_matrix[best_v] == 1)[0])
        candidates.discard(best_v)
    return guards


DEFAULT_CONFIG = {
    "in_channels": 16,
    "hidden_channels": 64,
    "num_layers": 4,
    "conv_type": "gat",
    "dropout": 0.3,
    "heads": 4,
    "jk_mode": "cat",
}


def create_model(config=None):
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    if cfg.get("conv_type") == "mlp":
        return MLPBaseline(
            in_channels=cfg["in_channels"],
            hidden_channels=cfg["hidden_channels"],
            dropout=cfg["dropout"],
        )
    return ArtGalleryGNN(**cfg)
