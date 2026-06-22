from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def normalize_adjacency(adj: torch.Tensor) -> torch.Tensor:
    degree = adj.sum(dim=-1).clamp_min(1e-8)
    inv_sqrt = torch.pow(degree, -0.5)
    return inv_sqrt[:, None] * adj * inv_sqrt[None, :]


class TemporalEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, nodes, periods, features]
        batch, nodes, periods, features = x.shape
        seq = x.reshape(batch * nodes, periods, features)
        _, hidden = self.gru(seq)
        hidden = hidden[-1].reshape(batch, nodes, -1)
        return self.dropout(self.norm(hidden))


class LSTMTemporalEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, nodes, periods, features]
        batch, nodes, periods, features = x.shape
        seq = x.reshape(batch * nodes, periods, features)
        _, (hidden, _) = self.lstm(seq)
        hidden = hidden[-1].reshape(batch, nodes, -1)
        return self.dropout(self.norm(hidden))


class TCNTemporalEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        dropout: float,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2),
    ) -> None:
        super().__init__()
        layers = []
        current_dim = in_dim
        for dilation in dilations:
            padding = dilation * (kernel_size - 1)
            layers.extend(
                [
                    nn.Conv1d(current_dim, hidden_dim, kernel_size, padding=padding, dilation=dilation),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            current_dim = hidden_dim
        self.net = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, nodes, periods, features]
        batch, nodes, periods, features = x.shape
        seq = x.reshape(batch * nodes, periods, features).transpose(1, 2)
        h = self.net(seq)
        h = h[..., :periods]
        h = h[..., -1].reshape(batch, nodes, -1)
        return self.dropout(self.norm(h))


def make_temporal_encoder(
    encoder_type: str,
    in_dim: int,
    hidden_dim: int,
    dropout: float,
) -> nn.Module:
    if encoder_type == "gru":
        return TemporalEncoder(in_dim, hidden_dim, dropout)
    if encoder_type == "lstm":
        return LSTMTemporalEncoder(in_dim, hidden_dim, dropout)
    if encoder_type == "tcn":
        return TCNTemporalEncoder(in_dim, hidden_dim, dropout)
    raise ValueError(f"Unsupported temporal encoder: {encoder_type}")


class GraphConvolution(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        support = self.linear(x)
        return torch.einsum("ij,bjf->bif", adj_norm, support)


class MultiModalYieldNet(nn.Module):
    """Configurable yield model for temporal, spatial, and modal ablation experiments."""

    def __init__(
        self,
        ndvi_dim: int,
        meteo_dim: int,
        static_dim: int,
        hidden_dim: int = 48,
        dropout: float = 0.2,
        temporal_encoder: str = "gru",
        history_dim: int = 0,
        use_graph: bool = True,
        use_ndvi: bool = True,
        use_meteo: bool = True,
        use_static: bool = True,
        use_history: bool = False,
    ) -> None:
        super().__init__()
        self.use_graph = use_graph
        self.use_ndvi = use_ndvi
        self.use_meteo = use_meteo
        self.use_static = use_static
        self.use_history = use_history

        active_modalities = int(use_ndvi) + int(use_meteo) + int(use_static) + int(use_history)
        if active_modalities == 0:
            raise ValueError("At least one modality must be enabled.")
        if use_history and history_dim <= 0:
            raise ValueError("history_dim must be positive when use_history=True.")

        if use_ndvi:
            self.ndvi_encoder = make_temporal_encoder(temporal_encoder, ndvi_dim, hidden_dim, dropout)
        if use_meteo:
            self.meteo_encoder = make_temporal_encoder(temporal_encoder, meteo_dim, hidden_dim, dropout)
        if use_history:
            self.history_encoder = nn.Sequential(
                nn.Linear(history_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout),
            )
        if use_static:
            self.static_encoder = nn.Sequential(
                nn.Linear(static_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout),
            )

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * active_modalities, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        if use_graph:
            self.gcn1 = GraphConvolution(hidden_dim, hidden_dim)
            self.gcn2 = GraphConvolution(hidden_dim, hidden_dim)
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.norm2 = nn.LayerNorm(hidden_dim)
        else:
            self.local_refine = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout),
            )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x_ndvi: torch.Tensor,
        x_meteo: torch.Tensor,
        x_static: torch.Tensor,
        adj: torch.Tensor,
        x_history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = x_ndvi.shape[0] if self.use_ndvi else x_meteo.shape[0]
        parts = []
        if self.use_ndvi:
            parts.append(self.ndvi_encoder(x_ndvi))
        if self.use_meteo:
            parts.append(self.meteo_encoder(x_meteo))
        if self.use_history:
            if x_history is None:
                raise ValueError("x_history is required when use_history=True.")
            parts.append(self.history_encoder(x_history))
        if self.use_static:
            parts.append(self.static_encoder(x_static).unsqueeze(0).expand(batch, -1, -1))

        h = self.fusion(torch.cat(parts, dim=-1))
        if self.use_graph:
            adj_norm = normalize_adjacency(adj)
            g1 = self.dropout(F.gelu(self.gcn1(h, adj_norm)))
            h = self.norm1(h + g1)
            g2 = self.dropout(F.gelu(self.gcn2(h, adj_norm)))
            h = self.norm2(h + g2)
        else:
            h = h + self.local_refine(h)
        return self.head(h).squeeze(-1)


class MultiModalSTFGN(nn.Module):
    """Multimodal spatiotemporal fusion graph network for node-level yield prediction."""

    def __init__(
        self,
        ndvi_dim: int,
        meteo_dim: int,
        static_dim: int,
        history_dim: int = 0,
        hidden_dim: int = 48,
        dropout: float = 0.2,
        use_history: bool = True,
    ) -> None:
        super().__init__()
        self.model = MultiModalYieldNet(
            ndvi_dim=ndvi_dim,
            meteo_dim=meteo_dim,
            static_dim=static_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            temporal_encoder="gru",
            history_dim=history_dim,
            use_graph=True,
            use_ndvi=True,
            use_meteo=True,
            use_static=True,
            use_history=use_history and history_dim > 0,
        )

    def forward(
        self,
        x_ndvi: torch.Tensor,
        x_meteo: torch.Tensor,
        x_static: torch.Tensor,
        adj: torch.Tensor,
        x_history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(x_ndvi, x_meteo, x_static, adj, x_history)
