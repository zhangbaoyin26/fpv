"""Forecast architecture and core path-risk primitives for Joint FPV.

Matches Appendix A (Table 1) of Forecast-Path Verification (FPV) and keeps
full ``state_dict`` compatibility with released Joint FPV checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class PathModelOutput:
    """Output returned by ``ParallelPathTransformer``."""

    logits: torch.Tensor
    valid_mask: torch.Tensor
    source_context: torch.Tensor
    projected: torch.Tensor | None = None

    @property
    def probabilities(self) -> torch.Tensor:
        return torch.sigmoid(self.logits)

    @property
    def actions(self) -> torch.Tensor:
        """Return ACTIVE=1 / SKIP=0 actions, with invalid positions zeroed."""
        return ((self.logits >= 0) & self.valid_mask).to(torch.long)


class _RouteConditionedActionHead(nn.Module):
    """Shared feature projection with a dedicated affine readout per route."""

    def __init__(self, d_model: int, num_route_layers: int, dropout: float) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.route_weight = nn.Parameter(torch.empty(num_route_layers, d_model))
        self.route_bias = nn.Parameter(torch.zeros(num_route_layers))
        nn.init.normal_(self.route_weight, mean=0.0, std=d_model**-0.5)

    def forward(self, hidden: torch.Tensor, route_positions: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 3 or route_positions.shape != hidden.shape[:2]:
            raise ValueError("hidden must be [B,H,D] and route_positions must be [B,H]")
        return self.readout(self.projection(hidden), route_positions)

    def readout(self, projected: torch.Tensor, route_positions: torch.Tensor) -> torch.Tensor:
        safe_route = route_positions.to(torch.long).clamp_min(0)
        weights = self.route_weight[safe_route]
        biases = self.route_bias[safe_route]
        return (projected * weights).sum(dim=-1) + biases


class ParallelPathTransformer(nn.Module):
    """Shared Forecast backbone: parallel suffix predictor with causal latent rollout.

    Default paper presets (see ``build_forecast``):
      - Head branch (i < floor(R/2)): d_model=128, num_layers=2, nhead=4, dropout=0.1
      - Tail branch (i >= floor(R/2)): d_model=96, num_layers=1, nhead=4, dropout=0.1
    """

    protocol = "parallel_suffix"
    architecture_variant = "source_conditioned_causal_latent_rollout_route_head_v4"

    def __init__(
        self,
        input_dim: int,
        num_route_layers: int,
        max_horizon: int | None = None,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        source_conditioned: bool = True,
    ) -> None:
        super().__init__()
        if max_horizon is None:
            max_horizon = num_route_layers
        if input_dim < 1 or num_route_layers < 1 or max_horizon < 1:
            raise ValueError("input_dim, num_route_layers, and max_horizon must be positive")
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        if num_layers < 0:
            raise ValueError("num_layers must be nonnegative")

        self.input_dim = int(input_dim)
        self.num_route_layers = int(num_route_layers)
        self.max_horizon = int(max_horizon)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.source_conditioned = bool(source_conditioned)

        self.source_norm = nn.LayerNorm(self.input_dim)
        self.source_projection = nn.Sequential(
            nn.Linear(self.input_dim, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.route_embedding = nn.Embedding(self.num_route_layers, self.d_model)
        self.relative_embedding = nn.Embedding(self.max_horizon, self.d_model)
        self.remaining_embedding = nn.Embedding(self.max_horizon + 1, self.d_model)

        if self.source_conditioned:
            self.future_film = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.d_model * 2),
            )
            self.future_context = nn.Linear(self.d_model, self.d_model)
            self.future_condition_norm = nn.LayerNorm(self.d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.latent_rollout = (
            nn.TransformerEncoder(layer, num_layers=self.num_layers)
            if self.num_layers > 0
            else None
        )
        if self.latent_rollout is not None:
            self.latent_rollout.enable_nested_tensor = False
            self.latent_rollout.use_nested_tensor = False
            self.latent_rollout.mask_check = False

        self.action_head = _RouteConditionedActionHead(
            self.d_model,
            self.num_route_layers,
            dropout,
        )

    def _validate_inputs(
        self,
        source_feature: torch.Tensor,
        route_positions: torch.Tensor,
        remaining_horizon: torch.Tensor,
    ) -> torch.Tensor:
        if source_feature.ndim != 2 or source_feature.shape[-1] != self.input_dim:
            raise ValueError(
                f"source_feature must be [B,{self.input_dim}], got {tuple(source_feature.shape)}"
            )
        if route_positions.ndim != 2 or route_positions.shape[1] != self.max_horizon:
            raise ValueError(
                f"route_positions must be [B,{self.max_horizon}], got {tuple(route_positions.shape)}"
            )
        if remaining_horizon.ndim == 0:
            remaining_horizon = remaining_horizon.expand(source_feature.shape[0])
        if remaining_horizon.ndim != 1 or remaining_horizon.shape[0] != source_feature.shape[0]:
            raise ValueError("remaining_horizon must be scalar or [B]")
        if torch.any(remaining_horizon < 1) or torch.any(remaining_horizon > self.max_horizon):
            raise ValueError("remaining_horizon values must be in [1, max_horizon]")
        if torch.any(route_positions < -1) or torch.any(route_positions >= self.num_route_layers):
            raise ValueError("route_positions must contain -1 padding or valid route indices")
        valid_mask = route_positions >= 0
        expected = torch.arange(self.max_horizon, device=route_positions.device).unsqueeze(0)
        expected = expected < remaining_horizon.to(route_positions.device).unsqueeze(1)
        if not torch.equal(valid_mask, expected):
            raise ValueError("route_positions padding must match remaining_horizon")
        return valid_mask

    def _tokens(
        self,
        source_feature: torch.Tensor,
        route_positions: torch.Tensor,
        remaining_horizon: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_mask = self._validate_inputs(source_feature, route_positions, remaining_horizon)
        remaining_horizon = remaining_horizon.to(source_feature.device, dtype=torch.long)
        route_positions = route_positions.to(source_feature.device, dtype=torch.long)
        relative = torch.arange(self.max_horizon, device=source_feature.device).unsqueeze(0)
        relative = relative.expand(source_feature.shape[0], -1)
        safe_route = route_positions.clamp_min(0)
        source_context = self.source_projection(self.source_norm(source_feature))
        source_context = source_context + self.remaining_embedding(remaining_horizon)
        future_tokens = (
            self.route_embedding(safe_route)
            + self.relative_embedding(relative)
            + self.remaining_embedding(remaining_horizon).unsqueeze(1)
        )
        future_tokens = future_tokens.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        return source_context, future_tokens, valid_mask

    def _condition_future_tokens(
        self,
        source_context: torch.Tensor,
        future_tokens: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not self.source_conditioned:
            return future_tokens
        gamma, beta = self.future_film(source_context).chunk(2, dim=-1)
        conditioned = (
            (1.0 + gamma.unsqueeze(1)) * future_tokens
            + beta.unsqueeze(1)
            + self.future_context(source_context).unsqueeze(1)
        )
        return self.future_condition_norm(conditioned).masked_fill(~valid_mask.unsqueeze(-1), 0.0)

    def forward(
        self,
        source_feature: torch.Tensor,
        route_positions: torch.Tensor,
        remaining_horizon: torch.Tensor,
    ) -> PathModelOutput:
        source_context, future_tokens, valid_mask = self._tokens(
            source_feature, route_positions, remaining_horizon
        )
        future_tokens = self._condition_future_tokens(source_context, future_tokens, valid_mask)
        tokens = torch.cat([source_context.unsqueeze(1), future_tokens], dim=1)
        padding = torch.cat(
            [torch.zeros((tokens.shape[0], 1), dtype=torch.bool, device=tokens.device), ~valid_mask],
            dim=1,
        )
        causal_mask = torch.triu(
            torch.ones((tokens.shape[1], tokens.shape[1]), dtype=torch.bool, device=tokens.device),
            diagonal=1,
        )
        if self.latent_rollout is None:
            encoded = tokens
        else:
            encoded = self.latent_rollout(
                tokens,
                mask=causal_mask,
                src_key_padding_mask=padding,
                is_causal=True,
            )
        projected = self.action_head.projection(encoded[:, 1:])
        logits = self.action_head.readout(projected, route_positions)
        return PathModelOutput(logits, valid_mask, source_context, projected)


def choose_prefix_length(
    prefix_risk: torch.Tensor,
    valid_mask: torch.Tensor,
    tau: float,
    *,
    max_k: int | None = None,
) -> torch.Tensor:
    """Choose the longest valid contiguous prefix with ``prefix_risk <= tau``."""
    if prefix_risk.shape != valid_mask.shape or prefix_risk.ndim != 2:
        raise ValueError("prefix_risk and valid_mask must be [B,H]")
    if tau < 0.0 or tau > 1.0:
        raise ValueError("tau must be in [0, 1]")
    lengths = valid_mask.sum(dim=1).to(torch.long)
    if max_k is not None:
        if max_k < 0:
            raise ValueError("max_k must be nonnegative")
        lengths = lengths.clamp_max(int(max_k))
    accepted = (prefix_risk <= float(tau)) & torch.isfinite(prefix_risk) & valid_mask
    accepted = accepted.to(torch.long).cumprod(dim=1).to(torch.bool)
    positions = torch.arange(prefix_risk.shape[1], device=prefix_risk.device).unsqueeze(0) + 1
    accepted = accepted & (positions <= lengths.unsqueeze(1))
    return torch.where(accepted, positions, torch.zeros_like(positions)).amax(dim=1)


def mask_hidden_features(
    x: torch.Tensor,
    dropout_p: float = 0.5,
    keep_last_action_col: bool = True,
) -> torch.Tensor:
    """Apply dropout to hidden-state features while keeping the appended action bit."""
    if not dropout_p:
        return x
    if not keep_last_action_col:
        return F.dropout(x, p=dropout_p)
    return torch.cat((F.dropout(x[:, :-1], p=dropout_p), x[:, -1:]), dim=1)


def build_forecast(
    input_dim: int,
    num_route_layers: int,
    branch: str = "head",
    **overrides,
) -> ParallelPathTransformer:
    """Instantiate a Forecast model with paper Table 1 defaults."""
    if branch == "head":
        cfg = dict(d_model=128, num_layers=2, nhead=4, dropout=0.1)
    elif branch == "tail":
        cfg = dict(d_model=96, num_layers=1, nhead=4, dropout=0.1)
    else:
        raise ValueError(f"branch must be 'head' or 'tail', got {branch!r}")
    cfg.update(overrides)
    return ParallelPathTransformer(
        input_dim=input_dim,
        num_route_layers=num_route_layers,
        max_horizon=overrides.pop("max_horizon", num_route_layers),
        **{k: v for k, v in cfg.items() if k != "max_horizon"},
    )
