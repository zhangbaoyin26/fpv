"""Suffix-path trace containers for training, calibration, and offline validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch


@dataclass
class PathTraceBatch:
    """Padded suffix-path traces with one row per (sample, frontier) pair.

    Each row stores the input feature at a routed frontier layer (hidden state
    optionally concatenated with the known scalar current native action) and
    the contiguous remaining suffix of route indices and binary native actions.
    Invalid trailing positions are padded with ``route_positions = -1``,
    ``valid_mask = False``, and ``native_actions = 0``.
    """

    source_feature: torch.Tensor
    route_positions: torch.Tensor
    native_actions: torch.Tensor
    valid_mask: torch.Tensor
    sample_id: torch.Tensor
    frontier_route_index: torch.Tensor
    route_layers: tuple[int, ...]
    model_id: str = ""

    def __post_init__(self) -> None:
        self.route_layers = tuple(int(v) for v in self.route_layers)
        if self.source_feature.ndim != 2:
            raise ValueError("source_feature must be [records, input_dim]")
        records = self.source_feature.shape[0]
        if self.route_positions.shape != self.native_actions.shape or self.route_positions.shape != self.valid_mask.shape:
            raise ValueError("route_positions, native_actions, and valid_mask must have the same shape")
        if self.sample_id.shape != (records,) or self.frontier_route_index.shape != (records,):
            raise ValueError("sample_id and frontier_route_index must be [records]")
        if self.route_positions.shape[1] != len(self.route_layers):
            raise ValueError("path tensors must be padded to len(route_layers)")
        if len(set(self.route_layers)) != len(self.route_layers):
            raise ValueError("route_layers must contain unique layer indices")
        if not torch.equal(self.valid_mask, self.route_positions >= 0):
            raise ValueError("valid_mask must match -1 route position padding")
        if torch.any(self.native_actions[~self.valid_mask] != 0):
            raise ValueError("invalid native action padding must be zero")
        if torch.any((self.native_actions[self.valid_mask] < 0) | (self.native_actions[self.valid_mask] > 1)):
            raise ValueError("native actions must be binary (0 or 1)")
        if torch.any(self.frontier_route_index < 0) or torch.any(self.frontier_route_index >= len(self.route_layers)):
            raise ValueError("frontier_route_index is out of range")
        if not torch.equal(self.route_positions[:, 0], self.frontier_route_index):
            raise ValueError("suffix first route must match frontier_route_index")
        offsets = torch.arange(
            len(self.route_layers), dtype=torch.long, device=self.route_positions.device
        ).unsqueeze(0)
        expected_valid = offsets < (len(self.route_layers) - self.frontier_route_index).unsqueeze(1)
        expected_routes = self.frontier_route_index.unsqueeze(1) + offsets
        if not torch.equal(self.valid_mask, expected_valid):
            raise ValueError("valid suffix positions must form a contiguous remaining path")
        if not torch.equal(self.route_positions[expected_valid], expected_routes[expected_valid]):
            raise ValueError("suffix route positions must be ordered and contiguous")

    @property
    def remaining_horizon(self) -> torch.Tensor:
        return self.valid_mask.sum(dim=1).to(torch.long)

    @property
    def current_action(self) -> torch.Tensor:
        """Native action at the current frontier (index 0) for every trace row."""
        return self.native_actions[:, 0]

    def select(self, mask: torch.Tensor) -> "PathTraceBatch":
        mask = mask.to(torch.bool)
        return PathTraceBatch(
            source_feature=self.source_feature[mask],
            route_positions=self.route_positions[mask],
            native_actions=self.native_actions[mask],
            valid_mask=self.valid_mask[mask],
            sample_id=self.sample_id[mask],
            frontier_route_index=self.frontier_route_index[mask],
            route_layers=self.route_layers,
            model_id=self.model_id,
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "source_feature": self.source_feature,
                "route_positions": self.route_positions,
                "native_actions": self.native_actions,
                "valid_mask": self.valid_mask,
                "sample_id": self.sample_id,
                "frontier_route_index": self.frontier_route_index,
                "route_layers": self.route_layers,
                "model_id": self.model_id,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "PathTraceBatch":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        return cls(**payload)


def build_suffix_trace(
    source_features: torch.Tensor,
    native_actions: torch.Tensor,
    route_layers: Iterable[int],
    *,
    sample_id: int,
    model_id: str = "",
) -> PathTraceBatch:
    """Build suffix traces for all routed frontiers of a single decoding step."""
    if source_features.ndim != 2:
        raise ValueError("source_features must be [route_count, input_dim]")
    route_layers = tuple(int(v) for v in route_layers)
    route_count = len(route_layers)
    if source_features.shape[0] != route_count or native_actions.shape != (route_count,):
        raise ValueError("source_features and native_actions must match len(route_layers)")
    actions_1d = native_actions.to(torch.long).clamp(0, 1)
    route_positions = torch.full((route_count, route_count), -1, dtype=torch.long)
    actions = torch.zeros((route_count, route_count), dtype=torch.long)
    valid = torch.zeros((route_count, route_count), dtype=torch.bool)
    for frontier in range(route_count):
        length = route_count - frontier
        route_positions[frontier, :length] = torch.arange(frontier, route_count, dtype=torch.long)
        actions[frontier, :length] = actions_1d[frontier:]
        valid[frontier, :length] = True
    return PathTraceBatch(
        source_feature=source_features.float(),
        route_positions=route_positions,
        native_actions=actions,
        valid_mask=valid,
        sample_id=torch.full((route_count,), int(sample_id), dtype=torch.long),
        frontier_route_index=torch.arange(route_count, dtype=torch.long),
        route_layers=route_layers,
        model_id=model_id,
    )


def concat_traces(batches: Sequence[PathTraceBatch]) -> PathTraceBatch:
    """Concatenate multiple compatible ``PathTraceBatch`` instances."""
    if not batches:
        raise ValueError("batches must not be empty")
    first = batches[0]
    for b in batches[1:]:
        if b.route_layers != first.route_layers:
            raise ValueError("cannot concatenate traces with different route_layers")
        if b.source_feature.shape[1] != first.source_feature.shape[1]:
            raise ValueError("cannot concatenate traces with different input_dim")
    fields = (
        "source_feature",
        "route_positions",
        "native_actions",
        "valid_mask",
        "sample_id",
        "frontier_route_index",
    )
    return PathTraceBatch(
        **{k: torch.cat([getattr(b, k) for b in batches], dim=0) for k in fields},
        route_layers=first.route_layers,
        model_id=first.model_id,
    )
