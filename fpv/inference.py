"""Pure-PyTorch inference service and multi-step commit controller for FPV."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .joint import load_joint
from .models import (
    ParallelPathTransformer,
    PrefixRiskConfig,
    PrefixRiskTransformer,
    choose_prefix_length,
)


@dataclass(frozen=True)
class CommitDecision:
    """Decision emitted at a routed frontier layer."""

    frontier_route_index: int
    accepted_k: int
    actions: tuple[int, ...]
    risks: tuple[float, ...]
    tau: float | None
    used_native_fallback: bool


class CommitBuffer:
    """FIFO buffer holding accepted ``(route_index, action)`` pairs."""

    def __init__(self) -> None:
        self._items: deque[tuple[int, int]] = deque()

    def __len__(self) -> int:
        return len(self._items)

    def push(self, route_indices: torch.Tensor, actions: torch.Tensor, length: int) -> None:
        if route_indices.ndim != 1 or actions.ndim != 1:
            raise ValueError("route_indices and actions must be 1-D")
        if length < 0 or length > route_indices.numel() or length > actions.numel():
            raise ValueError("invalid commit length")
        self._items.extend((int(route_indices[i]), int(actions[i])) for i in range(length))

    def pop(self) -> tuple[int, int]:
        if not self._items:
            raise IndexError("commit buffer is empty")
        return self._items.popleft()

    def clear(self) -> None:
        self._items.clear()


class DynamicCommitController:
    """Stateful controller for multi-step path commitment and Native fallback.

    At a routed frontier ``i``, ``decide()`` selects the longest contiguous
    prefix of predicted actions with ``prefix_risk <= tau`` and pushes them into
    the buffer. Subsequent layers call ``consume()`` to obtain either a
    committed action (``0`` = SKIP, ``1`` = ACTIVE) or ``-1`` (Native fallback).
    """

    def __init__(self, route_layers: tuple[int, ...] | list[int]) -> None:
        self.route_layers = tuple(int(v) for v in route_layers)
        if not self.route_layers:
            raise ValueError("route_layers must not be empty")
        self.frontier_route_index = 0
        self.buffer = CommitBuffer()
        self.forecast_calls = 0
        self.verify_calls = 0
        self.native_fallbacks = 0

    @property
    def remaining_horizon(self) -> int:
        return len(self.route_layers) - self.frontier_route_index

    def decide(
        self,
        predicted_actions: torch.Tensor,
        prefix_risk: torch.Tensor,
        tau: float | None,
        *,
        max_k: int | None = None,
    ) -> CommitDecision:
        if len(self.buffer):
            raise RuntimeError("cannot make a new decision while commit buffer is non-empty")
        actions = predicted_actions.reshape(1, -1).to(torch.long)
        risks = prefix_risk.reshape(1, -1).to(torch.float32)
        if actions.shape != risks.shape:
            raise ValueError("predicted_actions and prefix_risk must have the same shape")
        expected = self.remaining_horizon
        if actions.shape[1] != expected:
            raise ValueError(f"expected suffix length {expected}, got {actions.shape[1]}")
        valid = torch.ones_like(actions, dtype=torch.bool)
        accepted = 0 if tau is None else int(choose_prefix_length(risks, valid, tau, max_k=max_k)[0])
        route_indices = torch.arange(
            self.frontier_route_index,
            self.frontier_route_index + expected,
            dtype=torch.long,
        )
        self.buffer.push(route_indices, actions[0], accepted)
        self.forecast_calls += 1
        self.verify_calls += 1
        return CommitDecision(
            frontier_route_index=self.frontier_route_index,
            accepted_k=accepted,
            actions=tuple(int(v) for v in actions[0, :accepted]),
            risks=tuple(float(v) for v in risks[0]),
            tau=None if tau is None else float(tau),
            used_native_fallback=(accepted == 0),
        )

    def consume(self) -> tuple[int, int]:
        """Consume one routed layer decision; returns ``(route_idx, action|-1)``."""
        if len(self.buffer):
            route_index, action = self.buffer.pop()
        else:
            if self.frontier_route_index >= len(self.route_layers):
                raise StopIteration("all routed blocks have been consumed")
            route_index, action = self.frontier_route_index, -1
            self.native_fallbacks += 1
        if route_index != self.frontier_route_index:
            raise RuntimeError(
                f"buffer route index {route_index} does not match frontier {self.frontier_route_index}"
            )
        self.frontier_route_index += 1
        return route_index, action


class ParallelPathRiskInference(nn.Module):
    """Joint Forecast + Verify forward pass with monotonic prefix-risk gating.

    Returns ``(path_logits, path_actions, prefix_risk, accepted_length)``.
    When ``verify.config.exclude_source_action=True``, position 0 is assigned
    risk ``0.0`` (sentinel ``-inf`` logit) because the current frontier's native
    action is already known; consequently, committed *future* actions occupy
    indices ``1 .. accepted_length - 1`` (i.e. ``future_k = max(accepted_k - 1, 0)``).
    """

    def __init__(self, forecast: ParallelPathTransformer, verify: PrefixRiskTransformer) -> None:
        super().__init__()
        if not isinstance(forecast, ParallelPathTransformer):
            raise TypeError("forecast must be a ParallelPathTransformer")
        if not isinstance(verify, PrefixRiskTransformer):
            raise TypeError("verify must be a PrefixRiskTransformer")
        self.frm = forecast.eval()
        self.risk = verify.eval()
        self.exclude_source_action = verify.config.exclude_source_action
        for encoder in (self.frm.latent_rollout, self.risk.encoder):
            if encoder is None:
                continue
            if hasattr(encoder, "enable_nested_tensor"):
                encoder.enable_nested_tensor = False
            if hasattr(encoder, "use_nested_tensor"):
                encoder.use_nested_tensor = False
            if hasattr(encoder, "mask_check"):
                encoder.mask_check = False
        max_horizon = int(forecast.max_horizon)
        device = next(forecast.parameters()).device
        self.register_buffer(
            "relative_positions",
            torch.arange(max_horizon, dtype=torch.long, device=device).unsqueeze(0),
            persistent=False,
        )
        self.register_buffer(
            "causal_mask",
            torch.triu(
                torch.ones(max_horizon + 1, max_horizon + 1, dtype=torch.bool, device=device),
                diagonal=1,
            ),
            persistent=False,
        )

    def forward(
        self,
        source_feature: torch.Tensor,
        route_positions: torch.Tensor,
        remaining_horizon: torch.Tensor,
        frontier_route_index: torch.Tensor,
        tau: float = 0.1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_mask = route_positions >= 0
        remaining = remaining_horizon.to(device=source_feature.device, dtype=torch.long)
        if remaining.ndim == 0:
            remaining = remaining.expand(source_feature.shape[0])
        route_positions = route_positions.to(device=source_feature.device, dtype=torch.long)
        frontier = frontier_route_index.to(device=source_feature.device, dtype=torch.long)
        seq_len = route_positions.shape[1]

        # Forecast forward (causal latent rollout).
        safe_route = route_positions.clamp_min(0)
        source_context = self.frm.source_projection(self.frm.source_norm(source_feature))
        source_context = source_context + self.frm.remaining_embedding(remaining)
        relative = self.relative_positions[:, :seq_len]
        future_tokens = (
            self.frm.route_embedding(safe_route)
            + self.frm.relative_embedding(relative)
            + self.frm.remaining_embedding(remaining).unsqueeze(1)
        )
        future_tokens = future_tokens.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        future_tokens = self.frm._condition_future_tokens(source_context, future_tokens, valid_mask)
        tokens = torch.cat((source_context.unsqueeze(1), future_tokens), dim=1)
        padding_mask = torch.cat(
            (torch.zeros((tokens.shape[0], 1), dtype=torch.bool, device=tokens.device), ~valid_mask),
            dim=1,
        )
        causal_mask = self.causal_mask[: seq_len + 1, : seq_len + 1]
        if self.frm.latent_rollout is None:
            encoded = tokens
        else:
            encoded = self.frm.latent_rollout(
                tokens,
                mask=causal_mask,
                src_key_padding_mask=padding_mask,
                is_causal=True,
            )
        path_logits = self.frm.action_head(encoded[:, 1:], route_positions)
        path_actions = ((path_logits >= 0) & valid_mask).to(torch.long)

        # Verify forward (non-decreasing prefix risk via cummax).
        risk_actions = path_actions.clamp(0, 1)
        risk_context = self.risk.source_projection(self.risk.source_norm(source_feature))
        risk_context = risk_context + self.risk.frontier_embedding(frontier)
        if self.risk.predictor_context_projection is not None:
            risk_context = risk_context + self.risk.predictor_context_projection(source_context.detach())
        risk_tokens = (
            self.risk.route_embedding(safe_route)
            + self.risk.action_embedding(risk_actions)
            + self.risk.relative_embedding(relative)
            + risk_context.unsqueeze(1)
        )
        if self.risk.action_confidence_projection is not None:
            risk_tokens = risk_tokens + self.risk.action_confidence_projection(
                path_logits.to(risk_tokens.dtype).unsqueeze(-1)
            )
        risk_tokens = risk_tokens.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        risk_encoded = self.risk.encoder(risk_tokens, src_key_padding_mask=~valid_mask)
        risk_logits = self.risk.hazard_head(risk_encoded).squeeze(-1)

        if self.risk.config.exclude_source_action:
            risk_logits = torch.cat(
                (torch.full_like(risk_logits[:, :1], -float("inf")), risk_logits[:, 1:]),
                dim=1,
            )
        risk_probs = torch.sigmoid(risk_logits.float())
        if self.risk.config.risk_target == "first_error_hazard":
            hazard = risk_probs.masked_fill(~valid_mask, 0.0)
            prefix_risk = (1.0 - torch.cumprod(1.0 - hazard, dim=1)).masked_fill(~valid_mask, 0.0)
        elif self.risk.config.risk_target == "action_error":
            probs = risk_probs.masked_fill(~valid_mask, 0.0)
            counts = valid_mask.to(probs.dtype).cumsum(dim=1).clamp_min(1.0)
            prefix_risk = torch.cummax(probs.cumsum(dim=1) / counts, dim=1).values.masked_fill(
                ~valid_mask, 0.0
            )
        else:  # "prefix_any_error" (paper default)
            prefix_risk = torch.cummax(risk_probs, dim=1).values.masked_fill(~valid_mask, 0.0)

        accepted_length = choose_prefix_length(prefix_risk, valid_mask, tau)
        return path_logits, path_actions, prefix_risk, accepted_length


def _load_forecast_ckpt(path: str | Path, device: torch.device, dtype: torch.dtype):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = dict(payload["model_config"])
    model = ParallelPathTransformer(**cfg)
    model.load_state_dict(payload["state_dict"])
    model = model.to(device=device, dtype=dtype).eval()
    return model, payload


def _load_verify_ckpt(path: str | Path, device: torch.device, dtype: torch.dtype):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    rcfg_dict = dict(payload["risk_config"])
    if "prefix_temperatures" in rcfg_dict:
        rcfg_dict["prefix_temperatures"] = tuple(rcfg_dict["prefix_temperatures"])
    model = PrefixRiskTransformer(PrefixRiskConfig(**rcfg_dict))
    model.load_state_dict(payload["state_dict"])
    model = model.to(device=device, dtype=dtype).eval()
    return model, payload


class _JointRunner(nn.Module):
    """Adapt future-only joint outputs to the controller's source-inclusive convention."""

    exclude_source_action = True

    def __init__(self, branch):
        super().__init__()
        self.branch = branch

    @property
    def frm(self):
        return self.branch.forecast

    def forward(self, source, routes, remaining, frontier, *, tau):
        z, risk, valid = self.branch(source, routes, remaining)
        scores = risk.sigmoid().masked_fill(~valid, 0)
        future = choose_prefix_length(scores, valid, tau)
        known = source[:, -1:] > 0
        actions = torch.cat((known, (z >= 0) & valid), 1).long()
        zero = torch.zeros_like(source[:, :1], dtype=torch.float32)
        return torch.cat((zero, z), 1), actions, torch.cat((zero, scores), 1), future + 1


class FPVInferenceService:
    """High-level inference service routing Head and Tail FPV branches.

    Frontiers ``i < floor(R/2)`` are served by the Head branch; frontiers
    ``i >= floor(R/2)`` are served by the Tail branch (or Head if no Tail
    branch is supplied).
    """

    def __init__(
        self,
        head: ParallelPathRiskInference | _JointRunner,
        route_layers: tuple[int, ...] | list[int],
        tail: ParallelPathRiskInference | _JointRunner | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.head = head.eval()
        self.tail = tail.eval() if tail is not None else head.eval()
        self.route_layers = tuple(int(v) for v in route_layers)
        self.num_route_layers = len(self.route_layers)
        self.split_index = self.num_route_layers // 2
        self.default_tau = 0.2
        self.source_action_scales = None
        param = next(self.head.parameters())
        self.device = torch.device(device) if device is not None else param.device
        self.dtype = dtype if dtype is not None else param.dtype

    @classmethod
    def from_joint(cls, checkpoint: str | Path, *, budget: int, device="cpu"):
        """Load a calibrated joint checkpoint and select an integer percentage budget."""
        net, config = load_joint(checkpoint, device)
        if str(budget) not in config["thresholds"]:
            raise ValueError(f"No calibrated threshold for budget {budget}%")
        service = cls(_JointRunner(net.branches["head"]), config["route_layers"],
                      _JointRunner(net.branches["tail"]))
        service.default_tau = config["thresholds"][str(budget)]
        service.source_action_scales = config["source_action_scales"]
        return service

    @classmethod
    def from_checkpoints(
        cls,
        head_forecast_path: str | Path,
        head_verify_path: str | Path,
        tail_forecast_path: str | Path | None = None,
        tail_verify_path: str | Path | None = None,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "FPVInferenceService":
        dev = torch.device(device)
        if dev.type == "cpu" and dtype == torch.bfloat16:
            dtype = torch.float32
        head_frm, head_meta = _load_forecast_ckpt(head_forecast_path, dev, dtype)
        head_risk, _ = _load_verify_ckpt(head_verify_path, dev, dtype)
        head = ParallelPathRiskInference(head_frm, head_risk).eval()

        tail = None
        if tail_forecast_path is not None and tail_verify_path is not None:
            tail_frm, _ = _load_forecast_ckpt(tail_forecast_path, dev, dtype)
            tail_risk, _ = _load_verify_ckpt(tail_verify_path, dev, dtype)
            tail = ParallelPathRiskInference(tail_frm, tail_risk).eval()
        elif (tail_forecast_path is None) != (tail_verify_path is None):
            raise ValueError("tail_forecast_path and tail_verify_path must both be provided or omitted")

        return cls(head=head, route_layers=head_meta["route_layers"], tail=tail, device=dev, dtype=dtype)

    def select_branch(self, frontier_route_index: int) -> tuple[str, ParallelPathRiskInference | _JointRunner]:
        if not 0 <= frontier_route_index < self.num_route_layers:
            raise ValueError(
                f"frontier_route_index must be in [0, {self.num_route_layers - 1}], got {frontier_route_index}"
            )
        if frontier_route_index < self.split_index:
            return "head", self.head
        return "tail", self.tail

    @torch.inference_mode()
    def predict_frontier(
        self,
        source_feature: torch.Tensor,
        frontier_route_index: int,
        tau: float | None = None,
    ) -> dict[str, torch.Tensor | int | str]:
        """Predict candidate suffix actions, monotonic risk, and accepted length.

        Parameters
        ----------
        source_feature:
            Tensor of shape ``[B, input_dim]`` or ``[input_dim]``.
        frontier_route_index:
            Zero-based index into ``self.route_layers`` (``0 .. R-1``).
        tau:
            Calibrated prefix-risk threshold in ``[0, 1]``.

        Notes
        -----
        When ``exclude_source_action=True``, index 0 corresponds to the current
        frontier (already routed natively, sentinel risk ``0.0``), so
        ``future_k = max(accepted_k - 1, 0)`` newly predicted actions are safe
        to commit at indices ``1 .. accepted_k - 1``.
        """
        tau = self.default_tau if tau is None else tau
        branch_name, runner = self.select_branch(frontier_route_index)
        x = source_feature.unsqueeze(0) if source_feature.ndim == 1 else source_feature
        if x.ndim != 2:
            raise ValueError("source_feature must be [input_dim] or [B, input_dim]")
        bsz = x.shape[0]
        x = x.to(device=self.device, dtype=self.dtype)

        rem = self.num_route_layers - frontier_route_index
        route_positions = torch.full((bsz, self.num_route_layers), -1, dtype=torch.long, device=self.device)
        route_positions[:, :rem] = torch.arange(
            frontier_route_index, self.num_route_layers, dtype=torch.long, device=self.device
        )
        remaining_horizon = torch.full((bsz,), rem, dtype=torch.long, device=self.device)
        frontier = torch.full((bsz,), frontier_route_index, dtype=torch.long, device=self.device)

        logits, actions, prefix_risk, accepted_k = runner(x, route_positions, remaining_horizon, frontier, tau=tau)
        exclude_src = runner.exclude_source_action
        future_k = (accepted_k - 1).clamp_min(0) if exclude_src else accepted_k

        return {
            "branch": branch_name,
            "logits": logits[:, :rem],
            "actions": actions[:, :rem],
            "prefix_risk": prefix_risk[:, :rem],
            "accepted_k": accepted_k,
            "future_k": future_k,
            "future_actions": actions[:, 1:rem] if exclude_src else actions[:, :rem],
        }

    def new_controller(self) -> DynamicCommitController:
        """Create a fresh ``DynamicCommitController`` for one decoding token."""
        return DynamicCommitController(self.route_layers)

    def decide_token_step(
        self,
        controller: DynamicCommitController,
        source_feature: torch.Tensor,
        tau: float | None = None,
        *,
        max_k: int | None = None,
    ) -> CommitDecision:
        """Run Forecast + Verify at ``controller.frontier_route_index`` and commit."""
        tau = self.default_tau if tau is None else tau
        out = self.predict_frontier(source_feature, controller.frontier_route_index, tau)
        return controller.decide(
            predicted_actions=out["actions"][0],
            prefix_risk=out["prefix_risk"][0],
            tau=tau,
            max_k=max_k,
        )
