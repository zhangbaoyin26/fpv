"""Shared Forecast and Verify for the joint FPV study (Appendices A and F)."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .models import ParallelPathTransformer, choose_prefix_length

BRANCHES = ("head", "tail")
FORMAT = "joint_fpv_six_v1"


def forecast_from_config(config):
    # Research checkpoints also contain the architecture's descriptive name.
    config = dict(config)
    config.pop("architecture_variant", None)
    return ParallelPathTransformer(**config)


class JointBranch(nn.Module):
    """One causal Forecast pass with a second readout on the same projection."""

    def __init__(self, forecast: ParallelPathTransformer, temperatures):
        super().__init__()
        self.forecast = forecast
        self.verify = nn.Linear(forecast.d_model, 1)
        nn.init.normal_(self.verify.weight, std=0.002)
        nn.init.zeros_(self.verify.bias)
        self.register_buffer("temperature", torch.as_tensor(temperatures, dtype=torch.float32))

    def forward(self, source, routes, remaining):
        """Return future action logits, prefix-risk logits and validity, all [B,R-1]."""
        prediction = self.forecast(source, routes, remaining)
        z = prediction.logits[:, 1:].float()
        valid = prediction.valid_mask[:, 1:]
        h = prediction.projected[:, 1:]
        local = self.verify(h).squeeze(-1).float() - z.abs() / self.temperature[1:]
        risk = local.masked_fill(~valid, -torch.inf).cummax(dim=1).values
        return z, risk.masked_fill(~valid, 0), valid


class JointFPV(nn.Module):
    """Both branches train together. At inference, the frontier selects one branch."""

    def __init__(self, forecasts, temperatures):
        super().__init__()
        self.branches = nn.ModuleDict({
            name: JointBranch(forecasts[name], temperatures[name]) for name in BRANCHES
        })

    def forward(self, batches):
        """Concatenate the branch batches in Head, Tail order for a single loss."""
        outputs = [self.branches[b](*batches[b]) for b in BRANCHES if b in batches]
        return tuple(torch.cat(parts) for parts in zip(*outputs))

    @torch.inference_mode()
    def predict(self, source, routes, remaining):
        """Dispatch mixed frontiers, preserving input order, excluding the source."""
        frontier = routes[:, 0]
        n = routes.size(1)
        z = torch.zeros_like(routes[:, 1:], dtype=torch.float32)
        scores = torch.zeros_like(z)
        valid = torch.zeros_like(z, dtype=torch.bool)
        for name, branch in self.branches.items():
            rows = (frontier < n - 1) & ((frontier < n // 2) == (name == "head"))
            if rows.any():
                x = source[rows].to(next(branch.parameters()).dtype)
                logits, risk, mask = branch(x, routes[rows], remaining[rows])
                z[rows] = logits
                scores[rows] = risk.sigmoid().masked_fill(~mask, 0)
                valid[rows] = mask
        return z, scores, valid


def joint_objective(z, risk, valid, native):
    """Eq. (9) on eligible starts only. All inputs exclude the current action."""
    error = ((z.detach() >= 0) != native.bool()) & valid
    prefix = error.cumsum(1) > 0
    first = prefix & ~F.pad(prefix[:, :-1], (1, 0), value=False)
    distance = torch.arange(1, z.size(1) + 1, device=z.device, dtype=z.dtype)
    weights = valid / distance
    bce = F.binary_cross_entropy_with_logits
    action = ((bce(z, native.float(), reduction="none") * weights).sum(1) / weights.sum(1)).mean()
    length = valid.sum(1)
    verify = ((bce(risk, prefix.float(), reduction="none") * valid).sum(1) / length).mean()

    # Soft acceptance at training cutoffs. Their values are independent of deployment budgets.
    grid = torch.arange(1, 20, device=z.device, dtype=z.dtype) / 20
    accept = ((grid - risk.sigmoid().unsqueeze(-1)) / 0.04).sigmoid()
    correct = (accept * (valid & ~error).unsqueeze(-1)).sum(1) / length[:, None]
    excess = (accept * first.unsqueeze(-1)).sum(1) - grid * accept[:, 0]
    utility = (excess - correct).mean()
    return dict(total=action + 0.15 * verify + 0.05 * utility,
                forecast=action, verify=verify, utility=utility,
                correct_prefix=(valid & ~prefix).float().sum(1).mean())


def load_joint(path: str | Path, device="cpu"):
    """Restore a portable joint bundle, including its temperatures and policy table."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT:
        raise ValueError("Expected a joint FPV bundle")
    state = payload.pop("state_dict")
    forecasts = {b: forecast_from_config(c) for b, c in payload["architectures"].items()}
    temperatures = {b: state[f"branches.{b}.temperature"] for b in BRANCHES}
    net = JointFPV(forecasts, temperatures)
    net.load_state_dict(state)
    net.to(device).eval()
    if torch.device(device).type == "cuda":
        for branch in net.branches.values():
            branch.forecast.bfloat16()
            branch.verify.bfloat16()
    return net, payload


@torch.inference_mode()
def select(net, config, source, routes, remaining, frontier, budget):
    """Select with a calibrated percentage budget. Inputs include the scaled source action."""
    if not torch.equal(frontier, routes[:, 0]):
        raise ValueError("Each frontier must match the first route of its suffix")
    tau = config["thresholds"][str(budget)]
    logits, scores, valid = net.predict(source, routes, remaining)
    return (logits >= 0) & valid, scores, choose_prefix_length(scores, valid, tau)
