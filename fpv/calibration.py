"""Temperature scaling and calibrated risk-threshold selection (no scipy dependency)."""

from __future__ import annotations

import math
from statistics import NormalDist

import torch

from .models import choose_prefix_length


def fit_temperatures(
    logits: torch.Tensor,
    native_actions: torch.Tensor,
    valid_mask: torch.Tensor,
) -> list[float]:
    """Fit 3-band inverse temperatures by convex BCE minimization.

    Uses three horizon bands matching the paper: ``d == 1``, ``2 <= d <= 3``,
    and ``d >= 4``, weighted by ``1/d``. Index 0 (known source action) keeps
    temperature ``1.0``.
    """
    logits_cpu = logits.detach().cpu()
    actions_cpu = native_actions.detach().cpu()
    mask_cpu = valid_mask.detach().cpu().bool()

    horizon = logits_cpu.size(1)
    depth = torch.arange(horizon)
    temps = torch.ones(horizon, dtype=torch.float32)

    for band in (depth == 1, (depth >= 2) & (depth <= 3), depth >= 4):
        idx = mask_cpu & band
        if not idx.any():
            continue
        z = logits_cpu[idx].double()
        y = actions_cpu[idx].double()
        w = 1.0 / depth.expand_as(logits_cpu)[idx].double()
        if not z.numel() or not z.abs().any():
            continue
        low, high = 0.5, 2.0
        for _ in range(32):
            mid = 0.5 * (low + high)
            grad = (w * z * (torch.sigmoid(mid * z) - y)).sum()
            if grad > 0:
                high = mid
            else:
                low = mid
        temps[band] = 2.0 / (low + high)
    return temps.tolist()


def wilson_upper_bound(errors: float, count: float, confidence: float = 0.95) -> float:
    """One-sided Wilson score upper bound for a binomial error rate."""
    if count <= 0:
        return 1.0
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    z = NormalDist().inv_cdf(confidence)
    p = errors / count
    z2 = z * z
    denom = 1.0 + z2 / count
    center = p + z2 / (2.0 * count)
    radius = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * count)) / count)
    return min(1.0, (center + radius) / denom)


def select_risk_threshold(
    prefix_risks: torch.Tensor,
    prefix_errors: torch.Tensor,
    valid_mask: torch.Tensor,
    budget: float,
    *,
    budget_scale: float = 0.85,
    min_accepted: int = 300,
    confidence: float = 0.95,
    grid_step: float = 0.005,
    exclude_source: bool = True,
) -> dict[str, float | int | bool]:
    """Select the largest risk threshold ``tau`` satisfying a calibrated budget.

    Evaluates candidate thresholds on a uniform grid in ``[0, 1]`` and picks the
    largest ``tau`` with at least ``min_accepted`` non-empty accepted prefixes
    whose one-sided Wilson upper bound on prefix error rate is at most
    ``budget_scale * budget``.
    """
    if prefix_risks.shape != prefix_errors.shape or prefix_risks.shape != valid_mask.shape:
        raise ValueError("prefix_risks, prefix_errors, and valid_mask must have the same shape")
    if not 0.0 <= budget <= 1.0:
        raise ValueError("budget must be in [0, 1]")
    if grid_step <= 0.0 or grid_step > 1.0:
        raise ValueError("grid_step must be in (0, 1]")

    risks = prefix_risks.detach().cpu().float()
    errors = prefix_errors.detach().cpu().float()
    mask = valid_mask.detach().cpu().bool()
    target = float(budget) * float(budget_scale)

    steps = max(1, int(round(1.0 / grid_step)))
    candidates = [i / steps for i in range(steps + 1)]
    best = dict(
        feasible=False,
        tau=0.0,
        accepted_paths=0,
        error_rate=0.0,
        upper_bound=1.0,
        mean_prefix_length=0.0,
        target_upper_bound=target,
    )

    row_idx = torch.arange(risks.size(0))
    for tau in candidates:
        k = choose_prefix_length(risks, mask, tau)
        if exclude_source:
            future_k = (k - 1).clamp_min(0)
            non_empty = future_k > 0
            count = int(non_empty.sum().item())
            if count == 0:
                continue
            errs = int((errors[row_idx[non_empty], k[non_empty] - 1] > 0.5).sum().item())
            mean_len = float(future_k[non_empty].float().mean().item())
        else:
            non_empty = k > 0
            count = int(non_empty.sum().item())
            if count == 0:
                continue
            errs = int((errors[row_idx[non_empty], k[non_empty] - 1] > 0.5).sum().item())
            mean_len = float(k[non_empty].float().mean().item())

        ub = wilson_upper_bound(errs, count, confidence=confidence)
        if count >= min_accepted and ub <= target:
            best = dict(
                feasible=True,
                tau=float(tau),
                accepted_paths=count,
                error_rate=errs / count,
                upper_bound=ub,
                mean_prefix_length=mean_len,
                target_upper_bound=target,
            )
    return best
