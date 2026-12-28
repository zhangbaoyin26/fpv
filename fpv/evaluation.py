"""Calibration and held-out evaluation of joint FPV on native trajectories."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .calibration import wilson_upper_bound
from .trace import PathTraceBatch


@dataclass
class Predictions:
    # One row per eligible start. Columns index future actions only.
    score: np.ndarray
    error: np.ndarray
    valid: np.ndarray
    prompt: np.ndarray

    @property
    def prefix_error(self):
        return np.maximum.accumulate(self.error, axis=1)


@torch.inference_mode()
def predict_trace(net, config, trace: PathTraceBatch, batch_size=512):
    """Use the same branch batches and precision as the reference static sweep."""
    if tuple(config["route_layers"]) != trace.route_layers:
        raise ValueError("Trace and joint checkpoint use different routing layers")
    device = next(net.parameters()).device
    n = len(trace.route_layers)
    scales = torch.tensor(config["source_action_scales"])
    frontier = trace.frontier_route_index.long()
    horizon = trace.remaining_horizon
    scores, indices = [], []
    net.eval()
    for name, branch in net.branches.items():
        mask = (frontier < n-1) & ((frontier < n//2) == (name == "head"))
        for ids in mask.nonzero().flatten().split(batch_size):
            if not len(ids):
                continue
            x = trace.source_feature[ids].float()
            x[:, -1] = (2 * trace.current_action[ids].float() - 1) * scales[frontier[ids]]
            z, risk, valid = branch(x.to(device, next(branch.parameters()).dtype),
                                    trace.route_positions[ids].to(device), horizon[ids].to(device))
            error = ((z >= 0) != trace.native_actions[ids, 1:].to(device).bool()) & valid
            scores.append((risk.sigmoid().cpu(), error.cpu(), valid.cpu()))
            indices.append(ids)
    score, error, valid = (torch.cat(items).numpy() for items in zip(*scores))
    # collect_traces encodes each sample as prompt_index * 100000 + decode_step.
    ids = trace.sample_id[torch.cat(indices)].numpy() // 100000
    prompt = np.unique(ids, return_inverse=True)[1]
    return Predictions(score.astype(float), error, valid, prompt)


def bootstrap_weights(prompt, draws=2000, seed=20261226):
    n = int(prompt.max()) + 1
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=draws).astype(float)


def path_metrics(paths, errors, weights):
    """Two one-sided 95% bounds, both accounting for repeated starts within prompts."""
    count, wrong = int(paths.sum()), int(errors.sum())
    if not count:
        return dict(paths=0, errors=0, risk=None, upper=1.0)
    denom = weights @ paths
    rates = (weights @ errors)[denom > 0] / denom[denom > 0]
    bootstrap = float(np.quantile(rates, 0.95, method="higher"))
    effective = count**2 / float(paths.astype(float) @ paths)
    rate = wrong / count
    upper = max(bootstrap, wilson_upper_bound(rate * effective, effective))
    return dict(paths=count, errors=wrong, risk=rate, upper=upper)


def calibrate(pred: Predictions, min_paths=300):
    """Select by action yield on calibration prompts only. Skip unsupported budgets."""
    scores, valid, prompt = pred.score, pred.valid, pred.prompt
    weights = bootstrap_weights(prompt)
    grid = np.unique(np.r_[0., np.quantile(scores[valid], np.arange(201)/200, method="nearest"), 1.])
    bins = np.searchsorted(grid, scores)
    size = len(grid)

    def counts(ids, bucket):
        hist = np.bincount(ids * size + bucket, minlength=weights.shape[1] * size)
        return hist.reshape(-1, size).cumsum(1)

    # For monotone scores, a selected path is erroneous iff it includes its first mistake.
    first = pred.error & (pred.error.cumsum(1) == 1)
    paths = counts(prompt, bins[:, 0])
    errors = counts(np.broadcast_to(prompt[:, None], valid.shape)[first], bins[first])
    actions = np.bincount(bins[valid], minlength=size).cumsum() / len(prompt)
    curve = [dict(tau=float(t), actions=float(actions[i]),
                  **path_metrics(paths[:, i], errors[:, i], weights)) for i, t in enumerate(grid)]
    thresholds = {}
    for b in range(5, 100, 5):
        feasible = [r for r in curve if r["paths"] >= min_paths and r["upper"] <= 0.85 * b/100]
        if feasible:
            thresholds[str(b)] = max(feasible, key=lambda r: r["actions"])["tau"]
    thresholds["100"] = 1.0
    return thresholds, curve


def evaluate(pred: Predictions, thresholds, min_paths=300):
    """One row per budget. Rejections contribute zero actions to the per-start mean."""
    weights = bootstrap_weights(pred.prompt)

    def group(mask):
        return np.bincount(pred.prompt, weights=mask, minlength=weights.shape[1])

    rows = []
    for b in range(5, 101, 5):
        tau = thresholds.get(str(b))
        row = dict(budget=b, tau=tau, status="unsupported")
        if tau is not None:
            take = pred.valid & (pred.score <= tau)
            wrong = (take & pred.error).any(1)
            n = take.sum(1)
            metrics = path_metrics(group(n > 0), group(wrong), weights)
            passed = metrics["paths"] >= min_paths and metrics["upper"] <= b / 100
            row.update(**metrics, status="pass" if passed else "fail",
                       actions=float(n.mean()), nonempty=float((n > 0).mean()),
                       correct=float((take & ~pred.error).sum(1).mean()),
                       clean=float((n * ~wrong).mean()))
        rows.append(row)
    return rows


def matched_auc(pred: Predictions, lengths=(1, 2, 3, 4, 6, 8)):
    """Rank prefix errors on identical starts at every horizon, giving ties half credit."""
    if max(lengths) > pred.valid.shape[1]:
        return {}
    same = pred.valid[:, max(lengths)-1]
    labels = pred.prefix_error
    result = {}
    for k in lengths:
        _, ix = np.unique(pred.score[same, k-1], return_inverse=True)
        pos = np.bincount(ix, weights=labels[same, k-1])
        neg = np.bincount(ix) - pos
        pairs = pos.sum() * neg.sum()
        result[k] = float(pos @ (neg.cumsum() - 0.5*neg) / pairs) if pairs else None
    return result


def screening_tables(pred: Predictions, thresholds, lengths=(1, 2, 3, 4, 6, 8), min_group=300):
    """Appendix F. Compare prefixes at fixed lengths, including all prompt pairs at k=2."""
    labels = pred.prefix_error
    n = int(pred.prompt.max()) + 1
    prompts, detail, profile = [], [], []
    for budget, tau in sorted(thresholds.items(), key=lambda pair: int(pair[0])):
        budget = int(budget)
        take = pred.valid & (pred.score <= tau)
        counts = np.bincount(take.sum(1), minlength=take.shape[1] + 1)
        for length, count in enumerate(counts):
            profile.append(dict(budget=budget, length=length, count=int(count),
                                fraction=float(count / len(take))))
        for k in lengths:
            if k > take.shape[1]:
                continue
            yes = take[:, k-1]
            no = pred.valid[:, k-1] & ~yes
            wrong = labels[:, k-1]
            groups = (yes, yes & wrong, no, no & wrong)
            a, wa, r, wr = (int(g.sum()) for g in groups)
            included = min(a, r) >= min_group
            detail.append(dict(budget=budget, length=k, accepted=a, wrong_accepted=wa,
                               rejected=r, wrong_rejected=wr, included=int(included),
                               gap_pp=100 * (wr/r - wa/a) if included else None))
            if k == 2:
                per_prompt = [np.bincount(pred.prompt[g], minlength=n) for g in groups]
                for i, (pa, pe, pr, re) in enumerate(zip(*per_prompt)):
                    prompts.append(dict(budget=budget, prompt=i, accepted=int(pa),
                                        errors_accepted=int(pe), rejected=int(pr),
                                        errors_rejected=int(re)))
    return {"prompts": prompts, "length_detail": detail, "length_profile": profile}
