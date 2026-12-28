#!/usr/bin/env python3
"""Jointly fine-tune Head and Tail Forecast and Verify readouts in one FPV model."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.trace import PathTraceBatch, concat_traces
from models.forecast import mask_hidden_features
from models.joint_fpv import (
    BRANCHES,
    FORMAT,
    JointFPV,
    fit_temperatures,
    forecast_from_config,
    joint_objective,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def branch_data(trace: PathTraceBatch, device: torch.device):
    """Keep only starts with a future action. Column zero is input, never a label."""
    n = len(trace.route_layers)
    f = trace.frontier_route_index
    h = trace.remaining_horizon
    data = {}
    for name in BRANCHES:
        rows = (f < n - 1) & ((f < n // 2) == (name == "head"))
        data[name] = tuple(
            x[rows].to(device)
            for x in (
                trace.source_feature,
                trace.route_positions,
                h,
                trace.native_actions[:, 1:],
            )
        )
    return data


@torch.no_grad()
def fit_branch(model, batch, device: torch.device):
    """Fit the three fixed distance temperatures on this branch's validation starts."""
    x, r, h, y = batch
    scorer = model.to(device).eval()
    # Score in inference precision without rounding the initialization used for training.
    if device.type == "cuda":
        scorer = copy.deepcopy(model).bfloat16()
    z = torch.cat(
        [
            scorer(a.to(next(scorer.parameters()).dtype), b, c).logits.float()
            for a, b, c in zip(x.split(512), r.split(512), h.split(512))
        ]
    )
    return fit_temperatures(z, torch.nn.functional.pad(y, (1, 0)), r >= 0)


def initialize(paths, val, layers, device: torch.device, temperatures=None):
    forecasts, architectures, parents = {}, {}, {}
    temps = {}
    for b in BRANCHES:
        path = paths[b]
        payload = torch.load(path, map_location="cpu", weights_only=True)
        meta = payload.get("manifest", payload)
        if tuple(meta["route_layers"]) != layers or meta.get("branch", b) != b:
            raise ValueError(f"{path} does not match the {b} branch of this trace")
        architectures[b] = meta["model_config"]
        model = forecast_from_config(architectures[b])
        model.load_state_dict(payload["state_dict"])
        forecasts[b] = model
        parents[b] = hashlib.sha256(path.read_bytes()).hexdigest()
        temps[b] = temperatures[b] if temperatures else fit_branch(model, val[b], device)
    net = JointFPV(forecasts, temps).to(device)
    return net, architectures, parents


def gradient_norms(net, losses):
    """Record how each loss reaches the shared parameters on the first update."""
    norms = {}
    for name, branch in net.branches.items():
        f = branch.forecast
        targets = {
            "encoder": f.latent_rollout.layers[0].linear1.weight,
            "projection": f.action_head.projection[1].weight,
        }
        for layer, weight in targets.items():
            for term in ("forecast", "verify", "utility"):
                (grad,) = torch.autograd.grad(losses[term], weight, retain_graph=True)
                norms[f"{name}_{layer}_{term}"] = float(grad.norm())
    return norms


def run_epoch(net, data, batch_size: int, optimizer=None, gradient_path: Path | None = None):
    training = optimizer is not None
    net.train(training)
    device = next(net.parameters()).device
    order = {}
    for b, (x, *_) in data.items():
        order[b] = (torch.randperm if training else torch.arange)(len(x), device=device)
    sums = {}
    count = 0
    with torch.set_grad_enabled(training):
        for offset in range(0, max(map(len, order.values())), batch_size):
            inputs, labels = {}, []
            for b, (x, routes, remaining, y) in data.items():
                ids = order[b][offset : offset + batch_size]
                if len(ids):
                    source = x[ids].float()
                    if training:
                        source = mask_hidden_features(source, dropout_p=0.2)
                    inputs[b] = source, routes[ids], remaining[ids]
                    labels.append(y[ids])
            native = torch.cat(labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                z, risk, valid = net(inputs)
            losses = joint_objective(z, risk, valid, native)
            if training:
                if offset == 0 and gradient_path:
                    norms = gradient_norms(net, losses)
                    gradient_path.write_text(json.dumps(norms, indent=2) + "\n")
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            for key, loss in losses.items():
                sums[key] = sums.get(key, 0) + loss.detach() * len(native)
            count += len(native)
    return {k: float(v / count) for k, v in sums.items()}


def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    seed_everything(args.seed)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    validation = PathTraceBatch.load(args.val_trace)
    layers = validation.route_layers
    val = branch_data(validation, device)
    temperatures = json.loads(args.temperatures.read_text()) if args.temperatures else None
    paths = {"head": args.head, "tail": args.tail}
    net, architectures, parents = initialize(paths, val, layers, device, temperatures)
    # Fit temperatures in inference mode, then use the training attention path for validation too.
    torch.backends.mha.set_fastpath_enabled(False)
    shared = [p for b in net.branches.values() for p in b.forecast.parameters()]
    readouts = [p for b in net.branches.values() for p in b.verify.parameters()]
    optimizer = torch.optim.AdamW(
        [{"params": shared, "lr": args.lr}, {"params": readouts, "lr": args.verify_lr}],
        weight_decay=1e-4,
    )
    scales = json.loads(args.action_scales.read_text())
    train_trace = concat_traces([PathTraceBatch.load(p) for p in args.train_trace])
    if train_trace.route_layers != layers or len(scales) != len(layers):
        raise ValueError("Training, validation and source action scales must use the same routes")
    for trace in (train_trace, validation):
        expected = (2 * trace.current_action.float() - 1) * torch.tensor(scales)[trace.frontier_route_index]
        if not torch.allclose(trace.source_feature[:, -1].float(), expected):
            raise ValueError("Joint training requires the same signed action scale in all traces")
    data = branch_data(train_trace, device)
    del train_trace
    history = [{"epoch": 0, "val": run_epoch(net, val, args.batch_size)}]
    best = float("inf")
    selected = 0
    for epoch in range(1, args.epochs + 1):
        gradient_path = out / "gradients.json" if epoch == 1 else None
        training = run_epoch(net, data, args.batch_size, optimizer, gradient_path)
        metrics = run_epoch(net, val, args.batch_size)
        history.append(dict(epoch=epoch, train=training, val=metrics))
        if metrics["total"] < best:
            best = metrics["total"]
            selected = epoch
            torch.save(
                dict(
                    format=FORMAT,
                    model=validation.model_id,
                    epoch=epoch,
                    architectures=architectures,
                    parents=parents,
                    route_layers=list(layers),
                    source_action_scales=scales,
                    thresholds={},
                    state_dict=net.state_dict(),
                ),
                out / "selected.pt",
            )
        print(
            f"{epoch:02d}  train {training['total']:.6f}  val {metrics['total']:.6f}  "
            f"action {metrics['forecast']:.6f}  prefix {metrics['verify']:.6f}",
            flush=True,
        )
        (out / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
    print(f"Selected epoch {selected}, joint validation loss {best:.6f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--tail", type=Path, required=True)
    p.add_argument("--train-trace", type=Path, nargs="+", required=True)
    p.add_argument("--val-trace", type=Path, required=True)
    p.add_argument("--action-scales", type=Path, required=True)
    p.add_argument("--temperatures", type=Path, help="Optional frozen head/tail temperature arrays (JSON)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=512, help="Starts per branch per update")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--verify-lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        p.error("Epoch and batch counts must be positive")
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        train(args)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)


if __name__ == "__main__":
    main()
