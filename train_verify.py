#!/usr/bin/env python3
"""Train Verify (PrefixRiskTransformer) for a frozen Forecast checkpoint.

Standalone baseline. For joint training use train_joint.py.
  - Target: prefix any-error over future positions (j >= 1; source excluded)
  - Confidence feature: 3-band temperature-calibrated cumulative surprisal
  - Optimization: AdamW (lr=5e-4, wd=1e-2), 50% hidden-feature dropout
"""

from __future__ import annotations

import argparse
import math
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from fpv.calibration import fit_temperatures
from fpv.models import (
    ParallelPathTransformer,
    PrefixRiskTransformer,
    build_verify,
    mask_hidden_features,
    prefix_any_error_targets,
)
from fpv.trace import PathTraceBatch
from train_forecast import predict_forecast_logits, seed_everything


def _autocast_ctx(device: torch.device, bf16: bool):
    if device.type == "cuda" and bf16:
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def train_verify_branch(
    forecast_model: ParallelPathTransformer,
    train_trace: PathTraceBatch,
    val_trace: PathTraceBatch,
    *,
    prefix_temperatures: list[float] | tuple[float, ...] | None = None,
    cal_trace: PathTraceBatch | None = None,
    epochs: int = 40,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    feature_dropout: float = 0.5,
    keep_last_action_col: bool = True,
    patience: int = 3,
    min_delta: float = 1e-5,
    seed: int = 43,
    device: str | torch.device = "cuda",
    bf16: bool = True,
    verbose: bool = True,
) -> tuple[PrefixRiskTransformer, dict[str, Any]]:
    """Train a Verify module for a frozen Forecast model and return ``(model, payload)``."""
    dev = torch.device(device)
    if dev.type == "cpu":
        bf16 = False
    seed_everything(seed)

    forecast_model = forecast_model.to(dev).eval()
    if prefix_temperatures is None:
        ref = cal_trace if cal_trace is not None else train_trace
        ref_logits = predict_forecast_logits(forecast_model, ref, dev, batch_size=batch_size, bf16=bf16)
        prefix_temperatures = fit_temperatures(ref_logits, ref.native_actions, ref.valid_mask)

    tr_logits = predict_forecast_logits(forecast_model, train_trace, dev, batch_size=batch_size, bf16=bf16)
    va_logits = predict_forecast_logits(forecast_model, val_trace, dev, batch_size=batch_size, bf16=bf16)

    tr_actions = ((tr_logits >= 0) & train_trace.valid_mask).to(torch.long)
    va_actions = ((va_logits >= 0) & val_trace.valid_mask).to(torch.long)
    tr_targets = prefix_any_error_targets(
        tr_actions, train_trace.native_actions, train_trace.valid_mask, exclude_source=True
    )
    va_targets = prefix_any_error_targets(
        va_actions, val_trace.native_actions, val_trace.valid_mask, exclude_source=True
    )

    input_dim = int(train_trace.source_feature.shape[1])
    num_routes = len(train_trace.route_layers)
    model = build_verify(
        input_dim=input_dim,
        num_route_layers=num_routes,
        prefix_temperatures=tuple(float(t) for t in prefix_temperatures),
    ).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    depth_w = torch.ones(num_routes, device=dev)
    depth_w[0] = 0.0  # Exclude current frontier (known native action).

    tr_x = train_trace.source_feature.float().to(dev)
    tr_r = train_trace.route_positions.to(dev)
    tr_m = train_trace.valid_mask.to(dev)
    tr_f = train_trace.frontier_route_index.to(dev)
    tr_a = tr_actions.to(dev)
    tr_z = tr_logits.to(dev)
    tr_y = tr_targets.to(dev)

    va_x = val_trace.source_feature.float().to(dev)
    va_r = val_trace.route_positions.to(dev)
    va_m = val_trace.valid_mask.to(dev)
    va_f = val_trace.frontier_route_index.to(dev)
    va_a = va_actions.to(dev)
    va_z = va_logits.to(dev)
    va_y = va_targets.to(dev)

    n_train = tr_x.shape[0]
    n_val = va_x.shape[0]
    best_bce = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_num = 0.0
        total_mass = 0.0
        for ids in torch.randperm(n_train, device=dev).split(batch_size):
            x = mask_hidden_features(tr_x[ids], feature_dropout, keep_last_action_col)
            r, m, f, a, z, y = tr_r[ids], tr_m[ids], tr_f[ids], tr_a[ids], tr_z[ids], tr_y[ids]
            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(dev, bf16):
                pred = model(x, a, r, f, m, predicted_logits=z).float()
            w = m.float() * depth_w
            num = (F.binary_cross_entropy_with_logits(pred, y, reduction="none") * w).sum()
            mass = w.sum()
            (num / mass).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_num += float(num.detach().item())
            total_mass += float(mass.item())

        train_loss = total_num / max(total_mass, 1e-12)

        model.eval()
        val_num = 0.0
        val_mass = 0.0
        with torch.inference_mode():
            for start in range(0, n_val, batch_size):
                end = min(n_val, start + batch_size)
                with _autocast_ctx(dev, bf16):
                    pred = model(
                        va_x[start:end],
                        va_a[start:end],
                        va_r[start:end],
                        va_f[start:end],
                        va_m[start:end],
                        predicted_logits=va_z[start:end],
                    ).float()
                w = va_m[start:end].float() * depth_w
                val_num += float(
                    (F.binary_cross_entropy_with_logits(pred, va_y[start:end], reduction="none") * w).sum().item()
                )
                val_mass += float(w.sum().item())
        val_bce = val_num / max(val_mass, 1e-12)
        if not math.isfinite(val_bce):
            raise RuntimeError(f"Non-finite Verify validation BCE at epoch {epoch}")

        history.append({"epoch": epoch, "loss": train_loss, "validation_bce": val_bce})
        if verbose:
            print(f"[verify] epoch {epoch:02d}/{epochs} | loss={train_loss:.5f} | val_bce={val_bce:.5f}", flush=True)

        if val_bce < best_bce - min_delta:
            best_bce = val_bce
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = history[-1]["epoch"]
        best_bce = history[-1]["validation_bce"]
    model.load_state_dict(best_state)
    model.eval()

    risk_cfg = asdict(model.config)
    risk_cfg["prefix_temperatures"] = list(risk_cfg["prefix_temperatures"])
    payload = dict(
        format="fpv_verify_checkpoint_v1",
        state_dict=best_state,
        risk_config=risk_cfg,
        route_layers=list(train_trace.route_layers),
        selected_epoch=best_epoch,
        best_val_bce=best_bce,
        history=history,
    )
    return model, payload


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forecast-checkpoint", type=Path, required=True, help="Frozen Forecast checkpoint .pt")
    ap.add_argument("--train-trace", type=Path, required=True, help="Verify training PathTraceBatch .pt")
    ap.add_argument("--val-trace", type=Path, required=True, help="Verify validation PathTraceBatch .pt")
    ap.add_argument("--cal-trace", type=Path, default=None, help="Optional native trace .pt for temperature fitting")
    ap.add_argument("--output", type=Path, required=True, help="Output Verify checkpoint .pt path")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--feature-dropout", type=float, default=0.5)
    ap.add_argument("--no-keep-action-col", action="store_true")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--min-delta", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bf16", action="store_true", default=torch.cuda.is_available())
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.forecast_checkpoint, map_location="cpu", weights_only=True)
    forecast = ParallelPathTransformer(**ckpt["model_config"])
    forecast.load_state_dict(ckpt["state_dict"])

    train_trace = PathTraceBatch.load(args.train_trace)
    val_trace = PathTraceBatch.load(args.val_trace)
    cal_trace = PathTraceBatch.load(args.cal_trace) if args.cal_trace is not None else None
    temps = ckpt.get("temperatures") if cal_trace is None else None

    _, payload = train_verify_branch(
        forecast_model=forecast,
        train_trace=train_trace,
        val_trace=val_trace,
        prefix_temperatures=temps,
        cal_trace=cal_trace,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        feature_dropout=args.feature_dropout,
        keep_last_action_col=not args.no_keep_action_col,
        patience=args.patience,
        min_delta=args.min_delta,
        seed=args.seed,
        device=args.device,
        bf16=args.bf16,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved {args.output} (best ep={payload['selected_epoch']}, val_bce={payload['best_val_bce']:.5f})")


if __name__ == "__main__":
    main()
