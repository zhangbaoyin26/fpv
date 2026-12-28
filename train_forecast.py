#!/usr/bin/env python3
"""Train Head and/or Tail Forecast branches for Forecast-Path Verification (FPV).

Initial training before joint fine-tuning (Appendix A, Eqs. 5 and 6):
  - Head Forecast: position-weighted BCE (w_0 = 0.15, w_j = 1/j for j >= 1)
  - Tail Forecast: 0.75 * weighted BCE + 0.25 * Head-to-Tail soft-logit KD
  - Optional dropout masks hidden features while keeping the known action.
"""

from __future__ import annotations

import argparse
import math
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from fpv.calibration import fit_temperatures
from fpv.models import ParallelPathTransformer, build_forecast, mask_hidden_features
from fpv.trace import PathTraceBatch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _autocast_ctx(device: torch.device, bf16: bool):
    if device.type == "cuda" and bf16:
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _position_weights(num_route_layers: int, device: torch.device) -> torch.Tensor:
    w = 1.0 / torch.arange(num_route_layers, device=device).clamp_min(1).float()
    w[0] = 0.15
    return w


@torch.inference_mode()
def predict_forecast_logits(
    model: ParallelPathTransformer,
    trace: PathTraceBatch,
    device: torch.device,
    *,
    batch_size: int = 512,
    bf16: bool = True,
) -> torch.Tensor:
    model.eval()
    chunks = []
    n = trace.source_feature.shape[0]
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x = trace.source_feature[start:end].float().to(device)
        r = trace.route_positions[start:end].to(device)
        h = trace.remaining_horizon[start:end].to(device)
        with _autocast_ctx(device, bf16):
            chunks.append(model(x, r, h).logits.float().cpu())
    return torch.cat(chunks, dim=0)


def train_forecast_branch(
    train_trace: PathTraceBatch,
    val_trace: PathTraceBatch,
    *,
    branch: str = "head",
    teacher_model: ParallelPathTransformer | None = None,
    cal_trace: PathTraceBatch | None = None,
    epochs: int = 40,
    batch_size: int = 512,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    feature_dropout: float = 0.0,
    keep_last_action_col: bool = True,
    kd_weight: float = 0.25,
    patience: int = 8,
    min_epochs: int = 16,
    min_delta: float = 1e-5,
    seed: int = 42,
    device: str | torch.device = "cuda",
    bf16: bool = True,
    verbose: bool = True,
) -> tuple[ParallelPathTransformer, dict[str, Any]]:
    """Train one Forecast branch (``'head'`` or ``'tail'``) and return ``(model, payload)``."""
    dev = torch.device(device)
    if dev.type == "cpu":
        bf16 = False
    seed_everything(seed)

    input_dim = int(train_trace.source_feature.shape[1])
    num_routes = len(train_trace.route_layers)
    model = build_forecast(input_dim=input_dim, num_route_layers=num_routes, branch=branch).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    pos_w = _position_weights(num_routes, dev)

    tr_x = train_trace.source_feature.float().to(dev)
    tr_r = train_trace.route_positions.to(dev)
    tr_h = train_trace.remaining_horizon.to(dev)
    tr_y = train_trace.native_actions.float().to(dev)
    tr_v = train_trace.valid_mask.to(dev)

    va_x = val_trace.source_feature.float().to(dev)
    va_r = val_trace.route_positions.to(dev)
    va_h = val_trace.remaining_horizon.to(dev)
    va_y = val_trace.native_actions.float().to(dev)
    va_v = val_trace.valid_mask.to(dev)

    teacher_probs = None
    if branch == "tail" and teacher_model is not None and kd_weight > 0.0:
        teacher_logits = predict_forecast_logits(
            teacher_model, train_trace, dev, batch_size=batch_size, bf16=bf16
        )
        teacher_probs = teacher_logits.sigmoid().to(dev)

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
        perm = torch.randperm(n_train, device=dev)
        for ids in perm.split(batch_size):
            x = mask_hidden_features(tr_x[ids], feature_dropout, keep_last_action_col)
            r, h, y, v = tr_r[ids], tr_h[ids], tr_y[ids], tr_v[ids]
            target = y if teacher_probs is None else ((1.0 - kd_weight) * y + kd_weight * teacher_probs[ids])
            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(dev, bf16):
                logits = model(x, r, h).logits.float()
            w = v.float() * pos_w
            num = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * w).sum()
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
                    logits = model(va_x[start:end], va_r[start:end], va_h[start:end]).logits.float()
                w = va_v[start:end].float() * pos_w
                val_num += float(
                    (F.binary_cross_entropy_with_logits(logits, va_y[start:end], reduction="none") * w).sum().item()
                )
                val_mass += float(w.sum().item())
        val_bce = val_num / max(val_mass, 1e-12)
        if not math.isfinite(val_bce):
            raise RuntimeError(f"Non-finite validation BCE at epoch {epoch}")

        history.append({"epoch": epoch, "loss": train_loss, "validation_bce": val_bce})
        if verbose:
            print(f"[{branch}] epoch {epoch:02d}/{epochs} | loss={train_loss:.5f} | val_bce={val_bce:.5f}", flush=True)

        if val_bce < best_bce - min_delta:
            best_bce = val_bce
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience and epoch >= min_epochs:
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = history[-1]["epoch"]
        best_bce = history[-1]["validation_bce"]
    model.load_state_dict(best_state)
    model.eval()

    temperatures = None
    if cal_trace is not None:
        cal_logits = predict_forecast_logits(model, cal_trace, dev, batch_size=batch_size, bf16=bf16)
        temperatures = fit_temperatures(cal_logits, cal_trace.native_actions, cal_trace.valid_mask)

    model_config = dict(
        input_dim=input_dim,
        num_route_layers=num_routes,
        max_horizon=num_routes,
        d_model=model.d_model,
        nhead=model.nhead,
        num_layers=model.num_layers,
        dropout=model.dropout,
        source_conditioned=model.source_conditioned,
    )
    payload = dict(
        format="fpv_forecast_checkpoint_v1",
        branch=branch,
        state_dict=best_state,
        model_config=model_config,
        route_layers=list(train_trace.route_layers),
        temperatures=temperatures,
        selected_epoch=best_epoch,
        best_val_bce=best_bce,
        history=history,
    )
    return model, payload


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-trace", type=Path, required=True, help="Path to training PathTraceBatch .pt")
    ap.add_argument("--val-trace", type=Path, required=True, help="Path to validation PathTraceBatch .pt")
    ap.add_argument("--cal-trace", type=Path, default=None, help="Optional native trace .pt for temperature fitting")
    ap.add_argument("--output-dir", type=Path, required=True, help="Directory to save forecast checkpoints")
    ap.add_argument("--branch", choices=("head", "tail", "both"), default="both")
    ap.add_argument("--head-checkpoint", type=Path, default=None, help="Teacher Head checkpoint for --branch tail")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--feature-dropout", type=float, default=0.0)
    ap.add_argument("--no-keep-action-col", action="store_true", help="Drop all columns instead of keeping last bit")
    ap.add_argument("--kd-weight", type=float, default=0.25)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--min-epochs", type=int, default=16)
    ap.add_argument("--min-delta", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bf16", action="store_true", default=torch.cuda.is_available())
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    train_trace = PathTraceBatch.load(args.train_trace)
    val_trace = PathTraceBatch.load(args.val_trace)
    cal_trace = PathTraceBatch.load(args.cal_trace) if args.cal_trace is not None else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    common = dict(
        cal_trace=cal_trace,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        feature_dropout=args.feature_dropout,
        keep_last_action_col=not args.no_keep_action_col,
        kd_weight=args.kd_weight,
        patience=args.patience,
        min_epochs=args.min_epochs,
        min_delta=args.min_delta,
        seed=args.seed,
        device=args.device,
        bf16=args.bf16,
    )

    head_model = None
    if args.branch in ("head", "both"):
        head_model, head_payload = train_forecast_branch(train_trace, val_trace, branch="head", **common)
        out = args.output_dir / "head_forecast.pt"
        torch.save(head_payload, out)
        print(f"Saved {out} (best ep={head_payload['selected_epoch']}, val_bce={head_payload['best_val_bce']:.5f})")

    if args.branch in ("tail", "both"):
        if head_model is None and args.head_checkpoint is not None:
            ckpt = torch.load(args.head_checkpoint, map_location="cpu", weights_only=True)
            head_model = ParallelPathTransformer(**ckpt["model_config"])
            head_model.load_state_dict(ckpt["state_dict"])
            head_model = head_model.to(torch.device(args.device)).eval()
        _, tail_payload = train_forecast_branch(
            train_trace, val_trace, branch="tail", teacher_model=head_model, **common
        )
        out = args.output_dir / "tail_forecast.pt"
        torch.save(tail_payload, out)
        print(f"Saved {out} (best ep={tail_payload['selected_epoch']}, val_bce={tail_payload['best_val_bce']:.5f})")


if __name__ == "__main__":
    main()
