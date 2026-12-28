#!/usr/bin/env python3
"""Collect Native suffix-path traces from a Router-Tuned backbone.

Produces ``PathTraceBatch`` ``.pt`` files ready for ``train/init_forecast.py`` and
``train/train.py``.

Example:
    python datasets/collect_traces.py \
        --base-model Qwen/Qwen3-0.6B-Base \
        --router-checkpoint path/to/router_ckpt \
        --prompts datasets/prepared/splits.json \
        --splits train,risk_native,val \
        --output-dir traces/qwen3-0p6b-base
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.prepare_splits import load_prompt_split, tokenize_to_context
from datasets.trace import concat_traces
from models.backbone import (
    RouterTunedBackbone,
    append_source_action_feature,
    compute_action_scales,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect Native FPV suffix traces from a Router-Tuned LLM.")
    p.add_argument("--base-model", required=True, help="Hugging Face model ID or local snapshot directory.")
    p.add_argument("--router-checkpoint", required=True, help="Router-only Router-Tuning checkpoint directory.")
    p.add_argument("--prompts", required=True, help="Path to splits.json or a raw JSONL prompt file.")
    p.add_argument(
        "--splits",
        default="train",
        help="Comma-separated split names when --prompts is splits.json (ignored for raw JSONL).",
    )
    p.add_argument("--output-dir", required=True, help="Output directory for <split>.pt and metadata.")
    p.add_argument("--model-id", default="", help="Optional model label stored inside traces.")
    p.add_argument("--steps", type=int, default=16, help="Decoded tokens recorded per prompt.")
    p.add_argument("--warmup", type=int, default=8, help="Warm-up decode steps before recording.")
    p.add_argument("--contexts", default="512,2048,8192,12288", help="Comma-separated context lengths to cycle.")
    p.add_argument("--max-prompts", type=int, default=None, help="Optional cap on prompts per split.")
    p.add_argument(
        "--no-source-action",
        action="store_true",
        help="Store raw hidden states only (omit the scaled current native action bit).",
    )
    p.add_argument(
        "--action-scales",
        default="auto",
        help="'auto' (fit paper scales on the first split), 'rms', 'ones', or path to a JSON list.",
    )
    p.add_argument("--granularity", default="attn_sequence", help="Expected Router-Tuning granularity.")
    p.add_argument(
        "--router-tuning-repo",
        default=None,
        help="Optional path to an upstream Router-Tuning checkout (overrides built-in patcher).",
    )
    p.add_argument("--device", default="cuda", help="Device for backbone inference (cuda or cpu).")
    p.add_argument("--dtype", default="bfloat16", help="Backbone dtype (bfloat16, float16, or float32).")
    p.add_argument("--local-files-only", action="store_true", help="Do not download from Hugging Face Hub.")
    p.add_argument("--trust-remote-code", action="store_true", help="Allow remote model code.")
    p.add_argument("--log-every", type=int, default=8, help="Progress log interval in prompts.")
    return p.parse_args()


def _resolve_initial_scales(spec: str, num_routes: int) -> list[float] | None:
    key = spec.strip().lower()
    if key in ("auto", "rms"):
        return None
    if key == "ones":
        return [1.0] * num_routes
    data = json.loads(Path(spec).read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) != num_routes:
        raise ValueError(f"action scales JSON must be a list of length {num_routes}")
    return [float(v) for v in data]


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    contexts = [int(c.strip()) for c in args.contexts.split(",") if c.strip()]
    if not contexts:
        raise ValueError("--contexts must specify at least one positive integer")

    prompts_path = Path(args.prompts)
    if prompts_path.suffix.lower() == ".json":
        split_names = [s.strip() for s in args.splits.split(",") if s.strip()]
    else:
        split_names = [prompts_path.stem]

    backbone = RouterTunedBackbone.from_pretrained(
        args.base_model,
        args.router_checkpoint,
        model_id=args.model_id,
        device=args.device,
        dtype=args.dtype,
        expected_granularity=args.granularity,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
        router_tuning_repo=args.router_tuning_repo,
    )
    scales = None if args.no_source_action else _resolve_initial_scales(
        args.action_scales, len(backbone.route_layer_indices)
    )

    for split_name in split_names:
        items = load_prompt_split(prompts_path, split_name if prompts_path.suffix.lower() == ".json" else None)
        if args.max_prompts is not None:
            items = items[: int(args.max_prompts)]
        if not items:
            raise ValueError(f"split {split_name!r} is empty")

        raw_batches = []
        for idx, item in enumerate(items):
            ctx = contexts[idx % len(contexts)]
            ids = tokenize_to_context(backbone.tokenizer, item["example"], ctx, device=str(backbone.device))
            batch = backbone.capture_native_trace(
                ids,
                decode_steps=args.steps,
                warmup_steps=args.warmup,
                sample_id_base=idx * 100000,
                model_id=backbone.model_id,
                append_source_action=False,
            )
            raw_batches.append(batch)
            if args.log_every > 0 and (idx + 1) % args.log_every == 0:
                print(f"[{split_name}] collected {idx + 1}/{len(items)} prompts", flush=True)

        trace = concat_traces(raw_batches)
        del raw_batches
        if not args.no_source_action:
            if scales is None:
                method = "rms" if args.action_scales == "rms" else "paper"
                scales = compute_action_scales(trace, hidden_dim=backbone.hidden_size, method=method)
            (out_dir / "action_scales.json").write_text(json.dumps(scales, indent=2) + "\n")
            trace = append_source_action_feature(trace, scales=scales)

        trace_path = out_dir / f"{split_name}.pt"
        trace.save(trace_path)
        meta = {
            "split": split_name,
            "model_id": backbone.model_id,
            "route_layers": list(backbone.route_layer_indices),
            "hidden_size": backbone.hidden_size,
            "input_dim": int(trace.source_feature.shape[1]),
            "source_action_feature": not args.no_source_action,
            "prompts": len(items),
            "steps_per_prompt": int(args.steps),
            "warmup_steps": int(args.warmup),
            "contexts": contexts,
            "records": int(trace.source_feature.shape[0]),
            "prompt_hashes": [item["hash"] for item in items],
        }
        (out_dir / f"{split_name}.meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Saved {trace_path} ({meta['records']} rows, input_dim={meta['input_dim']})")


if __name__ == "__main__":
    main()
