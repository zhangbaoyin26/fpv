#!/usr/bin/env python3
"""Prepare deduplicated, disjoint prompt splits for FPV training and calibration.

Follows the Router-Tuning JSONL schema (``messages``, ``prompt``+``completion``,
or ``text``) and uses canonical SHA-256 hashing so train, validation,
calibration, additional native training, and test partitions have zero overlap.

Example:
    python datasets/prepare_splits.py \
        --input data/mixed/data.jsonl \
        --output-dir datasets/prepared \
        --counts train=320,risk_native=64,val=32,calibration=256,test=256 \
        --write-jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable, Sequence


def iter_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"JSONL row at {p}:{line_no} is not a JSON object")
            yield obj


def canonical_example_hash(example: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 hash over an example's content."""
    if "messages" in example:
        payload = example["messages"]
    elif "prompt" in example and "completion" in example:
        payload = {"prompt": str(example["prompt"]), "completion": str(example["completion"])}
    elif "text" in example:
        payload = {"text": str(example["text"])}
    else:
        raise ValueError("example must contain 'messages', 'prompt'+'completion', or 'text'")
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def format_example_text(example: dict[str, Any], eos_token: str = "") -> str:
    """Format an example identically to Router-Tuning's trainer."""
    if "messages" in example:
        messages = example["messages"]
        if not messages:
            raise ValueError("messages field is empty")
        parts: list[str] = []
        for msg in messages:
            role = str(msg.get("role", ""))
            content = str(msg.get("content", "")).strip()
            if role not in {"system", "user", "assistant"}:
                raise ValueError(f"invalid message role: {role!r}")
            suffix = eos_token if role == "assistant" else ""
            parts.append(f"<|{role}|>\n{content}{suffix}")
        return "\n".join(parts).strip()
    if "prompt" in example and "completion" in example:
        prompt = str(example["prompt"])
        completion = str(example["completion"])
        if prompt and completion and not prompt.endswith((" ", "\n", "\t")) and not completion.startswith((" ", "\n", "\t")):
            return f"{prompt} {completion}{eos_token}"
        return f"{prompt}{completion}{eos_token}"
    if "text" in example:
        return str(example["text"])
    raise ValueError("example must contain 'messages', 'prompt'+'completion', or 'text'")


def tokenize_to_context(
    tokenizer: Any,
    example: dict[str, Any],
    context_length: int,
    *,
    device: str = "cpu",
) -> Any:
    """Tokenize an example and repeat/truncate it to exact ``context_length``."""
    eos = str(getattr(tokenizer, "eos_token", "") or "")
    text = format_example_text(example, eos_token=eos)
    ids = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=int(context_length),
        add_special_tokens=True,
    )["input_ids"]
    if ids.shape[1] == 0:
        raise ValueError("tokenized prompt is empty")
    reps = (int(context_length) + ids.shape[1] - 1) // ids.shape[1]
    return ids.repeat(1, reps)[:, : int(context_length)].to(device)


def build_disjoint_splits(
    input_paths: Sequence[str | Path],
    split_counts: dict[str, int],
    *,
    seed: int = 20261001,
) -> dict[str, list[dict[str, Any]]]:
    """Deduplicate examples across JSONL files and draw disjoint splits."""
    if not input_paths:
        raise ValueError("at least one input JSONL file is required")
    if any(int(v) < 0 for v in split_counts.values()):
        raise ValueError("split counts must be non-negative")

    pool: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in input_paths:
        for idx, example in enumerate(iter_jsonl(path)):
            digest = canonical_example_hash(example)
            if digest in seen:
                continue
            seen.add(digest)
            pool.append({"data_index": idx, "source": Path(path).name, "hash": digest, "example": example})

    total_needed = sum(int(v) for v in split_counts.values())
    if len(pool) < total_needed:
        raise ValueError(
            f"need {total_needed} unique examples for splits {split_counts}, but found only {len(pool)}"
        )

    rng = random.Random(int(seed))
    order = list(range(len(pool)))
    rng.shuffle(order)

    splits: dict[str, list[dict[str, Any]]] = {}
    offset = 0
    for name, count in split_counts.items():
        n = int(count)
        splits[name] = [pool[i] for i in order[offset : offset + n]]
        offset += n

    all_hashes = [row["hash"] for rows in splits.values() for row in rows]
    if len(set(all_hashes)) != len(all_hashes):
        raise RuntimeError("split overlap detected")
    return splits


def load_prompt_split(path: str | Path, split_name: str | None = None) -> list[dict[str, Any]]:
    """Load prompt records from either a ``splits.json`` file or a raw JSONL file."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"expected split dict in {p}")
        if split_name is None:
            raise ValueError(f"split_name is required when loading from JSON file {p}")
        if split_name not in data:
            raise KeyError(f"split {split_name!r} not found in {p}; available={sorted(data)}")
        return list(data[split_name])
    rows = []
    for idx, ex in enumerate(iter_jsonl(p)):
        rows.append({"data_index": idx, "source": p.name, "hash": canonical_example_hash(ex), "example": ex})
    return rows


def _parse_counts(spec: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"invalid --counts entry {item!r}; expected name=count")
        name, raw_n = item.split("=", 1)
        counts[name.strip()] = int(raw_n.strip())
    if not counts:
        raise ValueError("--counts must define at least one split")
    return counts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build deduplicated disjoint prompt splits for FPV.")
    p.add_argument("--input", nargs="+", required=True, help="Input JSONL dataset file(s).")
    p.add_argument("--output-dir", required=True, help="Output directory for splits.json and manifest.json.")
    p.add_argument(
        "--counts",
        default="train=320,risk_native=64,val=32,calibration=256,test=256",
        help="Comma-separated split sizes (name=count).",
    )
    p.add_argument("--seed", type=int, default=20261001, help="Deterministic shuffle seed.")
    p.add_argument("--write-jsonl", action="store_true", help="Also emit <split>.jsonl files.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    counts = _parse_counts(args.counts)
    splits = build_disjoint_splits(args.input, counts, seed=args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "splits.json").write_text(
        json.dumps(splits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.write_jsonl:
        for name, rows in splits.items():
            with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row["example"], ensure_ascii=False) + "\n")

    manifest = {
        "inputs": [Path(p).name for p in args.input],
        "seed": int(args.seed),
        "counts": {k: len(v) for k, v in splits.items()},
        "dedup_key": "canonical SHA-256 of messages (or prompt+completion / text)",
        "total_unique_selected": sum(len(v) for v in splits.values()),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest['total_unique_selected']} disjoint prompts to {out_dir}: {manifest['counts']}")


if __name__ == "__main__":
    main()
