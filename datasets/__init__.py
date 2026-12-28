"""Dataset splitting, prompt formatting, and suffix-trace helpers."""

from .prepare_splits import (
    build_disjoint_splits,
    canonical_example_hash,
    format_example_text,
    iter_jsonl,
    load_prompt_split,
    tokenize_to_context,
)
from .trace import (
    PathTraceBatch,
    build_suffix_trace,
    concat_traces,
)

__all__ = [
    "iter_jsonl",
    "canonical_example_hash",
    "format_example_text",
    "tokenize_to_context",
    "build_disjoint_splits",
    "load_prompt_split",
    "PathTraceBatch",
    "build_suffix_trace",
    "concat_traces",
]
