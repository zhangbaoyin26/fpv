# Datasets & Trace Preparation

Joint FPV learns action and prefix-risk predictions together on suffix traces collected from a frozen base LLM equipped with **Router-Tuning** (`attn_sequence`, capacity `0.5`). No external dataset text or pretrained model weights are redistributed in this folder.

## 1. JSONL Schema

Every prompt dataset follows upstream Router-Tuning's JSONL format (`messages`, `prompt`+`completion`, or `text`):

```json
{
  "dataset": "source_name",
  "id": "unique_id",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

A tiny 16-row synthetic example file (`sample_prompts.jsonl`) is included for offline testing and pipeline smoke checks.

## 2. Upstream Instruction Pool

The paper's experiments draw disjoint prompt subsets from a five-source instruction pool prepared with upstream [Router-Tuning](https://github.com/CASE-Lab-UMD/Router-Tuning-Mixture-of-Depths) (`entrypoints/data/reformat_datasets.py` and `entrypoints/data/mix_datasets.py`):

- ShareGPT (`ShareGPT_Vicuna_unfiltered`)
- WizardLM Evol-Instruct (`WizardLM_evol_instruct_V2_143k`)
- SlimOrca (`SlimOrca`)
- MetaMathQA (`MetaMathQA`)
- Evol-CodeAlpaca (`Evol_CodeAlpaca`)

All raw datasets retain their original source licenses and terms.

## 3. Paper Backbones & Router-Tuning Configurations

| Model ID | Hugging Face Backbone | Routed Layers `R` | Granularity / Capacity |
|---|---|---:|---|
| `qwen3-0p6b-base` | `Qwen/Qwen3-0.6B-Base` | 13 | `attn_sequence` / `0.5` |
| `qwen3-1p7b-base` | `Qwen/Qwen3-1.7B-Base` | 13 | `attn_sequence` / `0.5` |
| `llama32-3b-base` | `meta-llama/Llama-3.2-3B` | 13 | `attn_sequence` / `0.5` |
| `qwen3-4b-base` | `Qwen/Qwen3-4B-Base` | 17 | `attn_sequence` / `0.5` |
| `granite-3p3-2b-base` | `ibm-granite/granite-3.3-2b-base` | 19 | `attn_sequence` / `0.5` |
| `smollm3-3b` | `HuggingFaceTB/SmolLM3-3B` | 17 | `attn_sequence` / `0.5` |

## 4. Building Disjoint Splits

Use `datasets/prepare_splits.py` to deduplicate prompts by canonical SHA-256 hash and create strictly disjoint partitions:

```bash
python datasets/prepare_splits.py \
  --input path/to/llama_pro_5k_messages.jsonl \
  --output-dir datasets/prepared \
  --counts train=320,risk_native=64,val=32,calibration=256,test=256 \
  --seed 20261001 \
  --write-jsonl
```

This produces `splits.json`, `manifest.json`, and (with `--write-jsonl`) one `<split>.jsonl` per partition.

## 5. Collecting Suffix Traces

Use `datasets/collect_traces.py` (from the code directory) to run Native prefill + warm-up + decode on each split, cycling context lengths `[512, 2048, 8192, 12288]`:

```bash
python datasets/collect_traces.py \
  --base-model Qwen/Qwen3-0.6B-Base \
  --router-checkpoint path/to/router_ckpt \
  --prompts datasets/prepared/splits.json \
  --splits train,risk_native,val \
  --output-dir traces/qwen3-0p6b-base
```

By default (`--action-scales auto`), per-frontier scaling factors for the known current native action bit (`{-1, +1}`) are computed from the first split (`train`) and reused identically across all remaining splits (`action_scales.json`).


The joint run uses 320 prompts for Forecast initialization, then combines them with 64 additional native prompts for fine-tuning. The 32 validation prompts serve both temperature fitting and checkpoint selection. Calibration and test use independent 256-prompt splits. The 16 synthetic examples are only enough for a reduced split. Pass smaller counts when trying the split script on them.

The collector assigns each decode step a sample ID of `100000 * prompt_index + step`. Keep that convention for custom traces so that calibration resamples whole prompts. Prompt indices are local to a split. The companion `.meta.json` files map indices to prompt hashes.
