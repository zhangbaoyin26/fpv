# FPV · Joint Forecast–Path Verification

Minimal PyTorch code release for **Joint FPV** in *FPV: Accelerating Dynamic-Depth Language Models via Risk-Constrained Path Forecasting*, organized into three directories:

- **`models/`**: Router-Tuning backbone integration, shared `ParallelPathTransformer` Forecast architecture, and `JointFPV` model with joint objective and temperature fitting.
- **`datasets/`**: Deduplicated disjoint prompt splitting, `PathTraceBatch` container, Native suffix-trace collector, and a small synthetic example JSONL.
- **`train/`**: Stage-1 Forecast initialization (`init_forecast.py`) and Stage-2 Joint FPV training (`train.py`).

## Layout

```text
code/
├── .gitignore
├── .gitmodules
├── README.md
├── THIRD_PARTY_NOTICES.md
├── requirements.txt
├── third_party/
│   └── Router-Tuning-Mixture-of-Depths/  # git submodule (base Router-Tuning repo)
├── models/
│   ├── __init__.py
│   ├── backbone.py          # Router-Tuning patcher, loader, and Native trace capture
│   ├── forecast.py          # ParallelPathTransformer & prefix primitives
│   └── joint_fpv.py         # JointBranch, JointFPV, joint_objective, fit_temperatures, load_joint
├── datasets/
│   ├── __init__.py
│   ├── README.md            # Schema, backbones, and upstream instruction pool
│   ├── trace.py             # PathTraceBatch container
│   ├── prepare_splits.py    # Disjoint SHA-256 prompt splitting & formatting
│   ├── collect_traces.py    # Collect Native PathTraceBatch .pt files
│   └── sample_prompts.jsonl # 16-row synthetic example JSONL
└── train/
    ├── __init__.py
    ├── init_forecast.py     # Stage 1: Head & distilled Tail Forecast initialization
    └── train.py             # Stage 2: Joint FPV training (Forecast + Verify)
```

## Clone & Submodule Setup

`third_party/Router-Tuning-Mixture-of-Depths` is tracked as a git submodule for the upstream Router-Tuning base model (used for training router checkpoints and reformatting instruction datasets):

```bash
git clone --recurse-submodules <repo-url>
# or inside an existing checkout:
git submodule update --init --recursive
```

## Install

```bash
python -m pip install -r requirements.txt
```

## Quick Start

Run commands from this directory. See [datasets/README.md](datasets/README.md) for the JSONL schema, supported backbones, and Router-Tuning configurations.

```bash
# 1. Build disjoint prompt splits
python datasets/prepare_splits.py \
  --input path/to/instructions.jsonl \
  --output-dir datasets/prepared \
  --counts train=320,risk_native=64,val=32 \
  --seed 20261001

# 2. Collect Native suffix traces from a Router-Tuned backbone
python datasets/collect_traces.py \
  --base-model Qwen/Qwen3-0.6B-Base \
  --router-checkpoint path/to/router_ckpt \
  --model-id qwen3-0p6b-base \
  --prompts datasets/prepared/splits.json \
  --splits train,risk_native,val \
  --steps 16 \
  --output-dir traces

# 3. Initialize Head and Tail Forecast branches
python train/init_forecast.py \
  --branch both \
  --train-trace traces/train.pt \
  --val-trace traces/val.pt \
  --output-dir init

# 4. Jointly train Forecast and Verify readouts
python train/train.py \
  --head init/head_forecast.pt \
  --tail init/tail_forecast.pt \
  --train-trace traces/train.pt traces/risk_native.pt \
  --val-trace traces/val.pt \
  --action-scales traces/action_scales.json \
  --output-dir run
```

Each branch shares its encoder and projection between Forecast and an affine Verify readout; prefix risk logits are computed as the cumulative maximum of the readout minus the temperature-scaled absolute action logit. The joint loss combines inverse-distance action BCE, `0.15 ×` prefix-error BCE, and `0.05 ×` soft utility loss (AdamW learning rates `1e-5` for Forecast and `5e-4` for Verify, BF16 on CUDA / FP32 on CPU). Saved checkpoints (`run/selected.pt`) remain fully compatible with released `joint_fpv.pt` bundles (`models.load_joint`).

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream Router-Tuning and pretrained model attributions.
