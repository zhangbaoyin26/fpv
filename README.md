# FPV · Forecast–Path Verification

PyTorch reference for *FPV: Accelerating Dynamic-Depth Language Models via Risk-Constrained Path Forecasting*.

At each routed layer, FPV uses the current hidden state and the known routing action to predict the remaining actions of the same token. Verify scores each future prefix. The controller takes the longest prefix below the calibrated threshold, reuses its last action at the next frontier, and calls the native router when no prefix qualifies.

**Joint FPV** is the main training and evaluation path here. It implements Appendix A's joint objective, Figure 13 and the fixed-trajectory analysis in Appendix F. The original decoding experiments used separate Verify networks with frozen Forecast. Their training and loading interfaces remain available through `train_verify.py` and `FPVInferenceService.from_checkpoints`. The greedy decoder here uses PyTorch. The paper's latency measurements used additional optimized kernels and a benchmarking harness.

## Quick check

Run commands from this directory with Python 3.10 or later. The offline smoke test uses a small mock backbone, synthetic prompts and CPU execution. It runs both training stages, calibration, held-out evaluation and greedy decoding. Small datasets may support only a subset of the 20 budgets.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python smoke_joint.py
```

For the separate Verify interface, run `python smoke_demo.py`. The six-backbone integration checks used Python 3.12, PyTorch 2.12.1, Transformers 5.0.0rc0 and NumPy 2.3.5. Choose a Transformers build with support for your backbone.

## Recompute the paper statistics on CPU

Extract `fpv_paper_data.zip` into this directory. It supplies six epoch histories and per-start calibration and test predictions. Each prediction contains the prefix score, action-error flag, validity mask and split-local prompt index. The files omit prompts, token IDs and hidden states.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python reproduce.py
```

The script selects the minimum validation loss from each history, fits the thresholds on saved calibration scores, and recomputes test statistics. It writes `replay/joint_fpv_epochs.csv` for Figure 13, `replay/sweep.csv`, `replay/matched_auc.csv` and per-model screening tables for Appendix F. The reference results have 120 passing budget points, 21,339 of 22,518 comparable prompt pairs with higher error among rejected prefixes, and 443 length comparisons with sufficient samples. Use the training and evaluation commands below to generate new predictions from traces.

## Use a calibrated model

Extract the optional `fpv_joint_checkpoints.zip` in this directory to get `checkpoints/<model>/joint_fpv.pt`. Check the files with `sha256sum -c checkpoints.sha256`. Each bundle contains Head and Tail, their Verify readouts, fixed temperatures, route indices, source-action scales and the budget-to-threshold mapping. The six model IDs and the required Router-Tuning configuration appear in [the data guide](datasets/README.md).

Provide the matching frozen base model and router-only checkpoint. For the reference decoder, use the built-in patch with `ROUTERTUNING_REPO` unset. The external patch option is for collecting native traces.

```python
from fpv import FPVInferenceService, RouterTunedBackbone

backbone = RouterTunedBackbone.from_pretrained(
    "Qwen/Qwen3-0.6B-Base", "path/to/router_ckpt", device="cuda", dtype="bfloat16"
)
service = FPVInferenceService.from_joint(
    "checkpoints/qwen3-0p6b-base/joint_fpv.pt", budget=30, device="cuda"
)
ids = backbone.tokenizer("The largest city in France is", return_tensors="pt").input_ids
result = backbone.decode_with_fpv(ids.to(backbone.device), service, max_new_tokens=32)
print(result["generated_text"], result["native_router_calls"])
```

Here `budget=30` requests the calibrated policy for a 30% path-error budget. The service looks up the corresponding score threshold. An explicit `tau` overrides that threshold. Calibration measures routing errors on held-out native trajectories. Generated tokens and downstream task accuracy require separate evaluation.

## Train on your own prompts

The [data guide](datasets/README.md) describes the upstream instruction pool, JSONL schema and model IDs. Supply at least 928 distinct examples for the default split. Use the same base model and router weights throughout a run.

```bash
python datasets/prepare_splits.py \
  --input path/to/instructions.jsonl --output-dir datasets/prepared \
  --counts train=320,risk_native=64,val=32,calibration=256,test=256 \
  --seed 20261001

python collect_traces.py \
  --base-model Qwen/Qwen3-0.6B-Base --router-checkpoint path/to/router_ckpt \
  --model-id qwen3-0p6b-base --prompts datasets/prepared/splits.json \
  --splits train,risk_native,val,calibration,test --steps 16 --output-dir traces

python train_forecast.py --branch both \
  --train-trace traces/train.pt --val-trace traces/val.pt --output-dir init

python train_joint.py \
  --head init/head_forecast.pt --tail init/tail_forecast.pt \
  --train-trace traces/train.pt traces/risk_native.pt --val-trace traces/val.pt \
  --action-scales traces/action_scales.json --output-dir run

python evaluate_joint.py --checkpoint run/selected.pt \
  --cal-trace traces/calibration.pt --test-trace traces/test.pt --output-dir run
```

1. **Collect** 16 decode steps per prompt after warm-up. The first split determines the signed action scales. Reuse `traces/action_scales.json` when collecting later splits separately.
2. **Initialize** Head and Tail on 320 prompts with 25% Head distillation for Tail. The paper used previously trained Forecast weights. The example builds new initial weights. To start from existing compatible weights, pass the two Forecast checkpoints directly to `train_joint.py`.
3. **Fine-tune** both branches on 384 prompts. Fit and freeze temperatures for offsets 1, 2–3 and 4+ on the 32 validation prompts. Each branch shares its encoder and projection between Forecast and an affine Verify readout. Prefix risk logits are the cumulative maximum of the readout minus the temperature-scaled absolute action logit. Labels track the first mismatch of the current forecast against native routing. Only future actions contribute.
4. **Select** one checkpoint by validation loss over 16 epochs. The loss combines inverse-distance action BCE, 0.15 times prefix-error BCE and 0.05 times the utility loss. Epoch zero records initial validation metrics. AdamW uses learning rates of 1e-5 for Forecast and 5e-4 for Verify. CUDA uses BF16. The CPU path uses FP32.
5. **Calibrate** on 256 separate prompts and **evaluate** on another 256. For budgets from 5% through 95% in five-point increments, maximize actions per start across 201 score quantiles plus the endpoints, requiring at least 300 nonempty paths and a risk upper bound within 0.85 times the budget. The bound takes the larger of the 95% prompt bootstrap quantile (2,000 draws) and a one-sided Wilson bound with effective prompt count. The 100% endpoint accepts every future action. Test comparisons use the full budget.

To evaluate a frozen policy, omit `--cal-trace`. For instance, after collecting the matching test trace, run
```bash
python evaluate_joint.py --checkpoint checkpoints/qwen3-0p6b-base/joint_fpv.pt \
  --test-trace traces/test.pt --output-dir frozen
```

## Outputs

| File | Contents |
|---|---|
| `history.json`, `gradients.json` | Per-epoch training and validation losses and first-update gradient norms for the three losses in both branches |
| `selected.pt`, `joint_fpv.pt` | Selected training checkpoint and calibrated deployment bundle |
| `calibration.csv`, `sweep.csv` | Candidate thresholds and 20 test rows with pass, fail or unsupported status, path risk, yield, two-step error rejection and correct-prefix retention |
| `prompts.csv` | Accepted and rejected two-step prefix counts per budget and local prompt ID, including rows with an empty group |
| `length_detail.csv`, `length_profile.csv` | Error gaps at fixed lengths with at least 300 observations per group, and selected length distributions including zero |
| `matched_auc.json` | Prefix-error AUROC at lengths 1, 2, 3, 4, 6 and 8 on starts supporting all six lengths |

The evaluation tables describe one model per output directory. For the within-prompt comparison, keep rows with both groups nonempty and compare their error rates. For the cross-model length comparison, average only cells supported by all six models. Exact paper values depend on the original prompts, frozen weights, numerical precision and traces. New splits and new training runs can yield different values.

The implementation lives in [joint.py](fpv/joint.py), [evaluation.py](fpv/evaluation.py), [inference.py](fpv/inference.py) and [backbone.py](fpv/backbone.py). See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream dependencies and redistribution terms.
