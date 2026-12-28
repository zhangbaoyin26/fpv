#!/usr/bin/env python3
"""Self-contained end-to-end smoke test for FPV, Router-Tuning, and datasets."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from datasets.prepare_splits import build_disjoint_splits, format_example_text
from fpv import (
    FPVInferenceService,
    ParallelPathRiskInference,
    RouterTunedBackbone,
    append_source_action_feature,
    apply_router_tuning_patch,
    build_suffix_trace,
    compute_action_scales,
    concat_traces,
    fit_temperatures,
    prefix_any_error_targets,
    select_risk_threshold,
)
from train_forecast import predict_forecast_logits, train_forecast_branch
from train_verify import train_verify_branch


class _MockAttn(nn.Module):
    def __init__(self, hidden_size: int, layer_idx: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.layer_idx = layer_idx

    def forward(self, hidden_states, past_key_value=None, use_cache=False, **_kwargs):
        out = self.proj(hidden_states)
        if use_cache and past_key_value is not None:
            past_key_value[self.layer_idx] = hidden_states.shape[1]
        return out, None, past_key_value


class _MockDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = _MockAttn(hidden_size, layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size * 2, hidden_size, bias=False),
        )

    def forward(self, hidden_states, past_key_value=None, use_cache=False, **_kwargs):
        h = hidden_states + self.self_attn(self.input_layernorm(hidden_states))[0]
        h = h + self.mlp(self.post_attention_layernorm(h))
        return (h, past_key_value) if use_cache else (h,)


class _MockCausalLM(nn.Module):
    """Minimal Hugging Face-shaped decoder LM for offline Router-Tuning checks."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 32, num_layers: int = 6) -> None:
        super().__init__()
        is_mod = [False, False] + [True] * (num_layers - 2)
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            is_mod=is_mod,
            granularity="attn_sequence",
            threshold=0.5,
            mod_capacity=0.5,
            gradient_scale=0.1,
        )
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.model = SimpleNamespace(
            layers=nn.ModuleList([_MockDecoderLayer(hidden_size, i) for i in range(num_layers)])
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool = True,
        return_dict: bool = True,
    ):
        del attention_mask, return_dict
        cache = {} if (use_cache and past_key_values is None) else past_key_values
        h = self.embed(input_ids)
        for layer in self.model.layers:
            out = layer(h, past_key_value=cache, use_cache=use_cache)
            h = out[0] if isinstance(out, tuple) else out
        logits = self.lm_head(self.norm(h))
        return SimpleNamespace(logits=logits, past_key_values=cache)


def make_synthetic_trace(
    num_samples: int,
    route_layers: tuple[int, ...],
    hidden_dim: int,
    proj: torch.Tensor,
    seed: int,
):
    g = torch.Generator().manual_seed(seed)
    r = len(route_layers)
    rows = []
    for s in range(num_samples):
        latent = torch.randn(r, hidden_dim, generator=g)
        scores = (latent @ proj).squeeze(-1)
        actions = (scores >= 0).long()
        action_col = (2.0 * actions.float() - 1.0).unsqueeze(-1)
        features = torch.cat((latent, action_col), dim=-1)
        rows.append(build_suffix_trace(features, actions, route_layers, sample_id=s, model_id="synthetic"))
    return concat_traces(rows)


def check_dataset_splits() -> None:
    sample_path = Path(__file__).resolve().parent / "datasets" / "sample_prompts.jsonl"
    splits = build_disjoint_splits(
        [sample_path],
        {"train": 6, "val": 2, "cal_native": 2, "verify_train": 2, "verify_val": 2, "test": 2},
        seed=20261001,
    )
    all_hashes = [row["hash"] for rows in splits.values() for row in rows]
    assert len(all_hashes) == 16 and len(set(all_hashes)) == 16
    formatted = format_example_text(splits["train"][0]["example"], eos_token="</s>")
    assert "<|user|>" in formatted and "<|assistant|>" in formatted
    print("Dataset split & formatting check OK (16 disjoint prompts).")


def check_mock_router_tuned_backbone(device: torch.device) -> None:
    torch.manual_seed(7)
    lm = _MockCausalLM(vocab_size=64, hidden_size=32, num_layers=6)
    lm = apply_router_tuning_patch(lm).to(device).eval()
    backbone = RouterTunedBackbone(lm, model_id="mock-rt")
    assert backbone.route_layer_indices == (2, 3, 4, 5)

    ids = torch.randint(0, 64, (1, 12), device=device)
    raw_trace = backbone.capture_native_trace(
        ids, decode_steps=4, warmup_steps=2, append_source_action=False
    )
    assert raw_trace.source_feature.shape == (16, 32)
    scales = compute_action_scales(raw_trace, hidden_dim=backbone.hidden_size)
    assert len(scales) == 4 and all(s > 0 for s in scales)
    trace = append_source_action_feature(raw_trace, scales=scales)
    assert trace.source_feature.shape == (16, 33)

    head_frm, head_ckpt = train_forecast_branch(
        trace, trace, branch="head", epochs=1, batch_size=8, device=device, verbose=False
    )
    head_risk, head_risk_ckpt = train_verify_branch(
        head_frm,
        trace,
        trace,
        prefix_temperatures=head_ckpt["temperatures"],
        epochs=1,
        batch_size=8,
        device=device,
        verbose=False,
    )
    head_runner = ParallelPathRiskInference(head_frm, head_risk).to(device).eval()
    service = FPVInferenceService(
        head=head_runner, route_layers=backbone.route_layer_indices, device=device, dtype=torch.float32
    )

    strict = backbone.decode_with_fpv(
        ids, service, tau=0.0, max_new_tokens=4, source_action_scales=scales
    )
    commit = backbone.decode_with_fpv(
        ids, service, tau=1.0, max_new_tokens=4, source_action_scales=scales
    )
    assert len(strict["generated_ids"]) == 4 and len(commit["generated_ids"]) == 4
    assert commit["committed_future_steps"] > 0
    assert strict["active_layers"] + strict["skipped_layers"] == 16
    assert commit["active_layers"] + commit["skipped_layers"] == 16
    print(
        f"Mock Router-Tuning backbone OK: "
        f"strict(forecasts={strict['forecast_calls']}, committed={strict['committed_future_steps']}), "
        f"commit(forecasts={commit['forecast_calls']}, committed={commit['committed_future_steps']})"
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    route_layers = tuple(range(14, 27))  # R = 13 (matching Qwen3-0.6B/1.7B, Llama 3.2-3B)
    hidden_dim = 64
    g = torch.Generator().manual_seed(0)
    proj = torch.randn(hidden_dim, 1, generator=g)

    train_tr = make_synthetic_trace(24, route_layers, hidden_dim, proj, seed=1)
    val_tr = make_synthetic_trace(8, route_layers, hidden_dim, proj, seed=2)
    cal_tr = make_synthetic_trace(16, route_layers, hidden_dim, proj, seed=3)

    print(f"Running FPV smoke test on device={device} (R={len(route_layers)}, D_in={hidden_dim + 1})")

    # 1. Dataset preparation check.
    check_dataset_splits()

    # 2. Train Head & Tail Forecast (2 epochs each).
    head_frm, head_ckpt = train_forecast_branch(
        train_tr, val_tr, branch="head", cal_trace=cal_tr, epochs=2, batch_size=64, device=device, verbose=True
    )
    tail_frm, tail_ckpt = train_forecast_branch(
        train_tr,
        val_tr,
        branch="tail",
        teacher_model=head_frm,
        cal_trace=cal_tr,
        epochs=2,
        batch_size=64,
        device=device,
        verbose=True,
    )

    # 3. Check 3-band temperature fitting.
    head_cal_logits = predict_forecast_logits(head_frm, cal_tr, device, batch_size=64)
    temps = fit_temperatures(head_cal_logits, cal_tr.native_actions, cal_tr.valid_mask)
    assert len(temps) == len(route_layers) and all(0.5 <= t <= 2.0 for t in temps)
    assert temps[0] == 1.0
    print(f"Temperature fit OK: T[1]={temps[1]:.3f}, T[2]={temps[2]:.3f}, T[4]={temps[4]:.3f}")

    # 4. Train Head & Tail Verify.
    head_risk, head_risk_ckpt = train_verify_branch(
        head_frm, train_tr, val_tr, prefix_temperatures=temps, epochs=2, batch_size=64, device=device, verbose=True
    )
    tail_risk, tail_risk_ckpt = train_verify_branch(
        tail_frm,
        train_tr,
        val_tr,
        prefix_temperatures=tail_ckpt["temperatures"],
        epochs=2,
        batch_size=64,
        device=device,
        verbose=True,
    )

    # 5. Calibrate risk threshold tau on cal_tr.
    head_runner = ParallelPathRiskInference(head_frm, head_risk).to(device).eval()
    with torch.inference_mode():
        logits, actions, risks, _ = head_runner(
            cal_tr.source_feature.to(device),
            cal_tr.route_positions.to(device),
            cal_tr.remaining_horizon.to(device),
            cal_tr.frontier_route_index.to(device),
            tau=0.5,
        )
    assert torch.equal(risks[:, 0], torch.zeros_like(risks[:, 0]))
    valid = cal_tr.valid_mask.to(device)
    for k in range(1, risks.shape[1]):
        both_valid = valid[:, k] & valid[:, k - 1]
        assert bool((risks[both_valid, k] + 1e-6 >= risks[both_valid, k - 1]).all())

    errors = prefix_any_error_targets(
        actions.cpu(), cal_tr.native_actions, cal_tr.valid_mask, exclude_source=True
    )
    cal_res = select_risk_threshold(
        risks.cpu(), errors, cal_tr.valid_mask, budget=0.5, min_accepted=20, grid_step=0.02
    )
    print(f"Threshold calibration OK: {cal_res}")

    # 6. Checkpoint save / reload parity + FPVInferenceService walkthrough.
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        p_hf, p_hv = d / "head_forecast.pt", d / "head_verify.pt"
        p_tf, p_tv = d / "tail_forecast.pt", d / "tail_verify.pt"
        torch.save(head_ckpt, p_hf)
        torch.save(head_risk_ckpt, p_hv)
        torch.save(tail_ckpt, p_tf)
        torch.save(tail_risk_ckpt, p_tv)

        service = FPVInferenceService.from_checkpoints(
            p_hf, p_hv, p_tf, p_tv, device=device, dtype=torch.float32
        )

        sample_x = val_tr.source_feature[0]
        with torch.inference_mode():
            _, _, r_ref, _ = head_runner(
                sample_x.unsqueeze(0).to(device),
                val_tr.route_positions[0:1].to(device),
                val_tr.remaining_horizon[0:1].to(device),
                val_tr.frontier_route_index[0:1].to(device),
                tau=0.5,
            )
        out_head = service.predict_frontier(sample_x, frontier_route_index=0, tau=0.5)
        out_tail = service.predict_frontier(sample_x, frontier_route_index=8, tau=0.5)
        assert out_head["branch"] == "head" and out_tail["branch"] == "tail"
        diff = float((out_head["prefix_risk"].cpu() - r_ref.cpu()).abs().max().item())
        assert diff == 0.0, f"Reload parity mismatch: {diff}"

        ctrl = service.new_controller()
        while ctrl.frontier_route_index < len(route_layers):
            if len(ctrl.buffer) == 0:
                f = ctrl.frontier_route_index
                service.decide_token_step(ctrl, val_tr.source_feature[f], tau=0.0)
            ctrl.consume()
        assert ctrl.forecast_calls >= 1 and ctrl.verify_calls == ctrl.forecast_calls
        print(
            f"Service walkthrough (tau=0.0): forecast_calls={ctrl.forecast_calls}, "
            f"native_fallbacks={ctrl.native_fallbacks}, reload_max_diff={diff}"
        )

        ctrl2 = service.new_controller()
        while ctrl2.frontier_route_index < len(route_layers):
            if len(ctrl2.buffer) == 0:
                f = ctrl2.frontier_route_index
                service.decide_token_step(ctrl2, val_tr.source_feature[f], tau=1.0)
            ctrl2.consume()
        assert ctrl2.forecast_calls == 1 and ctrl2.native_fallbacks == 0
        print(
            f"Service walkthrough (tau=1.0): forecast_calls={ctrl2.forecast_calls}, "
            f"native_fallbacks={ctrl2.native_fallbacks}"
        )

    # 7. Mock Router-Tuning backbone capture & online FPV decode check.
    check_mock_router_tuned_backbone(device)

    print("ALL FPV SMOKE CHECKS PASSED.")


if __name__ == "__main__":
    main()
