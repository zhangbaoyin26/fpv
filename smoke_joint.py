"""Run the public training, calibration, selection and decode pipeline without downloads."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from fpv import (FPVInferenceService, RouterTunedBackbone, apply_router_tuning_patch,
                 load_joint, select)
from smoke_demo import _MockCausalLM, make_synthetic_trace

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args), "--device", "cpu"],
                   check=True)


def main():
    torch.manual_seed(43)
    backbone = RouterTunedBackbone(apply_router_tuning_patch(_MockCausalLM()).eval())
    layers = backbone.route_layer_indices
    proj = torch.randn(backbone.hidden_size, 1)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        splits = ("train", "risk_native", "val", "calibration", "test")
        for seed, name in enumerate(splits):
            t = make_synthetic_trace(12, layers, backbone.hidden_size, proj, seed=seed)
            t.sample_id *= 100000
            t.save(d / (name + ".pt"))
        scales = d / "action_scales.json"
        scales.write_text(json.dumps([1.0] * len(layers)))
        run("train_forecast.py", "--train-trace", d/"train.pt", "--val-trace", d/"val.pt",
            "--epochs", 1, "--output-dir", d)
        run("train_joint.py", "--head", d/"head_forecast.pt", "--tail", d/"tail_forecast.pt",
            "--train-trace", d/"train.pt", d/"risk_native.pt", "--val-trace", d/"val.pt",
            "--action-scales", scales, "--epochs", 2, "--output-dir", d)
        history = json.loads((d/"history.json").read_text())
        norms = json.loads((d/"gradients.json").read_text())
        assert len(norms) == 12 and all(x > 0 for x in norms.values())
        run("evaluate_joint.py", "--checkpoint", d/"selected.pt", "--cal-trace", d/"calibration.pt",
            "--test-trace", d/"test.pt", "--output-dir", d, "--min-paths", 1)
        path = d / "joint_fpv.pt"
        model, config = load_joint(path)
        assert config["epoch"] == min(history[1:], key=lambda r: r["val"]["total"])["epoch"]
        with (d/"sweep.csv").open() as f:
            assert len(list(csv.DictReader(f))) == 20
        service = FPVInferenceService.from_joint(path, budget=100)
        actions, risk, k = select(model, config, t.source_feature, t.route_positions,
                                  t.remaining_horizon, t.frontier_route_index, 100)
        assert torch.equal(k, t.remaining_horizon - 1)
        for i in range(len(layers)):
            mask = t.frontier_route_index == i
            out = service.predict_frontier(t.source_feature[mask], i)
            end = len(layers) - i - 1
            assert torch.equal(out["future_k"], k[mask])
            assert torch.equal(out["future_actions"], actions[mask, :end])
            torch.testing.assert_close(out["prefix_risk"][:, 1:], risk[mask, :end])
            assert (out["prefix_risk"].diff(dim=1) >= 0).all()
        ids = torch.randint(0, 64, (1, 12))
        strict = backbone.decode_with_fpv(ids, service, tau=0.0, max_new_tokens=4)
        full = backbone.decode_with_fpv(ids, service, max_new_tokens=4)
        assert strict["native_router_calls"] == 4 * len(layers)
        assert full["native_router_calls"] == 4
        assert full["committed_future_steps"] == 4 * (len(layers) - 1)
        # Force one future action per call. Each committed action seeds the next call.
        def one_step(source, frontier, tau):
            size = len(layers) - frontier
            scores = torch.ones(1, size)
            scores[:, :2] = 0
            return {"actions": torch.ones(1, size, dtype=torch.long), "prefix_risk": scores}

        service.predict_frontier = one_step
        chain = backbone.decode_with_fpv(ids, service, tau=0.5, max_new_tokens=4)
        assert chain["forecast_calls"] == 4 * (len(layers) - 1)
        assert chain["native_router_calls"] == 4
        assert chain["committed_future_steps"] == 4 * (len(layers) - 1)
        print("Joint FPV smoke test passed (synthetic prompts and mock backbone).")


if __name__ == "__main__":
    main()
