"""Recompute Figure 13 and Appendix F statistics from the optional offline data."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_joint import write_csv, write_test_results
from fpv.evaluation import Predictions, calibrate


def load_predictions(path):
    with np.load(path, allow_pickle=False) as data:
        return Predictions(data["score"].astype(float), data["error"], data["valid"],
                           data["prompt"].astype(int))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("paper_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("replay"))
    args = parser.parse_args()
    histories = sorted(args.data.glob("*/history.json"))
    if not histories:
        parser.error("Extract fpv_paper_data.zip or set --data to its paper_data directory")
    epochs, points, ranking = [], [], []
    pairs = higher = supported = observations = 0
    for history in histories:
        model = history.parent.name
        out = args.output_dir / model
        out.mkdir(exist_ok=True, parents=True)
        records = json.loads(history.read_text())
        best = min((r for r in records if r["epoch"]), key=lambda r: r["val"]["total"])
        print(f"{model} selected epoch {best['epoch']}", flush=True)
        for row in records:
            metrics = {f"{split}_{k}": value for split in ("train", "val")
                       for k, value in row.get(split, {}).items()}
            epochs.append(dict(model=model, epoch=row["epoch"], selected=int(row is best), **metrics))

        thresholds, curve = calibrate(load_predictions(history.parent / "calibration.npz"))
        write_csv(out / "calibration.csv", curve)
        test = load_predictions(history.parent / "test.npz")
        rows, tables = write_test_results(out, test, thresholds)
        points.extend(dict(model=model, epoch=best["epoch"], **r) for r in rows)
        auc = json.loads((out / "matched_auc.json").read_text())
        ranking.append(dict(model=model, starts=int(test.valid[:, 7].sum()),
                            **{f"auc{k}": v for k, v in auc.items()}))
        observations += len(tables["prompts"])
        for p in tables["prompts"]:
            a, r = p["accepted"], p["rejected"]
            if a and r:
                pairs += 1
                higher += int(p["errors_rejected"] * a > p["errors_accepted"] * r)
        supported += sum(r["included"] for r in tables["length_detail"])

    write_csv(args.output_dir / "joint_fpv_epochs.csv", epochs)
    write_csv(args.output_dir / "sweep.csv", points)
    write_csv(args.output_dir / "matched_auc.csv", ranking)
    print(f"{sum(p['status'] == 'pass' for p in points)}/{len(points)} budgets passed")
    print(f"{pairs}/{observations} prompt pairs have both groups")
    print(f"{higher}/{pairs} have higher error among rejected prefixes")
    print(f"{supported} model, budget and length combinations meet both count thresholds")


if __name__ == "__main__":
    main()
