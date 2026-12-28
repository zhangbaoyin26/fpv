"""Calibrate a joint FPV bundle and/or run a held-out static budget sweep."""
import argparse
import csv
import json
from pathlib import Path

import torch

from fpv.evaluation import calibrate, evaluate, matched_auc, predict_trace, screening_tables
from fpv.joint import load_joint
from fpv.trace import PathTraceBatch


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def write_test_results(out, test, thresholds, min_paths=300):
    rows = evaluate(test, thresholds, min_paths)
    tables = screening_tables(test, thresholds)
    for name, records in tables.items():
        if records:
            write_csv(out / f"{name}.csv", records)
    two_step = {r["budget"]: r for r in tables["length_detail"] if r["length"] == 2}
    for row in rows:
        if row["budget"] in two_step:
            counts = two_step[row["budget"]]
            a = counts["accepted"] - counts["wrong_accepted"]
            r = counts["rejected"] - counts["wrong_rejected"]
            wrong = counts["wrong_accepted"] + counts["wrong_rejected"]
            row.update(caught=counts["wrong_rejected"] / wrong if wrong else None,
                       retained=a / (a + r) if a + r else None)
    write_csv(out / "sweep.csv", rows)
    (out / "matched_auc.json").write_text(json.dumps(matched_auc(test), indent=2) + "\n")
    print(f"{sum(r['status']=='pass' for r in rows)}/20 budgets passed on test")
    return rows, tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cal-trace", type=Path)
    parser.add_argument("--test-trace", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--min-paths", type=int, default=300)
    args = parser.parse_args()
    if not (args.cal_trace or args.test_trace):
        parser.error("Provide a calibration trace, a test trace, or both")
    if args.cal_trace and args.test_trace and args.cal_trace.resolve() == args.test_trace.resolve():
        parser.error("Calibration and test require disjoint prompts")
    if args.cal_trace and args.test_trace:
        meta = [path.with_suffix(".meta.json") for path in (args.cal_trace, args.test_trace)]
        if all(path.exists() for path in meta):
            cal_ids, test_ids = (set(json.loads(p.read_text())["prompt_hashes"]) for p in meta)
            if cal_ids & test_ids:
                parser.error("Calibration and test traces contain shared prompts")
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    net, config = load_joint(args.checkpoint, args.device)
    if args.cal_trace:
        cal = predict_trace(net, config, PathTraceBatch.load(args.cal_trace))
        thresholds, curve = calibrate(cal, args.min_paths)
        write_csv(out / "calibration.csv", curve)
        # Keep original FP32 training weights, even when scoring in BF16.
        bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        bundle["thresholds"] = config["thresholds"] = thresholds
        torch.save(bundle, out / "joint_fpv.pt")
        print(f"Calibrated {len(thresholds)} budgets in {out/'joint_fpv.pt'}")
    if args.test_trace:
        if not config["thresholds"]:
            parser.error("Calibrate the selected checkpoint before testing")
        test = predict_trace(net, config, PathTraceBatch.load(args.test_trace))
        write_test_results(out, test, config["thresholds"], args.min_paths)


if __name__ == "__main__":
    main()
