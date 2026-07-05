from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_submission import audit_submission
from scripts.ensemble_submissions import EPS, ensemble_submissions
from src.utils.paths import load_paths_config, resolve_path


DEFAULT_CANDIDATES = [
    ("submission_ensemble_p_453520.csv", "weighted_probability_mean", [0.45, 0.35, 0.20]),
    ("submission_ensemble_p_503515.csv", "weighted_probability_mean", [0.50, 0.35, 0.15]),
    ("submission_ensemble_p_553015.csv", "weighted_probability_mean", [0.55, 0.30, 0.15]),
    ("submission_ensemble_p_454015.csv", "weighted_probability_mean", [0.45, 0.40, 0.15]),
    ("submission_ensemble_p_602515.csv", "weighted_probability_mean", [0.60, 0.25, 0.15]),
    ("submission_ensemble_p_532.csv", "weighted_probability_mean", [0.50, 0.30, 0.20]),
    ("submission_ensemble_l_453520.csv", "weighted_logit_mean", [0.45, 0.35, 0.20]),
    ("submission_ensemble_l_503515.csv", "weighted_logit_mean", [0.50, 0.35, 0.15]),
    ("submission_ensemble_l_553015.csv", "weighted_logit_mean", [0.55, 0.30, 0.15]),
    ("submission_ensemble_l_454015.csv", "weighted_logit_mean", [0.45, 0.40, 0.15]),
    ("submission_ensemble_l_602515.csv", "weighted_logit_mean", [0.60, 0.25, 0.15]),
    ("submission_ensemble_l_532.csv", "weighted_logit_mean", [0.50, 0.30, 0.20]),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create cheap weighted ensemble candidates from existing FREUID submissions.")
    parser.add_argument("--convnext", default=None)
    parser.add_argument("--efficientnet", default=None)
    parser.add_argument("--patch", default=None)
    parser.add_argument("--output-dir", default="outputs/submissions")
    parser.add_argument("--report-path", default="outputs/submissions/ensemble_candidate_report.csv")
    parser.add_argument("--prefix", default="")
    args = parser.parse_args()

    output_dir = resolve_path(args.output_dir)
    report_path = resolve_path(args.report_path)
    paths = [
        resolve_path(args.convnext) if args.convnext else find_submission("convnext"),
        resolve_path(args.efficientnet) if args.efficientnet else find_submission("effb3"),
        resolve_path(args.patch) if args.patch else find_submission("patch"),
    ]
    print("Using inputs:", flush=True)
    for path in paths:
        print(f"  {path}", flush=True)

    sample_path = load_paths_config()["extracted_data_dir"] / "sample_submission.csv"
    rows = []
    for filename, method, weights in DEFAULT_CANDIDATES:
        out_name = args.prefix + filename if args.prefix else filename
        output_path = output_dir / out_name
        ensemble_submissions(paths, output_path, method=method, weights=weights)
        audit_passed = True
        try:
            audit_submission(output_path, sample_path)
        except Exception as exc:
            audit_passed = False
            print(f"Audit failed for {output_path}: {exc}", flush=True)
        labels = pd.read_csv(output_path)["label"]
        rows.append(
            {
                "filename": str(output_path),
                "method": method,
                "convnext_weight": weights[0],
                "efficientnet_weight": weights[1],
                "patch_weight": weights[2],
                "min": float(labels.min()),
                "max": float(labels.max()),
                "mean": float(labels.mean()),
                "std": float(labels.std(ddof=0)),
                "unique_scores": int(labels.nunique(dropna=False)),
                "fallback_score_count": int((labels.round(12) == round(0.4231601107394163, 12)).sum()),
                "audit_passed": audit_passed,
            }
        )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote candidate report: {report_path}", flush=True)


def find_submission(kind: str) -> Path:
    root = Path("outputs/submissions")
    patterns = {
        "convnext": ["submission_convnext_apcer_t1.csv", "submission_convnext_apcer_t2.csv", "*convnext*.csv"],
        "effb3": ["submission_effb3_apcer_t1.csv", "submission_effb3_apcer_t2.csv", "*eff*b3*.csv", "*efficientnet*.csv"],
        "patch": ["submission_patch.csv", "*patch*.csv"],
    }[kind]
    for pattern in patterns:
        matches = sorted(root.glob(pattern))
        if matches:
            return matches[0].resolve()
    raise FileNotFoundError(f"Could not find {kind} submission in {root}")


if __name__ == "__main__":
    main()
