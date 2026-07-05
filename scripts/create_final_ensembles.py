from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_submission import audit_submission
from scripts.ensemble_submissions import ensemble_submissions
from src.utils.paths import load_paths_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create FREUID final probability-weighted ensemble candidates.")
    parser.add_argument("--convnext", default="outputs/submissions/submission_convnext_apcer_t1.csv")
    parser.add_argument("--efficientnet", default="outputs/submissions/submission_effb3_apcer_t1.csv")
    parser.add_argument("--patch", default="outputs/submissions/submission_patch.csv")
    parser.add_argument("--forensic", default="outputs/submissions/submission_forensic_features.csv")
    parser.add_argument("--foundation", default="outputs/submissions/submission_foundation_features.csv")
    args = parser.parse_args()

    sample_path = load_paths_config()["extracted_data_dir"] / "sample_submission.csv"
    convnext = resolve_path(args.convnext)
    efficientnet = resolve_path(args.efficientnet)
    patch = resolve_path(args.patch)
    forensic = resolve_path(args.forensic)
    foundation = resolve_path(args.foundation)

    jobs = [
        ("outputs/submissions/submission_ensemble_plus_forensic_1.csv", [convnext, efficientnet, patch, forensic], [0.50, 0.25, 0.15, 0.10]),
        ("outputs/submissions/submission_ensemble_plus_forensic_2.csv", [convnext, efficientnet, patch, forensic], [0.45, 0.30, 0.15, 0.10]),
    ]
    if foundation.exists():
        jobs.extend(
            [
                ("outputs/submissions/submission_ensemble_plus_foundation_1.csv", [convnext, efficientnet, patch, foundation], [0.40, 0.25, 0.10, 0.25]),
                ("outputs/submissions/submission_ensemble_all_1.csv", [convnext, efficientnet, patch, forensic, foundation], [0.40, 0.25, 0.10, 0.10, 0.15]),
                ("outputs/submissions/submission_ensemble_all_2.csv", [convnext, efficientnet, patch, forensic, foundation], [0.35, 0.25, 0.10, 0.10, 0.20]),
            ]
        )
    else:
        print(f"Foundation submission not found, skipping foundation ensembles: {foundation}", flush=True)

    for output, inputs, weights in jobs:
        missing = [path for path in inputs if not path.exists()]
        if missing:
            print(f"Skipping {output}; missing inputs: {missing}", flush=True)
            continue
        output_path = resolve_path(output)
        ensemble_submissions(inputs, output_path, method="weighted_probability_mean", weights=weights)
        audit_submission(output_path, sample_path)


if __name__ == "__main__":
    main()
