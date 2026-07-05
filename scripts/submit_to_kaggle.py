from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


COMPETITION_SLUG = "the-freuid-challenge-2026-ijcai-ecai"
DEFAULT_SUBMISSION_PATH = Path("outputs/submissions/submission_baseline.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit a local FREUID CSV to Kaggle.")
    parser.add_argument("--submission-path", type=Path, default=None, help="Path to submission CSV.")
    parser.add_argument("--message", default="Local FREUID baseline submission", help="Kaggle submission message.")
    parser.add_argument("--yes", action="store_true", help="Submit without interactive confirmation.")
    args = parser.parse_args()

    submission_path = choose_submission_path(args.submission_path)
    kaggle_command = get_kaggle_command()
    print_submission_preview(submission_path)

    if not args.yes and not confirm_submission(submission_path):
        raise SystemExit("Submission cancelled.")

    command = [
        *kaggle_command,
        "competitions",
        "submit",
        "-c",
        COMPETITION_SLUG,
        "-f",
        str(submission_path),
        "-m",
        args.message,
    ]
    print("Running Kaggle submission command...")
    print(" ".join(quote_part(part) for part in command))
    result = subprocess.run(command, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(f"Kaggle submission failed with exit code {result.returncode}.")
    print("Kaggle submission finished.")


def choose_submission_path(explicit_path: Path | None) -> Path:
    if explicit_path is not None:
        path = explicit_path
    elif DEFAULT_SUBMISSION_PATH.exists():
        path = DEFAULT_SUBMISSION_PATH
    else:
        path = DEFAULT_SUBMISSION_PATH

    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Submission file not found: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Submission file should be a CSV: {path}")
    return path


def get_kaggle_command() -> list[str]:
    if shutil.which("kaggle") is not None:
        return ["kaggle"]
    return [sys.executable, "-m", "kaggle"]


def print_submission_preview(path: Path, max_lines: int = 6) -> None:
    size_mb = path.stat().st_size / (1024**2)
    print(f"Submission path: {path}")
    print(f"File size: {size_mb:.2f} MB")
    print("First lines:")
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for index, line in enumerate(handle):
            if index >= max_lines:
                break
            print(line.rstrip())


def confirm_submission(path: Path) -> bool:
    answer = input(f"Submit {path.name} to Kaggle competition {COMPETITION_SLUG}? [y/N] ")
    return answer.strip().lower() in {"y", "yes"}


def quote_part(value: str) -> str:
    if " " in value or '"' in value:
        return '"' + value.replace('"', '\\"') + '"'
    return value


if __name__ == "__main__":
    main()
