from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    kaggle_path = shutil.which("kaggle")
    command_prefix = ["kaggle"] if kaggle_path is not None else [sys.executable, "-m", "kaggle"]

    print(f"Kaggle CLI: {kaggle_path or 'python -m kaggle'}")
    print(f"Expected Windows credential path: {Path.home() / '.kaggle' / 'kaggle.json'}")
    print("Checking authentication with: kaggle competitions list")

    result = subprocess.run(
        command_prefix + ["competitions", "list"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        print(result.stdout.strip())
        print(result.stderr.strip())
        raise SystemExit(
            "Kaggle CLI is installed but authentication failed. Run `kaggle auth login`, or place your Kaggle credential file under %USERPROFILE%\\.kaggle\\ as documented by your Kaggle CLI version."
        )

    print("Kaggle CLI authentication looks OK.")
    preview = "\n".join(result.stdout.splitlines()[:8])
    if preview:
        print(preview)


if __name__ == "__main__":
    main()
