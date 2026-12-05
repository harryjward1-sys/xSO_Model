"""Run the complete xSO workflow from data download through scored outputs."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use files already present in data/raw/.",
    )
    args = parser.parse_args()
    stages = [
        "01_download_data.py",
        "02_extract_events.py",
        "03_create_shot_dataset.py",
        "04_create_nonshot_dataset.py",
        "05_feature_engineering.py",
        "06_train_model.py",
        "07_validate_model.py",
        "08_generate_rankings.py",
    ]
    if args.skip_download:
        stages = stages[1:]
    for stage in stages:
        command = [sys.executable, str(SCRIPTS / stage)]
        print(f"\n==> {stage}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
