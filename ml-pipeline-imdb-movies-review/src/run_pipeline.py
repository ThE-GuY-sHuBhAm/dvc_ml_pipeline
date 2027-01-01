"""Explicit local script runner. The normal tracked entry point is dvc.yaml."""

from pathlib import Path
import subprocess
import sys


SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
STAGES = (
    "data/data_ingestion.py",
    "data/data_preprocessing.py",
    "models/model_building.py",
    "features/feature_engineering.py",
    "models/model_evaluation.py",
)


def main() -> None:
    for script in STAGES:
        subprocess.run([sys.executable, str(SRC / script)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
