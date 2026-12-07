"""Run the simulated experiment on a Kaggle (or Colab) GPU.

All training data are SIMULATED. Paste into a Kaggle notebook cell (Settings: GPU T4 or P100,
Internet on) or run ``python scripts/kaggle_train.py`` there. Nothing personal is needed: the
simulator downloads no data.

Run 2 design (see docs/results.md): fresh scenes every epoch so the network cannot memorise a fixed
training set; the same held-out test seeds as run 1, so the two runs compare fairly.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/utkarsh12377/BhuDrishti---land-subsidence-and-infrastructure-risk-mapping-in-India.git"
WORK = Path(os.environ.get("BHUDRISHTI_WORK", "/kaggle/working"))


def sh(*cmd: str, cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


def main() -> None:
    repo = WORK / "BhuDrishti"
    if not repo.exists():
        sh("git", "clone", "--depth", "1", REPO, str(repo))
    sh(sys.executable, "-m", "pip", "install", "-q", "-e", ".[ml]", cwd=repo)
    sh(
        sys.executable, "scripts/experiment_sim.py",
        "--fresh", "--workers", "4", "--device", "cuda",
        "--n-train", "20000", "--epochs", "24",
        "--ft-train", "8000", "--ft-epochs", "10",
        "--n-val", "300", "--n-test", "150",
        "--base", "32", "--mc-samples", "16",
        "--runs", str(WORK / "runs_run2"), "--out", str(WORK / "results_run2"),
        cwd=repo,
    )  # fmt: skip
    print(f"Done. Download {WORK / 'results_run2'} and copy it to results/simulated_run2/.")


if __name__ == "__main__":
    main()
