"""One-command end-to-end reproducible pipeline for Paper 08:
1. Run 6/6 automated unit tests
2. Run all 5 corridor-scale fleet optimization & PyTorch Constrained RL studies
3. Generate all 6 publication-grade 600-DPI SciencePlots figures (PDF + PNG)
"""
from __future__ import annotations
import subprocess
import sys
import torch  # Load torch first on Windows

from src.experiments import run_all_studies
from src.plotting import generate_all_figures


def main() -> None:
    print("Step 1/3: Running automated unit tests...")
    r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], check=False)
    if r.returncode != 0:
        sys.exit(r.returncode)

    print("\nStep 2/3: Running corridor-scale fleet POMDP & Constrained RL benchmark...")
    run_all_studies()

    print("\nStep 3/3: Generating 600-DPI vector figures...")
    generate_all_figures()
    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
