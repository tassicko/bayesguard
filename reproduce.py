"""Recompute all research outputs. Run from the repository root."""
from pathlib import Path
from subprocess import run
import sys


def execute(module, *args):
    print(f"Running {module} {' '.join(args)}", flush=True)
    run([sys.executable, "-m", module, *args], check=True)


if __name__ == "__main__":
    if not Path("data/raw/profile.txt").exists():
        sys.exit("Extract the UCI archive into data/raw first. See data/README.md.")
    execute("src.preprocessing")
    execute("src.exploration")
    execute("src.feature_extraction")
    execute("src.bayesian_network")
    execute("src.parameters")
    execute("src.benchmark_inference")
    execute("src.evaluation")
    execute("src.refinement")
    execute("src.refinement", "--gap", "10")
    execute("src.severity_evaluation")
    execute("pytest", "-q", "tests")
    execute("verify_results")
