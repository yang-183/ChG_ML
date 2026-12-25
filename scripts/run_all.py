"""Run full pipeline for one or all properties."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.path_display import install_relative_diagnostics

install_relative_diagnostics()

from config.property_config import ALL_PROPERTIES
import subprocess
import argparse


def run_property(prop, seed, trials):
    """Run full pipeline for one property."""
    print(f"\n{'='*60}")
    print(f"Processing {prop}")
    print(f"{'='*60}\n")

    # Step 1: Preprocess
    print(f"[1/4] Preprocessing...")
    subprocess.run([sys.executable, "scripts/run_preprocess.py",
                   "--property", prop, "--seed", str(seed)], check=True)

    # Step 2: Train
    print(f"[2/4] Training...")
    cmd = [sys.executable, "scripts/run_train.py",
           "--property", prop, "--seed", str(seed), "--trials", str(trials)]
    subprocess.run(cmd, check=True)

    # Step 3: Visualize
    print(f"[3/4] Generating visualizations...")
    subprocess.run([sys.executable, "scripts/run_visualize.py",
                   "--property", prop], check=True)

    # Step 4: SHAP analysis
    print(f"[4/4] SHAP analysis...")
    subprocess.run([sys.executable, "scripts/run_shap.py",
                   "--property", prop], check=True)

    print(f"\n[OK] {prop} completed!\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--property", choices=ALL_PROPERTIES + ["all"], default="all")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--trials", type=int, default=800)
    args = parser.parse_args()

    props = ALL_PROPERTIES if args.property == "all" else [args.property]

    for prop in props:
        run_property(prop, args.seed, args.trials)

    print(f"\n{'='*60}")
    print(f"All tasks completed!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
