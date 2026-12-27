"""Rebuild the paper's data, figures, tables and quoted numbers from the archived results.

usage: python -m paper.reproduce [--skip-simulation]

Everything goes to ``build/``. The archived results are not changed. The run takes about
two minutes; ``--skip-simulation`` leaves out the two parts that simulate and takes about
twenty seconds.
"""

import argparse
import subprocess
import sys

from .common import ROOT

STEPS = ["build_data", "figures", "tables", "exploratory"]
SIMULATION = ["simulator_checks", "information_limit"]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--skip-simulation", action="store_true")
    args = parser.parse_args()
    for step in STEPS + ([] if args.skip_simulation else SIMULATION) + ["check_values"]:
        print(f"\n== paper.{step}", flush=True)
        subprocess.run([sys.executable, "-m", f"paper.{step}"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
