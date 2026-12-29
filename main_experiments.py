"""Main entry point: improving a finished staff schedule (version 2 of the task).

    python main_experiments.py                                  independent check (table 21.2.8-2)
    python main_experiments.py --config configs/quick_test.yaml short trial run
    python main_experiments.py --dry-run                        shows only the number of runs and the time

An interrupted experiment continues from where it stopped when started again.
"""
from __future__ import annotations

import argparse
import os
import sys

# One thread per run, as in the dissertation. Must be set before numpy is loaded.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    from experiment_utils.runner import run_experiment
    run_experiment(args.config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
