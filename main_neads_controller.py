"""Training of NEADS as a controller that selects the improvement action (section 21.2.7).

    python main_neads_controller.py --config configs/neads_quick_test.yaml   short trial (few minutes)
    python main_neads_controller.py                                          full training (up to about 60 hours, then up to 12 hours of validation)
    python main_neads_controller.py --validate path/to/model_g06.pkl         only comparison of a saved model

An interrupted training continues from the last finished search when started again.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/neads_controller.yaml")
    parser.add_argument("--validate", nargs="+", metavar="MODEL")
    args = parser.parse_args()
    import neads_controller  # noqa: F401  (adds the NEADS library to the path)
    from experiment_utils.settings import ROOT, load_yaml
    from neads_controller.training import train, validate
    experiment = load_yaml(args.config)
    folder = ROOT / "results" / experiment["name"]
    if not args.validate:
        train(experiment, folder)
    validate(experiment, folder, args.validate or [str(p) for p in sorted(folder.glob("model_g*.pkl"))])


if __name__ == "__main__":
    main()
