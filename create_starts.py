"""Creates the two starting schedules again, with the settings used in the dissertation.

    python create_starts.py weak     constraint programming, seconds
    python create_starts.py strong   integer linear programming, 5 minutes

The files in data/ are not changed; the result is written in results/starts/.
"""
from __future__ import annotations

import argparse
import sys

from experiment_utils.settings import ROOT
from milp_optimization.milp_solver import MILPConfig, MILPSolver
from nurse_rostering.evaluator import evaluate
from nurse_rostering.instance import parse_instance
from nurse_rostering.schedule_io import load_schedule, save_schedule, schedule_fingerprint
from structure_aware import ReconstructionConfig, ReconstructionRequest, reconstruct

FILES = {"strong": "data/start_strong_10384.json", "weak": "data/start_weak_60621.json"}


def create(kind: str):
    inst = parse_instance(str(ROOT / "data/Instance3.txt"))
    if kind == "weak":
        config = ReconstructionConfig(engine="cp_sat", objective_scope="critical_feasibility",
                                      time_limit_seconds=60, seed=8, workers=1)
        schedule = reconstruct(inst, ReconstructionRequest(critical_feasible=True), config).schedule
    else:
        # As in the dissertation, the solver chooses the number of threads itself.
        schedule = MILPSolver(inst, config=MILPConfig(time_limit_seconds=300, threads=None)).solve().schedule
    return inst, schedule


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("weak", "strong"))
    kind = parser.parse_args().kind
    inst, schedule = create(kind)
    if schedule is None:
        raise SystemExit("No schedule was found within the time limit.")
    saved = load_schedule(ROOT / FILES[kind], inst)
    total, breakdown = evaluate(schedule, inst, return_breakdown=True)
    same = schedule_fingerprint(schedule, inst) == schedule_fingerprint(saved, inst)
    target = ROOT / "results" / "starts" / f"start_{kind}_{total}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    save_schedule(target, schedule, inst, total_penalty=int(total))
    print(f"Penalty of the new schedule: {total} (in the dissertation: {evaluate(saved, inst)})")
    print(f"Critical violations: {breakdown['_tiers']['critical']}")
    print("The schedule is identical to the saved one." if same else "The schedule differs from the saved one.")


if __name__ == "__main__":
    main()
