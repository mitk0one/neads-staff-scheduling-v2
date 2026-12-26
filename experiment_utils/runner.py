"""Runs the experiments and keeps one small result file per run."""
from __future__ import annotations

import json
import platform
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from nurse_rostering.evaluator import evaluate
from nurse_rostering.instance import parse_instance
from nurse_rostering.schedule_io import load_schedule, save_schedule, schedule_fingerprint
from structure_aware import run_structure_search

from .reporting import write_reports
from .settings import ROOT, build_search_config, expand_jobs, load_yaml, search_seed, settings_hash


def run_job(job: dict, methods: dict, instance_path: str, start_path: str) -> dict:
    """Execute one run. The best schedule of one stage starts the next stage."""
    inst = parse_instance(str(ROOT / instance_path))
    schedule = load_schedule(ROOT / start_path, inst)
    start_penalty = int(evaluate(schedule, inst))
    evaluations = attempts = solver_calls = overruns = 0
    solver_seconds = 0.0
    actions: dict[str, int] = {}
    progress = [[0.0, start_penalty]]
    clock = time.perf_counter()
    for stage in job["stages"]:
        seed = search_seed(job["seed"], _stage_label(stage["method"]), job["seed_namespace"])
        random.seed(seed)
        np.random.seed(seed)
        config = build_search_config(methods, stage["method"], seed,
                                     stage["seconds"], job["evaluation_limit"])
        offset = time.perf_counter() - clock
        result = run_structure_search(inst, schedule, config)
        info = result.diagnostics
        schedule = result.schedule
        evaluations += info["evaluation_count"]
        attempts += info["neighborhood_attempts"]
        solver_calls += info["reconstruction_calls"]
        solver_seconds += info["solver_phase_seconds"]
        for event in result.events:
            overruns += bool(event.get("deadline_overrun"))
            label = event.get("selected_action_id") or event.get("neighborhood", "unknown")
            actions[label] = actions.get(label, 0) + 1
        progress += [[round(offset + h["elapsed_seconds"], 1), int(h["total_penalty"])]
                     for h in info["best_so_far_history"] if h["total_penalty"] < progress[-1][1]]
    seconds = time.perf_counter() - clock
    # The final schedule is always rescored independently of the search.
    total, breakdown = evaluate(schedule, inst, return_breakdown=True)
    tiers = breakdown["_tiers"]
    return dict(
        start=job["start"], method=job["name"], seed=job["seed"],
        start_penalty=start_penalty, final_penalty=int(total),
        improvement_percent=round(100 * (start_penalty - total) / start_penalty, 2),
        critical=int(tiers["critical"]), contract=int(tiers["contract"]),
        fairness=int(tiers["fairness"]), preferences=int(tiers["soft"]),
        evaluations=int(evaluations), steps=int(attempts), solver_calls=int(solver_calls),
        solver_seconds=round(solver_seconds, 1), seconds=round(seconds, 1),
        late_results_not_used=int(overruns), progress=progress, action_counts=actions,
        fingerprint=schedule_fingerprint(schedule, inst), schedule=schedule,
    )


def _stage_label(method: str) -> str:
    """Stage names used when the original seeds were derived."""
    return "uniform" if method == "uniform_alns" else method


def _run_and_save(job, methods, instance_path, start_path, target, key) -> dict:
    row = run_job(job, methods, instance_path, start_path)
    inst = parse_instance(str(ROOT / instance_path))
    details = {k: v for k, v in row.items() if k != "schedule"}
    temporary = Path(str(target) + ".tmp")
    save_schedule(temporary, row["schedule"], inst, settings_hash=key, **details)
    temporary.replace(target)
    return row


def _finished(path: Path, key: str) -> dict | None:
    if not path.exists():
        return None
    row = json.loads(path.read_text(encoding="utf-8"))
    return row if row.get("settings_hash") == key else None


def run_experiment(config_path: str, *, dry_run: bool = False) -> Path:
    experiment = load_yaml(config_path)
    methods = load_yaml(experiment.get("methods_file", "configs/methods.yaml"))
    output = ROOT / "results" / experiment["name"]
    folder = output / "runs"
    starts = {name: json.loads((ROOT / path).read_text(encoding="utf-8"))
              for name, path in experiment["starts"].items()}
    jobs = expand_jobs(experiment)
    pending, rows = [], []
    for job in jobs:
        key = settings_hash(job, methods, starts[job["start"]])
        target = folder / f"{job['start']}_{job['name']}_seed{job['seed']:04d}.json"
        done = _finished(target, key)
        if done:
            rows.append(done)
        else:
            pending.append((job, methods, experiment["instance"],
                            experiment["starts"][job["start"]], target, key))
    workers = int(experiment.get("parallel_runs", 1))
    hours = sum(s["seconds"] for job, *_ in pending for s in job["stages"]) / 3600 / workers
    print(f"Experiment: {experiment['name']}")
    print(f"Runs: {len(jobs)}, already finished: {len(rows)}, remaining: {len(pending)}")
    longest = f"{hours:.1f} hours" if hours >= 1 else f"{hours * 60:.0f} minutes"
    print(f"Longest expected time: about {longest}\n")
    if dry_run:
        return output
    folder.mkdir(parents=True, exist_ok=True)

    def report(row: dict) -> None:
        rows.append(row)
        print(f"[{len(rows)}/{len(jobs)}] {row['start']:<7} {row['method']:<24} "
              f"seed {row['seed']:<5} {row['start_penalty']} -> {row['final_penalty']} "
              f"({row['evaluations']} evaluations, {row['seconds']:.0f} s)", flush=True)
        write_reports(output, experiment, rows, _machine())

    if workers == 1:
        for item in pending:
            report(_run_and_save(*item))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for future in as_completed([pool.submit(_run_and_save, *item) for item in pending]):
                report(future.result())
    write_reports(output, experiment, rows, _machine())
    print(f"\nResults saved in {output.relative_to(ROOT)}")
    return output


def _machine() -> dict:
    import ortools
    import scipy
    return dict(python=platform.python_version(), system=platform.system(),
                processor=platform.processor() or platform.machine(), numpy=np.__version__,
                scipy=scipy.__version__, ortools=ortools.__version__)
