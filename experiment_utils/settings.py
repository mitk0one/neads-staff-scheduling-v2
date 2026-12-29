"""Reads the YAML configurations and builds the list of runs."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

from structure_aware import StructureSearchConfig, search_config_from_mapping

ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    path = path if path.is_absolute() else ROOT / path
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def search_seed(seed: int, stage: str, namespace: str | None) -> int:
    """Seed of the random generator used in one run.

    Without a namespace the seed is used as it is (tables 21.2.5-2 and 21.2.6-1).
    With a namespace it is derived with SHA-256, as in the comparison of the
    final stages (table 21.2.8-1) and in the independent check (table 21.2.8-2).
    """
    if not namespace:
        return int(seed)
    digest = hashlib.sha256(f"{namespace}:{seed}:{stage}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % (2**31)


def build_search_config(methods: dict, method: str, seed: int,
                        seconds: float | None, evaluations: int | None) -> StructureSearchConfig:
    if method not in methods["methods"]:
        raise ValueError(f"Unknown method: {method}. Available: {', '.join(methods['methods'])}")
    settings = copy.deepcopy(methods["methods"][method]["settings"])
    if settings.get("neighborhoods") == "action_library":
        settings["neighborhoods"] = copy.deepcopy(methods["action_library"])
    settings.update(seed=seed, time_limit_seconds=seconds, evaluation_limit=evaluations)
    return search_config_from_mapping(settings)


def expand_jobs(experiment: dict) -> list[dict]:
    """One job = one starting schedule + one method (or sequence) + one seed."""
    stages_by_name = {}
    for method in experiment.get("methods", []):
        stages_by_name[method] = [dict(method=method, seconds=experiment["time_limit_seconds"])]
    for name, stages in experiment.get("sequences", {}).items():
        stages_by_name[name] = [dict(method=m, seconds=s) for m, s in stages]
    if not stages_by_name:
        raise ValueError("The configuration must contain methods or sequences")
    jobs = []
    for start in experiment["starts"]:
        for name, stages in stages_by_name.items():
            for seed in experiment["seeds"]:
                jobs.append(dict(
                    start=start, name=name, seed=int(seed), stages=stages,
                    evaluation_limit=experiment.get("evaluation_limit"),
                    seed_namespace=experiment.get("seed_namespace"),
                ))
    return jobs


def settings_hash(job: dict, methods: dict, start_document: dict) -> str:
    """Changes when any setting that influences the result changes."""
    used = {s["method"]: methods["methods"][s["method"]]["settings"] for s in job["stages"]}
    text = json.dumps([job, used, methods["action_library"], start_document],
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
