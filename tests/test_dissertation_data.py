"""Quick checks (a few seconds) that the data and settings match the dissertation."""
import pytest

from experiment_utils.settings import ROOT, build_search_config, expand_jobs, load_yaml, search_seed
from nurse_rostering.evaluator import evaluate
from nurse_rostering.instance import parse_instance
from nurse_rostering.schedule_io import load_schedule


@pytest.fixture(scope="module")
def inst():
    return parse_instance(str(ROOT / "data/Instance3.txt"))


# Table 21.2.2-2: total, contract, fairness, preferences
@pytest.mark.parametrize("file, expected", [
    ("start_strong_10384.json", (10384, 8700, 1404, 280)),
    ("start_weak_60621.json", (60621, 54100, 5241, 1280)),
])
def test_starting_schedules(inst, file, expected):
    schedule = load_schedule(ROOT / "data" / file, inst)
    total, breakdown = evaluate(schedule, inst, return_breakdown=True)
    tiers = breakdown["_tiers"]
    assert tiers["critical"] == 0
    assert (total, tiers["contract"], tiers["fairness"], tiers["soft"]) == expected


def test_instance_size(inst):
    assert (len(inst.nurse_ids), inst.horizon) == (20, 14)


def test_action_library_has_16_actions():
    assert len(load_yaml("configs/methods.yaml")["action_library"]) == 16


def test_all_configurations_can_be_read():
    methods = load_yaml("configs/methods.yaml")
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        experiment = load_yaml(path)
        if "starts" not in experiment or "training" in experiment:
            continue
        for job in expand_jobs(experiment):
            for stage in job["stages"]:
                build_search_config(methods, stage["method"], 1, stage["seconds"], 400)


def test_independent_check_settings():
    experiment = load_yaml("configs/experiment.yaml")
    assert experiment["seeds"] == [16, 17, 18, 19, 20]
    assert experiment["time_limit_seconds"] == 1800
    assert len(expand_jobs(experiment)) == 10


def test_search_seed_is_stable():
    assert search_seed(8, "uniform", None) == 8
    first = search_seed(16, "uniform", "final-pipeline-v1")
    assert first == search_seed(16, "uniform", "final-pipeline-v1") != search_seed(17, "uniform", "final-pipeline-v1")
