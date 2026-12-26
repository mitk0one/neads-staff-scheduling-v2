"""Check that the values in the dissertation tables match the original result files."""
import csv
import json
from statistics import mean

import pytest

from experiment_utils.settings import ROOT, load_yaml

FOLDER = ROOT / "original_results"
DISSERTATION = load_yaml(ROOT / "reference/dissertation_results.yaml")
STARTS = ("strong", "weak")


def rows(name):
    with open(FOLDER / name, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def mean_penalty(name, method):
    values = [float(r["final_penalty"]) for r in rows(name) if r["method"] == method and r["seed"]]
    return mean(values)


def test_table_21_15():
    weak = {r["method"]: r for r in rows("table_21_15/vnd_vns_weak_start.csv")}
    assert int(weak["vns"]["start_penalty"]) - int(weak["vns"]["final_penalty"]) == 9343
    assert weak["vnd"]["final_penalty"] == "42394"
    strong = {r["method"]: r["final_penalty"]
              for r in rows("table_21_15/fix_optimize_local_branching_strong_start.csv")}
    assert strong["local_branching"] == "10367"


@pytest.mark.parametrize("file, table, start, suffix", [
    ("row_1", "table_21_16", "strong", ""),
    ("row_2", "table_21_16_exploratory", "strong", "_wide"),
    ("row_3", "table_21_16_exploratory", "weak", "_wide"),
])
def test_table_21_16(file, table, start, suffix):
    found = {r["method_name"].lower() + suffix: {8: int(float(r["total_penalty"]))}
             for r in rows(f"table_21_16/{file}.csv")}
    assert found == DISSERTATION[table]["values"][start]


@pytest.mark.parametrize("start", STARTS)
def test_table_21_17(start):
    expected = DISSERTATION["table_21_17"]["means"][start]
    names = {"uniform_alns": "alns_uniform", "adaptive_alns": "alns", "vns": "vns",
             "linucb_alns": "alns_contextual_linucb", "local_branching_standard": "local_branching"}
    for name, value in expected.items():
        prefix = "linucb_" if name == "linucb_alns" else ""
        found = mean_penalty(f"table_21_17/{prefix}{start}_runs.csv", names[name])
        assert found == pytest.approx(value, abs=0.051)


def test_section_21_2_6():
    assert mean_penalty("table_21_17/linear_greedy_weak_runs.csv",
                        "alns_contextual_greedy") == pytest.approx(16329.4)
    for start, adaptive, uniform in (("strong", 8851.1, 8672.3), ("weak", 10529.9, 10629.4)):
        file = f"table_21_17/repeat_{start}_runs.csv"
        assert mean_penalty(file, "alns") == pytest.approx(adaptive)
        assert mean_penalty(file, "alns_uniform") == pytest.approx(uniform)


def test_table_21_18():
    found = {r["model"]: r for r in rows("table_21_18/custom_neat_replay_test.csv")}
    for model, mse, mae in (("custom_neat", 0.05694, 0.51673), ("disjoint_ridge", 0.03681, 0.34934)):
        assert float(found[model]["trajectory_balanced_mse"]) == pytest.approx(mse, abs=6e-6)
        assert float(found[model]["positive_reward_mae"]) == pytest.approx(mae, abs=6e-6)


@pytest.mark.parametrize("start, uniform, neads", [("strong", 8875.2, 8901.8), ("weak", 10980, 13156.2)])
def test_table_21_19(start, uniform, neads):
    found = rows(f"table_21_19/expanded_online_{start}_summary.csv")
    assert [float(r["mean"]) for r in found if r["policy"] == "uniform"] == [uniform]
    assert min(float(r["mean"]) for r in found if r["configuration"]) == neads


@pytest.mark.parametrize("file, policy, strong, weak, ratio", [
    ("table_21_20/hybrid", "scratch_no_pso_g06", 8811.5, 10867.5, 1.0258),
    ("table_21_20/hybrid", "scratch_no_pso_g12", 9715.25, 14095.5, 1.2380),
    ("table_21_20/hybrid", "scratch_short_pso_g06", 8827.75, 11643.75, 1.0619),
    ("table_21_20/hybrid", "scratch_short_pso_g12", 9121.0, 12795.5, 1.1340),
    ("table_21_20/hybrid", "uniform", 8885.5, 10309.5, 1.0),
    ("table_21_21/robust", "scratch_no_pso_g06", 8781.0, 11044.5, 0.9998),
    ("table_21_21/robust", "robust_multiseed_g12", 9401.25, 12400.0, 1.1020),
    ("table_21_21/robust", "uniform", 8898.5, 10899.25, 1.0),
])
def test_tables_21_20_and_21_21(file, policy, strong, weak, ratio):
    found = {r["start"]: float(r["mean"]) for r in rows(f"{file}_validation_summary.csv")
             if r["policy"] == policy}
    assert (found["strong"], found["weak"]) == (strong, weak)
    assert found["balanced"] == pytest.approx(ratio, abs=6e-5)


def test_table_21_22():
    expected = DISSERTATION["table_21_22"]["means"]
    found = {(r["start"], r["pipeline"]): float(r["mean"])
             for r in rows("table_21_22/pipeline_regime_summary.csv")}
    assert found == {(s, name[0]): value for s in STARTS for name, value in expected[s].items()}


@pytest.mark.parametrize("start", STARTS)
def test_tables_21_23_and_21_24(start):
    found = {int(r["seed"]): int(r["final_penalty"])
             for r in rows("table_21_23_and_21_24/final_confirmation_runs.csv") if r["start"] == start}
    assert found == DISSERTATION["table_21_23"]["values"][start]["uniform_alns"]
    summary = {r["start"]: r for r in rows("table_21_23_and_21_24/final_confirmation_summary.csv")}
    assert float(summary[start]["mean"]) == pytest.approx(mean(found.values()))
    assert json.loads(summary[start]["values"]) == [found[s] for s in sorted(found)]
