"""Writes the summary tables and the figure of an experiment."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from .settings import load_yaml

START_LABELS = {"strong": "Good starting schedule", "weak": "Weak starting schedule"}
RUN_FIELDS = ("start", "method", "seed", "start_penalty", "final_penalty", "improvement_percent",
              "critical", "contract", "fairness", "preferences", "evaluations", "steps",
              "solver_calls", "solver_seconds", "seconds", "late_results_not_used", "fingerprint")


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["start"], row["method"]), []).append(row)
    summary = []
    for (start, method), items in groups.items():
        values = [r["final_penalty"] for r in items]
        summary.append(dict(
            start=start, method=method, runs=len(values),
            mean=round(statistics.mean(values), 2), median=statistics.median(values),
            standard_deviation=round(statistics.stdev(values), 2) if len(values) > 1 else "",
            minimum=min(values), maximum=max(values),
            mean_improvement_percent=round(statistics.mean(r["improvement_percent"] for r in items), 2),
            critical_free=all(r["critical"] == 0 for r in items),
        ))
    return summary


def _write_csv(path: Path, rows: list[dict], fields) -> None:
    # utf-8-sig lets Excel show the file correctly.
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def compare_with_dissertation(rows: list[dict], table: str) -> list[dict]:
    """Our value next to the value printed in the dissertation."""
    reference = load_yaml("reference/dissertation_results.yaml")[table]
    result = []
    if reference["type"] == "runs":
        found = {(r["start"], r["method"], r["seed"]): r["final_penalty"] for r in rows}
        for start, by_method in reference["values"].items():
            for method, by_seed in by_method.items():
                for seed, value in by_seed.items():
                    if (start, method, seed) in found:
                        ours = found[start, method, seed]
                        result.append(dict(start=start, method=method, seed=seed, dissertation=value,
                                           reproduced=ours,
                                           difference_percent=round(100 * (ours - value) / value, 2)))
    for item in summarize(rows):
        value = reference.get("means", {}).get(item["start"], {}).get(item["method"])
        if value is not None:
            result.append(dict(start=item["start"], method=item["method"],
                               seed=f"mean of {item['runs']}", dissertation=value,
                               reproduced=item["mean"],
                               difference_percent=round(100 * (item["mean"] - value) / value, 2)))
    return result


def _figure(path: Path, rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    starts = [s for s in ("strong", "weak") if any(r["start"] == s for r in rows)]
    methods = list(dict.fromkeys(r["method"] for r in rows))
    figure, axes = plt.subplots(1, len(starts), figsize=(5.2 * len(starts), 4.2), squeeze=False)
    for axis, start in zip(axes[0], starts):
        for index, method in enumerate(methods):
            values = [r["final_penalty"] for r in sorted(rows, key=lambda r: r["seed"])
                      if r["start"] == start and r["method"] == method]
            if not values:
                continue
            spread = [index + 0.06 * (i - (len(values) - 1) / 2) for i in range(len(values))]
            axis.scatter(spread, values, s=32, color="#2f5d8a", zorder=3)
            axis.hlines(statistics.mean(values), index - 0.3, index + 0.3,
                        color="#c0504d", linestyles="--", zorder=2)
        axis.set_xticks(range(len(methods)), methods, rotation=25 if len(methods) > 2 else 0,
                        ha="right" if len(methods) > 2 else "center")
        axis.set_xlim(-0.6, len(methods) - 0.4)
        axis.set_title(START_LABELS[start], fontsize=11)
        axis.set_ylabel("Final penalty")
        axis.grid(axis="y", alpha=0.3)
    figure.suptitle("Final penalty by run (dashed line: mean)", fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_reports(output: Path, experiment: dict, rows: list[dict], machine: dict) -> None:
    order = {name: i for i, name in enumerate(
        [*experiment.get("methods", []), *experiment.get("sequences", {})])}
    rows = sorted(rows, key=lambda r: (r["start"], order.get(r["method"], 99), r["seed"]))
    _write_csv(output / "runs.csv", rows, RUN_FIELDS)
    summary = summarize(rows)
    _write_csv(output / "summary.csv", summary, summary[0].keys())
    if experiment.get("dissertation_table"):
        comparison = compare_with_dissertation(rows, experiment["dissertation_table"])
        if comparison:
            _write_csv(output / "comparison_with_dissertation.csv", comparison, comparison[0].keys())
    (output / "environment.json").write_text(
        json.dumps(machine, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _figure(output / "final_penalty.png", rows)
