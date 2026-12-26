"""Reusable structure-aware neighborhood plans for Phase 1B search.

Operators select or directly edit a bounded roster region.  They never decide
whether a candidate is accepted; VND/VNS apply their own canonical policy.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from nurse_rostering.evaluator import FAIRNESS_UNDESIRABLE_SHIFTS, OFF_SHIFT, TIER_CRITERIA
from nurse_rostering.instance import NurseRosteringInstance
from .representation import Cell


OPERATORS = {
    "shift_reassign",
    "same_day_swap",
    "multi_nurse_cycle",
    "block_swap",
    "weekend_block_swap",
    "targeted_reconstruct",
    "random_reconstruct",
    "fix_and_optimize",
    "local_branching",
}
ALL_CRITERIA = tuple(c for values in TIER_CRITERIA.values() for c in values)
EXACT_OPERATORS = {"targeted_reconstruct", "random_reconstruct", "fix_and_optimize", "local_branching"}
COORDINATED_FAMILIES = {
    "auto", "criterion", "weekend_linked", "rest_linked",
    "work_pattern_linked", "fairness_linked", "fairness_transfer",
    "workload_quota", "workload_balancing", "shift_quota_balancing",
    "preference_linked", "staffing_efficiency", "mixed",
}


@dataclass(frozen=True)
class NeighborhoodSize:
    nurses: int = 2
    window_days: int = 3
    block_days: int = 2
    max_changes: int | None = None

    def __post_init__(self) -> None:
        for name in ("nurses", "window_days", "block_days"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"neighborhood size {name} must be a positive integer")
        if self.max_changes is not None and (
            type(self.max_changes) is not int or self.max_changes < 1
        ):
            raise ValueError("neighborhood max_changes must be a positive integer")


DEFAULT_SIZE_PROFILES: dict[str, NeighborhoodSize] = {
    "small": NeighborhoodSize(nurses=2, window_days=3, block_days=2, max_changes=4),
    "medium": NeighborhoodSize(nurses=4, window_days=7, block_days=3, max_changes=12),
    "large": NeighborhoodSize(nurses=6, window_days=10, block_days=5, max_changes=30),
}


@dataclass(frozen=True)
class NeighborhoodSpec:
    name: str
    label: str | None = None
    size: str = "small"
    trials: int = 1
    engine: str | None = None
    work_off: str = "released"
    target_criteria: tuple[str, ...] = ()
    targeted: bool = True
    effort_tier: str = "default"
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name not in OPERATORS:
            raise ValueError(f"unknown neighborhood {self.name!r}; allowed: {sorted(OPERATORS)}")
        if type(self.trials) is not int or self.trials < 1:
            raise ValueError("neighborhood trials must be a positive integer")
        if self.label is not None and (not isinstance(self.label, str) or not self.label.strip()):
            raise ValueError("neighborhood label must be a non-empty string or null")
        if self.engine not in (None, "milp", "cp_sat"):
            raise ValueError("neighborhood engine must be milp or cp_sat")
        if self.work_off not in ("locked", "released"):
            raise ValueError("neighborhood work_off must be locked or released")
        if not isinstance(self.effort_tier, str) or not self.effort_tier.strip():
            raise ValueError("neighborhood effort_tier must be a non-empty string")
        unknown = set(self.target_criteria) - set(ALL_CRITERIA)
        if unknown:
            raise ValueError(f"unknown target criteria: {sorted(unknown)}")
        if self.name not in EXACT_OPERATORS and self.engine:
            raise ValueError(f"cheap neighborhood {self.name} cannot select a solver engine")
        unknown_parameters = set(self.parameters) - {
            "max_changes", "radius", "family", "adjacent_days", "partner_count",
            "time_limit_seconds", "solver_time_limits", "retry_if", "linked_weekends",
            "target_policy",
        }
        if unknown_parameters:
            raise ValueError(f"unknown neighborhood parameters: {sorted(unknown_parameters)}")
        if "max_changes" in self.parameters and (
            type(self.parameters["max_changes"]) is not int
            or self.parameters["max_changes"] < 1
        ):
            raise ValueError("neighborhood parameter max_changes must be a positive integer")
        if "radius" in self.parameters and (
            type(self.parameters["radius"]) is not int or self.parameters["radius"] < 1
        ):
            raise ValueError("neighborhood parameter radius must be a positive integer")
        if self.name == "local_branching" and "radius" not in self.parameters:
            raise ValueError("local_branching requires parameters.radius")
        if self.name == "local_branching" and self.work_off != "released":
            raise ValueError("local_branching requires released Work/Off decisions")
        if self.name == "local_branching" and self.targeted:
            raise ValueError("local_branching uses a global Hamming ball and requires target: random")
        if self.name == "local_branching" and "max_changes" in self.parameters:
            raise ValueError("local_branching uses parameters.radius; max_changes is ambiguous")
        if "adjacent_days" in self.parameters and (
            type(self.parameters["adjacent_days"]) is not int
            or self.parameters["adjacent_days"] < 0
        ):
            raise ValueError("neighborhood parameter adjacent_days must be a nonnegative integer")
        if "partner_count" in self.parameters and (
            type(self.parameters["partner_count"]) is not int
            or self.parameters["partner_count"] < 1
        ):
            raise ValueError("neighborhood parameter partner_count must be a positive integer")
        if "linked_weekends" in self.parameters and (
            type(self.parameters["linked_weekends"]) is not int
            or self.parameters["linked_weekends"] < 1
        ):
            raise ValueError("neighborhood parameter linked_weekends must be a positive integer")
        if "time_limit_seconds" in self.parameters:
            value = self.parameters["time_limit_seconds"]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("neighborhood time_limit_seconds must be positive and finite")
        limits = self.parameters.get("solver_time_limits")
        if limits is not None:
            if not isinstance(limits, Sequence) or isinstance(limits, (str, bytes)) \
                    or len(limits) != self.trials:
                raise ValueError("solver_time_limits must contain one value per trial")
            if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
                   for value in limits):
                raise ValueError("solver_time_limits values must be positive and finite")
        if "time_limit_seconds" in self.parameters and limits is not None:
            raise ValueError("use either time_limit_seconds or solver_time_limits, not both")
        if ("time_limit_seconds" in self.parameters or limits is not None) \
                and self.name not in EXACT_OPERATORS:
            raise ValueError("per-neighborhood solver time applies only to exact operators")
        retry_if = str(self.parameters.get("retry_if", "never"))
        if retry_if not in {"never", "no_feasible", "no_improvement"}:
            raise ValueError("retry_if must be never, no_feasible, or no_improvement")
        if retry_if != "never" and self.name != "local_branching":
            raise ValueError("retry_if is supported only by local_branching")
        if retry_if != "never" and self.trials < 2:
            raise ValueError("a Local Branching retry policy requires at least two trials")
        target_policy = str(self.parameters.get("target_policy", "weighted"))
        if target_policy not in {"weighted", "cycle_active"}:
            raise ValueError("target_policy must be weighted or cycle_active")
        if target_policy != "weighted" and self.name != "fix_and_optimize":
            raise ValueError("target_policy applies only to fix_and_optimize")
        family = str(self.parameters.get("family", "auto"))
        if family not in COORDINATED_FAMILIES:
            raise ValueError(f"unknown coordinated neighborhood family {family!r}")
        if self.name != "fix_and_optimize" and family != "auto":
            raise ValueError("parameters.family is supported only by fix_and_optimize")

    @property
    def identifier(self) -> str:
        if self.label:
            return f"{self.name}:{self.label}"
        suffix = (
            f":{self.work_off}:{self.engine or 'default'}"
            if self.name in EXACT_OPERATORS else ""
        )
        if self.name == "local_branching":
            suffix += f":k{self.parameters['radius']}"
        elif self.name == "fix_and_optimize":
            suffix += f":{self.parameters.get('family', 'auto')}"
        limits = self.parameters.get("solver_time_limits")
        if limits is not None:
            suffix += ":t" + "-".join(f"{float(value):g}" for value in limits)
        elif "time_limit_seconds" in self.parameters:
            suffix += f":t{float(self.parameters['time_limit_seconds']):g}"
        return f"{self.name}:{self.size}{suffix}"


@dataclass
class NeighborhoodPlan:
    operator: str
    kind: str
    size: str
    cells: frozenset[Cell]
    selected_nurses: tuple[str, ...]
    selected_days: tuple[int, ...]
    allows_work_off_change: bool
    targeted_criterion: str | None
    engine: str | None = None
    max_changes: int | None = None
    schedule: list[list[str]] | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def compact_summary(self) -> dict[str, Any]:
        days = list(self.selected_days)
        summary = {
            "operator": self.operator,
            "kind": self.kind,
            "size": self.size,
            "targeted_criterion": self.targeted_criterion,
            "selected_nurses": list(self.selected_nurses),
            "day_count": len(days),
            "day_min": min(days) if days else None,
            "day_max": max(days) if days else None,
            "region_cells": len(self.cells),
            "allows_work_off_change": self.allows_work_off_change,
            "engine": self.engine,
            "max_changes": self.max_changes,
            "details": dict(self.details),
        }
        for key in (
            "neighborhood_family", "selection_policy", "selection_rationale",
            "local_branching_radius", "subproblem_type",
        ):
            if key in self.details:
                summary[key] = self.details[key]
        return summary


def parse_size_profiles(value: Mapping[str, Any] | None) -> dict[str, NeighborhoodSize]:
    result = dict(DEFAULT_SIZE_PROFILES)
    if value is None:
        return result
    if not isinstance(value, Mapping):
        raise ValueError("size_profiles must be a mapping")
    for name, raw in value.items():
        if not isinstance(raw, Mapping):
            raise ValueError(f"size profile {name!r} must be a mapping")
        unknown = set(raw) - {"nurses", "window_days", "block_days", "max_changes"}
        if unknown:
            raise ValueError(f"unknown fields in size profile {name!r}: {sorted(unknown)}")
        result[str(name)] = NeighborhoodSize(**dict(raw))
    return result


def parse_neighborhoods(values: Sequence[Mapping[str, Any]], *,
                        size_profiles: Mapping[str, NeighborhoodSize]) -> tuple[NeighborhoodSpec, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        raise ValueError("neighborhoods must be a non-empty list")
    result: list[NeighborhoodSpec] = []
    for index, raw in enumerate(values):
        if not isinstance(raw, Mapping):
            raise ValueError(f"neighborhood {index} must be a mapping")
        unknown = set(raw) - {
            "name", "label", "size", "trials", "engine", "work_off", "target",
            "effort_tier", "parameters",
        }
        if unknown:
            raise ValueError(f"unknown neighborhood fields at index {index}: {sorted(unknown)}")
        if "name" not in raw:
            raise ValueError(f"neighborhood {index} requires name")
        size = str(raw.get("size", "small"))
        if size not in size_profiles:
            raise ValueError(f"neighborhood {index} references unknown size {size!r}")
        target = raw.get("target", "auto")
        if target in (None, "random"):
            targeted, criteria = False, ()
        elif target == "auto":
            targeted, criteria = True, ()
        elif isinstance(target, str):
            targeted, criteria = True, (target,)
        elif isinstance(target, Sequence) and not isinstance(target, (str, bytes)):
            targeted, criteria = True, tuple(str(item) for item in target)
        else:
            raise ValueError(f"invalid target for neighborhood {index}")
        parameters = raw.get("parameters", {})
        if not isinstance(parameters, Mapping):
            raise ValueError(f"neighborhood {index} parameters must be a mapping")
        result.append(NeighborhoodSpec(
            name=str(raw["name"]), label=raw.get("label"), size=size, trials=raw.get("trials", 1),
            engine=raw.get("engine"), work_off=str(raw.get("work_off", "released")),
            target_criteria=criteria, targeted=targeted,
            effort_tier=str(raw.get("effort_tier", "default")), parameters=dict(parameters),
        ))
    return tuple(result)


def _blocks(row: Sequence[str], *, working: bool) -> list[tuple[int, int]]:
    answer: list[tuple[int, int]] = []
    start: int | None = None
    for day in range(len(row) + 1):
        matches = day < len(row) and ((row[day] != OFF_SHIFT) == working)
        if matches and start is None:
            start = day
        elif not matches and start is not None:
            answer.append((start, day - 1))
            start = None
    return answer


def _weekends(row: Sequence[str], horizon: int) -> list[int]:
    return [
        week_start
        for week_start in range(0, horizon, 7)
        if any(row[day] != OFF_SHIFT for day in (week_start + 5, week_start + 6)
               if day < horizon)
    ]


def _weighted_target(spec: NeighborhoodSpec, breakdown: Mapping[str, Any],
                     rng: random.Random, proposal_index: int = 0) -> str | None:
    if not spec.targeted:
        return None
    allowed = spec.target_criteria or ALL_CRITERIA
    active = [(criterion, int(breakdown.get(criterion, 0))) for criterion in allowed
              if int(breakdown.get(criterion, 0)) > 0]
    if not active:
        return None
    if spec.parameters.get("target_policy", "weighted") == "cycle_active":
        ordered = sorted(active, key=lambda item: (-item[1], item[0]))
        return ordered[proposal_index % len(ordered)][0]
    # Square-root weighting reacts to the current decomposition without making
    # the largest category a deterministic permanent rule.
    return rng.choices(
        [criterion for criterion, _ in active],
        weights=[math.sqrt(value) for _, value in active],
        k=1,
    )[0]


def _issue_cells(inst: NurseRosteringInstance, schedule: Sequence[Sequence[str]],
                 breakdown: Mapping[str, Any], criterion: str | None) -> list[tuple[Cell, str | None]]:
    index = {nurse_id: i for i, nurse_id in enumerate(inst.nurse_ids)}
    issues: list[tuple[Cell, str | None]] = []
    if criterion in {"understaffing", "overstaffing"}:
        for day in range(inst.horizon):
            for shift_id in inst.shifts:
                assigned = [i for i, row in enumerate(schedule) if row[day] == shift_id]
                required = int(inst.cover[day, shift_id].required)
                if criterion == "understaffing" and len(assigned) < required:
                    issues.extend(((nurse_id, day), shift_id) for nurse_id in inst.nurse_ids
                                  if schedule[index[nurse_id]][day] != shift_id)
                elif criterion == "overstaffing" and len(assigned) > required:
                    issues.extend(((inst.nurse_ids[i], day), None) for i in assigned)
    elif criterion == "preferences":
        for request in inst.shift_on_requests:
            if schedule[index[request.nurse]][request.day] != request.shift:
                issues.append(((request.nurse, request.day), request.shift))
        for request in inst.shift_off_requests:
            if schedule[index[request.nurse]][request.day] == request.shift:
                issues.append(((request.nurse, request.day), None))
    elif criterion == "mandatory_days_off":
        for nurse_id, days in inst.days_off.items():
            issues.extend(((nurse_id, day), None) for day in days
                          if schedule[index[nurse_id]][day] != OFF_SHIFT)
    elif criterion in {"ineligible_shifts", "type_quota"}:
        for nurse_id in inst.nurse_ids:
            row = schedule[index[nurse_id]]
            for shift_id in inst.shifts:
                maximum = inst.staff[nurse_id].max_shifts[shift_id]
                used = sum(value == shift_id for value in row)
                bad = maximum is not None and (
                    (criterion == "ineligible_shifts" and int(maximum) == 0 and used > 0)
                    or (criterion == "type_quota" and int(maximum) > 0 and used > int(maximum))
                )
                if bad:
                    issues.extend(((nurse_id, day), None) for day, value in enumerate(row)
                                  if value == shift_id)
    elif criterion == "forbidden_successions":
        for nurse_id in inst.nurse_ids:
            row = schedule[index[nurse_id]]
            for day in range(inst.horizon - 1):
                if row[day] != OFF_SHIFT and row[day + 1] != OFF_SHIFT \
                        and row[day + 1] in inst.shifts[row[day]].forbidden_next:
                    issues.extend([((nurse_id, day), None), ((nurse_id, day + 1), None)])
    elif criterion in {"max_consecutive_work", "min_consecutive_work", "min_consecutive_off"}:
        for nurse_id in inst.nurse_ids:
            row = schedule[index[nurse_id]]
            member = inst.staff[nurse_id]
            if criterion == "max_consecutive_work" and member.max_consec_shifts is not None:
                blocks = [block for block in _blocks(row, working=True)
                          if block[1] - block[0] + 1 > int(member.max_consec_shifts)]
            elif criterion == "min_consecutive_work" and member.min_consec_shifts:
                blocks = [block for block in _blocks(row, working=True)
                          if block[0] > 0 and block[1] < inst.horizon - 1
                          and block[1] - block[0] + 1 < int(member.min_consec_shifts)]
            elif criterion == "min_consecutive_off" and member.min_consec_days_off:
                blocks = [block for block in _blocks(row, working=False)
                          if block[0] > 0 and block[1] < inst.horizon - 1
                          and block[1] - block[0] + 1 < int(member.min_consec_days_off)]
            else:
                blocks = []
            for start, end in blocks:
                issues.extend(((nurse_id, day), None)
                              for day in range(max(0, start - 1), min(inst.horizon, end + 2)))
    elif criterion in {"max_workload", "min_workload"}:
        for nurse_id in inst.nurse_ids:
            row = schedule[index[nurse_id]]
            minutes = sum(inst.shifts[value].length for value in row if value != OFF_SHIFT)
            member = inst.staff[nurse_id]
            bad = (
                criterion == "max_workload" and member.max_total_minutes is not None
                and minutes > int(member.max_total_minutes)
            ) or (
                criterion == "min_workload" and member.min_total_minutes is not None
                and minutes < int(member.min_total_minutes)
            )
            if bad:
                desired_work = criterion == "min_workload"
                issues.extend(((nurse_id, day), None) for day, value in enumerate(row)
                              if (value != OFF_SHIFT) != desired_work)
    elif criterion == "max_weekends":
        for nurse_id in inst.nurse_ids:
            maximum = inst.staff[nurse_id].max_weekends
            worked = _weekends(schedule[index[nurse_id]], inst.horizon)
            if maximum is not None and len(worked) > int(maximum):
                for week_start in worked:
                    issues.extend(((nurse_id, day), None) for day in (week_start + 5, week_start + 6)
                                  if day < inst.horizon)
    elif criterion == "fairness":
        fairness = breakdown.get("_fairness_by_nurse", {})
        for nurse_id, data in fairness.items():
            if float(data.get("penalty", 0.0)) > 0:
                row = schedule[index[nurse_id]]
                burden_days = [day for day, value in enumerate(row)
                               if value in FAIRNESS_UNDESIRABLE_SHIFTS
                               or (day % 7 in (5, 6) and value != OFF_SHIFT)]
                issues.extend(((nurse_id, day), None) for day in (burden_days or range(inst.horizon)))
    return issues


def _window(center: int, width: int, horizon: int) -> tuple[int, ...]:
    width = min(max(1, width), horizon)
    start = min(max(0, center - width // 2), horizon - width)
    return tuple(range(start, start + width))


def _select_nurses(inst: NurseRosteringInstance, focus: str, count: int,
                   rng: random.Random) -> tuple[str, ...]:
    count = min(max(1, count), len(inst.nurse_ids))
    others = [nurse_id for nurse_id in inst.nurse_ids if nurse_id != focus]
    rng.shuffle(others)
    return tuple([focus, *others[:count - 1]])


def _family_for_criterion(criterion: str | None) -> str:
    if criterion == "max_weekends":
        return "weekend_linked"
    if criterion == "min_consecutive_off":
        return "rest_linked"
    if criterion in {"min_consecutive_work", "max_consecutive_work", "forbidden_successions"}:
        return "work_pattern_linked"
    if criterion == "fairness":
        return "fairness_transfer"
    if criterion in {"min_workload", "max_workload"}:
        return "workload_balancing"
    if criterion == "type_quota":
        return "shift_quota_balancing"
    if criterion == "preferences":
        return "preference_linked"
    if criterion in {"understaffing", "overstaffing"}:
        return "staffing_efficiency"
    return "criterion"


def _coordinated_days(focus_day: int, size: NeighborhoodSize, horizon: int,
                      family: str, adjacent_days: int,
                      linked_weekends: int = 1) -> tuple[int, ...]:
    if family == "weekend_linked":
        week_start = (focus_day // 7) * 7
        week_starts = [week_start]
        distance = 1
        while len(week_starts) < linked_weekends:
            candidates = (week_start + 7 * distance, week_start - 7 * distance)
            for candidate in candidates:
                if 0 <= candidate < horizon and candidate not in week_starts:
                    week_starts.append(candidate)
                    if len(week_starts) == linked_weekends:
                        break
            if all(candidate < 0 or candidate >= horizon for candidate in candidates):
                break
            distance += 1
        core = [day for start in week_starts for day in (start + 5, start + 6)
                if day < horizon]
        if not core:
            core = [focus_day]
        start = max(0, min(core) - adjacent_days)
        end = min(horizon - 1, max(core) + adjacent_days)
        return tuple(range(start, end + 1))
    width = size.window_days + 2 * adjacent_days
    return _window(focus_day, width, horizon)


def _partner_scores(inst: NurseRosteringInstance, schedule: Sequence[Sequence[str]],
                    focus: str, days: Sequence[int], issue_cells: Sequence[tuple[Cell, str | None]],
                    family: str) -> dict[str, float]:
    """Rank exchange partners using the current roster, without prescribing an objective."""
    index = {nurse_id: i for i, nurse_id in enumerate(inst.nurse_ids)}
    focus_row = schedule[index[focus]]
    issue_counts: dict[str, int] = {}
    for (nurse_id, day), _ in issue_cells:
        if day in days:
            issue_counts[nurse_id] = issue_counts.get(nurse_id, 0) + 1
    scores: dict[str, float] = {}
    for nurse_id in inst.nurse_ids:
        if nurse_id == focus:
            continue
        row = schedule[index[nurse_id]]
        # Complementary Work/Off states and different shifts create actual exchange capacity.
        complement = sum((focus_row[d] == OFF_SHIFT) != (row[d] == OFF_SHIFT) for d in days)
        shift_difference = sum(focus_row[d] != row[d] for d in days)
        relevance = issue_counts.get(nurse_id, 0)
        score = 3.0 * complement + shift_difference + 2.0 * relevance
        if family in {"fairness_linked", "fairness_transfer"}:
            # Lower undesirable burden makes a nurse a plausible recipient.
            burden = sum(
                row[d] in FAIRNESS_UNDESIRABLE_SHIFTS
                or (d % 7 in (5, 6) and row[d] != OFF_SHIFT)
                for d in range(inst.horizon)
            )
            score += max(0, inst.horizon - burden) / max(inst.horizon, 1)
        scores[nurse_id] = score
    return scores


def _coordinated_nurses(inst: NurseRosteringInstance, schedule: Sequence[Sequence[str]],
                         focus: str, days: Sequence[int], issue_cells,
                         count: int, family: str, rng: random.Random) -> tuple[str, ...]:
    count = min(max(1, count), len(inst.nurse_ids))
    scores = _partner_scores(inst, schedule, focus, days, issue_cells, family)
    # Seeded tie breaking preserves reproducibility without hard-coding nurse order.
    tie = {nurse_id: rng.random() for nurse_id in scores}
    ranked = sorted(scores, key=lambda nurse_id: (-scores[nurse_id], tie[nurse_id], nurse_id))
    return tuple([focus, *ranked[:count - 1]])


def plan_neighborhood(inst: NurseRosteringInstance, schedule: Sequence[Sequence[str]],
                      breakdown: Mapping[str, Any], spec: NeighborhoodSpec,
                      sizes: Mapping[str, NeighborhoodSize], rng: random.Random,
                      proposal_index: int = 0) -> NeighborhoodPlan:
    """Create one candidate-producing plan without evaluating or accepting it."""
    size = sizes[spec.size]
    criterion = _weighted_target(spec, breakdown, rng, proposal_index)
    issues = _issue_cells(inst, schedule, breakdown, criterion)
    if spec.name == "fix_and_optimize" and spec.targeted \
            and spec.target_criteria and criterion is None:
        return NeighborhoodPlan(
            operator=spec.name, kind="reconstruction", size=spec.size,
            cells=frozenset(), selected_nurses=(), selected_days=(),
            allows_work_off_change=spec.work_off == "released",
            targeted_criterion=None, engine=spec.engine,
            details={
                "reason": "target_criterion_not_active",
                "neighborhood_family": str(spec.parameters.get("family", "auto")),
                "proposal_index": proposal_index,
            },
        )
    if issues:
        if spec.name == "fix_and_optimize":
            unique_issues = sorted(
                dict.fromkeys(issues),
                key=lambda item: (item[0][0], item[0][1], str(item[1])),
            )
            (focus_nurse, focus_day), desired_shift = unique_issues[
                proposal_index % len(unique_issues)
            ]
        else:
            (focus_nurse, focus_day), desired_shift = rng.choice(issues)
    else:
        focus_nurse = rng.choice(list(inst.nurse_ids))
        focus_day = rng.randrange(inst.horizon)
        desired_shift = None
    nurse_index = {nurse_id: i for i, nurse_id in enumerate(inst.nurse_ids)}

    if spec.name == "local_branching":
        radius = int(spec.parameters["radius"])
        nurses = tuple(inst.nurse_ids)
        days = tuple(range(inst.horizon))
        cells = frozenset((nurse_id, day) for nurse_id in nurses for day in days)
        return NeighborhoodPlan(
            operator=spec.name, kind="reconstruction", size=spec.size, cells=cells,
            selected_nurses=nurses, selected_days=days,
            allows_work_off_change=True, targeted_criterion=None, engine=spec.engine,
            max_changes=radius,
            details={
                "work_off": "released", "neighborhood_family": "global_hamming",
                "selection_policy": "progressive_configured_radius",
                "selection_rationale": f"all assignments within Hamming radius {radius}",
                "local_branching_radius": radius, "subproblem_type": "local_branching",
            },
        )

    if spec.name == "fix_and_optimize":
        configured_family = str(spec.parameters.get("family", "auto"))
        family = _family_for_criterion(criterion) if configured_family == "auto" else configured_family
        adjacent = int(spec.parameters.get("adjacent_days", 1))
        linked_weekends = int(spec.parameters.get("linked_weekends", 1))
        days = _coordinated_days(
            focus_day, size, inst.horizon, family, adjacent, linked_weekends,
        )
        requested_count = int(spec.parameters.get("partner_count", max(1, size.nurses - 1))) + 1
        nurses = _coordinated_nurses(
            inst, schedule, focus_nurse, days, issues,
            min(size.nurses, requested_count), family, rng,
        )
        cells = frozenset((nurse_id, day) for nurse_id in nurses for day in days)
        rationale = (
            f"{family} region around {criterion or 'generic diversification'}; "
            "focus plus exchange-capable partners and structural boundary days"
        )
        return NeighborhoodPlan(
            operator=spec.name, kind="reconstruction", size=spec.size, cells=cells,
            selected_nurses=nurses, selected_days=days,
            allows_work_off_change=spec.work_off == "released",
            targeted_criterion=criterion, engine=spec.engine,
            max_changes=spec.parameters.get("max_changes"),
            details={
                "work_off": spec.work_off, "neighborhood_family": family,
                "configured_family": configured_family,
                "selection_policy": (
                    "cycle_active_canonical_criteria_then_structural_coordination"
                    if spec.parameters.get("target_policy") == "cycle_active" else
                    "canonical_penalty_weighted_target_then_structural_coordination"
                ),
                "selection_rationale": rationale,
                "adjacent_days": adjacent, "linked_weekends": linked_weekends,
                "proposal_index": proposal_index, "subproblem_type": "fix_and_optimize",
            },
        )

    if spec.name in {"targeted_reconstruct", "random_reconstruct"}:
        if spec.name == "random_reconstruct":
            criterion = None
            focus_nurse = rng.choice(list(inst.nurse_ids))
            focus_day = rng.randrange(inst.horizon)
        nurses = _select_nurses(inst, focus_nurse, size.nurses, rng)
        days = _window(focus_day, size.window_days, inst.horizon)
        cells = frozenset((nurse_id, day) for nurse_id in nurses for day in days)
        return NeighborhoodPlan(
            operator=spec.name, kind="reconstruction", size=spec.size, cells=cells,
            selected_nurses=nurses, selected_days=days,
            allows_work_off_change=spec.work_off == "released",
            targeted_criterion=criterion, engine=spec.engine,
            max_changes=spec.parameters.get("max_changes", size.max_changes),
            details={"work_off": spec.work_off},
        )

    candidate = [list(row) for row in schedule]
    selected_nurses: tuple[str, ...]
    selected_days: tuple[int, ...]
    cells: frozenset[Cell]
    allows_work_off = spec.name != "shift_reassign"

    if spec.name == "shift_reassign":
        row = candidate[nurse_index[focus_nurse]]
        current = row[focus_day]
        alternatives = [shift for shift in inst.shifts if shift != current]
        if desired_shift in alternatives:
            alternatives = [desired_shift, *[shift for shift in alternatives if shift != desired_shift]]
        if current == OFF_SHIFT or not alternatives:
            return NeighborhoodPlan(spec.name, "cheap", spec.size, frozenset(),
                                    (focus_nurse,), (focus_day,), False, criterion,
                                    schedule=None, details={"reason": "no_shift_level_move"})
        row[focus_day] = alternatives[0] if desired_shift in alternatives else rng.choice(alternatives)
        selected_nurses, selected_days = (focus_nurse,), (focus_day,)
        cells = frozenset({(focus_nurse, focus_day)})
    elif spec.name in {"same_day_swap", "multi_nurse_cycle"}:
        count = 2 if spec.name == "same_day_swap" else min(3, len(inst.nurse_ids))
        selected_nurses = _select_nurses(inst, focus_nurse, count, rng)
        selected_days = (focus_day,)
        if len(selected_nurses) < count:
            return NeighborhoodPlan(spec.name, "cheap", spec.size, frozenset(),
                                    selected_nurses, selected_days, True, criterion,
                                    schedule=None, details={"reason": "too_few_nurses"})
        values = [candidate[nurse_index[nurse]][focus_day] for nurse in selected_nurses]
        values = values[-1:] + values[:-1]
        for nurse, value in zip(selected_nurses, values):
            candidate[nurse_index[nurse]][focus_day] = value
        cells = frozenset((nurse, focus_day) for nurse in selected_nurses)
    else:
        selected_nurses = _select_nurses(inst, focus_nurse, 2, rng)
        if len(selected_nurses) < 2:
            return NeighborhoodPlan(spec.name, "cheap", spec.size, frozenset(),
                                    selected_nurses, (), True, criterion,
                                    schedule=None, details={"reason": "too_few_nurses"})
        if spec.name == "weekend_block_swap":
            week_start = (focus_day // 7) * 7
            selected_days = tuple(day for day in (week_start + 5, week_start + 6)
                                  if day < inst.horizon)
            if not selected_days:
                selected_days = _window(focus_day, min(2, size.block_days), inst.horizon)
        else:
            selected_days = _window(focus_day, size.block_days, inst.horizon)
        left, right = (nurse_index[nurse] for nurse in selected_nurses)
        for day in selected_days:
            candidate[left][day], candidate[right][day] = candidate[right][day], candidate[left][day]
        cells = frozenset((nurse, day) for nurse in selected_nurses for day in selected_days)

    changed = sum(a != b for old, new in zip(schedule, candidate) for a, b in zip(old, new))
    if changed == 0:
        candidate = None
    return NeighborhoodPlan(
        operator=spec.name, kind="cheap", size=spec.size, cells=cells,
        selected_nurses=selected_nurses, selected_days=selected_days,
        allows_work_off_change=allows_work_off, targeted_criterion=criterion,
        schedule=candidate, details={"planned_changed_assignments": changed},
    )
