from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from nurse_rostering.evaluator import (
    FAIRNESS_UNDESIRABLE_SHIFTS,
    FAIRNESS_WEEKEND_BURDEN,
    OFF_SHIFT,
    P_DAYS_OFF_VIOLATED,
    P_FAIRNESS_EXCESS_SQUARED,
    P_FORBIDDEN_SUCCESSION,
    P_INELIGIBLE_SHIFT,
    P_MAX_CONSEC_WORK_FIRST_EXTRA_DAY,
    P_MAX_WORKLOAD_PER_WORKDAY,
    P_MIN_CONSEC_OFF_PER_MISSING_DAY,
    P_MIN_CONSEC_WORK_PER_MISSING_DAY,
    P_MIN_WORKLOAD_PER_WORKDAY,
    P_OVERSTAFF_PER_EXTRA_NURSE,
    PREFERENCE_MULT,
    P_TYPE_QUOTA_PER_EXTRA_SHIFT,
    P_UNDERSTAFF_PER_MISSING_NURSE,
    P_WEEKENDS_PER_EXTRA_WEEKEND,
    TIER_CRITERIA,
    evaluate,
    reference_workday_minutes,
    validate_schedule,
)
from nurse_rostering.instance import NurseRosteringInstance


Schedule = list[list[str]]
EvaluateFn = Callable[..., Any]
_EVALUATOR_CEIL_EPSILON = 1e-12


@dataclass(frozen=True)
class MILPConfig:
    """Configuration for the evaluator-exact SciPy/HiGHS baseline."""

    time_limit_seconds: float | None = 300.0
    mip_rel_gap: float = 0.0
    presolve: bool = True
    max_fairness_refinements: int = 100
    display_solver_log: bool = False
    threads: int | None = 1  # None leaves the number of threads to HiGHS


@dataclass
class MILPResult:
    schedule: Schedule
    total_penalty: int
    breakdown: Dict[str, Any]
    runtime_seconds: float
    solver_status: str
    solver_message: str
    optimality_proven: bool
    optimality_gap: float | None
    best_bound: float | None
    model_objective: float | None
    mip_node_count: int | None
    fairness_refinements: int
    model_criterion_penalties: Dict[str, int] = field(default_factory=dict)
    objective_audit: list[Dict[str, Any]] = field(default_factory=list)
    best_bound_valid: bool | None = None
    proof_scope: str = "none"
    returned_schedule_matches_last_model_incumbent: bool = False


class _LinearModel:
    def __init__(self) -> None:
        self.names: list[str] = []
        self.lower: list[float] = []
        self.upper: list[float] = []
        self.integrality: list[int] = []
        self.objective: list[float] = []
        self.rows: list[dict[int, float]] = []
        self.row_lower: list[float] = []
        self.row_upper: list[float] = []
        self.criterion_objective: dict[str, dict[int, float]] = {
            criterion: {}
            for criteria in TIER_CRITERIA.values()
            for criterion in criteria
        }

    def variable(
        self,
        name: str,
        *,
        lower: float = 0.0,
        upper: float = math.inf,
        integer: bool = False,
    ) -> int:
        index = len(self.names)
        self.names.append(name)
        self.lower.append(float(lower))
        self.upper.append(float(upper))
        self.integrality.append(1 if integer else 0)
        self.objective.append(0.0)
        return index

    def binary(self, name: str) -> int:
        return self.variable(name, upper=1.0, integer=True)

    def cost(self, variable: int, coefficient: float, criterion: str) -> None:
        value = float(coefficient)
        self.objective[variable] += value
        bucket = self.criterion_objective[criterion]
        bucket[variable] = bucket.get(variable, 0.0) + value

    def constraint(
        self,
        coefficients: Mapping[int, float],
        *,
        lower: float = -math.inf,
        upper: float = math.inf,
    ) -> None:
        row = {int(i): float(v) for i, v in coefficients.items() if abs(v) > 0.0}
        self.rows.append(row)
        self.row_lower.append(float(lower))
        self.row_upper.append(float(upper))

    def equality(self, coefficients: Mapping[int, float], value: float) -> None:
        self.constraint(coefficients, lower=value, upper=value)

    def compile(self) -> tuple[np.ndarray, np.ndarray, Bounds, LinearConstraint]:
        row_indices: list[int] = []
        column_indices: list[int] = []
        values: list[float] = []
        for row_index, row in enumerate(self.rows):
            for column_index, value in row.items():
                row_indices.append(row_index)
                column_indices.append(column_index)
                values.append(value)
        matrix = coo_matrix(
            (values, (row_indices, column_indices)),
            shape=(len(self.rows), len(self.names)),
            dtype=float,
        ).tocsr()
        return (
            np.asarray(self.objective, dtype=float),
            np.asarray(self.integrality, dtype=np.uint8),
            Bounds(np.asarray(self.lower), np.asarray(self.upper)),
            LinearConstraint(
                matrix,
                np.asarray(self.row_lower),
                np.asarray(self.row_upper),
            ),
        )


def _add_to(row: dict[int, float], variable: int, coefficient: float) -> None:
    row[variable] = row.get(variable, 0.0) + float(coefficient)


def _ceil_scaled(difference: int, rate: int, workday: int) -> int:
    if difference <= 0:
        return 0
    return int(math.ceil(rate * difference / float(workday) - 1e-12))


def _reachable_workloads(horizon: int, lengths: Iterable[int]) -> list[int]:
    levels = {0}
    choices = {0, *(int(value) for value in lengths)}
    for _ in range(horizon):
        levels = {previous + value for previous in levels for value in choices}
    return sorted(levels)


class MILPSolver:
    """MILP baseline with the exact ``custom-additive-v2.1`` objective.

    Every evaluator penalty remains a cost. The only hard constraints define a
    concrete roster and the auxiliary variables used to calculate that cost.
    Fairness is a finite-domain convex quadratic after its positive parts are
    linearized. Supporting cuts are generated lazily; an optimal result is
    declared only when the MILP lower bound meets a canonically re-evaluated
    roster.
    """

    def __init__(
        self,
        inst: NurseRosteringInstance,
        *,
        config: MILPConfig | None = None,
        evaluate_fn: EvaluateFn = evaluate,
    ) -> None:
        if not getattr(inst, "_validated", False):
            inst.validate()
        self.inst = inst
        self.config = config or MILPConfig()
        self.evaluate_fn = evaluate_fn
        self._model: _LinearModel | None = None
        self._x: dict[tuple[int, int, str], int] = {}
        self._fairness_excess: dict[int, int] = {}
        self._fairness_penalty: dict[int, int] = {}

    def _and_indicator(
        self,
        literals: Sequence[tuple[int, bool]],
        name: str,
    ) -> int:
        assert self._model is not None
        result = self._model.binary(name)
        for variable, positive in literals:
            if positive:
                self._model.constraint({result: 1.0, variable: -1.0}, upper=0.0)
            else:
                self._model.constraint({result: 1.0, variable: 1.0}, upper=1.0)

        # result >= sum(literals) - (len(literals) - 1)
        row: dict[int, float] = {result: 1.0}
        negative_literals = 0
        for variable, positive in literals:
            if positive:
                _add_to(row, variable, -1.0)
            else:
                _add_to(row, variable, 1.0)
                negative_literals += 1
        lower = 1.0 - len(literals) + negative_literals
        self._model.constraint(row, lower=lower)
        return result

    def _exact_positive_part(
        self,
        expression: Mapping[int, float],
        *,
        expression_lower: float,
        expression_upper: float,
        name: str,
    ) -> int:
        assert self._model is not None
        upper = max(0.0, float(expression_upper))
        value = self._model.variable(name, upper=upper)
        branch = self._model.binary(name + "_active")

        # value >= expression
        row = {value: 1.0}
        for variable, coefficient in expression.items():
            _add_to(row, variable, -coefficient)
        self._model.constraint(row, lower=0.0)

        # value <= expression - L * (1 - branch)
        row = {value: 1.0, branch: -float(expression_lower)}
        for variable, coefficient in expression.items():
            _add_to(row, variable, -coefficient)
        self._model.constraint(row, upper=-float(expression_lower))

        # value <= U * branch
        self._model.constraint({value: 1.0, branch: -upper}, upper=0.0)
        return value

    def _build_model(self, fixed_schedule: Schedule | None) -> _LinearModel:
        inst = self.inst
        model = _LinearModel()
        self._model = model
        self._x = {}
        self._fairness_excess = {}
        self._fairness_penalty = {}
        nurses = list(inst.nurse_ids)
        shifts = list(inst.shifts)
        shift_options = [OFF_SHIFT, *shifts]
        horizon = int(inst.horizon)
        workday = reference_workday_minutes(inst)

        y: dict[tuple[int, int], int] = {}
        for n, nurse_id in enumerate(nurses):
            for day in range(horizon):
                one_hot: dict[int, float] = {}
                for shift_id in shift_options:
                    variable = model.binary(f"x[{nurse_id},{day},{shift_id}]")
                    self._x[(n, day, shift_id)] = variable
                    one_hot[variable] = 1.0
                model.equality(one_hot, 1.0)
                work = model.binary(f"work[{nurse_id},{day}]")
                y[(n, day)] = work
                link = {work: 1.0}
                for shift_id in shifts:
                    _add_to(link, self._x[(n, day, shift_id)], -1.0)
                model.equality(link, 0.0)

        if fixed_schedule is not None:
            normalized = validate_schedule(fixed_schedule, inst)
            for n, row in enumerate(normalized):
                for day, shift_id in enumerate(row):
                    model.equality({self._x[(n, day, shift_id)]: 1.0}, 1.0)

        # Coverage shortage and surplus are both penalized, exactly as scored.
        for day in range(horizon):
            for shift_id in shifts:
                required = int(inst.cover[(day, shift_id)].required)
                shortage = model.variable(
                    f"under[{day},{shift_id}]", upper=max(required, len(nurses)), integer=True
                )
                surplus = model.variable(
                    f"over[{day},{shift_id}]", upper=len(nurses), integer=True
                )
                row = {shortage: 1.0, surplus: -1.0}
                for n in range(len(nurses)):
                    _add_to(row, self._x[(n, day, shift_id)], 1.0)
                model.equality(row, required)
                model.cost(shortage, P_UNDERSTAFF_PER_MISSING_NURSE, "understaffing")
                model.cost(surplus, P_OVERSTAFF_PER_EXTRA_NURSE, "overstaffing")

        nurse_index = {nurse_id: n for n, nurse_id in enumerate(nurses)}
        for request_index, request in enumerate(inst.shift_on_requests):
            violated = model.binary(f"on_request_violated[{request_index}]")
            model.equality(
                {violated: 1.0, self._x[(nurse_index[request.nurse], request.day, request.shift)]: 1.0},
                1.0,
            )
            model.cost(violated, int(request.weight) * PREFERENCE_MULT, "preferences")
        for request_index, request in enumerate(inst.shift_off_requests):
            model.cost(
                self._x[(nurse_index[request.nurse], request.day, request.shift)],
                int(request.weight) * PREFERENCE_MULT,
                "preferences",
            )

        workload_levels = _reachable_workloads(horizon, (s.length for s in inst.shifts.values()))
        workload_choice: dict[tuple[int, int], int] = {}
        weekend: dict[tuple[int, int], int] = {}
        weekend_count = len(range(0, horizon, 7))

        for n, nurse_id in enumerate(nurses):
            member = inst.staff[nurse_id]
            for shift_id in shifts:
                maximum = member.max_shifts[shift_id]
                if maximum is None:
                    continue
                count_row = {
                    self._x[(n, day, shift_id)]: 1.0 for day in range(horizon)
                }
                if int(maximum) == 0:
                    for variable in count_row:
                        model.cost(variable, P_INELIGIBLE_SHIFT, "ineligible_shifts")
                elif int(maximum) > 0:
                    extra = model.variable(
                        f"type_extra[{nurse_id},{shift_id}]", upper=horizon, integer=True
                    )
                    row = {extra: 1.0}
                    for variable in count_row:
                        _add_to(row, variable, -1.0)
                    model.constraint(row, lower=-int(maximum))
                    model.cost(extra, P_TYPE_QUOTA_PER_EXTRA_SHIFT, "type_quota")

            for day in inst.days_off.get(nurse_id, set()):
                model.cost(y[(n, day)], P_DAYS_OFF_VIOLATED, "mandatory_days_off")

            for day in range(horizon - 1):
                for today in shifts:
                    for tomorrow in inst.shifts[today].forbidden_next:
                        pair = self._and_indicator(
                            [
                                (self._x[(n, day, today)], True),
                                (self._x[(n, day + 1, tomorrow)], True),
                            ],
                            f"forbidden[{nurse_id},{day},{today},{tomorrow}]",
                        )
                        model.cost(pair, P_FORBIDDEN_SUCCESSION, "forbidden_successions")

            maximum_work = member.max_consec_shifts
            if maximum_work is not None:
                for start in range(horizon):
                    for end in range(start, horizon):
                        length = end - start + 1
                        if length <= int(maximum_work):
                            continue
                        literals = [(y[(n, day)], True) for day in range(start, end + 1)]
                        if start > 0:
                            literals.append((y[(n, start - 1)], False))
                        if end < horizon - 1:
                            literals.append((y[(n, end + 1)], False))
                        run = self._and_indicator(
                            literals, f"long_work_run[{nurse_id},{start},{end}]"
                        )
                        extra = length - int(maximum_work)
                        model.cost(
                            run,
                            P_MAX_CONSEC_WORK_FIRST_EXTRA_DAY * (2**extra - 1),
                            "max_consecutive_work",
                        )

            minimum_work = member.min_consec_shifts
            if minimum_work is not None and int(minimum_work) > 0:
                for start in range(1, horizon - 1):
                    for length in range(1, int(minimum_work)):
                        end = start + length - 1
                        if end >= horizon - 1:
                            continue
                        literals = [(y[(n, day)], True) for day in range(start, end + 1)]
                        literals.extend([(y[(n, start - 1)], False), (y[(n, end + 1)], False)])
                        run = self._and_indicator(
                            literals, f"short_work_run[{nurse_id},{start},{end}]"
                        )
                        model.cost(
                            run,
                            (int(minimum_work) - length) * P_MIN_CONSEC_WORK_PER_MISSING_DAY,
                            "min_consecutive_work",
                        )

            minimum_off = member.min_consec_days_off
            if minimum_off is not None and int(minimum_off) > 0:
                for start in range(1, horizon - 1):
                    for length in range(1, int(minimum_off)):
                        end = start + length - 1
                        if end >= horizon - 1:
                            continue
                        literals = [(y[(n, day)], False) for day in range(start, end + 1)]
                        literals.extend([(y[(n, start - 1)], True), (y[(n, end + 1)], True)])
                        run = self._and_indicator(
                            literals, f"short_off_run[{nurse_id},{start},{end}]"
                        )
                        model.cost(
                            run,
                            (int(minimum_off) - length) * P_MIN_CONSEC_OFF_PER_MISSING_DAY,
                            "min_consecutive_off",
                        )

            for week, week_start in enumerate(range(0, horizon, 7)):
                weekend_days = [
                    day for day in (week_start + 5, week_start + 6) if day < horizon
                ]
                worked = model.binary(f"weekend[{nurse_id},{week}]")
                weekend[(n, week)] = worked
                for day in weekend_days:
                    model.constraint({worked: 1.0, y[(n, day)]: -1.0}, lower=0.0)
                row = {worked: 1.0}
                for day in weekend_days:
                    _add_to(row, y[(n, day)], -1.0)
                model.constraint(row, upper=0.0)

            if member.max_weekends is not None:
                extra_weekends = model.variable(
                    f"weekend_extra[{nurse_id}]", upper=weekend_count, integer=True
                )
                row = {extra_weekends: 1.0}
                for week in range(weekend_count):
                    _add_to(row, weekend[(n, week)], -1.0)
                model.constraint(row, lower=-int(member.max_weekends))
                model.cost(extra_weekends, P_WEEKENDS_PER_EXTRA_WEEKEND, "max_weekends")

            level_row: dict[int, float] = {}
            minute_row: dict[int, float] = {}
            minimum_minutes = member.min_total_minutes
            maximum_minutes = member.max_total_minutes
            for minutes in workload_levels:
                selected = model.binary(f"workload[{nurse_id},{minutes}]")
                workload_choice[(n, minutes)] = selected
                level_row[selected] = 1.0
                minute_row[selected] = float(minutes)
                if minimum_minutes is not None and minutes < int(minimum_minutes):
                    model.cost(
                        selected,
                        _ceil_scaled(int(minimum_minutes) - minutes, P_MIN_WORKLOAD_PER_WORKDAY, workday),
                        "min_workload",
                    )
                if maximum_minutes is not None and minutes > int(maximum_minutes):
                    model.cost(
                        selected,
                        _ceil_scaled(minutes - int(maximum_minutes), P_MAX_WORKLOAD_PER_WORKDAY, workday),
                        "max_workload",
                    )
            model.equality(level_row, 1.0)
            for day in range(horizon):
                for shift_id in shifts:
                    _add_to(
                        minute_row,
                        self._x[(n, day, shift_id)],
                        -int(inst.shifts[shift_id].length),
                    )
            model.equality(minute_row, 0.0)

        # Fairness uses global contract-weighted expected shares. Positive parts
        # are exact disjunctions; the rounded square is separated with valid
        # supporting cuts in solve().
        contract_weights: dict[int, float] = {}
        targets: dict[int, float] = {}
        for n, nurse_id in enumerate(nurses):
            member = inst.staff[nurse_id]
            minimum = float(member.min_total_minutes or 0)
            maximum = float(
                member.max_total_minutes
                if member.max_total_minutes is not None
                else minimum
            )
            targets[n] = (minimum + maximum) / 2.0
            contract_weights[n] = max(targets[n] / workday, 0.0)

        undesirable = [sid for sid in FAIRNESS_UNDESIRABLE_SHIFTS if sid in inst.shifts]
        total_undesirable: dict[str, dict[int, float]] = {}
        for shift_id in undesirable:
            total_undesirable[shift_id] = {
                self._x[(n, day, shift_id)]: 1.0
                for n in range(len(nurses))
                for day in range(horizon)
            }
        total_weekends = {
            weekend[(n, week)]: 1.0
            for n in range(len(nurses))
            for week in range(weekend_count)
        }

        weekend_eligible = [
            n for n, nurse_id in enumerate(nurses)
            if inst.staff[nurse_id].max_weekends is None
            or int(inst.staff[nurse_id].max_weekends) > 0
        ]
        weekend_denominator = sum(contract_weights[n] for n in weekend_eligible)
        if weekend_denominator <= 0 and weekend_eligible:
            weekend_denominator = float(len(weekend_eligible))
            weekend_weights = {n: 1.0 for n in weekend_eligible}
        else:
            weekend_weights = contract_weights

        for n, nurse_id in enumerate(nurses):
            member = inst.staff[nurse_id]
            burden_terms: dict[int, float] = {}
            minimum = float(member.min_total_minutes or 0)
            maximum = float(
                member.max_total_minutes
                if member.max_total_minutes is not None
                else minimum
            )
            target = targets[n]
            max_workload_deviation = 0.0
            for minutes in workload_levels:
                clipped = min(max(float(minutes), minimum), maximum)
                deviation = abs(clipped - target) / workday
                max_workload_deviation = max(max_workload_deviation, deviation)
                _add_to(burden_terms, workload_choice[(n, minutes)], deviation)

            for shift_id in undesirable:
                eligible = [
                    i for i, other_id in enumerate(nurses)
                    if inst.staff[other_id].max_shifts.get(shift_id) is None
                    or int(inst.staff[other_id].max_shifts[shift_id]) > 0
                ]
                denominator = sum(contract_weights[i] for i in eligible)
                if denominator <= 0 and eligible:
                    denominator = float(len(eligible))
                    weights = {i: 1.0 for i in eligible}
                else:
                    weights = contract_weights
                share = weights[n] / denominator if n in eligible and denominator > 0 else 0.0
                expression: dict[int, float] = {
                    self._x[(n, day, shift_id)]: 1.0 for day in range(horizon)
                }
                for variable, coefficient in total_undesirable[shift_id].items():
                    _add_to(expression, variable, -share * coefficient)
                positive = self._exact_positive_part(
                    expression,
                    expression_lower=-share * len(nurses) * horizon,
                    expression_upper=float(horizon),
                    name=f"undesirable_excess[{nurse_id},{shift_id}]",
                )
                _add_to(burden_terms, positive, 1.0)

            weekend_share = (
                weekend_weights[n] / weekend_denominator
                if n in weekend_eligible and weekend_denominator > 0
                else 0.0
            )
            weekend_expression = {
                weekend[(n, week)]: 1.0 for week in range(weekend_count)
            }
            for variable, coefficient in total_weekends.items():
                _add_to(weekend_expression, variable, -weekend_share * coefficient)
            weekend_excess = self._exact_positive_part(
                weekend_expression,
                expression_lower=-weekend_share * len(nurses) * weekend_count,
                expression_upper=float(weekend_count),
                name=f"weekend_excess[{nurse_id}]",
            )
            _add_to(burden_terms, weekend_excess, FAIRNESS_WEEKEND_BURDEN)

            threshold = float(member.fairness_threshold)
            excess_expression = dict(burden_terms)
            constant = -threshold
            # _exact_positive_part accepts variable terms only. Add a fixed-one
            # binary to carry the threshold constant through the same equations.
            fixed_one = model.binary(f"fairness_constant[{nurse_id}]")
            model.equality({fixed_one: 1.0}, 1.0)
            _add_to(excess_expression, fixed_one, constant)
            max_excess = max(
                0.0,
                max_workload_deviation + len(undesirable) * horizon
                + FAIRNESS_WEEKEND_BURDEN * weekend_count - threshold,
            )
            excess = self._exact_positive_part(
                excess_expression,
                expression_lower=-threshold,
                expression_upper=max_excess,
                name=f"fairness_excess[{nurse_id}]",
            )
            penalty = model.variable(
                f"fairness_penalty[{nurse_id}]",
                upper=math.ceil(P_FAIRNESS_EXCESS_SQUARED * max_excess * max_excess),
                integer=True,
            )
            model.cost(penalty, 1.0, "fairness")
            # This secant bound is redundant for the minimum feasible epigraph
            # value: ceil(P*x^2-eps) <= P*M*x + 1 for 0 <= x <= M.  It prevents
            # HiGHS presolve from returning a supposedly optimal vector with an
            # arbitrary positive fairness slack at x=0.  Such slack does not
            # change the projected roster, but it corrupts the reported objective
            # and can distort which roster the MILP searches for.
            model.constraint(
                {
                    penalty: 1.0,
                    excess: -P_FAIRNESS_EXCESS_SQUARED * max_excess,
                },
                upper=1.0,
            )
            self._fairness_excess[n] = excess
            self._fairness_penalty[n] = penalty
            # A dense valid outer approximation makes the first branch-and-bound
            # solve useful. Lazy cuts below still close the small rounding gap at
            # any incumbent, so proof never relies on this grid being exact.
            grid_step = 0.1
            grid_points = int(math.ceil(max_excess / grid_step))
            for point_index in range(1, grid_points + 1):
                point = min(max_excess, point_index * grid_step)
                slope = 2.0 * P_FAIRNESS_EXCESS_SQUARED * point
                intercept = -P_FAIRNESS_EXCESS_SQUARED * point * point
                model.constraint(
                    {penalty: 1.0, excess: -slope},
                    lower=intercept - _EVALUATOR_CEIL_EPSILON,
                )

        return model

    def _decode(self, vector: Sequence[float]) -> Schedule:
        schedule: Schedule = []
        options = [OFF_SHIFT, *self.inst.shifts]
        for n in range(len(self.inst.nurse_ids)):
            row: list[str] = []
            for day in range(self.inst.horizon):
                row.append(
                    max(options, key=lambda shift: vector[self._x[(n, day, shift)]])
                )
            schedule.append(row)
        return schedule

    @staticmethod
    def _status_name(status: int) -> str:
        return {
            0: "optimal",
            1: "limit_reached",
            2: "infeasible",
            3: "unbounded",
            4: "solver_error",
        }.get(int(status), "unknown")

    def solve(
        self,
        *,
        fixed_schedule: Sequence[Sequence[str]] | Mapping[str, Sequence[str]] | None = None,
    ) -> MILPResult:
        normalized_fixed = (
            None if fixed_schedule is None else validate_schedule(fixed_schedule, self.inst)
        )
        model = self._build_model(normalized_fixed)
        started = time.perf_counter()
        best_schedule: Schedule | None = None
        best_total: int | None = None
        best_breakdown: Dict[str, Any] | None = None
        best_bound: float | None = None
        last_result: Any = None
        last_model_objective: float | None = None
        last_schedule: Schedule | None = None
        last_model_criteria: dict[str, int] = {}
        objective_audit: list[Dict[str, Any]] = []
        cuts_seen: set[tuple[int, int]] = set()
        refinements = 0
        proven = False

        for _ in range(max(1, int(self.config.max_fairness_refinements) + 1)):
            elapsed = time.perf_counter() - started
            if self.config.time_limit_seconds is not None:
                remaining = float(self.config.time_limit_seconds) - elapsed
                if remaining <= 0.0:
                    break
            else:
                remaining = None
            objective, integrality, bounds, constraints = model.compile()
            options: dict[str, Any] = {
                "disp": bool(self.config.display_solver_log),
                "presolve": bool(self.config.presolve),
                "mip_rel_gap": float(self.config.mip_rel_gap),
            }
            if remaining is not None:
                options["time_limit"] = max(0.01, remaining)
            if self.config.threads is not None:
                options["threads"] = int(self.config.threads)
            with warnings.catch_warnings():
                # SciPy passes "threads" on to HiGHS but reports it as unknown.
                warnings.filterwarnings(
                    "ignore", message="Unrecognized options detected", category=RuntimeWarning
                )
                result = milp(
                    objective,
                    integrality=integrality,
                    bounds=bounds,
                    constraints=constraints,
                    options=options,
                )
            last_result = result
            dual = getattr(result, "mip_dual_bound", None)
            if dual is not None and math.isfinite(float(dual)):
                best_bound = (
                    float(dual)
                    if best_bound is None
                    else max(best_bound, float(dual))
                )
            if result.x is None:
                break

            vector = np.asarray(result.x, dtype=float)
            schedule = self._decode(vector)
            total, breakdown = self.evaluate_fn(schedule, self.inst, return_breakdown=True)
            total = int(total)
            model_objective = float(result.fun)
            model_criteria = {
                criterion: int(round(sum(
                    vector[index] * coefficient
                    for index, coefficient in coefficients.items()
                )))
                for criterion, coefficients in model.criterion_objective.items()
            }
            canonical_criteria = {
                criterion: int(breakdown[criterion])
                for criteria in TIER_CRITERIA.values()
                for criterion in criteria
            }
            objective_matches = (
                model_criteria == canonical_criteria
                and abs(model_objective - total) <= 1e-5
            )
            objective_audit.append({
                "refinement_iteration": len(objective_audit),
                "solver_status": self._status_name(result.status),
                "internal_model_objective": model_objective,
                "internal_model_bound": (
                    None if dual is None or not math.isfinite(float(dual)) else float(dual)
                ),
                "canonical_penalty": total,
                "internal_model_criterion_penalties": model_criteria,
                "canonical_criterion_penalties": canonical_criteria,
                "criterion_objective_matches_canonical": objective_matches,
            })
            if best_total is None or total < best_total:
                best_schedule = schedule
                best_total = total
                best_breakdown = dict(breakdown)
            last_model_objective = model_objective
            last_schedule = schedule
            last_model_criteria = model_criteria

            if int(result.status) == 0 and objective_matches:
                proven = True
                best_schedule = schedule
                best_total = total
                best_breakdown = dict(breakdown)
                best_bound = float(total)
                break

            new_cuts = 0
            fairness = breakdown.get("_fairness_by_nurse", {})
            for n, nurse_id in enumerate(self.inst.nurse_ids):
                excess = float((fairness.get(nurse_id) or {}).get("excess", 0.0))
                true_penalty = int((fairness.get(nurse_id) or {}).get("penalty", 0))
                modeled_penalty = int(round(vector[self._fairness_penalty[n]]))
                if modeled_penalty >= true_penalty:
                    continue
                # Quantization is only for duplicate detection, never for the cut.
                key = (n, int(round(excess * 1e12)))
                if key in cuts_seen:
                    continue
                cuts_seen.add(key)
                slope = 2.0 * P_FAIRNESS_EXCESS_SQUARED * excess
                intercept = -P_FAIRNESS_EXCESS_SQUARED * excess * excess
                model.constraint(
                    {
                        self._fairness_penalty[n]: 1.0,
                        self._fairness_excess[n]: -slope,
                    },
                    lower=intercept - _EVALUATOR_CEIL_EPSILON,
                )
                new_cuts += 1
            if new_cuts == 0:
                break
            refinements += 1

        runtime = time.perf_counter() - started
        if best_schedule is None or best_total is None or best_breakdown is None:
            status = self._status_name(getattr(last_result, "status", 4))
            message = str(getattr(last_result, "message", "no feasible roster returned"))
            raise RuntimeError(f"MILP produced no feasible roster ({status}): {message}")

        best_bound_valid = (
            None if best_bound is None else best_bound <= float(best_total) + 1e-5
        )
        message = str(getattr(last_result, "message", "time/refinement limit reached"))
        status = self._status_name(getattr(last_result, "status", 1))
        if best_bound_valid is False:
            # Never attach an impossible internal lower bound to the canonical
            # roster. Preserve the candidate and the iteration audit, but make
            # the lack of a trustworthy proof explicit.
            message += (
                "; discarded internal bound above the best canonical penalty "
                "(see objective_audit)"
            )
            best_bound = None
            proven = False
            status = "objective_inconsistency"

        gap = None
        if proven:
            gap = 0.0
        elif best_bound is not None:
            gap = max(0.0, (float(best_total) - best_bound) / max(abs(float(best_total)), 1.0))

        criterion_penalties: dict[str, int] = {}
        returned_matches_last = last_schedule == best_schedule
        canonical_best_criteria = {
            criterion: int(best_breakdown[criterion])
            for criteria in TIER_CRITERIA.values()
            for criterion in criteria
        }
        if returned_matches_last and last_model_criteria == canonical_best_criteria:
            criterion_penalties = dict(last_model_criteria)

        return MILPResult(
            schedule=best_schedule,
            total_penalty=best_total,
            breakdown=best_breakdown,
            runtime_seconds=runtime,
            solver_status="optimal" if proven else status,
            solver_message=message,
            optimality_proven=proven,
            optimality_gap=gap,
            best_bound=best_bound,
            model_objective=last_model_objective,
            mip_node_count=(
                None
                if getattr(last_result, "mip_node_count", None) is None
                else int(last_result.mip_node_count)
            ),
            fairness_refinements=refinements,
            model_criterion_penalties=criterion_penalties,
            objective_audit=objective_audit,
            best_bound_valid=best_bound_valid,
            proof_scope=(
                "canonical_objective_under_model_and_request_restrictions"
                if proven else "none"
            ),
            returned_schedule_matches_last_model_incumbent=returned_matches_last,
        )
