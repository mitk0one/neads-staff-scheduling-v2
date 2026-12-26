from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Tuple, Union

from .instance import NurseRosteringInstance


OFF_SHIFT = "Off"
SCORING_MODEL_VERSION = "custom-additive-v2.1"

# Tier 1: critical coverage and safety.
P_UNDERSTAFF_PER_MISSING_NURSE = 10_000
P_INELIGIBLE_SHIFT = 9_000
P_FORBIDDEN_SUCCESSION = 8_000
P_DAYS_OFF_VIOLATED = 7_000
P_MAX_CONSEC_WORK_FIRST_EXTRA_DAY = 6_000
P_MAX_WORKLOAD_PER_WORKDAY = 6_000

# Tier 2: contract and roster-pattern compliance.
P_MIN_WORKLOAD_PER_WORKDAY = 1_200
P_TYPE_QUOTA_PER_EXTRA_SHIFT = 1_000
P_MIN_CONSEC_OFF_PER_MISSING_DAY = 800
P_WEEKENDS_PER_EXTRA_WEEKEND = 700
P_MIN_CONSEC_WORK_PER_MISSING_DAY = 400

# Tier 3: fairness.
P_FAIRNESS_EXCESS_SQUARED = 300
FAIRNESS_WEEKEND_BURDEN = 2.0
FAIRNESS_UNDESIRABLE_SHIFTS = ("L",)

# Tier 4: preferences and efficiency.
P_OVERSTAFF_PER_EXTRA_NURSE = 100
PREFERENCE_MULT = 20


TIER_CRITERIA: Dict[str, Tuple[str, ...]] = {
    "critical": (
        "understaffing",
        "ineligible_shifts",
        "forbidden_successions",
        "mandatory_days_off",
        "max_consecutive_work",
        "max_workload",
    ),
    "contract": (
        "min_workload",
        "type_quota",
        "min_consecutive_off",
        "max_weekends",
        "min_consecutive_work",
    ),
    "fairness": ("fairness",),
    "soft": ("overstaffing", "preferences"),
}

PENALTY_LABELS: Dict[str, str] = {
    "understaffing": "Minimum coverage shortages",
    "ineligible_shifts": "Ineligible shift assignments",
    "forbidden_successions": "Forbidden shift successions",
    "mandatory_days_off": "Mandatory days off violated",
    "max_consecutive_work": "Maximum consecutive work",
    "max_workload": "Maximum workload exceeded",
    "min_workload": "Minimum workload missed",
    "type_quota": "Positive shift-type quotas exceeded",
    "min_consecutive_off": "Minimum consecutive rest missed",
    "max_weekends": "Maximum weekends exceeded",
    "min_consecutive_work": "Minimum consecutive work missed",
    "fairness": "Employee fairness threshold excess",
    "overstaffing": "Coverage surplus / overstaffing",
    "preferences": "Employee preference violations",
}


def render_scoring_logic_disclosure(inst: NurseRosteringInstance) -> str:
    """Render the exact objective supplied to an objective-informed LLM condition.

    Keeping this text beside the evaluator constants makes changes to the scoring
    implementation visible to the benchmark tests instead of maintaining a
    hand-written prompt that can silently drift away from the real objective.
    """
    workday_minutes = reference_workday_minutes(inst)
    thresholds = {
        nurse_id: float(inst.staff[nurse_id].fairness_threshold)
        for nurse_id in inst.nurse_ids
    }
    threshold_text = ", ".join(
        f"{nurse_id}={threshold:g}" for nurse_id, threshold in thresholds.items()
    )
    return f"""# Fully disclosed fitness and business-priority logic

The evaluator uses objective version `{SCORING_MODEL_VERSION}`. It minimizes one
additive total penalty; the reported fitness is exactly `-total_penalty`, so higher
fitness is better. The tier names below explain business importance, but the
calculation is additive rather than lexicographic.

| Area | Exact penalty contribution |
|---|---:|
| Understaffing | {P_UNDERSTAFF_PER_MISSING_NURSE:,} per missing nurse-shift |
| Ineligible shift assignment | {P_INELIGIBLE_SHIFT:,} per assignment |
| Forbidden next-day shift succession | {P_FORBIDDEN_SUCCESSION:,} per forbidden pair |
| Working on a mandatory day off | {P_DAYS_OFF_VIOLATED:,} per occurrence |
| Maximum consecutive work | For each overlong work block: {P_MAX_CONSEC_WORK_FIRST_EXTRA_DAY:,} x (2^extra_days - 1) |
| Maximum workload | ceil({P_MAX_WORKLOAD_PER_WORKDAY:,} x excess_minutes / {workday_minutes}) |
| Minimum workload | ceil({P_MIN_WORKLOAD_PER_WORKDAY:,} x missing_minutes / {workday_minutes}) |
| Positive shift-type maximum exceeded | {P_TYPE_QUOTA_PER_EXTRA_SHIFT:,} per extra shift |
| Minimum consecutive off | {P_MIN_CONSEC_OFF_PER_MISSING_DAY:,} per missing rest day in a short block |
| Maximum weekends exceeded | {P_WEEKENDS_PER_EXTRA_WEEKEND:,} per extra weekend |
| Minimum consecutive work | {P_MIN_CONSEC_WORK_PER_MISSING_DAY:,} per missing workday in a short block |
| Fairness excess | Per nurse: ceil({P_FAIRNESS_EXCESS_SQUARED:,} x excess^2) |
| Overstaffing | {P_OVERSTAFF_PER_EXTRA_NURSE:,} per extra nurse-shift |
| Preference violation | public request priority x {PREFERENCE_MULT:,} |

Business priority areas are: critical coverage/safety (understaffing, eligibility,
successions, mandatory leave, maximum consecutive work, maximum workload);
contract/roster compliance (minimum workload, type quotas, minimum rest, maximum
weekends, minimum consecutive work); fairness; then preferences and overstaffing.

Exact counting details:

- A weekend is worked when either day 5 or 6 of a seven-day block is worked.
- Work/off blocks touching day 0 or day {inst.horizon - 1} are boundary-censored and
  do not receive minimum-consecutive-work/off penalties.
- The reference workday is {workday_minutes} minutes. A nurse's workload target is
  the midpoint of that nurse's minimum and maximum workload.
- Fairness burden = workload deviation in reference workdays + excess L shifts above
  the contract-weighted expected share + {FAIRNESS_WEEKEND_BURDEN:g} x excess weekends
  above the contract-weighted expected share. Only workload inside the allowed range
  enters fairness because outside-range workload is already penalized elsewhere.
- Fairness excess = max(0, burden - the nurse's threshold). Thresholds are:
  {threshold_text}.
- All criterion contributions are summed once. A total penalty of 0 is the
  theoretical lower bound.
"""


class ScheduleValidationError(ValueError):
    """Raised when a schedule cannot be evaluated reliably."""


ScheduleInput = Union[Sequence[Sequence[str]], Mapping[str, Sequence[str]]]


def reference_workday_minutes(inst: NurseRosteringInstance) -> int:
    """Return a data-derived full workday duration for readable equivalents."""
    lengths = [int(shift.length) for shift in inst.shifts.values()]
    if not lengths:
        raise ValueError("cannot derive a workday duration without working shifts")
    return int(round(statistics.median(lengths)))


def validate_schedule(
    schedule: ScheduleInput,
    inst: NurseRosteringInstance,
) -> List[List[str]]:
    """Validate and normalize a schedule to the instance's nurse ordering.

    Mapping input is preferred for externally generated schedules because nurse
    identity is explicit. Matrix input remains supported for all optimization
    algorithms and must follow ``inst.nurse_ids`` exactly.
    """
    if not getattr(inst, "_validated", False):
        inst.validate()

    if isinstance(schedule, Mapping):
        supplied = set(schedule)
        expected = set(inst.nurse_ids)
        missing = sorted(expected - supplied)
        extra = sorted(supplied - expected)
        if missing or extra:
            raise ScheduleValidationError(
                f"schedule nurse IDs do not match the instance; missing={missing}, extra={extra}"
            )
        rows: List[Sequence[str]] = [schedule[nurse_id] for nurse_id in inst.nurse_ids]
    else:
        if isinstance(schedule, (str, bytes)):
            raise ScheduleValidationError("schedule must be a matrix or a nurse-ID mapping")
        try:
            rows = list(schedule)
        except TypeError as exc:
            raise ScheduleValidationError("schedule is not iterable") from exc
        if len(rows) != len(inst.nurse_ids):
            raise ScheduleValidationError(
                f"schedule has {len(rows)} nurse rows; expected {len(inst.nurse_ids)}"
            )

    allowed = {OFF_SHIFT, *inst.shifts.keys()}
    normalized: List[List[str]] = []
    errors: List[str] = []

    for nurse_index, nurse_id in enumerate(inst.nurse_ids):
        row = rows[nurse_index]
        if isinstance(row, (str, bytes)):
            errors.append(f"nurse {nurse_id!r} row must be a sequence of shift codes")
            continue
        try:
            values = list(row)
        except TypeError:
            errors.append(f"nurse {nurse_id!r} row is not iterable")
            continue
        if len(values) != inst.horizon:
            errors.append(
                f"nurse {nurse_id!r} has {len(values)} days; expected {inst.horizon}"
            )
            continue
        for day, shift_id in enumerate(values):
            if not isinstance(shift_id, str) or shift_id not in allowed:
                errors.append(
                    f"nurse {nurse_id!r}, day {day}: unknown shift value {shift_id!r}"
                )
        normalized.append(values)

    if errors:
        formatted = "\n  - ".join(errors)
        raise ScheduleValidationError(f"Invalid schedule:\n  - {formatted}")
    return normalized


def _empty_penalties() -> Dict[str, int]:
    return {
        criterion: 0
        for criteria in TIER_CRITERIA.values()
        for criterion in criteria
    }


def _empty_violations() -> Dict[str, Union[int, float]]:
    return {
        "missing_nurse_shifts": 0,
        "understaffed_periods": 0,
        "extra_nurse_shifts": 0,
        "overstaffed_periods": 0,
        "ineligible_assignments": 0,
        "forbidden_pairs": 0,
        "mandatory_days_off_worked": 0,
        "max_consecutive_excess_days": 0,
        "max_workload_excess_workdays": 0.0,
        "min_workload_missing_workdays": 0.0,
        "type_quota_extra_shifts": 0,
        "min_consecutive_off_missing_days": 0,
        "extra_weekends": 0,
        "min_consecutive_work_missing_days": 0,
        "employees_over_fairness_threshold": 0,
        "violated_preference_weight": 0,
        "violated_preferences": 0,
    }


def _scaled_workday_penalty(
    difference_minutes: int,
    penalty_per_workday: int,
    workday_minutes: int,
) -> int:
    if difference_minutes <= 0:
        return 0
    raw = penalty_per_workday * difference_minutes / float(workday_minutes)
    return int(math.ceil(raw - 1e-12))


def _work_off_blocks(row: Sequence[str]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Return inclusive (start, end) blocks of work and time off."""
    work_blocks: List[Tuple[int, int]] = []
    off_blocks: List[Tuple[int, int]] = []
    if not row:
        return work_blocks, off_blocks

    start = 0
    working = row[0] != OFF_SHIFT
    for day in range(1, len(row) + 1):
        next_working = row[day] != OFF_SHIFT if day < len(row) else not working
        if day == len(row) or next_working != working:
            block = (start, day - 1)
            (work_blocks if working else off_blocks).append(block)
            if day < len(row):
                start = day
                working = next_working
    return work_blocks, off_blocks


def _weekends_worked(row: Sequence[str], horizon: int) -> int:
    weekends = 0
    for week_start in range(0, horizon, 7):
        weekend_days = [day for day in (week_start + 5, week_start + 6) if day < horizon]
        if weekend_days and any(row[day] != OFF_SHIFT for day in weekend_days):
            weekends += 1
    return weekends


def _coverage_penalties(
    schedule: List[List[str]],
    inst: NurseRosteringInstance,
    penalties: Dict[str, int],
    violations: Dict[str, Union[int, float]],
) -> Dict[str, float]:
    total_required = 0
    worst_shortfall_fraction = 0.0

    for day in range(inst.horizon):
        for shift_id in inst.shifts:
            cover = inst.cover[(day, shift_id)]
            required = int(cover.required)
            assigned = sum(row[day] == shift_id for row in schedule)
            total_required += required

            if assigned < required:
                missing = required - assigned
                penalties["understaffing"] += missing * P_UNDERSTAFF_PER_MISSING_NURSE
                violations["missing_nurse_shifts"] += missing
                violations["understaffed_periods"] += 1
                if required > 0:
                    worst_shortfall_fraction = max(
                        worst_shortfall_fraction, missing / float(required)
                    )
            elif assigned > required:
                extra = assigned - required
                penalties["overstaffing"] += extra * P_OVERSTAFF_PER_EXTRA_NURSE
                violations["extra_nurse_shifts"] += extra
                violations["overstaffed_periods"] += 1

    missing_total = int(violations["missing_nurse_shifts"])
    extra_total = int(violations["extra_nurse_shifts"])
    coverage_satisfaction = (
        1.0 if total_required <= 0 else max(0.0, 1.0 - missing_total / float(total_required))
    )
    overstaffing_rate = 0.0 if total_required <= 0 else extra_total / float(total_required)
    return {
        "total_required_assignments": float(total_required),
        "coverage_satisfaction_rate": coverage_satisfaction,
        "overstaffing_rate": overstaffing_rate,
        "worst_shortfall_fraction": worst_shortfall_fraction,
    }


def _preference_penalties(
    schedule: List[List[str]],
    inst: NurseRosteringInstance,
    penalties: Dict[str, int],
    violations: Dict[str, Union[int, float]],
) -> Dict[str, float]:
    index = {nurse_id: i for i, nurse_id in enumerate(inst.nurse_ids)}
    total_weight = 0
    violated_weight = 0
    violated_requests = 0

    for request in inst.shift_on_requests:
        weight = int(request.weight)
        total_weight += weight
        if schedule[index[request.nurse]][request.day] != request.shift:
            penalties["preferences"] += weight * PREFERENCE_MULT
            violated_weight += weight
            violated_requests += 1

    for request in inst.shift_off_requests:
        weight = int(request.weight)
        total_weight += weight
        if schedule[index[request.nurse]][request.day] == request.shift:
            penalties["preferences"] += weight * PREFERENCE_MULT
            violated_weight += weight
            violated_requests += 1

    violations["violated_preference_weight"] = violated_weight
    violations["violated_preferences"] = violated_requests
    satisfaction = 1.0 if total_weight <= 0 else 1.0 - violated_weight / float(total_weight)
    return {
        "total_preference_weight": float(total_weight),
        "preference_satisfaction_rate": max(0.0, satisfaction),
    }


def _nurse_penalties(
    schedule: List[List[str]],
    inst: NurseRosteringInstance,
    penalties: Dict[str, int],
    violations: Dict[str, Union[int, float]],
    workday_minutes: int,
) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}

    for nurse_index, nurse_id in enumerate(inst.nurse_ids):
        member = inst.staff[nurse_id]
        row = schedule[nurse_index]
        shift_counts = {shift_id: 0 for shift_id in inst.shifts}
        total_minutes = 0

        for shift_id in row:
            if shift_id == OFF_SHIFT:
                continue
            shift_counts[shift_id] += 1
            total_minutes += int(inst.shifts[shift_id].length)

        for shift_id, used in shift_counts.items():
            maximum = member.max_shifts[shift_id]
            if maximum is None:
                continue
            maximum = int(maximum)
            if maximum == 0 and used > 0:
                penalties["ineligible_shifts"] += used * P_INELIGIBLE_SHIFT
                violations["ineligible_assignments"] += used
            elif maximum > 0 and used > maximum:
                extra = used - maximum
                penalties["type_quota"] += extra * P_TYPE_QUOTA_PER_EXTRA_SHIFT
                violations["type_quota_extra_shifts"] += extra

        minimum_minutes = member.min_total_minutes
        maximum_minutes = member.max_total_minutes
        if minimum_minutes is not None and total_minutes < int(minimum_minutes):
            difference = int(minimum_minutes) - total_minutes
            penalties["min_workload"] += _scaled_workday_penalty(
                difference, P_MIN_WORKLOAD_PER_WORKDAY, workday_minutes
            )
            violations["min_workload_missing_workdays"] += difference / float(workday_minutes)
        if maximum_minutes is not None and total_minutes > int(maximum_minutes):
            difference = total_minutes - int(maximum_minutes)
            penalties["max_workload"] += _scaled_workday_penalty(
                difference, P_MAX_WORKLOAD_PER_WORKDAY, workday_minutes
            )
            violations["max_workload_excess_workdays"] += difference / float(workday_minutes)

        for day in inst.days_off.get(nurse_id, set()):
            if row[day] != OFF_SHIFT:
                penalties["mandatory_days_off"] += P_DAYS_OFF_VIOLATED
                violations["mandatory_days_off_worked"] += 1

        for day in range(inst.horizon - 1):
            today = row[day]
            tomorrow = row[day + 1]
            if today == OFF_SHIFT or tomorrow == OFF_SHIFT:
                continue
            if tomorrow in inst.shifts[today].forbidden_next:
                penalties["forbidden_successions"] += P_FORBIDDEN_SUCCESSION
                violations["forbidden_pairs"] += 1

        work_blocks, off_blocks = _work_off_blocks(row)
        maximum_work = member.max_consec_shifts
        if maximum_work is not None:
            for start, end in work_blocks:
                length = end - start + 1
                if length > int(maximum_work):
                    extra_days = length - int(maximum_work)
                    # Cumulative exponential: 6k, then +12k, then +24k, ...
                    penalties["max_consecutive_work"] += (
                        P_MAX_CONSEC_WORK_FIRST_EXTRA_DAY * (2**extra_days - 1)
                    )
                    violations["max_consecutive_excess_days"] += extra_days

        # Without roster history, blocks touching a horizon boundary are
        # censored: they may continue outside the observed two weeks.
        minimum_work = member.min_consec_shifts
        if minimum_work is not None and int(minimum_work) > 0:
            for start, end in work_blocks:
                if start == 0 or end == inst.horizon - 1:
                    continue
                length = end - start + 1
                if length < int(minimum_work):
                    missing = int(minimum_work) - length
                    penalties["min_consecutive_work"] += (
                        missing * P_MIN_CONSEC_WORK_PER_MISSING_DAY
                    )
                    violations["min_consecutive_work_missing_days"] += missing

        minimum_off = member.min_consec_days_off
        if minimum_off is not None and int(minimum_off) > 0:
            for start, end in off_blocks:
                if start == 0 or end == inst.horizon - 1:
                    continue
                length = end - start + 1
                if length < int(minimum_off):
                    missing = int(minimum_off) - length
                    penalties["min_consecutive_off"] += (
                        missing * P_MIN_CONSEC_OFF_PER_MISSING_DAY
                    )
                    violations["min_consecutive_off_missing_days"] += missing

        weekends = _weekends_worked(row, inst.horizon)
        maximum_weekends = member.max_weekends
        if maximum_weekends is not None and weekends > int(maximum_weekends):
            extra = weekends - int(maximum_weekends)
            penalties["max_weekends"] += extra * P_WEEKENDS_PER_EXTRA_WEEKEND
            violations["extra_weekends"] += extra

        minimum = float(member.min_total_minutes or 0)
        maximum = float(member.max_total_minutes if member.max_total_minutes is not None else minimum)
        target_minutes = (minimum + maximum) / 2.0
        stats[nurse_id] = {
            "total_minutes": total_minutes,
            "target_minutes": target_minutes,
            "minimum_minutes": minimum,
            "maximum_minutes": maximum,
            "shift_counts": shift_counts,
            "weekends_worked": weekends,
        }

    return stats


def _fairness_penalties(
    inst: NurseRosteringInstance,
    stats: Dict[str, Dict[str, Any]],
    penalties: Dict[str, int],
    violations: Dict[str, Union[int, float]],
    workday_minutes: int,
) -> Dict[str, Dict[str, float]]:
    undesirable_shifts = [sid for sid in FAIRNESS_UNDESIRABLE_SHIFTS if sid in inst.shifts]

    contract_weights = {
        nurse_id: max(float(data["target_minutes"]) / workday_minutes, 0.0)
        for nurse_id, data in stats.items()
    }

    expected_undesirable: Dict[Tuple[str, str], float] = {}
    for shift_id in undesirable_shifts:
        total_assigned = sum(int(data["shift_counts"][shift_id]) for data in stats.values())
        eligible = [
            nurse_id
            for nurse_id in inst.nurse_ids
            if inst.staff[nurse_id].max_shifts.get(shift_id) is None
            or int(inst.staff[nurse_id].max_shifts[shift_id]) > 0
        ]
        denominator = sum(contract_weights[nurse_id] for nurse_id in eligible)
        if denominator <= 0 and eligible:
            denominator = float(len(eligible))
            weights = {nurse_id: 1.0 for nurse_id in eligible}
        else:
            weights = contract_weights
        for nurse_id in inst.nurse_ids:
            expected_undesirable[(nurse_id, shift_id)] = (
                total_assigned * weights[nurse_id] / denominator
                if nurse_id in eligible and denominator > 0
                else 0.0
            )

    total_weekends = sum(int(data["weekends_worked"]) for data in stats.values())
    weekend_eligible = [
        nurse_id
        for nurse_id in inst.nurse_ids
        if inst.staff[nurse_id].max_weekends is None
        or int(inst.staff[nurse_id].max_weekends) > 0
    ]
    weekend_denominator = sum(contract_weights[nurse_id] for nurse_id in weekend_eligible)
    if weekend_denominator <= 0 and weekend_eligible:
        weekend_denominator = float(len(weekend_eligible))
        weekend_weights = {nurse_id: 1.0 for nurse_id in weekend_eligible}
    else:
        weekend_weights = contract_weights

    fairness_by_nurse: Dict[str, Dict[str, float]] = {}
    employees_over = 0

    for nurse_id in inst.nurse_ids:
        data = stats[nurse_id]
        # Contract under/over-work is already penalized in Tiers 1 and 2.
        # Fairness measures only where an employee sits *inside* their allowed
        # range, so the same deviation is not counted twice.
        fairness_minutes = min(
            max(float(data["total_minutes"]), float(data["minimum_minutes"])),
            float(data["maximum_minutes"]),
        )
        workload_deviation = abs(
            fairness_minutes - float(data["target_minutes"])
        ) / workday_minutes

        undesirable_excess = 0.0
        for shift_id in undesirable_shifts:
            actual = float(data["shift_counts"][shift_id])
            expected = expected_undesirable[(nurse_id, shift_id)]
            undesirable_excess += max(0.0, actual - expected)

        expected_weekends = (
            total_weekends * weekend_weights[nurse_id] / weekend_denominator
            if nurse_id in weekend_eligible and weekend_denominator > 0
            else 0.0
        )
        weekend_excess = max(0.0, float(data["weekends_worked"]) - expected_weekends)
        burden = (
            workload_deviation
            + undesirable_excess
            + FAIRNESS_WEEKEND_BURDEN * weekend_excess
        )
        threshold = float(inst.staff[nurse_id].fairness_threshold)
        excess = max(0.0, burden - threshold)
        nurse_penalty = int(math.ceil(P_FAIRNESS_EXCESS_SQUARED * excess * excess - 1e-12))
        penalties["fairness"] += nurse_penalty
        if excess > 0:
            employees_over += 1

        fairness_by_nurse[nurse_id] = {
            "workload_deviation_workdays": workload_deviation,
            "undesirable_shift_excess": undesirable_excess,
            "weekend_excess": weekend_excess,
            "burden": burden,
            "threshold": threshold,
            "excess": excess,
            "penalty": float(nurse_penalty),
        }

    violations["employees_over_fairness_threshold"] = employees_over
    return fairness_by_nurse


def evaluate(
    schedule: ScheduleInput,
    inst: NurseRosteringInstance,
    return_breakdown: bool = False,
) -> Union[int, Tuple[int, Dict[str, Any]]]:
    """Calculate one conventional additive penalty for a complete schedule.

    Optimization algorithms minimize the returned penalty or maximize its
    negative. Tier values in the breakdown are explanatory subtotals only.
    """
    normalized = validate_schedule(schedule, inst)
    workday_minutes = reference_workday_minutes(inst)
    penalties = _empty_penalties()
    violations = _empty_violations()

    metrics = _coverage_penalties(normalized, inst, penalties, violations)
    metrics.update(_preference_penalties(normalized, inst, penalties, violations))
    nurse_stats = _nurse_penalties(
        normalized, inst, penalties, violations, workday_minutes
    )
    fairness_by_nurse = _fairness_penalties(
        inst, nurse_stats, penalties, violations, workday_minutes
    )

    total = int(sum(penalties.values()))
    tiers = {
        tier: int(sum(penalties[key] for key in criteria))
        for tier, criteria in TIER_CRITERIA.items()
    }
    metrics.update(
        {
            "reference_workday_minutes": float(workday_minutes),
            "fitness": float(-total),
            "employees_over_fairness_threshold_rate": (
                float(violations["employees_over_fairness_threshold"])
                / max(len(inst.nurse_ids), 1)
            ),
        }
    )

    breakdown: Dict[str, Any] = dict(penalties)
    breakdown["_tiers"] = tiers
    breakdown["_violations"] = violations
    breakdown["_metrics"] = metrics
    breakdown["_fairness_by_nurse"] = fairness_by_nurse

    if return_breakdown:
        return total, breakdown
    return total


def summarize_schedule_basic(
    schedule: ScheduleInput,
    inst: NurseRosteringInstance,
) -> Dict[str, Union[int, float]]:
    normalized = validate_schedule(schedule, inst)
    total_assignments = sum(
        shift_id != OFF_SHIFT for row in normalized for shift_id in row
    )
    return {
        "num_nurses": len(inst.nurse_ids),
        "horizon": inst.horizon,
        "total_assignments": int(total_assignments),
        "avg_assignments_per_nurse": total_assignments / max(len(inst.nurse_ids), 1),
    }


def format_breakdown_table(
    total: int,
    breakdown: Dict[str, Any],
    *,
    include_zeros: bool = True,
) -> str:
    lines: List[str] = []
    for tier, criteria in TIER_CRITERIA.items():
        tier_value = int(breakdown.get("_tiers", {}).get(tier, 0))
        lines.append(f"  {tier.replace('_', ' ').title()} subtotal: {tier_value:,}")
        for criterion in criteria:
            value = int(breakdown.get(criterion, 0))
            if include_zeros or value:
                share = 100.0 * value / total if total > 0 else 0.0
                lines.append(
                    f"    - {PENALTY_LABELS[criterion]:<42} {value:>12,}  ({share:5.1f}%)"
                )
    return "\n".join(lines) + "\n"


def _quality_label(total: int, breakdown: Dict[str, Any]) -> Tuple[str, List[str]]:
    tiers = breakdown.get("_tiers", {})
    violations = breakdown.get("_violations", {})
    metrics = breakdown.get("_metrics", {})

    if int(tiers.get("critical", 0)) > 0:
        reasons: List[str] = []
        if int(violations.get("missing_nurse_shifts", 0)) > 0:
            reasons.append("minimum patient coverage is not fully satisfied")
        if int(violations.get("ineligible_assignments", 0)) > 0:
            reasons.append("at least one nurse has an ineligible shift")
        if int(violations.get("forbidden_pairs", 0)) > 0:
            reasons.append("at least one unsafe shift succession occurs")
        if int(violations.get("mandatory_days_off_worked", 0)) > 0:
            reasons.append("mandatory leave is violated")
        if int(violations.get("max_consecutive_excess_days", 0)) > 0:
            reasons.append("maximum consecutive work is exceeded")
        if float(violations.get("max_workload_excess_workdays", 0.0)) > 0:
            reasons.append("maximum workload is exceeded")
        return "UNSAFE", reasons

    if int(tiers.get("contract", 0)) > 0:
        return "NON-COMPLIANT", [
            "critical coverage and safety rules are satisfied",
            "one or more contract or roster-pattern requirements still need correction",
        ]

    fairness_rate = float(metrics.get("employees_over_fairness_threshold_rate", 0.0))
    preference_rate = float(metrics.get("preference_satisfaction_rate", 1.0))
    overstaffing_rate = float(metrics.get("overstaffing_rate", 0.0))

    if fairness_rate == 0 and preference_rate >= 0.85 and overstaffing_rate <= 0.02:
        return "EXCELLENT", [
            "coverage, safety, and contract requirements are satisfied",
            "no employee exceeds the fairness tolerance",
            "preferences and staffing efficiency are strong",
        ]
    if fairness_rate <= 0.10 and preference_rate >= 0.70 and overstaffing_rate <= 0.05:
        return "GOOD", [
            "coverage, safety, and contract requirements are satisfied",
            "fairness, preferences, and staffing efficiency are within the good range",
        ]
    return "ACCEPTABLE", [
        "coverage, safety, and contract requirements are satisfied",
        "fairness, preferences, or excess staffing can still be improved",
    ]


def quality_assessment(
    total: int,
    breakdown: Dict[str, Any],
) -> Dict[str, Any]:
    """Return the business label and its concrete reasons as structured data."""
    label, reasons = _quality_label(int(total), breakdown)
    return {"label": label, "reasons": list(reasons)}


def print_human_interpretation_custom(
    schedule: ScheduleInput,
    inst: NurseRosteringInstance,
    total: int,
    breakdown: Dict[str, Any],
    *,
    title: str = "SCHEDULE QUALITY REPORT",
    top_k: int | None = None,
) -> None:
    """Print a business-readable explanation of the single fitness outcome."""
    _ = top_k  # retained for compatibility with older callers
    summary = summarize_schedule_basic(schedule, inst)
    metrics = breakdown.get("_metrics", {})
    violations = breakdown.get("_violations", {})
    tiers = breakdown.get("_tiers", {})
    label, reasons = _quality_label(int(total), breakdown)

    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)
    print("\nOptimization outcome:")
    print("  Validation: PASSED")
    print(f"  Total penalty: {int(total):,}  (lower is better)")
    print(f"  Fitness: {-int(total):,}  (higher is better)")
    print(f"  Quality label: {label}")

    print("\nSchedule summary:")
    print(f"  Nurses: {summary['num_nurses']}")
    print(f"  Planning horizon: {summary['horizon']} days")
    print(
        f"  Working assignments: {summary['total_assignments']} "
        f"(average {float(summary['avg_assignments_per_nurse']):.1f} per nurse)"
    )
    print(
        f"  Reference workday: {int(metrics.get('reference_workday_minutes', 0))} minutes "
        "(used only to express workload differences as workday equivalents)"
    )

    print("\nArea contribution to the total penalty:")
    total_for_share = max(float(total), 1.0)
    tier_names = {
        "critical": "Critical coverage and safety",
        "contract": "Contract and roster patterns",
        "fairness": "Employee fairness",
        "soft": "Preferences and staffing efficiency",
    }
    for tier in ("critical", "contract", "fairness", "soft"):
        value = int(tiers.get(tier, 0))
        print(
            f"  {tier_names[tier]:<38} {value:>12,}  "
            f"({100.0 * value / total_for_share:5.1f}%)"
        )

    print("\nDetailed criterion breakdown:")
    print(format_breakdown_table(int(total), breakdown, include_zeros=True), end="")

    print("\nOperational indicators:")
    print(
        f"  Minimum coverage satisfied: "
        f"{100.0 * float(metrics.get('coverage_satisfaction_rate', 0.0)):.1f}%"
    )
    print(
        f"  Missing nurse-shifts: {int(violations.get('missing_nurse_shifts', 0))} "
        f"across {int(violations.get('understaffed_periods', 0))} shift-periods"
    )
    print(
        f"  Overstaffing rate: {100.0 * float(metrics.get('overstaffing_rate', 0.0)):.1f}%"
    )
    print(
        f"  Weighted preferences satisfied: "
        f"{100.0 * float(metrics.get('preference_satisfaction_rate', 1.0)):.1f}%"
    )
    print(
        f"  Employees above fairness threshold: "
        f"{int(violations.get('employees_over_fairness_threshold', 0))} "
        f"of {len(inst.nurse_ids)}"
    )

    print("\nBusiness interpretation:")
    for reason in reasons:
        print(f"  - {reason}.")

    if total == 0:
        print(
            "\n  A zero penalty is the theoretical lower bound. It is a proven optimum only "
            "if an exact solver also proves that this schedule is feasible under every rule."
        )
