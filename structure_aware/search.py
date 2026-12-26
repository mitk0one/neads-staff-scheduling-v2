"""Variable-neighborhood search over canonical nurse-roster evaluations."""
from __future__ import annotations

import math
import random
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

from nurse_rostering.evaluator import ScheduleInput, TIER_CRITERIA, evaluate, validate_schedule
from nurse_rostering.instance import NurseRosteringInstance
from .alns import (
    ALNSConfig, ContextualLinUCBConfig, ActionDescriptor, ActionTransition,
    build_selector, initial_temperature,
)
from .neighborhoods import (
    DEFAULT_SIZE_PROFILES, NeighborhoodPlan, NeighborhoodSize, NeighborhoodSpec,
    parse_neighborhoods, parse_size_profiles, plan_neighborhood,
)
from .reconstruction import (
    ReconstructionConfig, ReconstructionRequest, ReconstructionResult,
    criterion_penalties, reconstruct,
)
from .representation import WorkOffView


DEFAULT_VND_NEIGHBORHOODS: tuple[dict[str, Any], ...] = (
    {"name": "shift_reassign", "size": "small", "trials": 3, "target": "auto"},
    {"name": "same_day_swap", "size": "small", "trials": 4, "target": "auto"},
    {"name": "multi_nurse_cycle", "size": "small", "trials": 3, "target": "random"},
    {"name": "block_swap", "size": "small", "trials": 3, "target": "auto"},
    {"name": "weekend_block_swap", "size": "small", "trials": 2,
     "target": ["max_weekends", "fairness", "preferences"]},
    {"name": "targeted_reconstruct", "size": "small", "trials": 1,
     "target": "auto", "work_off": "locked"},
    {"name": "targeted_reconstruct", "size": "medium", "trials": 1,
     "target": "auto", "work_off": "released"},
)

DEFAULT_VNS_SHAKE: tuple[dict[str, Any], ...] = (
    {"name": "same_day_swap", "size": "small", "target": "random"},
    {"name": "block_swap", "size": "medium", "target": "random"},
    {"name": "multi_nurse_cycle", "size": "small", "target": "random"},
    {"name": "random_reconstruct", "size": "medium", "target": "random",
     "work_off": "released"},
)

DEFAULT_FIX_AND_OPTIMIZE_NEIGHBORHOODS: tuple[dict[str, Any], ...] = (
    {"name": "fix_and_optimize", "size": "medium", "trials": 2,
     "target": "auto", "work_off": "released", "parameters": {"family": "auto", "adjacent_days": 1}},
    {"name": "fix_and_optimize", "size": "large", "trials": 2,
     "target": "auto", "work_off": "released", "parameters": {"family": "mixed", "adjacent_days": 1}},
    {"name": "fix_and_optimize", "size": "large", "trials": 1,
     "target": "random", "work_off": "released", "parameters": {"family": "mixed", "adjacent_days": 2}},
)

DEFAULT_LOCAL_BRANCHING_NEIGHBORHOODS: tuple[dict[str, Any], ...] = tuple(
    {"name": "local_branching", "size": "large", "trials": 1,
     "target": "random", "work_off": "released", "engine": "milp",
     "parameters": {"radius": radius}}
    for radius in (4, 8, 12, 20)
)

SEARCH_ALGORITHMS = {
    "vnd", "vns", "fix_and_optimize", "local_branching", "alns", "alns_uniform",
    "alns_contextual_linucb", "alns_contextual_greedy",
}

CONTEXTUAL_ALNS_SELECTORS = {"contextual_linucb", "contextual_greedy"}


@dataclass(frozen=True)
class CoverageConfig:
    """Opt-in exploratory scheduling; absent/``off`` preserves historical search."""

    mode: str = "off"
    minimum_cheap_attempts: int = 12
    minimum_reconstruction_attempts: int = 5
    minimum_local_branching_attempts: int = 3
    per_action_minimums: Mapping[str, int] = field(default_factory=dict)
    exploitation_after_coverage: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {"off", "coverage_then_search", "frozen_start_operator_audit"}:
            raise ValueError(
                "coverage.mode must be off, coverage_then_search, or frozen_start_operator_audit"
            )
        for name in (
            "minimum_cheap_attempts", "minimum_reconstruction_attempts",
            "minimum_local_branching_attempts",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"coverage.{name} must be a nonnegative integer")
        if type(self.exploitation_after_coverage) is not bool:
            raise ValueError("coverage.exploitation_after_coverage must be boolean")
        for key, value in self.per_action_minimums.items():
            if not isinstance(key, str) or not key.strip() or type(value) is not int or value < 0:
                raise ValueError("coverage.per_action_minimums must map names to nonnegative integers")


@dataclass(frozen=True)
class StructureSearchConfig:
    algorithm: str = "vnd"
    profile_name: str | None = None
    seed: int = 0
    evaluation_limit: int | None = 400
    time_limit_seconds: float | None = None
    max_iterations: int = 10_000
    critical_feasible: bool = True
    action_catalogue: str | None = None
    local_descent_max_attempts: int = 30
    size_profiles: Mapping[str, NeighborhoodSize] = field(
        default_factory=lambda: dict(DEFAULT_SIZE_PROFILES)
    )
    neighborhoods: tuple[NeighborhoodSpec, ...] = ()
    shake_neighborhoods: tuple[NeighborhoodSpec, ...] = ()
    local_descent_neighborhoods: tuple[NeighborhoodSpec, ...] = ()
    coverage: CoverageConfig = field(default_factory=CoverageConfig)
    alns: ALNSConfig = field(default_factory=ALNSConfig)
    reconstruction: ReconstructionConfig = field(default_factory=lambda: ReconstructionConfig(
        engine="cp_sat", time_limit_seconds=2.0, seed=0, workers=1,
        max_fairness_refinements=5,
    ))

    def __post_init__(self) -> None:
        if self.algorithm not in SEARCH_ALGORITHMS:
            raise ValueError(f"algorithm must be one of {sorted(SEARCH_ALGORITHMS)}")
        if self.profile_name is not None and (
            not isinstance(self.profile_name, str) or not self.profile_name.strip()
        ):
            raise ValueError("profile_name must be a non-empty string or null")
        if type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("search seed must be a nonnegative signed 32-bit integer")
        if self.evaluation_limit is not None and (
            type(self.evaluation_limit) is not int or self.evaluation_limit < 1
        ):
            raise ValueError("evaluation_limit must be a positive integer or null")
        if self.time_limit_seconds is not None and (
            not math.isfinite(self.time_limit_seconds) or self.time_limit_seconds <= 0
        ):
            raise ValueError("time_limit_seconds must be positive and finite or null")
        if self.evaluation_limit is None and self.time_limit_seconds is None:
            raise ValueError("at least one search budget must be configured")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if type(self.local_descent_max_attempts) is not int or self.local_descent_max_attempts < 1:
            raise ValueError("local_descent_max_attempts must be a positive integer")
        if type(self.critical_feasible) is not bool:
            raise ValueError("critical_feasible must be boolean")
        if self.action_catalogue is not None and (
            not isinstance(self.action_catalogue, str) or not self.action_catalogue.strip()
        ):
            raise ValueError("action_catalogue must be a non-empty string or null")
        if not self.neighborhoods:
            raise ValueError("VND neighborhoods must not be empty")
        if self.algorithm == "vns" and not self.shake_neighborhoods:
            raise ValueError("VNS shake_neighborhoods must not be empty")
        if self.algorithm == "fix_and_optimize" and any(
            spec.name != "fix_and_optimize" for spec in self.neighborhoods
        ):
            raise ValueError("Fix-and-Optimize neighborhoods must use name=fix_and_optimize")
        if self.algorithm == "local_branching" and any(
            spec.name != "local_branching" for spec in self.neighborhoods
        ):
            raise ValueError("Local Branching neighborhoods must use name=local_branching")
        if self.algorithm == "alns_uniform" and self.alns.selector != "uniform":
            raise ValueError("algorithm=alns_uniform requires alns.selector=uniform")
        if self.algorithm == "alns" and self.alns.selector != "adaptive_weight":
            raise ValueError("algorithm=alns requires alns.selector=adaptive_weight")
        if self.algorithm == "alns_contextual_linucb" \
                and self.alns.selector != "contextual_linucb":
            raise ValueError(
                "algorithm=alns_contextual_linucb requires alns.selector=contextual_linucb"
            )
        if self.algorithm == "alns_contextual_greedy" \
                and self.alns.selector != "contextual_greedy":
            raise ValueError(
                "algorithm=alns_contextual_greedy requires alns.selector=contextual_greedy"
            )


@dataclass
class StructureSearchResult:
    schedule: list[list[str]]
    total_penalty: int
    breakdown: dict[str, Any]
    diagnostics: dict[str, Any]
    events: list[dict[str, Any]]


def search_config_from_mapping(document: Mapping[str, Any]) -> StructureSearchConfig:
    if not isinstance(document, Mapping):
        raise ValueError("search configuration must be a mapping")
    allowed = {
        "algorithm", "profile_name", "seed", "evaluation_limit", "time_limit_seconds", "max_iterations",
        "critical_feasible", "local_descent_max_attempts", "size_profiles",
        "neighborhoods", "shake_neighborhoods", "local_descent_neighborhoods",
        "reconstruction", "coverage", "action_catalogue", "alns",
    }
    unknown = set(document) - allowed
    if unknown:
        raise ValueError(f"unknown search configuration fields: {sorted(unknown)}")
    algorithm = str(document.get("algorithm", "vnd")).lower()
    sizes = parse_size_profiles(document.get("size_profiles"))
    default_neighborhoods = {
        "vnd": DEFAULT_VND_NEIGHBORHOODS,
        "vns": DEFAULT_VND_NEIGHBORHOODS,
        "fix_and_optimize": DEFAULT_FIX_AND_OPTIMIZE_NEIGHBORHOODS,
        "local_branching": DEFAULT_LOCAL_BRANCHING_NEIGHBORHOODS,
    }.get(algorithm, DEFAULT_VND_NEIGHBORHOODS)
    raw_neighborhoods = document.get("neighborhoods", default_neighborhoods)
    neighborhoods = parse_neighborhoods(raw_neighborhoods, size_profiles=sizes)
    raw_local = document.get("local_descent_neighborhoods", raw_neighborhoods)
    local = parse_neighborhoods(raw_local, size_profiles=sizes)
    raw_shake = document.get("shake_neighborhoods", DEFAULT_VNS_SHAKE)
    shake = parse_neighborhoods(raw_shake, size_profiles=sizes) if algorithm == "vns" else ()
    reconstruction_raw = document.get("reconstruction", {})
    if not isinstance(reconstruction_raw, Mapping):
        raise ValueError("reconstruction must be a mapping")
    reconstruction_defaults = {
        "engine": "cp_sat", "time_limit_seconds": 2.0, "seed": document.get("seed", 0),
        "workers": 1, "max_fairness_refinements": 5,
    }
    reconstruction_defaults.update(dict(reconstruction_raw))
    reconstruction = ReconstructionConfig(**reconstruction_defaults)
    coverage_raw = document.get("coverage", {})
    if not isinstance(coverage_raw, Mapping):
        raise ValueError("coverage must be a mapping")
    coverage = CoverageConfig(**dict(coverage_raw))
    alns_raw = document.get("alns", {})
    if not isinstance(alns_raw, Mapping):
        raise ValueError("alns must be a mapping")
    alns_values = dict(alns_raw)
    contextual_raw = alns_values.pop("contextual", {})
    if not isinstance(contextual_raw, Mapping):
        raise ValueError("alns.contextual must be a mapping")
    contextual_values = dict(contextual_raw)
    if "lambda" in contextual_values:
        if "regularization" in contextual_values:
            raise ValueError("use only alns.contextual.lambda, not regularization as well")
        contextual_values["regularization"] = contextual_values.pop("lambda")
    alns = ALNSConfig(
        **alns_values,
        contextual=ContextualLinUCBConfig(**contextual_values),
    )
    return StructureSearchConfig(
        algorithm=algorithm,
        profile_name=document.get("profile_name"),
        seed=document.get("seed", 0),
        evaluation_limit=document.get("evaluation_limit", 400),
        time_limit_seconds=document.get("time_limit_seconds"),
        max_iterations=document.get("max_iterations", 10_000),
        critical_feasible=document.get("critical_feasible", True),
        action_catalogue=document.get("action_catalogue"),
        local_descent_max_attempts=document.get("local_descent_max_attempts", 30),
        size_profiles=sizes,
        neighborhoods=neighborhoods,
        shake_neighborhoods=shake,
        local_descent_neighborhoods=local,
        coverage=coverage,
        alns=alns,
        reconstruction=reconstruction,
    )


class _SearchState:
    def __init__(self, inst: NurseRosteringInstance, config: StructureSearchConfig):
        self.inst = inst
        self.config = config
        self.rng = random.Random(config.seed)
        self.started = time.perf_counter()
        self.evaluations = 0
        self.attempts = 0
        self.reconstruction_calls = 0
        self.reconstruction_failures = 0
        self.solver_seconds = 0.0
        self.model_build_seconds = 0.0
        self.events: list[dict[str, Any]] = []
        self.best_history: list[dict[str, Any]] = []
        self.termination_reason = "not_started"

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def remaining_seconds(self) -> float | None:
        if self.config.time_limit_seconds is None:
            return None
        return max(0.0, self.config.time_limit_seconds - self.elapsed())

    def can_evaluate(self, amount: int = 1) -> bool:
        if self.config.evaluation_limit is not None \
                and self.evaluations + amount > self.config.evaluation_limit:
            return False
        remaining = self.remaining_seconds()
        return remaining is None or remaining > 0

    def stop_reason(self) -> str | None:
        if self.attempts >= self.config.max_iterations:
            return "max_iterations"
        if self.config.evaluation_limit is not None \
                and self.evaluations >= self.config.evaluation_limit:
            return "evaluation_limit"
        if self.remaining_seconds() == 0:
            return "time_limit"
        return None

    def evaluate(self, schedule: ScheduleInput) -> tuple[int, dict[str, Any]]:
        if not self.can_evaluate():
            raise RuntimeError("canonical evaluation budget exhausted")
        self.evaluations += 1
        total, breakdown = evaluate(schedule, self.inst, True)
        return int(total), breakdown

    def reconstruction_reservation(self, engine: str) -> int:
        # CP-SAT scores the incumbent and returned candidate. MILP additionally
        # scores at most one incumbent per configured fairness refinement.
        return 2 if engine == "cp_sat" else self.config.reconstruction.max_fairness_refinements + 3

    def record_best(self, total: int, breakdown: Mapping[str, Any],
                    neighborhood: str) -> None:
        if self.best_history and total >= int(self.best_history[-1]["total_penalty"]):
            return
        self.best_history.append({
            "evaluation_count": self.evaluations,
            "elapsed_seconds": self.elapsed(),
            "total_penalty": total,
            "neighborhood": neighborhood,
            "criterion_penalties": criterion_penalties(breakdown),
        })


def _tier_values(breakdown: Mapping[str, Any] | None) -> dict[str, int] | None:
    if breakdown is None:
        return None
    return {tier: int(breakdown["_tiers"][tier]) for tier in TIER_CRITERIA}


def _changed(left: Sequence[Sequence[str]], right: Sequence[Sequence[str]] | None) -> int | None:
    if right is None:
        return None
    return sum(a != b for old, new in zip(left, right) for a, b in zip(old, new))


@dataclass(frozen=True)
class _CoverageAction:
    role: str
    spec: NeighborhoodSpec
    index: int


def _coverage_actions(config: StructureSearchConfig) -> list[_CoverageAction]:
    if config.algorithm == "vns":
        return [
            *[_CoverageAction("shake", spec, index)
              for index, spec in enumerate(config.shake_neighborhoods)],
            *[_CoverageAction("local_descent", spec, index)
              for index, spec in enumerate(config.local_descent_neighborhoods)],
        ]
    role = {
        "vnd": "descent",
        "fix_and_optimize": "fix_and_optimize",
        "local_branching": "local_branching",
        "alns": "alns_candidate_generator",
        "alns_uniform": "alns_candidate_generator",
        "alns_contextual_linucb": "alns_candidate_generator",
        "alns_contextual_greedy": "alns_candidate_generator",
    }[config.algorithm]
    return [_CoverageAction(role, spec, index) for index, spec in enumerate(config.neighborhoods)]


def _coverage_identity(config: StructureSearchConfig, action: _CoverageAction,
                       *, retry_index: int = 0) -> str:
    spec = action.spec
    engine = spec.engine or (
        config.reconstruction.engine if spec.name in {
            "targeted_reconstruct", "random_reconstruct", "fix_and_optimize", "local_branching"
        } else "direct"
    )
    family = str(spec.parameters.get("family", spec.name))
    target_default = (
        "explicit:" + ",".join(spec.target_criteria) if spec.target_criteria else
        ("auto" if spec.targeted else "random")
    )
    target = str(spec.parameters.get("target_policy", target_default))
    radius = spec.parameters.get("radius")
    tier = "normal" if retry_index == 0 else f"retry_{retry_index}"
    parts = [
        action.role, spec.identifier, f"size={spec.size}", f"engine={engine}",
        f"work_off={spec.work_off}", f"family={family}", f"target={target}",
    ]
    if radius is not None:
        parts.append(f"k={radius}")
    if spec.name == "local_branching":
        parts.append(f"effort={tier}")
    return " | ".join(parts)


def _coverage_minimum(config: StructureSearchConfig, action: _CoverageAction) -> int:
    identity = _coverage_identity(config, action)
    configured = config.coverage.per_action_minimums
    if identity in configured:
        return int(configured[identity])
    if action.spec.identifier in configured:
        return int(configured[action.spec.identifier])
    if action.spec.name == "local_branching":
        return config.coverage.minimum_local_branching_attempts
    if action.spec.name in {
        "targeted_reconstruct", "random_reconstruct", "fix_and_optimize"
    }:
        return config.coverage.minimum_reconstruction_attempts
    return config.coverage.minimum_cheap_attempts


def _coverage_action_applicable(action: _CoverageAction,
                                breakdown: Mapping[str, Any]) -> bool:
    """Return criterion applicability without consuming proposal RNG state."""
    return _spec_applicable(action.spec, breakdown)


def _spec_applicable(spec: NeighborhoodSpec, breakdown: Mapping[str, Any]) -> bool:
    """Return semantic applicability without generating a neighborhood plan."""
    if not spec.targeted:
        return True
    criteria = spec.target_criteria or tuple(
        criterion for tier in TIER_CRITERIA.values() for criterion in tier
    )
    return any(int(breakdown.get(criterion, 0)) > 0 for criterion in criteria)


def coverage_preflight(config: StructureSearchConfig) -> dict[str, Any]:
    """Return the conservative resource plan shown before exploratory runs."""
    actions = []
    required_attempts = 0
    approximate_calls = 1  # canonical score of the supplied start
    nominal_solver_seconds = 0.0
    conditional_retry_calls = 0
    conditional_retry_solver_seconds = 0.0
    for action in _coverage_actions(config):
        required = _coverage_minimum(config, action)
        spec = action.spec
        engine = spec.engine or config.reconstruction.engine
        reconstruction = spec.name in {
            "targeted_reconstruct", "random_reconstruct", "fix_and_optimize", "local_branching"
        }
        per_attempt_calls = (
            1 if not reconstruction else
            (2 if engine == "cp_sat" else config.reconstruction.max_fairness_refinements + 3)
        )
        limits = spec.parameters.get("solver_time_limits")
        solver_limit = float(
            limits[0] if limits else spec.parameters.get(
                "time_limit_seconds", config.reconstruction.time_limit_seconds,
            )
        ) if reconstruction else 0.0
        retry_limit = (
            float(limits[1]) if reconstruction and spec.name == "local_branching"
            and limits and len(limits) > 1 and spec.trials > 1 else None
        )
        target_default = (
            "explicit:" + ",".join(spec.target_criteria) if spec.target_criteria else
            ("auto" if spec.targeted else "random")
        )
        identity = _coverage_identity(config, action)
        actions.append({
            "action_identity": identity,
            "role": action.role,
            "operator": spec.name,
            "size": spec.size,
            "engine": engine if reconstruction else "direct",
            "work_off_policy": spec.work_off,
            "family": str(spec.parameters.get("family", spec.name)),
            "target_policy": str(spec.parameters.get("target_policy", target_default)),
            "radius": spec.parameters.get("radius"),
            "retry_tier": "normal",
            "configured_region": asdict(config.size_profiles[spec.size]),
            "configured_minimum_attempts": required,
            "approximate_canonical_calls_per_attempt": per_attempt_calls,
            "nominal_solver_limit_seconds": solver_limit,
            "conditional_retry_solver_limit_seconds": retry_limit,
        })
        required_attempts += required
        approximate_calls += required * per_attempt_calls
        nominal_solver_seconds += required * solver_limit
        if retry_limit is not None:
            conditional_retry_calls += required * per_attempt_calls
            conditional_retry_solver_seconds += required * retry_limit
    evaluation_sufficient = (
        config.evaluation_limit is None or config.evaluation_limit >= approximate_calls
    )
    wall_sufficient = (
        config.time_limit_seconds is None
        or config.time_limit_seconds >= nominal_solver_seconds
    )
    all_retries_wall_sufficient = (
        config.time_limit_seconds is None
        or config.time_limit_seconds >= nominal_solver_seconds + conditional_retry_solver_seconds
    )
    warnings = []
    if not evaluation_sufficient:
        warnings.append(
            "configured evaluation budget is below the conservative minimum coverage estimate"
        )
    if not wall_sufficient:
        warnings.append(
            "configured wall-clock budget is below the nominal solver allowances before model-build cost"
        )
    if wall_sufficient and not all_retries_wall_sufficient:
        warnings.append(
            "all conditional retries could exceed the wall-clock budget; retry starvation will be reported"
        )
    return {
        "mode": config.coverage.mode,
        "exploratory_not_main_400_evaluation_benchmark": config.coverage.mode != "off",
        "configured_action_identities": len(actions),
        "minimum_action_attempts": required_attempts,
        "approximate_minimum_canonical_calls": approximate_calls,
        "nominal_solver_effort_seconds": nominal_solver_seconds,
        "conditional_retry_canonical_calls": conditional_retry_calls,
        "conditional_retry_solver_effort_seconds": conditional_retry_solver_seconds,
        "maximum_estimated_canonical_calls_with_all_retries": (
            approximate_calls + conditional_retry_calls
        ),
        "configured_evaluation_limit": config.evaluation_limit,
        "configured_wall_clock_limit_seconds": config.time_limit_seconds,
        "evaluation_budget_sufficient_for_conservative_plan": evaluation_sufficient,
        "wall_clock_sufficient_for_nominal_solver_plan": wall_sufficient,
        "wall_clock_sufficient_for_all_conditional_retries": all_retries_wall_sufficient,
        "warnings": warnings,
        "warning": "; ".join(warnings) if warnings else None,
        "actions": actions,
    }


def _accepted_canonical_improvement(event: Mapping[str, Any]) -> bool:
    """Recognize an accepted strict improvement independently of controller labels."""
    return (
        bool(event.get("accepted"))
        and event.get("candidate_critical_feasible") is not False
        and event.get("before_total_penalty") is not None
        and event.get("after_total_penalty") is not None
        and int(event["after_total_penalty"]) < int(event["before_total_penalty"])
    )


def _event_diagnostics(events: Sequence[Mapping[str, Any]]) -> tuple[
        dict[str, dict[str, Any]], list[dict[str, Any]]
]:
    """Build compact summaries without duplicating the complete JSONL event records."""
    statistics: dict[str, dict[str, Any]] = {}
    accepted_moves: list[dict[str, Any]] = []
    for event in events:
        operator = event.get("operator")
        if operator is None:
            continue
        name = str(event.get("neighborhood", operator))
        row = statistics.setdefault(name, {
            "operator": str(operator), "attempts": 0, "candidates": 0,
            "strict_improvements": 0, "temporary_shakes": 0,
            "critical_infeasible_candidates": 0, "no_effect_moves": 0,
            "non_improving_candidates": 0, "reconstruction_failures": 0,
            "canonical_evaluator_calls": 0, "reconstruction_calls": 0,
            "reconstruction_calls_by_engine": {}, "accepted_moves": 0,
            "accepted_assignments_changed": 0, "direct_canonical_improvement": 0,
            "solver_runtime_seconds": 0.0, "model_build_seconds": 0.0,
            "reasons": {},
        })
        row["attempts"] += 1
        row["canonical_evaluator_calls"] += int(event.get("canonical_evaluator_calls", 0))
        if event.get("after_total_penalty") is not None:
            row["candidates"] += 1
        reconstruction = event.get("reconstruction") or {}
        if reconstruction:
            row["reconstruction_calls"] += 1
            engine = str(reconstruction.get("engine", "unknown"))
            row["reconstruction_calls_by_engine"][engine] = int(
                row["reconstruction_calls_by_engine"].get(engine, 0)
            ) + 1
            row["solver_runtime_seconds"] += float(
                reconstruction.get("solver_runtime_seconds", 0.0) or 0.0
            )
            row["model_build_seconds"] += float(
                reconstruction.get("model_build_seconds", 0.0) or 0.0
            )
        reason = str(event.get("reason", "unspecified"))
        row["reasons"][reason] = int(row["reasons"].get(reason, 0)) + 1
        if _accepted_canonical_improvement(event):
            row["strict_improvements"] += 1
        elif reason == "temporary_shake_state":
            row["temporary_shakes"] += 1
        elif reason in {"candidate_critical_infeasible", "critical_unsafe"}:
            row["critical_infeasible_candidates"] += 1
        elif reason == "canonical_not_improved":
            row["non_improving_candidates"] += 1
        elif reason == "reconstruction_failed":
            row["reconstruction_failures"] += 1
        if event.get("after_total_penalty") is not None \
                and int(event.get("assignments_changed") or 0) == 0:
            row["no_effect_moves"] += 1
        if event.get("after_total_penalty") is None and reason not in {
            "evaluation_budget_exhausted", "insufficient_evaluation_budget_for_reconstruction",
            "reconstruction_failed",
        }:
            row["no_effect_moves"] += 1

        if not event.get("accepted"):
            continue
        row["accepted_moves"] += 1
        row["accepted_assignments_changed"] += int(event.get("assignments_changed") or 0)
        if event.get("after_total_penalty") is not None:
            row["direct_canonical_improvement"] += max(
                0,
                int(event["before_total_penalty"]) - int(event["after_total_penalty"]),
            )
        before_tiers = event.get("before_tiers") or {}
        after_tiers = event.get("after_tiers") or {}
        accepted_moves.append({
            "iteration": int(event.get("iteration", 0)),
            "phase": str(event.get("phase", "unknown")),
            "operator": str(operator),
            "neighborhood": name,
            "size": event.get("size"),
            "targeted_criterion": event.get("targeted_criterion"),
            "neighborhood_family": event.get("neighborhood_family"),
            "selection_rationale": event.get("selection_rationale"),
            "local_branching_radius": event.get("local_branching_radius"),
            "selected_nurses": list(event.get("selected_nurses") or []),
            "day_min": event.get("day_min"),
            "day_max": event.get("day_max"),
            "region_cells": event.get("region_cells"),
            "allows_work_off_change": event.get("allows_work_off_change"),
            "engine": reconstruction.get("engine", event.get("engine")),
            "solver_status": reconstruction.get("solver_status"),
            "assignments_changed": event.get("assignments_changed"),
            "before_total_penalty": event.get("before_total_penalty"),
            "after_total_penalty": event.get("after_total_penalty"),
            "total_delta": (
                None if event.get("after_total_penalty") is None else
                int(event["after_total_penalty"]) - int(event["before_total_penalty"])
            ),
            "tier_delta": {
                tier: int(after_tiers.get(tier, 0)) - int(before_tiers.get(tier, 0))
                for tier in TIER_CRITERIA
            },
            "criterion_delta": {
                str(key): int(value)
                for key, value in (event.get("criterion_delta") or {}).items()
                if int(value) != 0
            },
            "reason": reason,
        })
    for row in statistics.values():
        calls = int(row["canonical_evaluator_calls"])
        accepted = int(row["accepted_moves"])
        improvement = int(row["direct_canonical_improvement"])
        row["improvement_per_canonical_call"] = (
            None if calls == 0 else improvement / calls
        )
        row["improvement_per_accepted_move"] = (
            None if accepted == 0 else improvement / accepted
        )
        row["improvement_per_solver_second"] = (
            None if not row["solver_runtime_seconds"] else
            improvement / row["solver_runtime_seconds"]
        )
        attempts = int(row["attempts"])
        for source, target in (
            ("critical_infeasible_candidates", "critical_infeasible_rate"),
            ("no_effect_moves", "no_effect_rate"),
            ("non_improving_candidates", "non_improving_rate"),
            ("strict_improvements", "improving_rate"),
        ):
            row[target] = None if attempts == 0 else row[source] / attempts
    return statistics, accepted_moves


def _attempt(state: _SearchState, algorithm: str, phase: str,
             incumbent: list[list[str]], incumbent_total: int,
             incumbent_breakdown: dict[str, Any], spec: NeighborhoodSpec,
             neighborhood_index: int, trial: int) -> tuple[
                 list[list[str]] | None, int | None, dict[str, Any] | None, dict[str, Any]
             ]:
    state.attempts += 1
    event_started = time.perf_counter()
    plan = plan_neighborhood(
        state.inst, incumbent, incumbent_breakdown, spec,
        state.config.size_profiles, state.rng, proposal_index=trial,
    )
    event: dict[str, Any] = {
        "algorithm": algorithm,
        "phase": phase,
        "iteration": state.attempts,
        "neighborhood_index": neighborhood_index,
        "trial": trial,
        "neighborhood": spec.identifier,
        **plan.compact_summary(),
        "critical_feasible": state.config.critical_feasible,
        "before_total_penalty": incumbent_total,
        "before_tiers": _tier_values(incumbent_breakdown),
        "before_criterion_penalties": criterion_penalties(incumbent_breakdown),
        "canonical_evaluator_calls": 0,
        "accepted": False,
    }
    candidate: list[list[str]] | None = None
    candidate_total: int | None = None
    candidate_breakdown: dict[str, Any] | None = None

    if plan.schedule is not None:
        if not state.can_evaluate():
            event["reason"] = "evaluation_budget_exhausted"
        else:
            before_calls = state.evaluations
            candidate = validate_schedule(plan.schedule, state.inst)
            candidate_total, candidate_breakdown = state.evaluate(candidate)
            event["canonical_evaluator_calls"] = state.evaluations - before_calls
    elif plan.kind == "reconstruction" and not plan.cells \
            and plan.details.get("reason"):
        event["reason"] = plan.details["reason"]
    elif plan.kind == "reconstruction":
        engine = plan.engine or state.config.reconstruction.engine
        reserve = state.reconstruction_reservation(engine)
        if not state.can_evaluate(reserve):
            event["reason"] = "insufficient_evaluation_budget_for_reconstruction"
        else:
            remaining = state.remaining_seconds()
            limits = spec.parameters.get("solver_time_limits")
            effort_index = (
                min(trial, len(limits) - 1)
                if spec.name == "local_branching" and limits is not None else 0
            )
            requested_limit = (
                float(limits[effort_index]) if limits is not None else
                float(spec.parameters.get(
                    "time_limit_seconds", state.config.reconstruction.time_limit_seconds,
                ))
            )
            call_limit = requested_limit
            if remaining is not None:
                call_limit = min(call_limit, max(0.01, remaining))
            event.update(
                configured_solver_time_limit_seconds=requested_limit,
                effective_solver_time_limit_seconds=call_limit,
                solver_time_limit_clipped=call_limit < requested_limit,
                retry_index=effort_index,
                retry_policy=str(spec.parameters.get("retry_if", "never")),
            )
            if trial:
                event["retry_trigger"] = (
                    "no_feasible_incumbent_at_previous_limit"
                    if spec.parameters.get("retry_if") == "no_feasible" else
                    "no_canonical_improvement_at_previous_limit"
                )
            call_config = replace(
                state.config.reconstruction, engine=engine,
                time_limit_seconds=call_limit,
                seed=(state.config.seed + state.reconstruction_calls) % (2**31),
            )
            event["solver_seed"] = call_config.seed
            if not plan.allows_work_off_change:
                all_locks = WorkOffView.from_roster(incumbent, state.inst).locks(state.inst)
                locks = {cell: all_locks[cell] for cell in plan.cells}
            else:
                locks = {}
            request = ReconstructionRequest(
                incumbent=incumbent, modifiable=plan.cells, work_off=locks,
                critical_feasible=state.config.critical_feasible,
                max_changes=plan.max_changes,
            )
            state.reconstruction_calls += 1
            result: ReconstructionResult = reconstruct(state.inst, request, call_config)
            consumed = int(result.diagnostics.get("evaluation_count", 0))
            state.evaluations += consumed
            event["canonical_evaluator_calls"] = consumed
            event["reconstruction"] = {
                "engine": engine,
                "time_limit_seconds": call_limit,
                "solver_status": result.diagnostics.get("solver_status"),
                "solver_runtime_seconds": result.diagnostics.get("solver_phase_seconds", 0.0),
                "model_build_seconds": result.diagnostics.get("build_seconds", 0.0),
                "internal_model_objective": result.diagnostics.get("internal_model_objective"),
                "internal_model_best_bound": result.diagnostics.get("internal_model_best_bound"),
                "optimality_gap": result.diagnostics.get("optimality_gap"),
                "optimality_proven": result.diagnostics.get("optimality_proven"),
                "internal_bound_scope": result.diagnostics.get("internal_model_bound_scope"),
                "canonical_proof_scope": result.diagnostics.get("canonical_proof_scope", "none"),
                "canonical_returned_penalty": result.total_penalty,
                "objective_matches_canonical": result.diagnostics.get(
                    "internal_model_objective_matches_canonical_returned"
                ),
                "failure_reason": None if result.success else result.diagnostics.get("solver_message"),
            }
            state.solver_seconds += float(result.diagnostics.get("solver_phase_seconds", 0.0))
            state.model_build_seconds += float(result.diagnostics.get("build_seconds", 0.0))
            if result.success:
                candidate = result.schedule
                candidate_total = result.total_penalty
                candidate_breakdown = result.breakdown
            else:
                state.reconstruction_failures += 1
                event["reason"] = "reconstruction_failed"
                status = str(result.diagnostics.get("solver_status", "unknown")).lower()
                event["failure_interpretation"] = (
                    "subproblem_proven_infeasible" if status == "infeasible" else
                    "no_feasible_incumbent_within_configured_solver_limit"
                )
    else:
        event["reason"] = plan.details.get("reason", "no_effective_move")

    if candidate is not None and candidate_breakdown is not None:
        safe = candidate_breakdown["_tiers"]["critical"] == 0
        event.update(
            after_total_penalty=candidate_total,
            after_tiers=_tier_values(candidate_breakdown),
            after_criterion_penalties=criterion_penalties(candidate_breakdown),
            criterion_delta={
                key: int(candidate_breakdown[key]) - int(incumbent_breakdown[key])
                for key in criterion_penalties(incumbent_breakdown)
            },
            assignments_changed=_changed(incumbent, candidate),
            candidate_critical_feasible=safe,
        )
        if state.config.critical_feasible and not safe:
            event["reason"] = "candidate_critical_infeasible"
            candidate = None
            candidate_total = None
            candidate_breakdown = None
    event["attempt_wall_seconds"] = time.perf_counter() - event_started
    event["cumulative_evaluator_calls"] = state.evaluations
    if state.remaining_seconds() == 0:
        # A solver call may return after the time budget. A schedule obtained
        # after the deadline is not used (independent check, section 21.2.8).
        event["deadline_overrun"] = True
        event["reason"] = "deadline_overrun"
        return None, None, None, event
    return candidate, candidate_total, candidate_breakdown, event


def _vnd_descent(state: _SearchState, algorithm: str, phase: str,
                 schedule: list[list[str]], total: int, breakdown: dict[str, Any],
                 neighborhoods: Sequence[NeighborhoodSpec], *,
                 max_attempts: int | None = None) -> tuple[list[list[str]], int, dict[str, Any], str]:
    current, current_total, current_breakdown = schedule, total, breakdown
    neighborhood_index = 0
    local_attempts = 0
    while neighborhood_index < len(neighborhoods):
        stop = state.stop_reason()
        if stop is not None or (max_attempts is not None and local_attempts >= max_attempts):
            return current, current_total, current_breakdown, stop or "local_descent_attempt_limit"
        spec = neighborhoods[neighborhood_index]
        improved = False
        for trial in range(spec.trials):
            stop = state.stop_reason()
            if stop is not None or (max_attempts is not None and local_attempts >= max_attempts):
                return current, current_total, current_breakdown, stop or "local_descent_attempt_limit"
            candidate, candidate_total, candidate_breakdown, event = _attempt(
                state, algorithm, phase, current, current_total, current_breakdown,
                spec, neighborhood_index, trial,
            )
            local_attempts += 1
            if candidate is not None and candidate_total < current_total:
                event.update(accepted=True, reason="strict_canonical_improvement")
                current, current_total, current_breakdown = (
                    candidate, candidate_total, candidate_breakdown
                )
                state.record_best(current_total, current_breakdown, spec.identifier)
                improved = True
            elif candidate is not None:
                event["reason"] = "canonical_not_improved"
            event["best_so_far_penalty"] = current_total
            state.events.append(event)
            if event.get("reason") == "insufficient_evaluation_budget_for_reconstruction":
                return current, current_total, current_breakdown, event["reason"]
            if improved:
                neighborhood_index = 0
                break
            if spec.name == "local_branching" and trial + 1 < spec.trials:
                retry_if = str(spec.parameters.get("retry_if", "never"))
                if retry_if == "never":
                    break
                if retry_if == "no_feasible" and event.get("after_total_penalty") is not None:
                    break
                if event.get("reason") in {
                    "evaluation_budget_exhausted",
                    "insufficient_evaluation_budget_for_reconstruction",
                }:
                    break
        if not improved:
            neighborhood_index += 1
    return current, current_total, current_breakdown, "sampled_local_search_exhausted"


def _coverage_stage(state: _SearchState, algorithm: str,
                    schedule: list[list[str]], total: int,
                    breakdown: dict[str, Any]) -> tuple[
                        list[list[str]], int, dict[str, Any], str
                    ]:
    """Interleave configured actions until each has its minimum observable exposure."""
    frozen = state.config.coverage.mode == "frozen_start_operator_audit"
    original = [list(row) for row in schedule]
    original_total, original_breakdown = total, breakdown
    current, current_total, current_breakdown = schedule, total, breakdown
    actions = _coverage_actions(state.config)
    counts = {_coverage_identity(state.config, action): 0 for action in actions}
    proposal_indices = {identity: 0 for identity in counts}
    inactive_at_penalty: dict[str, int] = {}

    while True:
        pending = [
            action for action in actions
            if counts[_coverage_identity(state.config, action)] < _coverage_minimum(state.config, action)
            and inactive_at_penalty.get(_coverage_identity(state.config, action)) != current_total
        ]
        if not pending:
            return current, current_total, current_breakdown, "operator_coverage_complete"
        made_progress = False
        for action in pending:
            stop = state.stop_reason()
            if stop is not None:
                return current, current_total, current_breakdown, stop
            identity = _coverage_identity(state.config, action)
            source = original if frozen else current
            source_total = original_total if frozen else current_total
            source_breakdown = original_breakdown if frozen else current_breakdown
            proposal = proposal_indices[identity]
            proposal_indices[identity] += 1
            try:
                attempt_trial = 0 if action.spec.name == "local_branching" else proposal
                candidate, candidate_total, candidate_breakdown, event = _attempt(
                    state, algorithm, "coverage", source, source_total, source_breakdown,
                    action.spec, action.index, attempt_trial,
                )
            except Exception as exc:  # preserve the remaining action audit on Python-level failures
                event = {
                    "algorithm": algorithm, "phase": "coverage", "iteration": state.attempts,
                    "neighborhood_index": action.index, "trial": proposal,
                    "neighborhood": action.spec.identifier, "operator": action.spec.name,
                    "canonical_evaluator_calls": 0, "before_total_penalty": source_total,
                    "before_tiers": _tier_values(source_breakdown), "accepted": False,
                    "reason": "runtime_error", "runtime_error": f"{type(exc).__name__}: {exc}",
                    "attempt_wall_seconds": 0.0, "cumulative_evaluator_calls": state.evaluations,
                }
                candidate = candidate_total = candidate_breakdown = None
            event.update(
                coverage_stage="coverage",
                coverage_role=action.role,
                configured_action_identity=identity,
                action_identity=_coverage_identity(
                    state.config, action, retry_index=int(event.get("retry_index", 0)),
                ),
                configured_minimum_attempts=_coverage_minimum(state.config, action),
                frozen_start_audit=frozen,
            )
            reason = str(event.get("reason", ""))
            applicable = reason != "target_criterion_not_active"
            event["action_applicable"] = applicable
            executed = applicable and reason not in {
                "evaluation_budget_exhausted", "insufficient_evaluation_budget_for_reconstruction",
            }
            if executed:
                counts[identity] += 1
                made_progress = True
            else:
                event["coverage_exposure_counted"] = False
                if not applicable:
                    inactive_at_penalty[identity] = current_total
            event.setdefault("coverage_exposure_counted", executed)
            if candidate is not None and candidate_total is not None and candidate_total < source_total:
                if frozen:
                    event.update(accepted=False, reason="frozen_audit_improving_candidate")
                else:
                    event.update(accepted=True, reason="strict_canonical_improvement")
                    current, current_total, current_breakdown = (
                        candidate, candidate_total, candidate_breakdown
                    )
                    state.record_best(current_total, current_breakdown, identity)
            elif candidate is not None:
                event["reason"] = "canonical_not_improved"
            event["best_so_far_penalty"] = current_total
            state.events.append(event)

            # A Local Branching retry is conditional evidence and has its own action identity.
            if action.spec.name == "local_branching" and action.spec.trials > 1:
                retry_if = str(action.spec.parameters.get("retry_if", "never"))
                should_retry = (
                    retry_if == "no_feasible" and event.get("after_total_penalty") is None
                ) or (
                    retry_if == "no_improvement" and not event.get("accepted")
                )
                if should_retry and state.stop_reason() is None:
                    retry_source = original if frozen else current
                    retry_total = original_total if frozen else current_total
                    retry_breakdown = original_breakdown if frozen else current_breakdown
                    try:
                        candidate, candidate_total, candidate_breakdown, retry_event = _attempt(
                            state, algorithm, "coverage", retry_source, retry_total,
                            retry_breakdown, action.spec, action.index, 1,
                        )
                    except Exception as exc:
                        retry_event = {
                            "algorithm": algorithm, "phase": "coverage",
                            "iteration": state.attempts, "neighborhood_index": action.index,
                            "trial": 1, "neighborhood": action.spec.identifier,
                            "operator": action.spec.name, "canonical_evaluator_calls": 0,
                            "before_total_penalty": retry_total,
                            "before_tiers": _tier_values(retry_breakdown), "accepted": False,
                            "reason": "runtime_error",
                            "runtime_error": f"{type(exc).__name__}: {exc}",
                            "attempt_wall_seconds": 0.0,
                            "cumulative_evaluator_calls": state.evaluations,
                            "retry_index": 1,
                        }
                        candidate = candidate_total = candidate_breakdown = None
                    retry_event.update(
                        coverage_stage="coverage", coverage_role=action.role,
                        configured_action_identity=identity,
                        action_identity=_coverage_identity(state.config, action, retry_index=1),
                        configured_minimum_attempts=0, frozen_start_audit=frozen,
                        coverage_exposure_counted=True,
                        action_applicable=True,
                    )
                    if candidate is not None and candidate_total is not None and candidate_total < retry_total:
                        if frozen:
                            retry_event.update(accepted=False, reason="frozen_audit_improving_candidate")
                        else:
                            retry_event.update(accepted=True, reason="strict_canonical_improvement")
                            current, current_total, current_breakdown = (
                                candidate, candidate_total, candidate_breakdown
                            )
                            state.record_best(current_total, current_breakdown, retry_event["action_identity"])
                    elif candidate is not None:
                        retry_event["reason"] = "canonical_not_improved"
                    retry_event["best_so_far_penalty"] = current_total
                    state.events.append(retry_event)
        if not made_progress:
            return (
                current, current_total, current_breakdown,
                state.stop_reason() or "operator_coverage_complete",
            )


def run_vnd(inst: NurseRosteringInstance, incumbent: ScheduleInput,
            config: StructureSearchConfig) -> StructureSearchResult:
    if config.algorithm != "vnd":
        raise ValueError("run_vnd requires algorithm='vnd'")
    state = _SearchState(inst, config)
    rows = validate_schedule(incumbent, inst)
    starting_total, starting_breakdown = state.evaluate(rows)
    if config.critical_feasible and starting_breakdown["_tiers"]["critical"] != 0:
        raise ValueError("Critical-feasible VND requires a Critical=0 starting roster")
    state.record_best(starting_total, starting_breakdown, "initial_incumbent")
    if config.coverage.mode != "off":
        rows, covered_total, covered_breakdown, coverage_reason = _coverage_stage(
            state, "VND", rows, starting_total, starting_breakdown,
        )
        if config.coverage.mode == "frozen_start_operator_audit" \
                or not config.coverage.exploitation_after_coverage \
                or coverage_reason != "operator_coverage_complete":
            state.termination_reason = (
                "frozen_start_operator_audit_complete"
                if config.coverage.mode == "frozen_start_operator_audit"
                and coverage_reason == "operator_coverage_complete" else coverage_reason
            )
            return _result(
                state, rows, covered_total, covered_breakdown, starting_total, starting_breakdown,
            )
        starting_search_total, starting_search_breakdown = covered_total, covered_breakdown
    else:
        starting_search_total, starting_search_breakdown = starting_total, starting_breakdown
    best, best_total, best_breakdown, reason = _vnd_descent(
        state, "VND", "descent" if config.coverage.mode == "off" else "exploitation",
        rows, starting_search_total, starting_search_breakdown,
        config.neighborhoods,
    )
    state.termination_reason = reason
    return _result(state, best, best_total, best_breakdown, starting_total, starting_breakdown)


def run_vns(inst: NurseRosteringInstance, incumbent: ScheduleInput,
            config: StructureSearchConfig) -> StructureSearchResult:
    if config.algorithm != "vns":
        raise ValueError("run_vns requires algorithm='vns'")
    state = _SearchState(inst, config)
    best = validate_schedule(incumbent, inst)
    best_total, best_breakdown = state.evaluate(best)
    if config.critical_feasible and best_breakdown["_tiers"]["critical"] != 0:
        raise ValueError("Critical-feasible VNS requires a Critical=0 starting roster")
    starting_total, starting_breakdown = best_total, best_breakdown
    state.record_best(best_total, best_breakdown, "initial_incumbent")
    if config.coverage.mode != "off":
        best, best_total, best_breakdown, coverage_reason = _coverage_stage(
            state, "VNS", best, best_total, best_breakdown,
        )
        if config.coverage.mode == "frozen_start_operator_audit" \
                or not config.coverage.exploitation_after_coverage \
                or coverage_reason != "operator_coverage_complete":
            state.termination_reason = (
                "frozen_start_operator_audit_complete"
                if config.coverage.mode == "frozen_start_operator_audit"
                and coverage_reason == "operator_coverage_complete" else coverage_reason
            )
            return _result(
                state, best, best_total, best_breakdown, starting_total, starting_breakdown,
            )
    neighborhood_index = 0
    reason = "max_iterations"
    while neighborhood_index < len(config.shake_neighborhoods):
        stop = state.stop_reason()
        if stop is not None:
            reason = stop
            break
        spec = config.shake_neighborhoods[neighborhood_index]
        improved = False
        for shake_trial in range(spec.trials):
            stop = state.stop_reason()
            if stop is not None:
                reason = stop
                break
            shaken, shaken_total, shaken_breakdown, event = _attempt(
                state, "VNS", "shake", best, best_total, best_breakdown,
                spec, neighborhood_index, shake_trial,
            )
            if shaken is None:
                event.setdefault("reason", "shake_failed")
                event["best_so_far_penalty"] = best_total
                state.events.append(event)
                continue
            event.update(accepted=True, reason="temporary_shake_state")
            event["best_so_far_penalty"] = best_total
            state.events.append(event)
            local, local_total, local_breakdown, local_reason = _vnd_descent(
                state, "VNS", "local_descent", shaken, shaken_total, shaken_breakdown,
                config.local_descent_neighborhoods,
                max_attempts=config.local_descent_max_attempts,
            )
            update_event = {
                "algorithm": "VNS", "phase": "incumbent_update",
                "iteration": state.attempts, "neighborhood_index": neighborhood_index,
                "trial": shake_trial, "neighborhood": spec.identifier,
                "canonical_evaluator_calls": 0,
                "before_total_penalty": best_total, "after_total_penalty": local_total,
                "before_tiers": _tier_values(best_breakdown),
                "after_tiers": _tier_values(local_breakdown),
                "accepted": local_total < best_total,
                "reason": "new_global_best" if local_total < best_total else "global_best_retained",
                "local_descent_termination": local_reason,
                "temporary_state_was_worse": shaken_total > best_total,
                "cumulative_evaluator_calls": state.evaluations,
                "best_so_far_penalty": min(best_total, local_total),
            }
            state.events.append(update_event)
            if local_total < best_total:
                best, best_total, best_breakdown = local, local_total, local_breakdown
                state.record_best(best_total, best_breakdown, f"vns:{spec.identifier}")
                neighborhood_index = 0
                improved = True
                break
        if stop is not None:
            break
        if not improved:
            neighborhood_index += 1
    else:
        reason = "all_shake_neighborhoods_exhausted"
    state.termination_reason = reason
    return _result(state, best, best_total, best_breakdown, starting_total, starting_breakdown)


def _run_exact_descent(inst: NurseRosteringInstance, incumbent: ScheduleInput,
                       config: StructureSearchConfig, *, algorithm_label: str,
                       phase: str, exhausted_reason: str) -> StructureSearchResult:
    state = _SearchState(inst, config)
    rows = validate_schedule(incumbent, inst)
    starting_total, starting_breakdown = state.evaluate(rows)
    if config.critical_feasible and starting_breakdown["_tiers"]["critical"] != 0:
        raise ValueError(f"Critical-feasible {algorithm_label} requires a Critical=0 starting roster")
    state.record_best(starting_total, starting_breakdown, "initial_incumbent")
    if config.coverage.mode != "off":
        rows, covered_total, covered_breakdown, coverage_reason = _coverage_stage(
            state, algorithm_label, rows, starting_total, starting_breakdown,
        )
        if config.coverage.mode == "frozen_start_operator_audit" \
                or not config.coverage.exploitation_after_coverage \
                or coverage_reason != "operator_coverage_complete":
            state.termination_reason = (
                "frozen_start_operator_audit_complete"
                if config.coverage.mode == "frozen_start_operator_audit"
                and coverage_reason == "operator_coverage_complete" else coverage_reason
            )
            return _result(
                state, rows, covered_total, covered_breakdown, starting_total, starting_breakdown,
            )
        starting_search_total, starting_search_breakdown = covered_total, covered_breakdown
    else:
        starting_search_total, starting_search_breakdown = starting_total, starting_breakdown
    best, best_total, best_breakdown, reason = _vnd_descent(
        state, algorithm_label, phase if config.coverage.mode == "off" else "exploitation", rows,
        starting_search_total, starting_search_breakdown,
        config.neighborhoods,
    )
    state.termination_reason = (
        exhausted_reason if reason == "sampled_local_search_exhausted" else reason
    )
    return _result(state, best, best_total, best_breakdown, starting_total, starting_breakdown)


def run_fix_and_optimize(inst: NurseRosteringInstance, incumbent: ScheduleInput,
                         config: StructureSearchConfig) -> StructureSearchResult:
    """Strict-improvement exact reconstruction over state-aware coordinated regions."""
    if config.algorithm != "fix_and_optimize":
        raise ValueError("run_fix_and_optimize requires algorithm='fix_and_optimize'")
    return _run_exact_descent(
        inst, incumbent, config, algorithm_label="FIX_AND_OPTIMIZE",
        phase="fix_and_optimize", exhausted_reason="all_fix_and_optimize_neighborhoods_exhausted",
    )


def run_local_branching(inst: NurseRosteringInstance, incumbent: ScheduleInput,
                        config: StructureSearchConfig) -> StructureSearchResult:
    """Exact canonical optimization over a configured progression of Hamming balls."""
    if config.algorithm != "local_branching":
        raise ValueError("run_local_branching requires algorithm='local_branching'")
    return _run_exact_descent(
        inst, incumbent, config, algorithm_label="LOCAL_BRANCHING",
        phase="local_branching", exhausted_reason="all_local_branching_radii_exhausted",
    )


def _alns_action_descriptor(state: _SearchState, spec: NeighborhoodSpec,
                            breakdown: Mapping[str, Any]) -> ActionDescriptor:
    exact = spec.name in {
        "targeted_reconstruct", "random_reconstruct", "fix_and_optimize", "local_branching",
    }
    engine = spec.engine or (state.config.reconstruction.engine if exact else "direct")
    required = state.reconstruction_reservation(engine) if exact else 1
    target = (
        "explicit:" + ",".join(spec.target_criteria) if spec.target_criteria else
        (str(spec.parameters.get("target_policy", "auto")) if spec.targeted else "random")
    )
    return ActionDescriptor(
        action_id=spec.identifier,
        operator_family=str(spec.parameters.get("family", spec.name)),
        role="alns_candidate_generator",
        neighborhood_size=spec.size,
        target_policy=target,
        target_criteria=tuple(spec.target_criteria),
        engine=engine,
        work_off_policy=spec.work_off,
        local_branching_radius=(
            None if spec.parameters.get("radius") is None
            else int(spec.parameters["radius"])
        ),
        solver_effort_tier=spec.effort_tier,
        minimum_canonical_evaluations=required,
        currently_applicable=_spec_applicable(spec, breakdown),
    )


def _alns_requested_solver_seconds(state: _SearchState, spec: NeighborhoodSpec) -> float:
    if spec.name not in {
        "targeted_reconstruct", "random_reconstruct", "fix_and_optimize", "local_branching",
    }:
        return 0.0
    limits = spec.parameters.get("solver_time_limits")
    return float(
        limits[0] if limits else spec.parameters.get(
            "time_limit_seconds", state.config.reconstruction.time_limit_seconds,
        )
    )


def _alns_availability(state: _SearchState, descriptor: ActionDescriptor,
                       spec: NeighborhoodSpec) -> tuple[bool, str | None]:
    if not descriptor.currently_applicable:
        return False, "currently_inapplicable"
    if not state.can_evaluate(descriptor.minimum_canonical_evaluations):
        return False, "insufficient_canonical_evaluation_budget"
    requested = _alns_requested_solver_seconds(state, spec)
    remaining = state.remaining_seconds()
    if requested and remaining is not None and remaining < requested:
        return False, "insufficient_wall_clock_for_configured_solver_limit"
    return True, None


def _alns_state_descriptor(state: _SearchState, current_total: int,
                           current_breakdown: Mapping[str, Any], best_total: int,
                           temperature: float, weights: Mapping[str, float],
                           *, initial_total: int | None = None,
                           initial_temperature_value: float | None = None) -> dict[str, Any]:
    criteria = criterion_penalties(current_breakdown)
    scale = max(1, current_total)
    recent = [event for event in state.events if event.get("phase") == "alns"][
        -state.config.alns.recent_window:
    ]
    accepted = sum(bool(event.get("accepted")) for event in recent)
    improved = sum(event.get("alns_outcome_class") in {
        "new_global_best", "accepted_current_improvement",
    } for event in recent)
    evaluation_limit = state.config.evaluation_limit
    used_fraction = (
        None if evaluation_limit is None else state.evaluations / evaluation_limit
    )
    elapsed = state.elapsed()
    time_limit = state.config.time_limit_seconds
    wall_fraction = None if time_limit is None else min(1.0, elapsed / time_limit)
    attempts_since_best = 0
    for event in reversed(state.events):
        if event.get("alns_outcome_class") == "new_global_best":
            break
        if event.get("phase") == "alns":
            attempts_since_best += 1
    return {
        "canonical_total_penalty": current_total,
        "critical_subtotal": int(current_breakdown["_tiers"]["critical"]),
        "contract_subtotal": int(current_breakdown["_tiers"]["contract"]),
        "fairness_subtotal": int(current_breakdown["_tiers"]["fairness"]),
        "soft_subtotal": int(current_breakdown["_tiers"]["soft"]),
        "normalized_tier_subtotals": {
            tier: int(current_breakdown["_tiers"][tier]) / scale for tier in TIER_CRITERIA
        },
        "normalized_criterion_penalties": {
            key: int(value) / scale for key, value in criteria.items()
        },
        "criterion_penalties": {key: int(value) for key, value in criteria.items()},
        "active_criterion_mask": {key: int(value) > 0 for key, value in criteria.items()},
        "current_minus_global_best_gap": current_total - best_total,
        "canonical_evaluations_used": state.evaluations,
        "canonical_evaluations_remaining": (
            None if evaluation_limit is None else max(0, evaluation_limit - state.evaluations)
        ),
        "canonical_evaluation_fraction_used": used_fraction,
        "canonical_evaluation_fraction_remaining": (
            None if used_fraction is None else max(0.0, 1.0 - used_fraction)
        ),
        "wall_clock_seconds_used": elapsed,
        "wall_clock_seconds_remaining": state.remaining_seconds(),
        "wall_clock_fraction_used": wall_fraction,
        "wall_clock_fraction_remaining": (
            None if wall_fraction is None else max(0.0, 1.0 - wall_fraction)
        ),
        "attempts_since_global_best_improvement": attempts_since_best,
        "recent_improvement_rate": None if not recent else improved / len(recent),
        "recent_acceptance_rate": None if not recent else accepted / len(recent),
        "recent_window_observations": len(recent),
        "temperature": temperature,
        "initial_canonical_penalty": (
            current_total if initial_total is None else int(initial_total)
        ),
        "initial_temperature": (
            temperature if initial_temperature_value is None
            else float(initial_temperature_value)
        ),
        "current_action_weights": {key: float(value) for key, value in weights.items()},
    }


def _alns_acceptance(current_total: int, candidate_total: int, assignments_changed: int,
                     temperature: float, allow_equal_plateau: bool,
                     rng: random.Random) -> tuple[bool, str, float | None, float | None]:
    """Return acceptance, reason, probability, and random draw for a safe candidate."""
    delta = candidate_total - current_total
    if assignments_changed == 0:
        return False, "no_effect", None, None
    if delta < 0:
        return True, "accepted_current_improvement", 1.0, None
    if delta == 0:
        return (
            (True, "accepted_equal_plateau", 1.0, None)
            if allow_equal_plateau else
            (False, "rejected_equal_plateau_disabled", 0.0, None)
        )
    probability = math.exp(-delta / max(temperature, 1e-12))
    draw = rng.random()
    return (
        (True, "accepted_worse_sa", probability, draw)
        if draw < probability else
        (False, "rejected_worse_sa", probability, draw)
    )


def _alns_reward(config: ALNSConfig, outcome_class: str) -> float:
    mapping = {
        "new_global_best": "new_global_best",
        "accepted_current_improvement": "accepted_current_improvement",
        "accepted_equal_plateau": "accepted_non_improving",
        "accepted_worse_sa": "accepted_non_improving",
        "solver_failure": "solver_failure",
        "technical_failure": "solver_failure",
        "critical_unsafe": "critical_unsafe",
        "no_effect": "no_effect",
    }
    return float(config.rewards[mapping.get(outcome_class, "rejected")])


def _contextual_reward(config: ALNSConfig, outcome_class: str,
                       current_penalty_before: int,
                       candidate_penalty: int | None,
                       accepted: bool) -> float:
    """Magnitude-aware canonical reward; selection confidence never affects acceptance."""
    contextual = config.contextual
    if contextual.reward_mode == "categorical":
        return _alns_reward(config, outcome_class)
    if not accepted or candidate_penalty is None or outcome_class in {
        "solver_failure", "technical_failure", "critical_unsafe", "no_effect",
    }:
        return float(contextual.failure_reward)
    gain = float(current_penalty_before - candidate_penalty)
    relative_gain = gain / max(abs(float(current_penalty_before)), 1e-12)
    scaled = relative_gain / contextual.reward_scale
    return max(-1.0, min(1.0, scaled))


def _alns_cool_temperature(temperature: float, config: ALNSConfig) -> float:
    return max(config.minimum_temperature, temperature * config.cooling_rate)


def _alns_action_summary(events: Sequence[Mapping[str, Any]],
                         initial_weights: Mapping[str, float],
                         final_weights: Mapping[str, float]) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for action_id, initial in initial_weights.items():
        rows[action_id] = {
            "action_id": action_id,
            "initial_weight": float(initial),
            "final_weight": float(final_weights[action_id]),
            "selections": 0,
            "feasible_candidates": 0,
            "critical_unsafe_candidates": 0,
            "solver_no_incumbent_outcomes": 0,
            "current_improvements": 0,
            "global_best_improvements": 0,
            "accepted_worsening_transitions": 0,
            "accepted_equal_transitions": 0,
            "rejections": 0,
            "cumulative_canonical_gain": 0,
            "best_single_gain": 0,
            "canonical_evaluator_calls": 0,
            "solver_seconds": 0.0,
            "model_build_seconds": 0.0,
            "outcome_counts": {},
        }
    for event in events:
        if event.get("phase") != "alns" or not event.get("selected_action_id"):
            continue
        row = rows[str(event["selected_action_id"])]
        outcome = str(event.get("alns_outcome_class", "unknown"))
        row["selections"] += 1
        row["outcome_counts"][outcome] = row["outcome_counts"].get(outcome, 0) + 1
        row["feasible_candidates"] += event.get("after_total_penalty") is not None
        row["critical_unsafe_candidates"] += outcome == "critical_unsafe"
        row["solver_no_incumbent_outcomes"] += (
            isinstance(event.get("reconstruction"), Mapping)
            and event.get("after_total_penalty") is None
        )
        current_delta = event.get("current_delta")
        if current_delta is not None and int(current_delta) < 0 \
                and bool(event.get("accepted")) \
                and event.get("candidate_critical_feasible") is not False:
            gain = -int(current_delta)
            row["current_improvements"] += 1
            row["cumulative_canonical_gain"] += gain
            row["best_single_gain"] = max(row["best_single_gain"], gain)
        row["global_best_improvements"] += outcome == "new_global_best"
        row["accepted_worsening_transitions"] += outcome == "accepted_worse_sa"
        row["accepted_equal_transitions"] += outcome == "accepted_equal_plateau"
        row["rejections"] += not bool(event.get("accepted"))
        row["canonical_evaluator_calls"] += int(event.get("canonical_evaluator_calls", 0))
        reconstruction = event.get("reconstruction") or {}
        row["solver_seconds"] += float(reconstruction.get("solver_runtime_seconds", 0.0) or 0.0)
        row["model_build_seconds"] += float(reconstruction.get("model_build_seconds", 0.0) or 0.0)
    for row in rows.values():
        calls = int(row["canonical_evaluator_calls"])
        seconds = float(row["solver_seconds"])
        gain = int(row["cumulative_canonical_gain"])
        row["gain_per_evaluator"] = None if calls == 0 else gain / calls
        row["gain_per_solver_second"] = None if seconds == 0 else gain / seconds
    return list(rows.values())


def run_alns(inst: NurseRosteringInstance, incumbent: ScheduleInput,
             config: StructureSearchConfig, *,
             decision_observer: Callable[[Mapping[str, Any]], None] | None = None,
             selector_factory: Callable | None = None,
             event_observer: Callable[[Mapping[str, Any]], None] | None = None
             ) -> StructureSearchResult:
    """Adaptive one-action-at-a-time search over existing neighborhood primitives."""
    if config.algorithm not in {
        "alns", "alns_uniform", "alns_contextual_linucb", "alns_contextual_greedy",
    }:
        raise ValueError(
            "run_alns requires an ALNS algorithm"
        )
    state = _SearchState(inst, config)
    current = validate_schedule(incumbent, inst)
    current_total, current_breakdown = state.evaluate(current)
    if config.critical_feasible and current_breakdown["_tiers"]["critical"] != 0:
        raise ValueError("Critical-feasible ALNS requires a Critical=0 starting roster")
    best = [list(row) for row in current]
    best_total, best_breakdown = current_total, current_breakdown
    starting_total, starting_breakdown = current_total, current_breakdown
    state.record_best(best_total, best_breakdown, "initial_incumbent")

    descriptors = [
        _alns_action_descriptor(state, spec, current_breakdown)
        for spec in config.neighborhoods
    ]
    action_ids = [descriptor.action_id for descriptor in descriptors]
    if len(action_ids) != len(set(action_ids)):
        raise ValueError("ALNS action catalogue contains duplicate action IDs")
    selector = (build_selector(descriptors, config.alns) if selector_factory is None
                else selector_factory(descriptors, config.alns))
    initial_weights = selector.weights()
    temperature = initial_temperature(starting_total, config.alns)
    initial_temperature_value = temperature
    weight_history = [{
        "iteration": 0, "segment": 0, "action_id": action_id,
        "old_weight": weight, "new_weight": weight, "uses": 0,
        "reward_sum": 0.0, "average_reward": None,
        "outcome_counts": {}, "update_applied": False,
        "selector": selector.selector_name, "reason": "initial_weight",
    } for action_id, weight in initial_weights.items()]
    current_trajectory = [{"iteration": 0, "penalty": current_total}]
    best_trajectory = [{"iteration": 0, "penalty": best_total}]
    reason = "max_iterations"

    while True:
        stop = state.stop_reason()
        if stop is not None:
            reason = stop
            break
        descriptors = [
            _alns_action_descriptor(state, spec, current_breakdown)
            for spec in config.neighborhoods
        ]
        available: list[ActionDescriptor] = []
        unavailable: dict[str, str] = {}
        for descriptor, spec in zip(descriptors, config.neighborhoods):
            allowed, unavailable_reason = _alns_availability(state, descriptor, spec)
            if allowed:
                available.append(descriptor)
            else:
                unavailable[descriptor.action_id] = str(unavailable_reason)
        if not available:
            terminal_reason = state.stop_reason()
            if terminal_reason is not None:
                reason = terminal_reason
            elif all(value == "currently_inapplicable" for value in unavailable.values()):
                reason = "no_currently_applicable_action"
            else:
                reason = "insufficient_budget_for_applicable_action"
            break

        decision_state = _alns_state_descriptor(
            state, current_total, current_breakdown, best_total, temperature,
            selector.weights(), initial_total=starting_total,
            initial_temperature_value=initial_temperature_value,
        )
        if decision_observer is not None:
            # Detached copies: recording must not change current, best, or RNG.
            # Called only for an actual decision, before selection consumes RNG.
            decision_observer({
                "roster": [list(row) for row in current],
                "canonical_breakdown": deepcopy(current_breakdown),
                "state_descriptor": deepcopy(decision_state),
                "global_best_penalty": best_total,
                "decision_index": state.attempts + 1,
                "applicable_actions": [item.as_dict() for item in available],
                "catalogue_actions": [item.as_dict() for item in descriptors],
                "unavailable_actions": dict(unavailable),
                "previous_outcome": state.events[-1].get("alns_outcome_class") if state.events else None,
            })
        decision = selector.select_action(decision_state, available, state.rng)
        selected_index = action_ids.index(decision.action.action_id)
        selected_spec = config.neighborhoods[selected_index]
        current_before = current_total
        best_before = best_total
        attempts_before = state.attempts
        try:
            candidate, candidate_total, candidate_breakdown, event = _attempt(
                state, config.algorithm.upper(), "alns", current, current_total,
                current_breakdown, selected_spec, selected_index, 0,
            )
        except Exception as exc:
            # _attempt increments before building a proposal. Keep the loop bounded
            # even if a future action raises before reaching that increment.
            if state.attempts == attempts_before:
                state.attempts += 1
            candidate = candidate_total = candidate_breakdown = None
            event = {
                "algorithm": config.algorithm.upper(), "phase": "alns",
                "iteration": state.attempts, "neighborhood_index": selected_index,
                "trial": 0, "neighborhood": selected_spec.identifier,
                "operator": selected_spec.name, "canonical_evaluator_calls": 0,
                "before_total_penalty": current_total,
                "before_tiers": _tier_values(current_breakdown), "accepted": False,
                "reason": "technical_failure",
                "runtime_error": f"{type(exc).__name__}: {exc}",
                "attempt_wall_seconds": 0.0,
                "cumulative_evaluator_calls": state.evaluations,
            }

        event.update(
            selected_action_id=decision.action.action_id,
            selected_action=decision.action.as_dict(),
            applicable_actions=[item.as_dict() for item in available],
            unavailable_actions=unavailable,
            selection_weights={key: float(value) for key, value in decision.weights.items()},
            selection_probabilities={
                key: float(value) for key, value in decision.probabilities.items()
            },
            selection_rng_state_identifier=decision.rng_state_identifier,
            state_descriptor=decision_state,
            current_penalty_before=current_before,
            global_best_penalty_before=best_before,
            temperature_before=temperature,
        )
        if decision.diagnostics:
            event["contextual_selection"] = dict(decision.diagnostics)

        acceptance_probability = None
        acceptance_draw = None
        if event.get("reason") == "technical_failure":
            outcome_class = "technical_failure"
        elif event.get("candidate_critical_feasible") is False:
            outcome_class = "critical_unsafe"
            event["reason"] = "critical_unsafe"
        elif candidate_total is None or candidate_breakdown is None or candidate is None:
            outcome_class = (
                "solver_failure" if isinstance(event.get("reconstruction"), Mapping)
                else "no_effect"
            )
        else:
            changed = int(event.get("assignments_changed") or 0)
            accepted, acceptance_reason, acceptance_probability, acceptance_draw = _alns_acceptance(
                current_total, int(candidate_total), changed, temperature,
                config.alns.allow_equal_plateau, state.rng,
            )
            event.update(accepted=accepted, reason=acceptance_reason)
            if accepted:
                current = candidate
                current_total = int(candidate_total)
                current_breakdown = candidate_breakdown
            if accepted and int(candidate_total) < best_total:
                best = [list(row) for row in candidate]
                best_total = int(candidate_total)
                best_breakdown = candidate_breakdown
                state.record_best(best_total, best_breakdown, selected_spec.identifier)
                outcome_class = "new_global_best"
                event["reason"] = "new_global_best"
            elif accepted and int(candidate_total) < current_before:
                outcome_class = "accepted_current_improvement"
            else:
                outcome_class = acceptance_reason

        current_delta = (
            None if event.get("after_total_penalty") is None else
            int(event["after_total_penalty"]) - current_before
        )
        best_delta = (
            None if event.get("after_total_penalty") is None else
            int(event["after_total_penalty"]) - best_before
        )
        reward = (
            _contextual_reward(
                config.alns, outcome_class, current_before,
                None if candidate_total is None else int(candidate_total),
                bool(event.get("accepted")),
            )
            if selector.selector_name in CONTEXTUAL_ALNS_SELECTORS else
            _alns_reward(config.alns, outcome_class)
        )
        transition = ActionTransition(
            outcome_class=outcome_class,
            accepted=bool(event.get("accepted")),
            current_delta=current_delta,
            best_delta=best_delta,
            candidate_feasible=event.get("after_total_penalty") is not None,
        )
        weight_before = selector.weights()[decision.action.action_id]
        updates = selector.observe(decision.action, transition, reward, event)
        contextual_model_update = selector.last_observation()
        for update in updates:
            weight_history.append({
                "iteration": state.attempts, "selector": selector.selector_name,
                "reason": "segment_boundary", **update,
            })
        weight_after = selector.weights()[decision.action.action_id]
        selected_update = next(
            (row for row in updates if row["action_id"] == decision.action.action_id), None
        )
        accumulator = (
            {
                "uses": selected_update["uses"],
                "reward_sum": selected_update["reward_sum"],
                "outcome_counts": selected_update["outcome_counts"],
            }
            if selected_update is not None else
            dict(selector.segment_accumulator(decision.action.action_id))
        )
        temperature_after = _alns_cool_temperature(temperature, config.alns)
        event.update(
            alns_outcome_class=outcome_class,
            current_delta=current_delta,
            best_delta=best_delta,
            acceptance_probability=acceptance_probability,
            acceptance_random_draw=acceptance_draw,
            alns_reward=reward,
            segment_reward_accumulator=accumulator,
            weight_before_update=weight_before,
            weight_after_update=weight_after,
            segment_weight_updates=updates,
            temperature_after=temperature_after,
            current_penalty_after=current_total,
            global_best_penalty_after=best_total,
            best_so_far_penalty=best_total,
        )
        if selector.selector_name in CONTEXTUAL_ALNS_SELECTORS:
            reconstruction = event.get("reconstruction") or {}
            event.update(
                contextual_reward=reward,
                contextual_reward_scheme=config.alns.contextual.reward_mode,
                contextual_model_update=contextual_model_update,
                contextual_observation_cost={
                    "canonical_evaluator_calls": int(
                        event.get("canonical_evaluator_calls", 0) or 0
                    ),
                    "solver_seconds": float(
                        reconstruction.get("solver_runtime_seconds", 0.0) or 0.0
                    ),
                    "model_build_seconds": float(
                        reconstruction.get("model_build_seconds", 0.0) or 0.0
                    ),
                    "wall_seconds": float(event.get("attempt_wall_seconds", 0.0) or 0.0),
                    "assignments_changed": int(event.get("assignments_changed", 0) or 0),
                },
            )
        state.events.append(event)
        if event_observer is not None:
            event_observer(deepcopy(event))
        current_trajectory.append({"iteration": state.attempts, "penalty": current_total})
        best_trajectory.append({"iteration": state.attempts, "penalty": best_total})
        temperature = temperature_after

    state.termination_reason = reason
    result = _result(state, best, best_total, best_breakdown, starting_total, starting_breakdown)
    final_weights = selector.weights()
    action_summary = _alns_action_summary(state.events, initial_weights, final_weights)
    contextual_models = selector.model_summary()
    action_summary_by_id = {row["action_id"]: row for row in action_summary}
    for model in contextual_models:
        action_row = action_summary_by_id[model["action_id"]]
        model.update({
            "selections": action_row["selections"],
            "canonical_cumulative_gain": action_row["cumulative_canonical_gain"],
            "canonical_evaluator_calls": action_row["canonical_evaluator_calls"],
            "solver_seconds": action_row["solver_seconds"],
            "model_build_seconds": action_row["model_build_seconds"],
        })
    contextual_history = []
    if selector.selector_name in CONTEXTUAL_ALNS_SELECTORS:
        for event in state.events:
            selection = event.get("contextual_selection")
            if not isinstance(selection, Mapping):
                continue
            contextual_history.append({
                "iteration": event.get("iteration"),
                "canonical_evaluations_after": event.get("cumulative_evaluator_calls"),
                "current_penalty_before": event.get("current_penalty_before"),
                "global_best_penalty_before": event.get("global_best_penalty_before"),
                "initial_penalty": starting_total,
                "current_over_initial": (
                    float(event.get("current_penalty_before", starting_total))
                    / max(abs(float(starting_total)), 1.0)
                ),
                "context_feature_names": selection.get("context_feature_names"),
                "context_vector": selection.get("context_vector"),
                "applicable_action_ids": [
                    row.get("action_id") for row in event.get("applicable_actions", [])
                ],
                "action_scores": selection.get("action_scores"),
                "selected_action_id": event.get("selected_action_id"),
                "tied_actions": selection.get("tied_actions"),
                "tie_break_performed": selection.get("tie_break_performed"),
                "tie_break_selected_action": selection.get("tie_break_selected_action"),
                "tie_break_rng_state_identifier": selection.get(
                    "tie_break_rng_state_identifier"
                ),
                "outcome_class": event.get("alns_outcome_class"),
                "accepted": event.get("accepted"),
                "canonical_reward": event.get("contextual_reward"),
                "model_update": event.get("contextual_model_update"),
                "observation_cost": event.get("contextual_observation_cost"),
                "candidate_penalty": event.get("after_total_penalty"),
                "candidate_critical_subtotal": (
                    (event.get("after_tiers") or {}).get("critical")
                ),
                "assignments_changed": event.get("assignments_changed"),
            })
    result.diagnostics["alns"] = {
        "enabled": True,
        "selector": selector.selector_name,
        "action_catalogue": config.action_catalogue,
        "configuration": asdict(config.alns),
        "initial_temperature": initial_temperature_value,
        "final_temperature": temperature,
        "initial_weights": initial_weights,
        "final_weights": final_weights,
        "action_summary": action_summary,
        "weight_history": weight_history,
        "current_state_trajectory": current_trajectory,
        "global_best_trajectory": best_trajectory,
        "final_current_penalty": current_total,
        "final_global_best_penalty": best_total,
        "final_current_tiers": _tier_values(current_breakdown),
        "final_global_best_tiers": _tier_values(best_breakdown),
        "current_and_global_best_are_distinct": current != best,
        "selected_actions": len(current_trajectory) - 1,
        "contextual_feature_names": (
            list(config.alns.contextual.feature_names)
            if selector.selector_name in CONTEXTUAL_ALNS_SELECTORS else []
        ),
        "contextual_reward_semantics": (
            {
                "mode": config.alns.contextual.reward_mode,
                "equation": (
                    "clip(((current_before-candidate)/max(abs(current_before),epsilon))"
                    "/reward_scale,-1,1)"
                ),
                "reward_scale": config.alns.contextual.reward_scale,
                "failure_reward": config.alns.contextual.failure_reward,
                "cost_in_reward": False,
            }
            if selector.selector_name in CONTEXTUAL_ALNS_SELECTORS else None
        ),
        "contextual_action_models": contextual_models,
        "contextual_selection_history": contextual_history,
    }
    return result


def _phase1c_diagnostics(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate exact-neighborhood evidence by family, target, and Hamming radius."""
    # A planned region skipped for evaluator/time budget is still a neighborhood
    # attempt, but it is not an exact subproblem and must not inflate solver counts.
    exact = [event for event in events if event.get("subproblem_type") in {
        "fix_and_optimize", "local_branching",
    } and isinstance(event.get("reconstruction"), Mapping)]

    def grouped(key_name: str) -> dict[str, dict[str, Any]]:
        groups: dict[str, dict[str, Any]] = {}
        for event in exact:
            value = event.get(key_name)
            key = "none" if value is None else str(value)
            row = groups.setdefault(key, {
                "attempts": 0, "feasible_solver_incumbents": 0,
                "canonical_improvements": 0, "canonical_improvement": 0,
                "canonical_evaluator_calls": 0, "region_cells_total": 0,
                "accepted_assignments_changed": 0, "solver_runtime_seconds": 0.0,
                "model_build_seconds": 0.0, "solver_statuses": {},
                "assignments_changed_total": 0, "internal_objectives": [],
                "internal_bounds": [], "optimality_gaps": [],
            })
            row["attempts"] += 1
            row["canonical_evaluator_calls"] += int(event.get("canonical_evaluator_calls", 0))
            row["region_cells_total"] += int(event.get("region_cells") or 0)
            reconstruction = event.get("reconstruction") or {}
            status = str(reconstruction.get("solver_status", "not_run"))
            row["solver_statuses"][status] = int(row["solver_statuses"].get(status, 0)) + 1
            row["solver_runtime_seconds"] += float(reconstruction.get("solver_runtime_seconds", 0.0) or 0.0)
            row["model_build_seconds"] += float(reconstruction.get("model_build_seconds", 0.0) or 0.0)
            row["assignments_changed_total"] += int(event.get("assignments_changed") or 0)
            if reconstruction.get("internal_model_objective") is not None:
                row["internal_objectives"].append(reconstruction["internal_model_objective"])
            if reconstruction.get("internal_model_best_bound") is not None:
                row["internal_bounds"].append(reconstruction["internal_model_best_bound"])
            if reconstruction.get("optimality_gap") is not None:
                row["optimality_gaps"].append(reconstruction["optimality_gap"])
            if event.get("after_total_penalty") is not None:
                row["feasible_solver_incumbents"] += 1
            if _accepted_canonical_improvement(event):
                row["canonical_improvements"] += 1
                row["canonical_improvement"] += max(
                    0, int(event["before_total_penalty"]) - int(event["after_total_penalty"]),
                )
                row["accepted_assignments_changed"] += int(event.get("assignments_changed") or 0)
        for row in groups.values():
            attempts = int(row["attempts"])
            calls = int(row["canonical_evaluator_calls"])
            seconds = float(row["solver_runtime_seconds"])
            row["average_region_cells"] = row["region_cells_total"] / attempts if attempts else None
            row["average_assignments_changed"] = row["assignments_changed_total"] / attempts if attempts else None
            row["improvement_per_canonical_call"] = row["canonical_improvement"] / calls if calls else None
            row["improvement_per_solver_second"] = row["canonical_improvement"] / seconds if seconds else None
        return groups

    solver_seconds = sum(
        float((event.get("reconstruction") or {}).get("solver_runtime_seconds", 0.0) or 0.0)
        for event in exact
    )
    return {
        "exact_subproblems": len(exact),
        "feasible_solver_incumbents": sum(event.get("after_total_penalty") is not None for event in exact),
        "canonical_improvements": sum(_accepted_canonical_improvement(event) for event in exact),
        "timeouts_or_limits": sum(
            str((event.get("reconstruction") or {}).get("solver_status", "")).lower()
            in {"limit_reached", "feasible", "no_solution"} for event in exact
        ),
        "solver_runtime_seconds": solver_seconds,
        "average_solver_seconds": None if not exact else solver_seconds / len(exact),
        "by_neighborhood_family": grouped("neighborhood_family"),
        "by_targeted_criterion": grouped("targeted_criterion"),
        "by_local_branching_radius": grouped("local_branching_radius"),
    }


def _calibration_rows(events: Sequence[Mapping[str, Any]], subproblem_type: str,
                      dimensions: Sequence[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for event in events:
        if event.get("subproblem_type") != subproblem_type:
            continue
        if not isinstance(event.get("reconstruction"), Mapping):
            continue
        reconstruction = event.get("reconstruction") or {}
        values = {
            "targeted_criterion": event.get("targeted_criterion") or "none",
            "neighborhood_family": event.get("neighborhood_family") or "none",
            "size": event.get("size") or "none",
            "engine": reconstruction.get("engine", event.get("engine") or "none"),
            "radius": event.get("local_branching_radius"),
            "solver_time_limit_seconds": event.get(
                "configured_solver_time_limit_seconds",
                reconstruction.get("time_limit_seconds"),
            ),
            "retry_index": int(event.get("retry_index", 0)),
        }
        key = tuple(values[name] for name in dimensions)
        row = groups.setdefault(key, {
            **{name: values[name] for name in dimensions},
            "attempts": 0, "feasible": 0, "improving": 0,
            "canonical_gain": 0, "best_gain": 0,
            "actual_changes": [], "solver_runtime_seconds": 0.0,
            "model_build_seconds": 0.0, "canonical_evaluator_calls": 0,
            "internal_objectives": [], "internal_bounds": [],
            "optimality_gaps": [], "solver_statuses": {},
            "no_feasible_within_limit": 0,
        })
        row["attempts"] += 1
        row["canonical_evaluator_calls"] += int(event.get("canonical_evaluator_calls", 0))
        row["solver_runtime_seconds"] += float(reconstruction.get("solver_runtime_seconds", 0.0) or 0.0)
        row["model_build_seconds"] += float(reconstruction.get("model_build_seconds", 0.0) or 0.0)
        status = str(reconstruction.get("solver_status", "not_run"))
        row["solver_statuses"][status] = int(row["solver_statuses"].get(status, 0)) + 1
        if event.get("failure_interpretation") == "no_feasible_incumbent_within_configured_solver_limit":
            row["no_feasible_within_limit"] += 1
        if event.get("after_total_penalty") is not None:
            row["feasible"] += 1
            row["actual_changes"].append(int(event.get("assignments_changed") or 0))
        gain = (
            0 if event.get("after_total_penalty") is None else
            max(0, int(event["before_total_penalty"]) - int(event["after_total_penalty"]))
        )
        if _accepted_canonical_improvement(event):
            row["improving"] += 1
            row["canonical_gain"] += gain
            row["best_gain"] = max(row["best_gain"], gain)
        for source, target in (
            ("internal_model_objective", "internal_objectives"),
            ("internal_model_best_bound", "internal_bounds"),
            ("optimality_gap", "optimality_gaps"),
        ):
            if reconstruction.get(source) is not None:
                row[target].append(reconstruction[source])
    rows = []
    for row in groups.values():
        attempts = int(row["attempts"])
        seconds = float(row["solver_runtime_seconds"])
        calls = int(row["canonical_evaluator_calls"])
        row["average_solver_seconds"] = seconds / attempts if attempts else None
        row["average_build_seconds"] = (
            float(row["model_build_seconds"]) / attempts if attempts else None
        )
        row["gain_per_solver_second"] = row["canonical_gain"] / seconds if seconds else None
        row["gain_per_canonical_call"] = row["canonical_gain"] / calls if calls else None
        rows.append(row)
    return sorted(rows, key=lambda row: tuple(str(row[name]) for name in dimensions))


def _calibration_diagnostics(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "local_branching": _calibration_rows(
            events, "local_branching",
            ("radius", "engine", "solver_time_limit_seconds", "retry_index"),
        ),
        "fix_and_optimize": _calibration_rows(
            events, "fix_and_optimize",
            ("targeted_criterion", "neighborhood_family", "size", "engine",
             "solver_time_limit_seconds"),
        ),
    }


def _solver_summary(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-call outcomes without inventing one generic solver status."""
    calls = [event for event in events if isinstance(event.get("reconstruction"), Mapping)]
    feasible = [event for event in calls if event.get("after_total_penalty") is not None]
    without_incumbent = [
        event for event in calls if event.get("after_total_penalty") is None
    ]
    statuses: dict[str, int] = {}
    for event in calls:
        status = str((event.get("reconstruction") or {}).get("solver_status") or "not_reported")
        statuses[status] = statuses.get(status, 0) + 1
    all_candidates = [
        event for event in events
        if event.get("before_total_penalty") is not None
        and event.get("after_total_penalty") is not None
    ]
    return {
        "aggregate_status": "not_applicable",
        "aggregate_status_reason": (
            "structure search contains independent solver calls; inspect solver_status_counts"
        ),
        "reconstruction_calls": len(calls),
        "feasible_reconstructed_candidates": len(feasible),
        "solver_calls_without_incumbent": len(without_incumbent),
        "solver_timeout_or_limit_without_incumbent": sum(
            event.get("failure_interpretation")
            == "no_feasible_incumbent_within_configured_solver_limit"
            for event in without_incumbent
        ),
        "solver_proven_infeasible": sum(
            str((event.get("reconstruction") or {}).get("solver_status", "")).lower()
            == "infeasible" for event in without_incumbent
        ),
        "reconstruction_canonical_improving_candidates": sum(
            event.get("after_total_penalty") is not None
            and int(event["after_total_penalty"]) < int(event["before_total_penalty"])
            for event in calls
        ),
        "canonical_improving_candidates": sum(
            int(event["after_total_penalty"]) < int(event["before_total_penalty"])
            for event in all_candidates
        ),
        "accepted_strict_improvements": sum(
            bool(event.get("accepted"))
            and event.get("after_total_penalty") is not None
            and event.get("before_total_penalty") is not None
            and int(event["after_total_penalty"]) < int(event["before_total_penalty"])
            for event in events
        ),
        "internal_optimality_proofs": sum(
            bool((event.get("reconstruction") or {}).get("optimality_proven"))
            for event in calls
        ),
        "solver_status_counts": statuses,
        "total_solver_seconds": sum(
            float((event.get("reconstruction") or {}).get("solver_runtime_seconds", 0.0) or 0.0)
            for event in calls
        ),
        "total_model_build_seconds": sum(
            float((event.get("reconstruction") or {}).get("model_build_seconds", 0.0) or 0.0)
            for event in calls
        ),
    }


def _operator_coverage_diagnostics(
        state: _SearchState, final_breakdown: Mapping[str, Any],
        starting_breakdown: Mapping[str, Any] | None = None) -> dict[str, Any]:
    preflight = coverage_preflight(state.config)
    if state.config.coverage.mode == "off":
        return {"enabled": False, "preflight": preflight, "actions": [], "stages": {}}
    planned = {str(row["action_identity"]): dict(row) for row in preflight["actions"]}
    configured_actions = {
        _coverage_identity(state.config, action): action
        for action in _coverage_actions(state.config)
    }
    coverage_events = [
        event for event in state.events if event.get("coverage_stage") == "coverage"
    ]
    discovered = {
        str(event.get("action_identity")) for event in coverage_events
        if event.get("action_identity")
    }
    identities = list(planned) + sorted(discovered - set(planned))
    rows: list[dict[str, Any]] = []
    for identity in identities:
        matching = [event for event in coverage_events if event.get("action_identity") == identity]
        configured_matching = [
            event for event in coverage_events
            if event.get("configured_action_identity") == identity
        ]
        required = int(planned.get(identity, {}).get("configured_minimum_attempts", 0))
        executed = [event for event in matching if event.get("coverage_exposure_counted")]
        feasible = [event for event in executed if event.get("after_total_penalty") is not None]
        improving = [
            event for event in feasible
            if int(event["after_total_penalty"]) < int(event["before_total_penalty"])
        ]
        reconstruction_events = [
            event for event in executed if isinstance(event.get("reconstruction"), Mapping)
        ]
        changed = [int(event.get("assignments_changed") or 0) for event in feasible]
        criterion_delta_sums: dict[str, int] = {}
        for event in improving:
            for criterion, delta in (event.get("criterion_delta") or {}).items():
                criterion_delta_sums[str(criterion)] = (
                    criterion_delta_sums.get(str(criterion), 0) + int(delta)
                )
        reasons = [str(event.get("reason", "unspecified")) for event in configured_matching]
        actual = len(executed)
        configured_identity = identity
        if identity not in configured_actions and configured_matching:
            configured_identity = str(configured_matching[0].get("configured_action_identity"))
        action = configured_actions.get(configured_identity)
        initially_applicable = (
            _coverage_action_applicable(action, starting_breakdown)
            if action is not None and starting_breakdown is not None else False
        )
        ever_applicable = initially_applicable or any(
            event.get("action_applicable") is True for event in configured_matching
        )
        if not configured_matching:
            ever_applicable = initially_applicable or bool(actual)
        currently_applicable = (
            _coverage_action_applicable(action, final_breakdown)
            if action is not None else ever_applicable
        )
        exposure_satisfied = actual >= required
        shortfall = max(0, required - actual)
        if exposure_satisfied:
            status, shortfall_reason = "coverage_satisfied", None
        elif not ever_applicable:
            status, shortfall_reason = (
                "never_applicable_in_observed_states", "target criterion absent in every observed state"
            )
        elif not currently_applicable:
            status, shortfall_reason = (
                "previously_applicable_now_inactive",
                "target criterion disappeared after an incumbent improvement",
            )
        elif state.termination_reason == "time_limit":
            status, shortfall_reason = (
                "wall_clock_starved", "search wall-clock budget ended coverage"
            )
        elif state.termination_reason == "evaluation_limit" or any(
            reason in {"evaluation_budget_exhausted", "insufficient_evaluation_budget_for_reconstruction"}
            for reason in reasons
        ):
            status, shortfall_reason = (
                "evaluation_budget_starved", "canonical evaluation budget ended coverage"
            )
        else:
            status, shortfall_reason = (
                "partially_covered", "coverage stage ended before minimum exposure"
            )
        solver_seconds = sum(float((event.get("reconstruction") or {}).get(
            "solver_runtime_seconds", 0.0
        ) or 0.0) for event in reconstruction_events)
        build_seconds = sum(float((event.get("reconstruction") or {}).get(
            "model_build_seconds", 0.0
        ) or 0.0) for event in reconstruction_events)
        sample = matching[0] if matching else {}
        sample_reconstruction = sample.get("reconstruction") or {}
        row = {
            **planned.get(identity, {}),
            "action_identity": identity,
            "role": planned.get(identity, {}).get("role", sample.get("coverage_role")),
            "operator": planned.get(identity, {}).get("operator", sample.get("operator")),
            "size": planned.get(identity, {}).get("size", sample.get("size")),
            "engine": planned.get(identity, {}).get(
                "engine", sample_reconstruction.get("engine", sample.get("engine")),
            ),
            "work_off_policy": planned.get(identity, {}).get(
                "work_off_policy",
                "released" if sample.get("allows_work_off_change") else "locked",
            ),
            "family": planned.get(identity, {}).get(
                "family", sample.get("neighborhood_family"),
            ),
            "radius": planned.get(identity, {}).get(
                "radius", sample.get("local_branching_radius"),
            ),
            "retry_tier": planned.get(identity, {}).get(
                "retry_tier", f"retry_{int(sample.get('retry_index', 0))}",
            ),
            "configured_minimum_attempts": required,
            "required_attempts": required,
            "actual_attempts": actual,
            "ever_applicable": ever_applicable,
            "currently_applicable": currently_applicable,
            "previously_applicable_now_inactive": (
                ever_applicable and not currently_applicable
            ),
            "exposure_satisfied": exposure_satisfied,
            "coverage_shortfall": shortfall,
            "coverage_shortfall_reason": shortfall_reason,
            "scheduler_visits": len(configured_matching) if identity in planned else len(matching),
            "proposals": actual,
            "solver_subproblems": len(reconstruction_events),
            "feasible_candidates": len(feasible),
            "feasible_candidate_count": len(feasible),
            "solver_no_incumbent_count": sum(
                event.get("after_total_penalty") is None for event in reconstruction_events
            ),
            "solver_proven_infeasible_count": sum(
                str((event.get("reconstruction") or {}).get("solver_status", "")).lower()
                == "infeasible" and event.get("after_total_penalty") is None
                for event in reconstruction_events
            ),
            "solver_timeout_or_limit_without_incumbent_count": sum(
                event.get("failure_interpretation")
                == "no_feasible_incumbent_within_configured_solver_limit"
                for event in reconstruction_events
            ),
            "critical_infeasible_candidates": sum(
                event.get("candidate_critical_feasible") is False for event in executed
            ),
            "no_effect_results": sum(
                (event.get("after_total_penalty") is not None and
                 int(event.get("assignments_changed") or 0) == 0) or
                event.get("reason") in {"no_effective_move", "no_shift_level_move", "too_few_nurses"}
                for event in executed
            ),
            "non_improving_results": len(feasible) - len(improving),
            "improving_results": len(improving),
            "canonical_improvement_count": len(improving),
            "accepted_results": sum(bool(event.get("accepted")) for event in executed),
            "runtime_error_count": reasons.count("runtime_error"),
            "cumulative_canonical_gain": sum(
                int(event["before_total_penalty"]) - int(event["after_total_penalty"])
                for event in improving
            ),
            "best_single_gain": max((
                int(event["before_total_penalty"]) - int(event["after_total_penalty"])
                for event in improving
            ), default=0),
            "criterion_delta_sums_on_improving_candidates": criterion_delta_sums,
            "canonical_evaluations_consumed": sum(
                int(event.get("canonical_evaluator_calls", 0)) for event in executed
            ),
            "solver_seconds": solver_seconds,
            "build_seconds": build_seconds,
            "average_changed_assignments": sum(changed) / len(changed) if changed else None,
            "first_state_penalty": (
                int(executed[0]["before_total_penalty"]) if executed else None
            ),
            "last_state_penalty": (
                int(executed[-1]["before_total_penalty"]) if executed else None
            ),
            "observed_target_criteria": sorted({
                str(event.get("targeted_criterion")) for event in executed
                if event.get("targeted_criterion") is not None
            }),
            "observed_neighborhood_families": sorted({
                str(event.get("neighborhood_family")) for event in executed
                if event.get("neighborhood_family") is not None
            }),
            "coverage_status": status,
            "minimum_exposure_met": exposure_satisfied,
            "coverage_failure_reason": shortfall_reason,
            "configured_solver_limits": sorted({
                float(event["configured_solver_time_limit_seconds"])
                for event in matching if event.get("configured_solver_time_limit_seconds") is not None
            }),
            "effective_solver_limits": sorted({
                float(event["effective_solver_time_limit_seconds"])
                for event in matching if event.get("effective_solver_time_limit_seconds") is not None
            }),
            "solver_statuses": sorted({
                str((event.get("reconstruction") or {}).get("solver_status"))
                for event in reconstruction_events
            }),
            "bound_available": any(
                (event.get("reconstruction") or {}).get("internal_model_best_bound") is not None
                for event in reconstruction_events
            ),
            "gap_available": any(
                (event.get("reconstruction") or {}).get("optimality_gap") is not None
                for event in reconstruction_events
            ),
        }
        rows.append(row)

    stages = {}
    for stage_name, stage_events in (
        ("coverage", coverage_events),
        ("exploitation", [event for event in state.events if event.get("phase") != "coverage"]),
    ):
        stages[stage_name] = {
            "attempts": len(stage_events),
            "canonical_evaluations": sum(int(event.get("canonical_evaluator_calls", 0))
                                         for event in stage_events),
            "solver_seconds": sum(float((event.get("reconstruction") or {}).get(
                "solver_runtime_seconds", 0.0
            ) or 0.0) for event in stage_events),
            "build_seconds": sum(float((event.get("reconstruction") or {}).get(
                "model_build_seconds", 0.0
            ) or 0.0) for event in stage_events),
        }
    return {
        "enabled": True,
        "protocol_label": "exploratory_operator_calibration_not_main_400_evaluation_benchmark",
        "mode": state.config.coverage.mode,
        "preflight": preflight,
        "stages": stages,
        "actions": rows,
        "coverage_satisfied_definition": (
            "true when every action with required_attempts > 0 either satisfies its "
            "exposure requirement or was never applicable in any observed state; an "
            "under-covered action that was previously applicable makes the aggregate false"
        ),
        "coverage_satisfied": all(
            bool(row.get("exposure_satisfied")) or not bool(row.get("ever_applicable"))
            for row in rows if int(row.get("configured_minimum_attempts", 0)) > 0
        ),
    }


def _result(state: _SearchState, schedule: list[list[str]], total: int,
            breakdown: dict[str, Any], starting_total: int,
            starting_breakdown: dict[str, Any]) -> StructureSearchResult:
    neighborhood_statistics, accepted_moves = _event_diagnostics(state.events)
    starting_criteria = criterion_penalties(starting_breakdown)
    final_criteria = criterion_penalties(breakdown)
    diagnostics = {
        "algorithm": state.config.algorithm.upper(),
        "calibration_profile": state.config.profile_name,
        "seed": state.config.seed,
        "objective": "custom-additive-v2.1",
        "starting_penalty": starting_total,
        "final_penalty": total,
        "improvement": starting_total - total,
        "starting_tiers": _tier_values(starting_breakdown),
        "final_tiers": _tier_values(breakdown),
        "starting_criterion_penalties": starting_criteria,
        "final_criterion_penalties": final_criteria,
        "criterion_delta": {
            key: int(final_criteria[key]) - int(starting_criteria[key])
            for key in starting_criteria
        },
        "evaluation_count": state.evaluations,
        "evaluation_limit": state.config.evaluation_limit,
        "search_wall_seconds": state.elapsed(),
        "search_time_limit_seconds": state.config.time_limit_seconds,
        "termination_reason": state.termination_reason,
        "neighborhood_attempts": state.attempts,
        "strict_descent_improvements": sum(
            _accepted_canonical_improvement(event) for event in state.events
        ),
        "accepted_shakes": sum(
            event.get("reason") == "temporary_shake_state" for event in state.events
        ),
        "global_best_updates": max(0, len(state.best_history) - 1),
        "reconstruction_calls": state.reconstruction_calls,
        "reconstruction_failures": state.reconstruction_failures,
        "solver_summary": _solver_summary(state.events),
        "solver_phase_seconds": state.solver_seconds,
        "model_build_seconds": state.model_build_seconds,
        "critical_feasible": state.config.critical_feasible,
        "best_so_far_history": state.best_history,
        "neighborhood_statistics": neighborhood_statistics,
        "accepted_move_history": accepted_moves,
        "phase1c_exact_diagnostics": _phase1c_diagnostics(state.events),
        "calibration_diagnostics": _calibration_diagnostics(state.events),
        "operator_coverage": _operator_coverage_diagnostics(
            state, breakdown, starting_breakdown,
        ),
        "configuration": {
            **asdict(state.config),
            "size_profiles": {name: asdict(value) for name, value in state.config.size_profiles.items()},
        },
    }
    return StructureSearchResult(schedule, total, breakdown, diagnostics, state.events)


def run_structure_search(inst: NurseRosteringInstance, incumbent: ScheduleInput,
                         config: StructureSearchConfig) -> StructureSearchResult:
    runners = {
        "vnd": run_vnd,
        "vns": run_vns,
        "fix_and_optimize": run_fix_and_optimize,
        "local_branching": run_local_branching,
        "alns": run_alns,
        "alns_uniform": run_alns,
        "alns_contextual_linucb": run_alns,
        "alns_contextual_greedy": run_alns,
    }
    return runners[config.algorithm](inst, incumbent, config)
