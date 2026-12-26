from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping

from milp_optimization import MILPConfig, MILPSolver
from nurse_rostering.evaluator import (
    OFF_SHIFT, SCORING_MODEL_VERSION, TIER_CRITERIA, ScheduleInput, evaluate, validate_schedule,
)
from nurse_rostering.instance import NurseRosteringInstance
from .representation import Cell, WorkOffView, region


def criterion_penalties(breakdown: Mapping[str, Any]) -> dict[str, int]:
    """All criteria, including zeros, for later operator/controller feedback."""
    return {c: int(breakdown[c]) for cs in TIER_CRITERIA.values() for c in cs}


@dataclass(frozen=True)
class ReconstructionConfig:
    engine: Literal["milp", "cp_sat"] = "milp"
    objective_scope: Literal["canonical", "critical_feasibility"] = "canonical"
    time_limit_seconds: float = 30.0
    seed: int = 0
    workers: int = 1
    relative_gap: float = 0.0
    max_fairness_refinements: int = 100
    # CP-SAT deterministic effort limit; seconds remain an independent safety cap.
    max_deterministic_time: float | None = None

    def __post_init__(self) -> None:
        if self.engine not in ("milp", "cp_sat"):
            raise ValueError("engine must be milp or cp_sat")
        if self.objective_scope not in ("canonical", "critical_feasibility"):
            raise ValueError("objective_scope must be canonical or critical_feasibility")
        if self.objective_scope == "critical_feasibility" and self.engine != "cp_sat":
            raise ValueError("critical_feasibility objective_scope requires CP-SAT")
        if not math.isfinite(self.time_limit_seconds) or self.time_limit_seconds <= 0:
            raise ValueError("time_limit_seconds must be finite and positive")
        if not math.isfinite(self.relative_gap) or self.relative_gap < 0:
            raise ValueError("relative_gap must be finite and nonnegative")
        if type(self.workers) is not int or self.workers < 1:
            raise ValueError("workers must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("seed must be a nonnegative signed 32-bit integer")
        if type(self.max_fairness_refinements) is not int or self.max_fairness_refinements < 0:
            raise ValueError("max_fairness_refinements must be nonnegative")
        if self.max_deterministic_time is not None:
            if self.engine != "cp_sat" or not math.isfinite(self.max_deterministic_time) or self.max_deterministic_time <= 0:
                raise ValueError("max_deterministic_time requires CP-SAT and a positive finite value")


@dataclass(frozen=True)
class ReconstructionRequest:
    incumbent: ScheduleInput | None = None
    # None frees everything; an empty set fixes everything. Nurse IDs, zero-based days.
    modifiable: frozenset[Cell] | None = None
    work_off: Mapping[Cell, bool] = field(default_factory=dict)
    critical_feasible: bool = False
    max_changes: int | None = None
    objective: str = SCORING_MODEL_VERSION

    def normalized(self, inst: NurseRosteringInstance):
        if self.objective != SCORING_MODEL_VERSION:
            raise ValueError("reconstruction currently supports only the complete canonical objective")
        if type(self.critical_feasible) is not bool:
            raise ValueError("critical_feasible must be boolean")
        all_cells = region(inst)
        free = all_cells if self.modifiable is None else frozenset(self.modifiable)
        for cell in free | set(self.work_off):
            if (not isinstance(cell, tuple) or len(cell) != 2 or type(cell[1]) is not int
                    or cell not in all_cells):
                raise ValueError(f"invalid reconstruction cell: {cell!r}")
        if any(type(v) is not bool for v in self.work_off.values()):
            raise ValueError("Work/Off locks must be boolean")
        rows = None if self.incumbent is None else validate_schedule(self.incumbent, inst)
        if rows is None and (free != all_cells or self.max_changes is not None):
            raise ValueError("fixed assignments and change limits require an incumbent")
        if self.max_changes is not None and (type(self.max_changes) is not int or self.max_changes < 0):
            raise ValueError("max_changes must be a nonnegative integer")
        if rows is not None:
            for i, n in enumerate(inst.nurse_ids):
                for d in range(inst.horizon):
                    if (n, d) not in free and (n, d) in self.work_off:
                        if (rows[i][d] != OFF_SHIFT) != self.work_off[n, d]:
                            raise ValueError("Work/Off lock conflicts with a fixed assignment")
        return rows, free


@dataclass
class ReconstructionResult:
    schedule: list[list[str]] | None
    total_penalty: int | None
    breakdown: dict[str, Any] | None
    diagnostics: dict[str, Any]

    @property
    def success(self) -> bool:
        return self.schedule is not None


class _RestrictedMILP(MILPSolver):
    """Reuse the exact formulation and refinement loop without changing historical paths."""

    def __init__(self, inst, request, rows, free, **kwargs):
        super().__init__(inst, **kwargs)
        self.request, self.rows, self.free = request, rows, free

    def _build_model(self, fixed_schedule):
        started = time.perf_counter()
        model = super()._build_model(fixed_schedule)
        retained = {}
        for i, n in enumerate(self.inst.nurse_ids):
            for d in range(self.inst.horizon):
                if self.rows is not None:
                    x = self._x[i, d, self.rows[i][d]]
                    retained[x] = 1.0
                    if (n, d) not in self.free:
                        model.equality({x: 1.0}, 1.0)
                if (n, d) in self.request.work_off:
                    model.equality({self._x[i, d, OFF_SHIFT]: 1.0},
                                   float(not self.request.work_off[n, d]))
        if self.request.max_changes is not None:
            model.constraint(retained, lower=len(retained) - self.request.max_changes)
        if self.request.critical_feasible:
            for c in TIER_CRITERIA["critical"]:
                model.equality(model.criterion_objective[c], 0.0)
        self.build_seconds = time.perf_counter() - started
        return model


def reconstruct(inst: NurseRosteringInstance, request: ReconstructionRequest | None = None,
                config: ReconstructionConfig | None = None) -> ReconstructionResult:
    """Optimize all canonical criteria over a restricted roster; never auto-accept.

    Infeasible/time-limited calls without an incumbent solution return schedule=None.
    Invalid input, missing dependencies and objective mismatches raise exceptions.
    The caller decides whether to accept a returned candidate using canonical scores.
    """
    started = time.perf_counter()
    request, config = request or ReconstructionRequest(), config or ReconstructionConfig()
    if not getattr(inst, "_validated", False):
        inst.validate()
    rows, free = request.normalized(inst)
    calls = 0
    history = []

    def score(schedule, instance, return_breakdown=False):
        nonlocal calls
        calls += 1
        total, breakdown = evaluate(schedule, instance, True)
        if not history or total < history[-1]["total_penalty"]:
            history.append({"evaluation_count": calls, "elapsed_seconds": time.perf_counter() - started,
                            "total_penalty": total, "criterion_penalties": criterion_penalties(breakdown)})
        return (total, breakdown) if return_breakdown else total

    before = None if rows is None else score(rows, inst, True)
    diagnostics = {"engine": config.engine, "configuration": asdict(config), "objective": request.objective,
                   "critical_feasible": request.critical_feasible, "max_changes": request.max_changes,
                   "modifiable_cells": [list(c) for c in sorted(free)], "modifiable_size": len(free),
                   "work_off_locks": [[n, d, v] for (n, d), v in sorted(request.work_off.items())],
                   "reconstruction_calls": 1}
    total_cells = len(inst.nurse_ids) * inst.horizon
    fixed_assignment_size = 0 if rows is None else total_cells - len(free)
    assignment_decisions_unrestricted = (
        fixed_assignment_size == 0
        and not request.work_off
        and request.max_changes is None
    )
    diagnostics["restriction_summary"] = {
        "total_cells": total_cells,
        "modifiable_cells": len(free),
        "fixed_assignment_cells": fixed_assignment_size,
        "work_off_locked_cells": len(request.work_off),
        "assignment_decisions_unrestricted": assignment_decisions_unrestricted,
        "critical_feasibility_restriction": request.critical_feasible,
    }
    if config.engine == "milp":
        solver = _RestrictedMILP(inst, request, rows, free, evaluate_fn=score, config=MILPConfig(
            time_limit_seconds=config.time_limit_seconds, mip_rel_gap=config.relative_gap,
            max_fairness_refinements=config.max_fairness_refinements))
        solve_started = time.perf_counter()
        try:
            result = solver.solve()
        except RuntimeError as exc:
            if not str(exc).startswith("MILP produced no feasible roster"):
                raise
            schedule = None
            diagnostics.update(solver_status="infeasible" if "(infeasible)" in str(exc) else "no_solution",
                               solver_message=str(exc), optimality_proven=False)
        else:
            schedule = result.schedule
            diagnostics.update({k: getattr(result, k) for k in (
                "solver_status", "solver_message", "optimality_proven", "optimality_gap", "best_bound",
                "model_objective", "mip_node_count", "fairness_refinements", "model_criterion_penalties",
                "objective_audit", "best_bound_valid", "proof_scope",
                "returned_schedule_matches_last_model_incumbent")})
            diagnostics["solver_phase_seconds"] = result.runtime_seconds
            if config.relative_gap > 0 and result.optimality_proven and result.total_penalty > 0:
                # The historical loop treats HiGHS status 0 as proof and replaces
                # its bound. With a requested relative gap this is not a proof.
                # Preserve that implementation; conservatively qualify new records.
                diagnostics.update(optimality_proven=False, best_bound=None, optimality_gap=None,
                                   solver_status="gap_tolerance_reached",
                                   proof_status_note="historical MILP adapter cannot recover the raw bound after relative-gap termination")
        diagnostics["build_and_solve_seconds"] = time.perf_counter() - solve_started
        diagnostics["build_seconds"] = solver.build_seconds
        diagnostics.setdefault("solver_phase_seconds", diagnostics["build_and_solve_seconds"] - solver.build_seconds)
        diagnostics["objective_translation"] = "existing_exact_milp_with_fairness_outer_approximation"
        diagnostics["model_objective_scope"] = "last solver incumbent; may differ from returned canonical best if unproven"
        diagnostics["seed_applied"] = False  # SciPy's public milp API does not expose a seed.
    else:
        from .cp_sat import CPSATSolver
        schedule, engine_diagnostics = CPSATSolver(inst, config).solve(request, rows, free)
        diagnostics.update(engine_diagnostics)

    total, breakdown = (None, None) if schedule is None else score(schedule, inst, True)
    if schedule is not None:
        for i, n in enumerate(inst.nurse_ids):
            for d, shift in enumerate(schedule[i]):
                if rows is not None and (n, d) not in free and shift != rows[i][d]:
                    raise RuntimeError("solver changed a fixed assignment")
                if (n, d) in request.work_off and (shift != OFF_SHIFT) != request.work_off[n, d]:
                    raise RuntimeError("solver violated a Work/Off lock")
        changes = None if rows is None else sum(a != b for r, s in zip(rows, schedule) for a, b in zip(r, s))
        if request.max_changes is not None and changes > request.max_changes:
            raise RuntimeError("solver exceeded the assignment change limit")
        if request.critical_feasible and breakdown["_tiers"]["critical"] != 0:
            raise RuntimeError("solver violated requested Critical feasibility")
        modeled = diagnostics.get("model_criterion_penalties", {})
        if modeled and modeled != criterion_penalties(breakdown):
            raise RuntimeError(f"internal objective differs from canonical criterion penalties: {modeled} vs {criterion_penalties(breakdown)}")
        diagnostics["changed_assignments"] = changes
        canonical_criteria = criterion_penalties(breakdown)
        model_objective = diagnostics.get("model_objective")
        objective_matches = (
            bool(modeled)
            and modeled == canonical_criteria
            and model_objective is not None
            and math.isclose(float(model_objective), float(total), abs_tol=1e-5)
        )
        diagnostics.update(
            canonical_returned_penalty=total,
            canonical_returned_criterion_penalties=canonical_criteria,
            internal_model_objective=model_objective,
            internal_model_best_bound=diagnostics.get("best_bound"),
            internal_model_objective_matches_canonical_returned=objective_matches,
            internal_model_bound_scope="internal objective under the request restrictions",
            canonical_optimality_proven=bool(
                diagnostics.get("optimality_proven") and objective_matches
            ),
            canonical_proof_scope=(
                "complete canonical objective under the request restrictions"
                if diagnostics.get("optimality_proven") and objective_matches
                else "none"
            ),
        )
        diagnostics.setdefault("objective_audit", [{
            "refinement_iteration": 0,
            "solver_status": diagnostics.get("solver_status"),
            "internal_model_objective": model_objective,
            "internal_model_bound": diagnostics.get("best_bound"),
            "canonical_penalty": total,
            "internal_model_criterion_penalties": modeled,
            "canonical_criterion_penalties": canonical_criteria,
            "criterion_objective_matches_canonical": objective_matches,
        }])
        if diagnostics.get("optimality_proven") and not objective_matches:
            raise RuntimeError(
                "solver claimed optimality but its internal objective does not match "
                "the returned canonical schedule"
            )
    diagnostics.update(success=schedule is not None, evaluation_count=calls, best_so_far_history=history,
                       wall_clock_seconds=time.perf_counter() - started,
                       before_criterion_penalties=None if before is None else criterion_penalties(before[1]),
                       after_criterion_penalties=None if breakdown is None else criterion_penalties(breakdown),
                       before_total_penalty=None if before is None else before[0], after_total_penalty=total)
    return ReconstructionResult(schedule, total, breakdown, diagnostics)


def accept_if_improves(inst: NurseRosteringInstance, incumbent: ScheduleInput,
                       candidate: ReconstructionResult, *,
                       require_critical_feasible: bool = False) -> ReconstructionResult:
    """Apply strict improvement using fresh canonical scores, outside reconstruction.

    Other search methods remain free to apply their own acceptance policies to the
    candidate returned by :func:`reconstruct`.
    """
    incumbent_rows = validate_schedule(incumbent, inst)
    incumbent_total, incumbent_breakdown = evaluate(incumbent_rows, inst, True)
    incumbent_allowed = (
        not require_critical_feasible
        or incumbent_breakdown["_tiers"]["critical"] == 0
    )
    candidate_total = None
    candidate_breakdown = None
    if candidate.success:
        candidate_rows = validate_schedule(candidate.schedule, inst)
        candidate_total, candidate_breakdown = evaluate(candidate_rows, inst, True)
        if candidate.total_penalty != candidate_total:
            raise RuntimeError("candidate reconstruction score differs from canonical acceptance rescore")
    else:
        candidate_rows = None

    candidate_allowed = (
        candidate_rows is not None
        and (
            not require_critical_feasible
            or candidate_breakdown["_tiers"]["critical"] == 0
        )
    )
    accepted = bool(
        candidate_allowed
        and (not incumbent_allowed or candidate_total < incumbent_total)
    )
    if accepted:
        selected_rows, selected_total, selected_breakdown = (
            candidate_rows, candidate_total, candidate_breakdown
        )
        reason = "critical_feasibility_restored" if not incumbent_allowed else "canonical_improvement"
        selected_source = "candidate"
    elif incumbent_allowed:
        selected_rows, selected_total, selected_breakdown = (
            incumbent_rows, incumbent_total, incumbent_breakdown
        )
        reason = (
            "candidate_failed" if candidate_rows is None
            else "candidate_critical_infeasible" if not candidate_allowed
            else "canonical_not_improved"
        )
        selected_source = "incumbent"
    else:
        selected_rows = selected_total = selected_breakdown = None
        reason = "no_critical_feasible_schedule"
        selected_source = "none"

    incumbent_criteria = criterion_penalties(incumbent_breakdown)
    candidate_criteria = (
        None if candidate_breakdown is None else criterion_penalties(candidate_breakdown)
    )
    decision = {
        "policy": "strict_canonical_improvement",
        "accepted": accepted,
        "reason": reason,
        "selected_source": selected_source,
        "critical_feasibility_required": require_critical_feasible,
        "incumbent_penalty": incumbent_total,
        "candidate_penalty": candidate_total,
        "penalty_delta_candidate_minus_incumbent": (
            None if candidate_total is None else candidate_total - incumbent_total
        ),
        "incumbent_criterion_penalties": incumbent_criteria,
        "candidate_criterion_penalties": candidate_criteria,
        "criterion_delta_candidate_minus_incumbent": (
            None if candidate_criteria is None else {
                key: candidate_criteria[key] - incumbent_criteria[key]
                for key in incumbent_criteria
            }
        ),
        "canonical_evaluation_count": 1 + int(candidate_rows is not None),
    }
    diagnostics = dict(candidate.diagnostics)
    diagnostics["candidate_internal_model_objective_matches_canonical"] = diagnostics.get(
        "internal_model_objective_matches_canonical_returned"
    )
    diagnostics["canonical_acceptance"] = decision
    diagnostics["canonical_returned_penalty"] = selected_total
    diagnostics["canonical_returned_criterion_penalties"] = (
        None if selected_breakdown is None else criterion_penalties(selected_breakdown)
    )
    diagnostics["internal_model_objective_matches_canonical_returned"] = (
        diagnostics.get("candidate_internal_model_objective_matches_canonical")
        if accepted else None
    )
    diagnostics["canonical_optimality_proven"] = bool(
        accepted and diagnostics.get("canonical_optimality_proven")
    )
    diagnostics["canonical_proof_scope"] = (
        diagnostics.get("canonical_proof_scope", "none") if accepted else "none"
    )
    diagnostics["changed_assignments"] = (
        None if selected_rows is None
        else sum(a != b for left, right in zip(incumbent_rows, selected_rows)
                 for a, b in zip(left, right))
    )
    return ReconstructionResult(
        selected_rows, selected_total, selected_breakdown, diagnostics
    )


def assign_then_release(inst: NurseRosteringInstance, incumbent: ScheduleInput,
                        config: ReconstructionConfig, *, modifiable: frozenset[Cell] | None = None,
                        release: frozenset[Cell] | None = None,
                        critical_feasible: bool = False) -> tuple[ReconstructionResult, list[ReconstructionResult]]:
    """Two reconstruction calls: assign shifts under the input structure, then free it.

    Release only selected structural cells, keeping other locks and fixed assignments.
    Each stage gets config.time_limit_seconds. Choose by complete canonical penalty;
    no criterion-specific neighborhood or search algorithm is introduced here.
    """
    original = validate_schedule(incumbent, inst)
    free = region(inst) if modifiable is None else frozenset(modifiable)
    released = free if release is None else frozenset(release)
    if not released <= free:
        raise ValueError("released structural cells must be modifiable")
    locks = WorkOffView.from_roster(original, inst).locks(inst)
    first = reconstruct(inst, ReconstructionRequest(original, free, locks,
                                                     critical_feasible=critical_feasible), config)
    second = reconstruct(inst, ReconstructionRequest(
        first.schedule if first.success else original, free,
        {c: v for c, v in locks.items() if c not in released}, critical_feasible=critical_feasible), config)
    candidates = [r for r in (first, second) if r.success]
    proposed = min(candidates, key=lambda r: r.total_penalty) if candidates else second
    best = accept_if_improves(
        inst, original, proposed,
        require_critical_feasible=critical_feasible,
    )
    acceptance = best.diagnostics["canonical_acceptance"]
    second.diagnostics["canonical_acceptance"] = acceptance
    second.diagnostics["acceptance_evaluation_count"] = acceptance["canonical_evaluation_count"]
    second.diagnostics["feedback_released_cells"] = [list(c) for c in sorted(released)]
    second.diagnostics["feedback_release_summary"] = {
        "released_cells": len(released),
        "modifiable_cells": len(free),
        "release_scope": (
            "none" if not released
            else "all_modifiable" if released == free
            else "selected"
        ),
        "all_roster_cells_released": released == region(inst),
        "second_stage_assignment_decisions_unrestricted": second.diagnostics.get(
            "restriction_summary", {}
        ).get("assignment_decisions_unrestricted", False),
    }
    return best, [first, second]
