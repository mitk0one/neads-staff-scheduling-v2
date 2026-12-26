"""Native OR-Tools CP-SAT path for the complete additive rostering objective.

Sequence penalties use reified running lengths and element constraints. Fairness
uses exact rational scaling and integer positive parts/squares, not MILP cuts.
Canonical IEEE floating arithmetic can differ at a rounding boundary: every
returned criterion is checked by reconstruction.py and a mismatch raises.
"""
from __future__ import annotations

import math
import time
from fractions import Fraction

from nurse_rostering import evaluator as ev
from milp_optimization.milp_solver import _ceil_scaled, _reachable_workloads


class CPSATSolver:
    def __init__(self, inst, config):
        try:
            from ortools.sat.python import cp_model
        except ImportError as exc:
            raise ImportError("CP-SAT requires the optional ortools dependency; see STRUCTURE_AWARE.md") from exc
        self.cp = cp_model
        self.inst, self.config = inst, config
        self.model = cp_model.CpModel()
        self.costs = {c: [] for cs in ev.TIER_CRITERIA.values() for c in cs}
        self.x, self.work, self.counts, self.minutes, self.weekends = {}, {}, {}, {}, {}
        self.workload_indices = {}

    def integer(self, name, upper):
        # Leave headroom for sums/products and fail explicitly on unsupported domains.
        if not 0 <= upper < 2**60:
            raise ValueError(f"CP-SAT integer domain exceeds supported range: {name} ({upper})")
        return self.model.new_int_var(0, int(upper), name)

    def positive(self, expression, upper, name):
        v = self.integer(name, max(0, upper))
        self.model.add_max_equality(v, [expression, 0])
        return v

    def cost(self, criterion, variable, weight=1):
        self.costs[criterion].append(int(weight) * variable)

    def lookup(self, index, values, name):
        value = self.integer(name, max(values))
        self.model.add_element(index, values, value)
        return value

    def square(self, value, upper, name):
        """Return ``value**2`` using an exact binary-linear formulation.

        OR-Tools 9.14 is the newest release compatible with this project's
        historical NumPy/SciPy stack.  Its native presolver can very rarely
        turn repeated square products into an unsupported ``int_prod`` with
        arity greater than two and abort the whole Python process.  Encoding
        the square as binary-controlled copies of ``value`` is mathematically
        exact and keeps the model in CP-SAT's linear constraint path.
        """
        upper = int(upper)
        square = self.integer(name, upper * upper)
        if upper == 0:
            self.model.add(square == 0)
            return square

        products = []
        bits = []
        for power in range(upper.bit_length()):
            coefficient = 1 << power
            bit = self.model.new_bool_var(f"{name}_bit[{power}]")
            product = self.integer(f"{name}_bit_value[{power}]", upper)
            # product == bit * value, without a native int_prod constraint.
            self.model.add(product <= value)
            self.model.add(product <= upper * bit)
            self.model.add(product >= value - upper * (1 - bit))
            bits.append(coefficient * bit)
            products.append(coefficient * product)
        self.model.add(value == sum(bits))
        self.model.add(square == sum(products))
        return square

    def ceil_ratio(self, numerator, numerator_upper, divisor, name):
        """Return ``ceil(numerator / divisor)`` for a nonnegative expression."""
        divisor = int(divisor)
        result = self.integer(name, (int(numerator_upper) + divisor - 1) // divisor)
        # These two inequalities uniquely select the integer ceiling while
        # avoiding the native int_div presolve path.
        self.model.add(divisor * result >= numerator)
        self.model.add(divisor * result <= numerator + divisor - 1)
        return result

    def _sequence_costs(self, n, member, *, critical_only=False):
        h, m = self.inst.horizon, self.model
        for working in (True, False):
            previous = 0
            for d in range(h):
                active = self.work[n, d] if working else self.work[n, d].Not()
                length = self.integer(f"run[{n},{d},{working}]", d + 1)
                m.add(length == previous + 1).only_enforce_if(active)
                m.add(length == 0).only_enforce_if(active.Not())
                completed = self.integer(f"completed[{n},{d},{working}]", d + 1)
                if d == h - 1:
                    m.add(completed == length)
                else:
                    following = self.work[n, d + 1] if working else self.work[n, d + 1].Not()
                    m.add(completed == 0).only_enforce_if(following)
                    m.add(completed == length).only_enforce_if(following.Not())
                if working and member.max_consec_shifts is not None:
                    maximum = int(member.max_consec_shifts)
                    values = [0 if k <= maximum else ev.P_MAX_CONSEC_WORK_FIRST_EXTRA_DAY * (2**(k - maximum) - 1)
                              for k in range(d + 2)]
                    self.cost("max_consecutive_work", self.lookup(completed, values, f"max_run[{n},{d}]"))
                minimum = member.min_consec_shifts if working else member.min_consec_days_off
                if not critical_only and minimum is not None and minimum > 0 and d < h - 1:
                    # Start at day zero and end at horizon are censored, exactly as evaluated.
                    weight = ev.P_MIN_CONSEC_WORK_PER_MISSING_DAY if working else ev.P_MIN_CONSEC_OFF_PER_MISSING_DAY
                    values = [weight * max(0, minimum - k) if 0 < k < d + 1 else 0 for k in range(d + 2)]
                    self.cost("min_consecutive_work" if working else "min_consecutive_off",
                              self.lookup(completed, values, f"min_run[{n},{d},{working}]"))
                previous = length

    def _fairness(self):
        inst, m = self.inst, self.model
        h, nurses = inst.horizon, list(inst.nurse_ids)
        workday = ev.reference_workday_minutes(inst)
        targets, minima, maxima = {}, {}, {}
        for n in nurses:
            member = inst.staff[n]
            minima[n] = int(member.min_total_minutes or 0)
            maxima[n] = int(member.max_total_minutes if member.max_total_minutes is not None else minima[n])
            targets[n] = Fraction(minima[n] + maxima[n], 2)

        def shares(eligible):
            denominator = sum(targets[n] for n in eligible)
            return {n: (targets[n] / denominator if denominator else Fraction(1, len(eligible)))
                    if n in eligible else Fraction(0) for n in nurses}

        undesirable = [s for s in ev.FAIRNESS_UNDESIRABLE_SHIFTS if s in inst.shifts]
        shift_shares = {s: shares([n for n in nurses if inst.staff[n].max_shifts[s] is None
                                  or inst.staff[n].max_shifts[s] > 0]) for s in undesirable}
        weekend_shares = shares([n for n in nurses if inst.staff[n].max_weekends is None or inst.staff[n].max_weekends > 0])
        total_counts = {s: sum(self.counts[n, s] for n in nurses) for s in undesirable}
        total_weekends = sum(self.weekends.values())
        max_weekends = len(range(0, h, 7))
        for n in nurses:
            threshold = Fraction(str(inst.staff[n].fairness_threshold))
            weekend_weight = Fraction(str(ev.FAIRNESS_WEEKEND_BURDEN))
            deviations = [abs(Fraction(min(max(v, minima[n]), maxima[n])) - targets[n]) / workday
                          for v in self.workload_levels]
            denominators = [threshold.denominator, weekend_weight.denominator]
            denominators += [v.denominator for v in deviations]
            denominators += [shift_shares[s][n].denominator for s in undesirable]
            denominators += [(weekend_weight * weekend_shares[n]).denominator]
            scale = math.lcm(*denominators)
            # Use reduced fractions at reachable workloads. Scaling by 2*workday
            # blindly inflates square domains even for equal-duration shifts.
            deviation_values = [int(v * scale) for v in deviations]
            burden = self.lookup(self.workload_indices[n], deviation_values, f"fair_deviation[{n}]")
            max_burden = max(deviation_values)
            for s in undesirable:
                share = shift_shares[s][n]
                excess = self.positive(scale * self.counts[n, s] - int(scale * share) * total_counts[s],
                                       scale * h, f"fair_shift[{n},{s}]")
                burden += excess
                max_burden += scale * h
            weekend_excess = self.positive(int(scale * weekend_weight) * self.weekends[n]
                                           - int(scale * weekend_weight * weekend_shares[n]) * total_weekends,
                                           int(scale * weekend_weight) * max_weekends, f"fair_weekend[{n}]")
            burden += weekend_excess
            max_burden += int(scale * weekend_weight) * max_weekends
            upper = max(0, max_burden - int(scale * threshold))
            excess = self.positive(burden - int(scale * threshold), upper, f"fair_excess[{n}]")
            divisor = scale * scale
            square_upper = upper * upper
            numerator_upper = ev.P_FAIRNESS_EXCESS_SQUARED * square_upper
            # Guard the complete ratio as well as the square's domain.
            if numerator_upper + divisor - 1 >= 2**60:
                raise ValueError("CP-SAT fairness rational scale exceeds safe integer range; no approximation applied")
            square = self.square(excess, upper, f"fair_square[{n}]")
            penalty = self.ceil_ratio(
                ev.P_FAIRNESS_EXCESS_SQUARED * square,
                numerator_upper,
                divisor,
                f"fair_penalty[{n}]",
            )
            self.cost("fairness", penalty)

    def _build(self, request, rows, free):
        inst, m = self.inst, self.model
        critical_only = self.config.objective_scope == "critical_feasibility"
        if critical_only and not request.critical_feasible:
            raise ValueError(
                "critical_feasibility objective_scope requires critical_feasible=True"
            )
        h, nurses, shifts = inst.horizon, list(inst.nurse_ids), list(inst.shifts)
        options = [ev.OFF_SHIFT, *shifts]
        for i, n in enumerate(nurses):
            for d in range(h):
                for s in options:
                    self.x[n, d, s] = m.new_bool_var(f"x[{n},{d},{s}]")
                m.add_exactly_one([self.x[n, d, s] for s in options])
                self.work[n, d] = self.x[n, d, ev.OFF_SHIFT].Not()
                if rows is not None:
                    for s in options:
                        m.add_hint(self.x[n, d, s], int(s == rows[i][d]))
                    if (n, d) not in free:
                        m.add(self.x[n, d, rows[i][d]] == 1)
                else:
                    # A deterministic, cheap partial hint gives standalone solves
                    # a starting assignment; it never fixes or substitutes a roster.
                    for s in options:
                        m.add_hint(self.x[n, d, s], int(s == ev.OFF_SHIFT))
                if (n, d) in request.work_off:
                    m.add(self.work[n, d] == int(request.work_off[n, d]))
        if request.max_changes is not None:
            m.add(sum(1 - self.x[n, d, rows[i][d]] for i, n in enumerate(nurses) for d in range(h)) <= request.max_changes)
        for d in range(h):
            for s in shifts:
                actual = sum(self.x[n, d, s] for n in nurses)
                required = inst.cover[d, s].required
                self.cost("understaffing", self.positive(required - actual, required, f"under[{d},{s}]"), ev.P_UNDERSTAFF_PER_MISSING_NURSE)
                if not critical_only:
                    self.cost("overstaffing", self.positive(actual - required, len(nurses), f"over[{d},{s}]"), ev.P_OVERSTAFF_PER_EXTRA_NURSE)
        if not critical_only:
            for r in inst.shift_on_requests:
                self.cost("preferences", 1 - self.x[r.nurse, r.day, r.shift], r.weight * ev.PREFERENCE_MULT)
            for r in inst.shift_off_requests:
                self.cost("preferences", self.x[r.nurse, r.day, r.shift], r.weight * ev.PREFERENCE_MULT)

        levels = _reachable_workloads(h, (s.length for s in inst.shifts.values()))
        self.workload_levels = levels
        workday = ev.reference_workday_minutes(inst)
        for n in nurses:
            member = inst.staff[n]
            for s in shifts:
                count = self.integer(f"count[{n},{s}]", h)
                m.add(count == sum(self.x[n, d, s] for d in range(h)))
                self.counts[n, s] = count
                maximum = member.max_shifts[s]
                if maximum == 0:
                    self.cost("ineligible_shifts", count, ev.P_INELIGIBLE_SHIFT)
                elif maximum is not None and not critical_only:
                    self.cost("type_quota", self.positive(count - maximum, h, f"quota[{n},{s}]"), ev.P_TYPE_QUOTA_PER_EXTRA_SHIFT)
            for d in inst.days_off.get(n, set()):
                self.cost("mandatory_days_off", self.work[n, d], ev.P_DAYS_OFF_VIOLATED)
            for d in range(h - 1):
                for s in shifts:
                    for following in inst.shifts[s].forbidden_next:
                        pair = m.new_bool_var(f"forbidden[{n},{d},{s},{following}]")
                        m.add_min_equality(pair, [self.x[n, d, s], self.x[n, d + 1, following]])
                        self.cost("forbidden_successions", pair, ev.P_FORBIDDEN_SUCCESSION)
            self._sequence_costs(n, member, critical_only=critical_only)
            if not critical_only:
                weekends = []
                for start in range(0, h, 7):
                    weekend = m.new_bool_var(f"weekend[{n},{start}]")
                    m.add_max_equality(weekend, [0, *[self.work[n, d] for d in (start + 5, start + 6) if d < h]])
                    weekends.append(weekend)
                self.weekends[n] = self.integer(f"weekend_count[{n}]", len(weekends))
                m.add(self.weekends[n] == sum(weekends))
                if member.max_weekends is not None:
                    self.cost("max_weekends", self.positive(self.weekends[n] - member.max_weekends, len(weekends), f"weekend_extra[{n}]"), ev.P_WEEKENDS_PER_EXTRA_WEEKEND)
            minutes = self.integer(f"minutes[{n}]", max(levels))
            m.add(minutes == sum(inst.shifts[s].length * self.counts[n, s] for s in shifts))
            self.minutes[n] = minutes
            index = self.integer(f"workload_index[{n}]", len(levels) - 1)
            self.workload_indices[n] = index
            m.add_element(index, levels, minutes)
            for criterion, limit, rate, sign in (
                ("min_workload", member.min_total_minutes, ev.P_MIN_WORKLOAD_PER_WORKDAY, -1),
                ("max_workload", member.max_total_minutes, ev.P_MAX_WORKLOAD_PER_WORKDAY, 1),
            ):
                if limit is not None and (not critical_only or criterion == "max_workload"):
                    self.cost(criterion, self.lookup(index, [_ceil_scaled(sign * (v - limit), rate, workday) for v in levels], f"{criterion}[{n}]"))
        if not critical_only:
            self._fairness()
        if request.critical_feasible:
            for c in ev.TIER_CRITERIA["critical"]:
                m.add(sum(self.costs[c]) == 0)
        if not critical_only:
            m.minimize(sum(term for terms in self.costs.values() for term in terms))

    def solve(self, request, rows, free):
        started = time.perf_counter()
        self._build(request, rows, free)
        validation_error = self.model.validate()
        if validation_error:
            raise ValueError(f"CP-SAT model is unsupported/invalid: {validation_error}")
        build_seconds = time.perf_counter() - started
        solver = self.cp.CpSolver()
        solver.parameters.max_time_in_seconds = self.config.time_limit_seconds
        solver.parameters.num_search_workers = self.config.workers
        solver.parameters.random_seed = self.config.seed
        solver.parameters.relative_gap_limit = self.config.relative_gap
        if self.config.max_deterministic_time is not None:
            solver.parameters.max_deterministic_time = self.config.max_deterministic_time
        status = solver.solve(self.model)
        success = status in (self.cp.OPTIMAL, self.cp.FEASIBLE)
        critical_only = self.config.objective_scope == "critical_feasibility"
        objective = solver.objective_value if success and not critical_only else None
        bound = (
            solver.best_objective_bound
            if not critical_only and status != self.cp.MODEL_INVALID else None
        )
        diagnostics = {
            "solver_status": (
                "feasible" if critical_only and success
                else solver.status_name(status).lower()
            ),
            "solver_message": solver.solution_info(),
            "model_objective": objective, "best_bound": bound,
            "optimality_proven": (
                success and not critical_only and abs(objective - bound) < 1e-6
            ),
            "optimality_gap": (
                None if not success or critical_only
                else max(0.0, (objective - bound) / max(abs(objective), 1))
            ),
            "best_bound_valid": None if not success or bound is None else bound <= objective + 1e-6,
            "proof_scope": (
                "internal_model_under_request_restrictions"
                if success and not critical_only and abs(objective - bound) < 1e-6
                else "none"
            ),
            "solver_phase_seconds": solver.wall_time, "build_seconds": build_seconds,
            "build_and_solve_seconds": time.perf_counter() - started,
            "deterministic_time": solver.response_proto.deterministic_time,
            "branches": solver.num_branches, "conflicts": solver.num_conflicts,
            "objective_translation": (
                "critical_constraints_only_with_postsolve_canonical_scoring"
                if critical_only
                else "integer_rational_all_criteria_with_canonical_equality_check"
            ),
            "fairness_encoding": (
                "omitted_for_critical_feasibility"
                if critical_only
                else "exact_binary_linear_square_and_integer_ceiling"
            ),
            "seed_applied": True,
            "hint_source": "input_roster" if rows is not None else "all_off_assignment_hint",
        }
        if not success:
            return None, diagnostics
        schedule = [[next(s for s in [ev.OFF_SHIFT, *self.inst.shifts] if solver.value(self.x[n, d, s]))
                     for d in range(self.inst.horizon)] for n in self.inst.nurse_ids]
        if critical_only:
            diagnostics["model_critical_penalties"] = {
                c: sum(solver.value(term) for term in self.costs[c])
                for c in ev.TIER_CRITERIA["critical"]
            }
        else:
            diagnostics["model_criterion_penalties"] = {
                c: sum(solver.value(term) for term in terms)
                for c, terms in self.costs.items()
            }
        return schedule, diagnostics
