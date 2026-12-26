"""Controller abstractions and configuration for structure-aware ALNS."""
from __future__ import annotations

import hashlib
import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np


PRIMARY_CONTEXT_FEATURES: tuple[str, ...] = (
    "bias",
    "total_penalty_over_initial",
    "contract_over_initial",
    "fairness_over_initial",
    "soft_over_initial",
    "current_best_gap_over_initial",
    "evaluation_fraction_used",
    "wall_clock_fraction_used",
    "attempts_since_best_scaled",
    "recent_improvement_rate",
    "recent_acceptance_rate",
    "temperature_over_initial",
    "min_consecutive_off_over_initial",
    "min_consecutive_work_over_initial",
    "max_weekends_over_initial",
    "type_quota_over_initial",
    "preferences_over_initial",
    "fairness_active",
)

NON_CRITERION_CONTEXT_FEATURES: tuple[str, ...] = PRIMARY_CONTEXT_FEATURES[:12]


@dataclass(frozen=True)
class ContextualLinUCBConfig:
    """Frozen online-only parameters for the disjoint linear contextual baseline."""

    alpha: float = 1.0
    regularization: float = 1.0
    reward_scale: float = 0.02
    failure_reward: float = 0.0
    attempts_since_best_scale: float = 20.0
    normalized_penalty_clip: float = 2.0
    tie_tolerance: float = 1e-12
    feature_set: str = "primary"
    reward_mode: str = "normalized_gain"

    def __post_init__(self) -> None:
        finite = {
            "alpha": self.alpha,
            "regularization": self.regularization,
            "reward_scale": self.reward_scale,
            "failure_reward": self.failure_reward,
            "attempts_since_best_scale": self.attempts_since_best_scale,
            "normalized_penalty_clip": self.normalized_penalty_clip,
            "tie_tolerance": self.tie_tolerance,
        }
        if any(not isinstance(value, (int, float)) or not math.isfinite(value)
               for value in finite.values()):
            raise ValueError("contextual LinUCB parameters must be finite numbers")
        if self.alpha < 0:
            raise ValueError("alns.contextual.alpha must be nonnegative")
        if self.regularization <= 0:
            raise ValueError("alns.contextual.lambda must be positive")
        if self.reward_scale <= 0:
            raise ValueError("alns.contextual.reward_scale must be positive")
        if self.failure_reward > 0:
            raise ValueError("alns.contextual.failure_reward must be non-positive")
        if self.attempts_since_best_scale <= 0:
            raise ValueError("alns.contextual.attempts_since_best_scale must be positive")
        if self.normalized_penalty_clip <= 0:
            raise ValueError("alns.contextual.normalized_penalty_clip must be positive")
        if self.tie_tolerance < 0:
            raise ValueError("alns.contextual.tie_tolerance must be nonnegative")
        if self.feature_set not in {"primary", "without_criteria"}:
            raise ValueError("alns.contextual.feature_set must be primary or without_criteria")
        if self.reward_mode not in {"normalized_gain", "categorical"}:
            raise ValueError("alns.contextual.reward_mode must be normalized_gain or categorical")

    @property
    def feature_names(self) -> tuple[str, ...]:
        return (
            PRIMARY_CONTEXT_FEATURES
            if self.feature_set == "primary" else NON_CRITERION_CONTEXT_FEATURES
        )


@dataclass(frozen=True)
class ALNSConfig:
    """Visible adaptive-selection and simulated-annealing parameters."""

    selector: str = "adaptive_weight"
    initial_weight: float = 1.0
    minimum_weight: float = 0.05
    weight_overrides: Mapping[str, float] = field(default_factory=dict)
    segment_length: int = 20
    reaction_factor: float = 0.2
    rewards: Mapping[str, float] = field(default_factory=lambda: {
        "new_global_best": 8.0,
        "accepted_current_improvement": 4.0,
        "accepted_non_improving": 1.0,
        "rejected": 0.0,
        "solver_failure": 0.0,
        "critical_unsafe": 0.0,
        "no_effect": 0.0,
    })
    allow_equal_plateau: bool = True
    reference_worsening_fraction: float = 0.01
    initial_acceptance_probability: float = 0.5
    cooling_rate: float = 0.995
    minimum_temperature: float = 0.01
    recent_window: int = 20
    contextual: ContextualLinUCBConfig = field(default_factory=ContextualLinUCBConfig)

    def __post_init__(self) -> None:
        if self.selector not in {
            "adaptive_weight", "uniform", "contextual_linucb", "contextual_greedy",
        }:
            raise ValueError(
                "alns.selector must be adaptive_weight, uniform, contextual_linucb, "
                "or contextual_greedy"
            )
        if not isinstance(self.contextual, ContextualLinUCBConfig):
            raise ValueError("alns.contextual must be a ContextualLinUCBConfig")
        if self.selector == "contextual_greedy" and self.contextual.alpha != 0:
            raise ValueError("alns.selector=contextual_greedy requires alns.contextual.alpha=0")
        for name in ("initial_weight", "minimum_weight"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"alns.{name} must be positive and finite")
        if self.initial_weight < self.minimum_weight:
            raise ValueError("alns.initial_weight must be at least minimum_weight")
        if type(self.segment_length) is not int or self.segment_length < 1:
            raise ValueError("alns.segment_length must be a positive integer")
        if not 0 < self.reaction_factor <= 1:
            raise ValueError("alns.reaction_factor must be in (0, 1]")
        required_rewards = {
            "new_global_best", "accepted_current_improvement",
            "accepted_non_improving", "rejected", "solver_failure",
            "critical_unsafe", "no_effect",
        }
        if set(self.rewards) != required_rewards:
            missing = required_rewards - set(self.rewards)
            extra = set(self.rewards) - required_rewards
            raise ValueError(f"alns.rewards keys mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
               for value in self.rewards.values()):
            raise ValueError("alns rewards must be finite nonnegative numbers")
        if not (
            self.rewards["new_global_best"]
            > self.rewards["accepted_current_improvement"]
            > self.rewards["accepted_non_improving"]
            > self.rewards["rejected"]
        ):
            raise ValueError(
                "ALNS rewards must satisfy new global best > current improvement > "
                "accepted non-improving > rejected"
            )
        for key in ("solver_failure", "critical_unsafe", "no_effect"):
            if self.rewards[key] > self.rewards["rejected"]:
                raise ValueError(f"alns reward {key} cannot exceed rejected reward")
        if type(self.allow_equal_plateau) is not bool:
            raise ValueError("alns.allow_equal_plateau must be boolean")
        if not 0 < self.reference_worsening_fraction <= 1:
            raise ValueError("alns.reference_worsening_fraction must be in (0, 1]")
        if not 0 < self.initial_acceptance_probability < 1:
            raise ValueError("alns.initial_acceptance_probability must be in (0, 1)")
        if not 0 < self.cooling_rate <= 1:
            raise ValueError("alns.cooling_rate must be in (0, 1]")
        if not isinstance(self.minimum_temperature, (int, float)) \
                or not math.isfinite(self.minimum_temperature) \
                or self.minimum_temperature <= 0:
            raise ValueError("alns.minimum_temperature must be positive and finite")
        if type(self.recent_window) is not int or self.recent_window < 1:
            raise ValueError("alns.recent_window must be a positive integer")
        for action_id, weight in self.weight_overrides.items():
            if not isinstance(action_id, str) or not action_id:
                raise ValueError("alns.weight_overrides keys must be non-empty action IDs")
            if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
                raise ValueError("alns.weight_overrides values must be positive and finite")


@dataclass(frozen=True)
class ActionDescriptor:
    """Controller-facing description of one existing neighborhood action."""

    action_id: str
    operator_family: str
    role: str
    neighborhood_size: str
    target_policy: str
    target_criteria: tuple[str, ...]
    engine: str
    work_off_policy: str
    local_branching_radius: int | None
    solver_effort_tier: str
    minimum_canonical_evaluations: int
    currently_applicable: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "operator_family": self.operator_family,
            "role": self.role,
            "neighborhood_size": self.neighborhood_size,
            "target_policy": self.target_policy,
            "target_criteria": list(self.target_criteria),
            "engine": self.engine,
            "work_off_policy": self.work_off_policy,
            "local_branching_radius": self.local_branching_radius,
            "solver_effort_tier": self.solver_effort_tier,
            "minimum_canonical_evaluations": self.minimum_canonical_evaluations,
            "currently_applicable": self.currently_applicable,
        }


@dataclass(frozen=True)
class SelectionDecision:
    action: ActionDescriptor
    weights: Mapping[str, float]
    probabilities: Mapping[str, float]
    rng_state_identifier: str
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionTransition:
    outcome_class: str
    accepted: bool
    current_delta: int | None
    best_delta: int | None
    candidate_feasible: bool


def rng_state_identifier(rng: random.Random) -> str:
    payload = repr(rng.getstate()).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


class ActionSelector(ABC):
    """Small controller boundary shared by ALNS and future online selectors."""

    selector_name: str

    @abstractmethod
    def select_action(self, state: Mapping[str, Any],
                      applicable_actions: Sequence[ActionDescriptor],
                      rng: random.Random) -> SelectionDecision:
        raise NotImplementedError

    @abstractmethod
    def observe(self, action: ActionDescriptor, transition: ActionTransition,
                reward: float, diagnostics: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Observe one action and return any segment-boundary weight updates."""
        raise NotImplementedError

    @abstractmethod
    def weights(self) -> dict[str, float]:
        raise NotImplementedError

    @abstractmethod
    def segment_accumulator(self, action_id: str) -> Mapping[str, Any]:
        raise NotImplementedError

    def model_summary(self) -> list[dict[str, Any]]:
        return []

    def last_observation(self) -> Mapping[str, Any] | None:
        return None


def _clipped(value: Any, lower: float, upper: float) -> float:
    number = 0.0 if value is None else float(value)
    if not math.isfinite(number):
        raise ValueError("context feature is NaN or infinite")
    return min(upper, max(lower, number))


def contextual_feature_vector(state: Mapping[str, Any],
                              config: ContextualLinUCBConfig) -> tuple[tuple[str, ...], np.ndarray]:
    """Build the fixed, online-only LinUCB vector from a pre-action state descriptor."""
    initial_penalty = max(1.0, abs(float(state["initial_canonical_penalty"])))
    initial_temperature_value = max(1e-12, float(state["initial_temperature"]))
    criteria = state.get("criterion_penalties", {}) or {}
    penalty_clip = float(config.normalized_penalty_clip)

    def penalty_ratio(value: Any) -> float:
        return _clipped(float(value or 0.0) / initial_penalty, 0.0, penalty_clip)

    values = {
        "bias": 1.0,
        "total_penalty_over_initial": penalty_ratio(state["canonical_total_penalty"]),
        "contract_over_initial": penalty_ratio(state["contract_subtotal"]),
        "fairness_over_initial": penalty_ratio(state["fairness_subtotal"]),
        "soft_over_initial": penalty_ratio(state["soft_subtotal"]),
        "current_best_gap_over_initial": _clipped(
            float(state["current_minus_global_best_gap"]) / initial_penalty, 0.0, 1.0,
        ),
        "evaluation_fraction_used": _clipped(
            state.get("canonical_evaluation_fraction_used"), 0.0, 1.0,
        ),
        "wall_clock_fraction_used": _clipped(
            state.get("wall_clock_fraction_used"), 0.0, 1.0,
        ),
        "attempts_since_best_scaled": _clipped(
            float(state["attempts_since_global_best_improvement"])
            / config.attempts_since_best_scale,
            0.0, 1.0,
        ),
        "recent_improvement_rate": _clipped(state.get("recent_improvement_rate"), 0.0, 1.0),
        "recent_acceptance_rate": _clipped(state.get("recent_acceptance_rate"), 0.0, 1.0),
        "temperature_over_initial": _clipped(
            float(state["temperature"]) / initial_temperature_value, 0.0, 1.0,
        ),
        "min_consecutive_off_over_initial": penalty_ratio(criteria.get("min_consecutive_off")),
        "min_consecutive_work_over_initial": penalty_ratio(criteria.get("min_consecutive_work")),
        "max_weekends_over_initial": penalty_ratio(criteria.get("max_weekends")),
        "type_quota_over_initial": penalty_ratio(criteria.get("type_quota")),
        "preferences_over_initial": penalty_ratio(criteria.get("preferences")),
        "fairness_active": 1.0 if float(criteria.get("fairness", 0) or 0) > 0 else 0.0,
    }
    names = config.feature_names
    vector = np.asarray([values[name] for name in names], dtype=float)
    if vector.ndim != 1 or vector.shape[0] != len(names) or not np.all(np.isfinite(vector)):
        raise ValueError("context vector must have a fixed finite dimension")
    return names, vector


class _RouletteSelector(ActionSelector):
    def __init__(self, actions: Sequence[ActionDescriptor], config: ALNSConfig):
        if not actions:
            raise ValueError("ALNS selector requires at least one action")
        self.config = config
        self._weights = {
            action.action_id: max(
                config.minimum_weight,
                float(config.weight_overrides.get(action.action_id, config.initial_weight)),
            )
            for action in actions
        }
        unknown = set(config.weight_overrides) - set(self._weights)
        if unknown:
            raise ValueError(f"ALNS weight overrides reference unknown actions: {sorted(unknown)}")

    def _selection_weights(self, actions: Sequence[ActionDescriptor]) -> list[float]:
        raise NotImplementedError

    def select_action(self, state: Mapping[str, Any],
                      applicable_actions: Sequence[ActionDescriptor],
                      rng: random.Random) -> SelectionDecision:
        if not applicable_actions:
            raise ValueError("cannot select from an empty applicable action set")
        ordered = list(applicable_actions)
        values = self._selection_weights(ordered)
        total = sum(values)
        probabilities = {
            action.action_id: value / total for action, value in zip(ordered, values)
        }
        identifier = rng_state_identifier(rng)
        draw = rng.random() * total
        cumulative = 0.0
        selected = ordered[-1]
        for action, value in zip(ordered, values):
            cumulative += value
            if draw < cumulative:
                selected = action
                break
        return SelectionDecision(
            selected,
            {action.action_id: float(self._weights[action.action_id]) for action in ordered},
            probabilities,
            identifier,
        )

    def weights(self) -> dict[str, float]:
        return dict(self._weights)


class AdaptiveWeightSelector(_RouletteSelector):
    selector_name = "adaptive_weight"

    def __init__(self, actions: Sequence[ActionDescriptor], config: ALNSConfig):
        super().__init__(actions, config)
        self._segment_number = 1
        self._segment_observations = 0
        self._segment: dict[str, dict[str, Any]] = {
            action.action_id: {
                "uses": 0, "reward_sum": 0.0, "outcome_counts": {},
            }
            for action in actions
        }

    def _selection_weights(self, actions: Sequence[ActionDescriptor]) -> list[float]:
        return [self._weights[action.action_id] for action in actions]

    def segment_accumulator(self, action_id: str) -> Mapping[str, Any]:
        return dict(self._segment[action_id])

    def observe(self, action: ActionDescriptor, transition: ActionTransition,
                reward: float, diagnostics: Mapping[str, Any]) -> list[dict[str, Any]]:
        row = self._segment[action.action_id]
        row["uses"] += 1
        row["reward_sum"] += float(reward)
        counts = row["outcome_counts"]
        counts[transition.outcome_class] = counts.get(transition.outcome_class, 0) + 1
        self._segment_observations += 1
        if self._segment_observations < self.config.segment_length:
            return []
        updates: list[dict[str, Any]] = []
        for action_id, accumulated in self._segment.items():
            uses = int(accumulated["uses"])
            if uses == 0:
                continue
            old = self._weights[action_id]
            average = float(accumulated["reward_sum"]) / uses
            new = max(
                self.config.minimum_weight,
                (1.0 - self.config.reaction_factor) * old
                + self.config.reaction_factor * average,
            )
            self._weights[action_id] = new
            updates.append({
                "segment": self._segment_number,
                "action_id": action_id,
                "uses": uses,
                "reward_sum": float(accumulated["reward_sum"]),
                "average_reward": average,
                "outcome_counts": dict(accumulated["outcome_counts"]),
                "old_weight": old,
                "new_weight": new,
                "update_applied": True,
            })
        self._segment_number += 1
        self._segment_observations = 0
        for accumulated in self._segment.values():
            accumulated.update(uses=0, reward_sum=0.0, outcome_counts={})
        return updates


class UniformSelector(_RouletteSelector):
    selector_name = "uniform"

    def _selection_weights(self, actions: Sequence[ActionDescriptor]) -> list[float]:
        return [1.0] * len(actions)

    def segment_accumulator(self, action_id: str) -> Mapping[str, Any]:
        return {"uses": 0, "reward_sum": 0.0, "outcome_counts": {}}

    def observe(self, action: ActionDescriptor, transition: ActionTransition,
                reward: float, diagnostics: Mapping[str, Any]) -> list[dict[str, Any]]:
        return []


class DisjointLinUCBSelector(ActionSelector):
    """One ridge-linear UCB model per action, learned from the current run only."""

    def __init__(self, actions: Sequence[ActionDescriptor], config: ALNSConfig):
        if not actions:
            raise ValueError("LinUCB selector requires at least one action")
        self.config = config
        self.contextual = config.contextual
        self.selector_name = config.selector
        self.feature_names = self.contextual.feature_names
        dimension = len(self.feature_names)
        self._action_ids = tuple(action.action_id for action in actions)
        if len(set(self._action_ids)) != len(self._action_ids):
            raise ValueError("LinUCB actions must have unique IDs")
        self._models: dict[str, dict[str, Any]] = {
            action_id: {
                "A": np.eye(dimension, dtype=float) * self.contextual.regularization,
                "b": np.zeros(dimension, dtype=float),
                "observations": 0,
                "cumulative_reward": 0.0,
                "positive_rewards": 0,
                "negative_rewards": 0,
                "zero_rewards": 0,
                "predicted_mean_sum": 0.0,
                "exploration_bonus_sum": 0.0,
            }
            for action_id in self._action_ids
        }
        self._pending: dict[str, Any] | None = None
        self._last_observation: dict[str, Any] | None = None

    @staticmethod
    def _solve(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
        try:
            result = np.linalg.solve(matrix, vector)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("LinUCB model matrix is not numerically solvable") from exc
        if not np.all(np.isfinite(result)):
            raise RuntimeError("LinUCB solve produced NaN or infinite values")
        return result

    def _score(self, action_id: str, context: np.ndarray) -> dict[str, float | int]:
        model = self._models[action_id]
        theta = self._solve(model["A"], model["b"])
        solved_context = self._solve(model["A"], context)
        variance = float(context @ solved_context)
        if not math.isfinite(variance) or variance < -1e-10:
            raise RuntimeError(f"LinUCB variance is invalid for action {action_id}")
        sigma = math.sqrt(max(0.0, variance))
        predicted = float(theta @ context)
        bonus = float(self.contextual.alpha * sigma)
        score = predicted + bonus
        if not all(math.isfinite(value) for value in (predicted, sigma, bonus, score)):
            raise RuntimeError(f"LinUCB score is not finite for action {action_id}")
        return {
            "predicted_mean": predicted,
            "predictive_uncertainty": sigma,
            "exploration_bonus": bonus,
            "ucb_score": score,
            "previous_observations": int(model["observations"]),
        }

    def select_action(self, state: Mapping[str, Any],
                      applicable_actions: Sequence[ActionDescriptor],
                      rng: random.Random) -> SelectionDecision:
        if not applicable_actions:
            raise ValueError("cannot select from an empty applicable action set")
        if self._pending is not None:
            raise RuntimeError("LinUCB select_action called before observing the prior selection")
        names, context = contextual_feature_vector(state, self.contextual)
        ordered = list(applicable_actions)
        scores = {action.action_id: self._score(action.action_id, context) for action in ordered}
        maximum = max(float(row["ucb_score"]) for row in scores.values())
        tied = [
            action for action in ordered
            if math.isclose(
                float(scores[action.action_id]["ucb_score"]), maximum,
                rel_tol=0.0, abs_tol=self.contextual.tie_tolerance,
            )
        ]
        identifier = rng_state_identifier(rng)
        selected = tied[0] if len(tied) == 1 else tied[rng.randrange(len(tied))]
        probabilities = {
            action.action_id: (1.0 / len(tied) if action in tied else 0.0)
            for action in ordered
        }
        selected_score = scores[selected.action_id]
        self._pending = {
            "action_id": selected.action_id,
            "context": context.copy(),
            "predicted_mean": float(selected_score["predicted_mean"]),
            "exploration_bonus": float(selected_score["exploration_bonus"]),
        }
        diagnostics = {
            "context_feature_names": list(names),
            "context_vector": context.tolist(),
            "action_scores": scores,
            "tied_actions": [action.action_id for action in tied],
            "tie_break_performed": len(tied) > 1,
            "tie_break_selected_action": selected.action_id,
            "tie_break_rng_state_identifier": identifier,
        }
        return SelectionDecision(
            action=selected,
            weights={action.action_id: 1.0 for action in ordered},
            probabilities=probabilities,
            rng_state_identifier=identifier,
            diagnostics=diagnostics,
        )

    def observe(self, action: ActionDescriptor, transition: ActionTransition,
                reward: float, diagnostics: Mapping[str, Any]) -> list[dict[str, Any]]:
        if self._pending is None or self._pending["action_id"] != action.action_id:
            raise RuntimeError("LinUCB observation does not match its pending selected action")
        numeric_reward = float(reward)
        if not math.isfinite(numeric_reward):
            raise ValueError("LinUCB reward must be finite")
        context = self._pending["context"]
        model = self._models[action.action_id]
        trace_before = float(np.trace(model["A"]))
        observations_before = int(model["observations"])
        model["A"] = model["A"] + np.outer(context, context)
        model["b"] = model["b"] + numeric_reward * context
        model["observations"] += 1
        model["cumulative_reward"] += numeric_reward
        if numeric_reward > 0:
            model["positive_rewards"] += 1
        elif numeric_reward < 0:
            model["negative_rewards"] += 1
        else:
            model["zero_rewards"] += 1
        model["predicted_mean_sum"] += self._pending["predicted_mean"]
        model["exploration_bonus_sum"] += self._pending["exploration_bonus"]
        theta = self._solve(model["A"], model["b"])
        self._last_observation = {
            "action_id": action.action_id,
            "reward": numeric_reward,
            "outcome_class": transition.outcome_class,
            "observations_before": observations_before,
            "observations_after": int(model["observations"]),
            "design_trace_before": trace_before,
            "design_trace_after": float(np.trace(model["A"])),
            "coefficient_vector_after": theta.tolist(),
            "feature_names": list(self.feature_names),
        }
        self._pending = None
        return []

    def weights(self) -> dict[str, float]:
        return {action_id: 1.0 for action_id in self._action_ids}

    def segment_accumulator(self, action_id: str) -> Mapping[str, Any]:
        model = self._models[action_id]
        return {
            "uses": int(model["observations"]),
            "reward_sum": float(model["cumulative_reward"]),
            "outcome_counts": {
                "positive_reward": int(model["positive_rewards"]),
                "negative_reward": int(model["negative_rewards"]),
                "zero_reward": int(model["zero_rewards"]),
            },
        }

    def last_observation(self) -> Mapping[str, Any] | None:
        return None if self._last_observation is None else dict(self._last_observation)

    def model_summary(self) -> list[dict[str, Any]]:
        rows = []
        identity = np.eye(len(self.feature_names), dtype=float)
        for action_id in self._action_ids:
            model = self._models[action_id]
            theta = self._solve(model["A"], model["b"])
            covariance = self._solve(model["A"], identity)
            eigenvalues = np.linalg.eigvalsh(model["A"])
            if not np.all(np.isfinite(eigenvalues)) or float(eigenvalues[0]) <= 0:
                raise RuntimeError(f"LinUCB model is not positive definite for action {action_id}")
            observations = int(model["observations"])
            rows.append({
                "action_id": action_id,
                "observations": observations,
                "cumulative_reward": float(model["cumulative_reward"]),
                "mean_reward": (
                    None if observations == 0 else float(model["cumulative_reward"]) / observations
                ),
                "positive_reward_count": int(model["positive_rewards"]),
                "negative_reward_count": int(model["negative_rewards"]),
                "zero_reward_count": int(model["zero_rewards"]),
                "mean_predicted_reward_at_selection": (
                    None if observations == 0 else float(model["predicted_mean_sum"]) / observations
                ),
                "mean_exploration_bonus_at_selection": (
                    None if observations == 0 else float(model["exploration_bonus_sum"]) / observations
                ),
                "feature_names": list(self.feature_names),
                "coefficient_vector": theta.tolist(),
                "coefficients": dict(zip(self.feature_names, theta.tolist())),
                "uncertainty_trace": float(np.trace(covariance)),
                "design_min_eigenvalue": float(eigenvalues[0]),
                "design_max_eigenvalue": float(eigenvalues[-1]),
                "design_condition_number": float(eigenvalues[-1] / eigenvalues[0]),
            })
        return rows


def build_selector(actions: Sequence[ActionDescriptor], config: ALNSConfig) -> ActionSelector:
    if config.selector == "adaptive_weight":
        return AdaptiveWeightSelector(actions, config)
    if config.selector == "uniform":
        return UniformSelector(actions, config)
    return DisjointLinUCBSelector(actions, config)


def initial_temperature(initial_penalty: int, config: ALNSConfig) -> float:
    reference = max(1.0, float(initial_penalty) * config.reference_worsening_fraction)
    return max(
        config.minimum_temperature,
        -reference / math.log(config.initial_acceptance_probability),
    )
