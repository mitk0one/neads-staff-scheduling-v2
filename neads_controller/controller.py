"""The trained neural network chooses one of the 16 actions at every step."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import neat_custom as neat

from structure_aware.alns import (PRIMARY_CONTEXT_FEATURES, SelectionDecision, UniformSelector,
                                  contextual_feature_vector, rng_state_identifier)

ACTIONS = 16
# Scaling of the magnitude outputs. The value was calculated from the 192 recorded
# states of the second training stage and was kept fixed in all later experiments.
MAGNITUDE_SCALE = 2.6841242716348774
MAGNITUDE_REFERENCE = 0.02


def load_neat_config(path):
    # The original reader uses the system encoding, therefore the comments are skipped here.
    import tempfile
    text = "\n".join(line for line in Path(path).read_text(encoding="utf-8").splitlines()
                     if not line.lstrip().startswith("#"))
    with tempfile.TemporaryDirectory() as folder:
        clean = Path(folder) / "neads.ini"
        clean.write_text(text, encoding="ascii")
        return neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                           neat.DefaultStagnation, str(clean))


def action_values(genome, config, context) -> np.ndarray:
    """Expected usefulness of each action = chance of improvement x size of improvement."""
    raw = np.asarray(neat.nn.FeedForwardNetwork.create(genome, config).activate(list(context)), dtype=float)
    unit = (np.clip(raw, -1.0, 1.0) + 1.0) / 2.0
    return unit[:ACTIONS] * MAGNITUDE_REFERENCE * np.expm1(unit[ACTIONS:] * MAGNITUDE_SCALE)


class NeadsSelector(UniformSelector):
    """Selects the applicable action with the highest value. No random choice is involved."""
    selector_name = "neads"

    def __init__(self, actions, alns_config, *, genome, neat_config):
        super().__init__(actions, alns_config)
        if len(actions) != ACTIONS:
            raise ValueError("The controller needs the library of 16 actions")
        self.ids = [action.action_id for action in actions]
        self.contextual = alns_config.contextual
        self.genome, self.neat_config = genome, neat_config

    def select_action(self, state, applicable_actions, rng):
        applicable = {a.action_id: a for a in applicable_actions if a.currently_applicable}
        names, context = contextual_feature_vector(state, self.contextual)
        if tuple(names) != PRIMARY_CONTEXT_FEATURES:
            raise ValueError("The state features differ from those used in training")
        values = action_values(self.genome, self.neat_config, context)
        allowed = np.where([i in applicable for i in self.ids], values, -np.inf)
        chosen = self.ids[int(np.argmax(allowed))]
        return SelectionDecision(applicable[chosen], self.weights(),
                                 {a: float(a == chosen) for a in applicable},
                                 rng_state_identifier(rng), {})


def save_model(path, genome, config, **information) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(dict(genome=genome, config=config, **information)))


def load_model(path) -> dict:
    """Open only model files that you trust: pickle files can execute code."""
    return pickle.loads(Path(path).read_bytes())
