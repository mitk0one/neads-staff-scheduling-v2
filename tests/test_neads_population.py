"""The initial population of 30 networks (table 21.2.7-3) is the same as with the original code.

The structure of the networks must match exactly. The weights are compared to 9 decimal
places, because Windows and Linux may differ in the last (16th-17th) digit of a random number.
"""
import hashlib
import json

import neads_controller  # noqa: F401
from experiment_utils.settings import ROOT, load_yaml
from neads_controller.controller import load_neat_config
from neads_controller.population import create_population

STRUCTURE = "eabda4657ce2d8f7ce8cee0073f29661745bbfe8df77aa6cfc114a9cd8508ea8"
WEIGHTS = "7444ddfb64e2ed26c00286563d7e65d1acd99785e70fdf0ce321c9cb02b48dd1"


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def test_initial_population():
    experiment = load_yaml("configs/neads_controller.yaml")
    config = load_neat_config(ROOT / experiment["neads_config"])
    population, _ = create_population(config, experiment["training"])
    networks = [population[key] for key in sorted(population)]
    structure = [[sorted(n.nodes), [[*k, bool(c.enabled)] for k, c in sorted(n.connections.items())]]
                 for n in networks]
    weights = [[f"{c.weight:.9f}" for _, c in sorted(n.connections.items())] for n in networks]
    assert len(networks) == 30
    assert _hash(structure) == STRUCTURE, "The structure of the networks is different"
    assert _hash(weights) == WEIGHTS, "The weights of the networks are different"
