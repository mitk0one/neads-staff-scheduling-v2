"""Initial population: 30 random networks with three densities of connections."""
from __future__ import annotations

import copy
import hashlib
import json
import random
from itertools import count

import numpy as np
import neat_custom as neat

from .controller import ACTIONS


def fingerprint(genome) -> str:
    nodes = [(k, vars(v)) for k, v in sorted(genome.nodes.items())]
    edges = [(k, vars(v)) for k, v in sorted(genome.connections.items())]
    return hashlib.sha256(json.dumps([nodes, edges], sort_keys=True).encode()).hexdigest()


def _reach(inputs, edges) -> set:
    reached = set(inputs)
    while True:
        added = {b for a, b in edges if a in reached} - reached
        if not added:
            return reached
        reached |= added


def usable_actions(genome, config) -> list[int]:
    """Actions for which both outputs of the network are connected to an input."""
    edges = [key for key, gene in genome.connections.items() if gene.enabled]
    reached = _reach(config.genome_config.input_keys, edges)
    return [i for i in range(ACTIONS) if i in reached and i + ACTIONS in reached]


def _missing_connections(genome, config, required: int) -> list[tuple[int, int]]:
    """Smallest set of new connections that gives `required` usable actions."""
    gc = config.genome_config
    layers = genome.initial_hidden_layers
    hidden = [node for layer in layers for node in layer]
    inputs, outputs = set(gc.input_keys), set(gc.output_keys)
    level = {node: i + 1 for i, layer in enumerate(layers) for node in layer}
    level.update({n: 0 for n in inputs})
    level.update({n: len(layers) + 1 for n in outputs})
    original = {edge for edge, gene in genome.connections.items() if gene.enabled}
    base = _reach(inputs, original) & set(hidden)

    def legal(a, b):
        return (a not in outputs and b not in inputs and level[a] < level[b]
                and not (a in inputs and b in outputs))

    candidates = []
    for mask in range(1 << len(hidden)):
        selected = {n for i, n in enumerate(hidden) if mask & (1 << i)}
        if not selected or not base <= selected:
            continue
        if any(a in inputs | selected and b in set(hidden) - selected for a, b in original):
            continue
        edges, additions = set(original), []

        def ancestry(node):
            upstream = {node}
            while True:
                updated = upstream | {a for a, b in edges if b in upstream}
                if updated == upstream:
                    return sum(b in upstream for _, b in original)
                upstream = updated

        def add(target, available):
            choices = [a for a in available if legal(a, target) and (a, target) not in genome.connections]
            source = min(choices, key=lambda a: (-ancestry(a), -level[a], a))
            additions.append((source, target))
            edges.add((source, target))

        for node in sorted(selected, key=lambda n: (level[n], n)):
            reached = _reach(inputs, edges)
            if node not in reached:
                add(node, (inputs | selected) & reached)
        reached = _reach(inputs, edges)
        costs = sorted((sum(o not in reached for o in (i, i + ACTIONS)), i) for i in range(ACTIONS))
        for i in sorted(i for _, i in costs[:required]):
            for out in (i, i + ACTIONS):
                if out not in _reach(inputs, edges):
                    add(out, selected)
        forward, backward = _reach(inputs, edges), set(outputs)
        while True:
            updated = backward | {a for a, b in edges if b in backward}
            if updated == backward:
                break
            backward = updated
        kept = sum(a in forward and b in backward for a, b in original)
        candidates.append((len(additions), -kept, tuple(sorted(additions))))
    return list(min(candidates)[2])


def create_population(config, settings: dict):
    """Returns the population and its species; the global random state is preserved."""
    required = settings["minimum_usable_actions"]
    densities = [d for d, number in settings["connection_density"] for _ in range(number)]
    seeds = range(settings["first_network_seed"], settings["first_network_seed"] + len(densities))
    config.pop_size = len(densities)
    population = {}
    state, numpy_state = random.getstate(), np.random.get_state()
    try:
        for key, (seed, density) in enumerate(zip(seeds, densities), 1):
            random.seed(seed)
            np.random.seed(seed)
            gc = copy.deepcopy(config.genome_config)
            gc.node_indexer, gc.initial_connection, gc.connection_fraction = None, "partial", density
            genome = config.genome_type(key)
            genome.configure_new(gc)
            if len(usable_actions(genome, config)) < required:
                edges = _missing_connections(genome, config, required)
                text = f"hybrid_sparse_functional_repair_v1:{seed}"
                random.seed(int(hashlib.sha256(text.encode()).hexdigest()[:16], 16))
                for edge in edges:
                    gene = genome.create_connection(config.genome_config, *edge)
                    gene.enabled = True
                    genome.connections[edge] = gene
            population[key] = genome
        config.genome_config.node_indexer = count(max(k for g in population.values() for k in g.nodes) + 1)
        species = config.species_set_type(config.species_set_config, neat.reporting.ReporterSet())
        species.speciate(config, population, 0)
    finally:
        random.setstate(state)
        np.random.set_state(numpy_state)
    return population, species
