"""Training by the quality of the final schedule and comparison with the uniform choice."""
from __future__ import annotations

import copy
import csv
import json
import os
import pickle
import random
from itertools import count
from pathlib import Path

import numpy as np
import neat_custom as neat
import neat_custom.population as neat_population
from neat_custom.local_optimization import _advance_expired_rejuvenation_windows

from experiment_utils.settings import ROOT, build_search_config, load_yaml
from nurse_rostering.evaluator import evaluate
from nurse_rostering.instance import parse_instance
from nurse_rostering.schedule_io import load_schedule
from structure_aware.search import run_alns

from .controller import NeadsSelector, load_model, load_neat_config, save_model
from .population import create_population, fingerprint


class CurrentReproduction(neat.DefaultReproduction):
    """Every generation is scored with a new search seed, so old scores are not compared
    with new ones: only the current generation can enter the hall of fame."""

    def _update_hall_of_fame(self, population_items):
        self._hall_of_fame = []
        super()._update_hall_of_fame(population_items)


def _lifecycle_only(config, population, species, generation, fitness_function, state, reporters=None):
    """PSO refinement of the weights is off; the renewal of stagnating species stays on."""
    _advance_expired_rejuvenation_windows(config, species, generation, reporters=reporters)
    return []


class Episodes:
    """Runs whole searches and remembers their results in one small file."""

    def __init__(self, experiment: dict, folder: Path):
        self.instance = parse_instance(str(ROOT / experiment["instance"]))
        self.starts = {name: load_schedule(ROOT / path, self.instance)
                       for name, path in experiment["starts"].items()}
        self.methods = load_yaml("configs/methods.yaml")
        self.file = folder / "episodes.json"
        self.known = json.loads(self.file.read_text(encoding="utf-8")) if self.file.exists() else {}

    def run(self, start: str, seed: int, budget: dict, genome=None, neat_config=None) -> dict:
        who = "uniform" if genome is None else fingerprint(genome)[:16]
        key = f"{start}|seed {seed}|{budget['evaluations']} evaluations|{budget['seconds']} s|{who}"
        if key in self.known:
            return self.known[key]
        config = build_search_config(self.methods, "uniform_alns", seed,
                                     budget["seconds"], budget["evaluations"])
        selector = None if genome is None else (
            lambda actions, alns: NeadsSelector(actions, alns, genome=genome, neat_config=neat_config))
        state, numpy_state = random.getstate(), np.random.get_state()
        try:
            random.seed(seed)
            np.random.seed(seed)
            result = run_alns(self.instance, self.starts[start], config, selector_factory=selector)
        finally:
            random.setstate(state)
            np.random.set_state(numpy_state)
        total, breakdown = evaluate(result.schedule, self.instance, return_breakdown=True)
        if breakdown["_tiers"]["critical"] != 0:
            raise RuntimeError("The resulting schedule violates a critical constraint")
        row = dict(penalty=int(total), evaluations=int(result.diagnostics["evaluation_count"]))
        self.known[key] = row
        temporary = self.file.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.known, indent=0), encoding="utf-8")
        os.replace(temporary, self.file)
        return row

    def ratio(self, seed: int, budget: dict, genome, neat_config) -> tuple[float, dict]:
        """Mean penalty ratio to the uniform choice over the starting schedules; below 1 is better."""
        penalties, ratios = {}, []
        for start in self.starts:
            uniform = self.run(start, seed, budget)["penalty"]
            penalties[start] = self.run(start, seed, budget, genome, neat_config)["penalty"]
            ratios.append(penalties[start] / uniform)
        return sum(ratios) / len(ratios), penalties


def train(experiment: dict, folder: Path) -> None:
    training = experiment["training"]
    folder.mkdir(parents=True, exist_ok=True)
    episodes = Episodes(experiment, folder)
    checkpoint = folder / "checkpoint.pkl"
    generations = len(training["search_seeds"])
    if checkpoint.exists():
        saved = pickle.loads(checkpoint.read_bytes())
        if saved["experiment"] != experiment:
            raise SystemExit("The settings have changed. Set a new name in the configuration.")
        engine, history = saved["engine"], saved["history"]
        random.setstate(saved["random"])
        np.random.set_state(saved["numpy"])
        print(f"Continuing after generation {engine.generation}")
    else:
        random.seed(training["evolution_seed"])
        np.random.seed(training["evolution_seed"])
        config = load_neat_config(ROOT / experiment["neads_config"])
        population, species = create_population(config, training)
        config.max_generations, config.no_fitness_termination = generations, True
        config.local_optimization_config.enabled = False
        engine = neat.Population(config, initial_state=(population, species, 0))
        engine.reproduction.__class__ = CurrentReproduction
        engine.reproduction.genome_indexer = count(max(population) + 1)
        engine.reproduction.ancestors = {key: () for key in population}
        history = []
    neat_population.optimize_population_once = _lifecycle_only

    def fitness(genomes, config):
        generation = engine.generation
        seed = training["search_seeds"][generation]
        engine.best_genome = copy.deepcopy(engine.best_genome_snapshot)
        results = {}
        for number, (key, genome) in enumerate(genomes, 1):
            ratio, penalties = episodes.ratio(seed, training["budget"], genome, config)
            genome.fitness = 1.0 / ratio
            results[key] = (ratio, penalties)
            print(f"  generation {generation + 1}, network {number}/{len(genomes)}: "
                  f"ratio {ratio:.4f}", flush=True)
        best = min(results, key=lambda k: results[k][0])
        history.append(dict(generation=generation + 1, search_seed=seed,
                            best_ratio=round(results[best][0], 4),
                            mean_ratio=round(sum(r for r, _ in results.values()) / len(results), 4),
                            **{f"best_{s}": p for s, p in results[best][1].items()},
                            species=len(engine.species.species)))

    while engine.generation < generations:
        engine.run(fitness, 1)
        done = engine.generation
        checkpoint.with_suffix(".tmp").write_bytes(pickle.dumps(dict(
            experiment=experiment, engine=engine, history=history,
            random=random.getstate(), numpy=np.random.get_state())))
        os.replace(checkpoint.with_suffix(".tmp"), checkpoint)
        _write_csv(folder / "training_history.csv", history)
        if done in training["save_generations"] or done == generations:
            save_model(folder / f"model_g{done:02d}.pkl", engine.best_genome_snapshot, engine.config,
                       generation=engine.best_genome_snapshot_generation + 1)
        print(f"Generation {done} finished. Best ratio: {history[-1]['best_ratio']}", flush=True)


def validate(experiment: dict, folder: Path, models: list[str]) -> None:
    """Compares trained controllers with the uniform choice on new search seeds."""
    folder.mkdir(parents=True, exist_ok=True)
    episodes, settings = Episodes(experiment, folder), experiment["validation"]
    rows = []
    for path in models:
        model = load_model(path)
        for seed in settings["search_seeds"]:
            ratio, penalties = episodes.ratio(seed, settings["budget"], model["genome"], model["config"])
            uniform = {s: episodes.run(s, seed, settings["budget"])["penalty"] for s in episodes.starts}
            rows.append(dict(model=Path(path).stem, search_seed=seed,
                             **{f"neads_{s}": p for s, p in penalties.items()},
                             **{f"uniform_{s}": p for s, p in uniform.items()}, ratio=round(ratio, 4)))
            print(rows[-1], flush=True)
        own = [r for r in rows if r["model"] == Path(path).stem and r["search_seed"] != "mean"]
        rows.append(dict(model=Path(path).stem, search_seed="mean",
                         **{k: round(sum(r[k] for r in own) / len(own), 4)
                            for k in own[0] if k not in ("model", "search_seed")}))
        _write_csv(folder / "validation.csv", rows)
        print(f"Mean ratio: {rows[-1]['ratio']} (below 1 is better than the uniform choice)")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
