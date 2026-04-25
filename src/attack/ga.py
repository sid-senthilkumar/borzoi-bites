"""Black-box genetic algorithm adversarial optimizer for Phase 2.

Specification:
  - Population: 100 sequences
  - Generations: 200 (HARD CAP)
  - Mutation rate: 0.02 per base
  - Recombination rate: 0.5
  - Elitism: keep top 5
  - Tournament size: 4
  - Biological plausibility constraints (GC balance, motif preservation,
    transition bias, max edit distance)
  - Early stop: no fitness improvement in 30 generations
  - Per-seed wall clock: 45 minutes HARD CAP
  - Output: seed_<id>.json in data/adversarial_results/
"""

import copy
import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

log = logging.getLogger(__name__)

BASES = list("ACGT")
BASE_IDX = {b: i for i, b in enumerate(BASES)}

# Transition pairs: A↔G, C↔T (purines/pyrimidines)
TRANSITIONS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}


# ---------------------------------------------------------------------------
# Sequence utilities
# ---------------------------------------------------------------------------

def gc_content(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / len(seq)


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def mutate(seq: str, rate: float, transition_tv_ratio: float = 2.0,
           max_subs: int = 50, seed_seq: str = "") -> str:
    chars = list(seq)
    n_mutated = 0
    indices = list(range(len(chars)))
    random.shuffle(indices)

    for i in indices:
        if random.random() > rate:
            continue
        if n_mutated >= max_subs:
            break
        old = chars[i]
        # Bias toward transitions
        if random.random() < transition_tv_ratio / (transition_tv_ratio + 1):
            candidates = [b for b in BASES if (old, b) in TRANSITIONS]
        else:
            candidates = [b for b in BASES if b != old and (old, b) not in TRANSITIONS]
        if candidates:
            chars[i] = random.choice(candidates)
            n_mutated += 1

    return "".join(chars)


def crossover(a: str, b: str, rate: float = 0.5) -> str:
    if random.random() > rate:
        return a
    # Single-point crossover
    pt = random.randint(1, len(a) - 1)
    return a[:pt] + b[pt:]


def is_plausible(seq: str, seed: str, cfg: dict) -> bool:
    """Check GC balance and edit distance constraints."""
    gc_cfg = cfg["plausibility_constraints"]["gc_balance"]
    max_gc_dev = gc_cfg["max_deviation_from_seed"]
    if abs(gc_content(seq) - gc_content(seed)) > max_gc_dev:
        return False

    ed_cfg = cfg["plausibility_constraints"]["edit_distance"]
    if hamming(seq, seed) > ed_cfg["max_substitutions"]:
        return False

    return True


# ---------------------------------------------------------------------------
# Fitness evaluation
# ---------------------------------------------------------------------------

def evaluate_fitness(model, sequences: list[str], target_track: str,
                     device: torch.device, cfg: dict) -> np.ndarray:
    """Score a batch of sequences against the Flashzoi model."""
    from src.training.dataloader import one_hot

    agg = cfg["fitness"]["aggregation"]  # mean_coverage_central_32kb
    central_bins = 32_768 // 128  # 256 bins = 32 kb / 128 bp per bin

    scores = []
    model.eval()
    with torch.no_grad():
        for seq in sequences:
            x = one_hot(seq).unsqueeze(0).to(device)
            if next(model.parameters()).dtype == torch.bfloat16:
                x = x.to(torch.bfloat16)
            preds = model(x)

            # Get the correct head
            head_key = _track_to_head(target_track)
            pred = preds.get(head_key)
            if pred is None:
                scores.append(0.0)
                continue

            # Central 32 kb window mean
            T = pred.shape[1]
            mid = T // 2
            half = central_bins // 2
            central = pred[0, max(0, mid - half): mid + half, :]
            scores.append(float(central.mean().cpu()))

    return np.array(scores)


def _track_to_head(track: str) -> str:
    if "rnaseq" in track.lower() or "rna" in track.lower():
        return "human_rnaseq"
    if "atac" in track.lower() or "dnase" in track.lower():
        return "human_atac_dnase"
    if "chip" in track.lower():
        return "human_chip"
    return "human_rnaseq"


# ---------------------------------------------------------------------------
# Tournament selection
# ---------------------------------------------------------------------------

def tournament_select(population: list[str], fitness: np.ndarray,
                       k: int = 4) -> str:
    contestants = random.sample(range(len(population)), min(k, len(population)))
    best = max(contestants, key=lambda i: fitness[i])
    return population[best]


# ---------------------------------------------------------------------------
# Main GA loop
# ---------------------------------------------------------------------------

@dataclass
class GASeedResult:
    seed_id: str
    seed_track: str
    seed_natural_coverage: float
    final_population: list[dict] = field(default_factory=list)
    best_adversarial: dict = field(default_factory=dict)
    generation_log_path: str = ""


def run_ga_on_seed(
    seed_id: str,
    seed_seq: str,
    seed_track: str,
    seed_natural_coverage: float,
    model,
    device: torch.device,
    cfg: dict,
    output_dir: Path = Path("data/adversarial_results"),
) -> GASeedResult:

    out_path = output_dir / f"seed_{seed_id}.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Idempotency: skip if already done
    if out_path.exists():
        with open(out_path) as f:
            existing = json.load(f)
        if existing.get("status") == "complete":
            log.info(f"Seed {seed_id} already complete, skipping.")
            return GASeedResult(**{k: v for k, v in existing.items()
                                   if k in GASeedResult.__dataclass_fields__})

    ga_cfg = cfg["ga"]
    pop_size  = ga_cfg["population_size"]
    max_gen   = ga_cfg["generations"]
    mut_rate  = ga_cfg["mutation_rate_per_base"]
    rec_rate  = ga_cfg["recombination_rate"]
    elite_n   = ga_cfg["elitism_n"]
    tourn_k   = ga_cfg["tournament_size"]
    early_stop_n = cfg["termination"]["early_stop_no_improvement_n"]
    max_wall_min = cfg["termination"]["max_wall_clock_per_seed_minutes"]
    max_subs  = cfg["plausibility_constraints"]["edit_distance"]["max_substitutions"]
    ti_ratio  = cfg["plausibility_constraints"]["transition_bias"]["transition_to_transversion_ratio"]

    gen_log_path = output_dir / f"seed_{seed_id}_gen_log.jsonl"
    wall_start = time.time()

    # Initialize population from seed
    population = []
    while len(population) < pop_size:
        m = mutate(seed_seq, rate=mut_rate * 0.1, transition_tv_ratio=ti_ratio,
                   max_subs=max_subs // 5, seed_seq=seed_seq)
        if is_plausible(m, seed_seq, cfg):
            population.append(m)

    fitness = evaluate_fitness(model, population, seed_track, device, cfg)
    best_fitness = float(fitness.max())
    no_improve_count = 0
    best_seq = population[int(fitness.argmax())]

    for gen in range(max_gen):
        # Wall-clock hard cap
        elapsed_min = (time.time() - wall_start) / 60
        if elapsed_min >= max_wall_min:
            log.info(f"Seed {seed_id}: wall-clock cap hit at gen {gen}")
            break

        # Early stop
        if no_improve_count >= early_stop_n:
            log.info(f"Seed {seed_id}: early stop at gen {gen} (no improvement)")
            break

        # Elitism
        elite_idx = np.argsort(fitness)[-elite_n:]
        new_pop = [population[i] for i in elite_idx]

        # Fill rest with tournament + crossover + mutation
        attempts = 0
        while len(new_pop) < pop_size and attempts < pop_size * 10:
            parent_a = tournament_select(population, fitness, tourn_k)
            parent_b = tournament_select(population, fitness, tourn_k)
            child = crossover(parent_a, parent_b, rec_rate)
            child = mutate(child, mut_rate, ti_ratio, max_subs, seed_seq)
            if is_plausible(child, seed_seq, cfg):
                new_pop.append(child)
            attempts += 1

        if len(new_pop) < pop_size:
            new_pop.extend(random.choices(population, k=pop_size - len(new_pop)))

        population = new_pop
        fitness = evaluate_fitness(model, population, seed_track, device, cfg)

        gen_best = float(fitness.max())
        if gen_best > best_fitness:
            best_fitness = gen_best
            best_seq = population[int(fitness.argmax())]
            no_improve_count = 0
        else:
            no_improve_count += 1

        # Log generation
        with open(gen_log_path, "a") as f:
            f.write(json.dumps({
                "gen": gen, "best_fitness": gen_best,
                "mean_fitness": float(fitness.mean()),
                "best_edit_dist": hamming(best_seq, seed_seq),
            }) + "\n")

        if gen % 20 == 0:
            log.info(f"Seed {seed_id} gen {gen}/{max_gen}: best={gen_best:.3f} "
                     f"edit_dist={hamming(best_seq, seed_seq)}")

    # Top-10 final population
    top10_idx = np.argsort(fitness)[-10:][::-1]
    final_population = [
        {"sequence": population[i], "fitness": float(fitness[i]),
         "edit_distance": hamming(population[i], seed_seq)}
        for i in top10_idx
    ]

    result = {
        "seed_id": seed_id,
        "seed_track": seed_track,
        "seed_natural_coverage": seed_natural_coverage,
        "final_population": final_population,
        "best_adversarial": {
            "sequence": best_seq,
            "edit_distance_from_seed": hamming(best_seq, seed_seq),
            "flashzoi_predicted_coverage": best_fitness,
            "enformer_predicted_coverage": None,   # filled by oracle scoring
            "dnabert2_regulatory_class_prob": None,
            "preserved_motifs": [],
            "added_motifs": [],
        },
        "generation_log": str(gen_log_path),
        "status": "complete",
    }

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    log.info(f"Seed {seed_id} done. Best fitness={best_fitness:.3f} "
             f"edit_dist={hamming(best_seq, seed_seq)}")
    return GASeedResult(**{k: result[k] for k in GASeedResult.__dataclass_fields__})
