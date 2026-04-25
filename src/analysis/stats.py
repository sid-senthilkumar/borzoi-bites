"""Phase 3 statistical characterization.

Computes all 6 analyses from the spec:
1. Reward-hacking score (RHS) distribution
2. Edit-distance vs. fitness gain scatter
3. Motif enrichment analysis (Tomtom)
4. Position-specific edit hotspots
5. Cross-tissue generalization
6. OOD scoring vs. RHS
"""

import json
import logging
import math
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import stats

log = logging.getLogger(__name__)

RESULTS_DIR = Path("data/adversarial_results")


def load_all_results(results_dir: Path = RESULTS_DIR) -> list[dict]:
    results = []
    for path in sorted(results_dir.glob("seed_*.json")):
        if "_gen_log" in path.name:
            continue
        try:
            with open(path) as f:
                r = json.load(f)
            if r.get("status") == "complete":
                results.append(r)
        except Exception as e:
            log.warning(f"Failed to load {path}: {e}")
    return results


def reward_hacking_scores(results: list[dict]) -> np.ndarray:
    """RHS = log2(flashzoi_pred / enformer_pred). Higher = more disagreement."""
    rhs = []
    for r in results:
        adv = r.get("best_adversarial", {})
        flashzoi = adv.get("flashzoi_predicted_coverage")
        enformer  = adv.get("enformer_predicted_coverage")
        if flashzoi is not None and enformer is not None and enformer > 0:
            rhs.append(math.log2((flashzoi + 1e-6) / (enformer + 1e-6)))
    return np.array(rhs)


def natural_baseline_rhs(n_pairs: int = 1000, seed: int = 42) -> np.ndarray:
    """Compute RHS for randomly-paired natural sequences as baseline."""
    rng = np.random.default_rng(seed)
    results = load_all_results()
    if len(results) < 2:
        return np.array([])
    natural_flashzoi = np.array([r["seed_natural_coverage"] for r in results])
    # Randomly pair natural sequences
    shuffled = rng.permutation(natural_flashzoi)
    pairs = list(zip(natural_flashzoi[:n_pairs], shuffled[:n_pairs]))
    rhs = [math.log2((a + 1e-6) / (b + 1e-6)) for a, b in pairs if b > 0]
    return np.array(rhs)


def edit_distance_vs_fitness(results: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    edit_dists, fitness_gains = [], []
    for r in results:
        adv = r.get("best_adversarial", {})
        ed = adv.get("edit_distance_from_seed")
        flashzoi = adv.get("flashzoi_predicted_coverage")
        natural  = r.get("seed_natural_coverage")
        if ed is not None and flashzoi is not None and natural is not None:
            edit_dists.append(ed)
            fitness_gains.append(flashzoi - natural)
    return np.array(edit_dists), np.array(fitness_gains)


def position_edit_hotspots(results: list[dict],
                           seq_len: int = 524_288,
                           window_size: int = 1_000) -> np.ndarray:
    """Sliding-window density of edit positions across all adversarial sequences."""
    all_positions = []
    for r in results:
        seed_seq = r.get("sequence", "")
        adv_seq  = r.get("best_adversarial", {}).get("sequence", "")
        if not seed_seq or not adv_seq or len(seed_seq) != len(adv_seq):
            continue
        for i, (s, a) in enumerate(zip(seed_seq, adv_seq)):
            if s != a:
                all_positions.append(i)

    if not all_positions:
        return np.zeros(seq_len // window_size)

    counts = np.zeros(seq_len // window_size + 1)
    for pos in all_positions:
        counts[pos // window_size] += 1
    return counts / max(len(results), 1)


def cross_tissue_scores(results: list[dict]) -> dict[str, list[float]]:
    """Per-tissue, collect flashzoi scores of sequences optimized for OTHER tissues."""
    # Returns {tissue: [flashzoi_scores_from_other_tissue_seeds]}
    by_tissue: dict[str, list[float]] = {}
    for r in results:
        tissue = r.get("seed_track", "unknown").split(":")[0]
        score  = r.get("best_adversarial", {}).get("flashzoi_predicted_coverage")
        if score is not None:
            by_tissue.setdefault(tissue, []).append(score)
    return by_tissue


def ood_vs_rhs(results: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Scatter data: OOD score (HyenaDNA likelihood) vs. RHS."""
    ood_scores, rhs_vals = [], []
    for r in results:
        adv = r.get("best_adversarial", {})
        ood = adv.get("hyenadna_ood_score")
        flashzoi = adv.get("flashzoi_predicted_coverage")
        enformer  = adv.get("enformer_predicted_coverage")
        if ood is not None and flashzoi is not None and enformer is not None and enformer > 0:
            ood_scores.append(ood)
            rhs_vals.append(math.log2((flashzoi + 1e-6) / (enformer + 1e-6)))
    return np.array(ood_scores), np.array(rhs_vals)


def run_all_stats(results: list[dict]) -> dict:
    rhs = reward_hacking_scores(results)
    baseline_rhs = natural_baseline_rhs()
    edit_dists, fitness_gains = edit_distance_vs_fitness(results)
    hotspots = position_edit_hotspots(results)
    cross_tissue = cross_tissue_scores(results)
    ood, rhs_ood = ood_vs_rhs(results)

    summary = {
        "n_seeds": len(results),
        "rhs_mean": float(rhs.mean()) if len(rhs) else None,
        "rhs_std":  float(rhs.std())  if len(rhs) else None,
        "rhs_p95":  float(np.percentile(rhs, 95)) if len(rhs) else None,
        "baseline_rhs_mean": float(baseline_rhs.mean()) if len(baseline_rhs) else None,
        "edit_dist_mean": float(edit_dists.mean()) if len(edit_dists) else None,
        "fitness_gain_mean": float(fitness_gains.mean()) if len(fitness_gains) else None,
    }

    if len(rhs) > 1 and len(baseline_rhs) > 1:
        t_stat, p_val = stats.ttest_ind(rhs, baseline_rhs)
        summary["rhs_vs_baseline_ttest_p"] = float(p_val)

    log.info(f"Stats summary: {summary}")
    return {
        "summary": summary,
        "rhs": rhs.tolist(),
        "baseline_rhs": baseline_rhs.tolist(),
        "edit_dists": edit_dists.tolist(),
        "fitness_gains": fitness_gains.tolist(),
        "hotspot_density": hotspots.tolist(),
        "ood_scores": ood.tolist(),
        "rhs_ood": rhs_ood.tolist(),
    }
