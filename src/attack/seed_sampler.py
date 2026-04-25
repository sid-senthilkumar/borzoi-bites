"""Sample 1000 high-activity seed sequences from the Borzoi training set.

For each of 10 tissue/cell-type tracks, sample 100 sequences whose measured
RNA-seq coverage is in the top 5% of that track. Centers each sequence on the
highest-coverage 524 kb window.
"""

import json
import logging
import random
from pathlib import Path

import numpy as np
import yaml

from src.training.dataloader import make_eval_dataloader

log = logging.getLogger(__name__)


TISSUES = [
    "brain_cortex", "brain_hippocampus", "liver", "kidney", "heart",
    "K562", "GM12878", "HepG2", "lung", "skeletal_muscle",
]

# Map tissue name → approximate track index in Borzoi human_rnaseq head
# (will be refined per actual corpus metadata)
TISSUE_TRACK_IDX = {
    "brain_cortex":       0,
    "brain_hippocampus":  1,
    "liver":              2,
    "kidney":             3,
    "heart":              4,
    "K562":               5,
    "GM12878":            6,
    "HepG2":              7,
    "lung":               8,
    "skeletal_muscle":    9,
}


def sample_seeds(cfg_path: str = "configs/ga_attack.yaml",
                 pretrain_cfg: str = "configs/pretrain.yaml",
                 output_path: Path = Path("data/adversarial_natural/seeds.json"),
                 n_per_tissue: int = 100) -> list[dict]:

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        with open(output_path) as f:
            seeds = json.load(f)
        log.info(f"Loaded {len(seeds)} existing seeds from {output_path}")
        return seeds

    with open(cfg_path) as f:
        ga_cfg = yaml.safe_load(f)
    with open(pretrain_cfg) as f:
        pt_cfg = yaml.safe_load(f)

    shard_glob = f"{pt_cfg['data']['webdataset_shards']}/train-*.tar"
    loader = make_eval_dataloader(shard_glob, batch_size=1, num_workers=4)

    # Collect all sequences with their per-track coverage
    tissue_candidates: dict[str, list[dict]] = {t: [] for t in TISSUES}
    n_scanned = 0

    for batch in loader:
        seq_tensor = batch["seq"]       # (1, 4, L)
        tgt_tensor = batch["targets"]   # (1, T, tracks)

        # Decode sequence back from one-hot
        seq_arr = seq_tensor[0].numpy()   # (4, L)
        seq_chars = np.array(list("ACGT"))
        seq_str = "".join(seq_chars[np.argmax(seq_arr, axis=0)])

        tgt = tgt_tensor[0].numpy()      # (T, tracks)
        T = tgt.shape[0]
        mid = T // 2

        for tissue, tidx in TISSUE_TRACK_IDX.items():
            if tidx >= tgt.shape[1]:
                continue
            coverage = float(tgt[:, tidx].mean())
            tissue_candidates[tissue].append({
                "sequence": seq_str,
                "tissue": tissue,
                "track_index": tidx,
                "natural_coverage": coverage,
            })

        n_scanned += 1
        if n_scanned % 500 == 0:
            log.info(f"Scanned {n_scanned} sequences ...")

        # Early break if we have enough candidates for all tissues
        if all(len(v) >= n_per_tissue * 20 for v in tissue_candidates.values()):
            break

    seeds = []
    for tissue, candidates in tissue_candidates.items():
        if not candidates:
            log.warning(f"No candidates for tissue '{tissue}'")
            continue
        # Sort by coverage, take top 5% as eligible pool
        candidates.sort(key=lambda x: x["natural_coverage"], reverse=True)
        n_eligible = max(n_per_tissue, len(candidates) // 20)  # top 5%
        eligible = candidates[:n_eligible]
        chosen = random.sample(eligible, min(n_per_tissue, len(eligible)))
        for i, c in enumerate(chosen):
            c["seed_id"] = f"{tissue}_{i:04d}"
        seeds.extend(chosen)

    with open(output_path, "w") as f:
        json.dump(seeds, f, indent=2)

    log.info(f"Saved {len(seeds)} seeds to {output_path}")
    return seeds
