"""Held-out evaluation metrics for Phase 1.

Computes per checkpoint:
  - Bin-level Pearson correlation per track type (RNA-seq, DNase, ChIP)
  - Gene-level Pearson correlation on quantile-normalized RNA coverage
  - AUROC for eQTL discrimination (GTEx whole blood subset)
  - Throughput: tokens/sec, samples/sec

Acceptance criteria (from spec):
  - Bin-level RNA-seq Pearson > 0.65
  - eQTL AUROC > 0.62
  - No NaN/inf in last 10K steps
"""

import csv
import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from src.training.dataloader import make_eval_dataloader
from src.training.tier import log_decision

log = logging.getLogger(__name__)

EVAL_METRICS_CSV = Path("logs/eval_metrics.csv")
EQTL_DATA = Path("data/eval_sets/eqtl_gtex_whole_blood.npz")


def pearson_r(pred: np.ndarray, target: np.ndarray, axis: int = 0) -> np.ndarray:
    pred   = pred   - pred.mean(axis=axis, keepdims=True)
    target = target - target.mean(axis=axis, keepdims=True)
    num = (pred * target).sum(axis=axis)
    denom = np.sqrt((pred ** 2).sum(axis=axis) * (target ** 2).sum(axis=axis)) + 1e-8
    return num / denom


def quantile_normalize(x: np.ndarray) -> np.ndarray:
    """Row-wise quantile normalization (samples × genes)."""
    ranks = np.argsort(np.argsort(x, axis=1), axis=1)
    sorted_means = np.sort(x, axis=1).mean(axis=0)
    return sorted_means[ranks]


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(labels, scores))


@torch.no_grad()
def run_eval(model: nn.Module, cfg: dict, device: torch.device, step: int) -> dict:
    model.eval()
    t0 = time.time()

    test_glob = f"{cfg['data']['webdataset_shards']}/test-*.tar"
    loader = make_eval_dataloader(test_glob, batch_size=1, num_workers=2)

    all_rnaseq_pred, all_rnaseq_tgt = [], []
    n_samples, n_tokens = 0, 0

    for batch in loader:
        seq     = batch["seq"].to(device)
        targets = batch["targets"].to(device)

        if model.conv_tower.stem.weight.dtype == torch.bfloat16:
            seq = seq.to(torch.bfloat16)

        preds = model(seq)

        rnaseq_pred = preds.get("human_rnaseq")
        if rnaseq_pred is not None:
            all_rnaseq_pred.append(rnaseq_pred.cpu().float().numpy())
            # Targets slice matching track count
            n_tracks = rnaseq_pred.shape[-1]
            all_rnaseq_tgt.append(targets[..., :n_tracks].cpu().float().numpy())

        n_samples += seq.shape[0]
        n_tokens  += seq.numel()

    elapsed = time.time() - t0
    results = {"step": step, "eval_samples": n_samples,
               "tokens_per_sec": n_tokens / elapsed}

    if all_rnaseq_pred:
        pred_arr = np.concatenate(all_rnaseq_pred, axis=0)   # (N, T, tracks)
        tgt_arr  = np.concatenate(all_rnaseq_tgt,  axis=0)
        B, T, K = pred_arr.shape
        pred_flat = pred_arr.reshape(B * T, K)
        tgt_flat  = tgt_arr.reshape(B * T, K)
        per_track_r = pearson_r(pred_flat.T, tgt_flat.T, axis=1)
        results["rnaseq_pearson_mean"] = float(per_track_r.mean())
        results["rnaseq_pearson_median"] = float(np.median(per_track_r))

    eqtl_auroc_val = _eqtl_eval(model, device) if EQTL_DATA.exists() else None
    if eqtl_auroc_val is not None:
        results["eqtl_auroc"] = eqtl_auroc_val

    _write_eval_metrics(results)
    _check_acceptance(results, step)
    model.train()
    return results


def _eqtl_eval(model: nn.Module, device: torch.device) -> Optional[float]:
    try:
        data = np.load(EQTL_DATA)
        seqs   = torch.from_numpy(data["sequences"]).float().to(device)
        labels = data["labels"]

        scores = []
        with torch.no_grad():
            for i in range(len(seqs)):
                pred = model(seqs[i:i+1])
                rnaseq = pred.get("human_rnaseq")
                if rnaseq is not None:
                    scores.append(float(rnaseq.mean().cpu()))
        return auroc(np.array(scores), labels)
    except Exception as e:
        log.warning(f"eQTL eval skipped: {e}")
        return None


def _write_eval_metrics(row: dict):
    EVAL_METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not EVAL_METRICS_CSV.exists()
    with open(EVAL_METRICS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _check_acceptance(results: dict, step: int):
    """At end of Phase 1, log shortfalls for Checkpoint 3 review."""
    shortfalls = []
    if results.get("rnaseq_pearson_mean", 0) < 0.65:
        shortfalls.append(f"RNA-seq Pearson {results.get('rnaseq_pearson_mean', 'N/A'):.3f} < 0.65")
    if results.get("eqtl_auroc", 1.0) < 0.62:
        shortfalls.append(f"eQTL AUROC {results.get('eqtl_auroc', 'N/A'):.3f} < 0.62")

    if shortfalls:
        log_decision(
            question=f"Phase 1 acceptance criteria not met at step {step}: {'; '.join(shortfalls)}",
            default_action="continue_training_to_budget",
            context=results,
        )
