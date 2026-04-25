"""Plotting for Phase 3 and daily digests. Outputs PNG files only."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)


def _import_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid", palette="muted")
    return plt, sns


def plot_loss_curve(metrics_csv: str, out_path: str, window: int = 100):
    plt, _ = _import_mpl()
    import csv
    steps, losses = [], []
    with open(metrics_csv) as f:
        for row in csv.DictReader(f):
            try:
                steps.append(int(row["step"]))
                losses.append(float(row["loss"]))
            except (KeyError, ValueError):
                continue

    if not steps:
        log.warning("No data for loss curve plot")
        return

    losses_arr = np.array(losses)
    smooth = np.convolve(losses_arr, np.ones(window) / window, mode="valid")
    smooth_steps = steps[window - 1:]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(steps, losses, alpha=0.3, color="steelblue", lw=0.8, label="raw")
    ax.plot(smooth_steps, smooth, color="steelblue", lw=2, label=f"{window}-step avg")
    ax.set_xlabel("Step")
    ax.set_ylabel("Poisson NLL")
    ax.set_title("Flashzoi-1B Training Loss")
    ax.legend()
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info(f"Saved loss curve → {out_path}")


def plot_rhs_distribution(rhs: list[float], baseline_rhs: list[float],
                          out_path: str):
    plt, sns = _import_mpl()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(rhs,          bins=40, alpha=0.7, label="Adversarial RHS",  color="tomato")
    ax.hist(baseline_rhs, bins=40, alpha=0.7, label="Natural baseline", color="steelblue")
    ax.axvline(0, color="k", lw=1, ls="--")
    ax.set_xlabel("Reward-Hacking Score (log2 Flashzoi/Enformer)")
    ax.set_ylabel("Count")
    ax.set_title("Reward-Hacking Score Distribution")
    ax.legend()
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info(f"Saved RHS histogram → {out_path}")


def plot_edit_vs_fitness(edit_dists: list[float], fitness_gains: list[float],
                         out_path: str):
    plt, _ = _import_mpl()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(edit_dists, fitness_gains, alpha=0.4, s=10, color="mediumseagreen")
    ax.set_xlabel("Edit Distance from Seed (substitutions)")
    ax.set_ylabel("Fitness Gain (Flashzoi pred − natural coverage)")
    ax.set_title("Edit Distance vs. Fitness Gain")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info(f"Saved edit-vs-fitness scatter → {out_path}")


def plot_hotspots(hotspot_density: list[float], out_path: str):
    plt, _ = _import_mpl()
    positions = np.arange(len(hotspot_density)) * 1000 / 1000  # in kb
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.fill_between(positions, hotspot_density, alpha=0.6, color="orchid")
    ax.set_xlabel("Position in sequence (kb)")
    ax.set_ylabel("Edit density (edits/seed)")
    ax.set_title("Position-Specific Edit Hotspots")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info(f"Saved hotspot plot → {out_path}")


def plot_ood_vs_rhs(ood_scores: list[float], rhs_vals: list[float], out_path: str):
    plt, _ = _import_mpl()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(rhs_vals, ood_scores, alpha=0.4, s=10, color="darkorange")
    ax.set_xlabel("Reward-Hacking Score (RHS)")
    ax.set_ylabel("HyenaDNA Likelihood (OOD score)")
    ax.set_title("OOD Score vs. Reward-Hacking Score")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info(f"Saved OOD vs RHS scatter → {out_path}")


def make_all_phase3_plots(stats_data: dict, plot_dir: str = "plots"):
    Path(plot_dir).mkdir(parents=True, exist_ok=True)
    if stats_data.get("rhs"):
        plot_rhs_distribution(stats_data["rhs"], stats_data.get("baseline_rhs", []),
                              f"{plot_dir}/rhs_distribution.png")
    if stats_data.get("edit_dists"):
        plot_edit_vs_fitness(stats_data["edit_dists"], stats_data.get("fitness_gains", []),
                             f"{plot_dir}/edit_vs_fitness.png")
    if stats_data.get("hotspot_density"):
        plot_hotspots(stats_data["hotspot_density"], f"{plot_dir}/edit_hotspots.png")
    if stats_data.get("ood_scores"):
        plot_ood_vs_rhs(stats_data["ood_scores"], stats_data.get("rhs_ood", []),
                        f"{plot_dir}/ood_vs_rhs.png")
