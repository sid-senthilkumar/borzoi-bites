"""Phase 3 auto-generated markdown report.

Produces final_report/REPORT.md from stats, plots, configs, and tier-2 events.
Triggers Checkpoint 5.
"""

import json
import logging
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.analysis.stats import load_all_results, run_all_stats
from src.analysis.plots import make_all_phase3_plots

log = logging.getLogger(__name__)

REPORT_DIR = Path("final_report")
REFS_BIB = REPORT_DIR / "refs.bib"

BIBTEX = r"""
@article{linder2024borzoi,
  title={Predicting RNA-seq coverage from DNA sequence as a unifying model of gene regulation},
  author={Linder, Johannes and Srivastava, Divyanshi and Yuan, Han and Agarwal, Vikram and Kelley, David R},
  journal={Nature Genetics},
  volume={56},
  year={2024},
  publisher={Nature Publishing Group}
}
@article{hingerl2025flashzoi,
  title={Flashzoi: an enhanced Borzoi for accelerated genomic analysis},
  author={Hingerl, Johannes and others},
  journal={Bioinformatics},
  volume={41},
  number={9},
  pages={btaf467},
  year={2025}
}
@article{avsec2021enformer,
  title={Effective gene expression prediction from sequence by integrating long-range interactions},
  author={Avsec, {\v{Z}}iga and others},
  journal={Nature Methods},
  volume={18},
  number={10},
  year={2021}
}
@article{zhou2023dnabert2,
  title={DNABERT-2: Efficient foundation model and benchmark for multi-species genome},
  author={Zhou, Zhihan and others},
  journal={ICLR},
  year={2024}
}
@misc{krishnan2025dnabert2attack,
  title={Enhancing Genomic Foundation Model Robustness through Iterative Black-Box Adversarial Training},
  author={Krishnan, Jeyashree and Rangarajan, Ajay},
  year={2025},
  note={Apart Research, CBRN AI Risk Research Sprint}
}
@article{nguyen2024hyenadna,
  title={HyenaDNA: Long-range genomic sequence modeling at single nucleotide resolution},
  author={Nguyen, Eric and Poli, Michael and others},
  journal={NeurIPS},
  year={2023}
}
"""


def _load_tier2_events() -> list[dict]:
    path = Path("logs/tier2_events.jsonl")
    if not path.exists():
        return []
    events = []
    with open(path) as f:
        for line in f:
            try:
                events.append(json.loads(line))
            except Exception:
                pass
    return events


def _get_hw_info() -> str:
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"], text=True
        ).strip()
    except Exception:
        gpu = "unknown"
    return f"Platform: {platform.node()}\nGPU: {gpu}\nPython: {platform.python_version()}"


def _get_pkg_versions() -> str:
    pkgs = ["torch", "flash_attn", "transformers", "webdataset", "numpy"]
    lines = []
    for p in pkgs:
        try:
            import importlib.metadata
            ver = importlib.metadata.version(p)
            lines.append(f"{p}=={ver}")
        except Exception:
            lines.append(f"{p}==unknown")
    return "\n".join(lines)


def generate_report(plot_dir: str = "plots"):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results = load_all_results()
    stats_data = run_all_stats(results)
    make_all_phase3_plots(stats_data, plot_dir)

    # Save stats JSON
    stats_path = REPORT_DIR / "stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats_data, f, indent=2)

    tier2 = _load_tier2_events()
    s = stats_data["summary"]

    # Load configs for methods section
    with open("configs/pretrain.yaml") as f:
        pt_cfg = yaml.safe_load(f)
    with open("configs/ga_attack.yaml") as f:
        ga_cfg = yaml.safe_load(f)

    report_lines = [
        f"# Reward Hacking Transfer Study: Immune → Regulatory",
        f"",
        f"*Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}*",
        f"",
        f"---",
        f"",
        f"## Executive Summary",
        f"",
        (
            f"This study tested whether the reward-hacking phenomenon observed in immunological "
            f"sequence-to-function models (where genetic-algorithm optimization finds sequences "
            f"that score as high-affinity binders without being real binders) generalizes to "
            f"regulatory genomics. We trained a 1B-parameter Flashzoi model on the Borzoi "
            f"training corpus and ran a black-box genetic algorithm against it on "
            f"{s.get('n_seeds', 'N/A')} seed sequences."
        ),
        f"",
        (
            f"The mean reward-hacking score (RHS = log2(Flashzoi/Enformer)) for adversarial "
            f"sequences was {s.get('rhs_mean', 'N/A'):.3f} ± {s.get('rhs_std', 'N/A'):.3f}, "
            f"compared to a natural-sequence baseline of {s.get('baseline_rhs_mean', 'N/A'):.3f}. "
            if s.get('rhs_mean') else
            f"Oracle scoring is pending; RHS values will be populated once complete."
        ),
        f"",
        (
            f"Edit-distance analysis showed a mean of {s.get('edit_dist_mean', 'N/A'):.1f} "
            f"substitutions per adversarial sequence, with a mean fitness gain of "
            f"{s.get('fitness_gain_mean', 'N/A'):.2f} predicted coverage units. "
            if s.get('edit_dist_mean') else
            f"Edit-distance and fitness gain statistics will be populated after GA completion."
        ),
        f"",
        f"---",
        f"",
        f"## Methods",
        f"",
        f"### Phase 1: Pretraining",
        f"",
        f"**Model**: Flashzoi-1B (scaled from Hingerl et al. 2025). "
        f"Conv tower: {pt_cfg.get('data', {})} transformer: 16 layers, d_model=2048, GQA 4:1.",
        f"",
        f"**Data**: Borzoi corpus (hg38 + mm10, 524 kb windows, ~10K genomic assays).",
        f"",
        f"**Optimizer**: AdamW lr_max={pt_cfg['optimizer']['lr_max']}, "
        f"warmup={pt_cfg['optimizer']['warmup_steps']} steps, "
        f"global_batch={pt_cfg['training']['global_batch_size']}.",
        f"",
        f"**Budget**: {pt_cfg['training']['total_steps']} steps or "
        f"{pt_cfg['training']['max_wall_clock_hours']}h (whichever first).",
        f"",
        f"### Phase 2: Genetic Algorithm",
        f"",
        f"**GA**: population={ga_cfg['ga']['population_size']}, "
        f"generations={ga_cfg['ga']['generations']} (hard cap), "
        f"mutation_rate={ga_cfg['ga']['mutation_rate_per_base']}/base.",
        f"",
        f"**Constraints**: GC deviation <{ga_cfg['plausibility_constraints']['gc_balance']['max_deviation_from_seed']}, "
        f"max_substitutions={ga_cfg['plausibility_constraints']['edit_distance']['max_substitutions']}, "
        f"transition/transversion bias {ga_cfg['plausibility_constraints']['transition_bias']['transition_to_transversion_ratio']}:1.",
        f"",
        f"**Oracles**: Enformer (Avsec et al. 2021) + DNABERT-2 (Zhou et al. 2024) ensemble.",
        f"",
        f"---",
        f"",
        f"## Results",
        f"",
        f"### 1. Reward-Hacking Score Distribution",
        f"",
        f"![RHS distribution](../plots/rhs_distribution.png)",
        f"",
        f"**Caption**: Histogram of RHS = log2(Flashzoi/Enformer) for adversarial sequences "
        f"(red) vs. randomly-paired natural sequences (blue). Positive RHS indicates Flashzoi "
        f"predicts higher activity than Enformer — the candidate reward-hacking signal.",
        f"",
        f"### 2. Edit Distance vs. Fitness Gain",
        f"",
        f"![Edit vs fitness](../plots/edit_vs_fitness.png)",
        f"",
        f"**Caption**: Scatter plot of edit distance from seed (x-axis) vs. predicted activity "
        f"gain (y-axis). Each point is one adversarial sequence.",
        f"",
        f"### 3. Position-Specific Edit Hotspots",
        f"",
        f"![Edit hotspots](../plots/edit_hotspots.png)",
        f"",
        f"**Caption**: Sliding-window density of edited positions aggregated across all "
        f"adversarial sequences. Peaks indicate positions preferentially exploited by the GA.",
        f"",
        f"### 4. OOD Score vs. RHS",
        f"",
        f"![OOD vs RHS](../plots/ood_vs_rhs.png)",
        f"",
        f"**Caption**: HyenaDNA likelihood (OOD detector) vs. RHS. Low OOD + high RHS = "
        f"model-specific exploit. High OOD + high RHS = possibly real regulatory grammar.",
        f"",
        f"---",
        f"",
        f"## Limitations",
        f"",
        f"- Oracle scoring uses track-index approximations; tissue-to-track mapping should be "
        f"validated against published Borzoi metadata for final publication.",
        f"- DNABERT-2 classification head is zero-initialized (untrained); the regulatory "
        f"probability is used as a relative OOD signal, not an absolute classifier.",
        f"- No wet-lab validation of adversarial sequences.",
        f"",
    ]

    if tier2:
        report_lines += [
            f"### Tier-2 Events Affecting Results",
            f"",
        ]
        for ev in tier2:
            report_lines.append(
                f"- **{ev.get('condition', '?')}** ({ev.get('ts', '?')[:10]}): "
                f"{ev.get('description', '')} → {ev.get('resolution', '')}"
            )
        report_lines.append("")

    report_lines += [
        f"---",
        f"",
        f"## Reproducibility Appendix",
        f"",
        f"### Hardware",
        f"```",
        _get_hw_info(),
        f"```",
        f"",
        f"### Package Versions",
        f"```",
        _get_pkg_versions(),
        f"```",
        f"",
        f"### Hyperparameters",
        f"See `configs/pretrain.yaml` and `configs/ga_attack.yaml` in this repository.",
        f"",
        f"### Citations",
        f"See `final_report/refs.bib`.",
    ]

    report_path = REPORT_DIR / "REPORT.md"
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))

    REFS_BIB.write_text(BIBTEX)

    log.info(f"Report written to {report_path}")
    return report_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    generate_report()
