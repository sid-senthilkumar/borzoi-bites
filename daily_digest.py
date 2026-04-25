"""Daily digest generator — runs at 08:00 PT, writes reports/daily/YYYY-MM-DD.md."""

import csv
import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
log = logging.getLogger("digest")

METRICS_CSV  = Path("logs/metrics.csv")
TIER2_LOG    = Path("logs/tier2_events.jsonl")
DECISIONS    = Path("logs/decisions_pending.jsonl")
PHASE1_START = Path("logs/phase1_start.json")
PLOT_DIR     = Path("plots")


def _read_recent_metrics(n_steps: int = 1000) -> list[dict]:
    if not METRICS_CSV.exists():
        return []
    rows = []
    with open(METRICS_CSV) as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows[-n_steps:]


def _tail_jsonl(path: Path, n: int = 50) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    events = []
    for line in lines[-n:]:
        try:
            events.append(json.loads(line))
        except Exception:
            pass
    return events


def _phase_info() -> dict:
    if PHASE1_START.exists():
        with open(PHASE1_START) as f:
            meta = json.load(f)
        start = datetime.fromisoformat(meta["start_ts"])
        elapsed_h = (datetime.now(timezone.utc) - start).total_seconds() / 3600
        return {"phase": "1 — Pretraining", "elapsed_h": elapsed_h,
                "start_step": meta.get("start_step", 0)}
    phase2_start = Path("logs/phase2_start.json")
    if phase2_start.exists():
        with open(phase2_start) as f:
            meta = json.load(f)
        start = datetime.fromisoformat(meta["start_ts"])
        elapsed_h = (datetime.now(timezone.utc) - start).total_seconds() / 3600
        return {"phase": "2 — Genetic Algorithm", "elapsed_h": elapsed_h}
    return {"phase": "unknown", "elapsed_h": 0}


def generate(output_dir: Path = Path("reports/daily")):
    output_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_path = output_dir / f"{today}.md"

    metrics = _read_recent_metrics()
    tier2   = _tail_jsonl(TIER2_LOG, n=100)
    decisions = _tail_jsonl(DECISIONS, n=20)
    phase   = _phase_info()

    # Loss stats
    if metrics:
        losses = [float(r["loss"]) for r in metrics if "loss" in r]
        mean_loss = sum(losses) / len(losses) if losses else None
        delta_loss = (losses[-1] - losses[0]) if len(losses) > 1 else 0
        last_step  = int(metrics[-1].get("step", 0))
        tps_vals   = [float(r.get("tokens_per_sec", 0)) for r in metrics if "tokens_per_sec" in r]
        mean_tps   = sum(tps_vals) / len(tps_vals) if tps_vals else 0
        std_tps    = (sum((x - mean_tps) ** 2 for x in tps_vals) / max(len(tps_vals), 1)) ** 0.5
    else:
        mean_loss = delta_loss = last_step = mean_tps = std_tps = None

    # Budget consumed
    budget_pct = None
    if last_step:
        with open("configs/pretrain.yaml") as f:
            cfg = yaml.safe_load(f)
        total = cfg["training"]["total_steps"]
        budget_pct = last_step / total * 100

    # Generate loss plot
    plot_path = None
    try:
        from src.analysis.plots import plot_loss_curve
        plot_path = f"plots/{today}_loss.png"
        plot_loss_curve(str(METRICS_CSV), plot_path)
    except Exception as e:
        log.warning(f"Plot generation failed: {e}")

    # Build report
    lines = [
        f"# Daily digest — {today}",
        f"",
        f"## Status",
        f"- Phase: {phase['phase']}",
        f"- Progress: {f'{budget_pct:.1f}%' if budget_pct is not None else 'N/A'} of phase budget consumed",
        f"- Wall-clock since launch: {phase['elapsed_h']:.1f}h",
        f"",
        f"## Last 24h",
        f"- Steps completed: {last_step or 'N/A'}",
        f"- Throughput: {f'{mean_tps:.0f} ± {std_tps:.0f} tokens/sec' if mean_tps else 'N/A'}",
        f"- Loss: {f'{losses[-1]:.4f}' if metrics and losses else 'N/A'}"
        f"  (24h delta: {f'{delta_loss:+.4f}' if delta_loss is not None else 'N/A'})",
        f"",
        f"## Tier-2 events handled",
    ]

    today_tier2 = [e for e in tier2 if e.get("ts", "")[:10] == today]
    if today_tier2:
        for ev in today_tier2:
            lines.append(f"- **{ev.get('condition')}**: {ev.get('description')} → {ev.get('resolution')}")
    else:
        lines.append("none")

    lines += [
        f"",
        f"## Tier-1 events",
        "none" if not Path("logs/tier1_pending.jsonl").exists() else "**SEE logs/tier1_pending.jsonl**",
        f"",
        f"## Decisions pending Sid review (non-blocking)",
    ]

    if decisions:
        for d in decisions[-5:]:
            lines.append(f"- {d.get('question')} (default: {d.get('default_action')})")
    else:
        lines.append("none")

    lines += [
        f"",
        f"## Forecast tomorrow",
        f"Continuing Phase {phase['phase']} per spec.",
    ]

    if plot_path and Path(plot_path).exists():
        lines += [f"", f"## Plot", f"![24h loss curve]({plot_path})"]

    out_path.write_text("\n".join(lines))
    log.info(f"Digest written to {out_path}")
    return out_path


if __name__ == "__main__":
    generate()
