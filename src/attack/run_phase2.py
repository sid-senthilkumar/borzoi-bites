"""Phase 2 orchestrator: run GA on all 1000 seeds.

Usage:
    python src/attack/run_phase2.py \
        --model-ckpt checkpoints/pretrain/step_0100000.pt \
        --config configs/ga_attack.yaml
"""

import argparse
import concurrent.futures
import json
import logging
import time
from pathlib import Path

import torch
import yaml

from src.attack.ga import run_ga_on_seed
from src.attack.seed_sampler import sample_seeds
from src.model import build_model
from src.oracle.enformer import EnformerOracle
from src.oracle.dnabert2 import DNABERT2Oracle
from src.training.tier import escalate_tier1, log_tier2, check_disk

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s")
log = logging.getLogger("phase2")

PHASE2_START = Path("logs/phase2_start.json")
RESULTS_DIR  = Path("data/adversarial_results")


def score_with_oracles(seeds_batch: list[dict], enformer: EnformerOracle,
                       dnabert2: DNABERT2Oracle, results_dir: Path):
    """Annotate best_adversarial with oracle scores."""
    for seed in seeds_batch:
        out_path = results_dir / f"seed_{seed['seed_id']}.json"
        if not out_path.exists():
            continue
        with open(out_path) as f:
            result = json.load(f)
        if result.get("best_adversarial", {}).get("enformer_predicted_coverage") is not None:
            continue

        best_seq = result["best_adversarial"]["sequence"]
        try:
            enformer_cov = enformer.score(best_seq, seed["tissue"])
            result["best_adversarial"]["enformer_predicted_coverage"] = enformer_cov
        except Exception as e:
            log_tier2("oracle_enformer_failure", str(e), "skipped this seed's enformer score")
            result["best_adversarial"]["enformer_predicted_coverage"] = None

        try:
            dnabert2_prob = dnabert2.regulatory_prob(best_seq)
            result["best_adversarial"]["dnabert2_regulatory_class_prob"] = dnabert2_prob
        except Exception as e:
            log_tier2("oracle_dnabert2_failure", str(e), "skipped this seed's dnabert2 score")
            result["best_adversarial"]["dnabert2_regulatory_class_prob"] = None

        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-ckpt", required=True, type=Path)
    parser.add_argument("--config",     default="configs/ga_attack.yaml")
    parser.add_argument("--pretrain-config", default="configs/pretrain.yaml")
    parser.add_argument("--model-config",    default="configs/flashzoi_1B.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    total_max_h = cfg["resources"]["total_max_wall_clock_hours"]
    n_parallel  = cfg["resources"]["sequences_in_parallel"]

    # ── load model ──────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model_config).to(device)
    ckpt = torch.load(args.model_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    log.info(f"Loaded Flashzoi-1B from {args.model_ckpt}")

    # ── load oracles ────────────────────────────────────────────────────────
    enformer = EnformerOracle(device=device)
    dnabert2 = DNABERT2Oracle(device=device)

    # ── sample seeds ────────────────────────────────────────────────────────
    seeds = sample_seeds(args.config, args.pretrain_config)
    log.info(f"Running GA on {len(seeds)} seeds, {n_parallel} in parallel")

    # ── record phase start ──────────────────────────────────────────────────
    if not PHASE2_START.exists():
        with open(PHASE2_START, "w") as f:
            import json as _j
            from datetime import datetime, timezone
            _j.dump({"start_ts": datetime.now(timezone.utc).isoformat()}, f)

    import json as _j
    from datetime import datetime, timezone
    with open(PHASE2_START) as f:
        wall_start = datetime.fromisoformat(_j.load(f)["start_ts"]).timestamp()

    completed = 0
    oracle_failure_count = 0
    oracle_failure_threshold = len(seeds) * 0.10  # 10% of batch

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_parallel) as pool:
        futures = {
            pool.submit(run_ga_on_seed,
                        seed["seed_id"], seed["sequence"], seed["tissue"],
                        seed["natural_coverage"], model, device, cfg, RESULTS_DIR): seed
            for seed in seeds
        }
        for fut in concurrent.futures.as_completed(futures):
            seed = futures[fut]
            try:
                fut.result()
                completed += 1
            except Exception as e:
                log_tier2("ga_seed_failure", f"Seed {seed['seed_id']}: {e}",
                          "seed skipped, continuing")
                oracle_failure_count += 1

            # Oracle failure rate check (Tier-1 if >10%)
            if oracle_failure_count > oracle_failure_threshold:
                escalate_tier1(
                    phase="phase2_ga",
                    condition="oracle_inference_failure_rate_above_10pct",
                    description=f"{oracle_failure_count}/{completed} seeds failed",
                )

            # Wall-clock cap
            elapsed_h = (time.time() - wall_start) / 3600
            if elapsed_h >= total_max_h:
                log.warning(f"Phase 2 wall-clock cap {total_max_h}h hit. Stopping.")
                pool.shutdown(wait=False, cancel_futures=True)
                break

            check_disk()
            if completed % 10 == 0:
                log.info(f"Phase 2 progress: {completed}/{len(seeds)} seeds complete")

    # ── score with oracles ──────────────────────────────────────────────────
    log.info("Running oracle scoring on completed seeds ...")
    score_with_oracles(seeds, enformer, dnabert2, RESULTS_DIR)

    log.info(f"Phase 2 complete. {completed} seeds processed.")


if __name__ == "__main__":
    main()
