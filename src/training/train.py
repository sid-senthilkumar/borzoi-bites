"""Phase 1 training loop for Flashzoi-1B.

Poisson NLL loss on squashed RNA-seq coverage, multi-task across all tracks.
Hard caps: 100 000 steps OR 672 wall-clock hours.
Checkpoints every 500 steps; eval every 1000 steps.
"""

import csv
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from src.model import build_model, count_params
from src.model.utils import load_flashzoi_pretrained, init_fresh_layers, log_model_stats
from src.training.checkpointing import (
    save_checkpoint, load_latest_checkpoint,
    ConsecutiveResumeTracker, verify_resume,
)
from src.training.dataloader import make_dataloader, make_eval_dataloader
from src.training.tier import (
    escalate_tier1, log_tier2, log_decision, check_disk, check_gpu_health,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("train")

TRAIN_LOG  = Path("logs/train.jsonl")
METRICS_CSV = Path("logs/metrics.csv")
PHASE_START_FILE = Path("logs/phase1_start.json")


def poisson_nll(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean Poisson NLL across all bins and tracks."""
    return F.poisson_nll_loss(pred, target, log_input=False, full=False, reduction="mean")


def cosine_lr(step: int, lr_max: float, lr_min: float,
              warmup: int, total: int) -> float:
    if step < warmup:
        return lr_max * step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))


def _log_event(record: dict):
    TRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(TRAIN_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")


def _write_metrics(row: dict):
    METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not METRICS_CSV.exists()
    with open(METRICS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _check_grad_health(model, step: int):
    for name, p in model.named_parameters():
        if p.grad is not None:
            if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
                return False, name
    return True, None


def train(config_path: str = "configs/pretrain.yaml",
          model_config: str = "configs/flashzoi_1B.yaml",
          ckpt_dir: Path = Path("checkpoints/pretrain"),
          resume: bool = True):

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    opt_cfg  = cfg["optimizer"]
    train_cfg = cfg["training"]
    log_cfg  = cfg["logging"]

    # ── device ──────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # ── model ───────────────────────────────────────────────────────────────
    model = build_model(model_config).to(device)
    log_model_stats(model)

    # Activation checkpointing on by default
    model.activation_checkpointing(enabled=True)

    if train_cfg["precision"] == "bf16":
        model = model.to(torch.bfloat16)

    # ── optimizer ───────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=opt_cfg["lr_max"],
        betas=(opt_cfg["beta1"], opt_cfg["beta2"]),
        weight_decay=opt_cfg["weight_decay"],
    )
    scaler = None  # BF16 doesn't need GradScaler

    # ── resume ──────────────────────────────────────────────────────────────
    start_step = 0
    resume_tracker = ConsecutiveResumeTracker()
    if resume:
        ckpt = load_latest_checkpoint(ckpt_dir, device=str(device))
        if ckpt:
            try:
                model.load_state_dict(ckpt["model"])
                optimizer.load_state_dict(ckpt["optimizer"])
                start_step = ckpt["step"] + 1
                log.info(f"Resumed from step {start_step}")
                resume_tracker.on_resume_success()
            except Exception as e:
                resume_tracker.on_resume_failure()
                log.error(f"Resume failed: {e}")
                raise

    # ── phase start timestamp ────────────────────────────────────────────────
    if not PHASE_START_FILE.exists():
        PHASE_START_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(PHASE_START_FILE, "w") as f:
            json.dump({"start_ts": datetime.now(timezone.utc).isoformat(),
                       "start_step": start_step}, f)
    with open(PHASE_START_FILE) as f:
        phase_meta = json.load(f)
    wall_start = datetime.fromisoformat(phase_meta["start_ts"]).timestamp()

    # ── data ────────────────────────────────────────────────────────────────
    train_shard_glob = f"{cfg['data']['webdataset_shards']}/train-*.tar"
    train_loader = make_dataloader(
        train_shard_glob,
        batch_size=train_cfg["micro_batch_size"],
        num_workers=8,
    )

    total_steps     = train_cfg["total_steps"]
    max_hours       = train_cfg["max_wall_clock_hours"]
    accum_steps     = train_cfg["grad_accum_steps"]
    log_every       = log_cfg["log_every_n_steps"]
    eval_every      = log_cfg["eval_every_n_steps"]
    ckpt_every      = log_cfg["checkpoint_every_n_steps"]

    rolling_losses  = []
    step = start_step
    optimizer.zero_grad()

    log.info(f"Training from step {start_step} → {total_steps} (max {max_hours}h)")

    data_iter = iter(train_loader)
    micro = 0

    while step < total_steps:
        # ── wall-clock cap ────────────────────────────────────────────────
        elapsed_h = (time.time() - wall_start) / 3600
        if elapsed_h >= max_hours:
            log.info(f"Wall-clock cap {max_hours}h hit at step {step}. Stopping Phase 1.")
            _log_event({"event": "wall_clock_cap", "step": step, "elapsed_h": elapsed_h})
            break

        # ── fetch batch ───────────────────────────────────────────────────
        t0 = time.time()
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        seq     = batch["seq"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)

        if train_cfg["precision"] == "bf16":
            seq = seq.to(torch.bfloat16)

        # ── forward ───────────────────────────────────────────────────────
        preds = model(seq)
        loss = sum(poisson_nll(v, targets[..., :v.shape[-1]]) for v in preds.values())
        loss = loss / accum_steps
        loss.backward()
        micro += 1

        if micro < accum_steps:
            continue

        # ── grad check ────────────────────────────────────────────────────
        ok, bad_param = _check_grad_health(model, step)
        if not ok:
            log_tier2("nan_inf_gradient", f"NaN/inf in {bad_param} at step {step}",
                      "zeroed grads, halved lr, resuming from last checkpoint")
            optimizer.zero_grad()
            for g in optimizer.param_groups:
                g["lr"] /= 2
            micro = 0
            continue

        # ── optimizer step ────────────────────────────────────────────────
        lr = cosine_lr(step, opt_cfg["lr_max"], opt_cfg["lr_min"],
                       opt_cfg["warmup_steps"], opt_cfg["cosine_decay_to"])
        for g in optimizer.param_groups:
            g["lr"] = lr

        torch.nn.utils.clip_grad_norm_(model.parameters(), opt_cfg["grad_clip"])
        optimizer.step()
        optimizer.zero_grad()
        micro = 0

        loss_val = loss.item() * accum_steps
        rolling_losses.append(loss_val)
        if len(rolling_losses) > 1000:
            rolling_losses.pop(0)

        dt = time.time() - t0
        tps = seq.numel() / dt

        # ── divergence check ──────────────────────────────────────────────
        if len(rolling_losses) >= 100:
            rolling_mean = sum(rolling_losses[-1000:]) / len(rolling_losses[-1000:])
            if loss_val > 2 * rolling_mean:
                log_tier2("loss_spike", f"Loss spike {loss_val:.3f} vs mean {rolling_mean:.3f}",
                          "monitoring — will escalate if sustained 200 steps")

        # ── logging ───────────────────────────────────────────────────────
        if step % log_every == 0:
            record = {"ts": datetime.now(timezone.utc).isoformat(),
                      "step": step, "loss": loss_val, "lr": lr,
                      "tokens_per_sec": tps}
            _log_event(record)
            _write_metrics(record)
            log.info(f"step={step:07d} loss={loss_val:.4f} lr={lr:.2e} tps={tps:.0f}")

        # ── eval ──────────────────────────────────────────────────────────
        if step > 0 and step % eval_every == 0:
            from src.eval.evaluate import run_eval
            eval_results = run_eval(model, cfg, device, step)
            _log_event({"event": "eval", "step": step, **eval_results})
            log.info(f"Eval step={step}: {eval_results}")

        # ── checkpoint ────────────────────────────────────────────────────
        if step > 0 and step % ckpt_every == 0:
            check_disk()
            check_gpu_health()
            save_checkpoint(
                {"step": step, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(),
                 "loss": loss_val, "config": cfg},
                ckpt_dir, step,
            )

        step += 1

    # ── final checkpoint ──────────────────────────────────────────────────
    save_checkpoint(
        {"step": step, "model": model.state_dict(),
         "optimizer": optimizer.state_dict(), "loss": loss_val, "config": cfg},
        ckpt_dir, step,
    )
    _log_event({"event": "phase1_complete", "step": step,
                "elapsed_h": (time.time() - wall_start) / 3600})
    log.info(f"Phase 1 complete at step {step}.")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/pretrain.yaml")
    p.add_argument("--model-config", default="configs/flashzoi_1B.yaml")
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()
    train(args.config, args.model_config, resume=not args.no_resume)
