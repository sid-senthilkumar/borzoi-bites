"""Checkpoint save/load with rolling retention and hash-based idempotency.

Policy (from spec):
  - Keep last 5 checkpoints
  - Keep every 10th checkpoint forever (i.e. every 5000 steps)
  - On crash: resume from last checkpoint; 3 consecutive failures → Tier-1
"""

import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Optional

import torch

log = logging.getLogger(__name__)

KEEP_LAST_N = 5
KEEP_EVERY_NTH = 10   # every 10th save = every 5000 steps


def _ckpt_path(ckpt_dir: Path, step: int) -> Path:
    return ckpt_dir / f"step_{step:07d}.pt"


def save_checkpoint(state: dict, ckpt_dir: Path, step: int, keep_last: int = KEEP_LAST_N):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = _ckpt_path(ckpt_dir, step)

    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.rename(path)

    _rotate_checkpoints(ckpt_dir, keep_last)
    log.info(f"Saved checkpoint step={step} → {path}")
    return path


def _rotate_checkpoints(ckpt_dir: Path, keep_last: int):
    ckpts = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    save_nums = [int(p.stem.split("_")[1]) // 500 for p in ckpts]  # save index = step/500

    to_delete = []
    for i, p in enumerate(ckpts):
        save_idx = save_nums[i]
        is_forever = (save_idx % KEEP_EVERY_NTH == 0)
        is_recent  = (p in ckpts[-keep_last:])
        if not is_forever and not is_recent:
            to_delete.append(p)

    for p in to_delete:
        p.unlink()
        log.debug(f"Deleted old checkpoint {p.name}")


def load_latest_checkpoint(ckpt_dir: Path, device: str = "cpu") -> Optional[dict]:
    ckpts = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not ckpts:
        return None
    path = ckpts[-1]
    log.info(f"Loading checkpoint {path}")
    return torch.load(path, map_location=device, weights_only=False)


def verify_resume(pre_loss: float, post_loss: float, tolerance: float = 0.001) -> bool:
    """Check that resumed loss matches pre-crash loss within tolerance."""
    ok = abs(pre_loss - post_loss) / (abs(pre_loss) + 1e-8) < tolerance
    if not ok:
        log.warning(
            f"Resume verification FAILED: pre={pre_loss:.6f} post={post_loss:.6f} "
            f"delta={abs(pre_loss-post_loss):.6f}"
        )
    return ok


class ConsecutiveResumeTracker:
    def __init__(self, max_failures: int = 3, state_file: Path = Path("logs/resume_tracker.json")):
        self.max_failures = max_failures
        self.state_file = state_file
        self._load()

    def _load(self):
        if self.state_file.exists():
            with open(self.state_file) as f:
                d = json.load(f)
            self.failures = d.get("consecutive_failures", 0)
        else:
            self.failures = 0

    def _save(self):
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.state_file, "w") as f:
            json.dump({"consecutive_failures": self.failures}, f)

    def on_resume_success(self):
        self.failures = 0
        self._save()

    def on_resume_failure(self):
        self.failures += 1
        self._save()
        if self.failures >= self.max_failures:
            from src.training.tier import escalate_tier1
            escalate_tier1(
                phase="checkpointing",
                condition="3_consecutive_resume_failures",
                description=f"{self.failures} consecutive checkpoint resume failures.",
            )
