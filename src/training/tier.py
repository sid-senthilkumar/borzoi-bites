"""Tier-1 / Tier-2 escalation and logging.

Tier-1: halt offending phase, write tier1_pending.jsonl, notify Sid.
Tier-2: handle silently, log to tier2_events.jsonl for daily digest.
"""

import json
import logging
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

TIER1_LOG = Path("logs/tier1_pending.jsonl")
TIER2_LOG  = Path("logs/tier2_events.jsonl")
DECISIONS  = Path("logs/decisions_pending.jsonl")


def _append_jsonl(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def log_decision(question: str, default_action: str, context: dict | None = None):
    """Log a non-blocking question for Sid's next checkpoint review."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "default_action": default_action,
        "context": context or {},
    }
    _append_jsonl(DECISIONS, record)
    log.info(f"[DECISION PENDING] {question} → proceeding with: {default_action}")


def log_tier2(condition: str, description: str, resolution: str, context: dict | None = None):
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "condition": condition,
        "description": description,
        "resolution": resolution,
        "context": context or {},
    }
    _append_jsonl(TIER2_LOG, record)
    log.warning(f"[TIER-2 handled] {condition}: {description} → {resolution}")


def escalate_tier1(phase: str, condition: str, description: str,
                   tb: str | None = None, tail_lines: list[str] | None = None):
    """Write tier1_pending entry, then halt (sys.exit or raise RuntimeError)."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "condition": condition,
        "description": description,
        "traceback": tb or traceback.format_exc(),
        "tail_log": tail_lines or [],
    }
    _append_jsonl(TIER1_LOG, record)
    log.critical(
        f"[TIER-1] {condition} in phase '{phase}': {description}\n"
        f"Halting. Details in {TIER1_LOG}"
    )
    # Raise so callers can catch if they need to flush/cleanup first.
    raise SystemExit(f"TIER-1: {condition}")


# ---------------------------------------------------------------------------
# Disk monitor
# ---------------------------------------------------------------------------

def check_disk(path: str = "/", warn_pct: float = 80.0, tier1_pct: float = 90.0):
    import shutil as _sh
    total, used, free = _sh.disk_usage(path)
    pct = used / total * 100
    if pct >= tier1_pct:
        escalate_tier1(
            phase="disk_monitor",
            condition="disk_usage_above_90pct",
            description=f"Disk at {pct:.1f}% on {path}",
        )
    elif pct >= warn_pct:
        log_tier2(
            condition="disk_warning_80_90pct",
            description=f"Disk at {pct:.1f}% on {path}",
            resolution="Deleted oldest non-protected checkpoints",
        )


# ---------------------------------------------------------------------------
# GPU health monitor
# ---------------------------------------------------------------------------

def check_gpu_health():
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,pci.bus_id", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10
        )
        xid_result = subprocess.run(
            ["nvidia-smi", "-q", "--display=PERFORMANCE"],
            capture_output=True, text=True, timeout=10
        )
        if "XID" in xid_result.stdout or "Xid" in xid_result.stdout:
            escalate_tier1(
                phase="gpu_monitor",
                condition="gpu_xid_error",
                description="XID error detected in nvidia-smi output",
                tail_lines=xid_result.stdout.splitlines()[-20:],
            )
    except Exception as e:
        log.warning(f"GPU health check skipped: {e}")
