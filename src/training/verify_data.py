"""Verify downloaded Borzoi corpus shards against expected SHA-256 hashes.

Usage:
    python src/training/verify_data.py --expected_hashes data/borzoi_corpus_hashes.txt
"""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

from src.training.tier import escalate_tier1, log_tier2

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def load_expected(hash_file: Path) -> dict[str, str]:
    expected = {}
    with open(hash_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) == 2:
                digest, fname = parts
                expected[fname.strip()] = digest.lower()
    return expected


def verify(data_dir: Path, expected: dict[str, str], max_retries: int = 3) -> bool:
    failures = []
    for rel_path, exp_hash in expected.items():
        fpath = data_dir / rel_path
        if not fpath.exists():
            failures.append((rel_path, "missing"))
            continue
        actual = sha256(fpath)
        if actual != exp_hash.lower():
            failures.append((rel_path, f"hash mismatch: expected {exp_hash} got {actual}"))

    if not failures:
        log.info(f"All {len(expected)} shards verified OK.")
        return True

    log.error(f"{len(failures)} shard(s) failed verification:")
    for f, reason in failures:
        log.error(f"  {f}: {reason}")
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected_hashes", required=True, type=Path)
    parser.add_argument("--data_dir", default="data/borzoi_corpus", type=Path)
    args = parser.parse_args()

    expected = load_expected(args.expected_hashes)
    ok = verify(args.data_dir, expected)

    if not ok:
        escalate_tier1(
            phase="data_verification",
            condition="data_corruption_detected",
            description=f"Hash verification failed for shards in {args.data_dir}",
        )

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
