#!/usr/bin/env bash
# run.sh — Main orchestrator for all three phases.
# Run from ~/reward-hacking-transfer on the DGX Spark.
# Usage: bash run.sh [--phase 1|2|3] [--no-resume]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="rht"
PHASE=1
NO_RESUME=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --phase) PHASE="$2"; shift 2 ;;
        --no-resume) NO_RESUME="--no-resume"; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

cd "$REPO_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export PYTHONPATH="$REPO_DIR:$PYTHONPATH"

# ── Daily digest cron (idempotent, register if not already registered) ──────
if ! crontab -l 2>/dev/null | grep -q "daily_digest.py"; then
    (crontab -l 2>/dev/null; echo "0 16 * * * cd $REPO_DIR && conda run -n $ENV_NAME python daily_digest.py") | crontab -
    echo "Registered daily digest cron (08:00 PT = 16:00 UTC)"
fi

case "$PHASE" in
    1)
        echo "=== Phase 1: Pretraining ==="

        # ── Data prep (idempotent) ────────────────────────────────────────
        if [ ! -f "data/borzoi_corpus_hashes.txt" ]; then
            echo "WARNING: No hash file found. Downloading Borzoi corpus ..."
            gsutil -m cp -r gs://borzoi-paper/data/ data/borzoi_corpus/ 2>&1 | tee logs/gsutil.log
        fi

        if [ ! "$(ls -A data/webdataset_shards/*.tar 2>/dev/null)" ]; then
            echo "Converting TFRecords → WebDataset ..."
            python src/training/tfrecord_to_webdataset.py \
                --input data/borzoi_corpus \
                --output data/webdataset_shards \
                --shard_size 2GB
        else
            echo "WebDataset shards already present, skipping conversion."
        fi

        if [ -f "data/borzoi_corpus_hashes.txt" ]; then
            python src/training/verify_data.py \
                --expected_hashes data/borzoi_corpus_hashes.txt \
                --data_dir data/borzoi_corpus
        fi

        # ── Train ─────────────────────────────────────────────────────────
        echo "Starting Phase 1 training ..."
        python src/training/train.py \
            --config configs/pretrain.yaml \
            --model-config configs/flashzoi_1B.yaml \
            $NO_RESUME

        echo "Phase 1 complete. Run eval and generate CP3 report."
        python -c "
from src.analysis.report import generate_report
# CP3 uses Phase 1 eval results already written to logs/eval_metrics.csv
print('CP3 content available in logs/eval_metrics.csv')
"
        ;;

    2)
        echo "=== Phase 2: Genetic Algorithm ==="
        # Find latest checkpoint
        LATEST=$(ls -t checkpoints/pretrain/step_*.pt 2>/dev/null | head -1)
        if [ -z "$LATEST" ]; then
            echo "ERROR: No Phase 1 checkpoint found. Run Phase 1 first."
            exit 1
        fi
        echo "Using checkpoint: $LATEST"
        python src/attack/run_phase2.py \
            --model-ckpt "$LATEST" \
            --config configs/ga_attack.yaml \
            --pretrain-config configs/pretrain.yaml \
            --model-config configs/flashzoi_1B.yaml
        ;;

    3)
        echo "=== Phase 3: Analysis and Report ==="
        python -c "
import logging
logging.basicConfig(level=logging.INFO)
from src.analysis.report import generate_report
path = generate_report()
print(f'Report generated: {path}')
print('Checkpoint 5 triggered — notify Sid.')
"
        ;;

    *)
        echo "Unknown phase: $PHASE. Use 1, 2, or 3."
        exit 1
        ;;
esac

echo "=== run.sh done (phase=$PHASE) ==="
