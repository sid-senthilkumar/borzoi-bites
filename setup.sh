#!/usr/bin/env bash
# setup.sh — Run ONCE on the DGX Spark to create the rht conda environment.
# Idempotent: checks for existing env and packages before re-installing.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="rht"
SETUP_LOG="$REPO_DIR/logs/setup.log"
mkdir -p "$REPO_DIR/logs"
exec > >(tee -a "$SETUP_LOG") 2>&1

echo "=== Setup started at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "Repo: $REPO_DIR"

# ── conda env ───────────────────────────────────────────────────────────────
if conda env list | grep -q "^$ENV_NAME "; then
    echo "Conda env '$ENV_NAME' already exists — skipping creation."
else
    echo "Creating conda env '$ENV_NAME' with Python 3.11 ..."
    mamba create -n "$ENV_NAME" python=3.11 -y
fi

conda run -n "$ENV_NAME" pip install --upgrade pip

# ── PyTorch ─────────────────────────────────────────────────────────────────
if conda run -n "$ENV_NAME" python -c "import torch; assert torch.__version__.startswith('2.5')" 2>/dev/null; then
    echo "PyTorch 2.5.1 already installed."
else
    echo "Installing PyTorch 2.5.1 + CUDA 12.4 ..."
    conda run -n "$ENV_NAME" pip install torch==2.5.1 \
        --index-url https://download.pytorch.org/whl/cu124
fi

# ── FlashAttention-2 ────────────────────────────────────────────────────────
FA_INSTALLED=false
for FA_VER in "2.7.2.post1" "2.6.3" "2.5.9"; do
    if conda run -n "$ENV_NAME" python -c "from flash_attn import flash_attn_func" 2>/dev/null; then
        echo "FlashAttention already importable."
        FA_INSTALLED=true
        break
    fi
    echo "Trying flash-attn==$FA_VER ..."
    if conda run -n "$ENV_NAME" pip install "flash-attn==$FA_VER" \
            --no-build-isolation 2>>"$SETUP_LOG"; then
        if conda run -n "$ENV_NAME" python -c "
import torch
from flash_attn import flash_attn_func
q = torch.randn(1, 8, 16, 64, device='cuda', dtype=torch.bfloat16)
print(flash_attn_func(q, q, q).shape)
" 2>>"$SETUP_LOG"; then
            echo "FlashAttention $FA_VER verified OK."
            FA_INSTALLED=true
            break
        fi
    fi
    echo "flash-attn $FA_VER failed, trying next ..."
done

if [ "$FA_INSTALLED" = false ]; then
    echo "TIER-1: All FlashAttention versions failed. Halting setup." >&2
    echo '{"condition":"flash_attn_all_versions_failed","ts":"'$(date -u +%Y-%m-%dT%H:%M:%SZ)'"}' \
        >> "$REPO_DIR/logs/tier1_pending.jsonl"
    exit 1
fi

# ── Core deps ───────────────────────────────────────────────────────────────
echo "Installing core dependencies ..."
conda run -n "$ENV_NAME" pip install \
    borzoi-pytorch \
    "transformers==4.46" "datasets==3.0" "webdataset==0.2.100" \
    einops scipy scikit-learn matplotlib seaborn \
    pyfaidx pybigwig pysam \
    "wandb==0.18" \
    "triton==2.3.0" \
    pyyaml huggingface-hub safetensors \
    gsutil

# ── Verify ──────────────────────────────────────────────────────────────────
echo "Verifying FlashAttention on GPU ..."
conda run -n "$ENV_NAME" python -c "
import torch
from flash_attn import flash_attn_func
q = torch.randn(1, 8, 16, 64, device='cuda', dtype=torch.bfloat16)
out = flash_attn_func(q, q, q)
print('FlashAttention OK:', out.shape)
"

# ── Create directory skeleton ───────────────────────────────────────────────
for d in data/borzoi_corpus data/eval_sets data/adversarial_natural \
         data/webdataset_shards data/adversarial_results \
         checkpoints/pretrain checkpoints/attack \
         logs reports/daily reports/checkpoints final_report plots; do
    mkdir -p "$REPO_DIR/$d"
done

echo "=== Setup complete at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
