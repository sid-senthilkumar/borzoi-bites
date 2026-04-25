"""Model utility functions: weight loading, param counting, BF16 helpers."""

import json
import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

log = logging.getLogger(__name__)


def load_flashzoi_pretrained(model: nn.Module, hf_repo: str = "johahi/flashzoi-replicate-0",
                              device: str = "cpu") -> nn.Module:
    """Copy conv_tower, first 8 transformer layers, and output heads from Flashzoi base."""
    from huggingface_hub import hf_hub_download
    import safetensors.torch as st

    ckpt_path = hf_hub_download(repo_id=hf_repo, filename="model.safetensors")
    src = st.load_file(ckpt_path, device=device)

    dst = model.state_dict()
    copied, skipped = 0, 0
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape:
            dst[k] = v
            copied += 1
        else:
            skipped += 1

    model.load_state_dict(dst, strict=False)
    log.info(f"Loaded {copied} tensors from {hf_repo}, skipped {skipped}")
    return model


def init_fresh_layers(model: nn.Module, std: float = 0.02):
    """Xavier/scaled-normal init for freshly added transformer layers."""
    for name, p in model.named_parameters():
        if "layers.8" in name or any(f"layers.{i}" in name for i in range(8, 16)):
            if p.dim() >= 2:
                nn.init.normal_(p, mean=0.0, std=std)
            elif p.dim() == 1:
                nn.init.zeros_(p)


def model_size_bytes(model: nn.Module, dtype=torch.bfloat16) -> int:
    bits = {torch.float32: 32, torch.float16: 16, torch.bfloat16: 16}[dtype]
    return sum(p.numel() for p in model.parameters()) * bits // 8


def log_model_stats(model: nn.Module):
    from .flashzoi import count_params
    n = count_params(model)
    bf16_gb = model_size_bytes(model, torch.bfloat16) / 1e9
    fp32_gb = model_size_bytes(model, torch.float32) / 1e9
    log.info(
        f"Flashzoi-1B: {n / 1e9:.3f}B params | "
        f"BF16={bf16_gb:.2f}GB | FP32={fp32_gb:.2f}GB | "
        f"AdamW static~{bf16_gb + fp32_gb * 3:.1f}GB"
    )
