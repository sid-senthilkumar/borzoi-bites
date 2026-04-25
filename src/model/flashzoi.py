"""Flashzoi-1B: widened + deepened Flashzoi model for reward-hacking study.

Architecture reference: Hingerl et al., Bioinformatics 41:btaf467, 2025.
Scale target: ~1.02B parameters (verify with count_params after instantiation).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import yaml


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------

def precompute_freqs_cis(dim: int, seq_len: int, base: int = 10000) -> torch.Tensor:
    theta = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(seq_len).float()
    freqs = torch.outer(t, theta)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rope(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    B, H, T, D = x.shape
    x_ = x.float().reshape(B, H, T, D // 2, 2)
    x_complex = torch.view_as_complex(x_)
    freqs = freqs_cis[:T].unsqueeze(0).unsqueeze(0)
    x_rot = x_complex * freqs
    return torch.view_as_real(x_rot).reshape(B, H, T, D).to(x.dtype)


# ---------------------------------------------------------------------------
# Convolutional tower (identical to base Flashzoi — do not modify)
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 5, pool: int = 2):
        super().__init__()
        self.norm = nn.BatchNorm1d(in_ch)
        self.act = nn.GELU()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, padding=kernel // 2)
        self.pool = nn.MaxPool1d(pool) if pool > 1 else nn.Identity()

    def forward(self, x):
        return self.pool(self.conv(self.act(self.norm(x))))


class ConvTower(nn.Module):
    """7-block conv tower that reduces 524 288 bp → 4096 tokens at stride 128."""

    def __init__(self, n_blocks: int = 7, base_filters: int = 512,
                 pool_size: int = 2, seq_channels: int = 4):
        super().__init__()
        self.stem = nn.Conv1d(seq_channels, base_filters, 15, padding=7)
        channels = [base_filters * (2 ** min(i, 3)) for i in range(n_blocks)]
        self.blocks = nn.ModuleList()
        for i, (c_in, c_out) in enumerate(zip([base_filters] + channels, channels)):
            self.blocks.append(ConvBlock(c_in, c_out, pool=pool_size))
        self.out_channels = channels[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for blk in self.blocks:
            x = blk(x)
        return x.permute(0, 2, 1)  # (B, T, C)


# ---------------------------------------------------------------------------
# SwiGLU FFN
# ---------------------------------------------------------------------------

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj   = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.down_proj(self.drop(F.silu(self.gate_proj(x)) * self.up_proj(x)))


# ---------------------------------------------------------------------------
# GQA attention with FlashAttention-2 or fallback
# ---------------------------------------------------------------------------

class GQAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int,
                 head_dim: int, dropout: float = 0.0, attn_impl: str = "flash_attn_2"):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_rep = n_heads // n_kv_heads
        self.attn_impl = attn_impl

        self.q_proj  = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj  = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj  = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj  = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        B, H, T, D = x.shape
        if self.n_rep == 1:
            return x
        return x.unsqueeze(2).expand(B, H, self.n_rep, T, D).reshape(B, H * self.n_rep, T, D)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, freqs_cis)
        k = apply_rope(k, freqs_cis)
        k = self._repeat_kv(k)
        v = self._repeat_kv(v)

        if self.attn_impl == "flash_attn_2":
            try:
                from flash_attn import flash_attn_func
                q_ = q.transpose(1, 2).contiguous()
                k_ = k.transpose(1, 2).contiguous()
                v_ = v.transpose(1, 2).contiguous()
                out = flash_attn_func(q_, k_, v_, dropout_p=self.drop.p if self.training else 0.0)
                out = out.reshape(B, T, self.n_heads * self.head_dim)
            except ImportError:
                out = self._sdp_attn(q, k, v, B, T)
        else:
            out = self._sdp_attn(q, k, v, B, T)

        return self.o_proj(out)

    def _sdp_attn(self, q, k, v, B, T):
        scale = self.head_dim ** -0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v)
        return out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, head_dim, d_ff, dropout, attn_impl):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = GQAttention(d_model, n_heads, n_kv_heads, head_dim, dropout, attn_impl)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = SwiGLU(d_model, d_ff, dropout)

    def forward(self, x, freqs_cis):
        x = x + self.attn(self.norm1(x), freqs_cis)
        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Output heads
# ---------------------------------------------------------------------------

class OutputHead(nn.Module):
    def __init__(self, d_model: int, n_tracks: int):
        super().__init__()
        self.proj = nn.Linear(d_model, n_tracks)

    def forward(self, x):
        return F.softplus(self.proj(x))


# ---------------------------------------------------------------------------
# Flashzoi-1B
# ---------------------------------------------------------------------------

class Flashzoi1B(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        ct = m["conv_tower"]
        tr = m["transformer"]
        oh = m["output_heads"]

        self.conv_tower = ConvTower(
            n_blocks=ct["n_blocks"],
            base_filters=ct["base_filters"],
            pool_size=ct["pool_size"],
        )
        conv_out_dim = self.conv_tower.out_channels
        self.input_proj = nn.Linear(conv_out_dim, tr["d_model"], bias=False)

        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=tr["d_model"],
                n_heads=tr["n_heads"],
                n_kv_heads=tr["n_kv_heads"],
                head_dim=tr["head_dim"],
                d_ff=tr["d_ff"],
                dropout=tr["dropout"],
                attn_impl=tr["attn_impl"],
            )
            for _ in range(tr["n_layers"])
        ])
        self.norm = nn.LayerNorm(tr["d_model"])

        # Output heads — one per assay type
        self.heads = nn.ModuleDict({
            name: OutputHead(tr["d_model"], n_tracks)
            for name, n_tracks in oh.items()
        })

        # Pre-compute RoPE frequencies (static buffer)
        max_seq = 8192
        freqs = precompute_freqs_cis(tr["head_dim"], max_seq, base=tr.get("rope_base", 10000))
        self.register_buffer("freqs_cis", freqs, persistent=False)

        self._cfg = cfg

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x: (B, 4, L) one-hot DNA → dict of (B, T, tracks) predictions."""
        h = self.conv_tower(x)       # (B, T, conv_dim)
        h = self.input_proj(h)       # (B, T, d_model)
        freqs = self.freqs_cis
        for layer in self.layers:
            h = layer(h, freqs)
        h = self.norm(h)
        return {name: head(h) for name, head in self.heads.items()}

    def activation_checkpointing(self, enabled: bool = True):
        from torch.utils.checkpoint import checkpoint
        if enabled:
            for layer in self.layers:
                layer._orig_forward = layer.forward
                def make_ckpt(l):
                    def ckpt_fwd(x, freqs):
                        return checkpoint(l._orig_forward, x, freqs, use_reentrant=False)
                    return ckpt_fwd
                layer.forward = make_ckpt(layer)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_model(config_path: str = "configs/flashzoi_1B.yaml") -> Flashzoi1B:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    model = Flashzoi1B(cfg)
    n = count_params(model)
    assert 0.95e9 <= n <= 1.10e9, (
        f"Parameter count {n:.3e} outside expected range [0.95e9, 1.10e9]. "
        "Config is wrong — abort. Do not guess-fix."
    )
    return model
