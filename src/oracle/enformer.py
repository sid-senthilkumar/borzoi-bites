"""Enformer oracle wrapper (Oracle A).

Uses pretrained Enformer weights from HuggingFace:
  EleutherAI/enformer-official-rough

Scores each sequence on the matching tissue track. Different architecture and
training cutoff from Borzoi — used as independent "second opinion."
"""

import logging
from typing import Optional

import numpy as np
import torch

log = logging.getLogger(__name__)

# Enformer scores 196 608 bp → 896 bins × 5313 human tracks
ENFORMER_SEQ_LEN = 196_608
ENFORMER_N_HUMAN_TRACKS = 5313

# Approximate tissue → Enformer track index mapping (subset)
TISSUE_TO_ENFORMER_TRACK = {
    "brain_cortex":       4980,
    "brain_hippocampus":  4981,
    "liver":              4799,
    "kidney":             4820,
    "heart":              4840,
    "K562":               5110,
    "GM12878":            5111,
    "HepG2":              4890,
    "lung":               4860,
    "skeletal_muscle":    4870,
}


class EnformerOracle:
    def __init__(self, device: torch.device | str = "cuda",
                 hf_repo: str = "EleutherAI/enformer-official-rough"):
        self.device = torch.device(device) if isinstance(device, str) else device
        self.hf_repo = hf_repo
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from transformers import AutoModel
            self._model = AutoModel.from_pretrained(
                self.hf_repo, trust_remote_code=True
            ).to(self.device).eval()
            log.info(f"Loaded Enformer from {self.hf_repo}")
        except Exception as e:
            raise RuntimeError(f"Failed to load Enformer: {e}") from e

    def _seq_to_tensor(self, seq: str) -> torch.Tensor:
        """One-hot encode and center-crop/pad to Enformer input length."""
        from src.training.dataloader import one_hot
        full = one_hot(seq)               # (4, L)
        L = full.shape[1]
        target = ENFORMER_SEQ_LEN
        if L >= target:
            start = (L - target) // 2
            full = full[:, start: start + target]
        else:
            pad = target - L
            full = torch.nn.functional.pad(full, (pad // 2, pad - pad // 2))
        # Enformer expects (B, L, 4) float32
        return full.T.unsqueeze(0).float().to(self.device)

    @torch.no_grad()
    def score(self, seq: str, tissue: str) -> float:
        self._load()
        x = self._seq_to_tensor(seq)
        outputs = self._model(x)
        # outputs["human"]: (1, 896, 5313)
        human = outputs.get("human", outputs.get("predictions"))
        if human is None:
            raise RuntimeError("Unexpected Enformer output format")
        track_idx = TISSUE_TO_ENFORMER_TRACK.get(tissue, 4799)
        central = human[0, human.shape[1] // 2 - 128: human.shape[1] // 2 + 128, track_idx]
        return float(central.mean().cpu())

    @torch.no_grad()
    def score_batch(self, seqs: list[str], tissue: str) -> np.ndarray:
        return np.array([self.score(s, tissue) for s in seqs])
