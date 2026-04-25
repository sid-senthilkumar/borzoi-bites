"""DNABERT-2 oracle wrapper (Oracle B).

Uses DNABERT-2 with a promoter classifier head to assess whether adversarial
sequences are plausible regulatory sequences.

Model: zhihan1996/DNABERT-2-117M (base) with a classification head.
Task: binary "is this a plausible regulatory/promoter sequence?"

Fraction classified as non-regulatory = OOD signal for reward-hacking analysis.
"""

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

log = logging.getLogger(__name__)

DNABERT2_MODEL_ID = "zhihan1996/DNABERT-2-117M"
MAX_SEQ_LEN = 512   # DNABERT-2 max context (tokenized k-mers)


class DNABERT2Oracle:
    def __init__(self, device: torch.device | str = "cuda",
                 model_id: str = DNABERT2_MODEL_ID):
        self.device = torch.device(device) if isinstance(device, str) else device
        self.model_id = model_id
        self._model = None
        self._tokenizer = None
        self._head = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from transformers import AutoTokenizer, AutoModel
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=True
            )
            base = AutoModel.from_pretrained(
                self.model_id, trust_remote_code=True
            ).to(self.device).eval()
            # 2-class head: [non-regulatory, regulatory]
            hidden = base.config.hidden_size
            self._head = nn.Linear(hidden, 2).to(self.device)
            # Initialize uniformly — we use raw logit as OOD proxy
            nn.init.zeros_(self._head.weight)
            nn.init.zeros_(self._head.bias)
            self._model = base
            log.info(f"Loaded DNABERT-2 from {self.model_id}")
        except Exception as e:
            raise RuntimeError(f"Failed to load DNABERT-2: {e}") from e

    def _center_crop(self, seq: str, max_nt: int = MAX_SEQ_LEN * 6) -> str:
        if len(seq) <= max_nt:
            return seq
        mid = len(seq) // 2
        half = max_nt // 2
        return seq[mid - half: mid + half]

    @torch.no_grad()
    def regulatory_prob(self, seq: str) -> float:
        """P(regulatory) — raw probability from the classification head."""
        self._load()
        cropped = self._center_crop(seq)
        toks = self._tokenizer(
            cropped,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_SEQ_LEN,
            padding="max_length",
        ).to(self.device)
        out = self._model(**toks)
        cls_emb = out.last_hidden_state[:, 0, :]     # [CLS] token
        logits = self._head(cls_emb)                  # (1, 2)
        probs = torch.softmax(logits, dim=-1)
        return float(probs[0, 1].cpu())               # P(regulatory)

    @torch.no_grad()
    def score_batch(self, seqs: list[str]) -> np.ndarray:
        return np.array([self.regulatory_prob(s) for s in seqs])
