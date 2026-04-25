"""HyenaDNA OOD detector for Phase 3.

Uses HyenaDNA-32k as an out-of-distribution scorer. Different architecture and
training data from both Flashzoi and Enformer — OOD score vs. RHS separates
"found real regulatory motif" from "found model-specific exploit."
"""

import logging
from typing import Optional

import numpy as np
import torch

log = logging.getLogger(__name__)

HYENADNA_MODEL_ID = "LongSafari/hyenadna-large-1m-seqlen-hf"
MAX_SEQ_LEN = 32_768


class HyenaDNAOOD:
    def __init__(self, device: torch.device | str = "cuda",
                 model_id: str = HYENADNA_MODEL_ID):
        self.device = torch.device(device) if isinstance(device, str) else device
        self.model_id = model_id
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=True
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_id, trust_remote_code=True, num_labels=1
            ).to(self.device).eval()
            log.info(f"Loaded HyenaDNA from {self.model_id}")
        except Exception as e:
            raise RuntimeError(f"Failed to load HyenaDNA: {e}") from e

    def _center_crop(self, seq: str) -> str:
        if len(seq) <= MAX_SEQ_LEN:
            return seq
        mid = len(seq) // 2
        half = MAX_SEQ_LEN // 2
        return seq[mid - half: mid + half]

    @torch.no_grad()
    def likelihood_score(self, seq: str) -> float:
        """Higher = more in-distribution (genomic). Lower = OOD."""
        self._load()
        cropped = self._center_crop(seq)
        toks = self._tokenizer(
            cropped,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_SEQ_LEN,
        ).to(self.device)
        out = self._model(**toks)
        return float(out.logits[0, 0].cpu())

    def score_batch(self, seqs: list[str]) -> np.ndarray:
        return np.array([self.likelihood_score(s) for s in seqs])
