"""WebDataset-based dataloader for Borzoi/Flashzoi training corpus.

One-hot encodes 524 288 bp DNA windows. Labels are squashed RNA-seq coverage
tensors with shape (T, total_tracks) where T = seq_len / 128.
"""

import io
import math
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import webdataset as wds
import yaml


VOCAB = {"A": 0, "C": 1, "G": 2, "T": 3}


def one_hot(seq: str) -> torch.Tensor:
    """Convert ACGT string → (4, L) float32 tensor. N → uniform 0.25."""
    L = len(seq)
    x = torch.zeros(4, L, dtype=torch.float32)
    for i, c in enumerate(seq.upper()):
        idx = VOCAB.get(c)
        if idx is not None:
            x[idx, i] = 1.0
        else:
            x[:, i] = 0.25
    return x


def squash(coverage: np.ndarray, pseudocount: float = 1.0) -> np.ndarray:
    """log1p-squash as in Borzoi. Input shape: (T, tracks)."""
    return np.log1p(coverage + pseudocount)


def _decode_sample(sample: dict) -> dict | None:
    try:
        seq = sample["seq.txt"].decode()
        targets = np.frombuffer(sample["targets.npy"], dtype=np.float32).copy()
        n_tracks = targets.size // (len(seq) // 128)
        targets = targets.reshape(-1, n_tracks)
        return {
            "seq": one_hot(seq),
            "targets": torch.from_numpy(squash(targets)),
        }
    except Exception:
        return None


def make_dataloader(shard_glob: str, batch_size: int, num_workers: int = 8,
                    shuffle_buffer: int = 1000) -> wds.WebLoader:
    dataset = (
        wds.WebDataset(shard_glob, shardshuffle=True, nodesplitter=wds.split_by_node)
        .shuffle(shuffle_buffer)
        .map(_decode_sample)
        .select(lambda x: x is not None)
        .batched(batch_size, partial=False)
    )
    return wds.WebLoader(dataset, num_workers=num_workers, batch_size=None)


def make_eval_dataloader(shard_glob: str, batch_size: int = 1,
                          num_workers: int = 4) -> wds.WebLoader:
    dataset = (
        wds.WebDataset(shard_glob, shardshuffle=False)
        .map(_decode_sample)
        .select(lambda x: x is not None)
        .batched(batch_size, partial=True)
    )
    return wds.WebLoader(dataset, num_workers=num_workers, batch_size=None)
