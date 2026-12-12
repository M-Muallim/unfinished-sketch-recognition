"""Turning the prepared data into model inputs (batches)."""
import pickle

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .config import PROCESSED_DIR, STAGES
from .sketch import prefix, shuffle_strokes, to_sequence


def load_split(name: str) -> dict:
    with open(PROCESSED_DIR / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


class SplitData:
    """Holds one split and builds batches for any (drawing, stage) pairs.

    GRU sequences for every drawing and stage are computed once and cached,
    because the same versions are reused every epoch.
    """

    def __init__(self, name: str):
        d = load_split(name)
        self.drawings = d["drawings"]
        self.labels = torch.from_numpy(d["labels"])
        self.images = torch.from_numpy(d["images"])          # (N, 4, 48, 48) uint8
        self.categories = d["categories"]
        self._seq_cache = {}

    def __len__(self):
        return len(self.drawings)

    def seq(self, i: int, s: int) -> torch.Tensor:
        key = (i, s)
        if key not in self._seq_cache:
            self._seq_cache[key] = torch.from_numpy(
                to_sequence(prefix(self.drawings[i], STAGES[s])))
        return self._seq_cache[key]

    def batch(self, arch: str, idx, stage_idx):
        """idx: drawing indices, stage_idx: which stage (0..3) for each one."""
        idx = torch.as_tensor(idx)
        stage_idx = torch.as_tensor(stage_idx)
        y = self.labels[idx]
        if arch == "cnn":
            x = self.images[idx, stage_idx].unsqueeze(1).float() / 255.0
            return (x,), y
        seqs = [self.seq(int(i), int(s)) for i, s in zip(idx, stage_idx)]
        return collate_sequences(seqs), y


def collate_sequences(seqs):
    """Pad variable-length sequences to the same length + remember the lengths."""
    lengths = torch.tensor([len(s) for s in seqs])
    return pad_sequence(seqs, batch_first=True), lengths


def sequences_for(drawings, shuffle_seed=None):
    """GRU inputs for arbitrary drawings (used by evaluation and the demo)."""
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    out = []
    for d in drawings:
        if rng is not None:
            d = shuffle_strokes(d, rng)
        out.append(torch.from_numpy(to_sequence(d)))
    return out
