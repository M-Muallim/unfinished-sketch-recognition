"""Phase 1: download, sample, split and pre-render the data.

Run:  python -m src.prepare_data

Steps
  1. Download the simplified .ndjson file of each category (if missing).
  2. Keep drawings the Quick, Draw! game recognised (cleaner labels) and
     randomly sample 2,000 per category with a fixed seed.
  3. Split ORIGINAL drawings 70/15/15, stratified by category. Every partial
     version of a drawing later inherits its drawing's split, so no drawing
     can leak from training into validation or test.
  4. Pre-render the 48x48 CNN images for every stage (saves time in training).
"""
import json
import pickle
import urllib.request

import numpy as np

from .config import (CATEGORIES, DATA_SEED, DRAWINGS_PER_CLASS, PROCESSED_DIR,
                     RAW_DIR, SPLIT_FRACTIONS, STAGES)
from .sketch import prefix, render

URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{}.ndjson"


def download(cat: str):
    path = RAW_DIR / f"{cat}.ndjson"
    if not path.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        print(f"downloading {cat} ...")
        urllib.request.urlretrieve(URL.format(cat), path)
    return path


def sample_category(cat: str, rng: np.random.Generator):
    drawings = []
    with open(download(cat)) as f:
        for line in f:
            d = json.loads(line)
            if d["recognized"]:
                drawings.append(d["drawing"])
    idx = rng.choice(len(drawings), size=min(DRAWINGS_PER_CLASS, len(drawings)),
                     replace=False)
    print(f"{cat:10s} recognised={len(drawings):7d}  sampled={len(idx)}")
    return [drawings[i] for i in idx]


def main():
    rng = np.random.default_rng(DATA_SEED)
    splits = {"train": [], "val": [], "test": []}
    for label, cat in enumerate(CATEGORIES):
        ds = sample_category(cat, rng)
        order = rng.permutation(len(ds))          # stratified: split per class
        n_tr = int(round(SPLIT_FRACTIONS[0] * len(ds)))
        n_va = int(round(SPLIT_FRACTIONS[1] * len(ds)))
        parts = {"train": order[:n_tr], "val": order[n_tr:n_tr + n_va],
                 "test": order[n_tr + n_va:]}
        for name, ids in parts.items():
            splits[name] += [(ds[i], label) for i in ids]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        drawings = [d for d, _ in items]
        labels = np.array([y for _, y in items], dtype=np.int64)
        # images[i, s] = drawing i rendered at stage s
        images = np.zeros((len(drawings), len(STAGES), 48, 48), dtype=np.uint8)
        for i, d in enumerate(drawings):
            for s, st in enumerate(STAGES):
                images[i, s] = render(prefix(d, st))
        with open(PROCESSED_DIR / f"{name}.pkl", "wb") as f:
            pickle.dump({"drawings": drawings, "labels": labels,
                         "images": images, "categories": CATEGORIES}, f)
        n_strokes = np.array([len(d) for d in drawings])
        print(f"{name:5s}: {len(drawings)} drawings, strokes per drawing "
              f"mean={n_strokes.mean():.1f} median={np.median(n_strokes):.0f}")


if __name__ == "__main__":
    main()
