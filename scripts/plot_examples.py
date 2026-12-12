"""Figure: a few test drawings at 25/50/75/100% (as the CNN sees them)."""
import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.config import PROCESSED_DIR, RESULTS_DIR, STAGES

d = pickle.load(open(PROCESSED_DIR / "test.pkl", "rb"))
rng = np.random.default_rng(1)
picks = [int(rng.choice(np.where((d["labels"] == c) & (np.array([len(x) for x in d["drawings"]]) >= 4))[0])) for c in range(10)]
fig, ax = plt.subplots(len(STAGES), 10, figsize=(13, 5.6))
for j, i in enumerate(picks):
    for s, st in enumerate(STAGES):
        ax[s, j].imshow(d["images"][i, s], cmap="gray"); ax[s, j].axis("off")
        if s == 0: ax[s, j].set_title(d["categories"][d["labels"][i]], fontsize=10)
    for s, st in enumerate(STAGES):
        ax[s, 0].text(-8, 24, f"{int(st*100)}%", ha="right", va="center", fontsize=10)
plt.tight_layout(); RESULTS_DIR.mkdir(exist_ok=True)
plt.savefig(RESULTS_DIR / "examples.png", dpi=120)
