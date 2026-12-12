"""Large-font versions of the result charts for the presentation slides."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.config import RESULTS_DIR

S = json.load(open(RESULTS_DIR / "summary.json"))["aggregate"]
BG, INK, MUTED = "#FBFBF8", "#14213D", "#4A5568"
CNN, GRU, CNN_L, GRU_L = "#1F5FA8", "#C2410C", "#9DB9DD", "#F0B48F"
plt.rcParams.update({"font.size": 22, "axes.edgecolor": "#A0AEC0", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
PCT = ["25%", "50%", "75%", "100%"]
out = RESULTS_DIR / "slides"; out.mkdir(exist_ok=True)

def style(ax):
    ax.set_facecolor(BG); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.35)

# 1. accuracy curves
fig, ax = plt.subplots(figsize=(15, 7.2), facecolor=BG); style(ax)
x = np.arange(4)
for k, c, ls, lab in [("cnn_complete", CNN_L, "--", "CNN, complete only"), ("gru_complete", GRU_L, "--", "GRU, complete only"),
                      ("cnn_partial", CNN, "-", "CNN, partial training"), ("gru_partial", GRU, "-", "GRU, partial training")]:
    m, s = 100 * np.array(S[k]["acc_mean"]), 100 * np.array(S[k]["acc_std"])
    ax.errorbar(x, m, yerr=s, color=c, ls=ls, lw=4, marker="o", ms=11, capsize=5, label=lab)
    ax.annotate(f"{m[0]:.1f}%", (x[0], m[0]), xytext=(-18, 0), textcoords="offset points", ha="right", va="center", color=c, fontsize=22, fontweight="bold")
ax.set_xticks(x, PCT); ax.set_xlim(-0.6, 3.2); ax.set_ylim(50, 100)
ax.set_xlabel("Share of strokes visible"); ax.set_ylabel("Test accuracy (%)")
ax.legend(frameon=False, loc="lower right", fontsize=21)
fig.tight_layout(); fig.savefig(out / "curves.png", dpi=110, facecolor=BG); plt.close(fig)

# 2. stable by halfway
fig, ax = plt.subplots(figsize=(15, 5.2), facecolor=BG); style(ax); ax.grid(False)
keys = ["cnn_complete", "cnn_partial", "gru_complete", "gru_partial"]
labs = ["CNN, complete only", "CNN, partial training", "GRU, complete only", "GRU, partial training"]
cols = [CNN_L, CNN, GRU_L, GRU]
m = [100 * S[k]["stable_mean"] for k in keys]
ax.barh(labs, m, color=cols, height=0.62)
for i, v in enumerate(m):
    ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=24, fontweight="bold", color=INK)
ax.set_xlim(0, 100); ax.invert_yaxis(); ax.set_xlabel("Test sketches correct by halfway and still correct after the last stroke (%)")
fig.tight_layout(); fig.savefig(out / "stable.png", dpi=110, facecolor=BG); plt.close(fig)

# 3. shuffle (sketches with 2+ visible strokes)
fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), facecolor=BG, sharey=True)
w = 0.38
for ax, k, c, title in [(axes[0], "gru_complete", GRU_L, "GRU, complete only"), (axes[1], "gru_partial", GRU, "GRU, partial training")]:
    style(ax)
    o, sh = 100 * np.array(S[k]["acc_mean"]), 100 * np.array(S[k]["shuf_mean"])
    ax.bar(x - w / 2, o, w, color=c, label="original order")
    ax.bar(x + w / 2, sh, w, color="#B8BEC7", label="strokes shuffled")
    for i in range(4):
        ax.text(x[i] + w / 2, sh[i] + 1.5, f"−{o[i]-sh[i]:.1f}", ha="center", fontsize=19, color=INK, fontweight="bold")
    ax.set_xticks(x, PCT); ax.set_title(title, color=INK, fontsize=24); ax.set_ylim(0, 105)
axes[0].set_ylabel("Test accuracy (%)"); axes[0].legend(frameon=False, loc="upper left", fontsize=19)
fig.tight_layout(); fig.savefig(out / "shuffle.png", dpi=110, facecolor=BG); plt.close(fig)
print("ok")
