"""Phase 5: evaluate all trained runs on the held-out TEST set.

Run:  python -m src.evaluate

Produces (in results/):
  summary.json            every number below, per run and aggregated
  results.md              the tables used in the report
  accuracy_curves.png     test accuracy vs completion stage (mean +- std)
  stable_by_half.png      fraction recognised by halfway and stable to the end
  stroke_shuffle.png      GRU accuracy: original vs shuffled stroke order
  confusion_*.png         where the best models get confused at 25% and 100%

Metrics
  1. Top-1 accuracy at 25/50/75/100% (mean and std over the 3 seeds).
  2. "Stable by halfway": we look at the model's top guess after EVERY stroke.
     A sketch counts as a success if there is a stroke k <= ceil(n/2) such
     that the guess is correct after stroke k and after every later stroke up
     to the last one. Sketches that never settle on the right answer fail.
  3. Stroke-order probe (GRU): shuffle the visible strokes (each stroke keeps
     its points, point order and position) and compare accuracy.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import CATEGORIES, CONDITIONS, RESULTS_DIR, RUNS_DIR, SEEDS, STAGES
from .data import SplitData, collate_sequences, sequences_for
from .models import build
from .sketch import n_visible, prefix, render
from .train import accuracy_per_stage, run_name

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SHUFFLE_REPEATS = 3


def load_model(arch, condition, seed):
    m = build(arch).to(DEVICE)
    m.load_state_dict(torch.load(RUNS_DIR / run_name(arch, condition, seed) / "best.pt",
                                 map_location=DEVICE))
    return m.eval()


@torch.no_grad()
def predict(model, arch, inputs, bs=512):
    """inputs: uint8 images (N,48,48) for the CNN, or a list of sequences."""
    preds = []
    for s in range(0, len(inputs), bs):
        chunk = inputs[s:s + bs]
        if arch == "cnn":
            x = (torch.as_tensor(chunk).unsqueeze(1).float() / 255.0,)
        else:
            x = collate_sequences(chunk)
        preds.append(model(*[t.to(DEVICE) for t in x]).argmax(1).cpu())
    return torch.cat(preds).numpy()


class StrokeByStroke:
    """Every prefix (1 stroke, 2 strokes, ..., all strokes) of every test drawing."""

    def __init__(self, test: SplitData):
        self.owner, self.k = [], []
        for i, d in enumerate(test.drawings):
            for k in range(1, len(d) + 1):
                self.owner.append(i)
                self.k.append(k)
        self.owner, self.k = np.array(self.owner), np.array(self.k)
        prefixes = [test.drawings[i][:k] for i, k in zip(self.owner, self.k)]
        print(f"rendering {len(prefixes)} stroke-by-stroke prefixes ...")
        self.images = np.stack([render(p) for p in prefixes])
        self.seqs = sequences_for(prefixes)

    def stable_by_half(self, preds, test: SplitData):
        labels = test.labels.numpy()
        correct = preds == labels[self.owner]
        ok = np.zeros(len(test), dtype=bool)
        for i, d in enumerate(test.drawings):
            c = correct[self.owner == i]                 # correct after stroke 1..n
            n = len(d)
            # first stroke from which the guess is correct until the very end
            wrong = np.where(~c)[0]
            first_stable = (wrong[-1] + 2) if len(wrong) else 1   # 1-based stroke index
            ok[i] = first_stable <= n and first_stable <= n_visible(n, 0.5)
        return float(ok.mean())


def multi_stroke_mask(test: SplitData):
    """Which (drawing, stage) pairs have >= 2 visible strokes (shuffling can
    only change those)."""
    return np.array([[n_visible(len(d), st) >= 2 for st in STAGES] for d in test.drawings])


class StageSequences:
    """GRU inputs for every test drawing at every stage, in the original order
    and in SHUFFLE_REPEATS shuffled orders. Built once, reused for every run."""

    def __init__(self, test: SplitData):
        visible = [[prefix(d, st) for d in test.drawings] for st in STAGES]
        self.orig = [sequences_for(v) for v in visible]
        self.shuffled = [[sequences_for(v, shuffle_seed=1000 * k + 7 + s)
                          for s, v in enumerate(visible)] for k in range(SHUFFLE_REPEATS)]


def stage_correct(model, seqs_per_stage, labels):
    """(N, 4) boolean: is the GRU right on each drawing at each stage?"""
    return np.stack([predict(model, "gru", seqs) == labels for seqs in seqs_per_stage], 1)


def mean_std(xs):
    xs = np.asarray(xs, dtype=float)
    return xs.mean(0).tolist(), xs.std(0).tolist()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=None,
                    help="CPU threads for PyTorch (use 1 while other jobs share the CPU)")
    if (n := ap.parse_args().threads):
        torch.set_num_threads(n)
    RESULTS_DIR.mkdir(exist_ok=True)
    test = SplitData("test")
    labels = test.labels.numpy()
    sbs = StrokeByStroke(test)
    multi = multi_stroke_mask(test)
    stage_seqs = StageSequences(test)
    runs, agg = {}, {}

    for arch in ("cnn", "gru"):
        for cond in CONDITIONS:
            per_seed = {"acc": [], "stable": [], "shuf": [], "acc_multi": [], "shuf_multi": []}
            for seed in SEEDS:
                name = run_name(arch, cond, seed)
                m = load_model(arch, cond, seed)
                hist = json.load(open(RUNS_DIR / name / "history.json"))
                acc = accuracy_per_stage(m, test, arch, DEVICE)
                preds = predict(m, arch, sbs.images if arch == "cnn" else sbs.seqs)
                stable = sbs.stable_by_half(preds, test)
                r = {"test_acc": acc, "stable_by_half": stable,
                     "best_epoch": hist["best_epoch"], "best_val_mean": hist["best_val_mean"]}
                per_seed["acc"].append(acc)
                per_seed["stable"].append(stable)
                if arch == "gru":
                    orig = stage_correct(m, stage_seqs.orig, labels)
                    shuf_runs = [stage_correct(m, sh, labels) for sh in stage_seqs.shuffled]
                    shuf = np.mean(shuf_runs, 0)                     # (N, 4) in [0,1]
                    r["shuffled_acc"] = shuf.mean(0).tolist()
                    r["acc_multi"] = [orig[multi[:, s], s].mean() for s in range(4)]
                    r["shuffled_acc_multi"] = [shuf[multi[:, s], s].mean() for s in range(4)]
                    per_seed["shuf"].append(r["shuffled_acc"])
                    per_seed["acc_multi"].append(r["acc_multi"])
                    per_seed["shuf_multi"].append(r["shuffled_acc_multi"])
                runs[name] = r
                print(name, "test", " ".join(f"{a:.3f}" for a in acc), f"stable {stable:.3f}",
                      ("shuffled " + " ".join(f"{a:.3f}" for a in r["shuffled_acc"])) if arch == "gru" else "",
                      flush=True)
            key = f"{arch}_{cond}"
            agg[key] = {"acc_mean": mean_std(per_seed["acc"])[0], "acc_std": mean_std(per_seed["acc"])[1],
                        "stable_mean": float(np.mean(per_seed["stable"])),
                        "stable_std": float(np.std(per_seed["stable"]))}
            if arch == "gru":
                for k in ("shuf", "acc_multi", "shuf_multi"):
                    agg[key][k + "_mean"], agg[key][k + "_std"] = mean_std(per_seed[k])

    summary = {"runs": runs, "aggregate": agg, "stages": STAGES,
               "multi_stroke_fraction": multi.mean(0).tolist(), "n_test": len(test)}
    json.dump(summary, open(RESULTS_DIR / "summary.json", "w"), indent=1)
    write_tables(summary)
    plot_curves(agg)
    plot_stable(agg)
    plot_shuffle(agg, summary["multi_stroke_fraction"])
    plot_confusions(test)
    print("results written to", RESULTS_DIR)


# ---------------------------------------------------------------- outputs
LABEL = {"cnn_complete": "CNN, complete only", "cnn_partial": "CNN, partial training",
         "gru_complete": "GRU, complete only", "gru_partial": "GRU, partial training"}
COLOR = {"cnn_complete": "#9ecae1", "cnn_partial": "#08519c",
         "gru_complete": "#fdae6b", "gru_partial": "#d94801"}
PCT = [f"{int(s * 100)}%" for s in STAGES]


def write_tables(summary):
    agg = summary["aggregate"]
    L = ["## Test top-1 accuracy (%) by completion stage, mean ± std over 3 seeds", "",
         "| Configuration | " + " | ".join(PCT) + " | Mean |", "|---" * 6 + "|"]
    for k, v in agg.items():
        cells = [f"{100*m:.1f} ± {100*s:.1f}" for m, s in zip(v["acc_mean"], v["acc_std"])]
        L.append(f"| {LABEL[k]} | " + " | ".join(cells) + f" | {100*np.mean(v['acc_mean']):.1f} |")
    L += ["", "## Recognised by halfway and stable until the last stroke (%)", "",
          "| Configuration | Stable by 50% |", "|---|---|"]
    for k, v in agg.items():
        L.append(f"| {LABEL[k]} | {100*v['stable_mean']:.1f} ± {100*v['stable_std']:.1f} |")
    L += ["", "## GRU stroke-order probe: test accuracy (%) original vs shuffled strokes", "",
          "| Configuration | Order | " + " | ".join(PCT) + " |", "|---" * 6 + "|"]
    for k in ("gru_complete", "gru_partial"):
        v = agg[k]
        L.append(f"| {LABEL[k]} | original | " + " | ".join(
            f"{100*m:.1f} ± {100*s:.1f}" for m, s in zip(v["acc_mean"], v["acc_std"])) + " |")
        L.append(f"| {LABEL[k]} | shuffled | " + " | ".join(
            f"{100*m:.1f} ± {100*s:.1f}" for m, s in zip(v["shuf_mean"], v["shuf_std"])) + " |")
    L += ["", "Only sketches with at least 2 visible strokes (shuffling cannot change a 1-stroke sketch):",
          "", "| Configuration | Order | " + " | ".join(PCT) + " |", "|---" * 6 + "|"]
    for k in ("gru_complete", "gru_partial"):
        v = agg[k]
        L.append(f"| {LABEL[k]} | original | " + " | ".join(f"{100*m:.1f}" for m in v["acc_multi_mean"]) + " |")
        L.append(f"| {LABEL[k]} | shuffled | " + " | ".join(f"{100*m:.1f}" for m in v["shuf_multi_mean"]) + " |")
    L += ["", "Share of test sketches with >= 2 visible strokes: " + ", ".join(
        f"{p} {100*f:.0f}%" for p, f in zip(PCT, summary["multi_stroke_fraction"]))]
    (RESULTS_DIR / "results.md").write_text("\n".join(L) + "\n")


def plot_curves(agg):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.array(STAGES) * 100
    for k, v in agg.items():
        m, s = 100 * np.array(v["acc_mean"]), 100 * np.array(v["acc_std"])
        ls = "-" if "partial" in k else "--"
        ax.errorbar(x, m, yerr=s, label=LABEL[k], color=COLOR[k], ls=ls, marker="o", capsize=3, lw=2)
    ax.set_xticks(x, PCT); ax.set_xlabel("Share of strokes visible")
    ax.set_ylabel("Test top-1 accuracy (%)"); ax.grid(alpha=0.3)
    ax.set_title("How early can the models recognise a sketch?")
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(RESULTS_DIR / "accuracy_curves.png", dpi=150); plt.close(fig)


def plot_stable(agg):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    keys = list(agg)
    m = [100 * agg[k]["stable_mean"] for k in keys]; s = [100 * agg[k]["stable_std"] for k in keys]
    ax.barh([LABEL[k] for k in keys], m, xerr=s, color=[COLOR[k] for k in keys], capsize=3)
    for i, v in enumerate(m):
        ax.text(v + 1, i, f"{v:.1f}%", va="center")
    ax.set_xlim(0, 100); ax.invert_yaxis()
    ax.set_xlabel("Sketches correct by halfway and stable to the last stroke (%)")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "stable_by_half.png", dpi=150); plt.close(fig)


def plot_shuffle(agg, multi_frac):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    x = np.arange(len(STAGES)); w = 0.38
    for ax, k in zip(axes, ("gru_complete", "gru_partial")):
        v = agg[k]
        ax.bar(x - w / 2, 100 * np.array(v["acc_mean"]), w, yerr=100 * np.array(v["acc_std"]),
               label="original order", color=COLOR[k], capsize=3)
        ax.bar(x + w / 2, 100 * np.array(v["shuf_mean"]), w, yerr=100 * np.array(v["shuf_std"]),
               label="strokes shuffled", color="#bdbdbd", capsize=3)
        ax.set_xticks(x, PCT)
        ax.set_xlabel("Share of strokes visible")
        ax.set_title(LABEL[k]); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Test top-1 accuracy (%)"); axes[0].legend(frameon=False, loc="upper left")
    fig.text(0.5, 0.01, "Test sketches with 2+ visible strokes (the only ones shuffling can change): "
             + ", ".join(f"{p} {100*f:.0f}%" for p, f in zip(PCT, multi_frac)),
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(RESULTS_DIR / "stroke_shuffle.png", dpi=150); plt.close(fig)


def plot_confusions(test):
    """Confusion matrices of seed 0 of the partial-trained CNN at 25% and 100%."""
    m = load_model("cnn", "partial", 0)
    labels = test.labels.numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, s in zip(axes, (0, 3)):
        p = predict(m, "cnn", test.images[:, s].numpy())
        cm = np.zeros((10, 10))
        for t, q in zip(labels, p):
            cm[t, q] += 1
        cm = cm / cm.sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                if cm[i, j] >= 0.03:
                    ax.text(j, i, f"{100*cm[i,j]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xticks(range(10), CATEGORIES, rotation=60, fontsize=8)
        ax.set_yticks(range(10), CATEGORIES, fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"CNN (partial training), {PCT[s]} of strokes")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "confusion_cnn.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
