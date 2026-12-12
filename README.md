# Recognizing Unfinished Sketches

Deep learning course project. Can a model recognise a drawing **before it is finished**, and does the **order of pen strokes** matter?

We compare two models on 10 categories of Google's [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) dataset, tested on drawings that are 25%, 50%, 75% and 100% complete:

| Model | Input | Sees stroke order? |
|---|---|---|
| **CNN** | 48 × 48 grayscale picture of the visible strokes | No |
| **GRU** | sequence of pen movements (dx, dy, end-of-stroke flag, a position anchor at each stroke start) | Yes |

Each model is trained in two ways: on **complete** drawings only, or on **partial** drawings (each time a training drawing is used, a 25/50/75/100% version is picked uniformly at random). 2 models × 2 conditions × 3 seeds = **12 runs**.

**Hypotheses**
1. Partial-sketch training improves early recognition.
2. Shuffling the strokes at test time hurts the GRU.

## Results (test set, mean ± std over 3 seeds)

| Configuration | 25% | 50% | 75% | 100% | Stable by halfway |
|---|---|---|---|---|---|
| CNN, complete only | 61.2 ± 0.1 | 80.1 ± 0.4 | 95.9 ± 0.1 | 97.6 ± 0.1 | 78.4 ± 0.4 |
| CNN, partial training | 81.3 ± 0.3 | 92.6 ± 0.1 | 97.0 ± 0.1 | 97.2 ± 0.2 | 90.4 ± 0.2 |
| GRU, complete only | 56.2 ± 0.9 | 76.4 ± 0.3 | 94.8 ± 0.1 | 97.5 ± 0.2 | 75.4 ± 0.2 |
| GRU, partial training | 83.9 ± 0.1 | 92.1 ± 0.1 | 96.5 ± 0.1 | 97.0 ± 0.2 | 90.8 ± 0.1 |

Both hypotheses are supported: partial training adds 20 to 28 points at 25% for about half a point at 100%, and shuffling the strokes costs the GRU up to 9.3 points (complete-only) or 5.1 points (partial-trained). Full tables: [`results/results.md`](results/results.md). Report: [`report/report.pdf`](report/report.pdf).

![Accuracy by completion stage](results/accuracy_curves.png)

![Example drawings at each completion stage](results/examples.png)

## Quick start

```bash
pip install -r requirements.txt

python -m src.prepare_data        # 1. download + sample + split + render (about 1 GB download, ~2 min)
bash scripts/run_all.sh           # 2. train all 12 runs (about 2.5 h on 4 CPU cores, minutes on a GPU)
                                  #    finished runs are skipped; the trained checkpoints are already in runs/
python -m src.evaluate            # 3. test-set metrics, tables and figures -> results/
python -m demo.server             # 4. live drawing demo -> http://localhost:8000
```

A single run: `python -m src.train --arch gru --condition partial --seed 0` (add `--force` to retrain a finished run). A GPU is used automatically when PyTorch can see one.

## Data

* 10 categories: apple, banana, bicycle, car, cat, clock, fish, house, tree, umbrella.
* 2,000 drawings per category, sampled at random (seed 0) from the drawings the game recognised, using the *simplified* ndjson files.
* Split **by original drawing**, stratified by category: 70% train (14,000), 15% validation (3,000), 15% test (3,000). Every partial version stays in its drawing's split, so nothing leaks between splits.
* A stage *p* keeps the first ⌈p · n⌉ strokes (at least one).
* Normalisation uses **only the visible points**: each partial drawing is re-centred and re-scaled from its own bounding box, so the model cannot infer where the unseen strokes will go.

## Method

* `SketchCNN`: 3 × (3×3 conv → batch norm → ReLU → 2×2 max pool) with 32/64/128 filters, then dropout → 256 → 10. 1.28 M parameters.
* `SketchGRU`: linear 6→64 + ReLU per point, 2-layer unidirectional GRU (192 units), classifier on the final hidden state. 0.37 M parameters.
* Cross-entropy loss, Adam, one-cycle learning-rate schedule, batch 128, gradient clipping 1.0. CNN: 20 epochs, GRU: 25 epochs, identical for both training conditions (matched budget).
* Checkpoint = the epoch with the best **mean validation accuracy over the four stages**.

## Evaluation

* Top-1 test accuracy at each stage, mean ± std over 3 seeds.
* **Stable by halfway**: share of test sketches whose top guess is correct by stroke ⌈n/2⌉ and stays correct after every later stroke. Sketches that never settle on the right answer count as failures.
* **Stroke-order probe**: the visible strokes are shuffled at test time (each stroke keeps its points, point order and position) and GRU accuracy is compared with the original order.

## Repository layout

```
src/config.py         all settings (categories, splits, epochs, seeds)
src/sketch.py         one drawing: partial prefix, normalise, render, to sequence, shuffle
src/prepare_data.py   download, sample, split, pre-render
src/data.py           batching for the CNN and GRU
src/models.py         SketchCNN and SketchGRU
src/train.py          train one configuration
src/evaluate.py       all test metrics, tables and figures
scripts/run_all.sh    the 12 runs
scripts/plot_examples.py  example figure
demo/                 live drawing demo (Python standard-library server + HTML canvas)
runs/                 the 12 trained checkpoints (best.pt), histories and logs
results/              tables and figures
report/               the written report
```

## Data licence

Quick, Draw! data by Google Creative Lab, available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
