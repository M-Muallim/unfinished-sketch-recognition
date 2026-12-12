"""Central settings for the whole project.

Every script imports from here, so changing a number in this file changes it
everywhere (one source of truth).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"            # downloaded .ndjson files
PROCESSED_DIR = ROOT / "data" / "processed"  # our sampled + split drawings
RUNS_DIR = Path(os.environ.get("SKETCH_RUNS_DIR", ROOT / "runs"))  # checkpoints + training logs
RESULTS_DIR = Path(os.environ.get("SKETCH_RESULTS_DIR", ROOT / "results"))  # tables and figures for the report

# 10 everyday object categories from Google's Quick, Draw! dataset.
CATEGORIES = [
    "apple", "banana", "bicycle", "car", "cat",
    "clock", "fish", "house", "tree", "umbrella",
]

DRAWINGS_PER_CLASS = 2000        # "up to 2,000 drawings per category"
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # train / val / test
DATA_SEED = 0                    # fixed seed for sampling + splitting

# Completion stages. A stage p keeps the first ceil(p * n_strokes) strokes
# (at least one stroke).
STAGES = (0.25, 0.50, 0.75, 1.00)

IMG_SIZE = 48                    # CNN input is a 48 x 48 grayscale image

# Training budget: same for both training conditions of one architecture.
EPOCHS = {"cnn": 20, "gru": 25}
BATCH_SIZE = 128
LR = {"cnn": 1e-3, "gru": 2e-3}
SEEDS = (0, 1, 2)
CONDITIONS = ("complete", "partial")  # complete only vs uniform 25/50/75/100%
