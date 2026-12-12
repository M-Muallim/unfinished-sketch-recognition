"""Everything we do to a single drawing.

A drawing is a list of strokes. A stroke is a pair of lists ``[xs, ys]``
(that is the format of the "simplified" Quick, Draw! files).

This file turns a drawing into:
  * a partial drawing (first k strokes)         -> ``prefix``
  * a 48 x 48 image for the CNN                  -> ``render``
  * a sequence of pen movements for the GRU      -> ``to_sequence``
  * the same drawing with its strokes shuffled   -> ``shuffle_strokes``
"""
import math

import numpy as np
from PIL import Image, ImageDraw

from .config import IMG_SIZE


# --------------------------------------------------------------------------
# Partial drawings
# --------------------------------------------------------------------------
def n_visible(n_strokes: int, stage: float) -> int:
    """How many strokes are visible at a completion stage.

    25% of a 6-stroke drawing = 1.5 strokes -> rounded UP to 2.
    Always at least 1 stroke, never more than all strokes.
    """
    return min(n_strokes, max(1, math.ceil(stage * n_strokes - 1e-9)))


def prefix(drawing, stage: float):
    """Keep only the strokes that are visible at ``stage``."""
    return drawing[: n_visible(len(drawing), stage)]


# --------------------------------------------------------------------------
# Normalisation (uses ONLY the visible points)
# --------------------------------------------------------------------------
def normalize(drawing):
    """Scale the visible strokes into the unit square [0, 1] x [0, 1].

    The raw Quick, Draw! coordinates were already scaled using the *finished*
    drawing. If we kept them, the position of the first stroke would secretly
    tell the model where the rest of the drawing is (information from the
    future). So we re-compute the bounding box from the visible points only,
    keep the aspect ratio, and centre the drawing.
    """
    pts = np.concatenate([np.stack(s, axis=1) for s in drawing]).astype(np.float32)
    lo, hi = pts.min(0), pts.max(0)
    size = max(float((hi - lo).max()), 1.0)    # avoid divide-by-zero for a dot
    offset = (size - (hi - lo)) / 2            # centre the shorter side
    out = []
    for xs, ys in drawing:
        s = np.stack([xs, ys], axis=1).astype(np.float32)
        out.append((s - lo + offset) / size)
    return out  # list of (n_points, 2) arrays with values in [0, 1]


# --------------------------------------------------------------------------
# CNN input: render to an image
# --------------------------------------------------------------------------
_SCALE = 4  # draw at 4x resolution, then shrink = smooth (anti-aliased) lines


def render(drawing, size: int = IMG_SIZE, margin: float = 0.08) -> np.ndarray:
    """Draw the strokes as white lines on black. Returns uint8 (size, size)."""
    big = size * _SCALE
    img = Image.new("L", (big, big), 0)
    draw = ImageDraw.Draw(img)
    span = big * (1 - 2 * margin)
    for s in normalize(drawing):
        p = s * span + big * margin
        pts = [tuple(q) for q in p]
        if len(pts) == 1:
            pts = pts * 2   # a single dot: draw a tiny line so it is visible
        draw.line(pts, fill=255, width=_SCALE * 1 + 2, joint="curve")
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


# --------------------------------------------------------------------------
# GRU input: a sequence of pen movements
# --------------------------------------------------------------------------
# One row per point, 6 numbers per row:
#   0 dx, 1 dy        movement from the previous point in the same stroke
#   2 ax, 3 ay        absolute position, ONLY on the first point of a stroke
#                     (the "position anchor"), otherwise 0
#   4 start flag      1 on the first point of a stroke
#   5 end flag        1 on the last point of a stroke ("pen lifts here")
SEQ_FEATURES = 6


def to_sequence(drawing) -> np.ndarray:
    rows = []
    for s in normalize(drawing):
        for i, (x, y) in enumerate(s):
            if i == 0:
                rows.append([0.0, 0.0, x, y, 1.0, 0.0])
            else:
                px, py = s[i - 1]
                rows.append([x - px, y - py, 0.0, 0.0, 0.0, 0.0])
        rows[-1][5] = 1.0  # end of stroke
    seq = np.asarray(rows, dtype=np.float32)
    seq[:, :4] *= 4.0  # gentle rescale so inputs are roughly in [-4, 4]
    return seq


# --------------------------------------------------------------------------
# Stroke-order probe
# --------------------------------------------------------------------------
def shuffle_strokes(drawing, rng: np.random.Generator):
    """Random stroke ORDER, but every stroke keeps its own points, its own
    point order and its position on the page."""
    order = rng.permutation(len(drawing))
    return [drawing[i] for i in order]


# --------------------------------------------------------------------------
# Live drawings (demo): make raw mouse strokes look like the training data
# --------------------------------------------------------------------------
def _rdp(points: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker line simplification (keeps the corners, drops
    points that lie almost on a straight line)."""
    if len(points) < 3:
        return points
    start, end = points[0], points[-1]
    line = end - start
    norm = np.hypot(*line)
    if norm == 0:
        dists = np.hypot(*(points - start).T)
    else:
        dists = np.abs(line[0] * (points[:, 1] - start[1]) - line[1] * (points[:, 0] - start[0])) / norm
    i = int(np.argmax(dists))
    if dists[i] > eps:
        left = _rdp(points[: i + 1], eps)
        right = _rdp(points[i:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([start, end])


def simplify_raw(strokes, eps: float = 2.0):
    """Same recipe Google used for the 'simplified' files: align to the
    top-left, scale so the longer side is 255, then simplify each stroke with
    RDP (epsilon 2). Input/output: list of [xs, ys]."""
    pts = np.concatenate([np.stack(s, 1) for s in strokes]).astype(np.float64)
    lo = pts.min(0)
    scale = 255.0 / max(float((pts.max(0) - lo).max()), 1.0)
    out = []
    for xs, ys in strokes:
        s = (np.stack([xs, ys], 1).astype(np.float64) - lo) * scale
        s = _rdp(s, eps)
        out.append([s[:, 0].round().tolist(), s[:, 1].round().tolist()])
    return out
