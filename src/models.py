"""The two architectures.

SketchCNN: looks at the PICTURE of what has been drawn so far.
SketchGRU: reads the pen MOVEMENTS in the order they were drawn.
Both output 10 scores (logits), one per category.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from .sketch import SEQ_FEATURES


class SketchCNN(nn.Module):
    """3 conv blocks: 48x48 -> 24x24 -> 12x12 -> 6x6, then a small classifier.

    Each block = convolution (finds local patterns such as edges, corners,
    curves) -> batch norm (keeps activations well scaled) -> ReLU -> 2x2 max
    pool (halves the resolution, keeps the strongest response).
    """

    def __init__(self, n_classes: int = 10):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(128 * 6 * 6, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):            # x: (batch, 1, 48, 48) in [0, 1]
        return self.classifier(self.features(x))


class SketchGRU(nn.Module):
    """Point-wise embedding -> 2-layer GRU -> last hidden state -> classifier.

    The GRU is one-directional: it reads the drawing exactly in drawing order,
    like a person watching the pen, so its final state summarises everything
    seen so far.
    """

    def __init__(self, n_classes: int = 10, hidden: int = 192):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(SEQ_FEATURES, 64), nn.ReLU())
        self.gru = nn.GRU(64, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, n_classes))

    def forward(self, x, lengths):   # x: (batch, time, 6), lengths: (batch,)
        packed = pack_padded_sequence(self.embed(x), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)       # h: (layers, batch, hidden)
        return self.classifier(h[-1])  # top layer's state after the last real point


def build(arch: str, n_classes: int = 10) -> nn.Module:
    return {"cnn": SketchCNN, "gru": SketchGRU}[arch](n_classes)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    for a in ("cnn", "gru"):
        print(a, f"{count_params(build(a)):,} parameters")
    print(build("cnn")(torch.zeros(2, 1, 48, 48)).shape)
