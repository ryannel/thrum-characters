"""Private development calibration for interpreting mouth colour and shape.

No candidate mesh or fitted pose is involved in this instrument. The
backbone stays frozen. This estimates visible material classes only.
"""

import numpy as np
from torch import nn
import torch
from torch.nn import functional as F
import cv2


class Readout(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.coarse = nn.Sequential(
            nn.Conv2d(256, width, 1),
            nn.GroupNorm(4, width),
            nn.SiLU(),
            nn.Dropout2d(0.15),
        )
        self.fine = nn.Sequential(nn.Conv2d(64, 16, 1), nn.GroupNorm(4, 16), nn.SiLU())
        self.mix = nn.Sequential(
            nn.Conv2d(width + 16 + 8, 32, 1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1, groups=8),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 8, 1),
        )

    def forward(self, lo, mid, local):
        p = F.interpolate(
            self.coarse(lo), size=mid.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.mix(torch.cat([p, self.fine(mid), local], 1))


def channels(rgb):
    x = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA).astype("f") / 255.0
    # Soft local colour/contrast, plus an up-down coordinate to disambiguate
    # lower and upper enamel. No shape, motion, identity or action code.
    r, g, b = x.transpose(2, 0, 1)
    lum = 0.24 * r + 0.63 * g + 0.13 * b
    contrast = np.clip((lum - cv2.GaussianBlur(lum, (0, 0), 4)) * 4.0, -1.0, 1.0)
    white = (g - r) / np.maximum(0.15, r)
    yy = np.broadcast_to(np.linspace(-1.0, 1.0, 128, dtype="f")[:, None], r.shape)
    extra = np.stack(
        [
            r * 2 - 1,
            g * 2 - 1,
            b * 2 - 1,
            white * 3,
            (g - b) * 5,
            lum * 2 - 1,
            contrast,
            yy,
        ],
        0,
    )
    return torch.from_numpy(extra)


def encode(sample, side, features):
    flip = side == "mirror"
    lo, mid = features
    rgb = sample.rgb[:, ::-1] if flip else sample.rgb
    ids = sample.labels
    if ids is not None:
        y = np.stack(
            [
                cv2.resize(
                    (ids == k).astype("f"), (128, 128), interpolation=cv2.INTER_AREA
                )
                for k in range(8)
            ],
            axis=-1,
        )
        if flip:
            y = y[:, ::-1]
        y = torch.from_numpy(y.transpose(2, 0, 1).copy())
    else:
        y = None
    return torch.from_numpy(lo), torch.from_numpy(mid), channels(rgb), y


def batch(samples, ix):
    return [
        torch.stack([samples[i][c] for i in ix])
        for c in range(len(samples[ix[0]]))
        if samples[ix[0]][c] is not None
    ]


def fit(samples, seed=13, epochs=10, size=6):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Readout()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.005)
    weights = torch.tensor([0.55, 1.0, 1.0, 2.0, 1.4, 1.3, 1.65, 1.55])[
        None, :, None, None
    ]
    for e in range(epochs):
        seq = rng.permutation(len(samples))
        model.train()
        history = []
        for a in range(0, len(samples), size):
            lo, mid, local, gt = batch(samples, seq[a : a + size])
            pred = model(lo, mid, local)
            per = -(F.log_softmax(pred, dim=1) * gt * weights).sum(1)
            p = F.softmax(pred, dim=1)
            axes = (0, 2, 3)
            dice = 1.0 - (2.0 * (p * gt).sum(axes) + 1.0) / ((p + gt).sum(axes) + 1.0)
            loss = per.mean() + 0.18 * dice.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            history.append(float(loss.detach()))
        print("epoch", e + 1, round(float(np.mean(history)), 4), flush=True)
    return model.eval()


@torch.inference_mode()
def classify(model, items):
    """Return one independent prediction per view of the same pixels."""
    if len(items) != 2:
        raise ValueError("Expected direct and mirrored evidence")
    z = model(*batch(items, [0, 1])[:3])
    return torch.stack([z[0], z[1].flip(-1)]).softmax(1).numpy().transpose(0, 2, 3, 1)


def resize(p, shape):
    return np.stack(
        [
            cv2.resize(x, shape[:2][::-1], interpolation=cv2.INTER_LINEAR)
            for x in p.transpose(2, 0, 1)
        ],
        -1,
    )
