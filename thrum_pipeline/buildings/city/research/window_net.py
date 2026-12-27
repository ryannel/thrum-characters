"""Small heatmap detector trained from scratch. No cloud calls or pretrained weights."""

from pathlib import Path
from time import perf_counter
import argparse
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .cmp import DIGEST, samples, matches, metrics
from ....receipts import atomic_write_json, sha256_file

STRIDE = 4
SIZE = 224


def conv(inc, outc, stride=1):
    return nn.Sequential(
        nn.Conv2d(inc, outc, 3, padding=1, stride=stride, bias=False),
        nn.BatchNorm2d(outc),
        nn.SiLU(inplace=True),
    )


class Windows(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(conv(3, 12, 2), conv(12, 20, 2), conv(20, 20))
        self.middle = nn.Sequential(conv(20, 32, 2), conv(32, 32), conv(32, 32))
        self.context = nn.Sequential(
            conv(32, 48, 2), conv(48, 48), conv(48, 48), conv(48, 32)
        )
        self.up = nn.Sequential(conv(64, 32), conv(32, 24))
        self.output = nn.Sequential(conv(44, 32), conv(32, 24), nn.Conv2d(24, 6, 1))

    def forward(self, image):
        local = self.local(image)
        middle = self.middle(local)
        coarse = self.context(middle)
        up = self.up(
            torch.cat((middle, F.interpolate(coarse, size=middle.shape[-2:])), 1)
        )
        return self.output(
            torch.cat((local, F.interpolate(up, size=local.shape[-2:])), 1)
        )


def channels(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 127.5 - 1.0
    contrast = gray - cv2.GaussianBlur(gray, (25, 25), 5.0)
    sat = (image.max(2).astype(np.float32) - image.min(2)) / 127.5
    return np.stack((gray, contrast * 2, sat - 0.4), axis=-1)


def example(image, boxes, rng):
    # Randomly crop within a view. Keep the final coordinates in image pixels.
    h, w = image.shape[:2]
    scale = rng.uniform(SIZE * 0.94, SIZE * 2.35) / max(w, h)
    sx = scale * rng.uniform(0.88, 1.12)
    sy = scale * rng.uniform(0.91, 1.09)
    tx = (SIZE - w * sx) * rng.random()
    ty = (SIZE - h * sy) * rng.random()
    mat = np.array([[sx, 0, tx], [0, sy, ty]], np.float32)
    im = cv2.warpAffine(image, mat, (SIZE, SIZE), borderValue=(119, 119, 119))
    coords = boxes * [sx, sy, sx, sy] + [tx, ty, tx, ty]
    if rng.random() < 0.5:
        im = cv2.flip(im, 1)
        coords[:, [0, 2]] = SIZE - coords[:, [2, 0]]
    feat = channels(im)
    feat[:, :, :2] *= rng.uniform(0.74, 1.34)
    feat[:, :, 0] += rng.uniform(-0.28, 0.28)
    if rng.random() < 0.16:
        feat[:, :, 2] = -0.4
    n = SIZE // STRIDE
    target = np.zeros((7, n, n), np.float32)
    for x1, y1, x2, y2 in coords / STRIDE:
        w, h = x2 - x1, y2 - y1
        x, y = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        if not (0 <= x < n and 0 <= y < n and min(w, h) > 0.85):
            continue
        i, j = int(x), int(y)
        radius = max(0.71, min(2.4, 0.155 * min(w, h)))
        rad = int(3 * radius)
        a, b = max(0, i - rad), min(n, i + rad + 1)
        c, d = max(0, j - rad), min(n, j + rad + 1)
        dx = np.arange(a, b) - i
        dy = np.arange(c, d) - j
        heat = np.exp(-0.5 * (dx[None, :] ** 2 + dy[:, None] ** 2) / radius**2)
        target[0, c:d, a:b] = np.maximum(target[0, c:d, a:b], heat)
        target[1:5, j, i] = [np.log(w / 6), np.log(h / 8), x - i - 0.5, y - j - 0.5]
        target[
            5,
            max(0, round(y1)) : max(0, round(y2)),
            max(0, round(x1)) : max(0, round(x2)),
        ] = 1
        target[6, j, i] = 1
    return feat, target


def criterion(y, t):
    pos = t[:, 6]
    n = pos.sum().clamp(min=1)
    prob = torch.sigmoid(y[:, 0] - 2.0)
    fl = -pos * (1 - prob) ** 2 * F.logsigmoid(y[:, 0] - 2.0) - (
        1 - t[:, 0]
    ) ** 4 * prob**2 * F.logsigmoid(2.0 - y[:, 0])
    reg = F.smooth_l1_loss(y[:, 1:5], t[:, 1:5], reduction="none", beta=0.20)
    mask = F.binary_cross_entropy_with_logits(y[:, 5], t[:, 5])
    return fl.sum() / n + 1.6 * (reg * pos[:, None]).sum() / n + mask


@torch.no_grad()
def detect(net, image, limit=416, threshold=0.25):
    h, w = image.shape[:2]
    scale = limit / max(w, h)
    im = cv2.resize(
        image,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    hw, ww = im.shape[:2]
    im = cv2.copyMakeBorder(
        im, 0, -hw % 16, 0, -ww % 16, cv2.BORDER_CONSTANT, value=(119, 119, 119)
    )
    raw = torch.from_numpy(channels(im)).permute(2, 0, 1).unsqueeze(0)
    y = net(raw)[0]
    prob = torch.sigmoid(y[0] - 2.0)
    peak = (prob >= F.max_pool2d(prob[None], 3, 1, 1)[0]) & (prob >= threshold)
    j, i = torch.where(peak)
    dx, dy = y[3:5, j, i] + 0.5
    cx, cy = i + dx, j + dy
    a, b = y[1:3, j, i].clamp(-3, 3).exp() * torch.tensor([[3.0], [4.0]])
    boxes = torch.stack((cx - a, cy - b, cx + a, cy + b), dim=-1) * STRIDE / scale
    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
    keep = (boxes[:, 2] - boxes[:, 0] > 3) & (boxes[:, 3] - boxes[:, 1] > 3)
    return torch.cat((boxes, prob[j, i, None]), dim=-1)[keep].numpy()


def score(uid, truth, shop, pred):
    pairs = matches(pred, truth)
    return dict(
        uid=uid,
        shop=shop,
        windows=len(truth),
        predictions=len(pred),
        matched=len(pairs),
    )


def save(net, dest):
    np.savez_compressed(
        dest, **{k: v.cpu().numpy() for k, v in net.state_dict().items()}
    )


def load(path):
    net = Windows()
    with np.load(path, allow_pickle=False) as archive:
        net.load_state_dict({k: torch.from_numpy(archive[k]) for k in archive.files})
    return net.to(memory_format=torch.channels_last).eval()


def train(archive, out, epochs=45, batch=10, threads=3, seed=791):
    if (out / "best.npz").exists():
        raise FileExistsError("Keep the existing run and use a new training directory")
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    start = perf_counter()
    trainset = list(samples(archive, "train"))
    development = list(samples(archive, "development"))
    net = Windows().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.002)
    steps = len(trainset) // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, total_steps=epochs * steps, pct_start=0.1
    )
    best = -1
    history = []
    for epoch in range(epochs):
        net.train()
        order = rng.permutation(len(trainset))
        losses = []
        for step in range(steps):
            batch_data = [
                example(*trainset[k][1:3], rng)
                for k in order[batch * step : batch * (step + 1)]
            ]
            features, target = map(np.stack, zip(*batch_data))
            result = net(torch.from_numpy(features).permute(0, 3, 1, 2))
            loss = criterion(result, torch.from_numpy(target))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            schedule.step()
            losses.append(loss.item())
        net.eval()
        report = metrics(
            [
                score(uid, truth, shop, detect(net, im))
                for uid, im, truth, shop in development
            ]
        )
        row = dict(
            epoch=epoch + 1,
            loss=round(float(np.mean(losses)), 5),
            seconds=round(perf_counter() - start, 3),
            **report,
        )
        print(row, flush=True)
        history.append(row)
        if report["f1"] > best:
            save(net, out / "best.npz")
            best = report["f1"]
        atomic_write_json(
            out / "training.json",
            dict(
                history=history,
                dataset=DIGEST,
                source=sha256_file(Path(__file__)),
                seed=seed,
                epochs=epochs,
                batch=batch,
                train=len(trainset),
                development=len(development),
                params=sum(p.numel() for p in net.parameters()),
                best_sha=sha256_file(out / "best.npz"),
            ),
        )
    return history


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--threads", type=int, default=3)
    train(**vars(p.parse_args()))
