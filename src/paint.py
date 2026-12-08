"""Paint a target picture with brush strokes, the way a painter works: big shapes first, detail last.

Each phase ("layer") uses one brush size. A phase runs in rounds; each round:
  1. look at where the canvas differs most from the target (the critic's error map),
  2. place a batch of new strokes there, coloured from the target and laid along the local edges,
  3. let the optimiser adjust every stroke in the batch (position, bend, width, colour, opacity) to shrink
     the difference, then fix them onto the canvas and move on.
Strokes that end up nearly invisible are dropped. The stroke list, in order, is the film script.

Run:  python src/paint.py data/target/mona_lisa_1024.png out/run1
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from strokes import composite, grid, masks

# name, brush width (height units), work resolution (px tall), rounds, strokes per round, blur of the comparison
PHASES = [
    ("underpainting", 0.10, 128, 6, 24, 3.0),
    ("block-in",      0.045, 256, 12, 48, 1.5),
    ("modelling",     0.020, 384, 18, 64, 0.0),
    ("detail",        0.009, 512, 24, 64, 0.0),
    ("finishing",     0.0045, 512, 16, 64, 0.0),
]
STEPS = 60


def load_target(path, h, device):
    im = Image.open(path).convert("RGB")
    w = round(im.width * h / im.height)
    im = im.resize((w, h), Image.LANCZOS)
    return torch.tensor(np.asarray(im), dtype=torch.float32, device=device) / 255.0


def blur(img_hw3, sigma):
    if sigma <= 0:
        return img_hw3
    r = int(3 * sigma)
    x = torch.arange(-r, r + 1, device=img_hw3.device, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    t = img_hw3.permute(2, 0, 1)[None]
    c = t.shape[1]
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    t = F.conv2d(F.pad(t, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return t[0].permute(1, 2, 0)


def edge_direction(target_hw3, sigma):
    """Direction along edges at each pixel (strokes follow contours, like a painter's hand)."""
    g = blur(target_hw3, max(sigma, 1.0)).mean(-1)[None, None]
    sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=g.device).view(1, 1, 3, 3)
    gx = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="replicate"), sx)[0, 0]
    gy = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="replicate"), sx.transpose(2, 3))[0, 0]
    return torch.stack([-gy, gx], -1), (gx ** 2 + gy ** 2).sqrt()   # perpendicular to the gradient


def run(target_path, out_dir, device, seed=0, scale=1.0, batch=64):
    torch.manual_seed(seed); np.random.seed(seed)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    full = load_target(target_path, 512, device)
    base = full.reshape(-1, 3).mean(0) * 0.8 + torch.tensor([0.10, 0.07, 0.02], device=device)  # warm toned ground
    base = base.clamp(0, 1)
    aspect = full.shape[1] / full.shape[0]
    script = {"aspect": aspect, "base": base.tolist(), "phases": [], "strokes": []}
    log = []

    for name, size, res, rounds, per, sig in PHASES:
        rounds = max(1, round(rounds * scale))
        if per > batch:                       # smaller GPU: fewer strokes per round, more rounds, same total
            rounds = math.ceil(rounds * per / batch); per = batch
        tgt = load_target(target_path, res, device)
        h, w = tgt.shape[:2]
        xy = grid(h, w, device)
        tgt_cmp = blur(tgt, sig)
        dirs, mag = edge_direction(tgt, size * h / 2)
        # the canvas so far, redrawn at this phase's resolution
        from strokes import render
        canvas = render(script["strokes"], h, w, base.tolist(), device).reshape(-1, 3)
        start = len(script["strokes"]); t0 = time.time()
        for r in range(rounds):
            # 1. critic: where is the canvas most wrong?
            err = (blur(canvas.reshape(h, w, 3), max(1.0, size * h / 3)) - blur(tgt, max(1.0, size * h / 3))).abs().mean(-1)
            prob = (err.reshape(-1) ** 2) + 1e-8
            idx = torch.multinomial(prob / prob.sum(), per, replacement=False)
            c = xy[idx]
            # 2. place strokes along local edges, coloured from the target
            d = dirs.reshape(-1, 2)[idx]
            d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            rnd = torch.nn.functional.normalize(torch.randn_like(d), dim=-1)
            weak = (mag.reshape(-1)[idx] < 1e-3)[:, None]
            d = torch.where(weak, rnd, d)
            length = size * (1.5 + 2.5 * torch.rand(per, 1, device=device))
            P0 = (c - d * length / 2).clone().requires_grad_()
            P1 = (c + 0.1 * size * torch.randn_like(c)).clone().requires_grad_()
            P2 = (c + d * length / 2).clone().requires_grad_()
            col0 = tgt.reshape(-1, 3)[idx].clamp(0.02, 0.98)
            col_raw = torch.logit(col0).clone().requires_grad_()
            w_raw = torch.zeros(per, device=device, requires_grad=True)
            a_raw = torch.full((per,), 1.5, device=device, requires_grad=True)
            opt = torch.optim.Adam([{"params": [P0, P1, P2], "lr": size * 0.08},
                                    {"params": [col_raw, w_raw, a_raw], "lr": 0.05}])
            # 3. adjust the whole batch against the target
            for _ in range(STEPS):
                width = size * (0.5 + 1.5 * torch.sigmoid(w_raw))
                alpha = torch.sigmoid(a_raw)
                cover = masks(P0, P1, P2, width, alpha, xy, soft=1.0 / h)
                new = composite(canvas, cover, torch.sigmoid(col_raw))
                loss = (blur(new.reshape(h, w, 3), sig) - tgt_cmp).abs().mean()
                span = ((P2 - P0).norm(dim=-1) - 6 * size).clamp_min(0).mean()   # keep strokes brush-length
                opt.zero_grad(); (loss + 0.5 * span).backward(); opt.step()
            with torch.no_grad():
                width = size * (0.5 + 1.5 * torch.sigmoid(w_raw)); alpha = torch.sigmoid(a_raw)
                keep = alpha > 0.05
                cover = masks(P0[keep], P1[keep], P2[keep], width[keep], alpha[keep], xy, soft=1.0 / h)
                canvas = composite(canvas, cover, torch.sigmoid(col_raw)[keep])
                for i in torch.nonzero(keep).flatten().tolist():
                    script["strokes"].append({"p0": P0[i].tolist(), "p1": P1[i].tolist(), "p2": P2[i].tolist(),
                                              "width": float(width[i]), "alpha": float(alpha[i]),
                                              "color": torch.sigmoid(col_raw[i]).tolist(), "phase": name})
                l1 = float((canvas.reshape(h, w, 3) - tgt).abs().mean())
            log.append({"phase": name, "round": r, "strokes": len(script["strokes"]), "l1": round(l1, 4)})
            print(f"{name:13s} round {r + 1:2d}/{rounds}  strokes {len(script['strokes']):5d}  L1 {l1:.4f}", flush=True)
        script["phases"].append({"name": name, "start": start, "end": len(script["strokes"]),
                                 "brush": size, "seconds": round(time.time() - t0, 1)})
        Image.fromarray((canvas.reshape(h, w, 3).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(out / f"after_{name}.png")

    (out / "strokes.json").write_text(json.dumps(script))
    (out / "log.json").write_text(json.dumps(log, indent=1))
    return script


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target"); ap.add_argument("out")
    ap.add_argument("--scale", type=float, default=1.0, help="fraction of rounds per phase (0.2 = quick test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64,
                    help="max strokes optimised at once; GPU memory peaks at about 0.08 GB per stroke (64 -> ~5 GB, 24 -> ~2 GB)")
    a = ap.parse_args()
    run(a.target, a.out, "cuda", a.seed, a.scale, a.batch)
