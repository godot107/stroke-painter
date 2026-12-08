"""Soft brush strokes that a computer can both draw and learn from.

A stroke is a curved brush mark: a quadratic Bezier (start, bend, end), a width that tapers at both ends,
a colour and an opacity. Coordinates are in "height units": y runs 0..1 top to bottom, x runs 0..W/H, so a
stroke looks the same at any output size. That is what lets us optimise at 512 px and film at 1080 px.

Drawing is differentiable: every pixel's paint amount is a smooth function of the stroke's numbers, so the
optimiser can nudge position, bend, width, colour and opacity toward a closer match.
"""
from __future__ import annotations

import math

import torch

SEGMENTS = 8          # each curve is drawn as 8 short straight pieces


def grid(h: int, w: int, device) -> torch.Tensor:
    """Pixel centres in height units, shape (h*w, 2) as (x, y)."""
    ys = (torch.arange(h, device=device) + 0.5) / h
    xs = (torch.arange(w, device=device) + 0.5) / h
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], 1)


def curve_points(p0, p1, p2, k: int = SEGMENTS):
    """Points along each Bezier, shape (S, k+1, 2)."""
    t = torch.linspace(0, 1, k + 1, device=p0.device)[None, :, None]
    return (1 - t) ** 2 * p0[:, None] + 2 * (1 - t) * t * p1[:, None] + t ** 2 * p2[:, None]


def masks(p0, p1, p2, width, alpha, xy, soft: float) -> torch.Tensor:
    """Paint coverage of each stroke at each pixel, shape (S, P), values 0..1.

    `soft` is the edge blur in height units (about one pixel), so edges look painted rather than cut.
    """
    pts = curve_points(p0, p1, p2)                       # (S, K+1, 2)
    k = pts.shape[1] - 1
    cover = None
    # One straight piece at a time, keeping the best (running max): memory is (S, P), not (S, K, P, 2).
    for j in range(k):
        a, ab = pts[:, j], pts[:, j + 1] - pts[:, j]                         # (S, 2)
        ab2 = (ab * ab).sum(-1).clamp_min(1e-10)                             # (S,)
        ax_x = xy[None, :, 0] - a[:, None, 0]                                # (S, P)
        ax_y = xy[None, :, 1] - a[:, None, 1]
        t = ((ax_x * ab[:, None, 0] + ax_y * ab[:, None, 1]) / ab2[:, None]).clamp(0, 1)
        d = torch.sqrt((ax_x - t * ab[:, None, 0]) ** 2 + (ax_y - t * ab[:, None, 1]) ** 2 + 1e-12)
        tg = (j + t) / k                                                     # position along the whole stroke
        taper = 0.35 + 0.65 * torch.sin(math.pi * tg).clamp_min(0).sqrt()   # thin ends, full middle
        c = torch.sigmoid((0.5 * width[:, None] * taper - d) / soft)
        cover = c if cover is None else torch.maximum(cover, c)
    return cover * alpha[:, None]


def composite(canvas, cover, colors):
    """Lay strokes down in order. canvas (P, 3), cover (S, P), colors (S, 3)."""
    for i in range(cover.shape[0]):
        m = cover[i][:, None]
        canvas = canvas * (1 - m) + colors[i][None] * m
    return canvas


def render(strokes: list[dict], h: int, w: int, base, device, chunk: int = 32, canvas=None):
    """Draw saved strokes (dicts) onto a fresh canvas at any size. Returns (h, w, 3) tensor 0..1."""
    xy = grid(h, w, device)
    if canvas is None:
        canvas = torch.tensor(base, device=device, dtype=torch.float32).expand(h * w, 3).clone()
    for i in range(0, len(strokes), chunk):
        cv = _tensors(strokes[i:i + chunk], device)
        with torch.no_grad():
            cover = masks(cv["p0"], cv["p1"], cv["p2"], cv["width"], cv["alpha"], xy, soft=1.0 / h)
            canvas = composite(canvas, cover, cv["color"])
    return canvas.reshape(h, w, 3)


def _tensors(strokes, device):
    f = lambda k: torch.tensor([s[k] for s in strokes], device=device, dtype=torch.float32)
    return {k: f(k) for k in ("p0", "p1", "p2", "width", "alpha", "color")}
