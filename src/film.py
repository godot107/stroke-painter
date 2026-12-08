"""Turn a stroke script into a time-lapse video (portrait 1080x1920, for Shorts / Reels / TikTok).

Each phase gets a fixed share of screen time, so the few big early strokes don't flash by and the
thousands of small ones don't drag. At the end the finished painting holds, then a wipe compares it
with the original.

Run:  python src/film.py out/run1/strokes.json data/target/mona_lisa_1024.png out/run1/timelapse.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from strokes import composite, grid, masks, _tensors

W, H, FPS = 1080, 1920, 30
PAINT_W = 1000
SECONDS = {"underpainting": 4, "block-in": 7, "modelling": 9, "detail": 10, "finishing": 6}
HOLD, WIPE = 2.5, 4.0
BG = (18, 16, 14)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def frame(painting: np.ndarray, title: str, sub: str) -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    ph, pw = painting.shape[:2]
    top = 150
    im.paste(Image.fromarray(painting), ((W - pw) // 2, top))
    d = ImageDraw.Draw(im)
    y = top + ph + 60
    d.text((W // 2, y), title, font=ImageFont.truetype(FONT_B, 56), fill=(236, 226, 205), anchor="mm")
    d.text((W // 2, y + 80), sub, font=ImageFont.truetype(FONT, 38), fill=(170, 160, 140), anchor="mm")
    return np.asarray(im)


def main(script_path, target_path, out_path, device="cuda"):
    s = json.loads(open(script_path).read())
    ph = round(PAINT_W / s["aspect"]); pw = PAINT_W
    xy = grid(ph, pw, device)
    canvas = torch.tensor(s["base"], device=device).expand(ph * pw, 3).clone()
    target = np.asarray(Image.open(target_path).convert("RGB").resize((pw, ph), Image.LANCZOS))
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18",
                           "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path],
                          stdin=subprocess.PIPE)
    strokes = s["strokes"]
    to_np = lambda c: (c.reshape(ph, pw, 3).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    n_frames = 0
    for k, p in enumerate(s["phases"]):
        frames = int(SECONDS.get(p["name"], 6) * FPS)
        cuts = np.linspace(p["start"], p["end"], frames + 1).round().astype(int)
        for f in range(frames):
            batch = strokes[cuts[f]:cuts[f + 1]]
            for i in range(0, len(batch), 24):
                cv = _tensors(batch[i:i + 24], device)
                with torch.no_grad():
                    cover = masks(cv["p0"], cv["p1"], cv["p2"], cv["width"], cv["alpha"], xy, soft=1.0 / ph)
                    canvas = composite(canvas, cover, cv["color"])
            title = f"{k + 1}. {p['name'].replace('-', ' ')}"
            ff.stdin.write(frame(to_np(canvas), title, f"{cuts[f + 1]:,} brush strokes").tobytes()); n_frames += 1
    final = to_np(canvas)
    done = frame(final, "finished", f"{len(strokes):,} brush strokes")
    for _ in range(int(HOLD * FPS)):
        ff.stdin.write(done.tobytes()); n_frames += 1
    # wipe: original slides in from the left and back out, a thin line marks the edge
    nw = int(WIPE * FPS)
    for f in range(nw):
        u = np.sin(np.pi * f / (nw - 1))          # 0 -> 1 -> 0
        x = int(u * pw)
        mix = final.copy(); mix[:, :x] = target[:, :x]
        if 0 < x < pw:
            mix[:, max(0, x - 2):x + 2] = 240
        ff.stdin.write(frame(mix, "painting vs. original", "left: Leonardo  ·  right: the optimizer").tobytes()); n_frames += 1
    ff.stdin.write(done.tobytes()); ff.stdin.close(); ff.wait()
    Image.fromarray(final).save(out_path.replace(".mp4", "_final.png"))
    print(f"{out_path}: {n_frames + 1} frames, {(n_frames + 1) / FPS:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("script"); ap.add_argument("target"); ap.add_argument("out")
    a = ap.parse_args()
    main(a.script, a.target, a.out)
