# stroke-painter

Paints a target picture with optimised brush strokes on the RTX 5060 Ti, the way a painter works
(underpainting → block-in → modelling → detail → finishing), and films the stroke order as a time-lapse
video for Shorts / Reels. First target: the Mona Lisa (public domain, Wikimedia Commons C2RMF scan,
downscaled to `data/target/mona_lisa_1024.png`; the 94 MB original was deleted).

## Run

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<your GPU UUID from nvidia-smi -L>   # pin by UUID, not index
PY=.venv/bin/python                     # see README Install
$PY src/paint.py data/target/mona_lisa_1024.png out/run1 [--scale 0.15 for a 2-min test]
$PY src/film.py out/run1/strokes.json data/target/mona_lisa_1024.png out/run1/timelapse.mp4
```

## How it works

- `src/strokes.py`: differentiable soft brush (quadratic Bezier, tapered width, colour, opacity) in
  resolution-free "height units" — optimise at 512 px, film at 1000 px wide.
- `src/paint.py`: per phase, rounds of: error map (critic) → place strokes at the worst spots along local
  edges → Adam on the batch (60 steps, L1 vs target, blurred for coarse phases) → fix onto canvas.
  Output `strokes.json` (ordered script), `after_<phase>.png`, `log.json`.
- `src/film.py`: 1080x1920 30 fps H.264; fixed seconds per phase, hold, wipe vs original.

## GIMP replay (live, for OBS screen recording)

Through the GIMP MCP `call_api`: `exec(open('src/gimp_replay.py').read())`, `setup(strokes.json, 1000)`,
then `paint(start, end)` per phase (split at the phase start/end in strokes.json, NOT the video's caption
counts), then `save(out/run1/painting.xcf)`. ~0.15 s/stroke → 4,432 strokes ≈ 11 min; keep each call under
~250 s (MCP timeout 300 s). Gotchas fixed 12-07: an off-canvas stroke gives an empty selection and
`edit_fill` then fills the WHOLE layer (now skipped); self-crossing outlines leave holes (now filled as 4
pieces with ChannelOps.ADD). Re-`exec` resets STATE, so `close()` the old image first.

## Decisions

- Critic is a direct comparison to the target, not a GAN discriminator: copying one picture has a right
  answer, and gan-lab lesson B found the GAN signal alone didn't help. A GAN/style critic only earns its
  place for "new portrait in Leonardo's style".
- Planned: Claude as art director (reviews each phase image, adjusts brush/rounds between phases).
- `masks()` loops over the 8 curve pieces with a running max (memory (S,P), not (S,K,P,2)): film peak
  9.8 → 1.6 GB, output unchanged.
- `out/` is gitignored (re-creatable); finished videos are copied to `docs/video/`. `--batch` trades speed for GPU memory (0.08 GB/stroke).
