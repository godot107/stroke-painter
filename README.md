# stroke-painter

**Paint a picture the way a painter does, one brush stroke at a time, then watch it happen in GIMP.**

This is not an image generator. Nothing here invents a picture or copies and pastes one. A program on my graphics card
works out a list of 4,432 brush strokes: where each one goes, how it bends, how wide it is, its colour, and how
see-through it is. It shows those strokes to a "critic" that compares the canvas with the original, again and again,
until the strokes add up to the Mona Lisa. Then the same strokes are replayed live in GIMP, the free photo editor,
and recorded as a time-lapse.

Claude Code (Anthropic's coding assistant) built the painter, ran it, drove GIMP through a plugin, caught and fixed
a bug on camera, and edited the video. I asked in plain English.

<p align="center">
  <img src="docs/img/phases.jpg" alt="Five painting phases from big blobs to fine detail, next to the original" width="100%">
</p>

*Left to right: after each of the five phases, then Leonardo's original. Videos: [clean time-lapse](docs/video/timelapse.mp4) · [live in GIMP](docs/video/gimp_timelapse.mp4).*

---

## How it works, in one picture

![Architecture: Claude Code runs the GPU painter and critic, which write strokes.json; film.py renders a clean video, and the GIMP MCP plugin replays the strokes in GIMP while OBS records](docs/img/architecture.png)

<details><summary>Text version</summary>

```mermaid
flowchart TD
  you[You] --> cc[Claude Code]
  cc -->|runs| paint[Painter on GPU<br>paint.py]
  tgt[Target picture] --> critic[Critic<br>canvas vs original]
  paint -->|canvas| critic
  critic -.->|error| paint
  paint --> script[strokes.json<br>4,432 strokes]
  script --> film[film.py] --> mp4[timelapse.mp4]
  script --> mcp[GIMP MCP plugin] --> gimp[GIMP 3.2] --> obs[OBS Studio] --> ff[ffmpeg edit]
```
</details>

There are three separate jobs:

| Job | Who does it | What it means |
|---|---|---|
| **Deciding the strokes** | `src/paint.py` on the GPU | Maths, not an AI model. It starts with random-ish strokes and improves them by trial and correction. |
| **Judging the strokes** | The critic inside `paint.py` | Compares the canvas with the original, pixel by pixel, and says where it is most wrong. |
| **Doing everything else** | Claude Code | Wrote the code, ran it, looked at the results, sent the strokes to GIMP, fixed what broke, cut the video. |

## The theory, in plain words

### 1. A stroke is just eleven numbers

A brush stroke here is a curved line with tapered ends. It's described by:

- 3 points (start, bend, end): 6 numbers
- width: 1 number
- colour (red, green, blue): 3 numbers
- opacity (how see-through): 1 number

The painter's whole job is to find good values for these numbers, 4,432 times.

### 2. Drawing in a way you can learn from

`src/strokes.py` draws each stroke "softly": a pixel near the stroke's edge is a little bit painted rather than
either painted or not. That one choice makes the drawing **differentiable**: for every number of every stroke, the
computer can work out "if I nudged this up a little, would the canvas get closer to the original or further away?"

That's the same trick that trains neural networks (gradient descent). Here there is no network to train, just
strokes. The strokes themselves are what gets learned.

### 3. The loop: look, place, nudge, keep

![The painter loop: find where the canvas is most wrong, place 64 strokes there, draw them, score, nudge every number, repeat 60 times, keep them](docs/img/painter-loop.png)

Each round:

1. **Where is it most wrong?** The critic subtracts the canvas from the original. Big differences light up.
2. **Place 64 new strokes there.** Each starts with the original's colour at that spot and lies along the nearest
   edge, the way a painter follows a contour.
3. **Draw them** onto a copy of the canvas.
4. **Score:** the average difference between that canvas and the original (lower is better).
5. **Nudge every number** of every new stroke in the direction that lowers the score. Repeat steps 3 to 5 sixty
   times.
6. **Keep them.** Fix the strokes onto the canvas, save them to `strokes.json`, and start the next round.

### 4. Big brushes first, like a painter

A real painter doesn't start with eyelashes. The run goes through five phases, each with a smaller brush:

| Phase | Brush (share of picture height) | Strokes | What the critic compares |
|---|---|---|---|
| 1. underpainting | 10% | 144 | a blurry original: big shapes only |
| 2. block-in | 4.5% | 576 | a slightly blurry original |
| 3. modelling | 2% | 1,152 | the original |
| 4. detail | 0.9% | 1,536 | the original |
| 5. finishing | 0.45% | 1,024 | the original |

Blurring the original in the early phases matters: it stops the big brushes from chasing detail they can never
draw, so they lay down mass and tone instead.

### 5. Why not a GAN?

A GAN (generative adversarial network) pairs an artist with a critic that learns to tell real from fake. That's
the right tool for "paint a *new* portrait in Leonardo's style", where there is no single right answer. Copying
one specific painting *does* have a right answer, so the critic can simply measure the difference. That's
steadier and faster than a learned critic, and in my earlier GAN lessons a GAN signal on its own didn't help.

### 6. From numbers to GIMP

`strokes.json` is the film script. `src/gimp_replay.py` runs **inside** GIMP, sent there by Claude through the
GIMP MCP plugin (MCP, the Model Context Protocol, is a standard way to give an AI assistant tools). For each stroke
it:

1. turns the curve into an outline shape (in four overlapping pieces, so a stroke that folds back on itself
   still fills solid),
2. selects that shape with a 1-pixel soft edge,
3. fills it with the stroke's colour at the stroke's opacity, on that phase's layer,
4. refreshes the screen.

So the GIMP file ends up with real layers: `0 toned ground`, `1 underpainting` … `5 finishing`. Switch them on and
off to see the painting build up.

### 7. The bug that made the video better

On the first GIMP attempt the canvas went dark. A few strokes had drifted entirely off the canvas, so their
selection was empty, and **in GIMP, filling an empty selection fills the whole layer**. Claude spotted it from the
canvas, found 50 bad strokes out of 720, added a guard (skip any stroke whose selection is empty) and restarted on
a fresh canvas. The recording keeps the mistake and the recovery.

<p align="center">
  <img src="docs/img/gimp-false-start.jpg" width="32%" alt="The dark false start">
  <img src="docs/img/gimp-painting.jpg" width="32%" alt="The second run painting correctly">
</p>

---

## Results

<p align="center"><img src="docs/img/painted-vs-original.jpg" width="70%" alt="Painted version next to the original"></p>

- 4,432 strokes, about 10 minutes on an RTX 5060 Ti (16 GB).
- Average pixel difference from the original: 0.015 on a 0–1 scale (about 4 out of 255 levels). The face is softer than
  Leonardo's, and the eyes are the weakest part.
- GIMP replay: about 0.15 s per stroke, so 11 minutes live; 133 off-canvas strokes skipped safely.
- Videos (both 1080×1920, for Shorts / Reels): [a clean render](docs/video/timelapse.mp4) with phase titles and a
  wipe against the original (42 s), and [the screen recording of GIMP](docs/video/gimp_timelapse.mp4), sped up and
  captioned (66 s).

---

## Set it up yourself

### Prerequisites

| What | Version I used | Needed for |
|---|---|---|
| Linux | Ubuntu 24.04 | Tested here only. Other OSes probably work with small path changes. |
| NVIDIA GPU + driver | RTX 5060 Ti 16 GB (also tested: GTX 1660 6 GB) | The painter and the clean video. Needs CUDA; see [What graphics card do I need?](#what-graphics-card-do-i-need) |
| Python | 3.12 | Everything in `src/` |
| PyTorch | 2.14 (cu130 build) | The painter and the clean video |
| Pillow, NumPy | any recent | Images |
| ffmpeg | 6.1 | Both videos |
| [GIMP](https://www.gimp.org/downloads/) | 3.2.8 ([Flathub](https://flathub.org/apps/org.gimp.GIMP)) | The live replay (optional). Needs GIMP **3.x**: the replay uses the GIMP 3 Python API; GIMP 2.10 won't work. |
| [gimp-mcp](https://github.com/gimp-mcp/gimp-mcp) plugin | 0.9.0 | Lets Claude send commands to GIMP (optional). Its README covers installing the plugin and adding the server to Claude Code. |
| [Claude Code](https://docs.claude.com/en/docs/claude-code/overview) | current | To drive GIMP over MCP (optional: you can paste the replay code into GIMP's Python console yourself) |
| [OBS Studio](https://obsproject.com/) | any | Recording the GIMP window (optional) |
| [Kdenlive](https://kdenlive.org/) or [Shotcut](https://shotcut.org/) | any | Adding music, further edits (optional) |

### Install

```bash
git clone https://github.com/godot107/stroke-painter.git && cd stroke-painter
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu130   # pick the build for your CUDA: pytorch.org
pip install -r requirements.txt
```

The target picture is included: `data/target/mona_lisa_1024.png`, the public-domain C2RMF scan from Wikimedia Commons
shrunk to 1,024 pixels tall. To paint something else, drop in any picture about 1,000 pixels tall.

### Run

```bash
# 1. paint (about 10 minutes; --scale 0.15 gives a 2-minute rough test; --batch 32 for a 4-6 GB card)
python src/paint.py data/target/mona_lisa_1024.png out/run1

# 2. clean time-lapse video
python src/film.py out/run1/strokes.json data/target/mona_lisa_1024.png out/run1/timelapse.mp4
```

### Replay live in GIMP (optional)

1. Install the gimp-mcp plugin and add its server to Claude Code (see the plugin's README).
2. In GIMP: **Tools → MCP → Start MCP Server**.
3. Start OBS: Window Capture of the GIMP window. Ideally set the OBS canvas to 1080×1920 and zoom GIMP so the
   painting fills the window; a full-screen 1280×720 recording gets soft when cropped for a phone.
4. Ask Claude Code to replay `out/run1/strokes.json` in GIMP. Under the hood it sends:

   ```python
   # GIMP's Python doesn't run in this folder, so use absolute paths
   exec(open('/abs/path/stroke-painter/src/gimp_replay.py').read())
   setup('/abs/path/stroke-painter/out/run1/strokes.json', width=1000)
   paint(0, 144)        # one phase per call; phase boundaries are in strokes.json["phases"]
   ...
   save('/abs/path/stroke-painter/out/run1/painting.xcf')
   ```

   Keep each `paint()` call under about 4 minutes; the MCP plugin times out at 5.
5. Speed the recording up and make it vertical:
   `python src/edit_obs.py "<recording>.mkv" out/run1/gimp_timelapse.mp4`
   (edit `SEGMENTS`, `CANVAS` and `WINDOW` at the top for your recording).

### What graphics card do I need?

Measured on this project, not guessed. Memory is the limit, and it depends almost entirely on how many strokes the
painter improves at once (`--batch`, default 64): about **0.08 GB per stroke**.

| `--batch` | Peak GPU memory (painting) | Cards that fit | Measured speed |
|---|---|---|---|
| 64 (default) | 5.1 GB | 8 GB and up (RTX 3060 / 4060 / 5060 and up) | full run ~10 min on an RTX 5060 Ti |
| 32 | 2.5 GB | 4 GB and up (GTX 1650, GTX 1660, RTX 3050) | ~3x slower on a GTX 1660 6 GB, same quality |
| 16 | 1.3 GB | 2-3 GB cards | slower again (not timed) |

Add about 0.5 GB for the CUDA runtime itself. Making the video (`film.py`) peaks at 1.6 GB. The card also needs a
PyTorch build that supports it: the CUDA 13 builds cover roughly GTX 16xx / RTX 20xx (2018) and newer. Older cards
need an older PyTorch. There's no CPU fallback yet; it would work, just very slowly.

---

## FAQ

**Was anything pre-trained? Transfer learning?** No. There is no neural network in this project at all, so there are
no weights to pre-train or transfer. The only things being learned are the stroke numbers themselves, and every
batch of strokes starts fresh. It doesn't start from an *empty* or purely random tensor, though:

- the canvas starts as one flat, warm brown "toned ground" (the picture's average colour, warmed up), the way
  painters prime a canvas;
- each new stroke starts at a spot the critic flagged as most wrong, with the original's colour at that spot, lying
  along the local edge direction, with a random length;
- from there, 60 rounds of nudging do the rest.

So it's "informed starting guesses, then optimisation", not "learned from other paintings". That's also why it can
only copy a picture it is shown, not invent one.

**Why PyTorch, if there's no deep learning?** Not deep learning, but the same principles. PyTorch is used for
three things deep learning also needs:

1. **Automatic derivatives (autograd).** "Nudge every number toward a better score" needs to know which way, and how
   far, to move each of 64 strokes × 11 numbers, through curves, tapering, soft edges, layering and blur. Working
   that out by hand would be pages of calculus. PyTorch records the drawing and `loss.backward()` computes every
   derivative. A neural network is a big pile of numbers nudged by gradient descent; here the pile is stroke numbers
   instead of network weights.
2. **The GPU.** Each round compares ~176,000 pixels against 64 strokes of 8 pieces, 60 times over. PyTorch runs that
   in parallel on the graphics card: minutes instead of hours on a CPU with NumPy.
3. **The optimiser.** `torch.optim.Adam` adapts each number's step size, and lets position learn at a different rate
   from colour and opacity.

So PyTorch here is "NumPy that runs on the GPU and works out its own derivatives". JAX would do the same job.

**Why does that matter for art?** Painting is a non-linear problem: a stroke's edge is an S-curve, and each layer
multiplies with the paint below it, so "move this stroke a bit" has no simple formula. It's also *non-convex*: the
score has many valleys, and a stroke can settle into "decent but wrong" (half the eye painted in cheek colour).
Deep learning has the same problem, and this project uses the same two fixes:

- **good starting guesses**: colour from the original, lying along edges (like careful weight initialisation);
- **coarse to fine**: blurred targets and big brushes first, so the early phases find the right valley before the
  detail work (like curriculum learning, where a model learns easy examples before hard ones).

A rule-based painter (Hertzmann, 1998) avoids derivatives entirely: it places strokes by rule and keeps the ones that
help. It's simpler, but it can't fine-tune each stroke's bend, width and opacity the way gradients can.

**What exactly is the score?** The average absolute difference between the canvas and the original, per pixel and
colour channel, on a 0-1 scale (called L1). In the first two phases both images are blurred first. There's also a
small penalty that stops strokes from stretching longer than about six brush widths.

**Why does the GIMP version look the same as the clean video?** GIMP fills the exact same tapered outline the
painter used. Checked offline: the two renderings differ by about 4 out of 255 levels on average, all at the soft
edges.

---

## Files

| File | What it does |
|---|---|
| `src/strokes.py` | The soft, tapered, differentiable brush; draws strokes at any size |
| `src/paint.py` | The painter: phases, rounds, the critic's error map, the optimiser |
| `src/film.py` | Renders `strokes.json` into the clean vertical time-lapse |
| `src/gimp_replay.py` | Runs inside GIMP: builds layers and paints the strokes live |
| `src/edit_obs.py` | Turns the OBS recording into a sped-up, captioned vertical video |
| `docs/video/` | Both finished videos (clean render, GIMP screen recording) |
| `CLAUDE.md` | Notes Claude Code reads when it works in this folder |
| `docs/diagrams/*.yaml` | Source for the diagrams |

## What's next

- A second pass with small brushes on just the face and hands, where the eyes are weakest.
- Claude as art director between phases: look at each phase's image and adjust brush sizes and the number of rounds.
- A "new portrait in Leonardo's style" version, where a learned GAN-style critic does earn its place.

## Credits

- *Mona Lisa*, Leonardo da Vinci (c. 1503–1519), public domain. Scan: C2RMF via Wikimedia Commons.
- Ideas: Hertzmann, "Painterly Rendering with Curved Brush Strokes of Multiple Sizes" (1998); Huang et al.,
  "Learning to Paint" (2019); Zou et al., "Stylized Neural Painting" (2021). The code here is written from scratch.
- [gimp-mcp](https://github.com/gimp-mcp/gimp-mcp) for the GIMP connection.
