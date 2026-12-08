"""Cut the OBS screen recording of the GIMP replay into a vertical 1080x1920 time-lapse.

Layout: the GIMP window cropped around the canvas (menu bar kept, so it reads as real GIMP), scaled to
full width in the middle; the bars above and below are filled with a blurred, darkened, zoomed copy of the
canvas instead of black; a title on top and a caption per segment underneath.

Each segment of the recording gets its own speed, so the false start and the recovery stay readable and
the long detail phase flies by. The source recording is never modified.

Run:  python src/edit_obs.py "<recording.mkv>" out/run1/gimp_timelapse.mp4
"""
import subprocess
import sys

# (start s, end s, speed, caption) in the source recording
SEGMENTS = [
    (0, 75, 6, "attempt 1  -  underpainting"),
    (75, 160, 20, "bug  -  off-canvas strokes flooded a whole layer"),
    (160, 185, 5, "fixed  -  fresh canvas"),
    (185, 216, 3, "underpainting"),
    (216, 895.3, 22, "block-in  >  modelling  >  detail  >  finishing"),
]
HOLD = 3.0
TITLE = "A GPU-fitted brush paints the Mona Lisa"
SUB = "4,432 strokes  -  live in GIMP"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

CANVAS = "332:496:452:92"     # the painting inside the 1280x720 recording (w:h:x:y)
WINDOW = "560:720:338:0"      # canvas plus some GIMP around it, menu bar included


def build(src, out):
    # One piecewise time-warp instead of trim+concat (five trims of one input buffer frames until OOM).
    t, captions, expr = 0.0, [], None
    pieces = []
    for a, b, speed, cap in SEGMENTS:
        pieces.append((a, b, t, speed))
        d = (b - a) / speed
        captions.append((t, t + d, cap)); t += d
    for a, b, t0, speed in reversed(pieces):
        piece = f"({t0:.4f}+(T-{a})/{speed})"
        expr = piece if expr is None else f"if(lt(T,{b}),{piece},{expr})"
    parts = [f"[0:v]setpts='({expr})/TB'[cat0]"]
    concat = "[cat0]null[cat]"
    draw = [f"drawtext=fontfile={FONT_B}:text='{TITLE}':fontsize=42:fontcolor=0xECE2CD:x=(w-tw)/2:y=120",
            f"drawtext=fontfile={FONT}:text='{SUB}':fontsize=36:fontcolor=0xB0A890:x=(w-tw)/2:y=195"]
    for a, b, cap in captions:
        draw.append(f"drawtext=fontfile={FONT}:text='{cap}':fontsize=38:fontcolor=0xECE2CD:x=(w-tw)/2:y=1690"
                    f":enable='between(t,{a:.2f},{b:.2f})'")
    fc = ";".join(parts + [concat,
        "[cat]fps=30,split[a][b]",
        f"[a]crop={CANVAS},scale=-2:1920,crop=1080:1920,boxblur=30:3,eq=brightness=-0.18[bg]",
        f"[b]crop={WINDOW},scale=1080:-2:flags=lanczos[fg]",
        "[bg][fg]overlay=(W-w)/2:(H-h)/2," + ",".join(draw) + f",tpad=stop_mode=clone:stop_duration={HOLD}[v]"])
    cmd = ["ffmpeg", "-y", "-v", "error", "-stats", "-i", src, "-filter_complex", fc, "-map", "[v]", "-an",
           "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
    print(f"{out}: about {t + HOLD:.1f} s")


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
