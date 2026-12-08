"""Replay strokes.json inside GIMP, live, one stroke at a time, onto one named layer per phase.

Runs INSIDE GIMP's Python (sent through the GIMP MCP `call_api`), e.g.:
    exec(open('/home/.../stroke-painter/src/gimp_replay.py').read())
    setup('/home/.../out/run1/strokes.json', width=1000)
    paint(0, 400)            # repeat in chunks so no single MCP call runs past its timeout
    save('/home/.../out/run1/painting.xcf')

Each stroke becomes its tapered outline (the same shape the optimiser used), selected with a 1 px
feather and filled with the stroke's colour at the stroke's opacity. GIMP's own paintbrush can't
taper without a pen, so the outline route is the faithful one.

The pure helper `outline()` has no GIMP imports, so it can be tested outside GIMP.
"""
import json
import math
import time

N = 16   # points along each side of a stroke outline


def outline(s, scale):
    """Polygon (flat list x0,y0,x1,y1,...) in pixels for one stroke dict. `scale` = image height in px."""
    p0, p1, p2 = s["p0"], s["p1"], s["p2"]
    left, right = [], []
    for i in range(N + 1):
        t = i / N
        x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
        y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
        dx = 2 * (1 - t) * (p1[0] - p0[0]) + 2 * t * (p2[0] - p1[0])
        dy = 2 * (1 - t) * (p1[1] - p0[1]) + 2 * t * (p2[1] - p1[1])
        n = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / n, dx / n
        half = 0.5 * s["width"] * (0.35 + 0.65 * math.sqrt(max(0.0, math.sin(math.pi * t))))
        left.append((x + nx * half, y + ny * half))
        right.append((x - nx * half, y - ny * half))
    pts = left + right[::-1]
    return [c * scale for p in pts for c in p]


PIECES = 4


def outline_pieces(s, scale):
    """The same outline cut into PIECES short polygons (overlapping by one point). A stroke that bends back
    on itself makes a self-crossing outline, which GIMP fills with holes; short pieces don't cross."""
    flat = outline(s, scale)
    pts = list(zip(flat[0::2], flat[1::2]))
    left, right = pts[:N + 1], pts[N + 1:][::-1]
    step = N // PIECES
    out = []
    for k in range(PIECES):
        a, b = k * step, min(N, (k + 1) * step)
        poly = left[a:b + 1] + right[a:b + 1][::-1]
        out.append([c for p in poly for c in p])
    return out


def hexcolor(rgb):
    return "#%02x%02x%02x" % tuple(max(0, min(255, round(v * 255))) for v in rgb)


# --- everything below needs GIMP --------------------------------------------------------------------

STATE = {}


def setup(script_path, width=1000):
    from gi.repository import Gimp, Gegl
    s = json.loads(open(script_path).read())
    h = round(width / s["aspect"])
    img = Gimp.Image.new(width, h, Gimp.ImageBaseType.RGB)
    img.undo_disable()                                   # thousands of fills; undo history would crawl
    ground = Gimp.Layer.new(img, "0 toned ground", width, h, Gimp.ImageType.RGB_IMAGE, 100, Gimp.LayerMode.NORMAL)
    img.insert_layer(ground, None, 0)
    Gimp.context_set_foreground(Gegl.Color.new(hexcolor(s["base"])))
    ground.edit_fill(Gimp.FillType.FOREGROUND)
    layers = {}
    for k, p in enumerate(s["phases"]):
        lay = Gimp.Layer.new(img, f"{k + 1} {p['name']}", width, h, Gimp.ImageType.RGBA_IMAGE, 100, Gimp.LayerMode.NORMAL)
        img.insert_layer(lay, None, 0)
        layers[p["name"]] = lay
    Gimp.context_set_antialias(True)
    Gimp.context_set_feather(True)
    Gimp.context_set_feather_radius(1.0, 1.0)
    Gimp.context_set_paint_mode(Gimp.LayerMode.NORMAL)
    disp = Gimp.Display.new(img)
    Gimp.displays_flush()
    STATE.update(img=img, layers=layers, strokes=s["strokes"], h=h, disp=disp)
    return f"{width}x{h}, {len(s['strokes'])} strokes, {len(layers)} phase layers"


def paint(start, end, flush_every=1, delay=0.0):
    """Paint strokes[start:end]. flush_every=1 shows every stroke; delay (seconds) slows it for filming."""
    from gi.repository import Gimp, Gegl
    img, h = STATE["img"], STATE["h"]
    strokes = STATE["strokes"][start:end]
    t0 = time.time()
    skipped = 0
    for i, s in enumerate(strokes):
        for k, poly in enumerate(outline_pieces(s, h)):
            img.select_polygon(Gimp.ChannelOps.REPLACE if k == 0 else Gimp.ChannelOps.ADD, poly)
        if not Gimp.Selection.bounds(img)[1]:
            skipped += 1      # stroke lies off the canvas: an empty selection would fill the WHOLE layer
            continue
        Gimp.context_set_foreground(Gegl.Color.new(hexcolor(s["color"])))
        Gimp.context_set_opacity(100.0 * s["alpha"])
        STATE["layers"][s["phase"]].edit_fill(Gimp.FillType.FOREGROUND)
        if (i + 1) % flush_every == 0:
            Gimp.Selection.none(img)
            Gimp.displays_flush()
            if delay:
                time.sleep(delay)
    Gimp.Selection.none(img)
    Gimp.context_set_opacity(100.0)
    Gimp.displays_flush()
    return f"painted {start}..{start + len(strokes)} in {time.time() - t0:.1f}s ({skipped} off-canvas skipped)"


def close():
    """Close the replay image without saving (used to restart on a clean canvas)."""
    from gi.repository import Gimp
    if STATE.get("disp"):
        STATE["disp"].delete()
    if STATE.get("img") and STATE["img"].is_valid():
        STATE["img"].delete()
    STATE.clear()


def save(path):
    from gi.repository import Gimp, Gio
    Gimp.file_save(Gimp.RunMode.NONINTERACTIVE, STATE["img"], Gio.File.new_for_path(path), None)
    return path
