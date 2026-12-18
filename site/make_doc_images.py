#!/usr/bin/env python3
"""Builds the docs images (docs/img/*.jpg) from raw window screenshots (1920 x 1052, taken in Blender) and the preset thumbnails.
    python3 site/make_doc_images.py RAW_DIR [name ...]        # all images, or only the named ones
The raw screenshots are not in the repository: see the capture notes next to each image below."""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "img")
RAW = sys.argv[1] if len(sys.argv) > 1 else "raw"
GREEN = (120, 255, 40)
BG = (43, 43, 43)
FONT = "/usr/share/fonts/noto/NotoSans-Regular.ttf"
FONT_B = "/usr/share/fonts/noto/NotoSans-SemiBold.ttf"


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_B if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


def raw(name, crop=None):
    im = Image.open(os.path.join(RAW, name + ".png")).convert("RGB")
    return im.crop(crop) if crop else im


def fit(im, width):
    return im.resize((width, round(im.height * width / im.width)), Image.Resampling.LANCZOS)


def ellipse(im, cx, cy, rx, ry, width=3):
    ImageDraw.Draw(im).ellipse((cx - rx, cy - ry, cx + rx, cy + ry), outline=GREEN, width=width)
    return im


def label(im, text, x=10, y=8, size=20):
    """Name of a tile, white on a dark plate (top left)."""
    d = ImageDraw.Draw(im, "RGBA")
    f = font(size, True)
    w = d.textlength(text, font=f)
    d.rounded_rectangle((x - 6, y - 3, x + w + 6, y + size + 7), 5, fill=(20, 20, 20, 190))
    d.text((x, y), text, font=f, fill=(255, 255, 255))
    return im


def grid(tiles, cols, gap=6, background=BG):
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), background)
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * (w + gap), (i // cols) * (h + gap)))
    return out


def save(im, name, width=None):
    if width and im.width != width:
        im = fit(im, width)
    path = os.path.join(IMG, name + ".jpg")
    im.save(path, quality=88, optimize=True, progressive=True)
    print(f"{path}  {im.width} x {im.height}  {os.path.getsize(path) // 1024} KB")


# ---------------------------------------------------------------- images
VIEW = (0, 26, 1568, 960)            # the 3D viewport with its header, sidebar included (top menu bar cut off)


def tf_overview():
    """nice_fire.blend copy, Bonfire, 96 steps, sidebar widened by a drag; view (80, 28), dist 2.6"""
    save(raw("overview", VIEW), "tf_overview", 1280)


def tf_start():
    """the same scene with the fire removed, Cube selected: the panel before a fire exists"""
    im = raw("gs_start", VIEW)
    ellipse(im, 1326, 321, 212, 19)                     # Live GPU Fire button
    save(im, "tf_start", 1280)


def tf_picker():
    """a click on the preset picture: the gallery of the category"""
    im = raw("gs_picker", (640, 60, 1568, 560))
    save(im, "tf_picker", 928)


def tf_looks():
    """nice_fire.blend copy, Bonfire, 96 steps, sidebar closed; view (82, 28) dist 1.9 shift z 0.25; live_look switched between shots"""
    keys = [("DEFAULT", "Default"), ("NIGHT", "Night"), ("INFERNO", "Inferno"), ("SOFT", "Soft"),
            ("DAYLIGHT", "Daylight"), ("CINEMATIC", "Cinematic"), ("TOON", "Toon"), ("BLAST", "Blast")]
    tiles = [label(fit(raw("look_" + k, (500, 120, 1070, 900)), 300), n) for k, n in keys]
    save(grid(tiles, 4), "tf_looks", 1212)


def tf_particles():
    """the same fire on a dark viewport background (Shading > Background > Viewport), 72 steps, one kind each"""
    keys = [("SPARKS", "Sparks"), ("EMBERS", "Embers"), ("ASH", "Ash"), ("DEBRIS", "Debris")]
    tiles = [label(fit(raw("part_" + k, (600, 180, 1050, 790)), 300), n) for k, n in keys]
    save(grid(tiles, 4), "tf_particles", 1218)


def tf_fields():
    """Bonfire, 96 steps each, one Blender field at a time near the fire (Wind 1.5 from -X, Vortex 1.5, Turbulence 4 size 0.5); fixed view"""
    keys = [("NONE", "No field"), ("WIND", "Wind"), ("VORTEX", "Vortex"), ("TURBULENCE", "Turbulence")]
    tiles = [label(fit(raw("field_" + k, (430, 110, 1150, 950)), 300), n) for k, n in keys]
    save(grid(tiles, 4), "tf_fields", 1218)


def tf_dye():
    """three spheres 0.75 m apart, Smoke Plume, each with its own smoke colour, 140 steps"""
    save(raw("dye", (380, 240, 1220, 880)), "tf_dye", 840)


def tf_handles():
    """the dye fire's box selected: the handles on its faces"""
    save(raw("handles", (380, 130, 1260, 820)), "tf_handles", 880)


def tf_filters():
    """Bonfire, Night look: no filter, Slice Y 0.45 - 0.55, Pixelate 8"""
    keys = [("NONE", "No filter"), ("SLICE", "Slice"), ("PIXEL", "Pixelate")]
    tiles = [label(fit(raw("filt_" + k, (480, 120, 1090, 930)), 400), n) for k, n in keys]
    save(grid(tiles, 3), "tf_filters", 1212)


def tf_lights():
    """Smoke Plume lit by a blue and an orange point lamp (120 W): Scene Lights off | on"""
    tiles = [label(fit(raw("lights_" + k, (380, 120, 1220, 950)), 600), n) for k, n in (("OFF", "Scene Lights off"), ("ON", "Scene Lights on"))]
    save(grid(tiles, 2), "tf_lights", 1206)


def panel(name, crop_h):
    """a sidebar panel (window x 1120 - 1535) from the top of the Turbo Fire panel"""
    return raw(name, (1120, 60, 1535, 60 + crop_h))


def tf_panels():
    """the sidebar with one sub-panel open at a time (opened by clicks): Emitters, Forces & Colliders | Look | Particles"""
    tiles = [panel("panel_emitters", 845), panel("panel_look", 845), panel("panel_particles", 845)]
    save(grid(tiles, 3, gap=10), "tf_panels")


def tf_sprites():
    """turbo_fire.sprite_export, Bonfire, every pass, 1 x 1 sheet of frame 70, cell 384 (folder RAW/sprites)"""
    keys = [("full", "Full Image"), ("smoke", "Smoke"), ("flames", "Flames"), ("alpha", "Alpha"), ("masks", "Masks"),
            ("depth", "Depth"), ("normal", "Normal From Density"), ("motion", "Motion Vectors"),
            ("sixway_RTBA", "Six-Way: right, top, back"), ("sixway_LBFE", "Six-Way: left, bottom, front")]
    tiles = []
    for k, n in keys:
        im = Image.open(os.path.join(RAW, "sprites", "Cube_%s.png" % k)).convert("RGBA")
        if k in ("full", "smoke", "flames"):                     # colour passes: over the dark page colour
            base = Image.new("RGBA", im.size, BG + (255,))
            im = Image.alpha_composite(base, im)
        im = im.convert("RGB").resize((240, 240), Image.Resampling.LANCZOS)
        tiles.append(label(im, n, 8, 6, 14))
    save(grid(tiles, 5), "tf_sprites")


def tf_manta_new():
    """manta.blend (nice_fire copy without the live fire), Cube selected, sidebar widened: before Make Fire"""
    im = raw("manta_new_keep", VIEW)
    ellipse(im, 1334, 519, 212, 19)                     # Make Fire button
    save(im, "tf_manta_new", 1280)


def tf_manta_edit():
    """after turbo_fire.make_fire, frames 1 - 45 played (Replay cache)"""
    save(raw("manta_edit", VIEW), "tf_manta_edit", 1280)


ALL = [tf_overview, tf_start, tf_picker, tf_looks, tf_particles, tf_fields, tf_dye, tf_handles, tf_filters, tf_lights,
       tf_panels, tf_sprites, tf_manta_new, tf_manta_edit]

if __name__ == "__main__":
    want = set(sys.argv[2:])
    for fn in ALL:
        if not want or fn.__name__ in want:
            try:
                fn()
            except FileNotFoundError as e:
                print("skipped", fn.__name__, "-", e)
