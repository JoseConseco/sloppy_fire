import sys
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
SRC, OUT = sys.argv[1], sys.argv[2]
TITLE_F, SUB_F = sys.argv[3], sys.argv[4]
W, H = 1280, 720
im = Image.open(SRC).convert("RGB")                      # 1920 x 1080: the fire wall fills the lower part
crop = im.crop((260, 147, 1660, 934))                   # 16:9, the flames' base near the bottom edge
canvas = crop.resize((W, H), Image.Resampling.LANCZOS)
canvas = ImageEnhance.Contrast(ImageEnhance.Color(canvas).enhance(1.25)).enhance(1.12)
d = ImageDraw.Draw(canvas)
def glow_text(img, xy, text, font, fill, glow=(255, 110, 20), radius=18, strength=2):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).text(xy, text, font=font, fill=glow + (255,))
    layer = layer.filter(ImageFilter.GaussianBlur(radius))
    base = img.convert("RGBA")
    for _ in range(strength):
        base = Image.alpha_composite(base, layer)
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).text((xy[0] + 5, xy[1] + 6), text, font=font, fill=(0, 0, 0, 200))
    base = Image.alpha_composite(base, shadow.filter(ImageFilter.GaussianBlur(4)))
    ImageDraw.Draw(base).text(xy, text, font=font, fill=fill)
    return base.convert("RGB")
ft = ImageFont.truetype(TITLE_F, 196)
fs = ImageFont.truetype(SUB_F, 58)
fb = ImageFont.truetype(TITLE_F, 62)
x = 64
canvas = glow_text(canvas, (x, 22), "SLOPPY FIRE", ft, (255, 246, 232))
d = ImageDraw.Draw(canvas)
d.text((x + 6, 248), "Real-time fire & smoke in Blender", font=fs, fill=(255, 214, 150), stroke_width=3, stroke_fill=(0, 0, 0))
tb = d.textbbox((0, 0), "FREE", font=fb)                 # the orange tag, top right
pw, ph = tb[2] - tb[0] + 56, tb[3] - tb[1] + 34
px, py = W - pw - 48, 44
d.rounded_rectangle((px, py, px + pw, py + ph), radius=16, fill=(255, 138, 42))
d.text((px + 28 - tb[0], py + 17 - tb[1]), "FREE", font=fb, fill=(26, 13, 3))
canvas.save(OUT, quality=92)
print(OUT, canvas.size)
