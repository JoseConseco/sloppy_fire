"""Join the chapter takes into one YouTube video: chapter title for the first seconds, 1920 x 1080 (letterbox), 30 fps,
one .srt with the offsets, and the chapter list for the description"""
import os
import re
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
CHAPTERS = [("ch1", "Intro"), ("ch1b", "Install"), ("ch2", "Your first fire"), ("ch3", "The presets"), ("ch4", "Simulation settings"),
            ("ch5", "Emitters, forces and colliders"), ("ch6", "Look"), ("ch7", "Particles"), ("ch8", "Geometry Nodes"),
            ("ch9", "Bake and render"), ("ch10", "Outro")]
NO_TITLE = {"ch1", "ch1b", "ch10"}
B = "/usr/share/fonts/TTF/Roboto-Bold.ttf"


def dur(p):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p],
                                capture_output=True, text=True, check=True).stdout)


def card(text, path):
    f = ImageFont.truetype(B, 46)
    w = int(ImageDraw.Draw(Image.new("RGBA", (1, 1))).textlength(text, font=f))
    im = Image.new("RGBA", (w + 64, 84), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w + 63, 83), 12, fill=(20, 20, 22, 215))
    d.rectangle((0, 12, 7, 71), fill=(255, 140, 50, 255))
    d.text((34, 14), text, font=f, fill=(240, 240, 240, 255))
    im.save(path)


def ts(t):
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{round((s % 1) * 1000):03d}".replace(",1000", ",999")


def parse_srt(p):
    out = []
    for block in open(p).read().strip().split("\n\n"):
        lines = block.strip().split("\n")
        a, b = re.findall(r"(\d+):(\d+):(\d+),(\d+)", lines[1])
        sec = lambda x: int(x[0]) * 3600 + int(x[1]) * 60 + int(x[2]) + int(x[3]) / 1000   # noqa: E731
        out.append((sec(a), sec(b), " ".join(lines[2:])))
    return out


def main(final):
    parts, t0, subs, marks = [], 0.0, [], []
    for key, title in CHAPTERS:
        src = os.path.join(OUT, key + ".mp4")
        part = os.path.join(OUT, f"part_{key}.mp4")
        vf = "scale=1920:1006,pad=1920:1080:0:37:black,fps=30"
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", src]
        if key not in NO_TITLE:
            png = os.path.join(OUT, f"title_{key}.png")
            card(title, png)
            cmd += ["-loop", "1", "-i", png]
            flt = (f"[0:v]{vf}[v];[1:v]format=rgba,fade=t=in:st=0.2:d=0.3:alpha=1,fade=t=out:st=3.2:d=0.4:alpha=1[c];"
                   f"[v][c]overlay=48:1080-37-84-40:shortest=1[o]")
            cmd += ["-filter_complex", flt, "-map", "[o]", "-map", "0:a"]
        else:
            cmd += ["-vf", vf, "-map", "0:v", "-map", "0:a"]
        cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", part]
        subprocess.run(cmd, check=True)
        d = dur(part)
        marks.append((t0, title))
        for a, b, text in parse_srt(os.path.join(OUT, key + ".srt")):
            subs.append((t0 + a, t0 + b, text))
        parts.append(part)
        t0 += d
        print(f"{key:5s} {d:6.1f} s  {title}")
    lst = os.path.join(OUT, "parts.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{p}'\n" for p in parts)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart", final],
                   check=True)
    base = os.path.splitext(final)[0]
    with open(base + ".srt", "w") as f:
        for i, (a, b, text) in enumerate(subs, 1):
            f.write(f"{i}\n{ts(a)} --> {ts(b)}\n{text}\n\n")
    with open(base + "_chapters.txt", "w") as f:
        for t, title in marks:
            f.write(f"{int(t // 60)}:{int(t % 60):02d} {title}\n")
    print(f"{final}: {t0:.1f} s ({t0 / 60:.1f} min)")
    print(open(base + "_chapters.txt").read())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "sloppy_fire_intro.mp4"))
