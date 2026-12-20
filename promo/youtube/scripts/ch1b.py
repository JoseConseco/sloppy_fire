"""Chapter: install - a still slide (the steps of the Install page) with the spoken lines, mp4 + srt like the recorded chapters"""
import os
import subprocess
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import speak, HERE   # noqa: E402
from PIL import Image, ImageDraw, ImageFont   # noqa: E402

W, H = 1920, 1006
BG, FG, DIM, ACC = (35, 35, 38), (236, 236, 236), (160, 160, 166), (255, 140, 50)
R = "/usr/share/fonts/TTF/Roboto-Regular.ttf"
B = "/usr/share/fonts/TTF/Roboto-Bold.ttf"
M = "/usr/share/fonts/TTF/FiraCode-SemiBold.ttf"
URL = "https://joseconseco.github.io/turbo_extensions/index.json"
STEPS = [("Edit", " > Preferences > Get Extensions"),
         ("Allow Online Access", "  (if Blender asks)"),
         ("Repositories", " menu, top right  >  +  >  Add Remote Repository"),
         ("Paste the URL", ", then Create"),
         ("Search Turbo Fire", ", then Install")]
LINES = ["To install Turbo Fire, open Edit, Preferences, and Get Extensions.",
         "If Blender asks for online access, allow it.",
         "Then open the Repositories menu at the top right, click plus, and Add Remote Repository.",
         "Paste this address, and click Create.",
         "Now search for Turbo Fire, and click Install. Blender also tells you when there is an update.",
         "You can also drag the install button from the extensions page into Blender. Turbo Fire needs Blender five point two, or newer."]


def slide(path):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    f_t, f_s, f_b, f_m, f_n = (ImageFont.truetype(B, 68), ImageFont.truetype(R, 36), ImageFont.truetype(B, 36),
                               ImageFont.truetype(M, 31), ImageFont.truetype(B, 30))
    x0, y = 150, 150
    d.text((x0, y), "Install Turbo Fire", font=f_t, fill=FG)
    y += 140
    for i, (bold, rest) in enumerate(STEPS, 1):
        d.ellipse((x0, y - 2, x0 + 46, y + 44), fill=ACC)
        n = str(i)
        d.text((x0 + 23 - d.textlength(n, font=f_n) / 2, y + 4), n, font=f_n, fill=(30, 20, 10))
        d.text((x0 + 76, y), bold, font=f_b, fill=FG)
        d.text((x0 + 76 + d.textlength(bold, font=f_b), y), rest, font=f_s, fill=DIM)
        y += 78
        if i == 4:
            w = d.textlength(URL, font=f_m)
            d.rounded_rectangle((x0 + 70, y - 8, x0 + 110 + w, y + 52), 10, outline=ACC, width=3, fill=(24, 24, 26))
            d.text((x0 + 90, y + 4), URL, font=f_m, fill=FG)
            y += 92
    y += 40
    d.text((x0, y), "Or drag the install button from joseconseco.github.io/turbo_extensions into Blender.", font=f_s, fill=DIM)
    d.text((x0, y + 52), "Needs Blender 5.2 or newer.", font=f_s, fill=DIM)
    thumb = Image.open(os.path.expanduser("~/Projekty/turbo_fire/thumbs/BONFIRE.png")).convert("RGB").resize((420, 420), Image.Resampling.LANCZOS)
    im.paste(thumb, (W - 150 - 420, 150))
    im.save(path)


def ts(t):
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{round((s % 1) * 1000):03d}".replace(",1000", ",999")


if __name__ == "__main__":
    out = os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    png = os.path.join(out, "ch1b.png")
    slide(png)
    t, parts, srt = 0.8, [], []
    for i, line in enumerate(LINES, 1):
        wav, sec = speak(line, "bartosz", "qwen3_tts")
        parts.append((t, wav))
        srt.append(f"{i}\n{ts(t)} --> {ts(t + sec)}\n{line}\n")
        t += sec + 0.5
    total = t + 0.8
    with open(os.path.join(out, "ch1b.srt"), "w") as f:
        f.write("\n".join(srt))
    cmd = ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "20", "-t", f"{total:.2f}", "-i", png]
    flt, mix = [], []
    for k, (t0, wav) in enumerate(parts, 1):
        cmd += ["-i", wav]
        ms = round(t0 * 1000)
        flt.append(f"[{k}:a]adelay={ms}|{ms}[s{k}]")
        mix.append(f"[s{k}]")
    flt.append("".join(mix) + f"amix=inputs={len(mix)}:normalize=0,apad,atrim=0:{total:.3f}[a]")
    subprocess.run(cmd + ["-filter_complex", ";".join(flt), "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                          "-crf", "18", "-tune", "stillimage", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
                          os.path.join(out, "ch1b.mp4")], check=True)
    print("ch1b", round(total, 1))
