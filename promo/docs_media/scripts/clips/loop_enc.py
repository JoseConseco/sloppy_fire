"""loop_enc.py DIR OUT.mp4 LOOP FADE [CROP x0,y0,x1,y1] [--noloop]: frames f%04d.png; LOOP frames out, the FADE frames after LOOP blended into the first ones"""
import os, sys, subprocess, tempfile
from PIL import Image
d, out, L, F = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
crop = tuple(int(v) for v in sys.argv[5].split(",")) if len(sys.argv) > 5 and "," in sys.argv[5] else (0, 26, 1920, 1032)
noloop = "--noloop" in sys.argv
W = min(1280, crop[2] - crop[0])
tmp = tempfile.mkdtemp(dir=os.path.dirname(out) or ".")
fr = lambda i: Image.open(os.path.join(d, "f%04d.png" % i)).convert("RGB").crop(crop)
for i in range(L):
    im = fr(i)
    if not noloop and i < F:
        im = Image.blend(fr(L + i), im, (i + 1) / (F + 1))
    im.save(os.path.join(tmp, "g%04d.png" % i))
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-i", os.path.join(tmp, "g%04d.png"), "-vf", "scale=%d:-2" % W,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "slow", "-movflags", "+faststart", out], check=True)
mid = L // 2
fr(mid).resize((W, round((crop[3] - crop[1]) * W / (crop[2] - crop[0])))).save(out.replace(".mp4", "_poster.jpg"), quality=85)
print("enc", out, L)
