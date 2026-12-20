"""enc.py DIR OUTDIR LOOP FADE x0,y0,x1,y1: the frames as a seamless 1920x1080 loop: inferno.mp4, inferno.webm, inferno_poster.jpg"""
import os, sys, subprocess, tempfile
from PIL import Image
d, outd, L, F = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
crop = tuple(int(v) for v in sys.argv[5].split(","))
tmp = tempfile.mkdtemp(dir=os.path.expanduser("~/.cache"))
fr = lambda i: Image.open(os.path.join(d, "f%04d.png" % i)).convert("RGB").crop(crop).resize((1920, 1080), Image.LANCZOS)
for i in range(L):
    im = fr(i)
    if i < F:
        im = Image.blend(fr(L + i), im, (i + 1) / (F + 1))
    im.save(os.path.join(tmp, "g%04d.png" % i))
src = ["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-i", os.path.join(tmp, "g%04d.png")]
subprocess.run(src + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "slow", "-tune", "film", "-an",
                      "-movflags", "+faststart", os.path.join(outd, "inferno.mp4")], check=True)
subprocess.run(src + ["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-crf", "33", "-b:v", "0", "-row-mt", "1", "-an",
                      os.path.join(outd, "inferno.webm")], check=True)
Image.open(os.path.join(tmp, "g%04d.png" % (L // 2))).save(os.path.join(outd, "inferno_poster.jpg"), quality=85)
print("done", tmp)
