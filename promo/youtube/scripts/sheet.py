import subprocess, sys
from PIL import Image
v, ts = sys.argv[1], [float(t) for t in sys.argv[2].split(",")]
ims = []
for t in ts:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", v, "-frames:v", "1", "t.png"], check=True)
    ims.append(Image.open("t.png").convert("RGB").resize((480, 252)))
o = Image.new("RGB", (1440, 252 * ((len(ims) + 2) // 3)))
for k, im in enumerate(ims):
    o.paste(im, ((k % 3) * 480, (k // 3) * 252))
o.save("sheet.png")
