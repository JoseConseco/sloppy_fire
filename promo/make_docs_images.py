"""Docs images from the raw screenshots (promo/doc_create.png, promo/doc_edit.png): python3 -I promo/make_docs_images.py"""
import os
import sys

sys.path.insert(0, os.path.expanduser("~/.agents/skills/blender-docs-maker/scripts"))
from doc_image import ellipse, load, save  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
img = os.path.join(here, "..", "docs", "img")
im = load(os.path.join(here, "doc_create.png"), (330, 60, 1046, 580))
ellipse(im, 569, 198, 125, 17, 0)  # Make Fire
ellipse(im, 698, 499, 16, 16, 0)  # TF tab
save(im, os.path.join(img, "tf_panel_new.jpg"))
im = load(os.path.join(here, "doc_edit.png"), (230, 60, 1046, 600))
save(im, os.path.join(img, "tf_panel_edit.jpg"))
print("ok")
