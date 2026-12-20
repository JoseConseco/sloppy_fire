"""Build the documentation site: docs/*.md -> one page, _site/docs/index.html (+ img, video, preset thumbnails).

    pip install markdown        (3.x)
    python3 site/build_docs.py [OUT_DIR]      default OUT_DIR: _site

The pages become chapters of one long page with a sticky table of contents. Old mkdocs URLs (docs/live.html ...)
get small redirect pages to their chapter. The preset gallery is read from live_presets.py's PRESETS and thumbs/*.png."""

import html
import re
import shutil
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "_site"

# chapter id, source page, title in the table of contents
CHAPTERS = [
    ("overview", "index.md", "Overview"),
    ("install", "install.md", "Install"),
    ("getting-started", "getting_started.md", "Getting Started"),
    ("live", "live.md", "Live GPU Fire"),
    ("faq", "faq.md", "FAQ"),
    ("presets", None, "Presets"),
]
PAGE_TO_CHAPTER = {src: cid for cid, src, _t in CHAPTERS if src}
CATEGORY_NAMES = {"FIRE": "Fire", "EXPLOSION": "Explosions", "SMOKE": "Smoke & Steam", "JET": "Jets", "MAGIC": "Magic", "CLOUD": "Clouds", "LIQUID": "Liquids"}


def version():
    m = re.search(r'^version = "([^"]+)"', (ROOT / "blender_manifest.toml").read_text(), re.M)
    return m.group(1) if m else ""


def presets():
    """[(key, category, name, description)] in the order of live_presets.py (data only: it loads without Blender)"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("tf_live_presets", ROOT / "live_presets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return [(k, v[0], v[1], v[2]) for k, v in mod.PRESETS.items()]


def render_page(cid, text):
    """markdown -> (title, html, [(id, title)] of its sections). Headings move down one level (the page is a chapter)"""
    md = markdown.Markdown(extensions=["tables", "admonition", "toc", "attr_list", "md_in_html"],
                           extension_configs={"toc": {"permalink": False}})
    out = md.convert(text)
    m = re.search(r"<h1[^>]*>(.*?)</h1>\s*", out, re.S)
    title = re.sub("<[^>]+>", "", m.group(1)) if m else cid
    out = out[:m.start()] + out[m.end():] if m else out
    # ids unique on the one page: prefix them with the chapter
    out = re.sub(r'id="([^"]+)"', lambda g: f'id="{cid}-{g.group(1)}"', out)
    out = re.sub(r'href="#([^"]+)"', lambda g: f'href="#{cid}-{g.group(1)}"', out)

    def link(g):                                   # page.md / page.md#part -> #chapter / #chapter-part
        page, part = g.group(1), g.group(2)
        ch = PAGE_TO_CHAPTER.get(page)
        if ch is None:
            return g.group(0)
        return f'href="#{ch}-{part}"' if part else f'href="#{ch}"'
    out = re.sub(r'href="(?:\./)?([a-z_]+\.md)(?:#([^"]+))?"', link, out)
    out = re.sub(r'src="\./', 'src="', out)
    # h2 -> h3 ... (h6 stays)
    for n in (5, 4, 3, 2):
        out = re.sub(rf"<(/?)h{n}([ >])", rf"<\1h{n + 1}\2", out)
    sections = re.findall(r'<h3 id="([^"]+)">(.*?)</h3>', out)
    sections = [(i, re.sub("<[^>]+>", "", t)) for i, t in sections]
    # figures: an image / video paragraph followed by an italic caption paragraph
    out = re.sub(r"<p>(<img [^>]+>)</p>\s*<p><em>(.*?)</em></p>", r'<figure>\1<figcaption>\2</figcaption></figure>', out, flags=re.S)
    # the usual form: the caption line right under the image line, so both are in one paragraph
    out = re.sub(r"<p>(<img [^>]+>)\s*<em>(.*?)</em></p>", r'<figure>\1<figcaption>\2</figcaption></figure>', out, flags=re.S)
    out = re.sub(r"(<video.*?</video>)\s*<p><em>(.*?)</em></p>", r'<figure>\1<figcaption>\2</figcaption></figure>', out, flags=re.S)
    out = re.sub(r'<video style="[^"]*"', "<video", out)
    out = re.sub(r"<table>", '<div class="tw"><table>', out).replace("</table>", "</table></div>")
    return title, out, sections


def presets_chapter():
    items = presets()
    cats = []
    for k, c, n, d in items:
        if c not in cats:
            cats.append(c)
    parts = ['<p>All presets, as the live fire draws them. Pick one in the <code>Live GPU Fire</code> panel: click the picture under '
             '<code>Preset</code> to see the presets of a category as pictures. Every preset also sets a look, and you can change both.</p>']
    sections = []
    for c in cats:
        sid = f"presets-{c.lower()}"
        name = CATEGORY_NAMES.get(c, c.title())
        group = [(k, n, d) for k, cc, n, d in items if cc == c]
        sections.append((sid, f"{name}"))
        parts.append(f'<h3 id="{sid}">{html.escape(name)} <span class="count">{len(group)}</span></h3><ul class="presets">')
        for k, n, d in group:
            parts.append(f'<li><img src="thumbs/{k}.png" alt="" loading="lazy" width="160" height="160">'
                         f'<b>{html.escape(n)}</b><span>{html.escape(d)}</span></li>')
        parts.append("</ul>")
    return "Presets", "\n".join(parts), sections


TEMPLATE = (Path(__file__).parent / "docs_template.html").read_text()


def build():
    ver = version()
    chapters, nav = [], []
    for cid, src, toc_title in CHAPTERS:
        if src is None:
            title, body, sections = presets_chapter()
        else:
            title, body, sections = render_page(cid, (DOCS / src).read_text())
        if cid == "overview":
            title = "Overview"
        chapters.append(f'<section class="chapter" id="{cid}" aria-labelledby="{cid}-h">'
                        f'<h2 id="{cid}-h"><a href="#{cid}">{html.escape(title)}</a></h2>\n{body}\n</section>')
        sub = "".join(f'<a href="#{i}">{html.escape(t)}</a>' for i, t in sections)
        nav.append(f'<div class="grp"><a class="ch" href="#{cid}">{html.escape(toc_title)}</a>{sub}</div>')
    page = (TEMPLATE.replace("{{VERSION}}", ver).replace("{{NAV}}", "\n".join(nav)).replace("{{CHAPTERS}}", "\n".join(chapters)))
    d = OUT / "docs"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "index.html").write_text(page)
    for sub in ("img", "video", "files"):
        shutil.copytree(DOCS / sub, d / sub)
    shutil.copytree(ROOT / "thumbs", d / "thumbs")
    # the old mkdocs addresses still lead somewhere
    for cid, src, _t in CHAPTERS:
        if src and src != "index.md":
            stub = src.replace(".md", ".html")
            (d / stub).write_text(f'<!doctype html><meta charset="utf-8"><title>Sloppy Fire docs</title>'
                                  f'<meta http-equiv="refresh" content="0; url=./#{cid}"><link rel="canonical" href="./#{cid}">'
                                  f'<a href="./#{cid}">Sloppy Fire documentation</a>')
    for old in ("panel.html", "tips.html"):           # pages of the retired Mantaflow mode
        (d / old).write_text('<!doctype html><meta charset="utf-8"><title>Sloppy Fire docs</title>'
                             '<meta http-equiv="refresh" content="0; url=./"><link rel="canonical" href="./"><a href="./">Sloppy Fire documentation</a>')
    print(f"docs: {d / 'index.html'} ({len(page) // 1024} KB, {len(chapters)} chapters)")


if __name__ == "__main__":
    build()
