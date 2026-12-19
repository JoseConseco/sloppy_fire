"""Static checks, no Blender needed.  Run:  python3 tests/check_static.py

1. every .py file in the repo root, promo/ and site/ parses
2. preset keys in live_presets.py <-> thumbs/<KEY>.png match both ways
3. the preset count written in the docs/landing page is the real count
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
failed = []


def report(ok, name, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" - " + detail if detail else ""))
    if not ok:
        failed.append(name)


def preset_keys():
    tree = ast.parse((ROOT / "live_presets.py").read_text(encoding="utf-8"))
    keys = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            if any(isinstance(t, ast.Name) and t.id == "PRESETS" for t in node.targets):
                keys += [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "PRESETS"
                        and isinstance(t.slice, ast.Constant)):
                    keys.append(t.slice.value)
    return keys


# 1. syntax
files = sorted(list(ROOT.glob("*.py")) + list((ROOT / "promo").glob("*.py")) + list((ROOT / "site").glob("*.py")))
for f in files:
    try:
        ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        report(True, "parse " + str(f.relative_to(ROOT)))
    except SyntaxError as e:
        report(False, "parse " + str(f.relative_to(ROOT)), str(e))

# 2. presets vs thumbnails
keys = preset_keys()
report(len(keys) > 0, "found PRESETS keys", str(len(keys)))
dupes = sorted({k for k in keys if keys.count(k) > 1})
report(not dupes, "no duplicate preset keys", ", ".join(dupes))
thumbs = {p.stem for p in (ROOT / "thumbs").glob("*.png")}
missing = sorted(set(keys) - thumbs)
extra = sorted(thumbs - set(keys))
report(not missing, "every preset has a thumbnail", ", ".join(missing))
report(not extra, "every thumbnail has a preset", ", ".join(extra))

# 3. preset count in the texts
n = len(set(keys))
for rel in ("docs/live.md", "docs/index.md", "landing/index.html"):
    text = (ROOT / rel).read_text(encoding="utf-8")
    found = [int(m) for m in re.findall(r"(\d+)\s+presets", text)]
    bad = [m for m in found if m != n]
    report(bool(found) and not bad, "preset count in " + rel,
           "real %d, text says %s" % (n, found) if (bad or not found) else str(n))

print("%d check(s) failed" % len(failed) if failed else "all checks passed")
sys.exit(1 if failed else 0)
