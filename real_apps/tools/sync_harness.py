#!/usr/bin/env python3
"""Copies the shared code blocks into every real_apps/*.cu file.

Each .cu file is self-contained (it can be uploaded and compiled on its own),
so shared code is pasted into it between marker lines:

  // ===== BEGIN COMMON HARNESS =====      ... // ===== END COMMON HARNESS =====
  // ===== BEGIN STENCIL2D FRAMEWORK ===== ... // ===== END STENCIL2D FRAMEWORK =====
  // ===== BEGIN FILTER2D FRAMEWORK =====  ... // ===== END FILTER2D FRAMEWORK =====

Edit tools/harness.inc, tools/stencil2d.inc or tools/filter2d.inc, then run
    python3 tools/sync_harness.py          (from the real_apps folder)
to update every file that contains the markers.  --check only reports files
whose copy differs.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLOCKS = {"COMMON HARNESS": "harness.inc", "STENCIL2D FRAMEWORK": "stencil2d.inc",
          "FILTER2D FRAMEWORK": "filter2d.inc"}


def sync(text, name, body):
    begin, end = f"// ===== BEGIN {name} =====", f"// ===== END {name} ====="
    i = text.find(begin)
    if i < 0:
        return text
    j = text.find(end, i)
    if j < 0:
        raise SystemExit(f"missing end marker for {name}")
    j += len(end)
    return text[:i] + body.strip("\n") + text[j:]


def main():
    check = "--check" in sys.argv
    bodies = {}
    for name, fn in BLOCKS.items():
        path = ROOT / "tools" / fn
        if path.exists():
            body = path.read_text()
            if f"// ===== BEGIN {name} =====" not in body:
                raise SystemExit(f"{fn} lacks its BEGIN marker")
            bodies[name] = body
    changed = 0
    for cu in sorted(ROOT.glob("*.cu")):
        old = cu.read_text()
        new = old
        for name, body in bodies.items():
            new = sync(new, name, body)
        if new != old:
            changed += 1
            print(("differs: " if check else "updated: ") + cu.name)
            if not check:
                cu.write_text(new)
    print(f"{changed} file(s) {'differ' if check else 'updated'}")
    return 1 if (check and changed) else 0


if __name__ == "__main__":
    sys.exit(main())
