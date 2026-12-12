"""Shared settings for the Supplementary Information figures.

Every SI figure is drawn at the width it prints in the SI document (the
6-inch text block), so the point sizes below are the sizes the reader
sees: body (ticks, axis labels) 9 pt, bold panel titles, bold panel
letters inside a free corner, and no annotation below 8 pt. House style
comes from the paper-figures skill (sjd_style); this module only fixes
the page width, the body size and where the files go.

    from si_style import sjd, style, save, WIDTH, SMALL
    with style():
        fig, axes = sjd.panels(2, 1, width=WIDTH)
        ...
        save(fig, "figS2_avoidance")      # png, pdf and eps
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
sys.path.insert(0, str(Path.home() / ".claude/skills/paper-figures/scripts"))
import sjd_style as sjd  # noqa: E402
from common import REVISION_PLOTS  # noqa: E402

WIDTH = 6.0          # inches: the SI text block (8.5 in page, 1.25 in margins)
BODY = 9.0           # pt, ticks and axis labels
SMALL = 8.0          # pt, the floor for any annotation or direct label

# entity colours shared with the main-text figures (Fig. 3, Fig. 4)
MODEL, HINDSIGHT = "#d1495b", "#1f4e79"
ORIGINAL = "#2b2b2b"   # the "Original" bar in Supplementary Fig. 6 (black, as hand-edited)


def style():
    return sjd.style(BODY)


def save(fig, name: str, *, out: Path = REVISION_PLOTS, dpi: int = 300) -> Path:
    """Write name.png (for the SI document), name.pdf and name.eps (editable
    text, for Illustrator)."""
    out.mkdir(parents=True, exist_ok=True)
    for msg in sjd.check(fig, expect_units=False):
        print(f"check [{name}]:", msg)
    kw = dict(bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out / f"{name}.png", dpi=dpi, **kw)
    fig.savefig(out / f"{name}.pdf", **kw)
    fig.savefig(out / f"{name}.eps", **kw)
    from PIL import Image
    w, h = Image.open(out / f"{name}.png").size
    print(f"wrote {out / name}.png: {w / dpi:.2f} x {h / dpi:.2f} in"
          f" (prints at {WIDTH / (w / dpi):.0%} of drawn size)")
    return out / f"{name}.png"
