"""
SI figure: how much the labels depend on the weather input.

CoCiP (pycontrails, label settings) re-run on identical schedule-based
trajectories (24k flights, 12 days of 2025) under alternative weather
inputs; data from experiments/validation/met_uncertainty.py (report step).

(a) Rank agreement of per-km forcing with the ERA5 reference
(b) Share of each input's forcing captured by the worst 10% chosen in
    hindsight: on that input itself, and transferred from ERA5
(c) Share captured by the scheduling model's predicted worst 10%, under
    each input and under ERA5 for the same flights

Run:  python figures/figS7_weather_inputs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
sys.path.insert(0, str(Path.home() / ".claude/skills/paper-figures/scripts"))
import sjd_style as sjd  # noqa: E402
from common import OUT as EXP_OUT, REVISION_PLOTS  # noqa: E402

MODEL, HINDSIGHT, REF = "#d1495b", "#1f4e79", "#999999"
# rows, top to bottom: (label, configs)
ROWS = [
    ("ERA5, histogram-\nmatched humidity", ["hres_hist"]),
    ("ERA5, uncorrected\nhumidity", ["hres_none"]),
    ("ERA5 ensemble\n(10 members)", [f"ens{m}" for m in range(10)]),
    ("GFS, ERA5-calibrated\nhumidity correction", ["gfs_gaia"]),
    ("GFS, uncorrected\nhumidity", ["gfs_none"]),
]


def main():
    t = pd.read_csv(EXP_OUT / "met_uncertainty.csv").set_index("weather")
    y = np.arange(len(ROWS))[::-1]

    with sjd.style():
        fig, axes = sjd.panels(1, 3, left=1.25, wgap=0.12)
        a, b, c = axes[0]

        def rows(ax, col, **kw):
            for yi, (_, cfgs) in zip(y, ROWS):
                v = t.loc[cfgs, col].to_numpy()
                ax.scatter(v, np.full(len(v), yi), zorder=3, **kw)

        # (a) rank agreement
        rows(a, "spearman_era5", s=16, color=HINDSIGHT, edgecolor="black", linewidth=0.3)
        a.set_xlim(0, 1)
        a.set_xlabel("Rank correlation with ERA5 (Spearman)")
        a.set_title("Agreement with ERA5")

        # (b) hindsight, own versus transferred from ERA5
        rows(b, "hindsight_own_pct", s=16, facecolor="white", edgecolor=HINDSIGHT, linewidth=0.8)
        rows(b, "era5_hindsight_capture_pct", s=16, color=HINDSIGHT, edgecolor="black", linewidth=0.3)
        b.set_xlim(80, 150)
        b.set_xlabel("Forcing captured by worst 10% (%)")
        b.set_title("Hindsight")
        b.text(t.loc["gfs_none", "hindsight_own_pct"], y[-1] + 0.3, "Own input",
               color=HINDSIGHT, va="bottom", ha="center", fontsize=6)
        b.text(t.loc["gfs_none", "era5_hindsight_capture_pct"] - 2, y[-1],
               "Ranked on ERA5", color=HINDSIGHT, va="center", ha="right", fontsize=6)

        # (c) scheduling model under each input versus under ERA5, same flights
        rows(c, "model_on_era5_same_flights_pct", s=34, marker="|", color=REF, linewidth=1.2)
        rows(c, "model_worst10_capture_pct", s=16, color=MODEL, edgecolor="black", linewidth=0.3)
        c.set_xlim(20, 60)
        c.set_xlabel("Forcing captured by worst 10% (%)")
        c.set_title("Scheduling model")
        c.text(t.loc["gfs_none", "model_worst10_capture_pct"] + 2, y[-1],
               "This input", color=MODEL, va="center", fontsize=6)
        c.text(t.loc["gfs_none", "model_on_era5_same_flights_pct"] - 2, y[-1],
               "ERA5", color="#666666", va="center", ha="right", fontsize=6)

        for ax, l in zip(axes[0], "abc"):
            ax.set_ylim(-0.6, len(ROWS) - 0.4)
            ax.set_yticks(y)
            ax.set_yticklabels([r[0] for r in ROWS] if ax is a else [])
            if ax is not a:
                ax.tick_params(axis="y", length=0)
            sjd.letter(ax, l, "top left" if ax is not b else "top right")

        print(sjd.check(fig, expect_units=False))
        REVISION_PLOTS.mkdir(parents=True, exist_ok=True)
        fig.savefig(REVISION_PLOTS / "figS7_weather_inputs.png", dpi=300)
        fig.savefig(REVISION_PLOTS / "figS7_weather_inputs.pdf")
        print(REVISION_PLOTS / "figS7_weather_inputs.png")


if __name__ == "__main__":
    main()
