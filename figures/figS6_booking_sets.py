"""
SI figure: the booking situation. How well each schedule-only ranker
does when a traveller chooses among the itineraries actually offered for
a route and day (or week) in 2025, judged out of time (model and
climatologies fitted on 2019-23). Data from experiments/booking_eval.py.

(a) Cumulative share of 2025 net forcing, worst-predicted first, for
    every ranker (the Fig. 3a comparison, out of time, with the
    Travel-Impact-Model-style climatology added)
(b) Share of the same-day (and same-week) reduction available with
    perfect foresight that each ranker's pick captures
(c) The same by number of itineraries in the day's choice set
(d) The same by route length

Run:  python figures/figS6_booking_sets.py [--suffix _s1500000_debug]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
sys.path.insert(0, str(Path.home() / ".claude/skills/paper-figures/scripts"))
import sjd_style as sjd  # noqa: E402
from common import OUT as EXP_OUT, REVISION_PLOTS  # noqa: E402

NAMES = {"perfect": "Hindsight", "model": "Scheduling model",
         "tim": "TIM-style climatology", "route": "Route climatology",
         "clim": "Latitude-time climatology", "insolation": "Insolation only"}
SHORT = {"model": "Model", "tim": "TIM-style", "clim": "Latitude-time",
         "route": "Route", "insolation": "Insolation"}
COLORS = {"perfect": "#1f4e79", "model": "#d1495b", "tim": "#f08a3c",
          "route": "#3a9e83", "clim": "#e3b505", "insolation": "#8fc08f"}
PALE = {"model": "#eeb4bc", "tim": "#f8c9a5", "clim": "#f1dc8f",
        "route": "#a6d6c8", "insolation": "#cfe5cf"}
ORDER = ["model", "tim", "clim", "route", "insolation"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    sets = pd.read_csv(EXP_OUT / f"booking_sets_2025{a.suffix}.csv")
    by = pd.read_csv(EXP_OUT / f"booking_sets_by_size_2025{a.suffix}.csv")
    curves = pd.read_csv(EXP_OUT / f"booking_curves_ood{a.suffix}.csv")
    sys.path.insert(0, str(HERE))
    from si_style import SMALL, WIDTH, save, style
    thin = dict(arrowstyle="-", lw=0.4, shrinkA=0.5, shrinkB=1.5)

    with style():
        fig, axes = sjd.panels(2, 2, width=WIDTH, wgap=0.32, hgap=0.42,
                               left=0.55, right=0.05, top=0.3, bottom=0.55)
        # (a) cumulative curves, out of time
        ax = axes[0, 0]
        x = curves["share_of_flights_pct"].to_numpy()
        ax.plot([0, 100], [0, 100], color="#888888", lw=0.8, ls=(0, (4, 3)))
        for key in ["insolation"] + ORDER[::-1][1:] + ["perfect"]:
            ax.plot(x, curves[key], color=COLORS[key], lw=1.6)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 125)
        ax.set_xticks(range(0, 101, 20))
        ax.set_yticks(range(0, 121, 20))
        ax.set_xlabel("Share of 2025 flights (%)")
        ax.set_ylabel("Cumulative contrail forcing (%)")
        ax.set_title("Ranking skill out of time")
        at10 = {k: float(np.interp(10, x, curves[k])) for k in ["perfect"] + ORDER}
        ax.axvline(10, color="#cccccc", lw=0.6, ls=(0, (2, 2)), zorder=0)
        for k in ORDER:
            ax.plot(10, at10[k], "o", ms=3.5, mfc="white", mec="black", mew=0.6, zorder=5)
        # names stacked below the diagonal, leaders to the worst-10% points
        ys = {"model": 52, "route": 43, "tim": 34, "clim": 25, "insolation": 16}
        for k, yl in ys.items():
            ax.annotate(f"{NAMES[k]} ({at10[k]:.0f}%)", xy=(10, at10[k]), xytext=(97, yl),
                        ha="right", va="center", fontsize=SMALL, fontweight="bold",
                        color=COLORS[k] if k != "clim" else "#b08800",
                        arrowprops=dict(color=COLORS[k] if k != "clim" else "#b08800",
                                        relpos=(0, 0.5), **thin))
        ax.text(50, 117, f"Hindsight ({at10['perfect']:.0f}%)", ha="center",
                va="bottom", fontsize=SMALL, fontweight="bold", color=COLORS["perfect"])
        ax.text(80, 76, "Random order", rotation=0, ha="center", va="bottom",
                fontsize=SMALL, color="#666666")
        sjd.letter(ax, "a", "bottom right")

        # (b) share of available reduction captured, day vs week (horizontal)
        ax = axes[0, 1]
        sub = {key: sets[sets.key == key].set_index("ranker") for key in ("day", "week")}
        h = 0.3
        for i, r in enumerate(ORDER):
            y0 = len(ORDER) - 1 - i
            vd = sub["day"].loc[r, "reduction_vs_mean_pct"]
            vw = sub["week"].loc[r, "reduction_vs_mean_pct"]
            ax.barh(y0 + 0.05, vd, height=h, color=COLORS[r], edgecolor="black", lw=0.4)
            ax.barh(y0 - h + 0.05, vw, height=h, color=PALE[r], edgecolor="black", lw=0.4)
            ax.text(vd - 1.2, y0 + 0.05, f"{vd:.0f}", va="center", ha="right",
                    fontsize=SMALL, color="white", fontweight="bold")
            ax.text(vw - 1.2, y0 - h + 0.05, f"{vw:.0f}", va="center", ha="right",
                    fontsize=SMALL, fontweight="bold")
            ax.text(0.8, y0 + h + 0.03, NAMES[r], va="bottom", ha="left", fontsize=SMALL,
                    fontweight="bold", color=COLORS[r] if r != "clim" else "#b08800")
        top = len(ORDER) - 1
        vd = sub["day"].loc["model", "reduction_vs_mean_pct"]
        vw = sub["week"].loc["model", "reduction_vs_mean_pct"]
        ax.annotate("Same day", xy=(vd, top + 0.05), xytext=(66, top + 0.3),
                    ha="left", va="center", fontsize=SMALL + 1,
                    arrowprops=dict(color="black", relpos=(0, 0.5), **thin))
        ax.annotate("Same week", xy=(vw, top - h + 0.05), xytext=(66, top - 0.45),
                    ha="left", va="center", fontsize=SMALL + 1,
                    arrowprops=dict(color="black", relpos=(0, 0.5), **thin))
        ax.set_ylim(-0.65, len(ORDER) - 0.05)
        ax.set_yticks([])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Available reduction captured (%)")
        ax.set_title("Choosing among flights on offer")
        sjd.letter(ax, "b", "bottom right")

        # (c) by set size, (d) by haul (same day), direct labels at the right
        for ax, dim, title, xlabel, letter in [
                (axes[1, 0], "size", "By number of itineraries that day", "Itineraries in the choice set", "c"),
                (axes[1, 1], "haul", "By route length", "Great-circle distance", "d")]:
            sub = by[(by.key == "day") & (by.dim == dim)]
            levels = list(dict.fromkeys(sub["level"]))
            lines = {}
            for r in ORDER:
                s_ = sub[sub.ranker == r].set_index("level").reindex(levels)
                ln, = ax.plot(range(len(levels)), s_["reduction_vs_mean_pct"],
                              color=COLORS[r], lw=1.6, marker="o", ms=3.5,
                              mec="black", mew=0.3, label=SHORT[r])
                lines[ln] = SHORT[r]
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels([l.replace(" km", "").replace("1500", "1,500").replace("4000", "4,000")
                                .replace("-", "–\n" if dim == "haul" else "–") for l in levels])
            ax.set_ylim(0, 80)
            ax.set_xlabel(xlabel + (" (km)" if dim == "haul" else ""))
            ax.set_ylabel("Available reduction captured (%)")
            ax.set_title(title)
            ax.set_xlim(-0.4, len(levels) - 0.6)
            sjd.label_lines(ax, lines, bold=True)
            for t in ax.texts:
                if t.get_color() == COLORS["clim"]:
                    t.set_color("#b08800")
            sjd.letter(ax, letter, "bottom right" if dim == "size" else "bottom left")
        save(fig, f"figS6_booking_sets{a.suffix}")


if __name__ == "__main__":
    main()
