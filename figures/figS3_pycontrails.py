#!/usr/bin/env python3
"""Supplementary Figure S3 — independent cross-model validation.

Two claims, two panels. (a) Discrimination: the share of flights that
form a persistent contrail in the independent simulation, by quintile
of our schedule-only prediction — rises monotonically from the bottom
to the top quintile. (b) Ranking among formers: independently simulated
per-km forcing versus our prediction for the flights that DO form
contrails, with the training labels' own correlation quoted as the
ceiling. Zero-EF flights (the 78% majority) appear only as panel (a)'s
denominators, not as a smear of points.
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "font.size": 9,
})

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "experiments/validation/crossval_results.parquet"
OUT = Path(
    "/Users/stevedavis/Library/CloudStorage/Dropbox/"
    "Papers/In Review/Contrails/WS Corp contrails (w Silas)/Plots"
)

# --gaia2025: the revision's version. The independent simulation is the
# "gaia" run of the same flights (vpm_sensitivity.py: vPM activation,
# Unterstrasser ice survival and the latitude-corrected humidity scaling,
# matching the GAIA 2019-25 labels; only the aircraft-performance model
# and engine assignments differ); predictions come from the pooled 2019-25
# model and labels from the GAIA 2019-25 corpus. Written to Plots/revision.
REVISION = "--gaia2025" in sys.argv
CACHE = REPO / "experiments/outputs/figS3_validation_gaia.parquet"
if REVISION:
    sys.path.insert(0, str(REPO / "experiments"))
    from common import REVISION_PLOTS
    OUT = REVISION_PLOTS
if REVISION and CACHE.exists() and "--rebuild" not in sys.argv:
    df = pd.read_parquet(CACHE)   # python figures/figS3_pycontrails.py --gaia2025 --rebuild
elif REVISION:
    import joblib
    from common import CORPUS, MODEL_FEATS, OUT as EXP_OUT
    v = pd.read_parquet(REPO / "experiments/validation/vpm_results_gaia.parquet")
    df = (v[(v["experiment"] == "actual") & (v["config"] == "gaia") & v["ok"]]
          [["flight_id", "date", "aircraft", "dist_km", "ef_J"]]
          .rename(columns={"ef_J": "py_ef_J"}))
    b = joblib.load(EXP_OUT / "gaia2025_pooled.joblib")
    c = pd.read_parquet(CORPUS / "2021.parquet",
                        columns=["flight_id", "contrail_CO2_km"] + MODEL_FEATS)
    c = c[c["flight_id"].isin(df["flight_id"])].copy()
    c["aircraft_type_icao"] = pd.Categorical(c["aircraft_type_icao"],
                                             categories=b["categories"])
    c["pred_log"] = b["model"].predict(c[MODEL_FEATS])
    df = df.merge(c[["flight_id", "pred_log", "contrail_CO2_km"]]
                  .rename(columns={"contrail_CO2_km": "label_kg_km"}),
                  on="flight_id")
    print(f"{len(df)} validation flights matched to the new labels")
    df.to_parquet(REPO / "experiments/outputs/figS3_validation_gaia.parquet")
else:
    df = pd.read_parquet(RES)
df["py_ef_per_m"] = df["py_ef_J"] / (df["dist_km"] * 1e3)
df["formed"] = df["py_ef_J"] != 0
nz = df[df["formed"]]
r_nz = spearmanr(nz["pred_log"], nz["py_ef_per_m"])
r_label_nz = spearmanr(nz["label_kg_km"], nz["py_ef_per_m"])

# ── outcome table (a) ──
# Literal quintiles of the independent forcing are undefined (most flights
# tie at exactly zero), so the outcome axis uses five ordered groups that
# respect the tie structure: net-cooling formers, no contrail, and
# net-warming formers split into terciles.
df["quintile"] = pd.qcut(df["pred_log"], 5, labels=False)
warm_vals = df.loc[df["py_ef_J"] > 0, "py_ef_per_m"]
t1, t2 = warm_vals.quantile([1 / 3, 2 / 3])


def outcome(r):
    if r["py_ef_J"] < 0:
        return 0
    if r["py_ef_J"] == 0:
        return 1
    if r["py_ef_per_m"] <= t1:
        return 2
    if r["py_ef_per_m"] <= t2:
        return 3
    return 4


df["outcome"] = df.apply(outcome, axis=1)
ROWS = ["Net-cooling", "No persistent\ncontrail", "Net-warming,\nlow tercile",
        "Net-warming,\nmid tercile", "Net-warming,\ntop tercile"]
counts = np.zeros((5, 5), int)
for (q, o), n_ in df.groupby(["quintile", "outcome"]).size().items():
    counts[o, q] = n_
share = counts / counts.sum(axis=0, keepdims=True)   # column-normalized

# ── forming flights (b), in GJ per km ──
J_PER_UNIT = 82.5e-15 * 365 * 24 * 3600 * 5.101e14   # label-construction constant
nz = nz.copy()
nz["py_gj_km"] = (nz["py_ef_J"] / nz["dist_km"]) / 1e9
pred_unit = np.where(nz["pred_log"] >= 0, np.exp(nz["pred_log"]), -np.exp(-nz["pred_log"]))
nz["pred_gj_km"] = pred_unit * J_PER_UNIT / 1e9

sys.path.insert(0, str(REPO / "figures"))
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
from si_style import SMALL, WIDTH, save, sjd, style  # noqa: E402

with style():
    import matplotlib.pyplot as plt
    W, H = WIDTH, 6.3
    L, PW = 1.2, 4.75
    fig = plt.figure(figsize=(W, H))
    ax_a = fig.add_axes((L / W, (H - 0.3 - 1.85) / H, PW / W, 1.85 / H))
    ax_b = fig.add_axes((L / W, 0.8 / H, PW / W, 2.6 / H))
    axes = np.array([[ax_a, ax_b]])
    ax = axes[0, 0]
    # formers on a crimson ramp; the dominant no-contrail row in gray
    cmap_f = LinearSegmentedColormap.from_list("share", ["#ffffff", "#c2185b"])
    cmap_n = LinearSegmentedColormap.from_list("none", ["#ffffff", "#8a8a96"])
    for o in range(5):
        for q in range(5):
            v = share[o, q]
            cm, vmax = (cmap_n, 1.0) if o == 1 else (cmap_f, 0.4)
            f = min(v / vmax, 1.0) * 0.75
            ax.add_patch(mpatches.Rectangle((q - 0.5, o - 0.5), 1, 1,
                         facecolor=cm(f), edgecolor="black", lw=0.5))
            txt = f"{100 * v:.0f}%\n({counts[o, q]})" if counts[o, q] else "none"
            ax.text(q, o, txt, ha="center", va="center", fontsize=SMALL,
                    linespacing=1.0, color="#111111")
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-0.5, 4.5)
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"Q{i}" for i in range(1, 6)])
    ax.set_yticks(range(5))
    ax.set_yticklabels(ROWS)
    ax.tick_params(length=0)
    ax.set_xlabel("Predicted forcing (quintile)")
    ax.set_title("Outcome by predicted quintile")
    ax.annotate("", xy=(0.86, -0.12), xytext=(0.72, -0.12), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color="black",
                                mutation_scale=8), annotation_clip=False)
    ax.text(0.875, -0.12, "Higher", transform=ax.transAxes, ha="left",
            va="center", fontsize=SMALL)
    ax.text(-0.03, -0.06, f"n = {len(df)}", transform=ax.transAxes, ha="right",
            va="top", fontsize=SMALL)
    # letter outside the matrix, as on Fig. 1c
    ax.text(-0.05, 1.02, "a", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=1.27 * sjd.mpl.rcParams["font.size"], fontweight="bold",
            gid="panel-letter")

    ax = axes[0, 1]
    season = pd.to_datetime(nz["date"]).dt.month.map({1: "Jan", 4: "Apr", 7: "Jul", 10: "Oct"})
    colors = {"Jan": "#3288bd", "Apr": "#66c2a5", "Jul": "#fdae61", "Oct": "#d53e4f"}
    for s_, g in nz.groupby(season):
        ax.scatter(g["pred_gj_km"], g["py_gj_km"], s=18, color=colors[s_],
                   edgecolor="black", linewidth=0.3, zorder=3)
    lim = 1000
    ax.plot([-lim, lim], [-lim, lim], color="black", lw=0.8, zorder=2)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ticks = [-1000, -10, 0, 10, 1000]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    fmt = sjd.mpl.ticker.FuncFormatter(lambda v, _: "0" if v == 0 else
                                       ("−" if v < 0 else "") + f"10$^{{{int(np.log10(abs(v)))}}}$")
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.axhline(0, color="#999999", lw=0.5, zorder=1)
    ax.axvline(0, color="#999999", lw=0.5, zorder=1)
    fig.canvas.draw()
    p0, p1 = ax.transData.transform([(1, 1), (1000, 1000)])
    ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    ax.text(150, 90, "1:1", rotation=ang, ha="center", va="top", fontsize=SMALL)
    ax.set_xlabel("Predicted forcing (GJ per km)")
    ax.set_ylabel("Re-simulated forcing (GJ per km)")
    ax.set_title("Forcing among contrail formers")
    for i, m in enumerate(["Jan", "Apr", "Jul", "Oct"]):
        ax.text(0.47, 0.30 - 0.065 * i, m, transform=ax.transAxes, ha="center",
                va="top", color=colors[m], fontweight="bold", fontsize=SMALL + 0.5)
    for x, y, t in [(0.04, 0.70, "Cooling predicted,\nwarming re-simulated"),
                    (0.04, 0.25, "Cooling predicted,\ncooling re-simulated"),
                    (0.96, 0.75, "Warming predicted,\nwarming re-simulated"),
                    (0.96, 0.25, "Warming predicted,\ncooling re-simulated")]:
        ax.text(x, y, t, transform=ax.transAxes, rotation=90, ha="center",
                va="center", fontsize=SMALL, color="#666666", linespacing=1.0)
    ax.text(0.5, -0.17, f"Spearman ρ = {r_nz.statistic:+.2f} (n = {len(nz)}); "
            f"training labels reach ρ = {r_label_nz.statistic:+.2f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=SMALL)
    sjd.letter(ax, "b", "top left")
    save(fig, "figS3_pycontrails", out=OUT)
print("Q5 top-tercile share:", f"{100*share[4,4]:.0f}%", "| Q1:", f"{100*share[4,0]:.0f}%")
