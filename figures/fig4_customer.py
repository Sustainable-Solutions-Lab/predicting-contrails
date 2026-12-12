"""
Fig 4 — Apply the canonical model to two corporate flight logs, with
realistic alternative-flight replacement.

For each customer's predicted top-K% flights, instead of pretending the
flight didn't happen (the prior version's upper-bound assumption), we
identify the best below-threshold same-route alternative in the 2021
corpus within the rebooking window — lowest PREDICTED forcing for the
model actor, lowest ACTUAL for the perfect-foresight actor (who also
declines swaps that would not help) — and substitute its ACTUAL
contrail forcing into the customer total. The reduction is then the customer's real footprint
under a realistic shift-rather-than-skip rule.

Both the model and oracle bars use the same replacement procedure;
the only difference is which K% they identify (model uses predicted
forcing; oracle uses true forcing).

Layout (merged Figs 4+5): one panel per customer. Leftmost bar is the
customer's original contrail forcing (100%); then, for each avoidance
threshold (worst 1/5/10/20% of flights by predicted or true forcing),
bars show the post-avoidance total under rebooking windows of +/-2, 4,
8 and 16 h (light -> dark). Each bar stacks the forcing of untouched
flights (solid) and of the replacement flights actually flown (hatched
top). A flagged flight with no acceptable same-route alternative inside
the window keeps its original forcing. Because the nearest acceptable
alternative minimizes |dt|, one nearest-lookup per flight answers every
window: replaced iff nearest |dt| <= W.

Reads from the 2021-wide predictions cache built by demand_shift.py
(experiments/outputs/_2021_predictions.parquet). Run that script first
if the cache is missing.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import joblib
import matplotlib.pyplot as plt

# TrueType (Type 42) fonts in EPS/PDF — Illustrator hangs/garbles on
# matplotlib's default Type 3 glyph programs
plt.rcParams.update({"ps.fonttype": 42, "pdf.fonttype": 42})
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from common import (  # noqa: E402
    CORPUS, DROPBOX_PLOTS, MODEL_FEATS, REVISION_PLOTS, OUT as EXP_OUT,
)

# --gaia2025: 2021 flights from the GAIA 2019-25 corpus (vPM-enabled
# labels) scored by the pooled 2019-25 model; each company flight's
# forcing is its new label. Written to Plots/revision.
REVISION = "--gaia2025" in sys.argv
# --loyo2021: score 2021 with the model trained on the other six years
# (gaia2025_retrain.py loyo), so no company flight was seen in training.
# This is the revision's Fig. 4; the pooled-model version gets a suffix.
LOYO = "--loyo2021" in sys.argv
assert not LOYO or REVISION, "--loyo2021 needs --gaia2025"
SUFFIX = "" if (LOYO or not REVISION) else "_pooledmodel"
N_BOOT = 300          # bootstrap resamples of each company's flights

CUST_DIR = Path(
    "/Users/stevedavis/Library/CloudStorage/Dropbox/"
    "Papers/In Review/Contrails/WS Corp contrails (w Silas)/Results"
)

OUT = REVISION_PLOTS if REVISION else DROPBOX_PLOTS

PRED_CACHE = EXP_OUT / ("_2021_predictions_gaia2025_loyo.parquet" if LOYO
                        else "_2021_predictions_gaia2025.parquet" if REVISION
                        else "_2021_predictions.parquet")
MODEL_PATH = EXP_OUT / ("gaia2025_loyo_2021.joblib" if LOYO
                        else "gaia2025_pooled.joblib" if REVISION
                        else "final_model.joblib")


def build_gaia2025_predictions() -> pd.DataFrame:
    """2021 corpus flights with the pooled model's predictions."""
    from gaia2025_retrain import load
    bundle = joblib.load(MODEL_PATH)
    cols = ["flight_id", "origin_airport", "destination_airport",
            "first_waypoint_time"]
    d = load(2021, bundle["categories"])
    extra = pd.read_parquet(CORPUS / "2021.parquet", columns=cols)
    d = pd.concat([extra, d], axis=1)
    d = d.loc[:, ~d.columns.duplicated()]        # load() now also reads the time
    d["first_waypoint_time"] = (pd.to_datetime(d["first_waypoint_time"], utc=True)
                                .dt.tz_localize(None))
    d["pred_log"] = bundle["model"].predict(d[MODEL_FEATS])
    out = d[cols + ["pred_log", "contrail_CO2_km", "total_flight_distance_km"]]
    out.to_parquet(PRED_CACHE)
    return out

# Threshold for "acceptable alternative": below the global predicted-forcing
# 90th percentile (= our top-10% rule).
THRESHOLD_QUANTILE = 0.90

THRESHOLDS_PCT = [1, 5, 10, 20]
WINDOWS_H = [2, 4, 8, 16]          # rebooking windows (+/- hours)


@dataclass
class Customer:
    name: str
    label: str
    loader: Callable[[], pd.DataFrame]


def load_cust1() -> pd.DataFrame:
    df = pd.read_csv(CUST_DIR / "Results_Cust1.csv")
    df = df[[
        "flight_id",
        "CO2 equivalence [tons] - entire flight and contrails only",
    ]].rename(columns={
        "CO2 equivalence [tons] - entire flight and contrails only": "co2_eq_tons",
    })
    return (df.dropna(subset=["flight_id"])
              .drop_duplicates("flight_id").reset_index(drop=True))


def load_cust2() -> pd.DataFrame:
    df = pd.read_excel(
        CUST_DIR / "Results_Cust2.xlsx",
        sheet_name="Contrail-resolving",
        engine="openpyxl",
        header=0,
    )
    df = df[["flight_id", "CO2 equivalence [tons total, Contrails only]"]].rename(
        columns={"CO2 equivalence [tons total, Contrails only]": "co2_eq_tons"},
    )
    return (df.dropna(subset=["flight_id"])
              .drop_duplicates("flight_id").reset_index(drop=True))


CUSTOMERS = [
    Customer("cust1", "Company 1", load_cust1),
    Customer("cust2", "Company 2", load_cust2),
]


# ──────────────────────────────────────────────────────────────────────────
# Replacement procedure
# ──────────────────────────────────────────────────────────────────────────

def find_candidates(flight_row, db_acc_by_route: dict[tuple, pd.DataFrame]):
    """All acceptable same-route alternatives for one flight: arrays of
    (|time delta| hours, actual forcing in tons, predicted signed-log
    per-km forcing). Empty arrays if the route has no acceptable
    alternatives."""
    key = (flight_row.origin_airport, flight_row.destination_airport)
    cands = db_acc_by_route.get(key)
    if cands is None or len(cands) == 0:
        z = np.empty(0)
        return z, z, z
    delta_h = np.abs(
        (cands["first_waypoint_time"] - flight_row.first_waypoint_time)
        .dt.total_seconds().to_numpy() / 3600.0)
    actual_tons = (cands["contrail_CO2_km"]
                   * cands["total_flight_distance_km"]).to_numpy() / 1000.0
    return delta_h, actual_tons, cands["pred_log"].to_numpy()


def window_grid(merged: pd.DataFrame, db_acc_by_route: dict) -> pd.DataFrame:
    """Post-avoidance totals for every (ranker, threshold, window).

    Replacement choice models a rational actor, not nearest-in-time:
      model  — swap to the alternative with the LOWEST PREDICTED forcing
               within the window (same route -> same distance, so the
               per-km prediction ranks totals exactly); realized forcing
               of that choice counts, so honest backfires remain
               possible when the prediction is wrong.
      oracle — swap to the LOWEST ACTUAL forcing alternative within the
               window, and only if it beats the flagged flight; the
               perfect-foresight bars therefore can never exceed 100%.
    """
    n = len(merged)
    total = merged["co2_eq_tons"].sum()
    rows = []
    for ranker, keycol in [("model", "pred_log"), ("oracle", "actual_per_km")]:
        ordered = merged.sort_values(keycol, ascending=False).reset_index(drop=True)
        n_max = max(1, int(round(n * max(THRESHOLDS_PCT) / 100)))
        top = ordered.head(n_max)
        cands = [find_candidates(r, db_acc_by_route) for r in top.itertuples()]
        orig_tons = top["co2_eq_tons"].to_numpy()

        # replacement_tons[i, wi]: NaN = keep original. Last column is
        # the ANY-TIME potential (dash marker): rebook the same route on
        # an AVERAGE acceptable day. (Picking the single best flight of
        # the whole year would be degenerate — it cherry-picks extreme
        # cooling days and can push totals negative.)
        all_windows = WINDOWS_H + [np.inf]
        repl_tbl = np.full((len(top), len(all_windows)), np.nan)
        for i, (dh, actual, pred) in enumerate(cands):
            if len(dh) == 0:
                continue
            for wi, w in enumerate(WINDOWS_H):
                m = dh <= w
                if not m.any():
                    continue
                if ranker == "model":
                    repl_tbl[i, wi] = actual[m][np.argmin(pred[m])]
                else:
                    best = actual[m].min()
                    if best < orig_tons[i]:
                        repl_tbl[i, wi] = best
            mean_alt = actual.mean()
            if ranker == "model" or mean_alt < orig_tons[i]:
                repl_tbl[i, -1] = mean_alt

        for k in THRESHOLDS_PCT:
            n_flag = max(1, int(round(n * k / 100)))
            ot = orig_tons[:n_flag]
            kept_total = total - ot.sum()
            for wi, w in enumerate(all_windows):
                rt = repl_tbl[:n_flag, wi]
                repl = ~np.isnan(rt)
                repl_tons = rt[repl].sum()
                base_tons = kept_total + ot[~repl].sum()
                rows.append(dict(
                    ranker=ranker, threshold_pct=k, window_h=w,
                    n_flagged=n_flag, n_replaced=int(repl.sum()),
                    base_tons=base_tons, replacement_tons=repl_tons,
                    total_after=base_tons + repl_tons,
                    pct_remaining=100 * (base_tons + repl_tons) / total,
                ))
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────────

ORIG_COLOR = "#e8834f"
MODEL_SHADES = ["#f4b6bd", "#e98f9b", "#d1495b", "#9d3140"]   # ±2 → ±16 h
ORACLE_SHADES = ["#b9d0e4", "#83a9ca", "#3f6f9e", "#1f4e79"]


def bootstrap_grid(merged: pd.DataFrame, db_acc_by_route: dict,
                   n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """5th and 95th percentiles of pct_remaining over bootstrap resamples
    of the company's flights (with replacement), per ranker, threshold
    and window: the sampling uncertainty of a small flight log."""
    rng = np.random.default_rng(seed)
    reps = []
    for b in range(n_boot):
        samp = merged.sample(len(merged), replace=True, random_state=int(rng.integers(2**31)))
        g = window_grid(samp, db_acc_by_route)[["ranker", "threshold_pct", "window_h", "pct_remaining"]]
        g["boot"] = b
        reps.append(g)
    q = (pd.concat(reps).groupby(["ranker", "threshold_pct", "window_h"])["pct_remaining"]
         .quantile([0.05, 0.5, 0.95]).unstack())
    q.columns = ["pct_remaining_p05", "pct_remaining_p50", "pct_remaining_p95"]
    return q.reset_index()


def merged_panel(ax, grid: pd.DataFrame, total_tons: float, label: str):
    bar_w = 0.115
    group_centers = {k: 1.15 + i * 1.25 for i, k in enumerate(THRESHOLDS_PCT)}

    # Original forcing reference bar
    ax.bar([0], [100], width=0.42, color=ORIG_COLOR, zorder=3)
    ax.text(0, 101.5, "100%", ha="center", fontsize=8)
    ax.axhline(100, color="#999999", ls="--", lw=0.8, zorder=1)

    for k in THRESHOLDS_PCT:
        for ri, (ranker, shades) in enumerate(
                [("model", MODEL_SHADES), ("oracle", ORACLE_SHADES)]):
            cluster = group_centers[k] + (ri - 0.5) * 0.58
            # unlimited-window potential: short dash across the cluster
            ru = grid[(grid.ranker == ranker) & (grid.threshold_pct == k)
                      & (grid.window_h == np.inf)].iloc[0]
            ax.plot([cluster - 2.1 * bar_w, cluster + 2.1 * bar_w],
                    [ru.pct_remaining] * 2, color="#222222", lw=1.8,
                    zorder=6, solid_capstyle="butt")
            for wi, w in enumerate(WINDOWS_H):
                r = grid[(grid.ranker == ranker) & (grid.threshold_pct == k)
                         & (grid.window_h == w)].iloc[0]
                x = cluster + (wi - 1.5) * bar_w
                base_pct = 100 * r.base_tons / total_tons
                repl_pct = 100 * r.replacement_tons / total_tons
                ax.bar([x], [base_pct], width=bar_w, color=shades[wi], zorder=3)
                ax.bar([x], [repl_pct], width=bar_w, bottom=base_pct,
                       color=shades[wi], alpha=0.45, hatch="//////",
                       edgecolor="white", linewidth=0, zorder=3)
                if "pct_remaining_p05" in r and np.isfinite(r.pct_remaining_p05):
                    ax.plot([x, x], [r.pct_remaining_p05, r.pct_remaining_p95],
                            color="#222222", lw=0.8, zorder=7)
                    ytxt = r.pct_remaining_p95 + 1.2
                else:
                    ytxt = base_pct + max(repl_pct, 0) + 1.2
                ax.text(x, ytxt,
                        f"{r.pct_remaining:.0f}", ha="center", va="bottom",
                        fontsize=6.2, rotation=90, color="#444444")

    ax.set_xticks([0] + [group_centers[k] for k in THRESHOLDS_PCT])
    ax.set_xticklabels(["Original"] + [f"worst {k}%\navoided"
                                       for k in THRESHOLDS_PCT])
    ax.set_ylim(0, 125)
    ax.set_ylabel("Contrail-equivalent forcing (% of original)")
    ax.set_title(label, pad=8)
    ax.grid(alpha=0.25, axis="y")
    ax.set_axisbelow(True)


def add_legend(fig):
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=ORIG_COLOR, label="Original forcing"),
        Patch(facecolor=MODEL_SHADES[2], label="Model-flagged avoidance"),
        Patch(facecolor=ORACLE_SHADES[2], label="Perfect-foresight avoidance"),
        Patch(facecolor=MODEL_SHADES[1], alpha=0.45, hatch="//////",
              edgecolor="white", label="Forcing of replacement flights"),
    ] + [
        Patch(facecolor=MODEL_SHADES[i], label=f"±{w} h rebooking window")
        for i, w in enumerate(WINDOWS_H)
    ]
    from matplotlib.lines import Line2D
    handles.append(Line2D([0], [0], color="#222222", lw=1.8,
                          label="Any-time potential (avg. alternative)"))
    fig.legend(handles=handles, loc="upper center", frameon=False,
               fontsize=8.5, ncol=5, bbox_to_anchor=(0.5, 1.0))


# ──────────────────────────────────────────────────────────────────────────
# Contour figure: % reduction over the (threshold, window) plane
# ──────────────────────────────────────────────────────────────────────────

# Sampled uniformly in sqrt-space, 1-100%: the x-axis draws on a
# square-root scale (ticks at the perfect squares), and matching the
# sample spacing to the display coordinate keeps the smoothing uniform
CONTOUR_THRESHOLDS = np.unique(np.round(np.linspace(1.0, 10.0, 45) ** 2).astype(int))
CONTOUR_WINDOWS = np.unique(np.round(np.logspace(0, np.log10(48), 40), 2))

def reduction_surface(merged: pd.DataFrame, db_acc_by_route: dict,
                      ranker: str) -> np.ndarray:
    """R[k, w] = % reduction in total forcing avoiding the worst k% of
    flights (by predicted or actual forcing) with rebooking window ±w.

    Per flagged flight, candidates are sorted by |dt| once; prefix
    running-minima then give the rational choice at EVERY window:
      model  — actual forcing of the lowest-PREDICTED candidate so far
      oracle — lowest-ACTUAL candidate so far, declined if not better.
    """
    n = len(merged)
    total = merged["co2_eq_tons"].sum()
    keycol = "pred_log" if ranker == "model" else "actual_per_km"
    ordered = merged.sort_values(keycol, ascending=False).reset_index(drop=True)
    n_max = max(1, int(round(n * CONTOUR_THRESHOLDS.max() / 100)))
    top = ordered.head(n_max)

    savings = np.zeros((len(top), len(CONTOUR_WINDOWS)))
    for i, r in enumerate(top.itertuples()):
        dh, actual, pred = find_candidates(r, db_acc_by_route)
        if len(dh) == 0:
            continue
        o = np.argsort(dh)
        dhs, act, prd = dh[o], actual[o], pred[o]
        if ranker == "model":
            # actual forcing of the running lowest-predicted candidate
            idx = np.arange(len(prd))
            run_min = np.minimum.accumulate(prd)
            new_best = prd <= run_min          # True where a new minimum set
            arg_prefix = np.maximum.accumulate(np.where(new_best, idx, -1))
            chosen_act = act[arg_prefix]
        else:
            chosen_act = np.minimum.accumulate(act)
        j = np.searchsorted(dhs, CONTOUR_WINDOWS, side="right") - 1
        has = j >= 0
        sv = np.zeros(len(CONTOUR_WINDOWS))
        sv[has] = r.co2_eq_tons - chosen_act[j[has]]
        if ranker == "oracle":
            sv = np.maximum(sv, 0.0)           # oracle declines bad swaps
        savings[i] = sv

    cum = np.cumsum(savings, axis=0)
    R = np.zeros((len(CONTOUR_THRESHOLDS), len(CONTOUR_WINDOWS)))
    for ki, k in enumerate(CONTOUR_THRESHOLDS):
        n_flag = max(1, int(round(n * k / 100)))
        R[ki] = 100 * cum[min(n_flag, len(top)) - 1] / total
    return R


def global_surfaces(db: pd.DataFrame, threshold_log: float) -> dict:
    """Reduction surfaces over ALL flights in the 2021 corpus.

    Replacement is simplified for 22M-flight scale: an avoided flight is
    rebooked at its route's AVERAGE acceptable alternative, provided at
    least one acceptable alternative exists within the window (a single
    nearest-neighbor lookup answers every window). The oracle declines
    unhelpful swaps. Mildly conservative for the model vs. the
    best-in-window rule used for the customer panels.
    """
    g = db.dropna(subset=["first_waypoint_time", "contrail_CO2_km",
                          "total_flight_distance_km", "pred_log"]).copy()
    tons = (g["contrail_CO2_km"] * g["total_flight_distance_km"]).to_numpy() / 1e3
    t_h = g["first_waypoint_time"].astype("int64").to_numpy() / 3.6e12
    total = tons.sum()
    acc_mask = (g["pred_log"] < threshold_log).to_numpy()

    nearest_dt = np.full(len(g), np.inf)
    mean_acc = np.full(len(g), np.nan)
    codes, _ = pd.factorize(g["origin_airport"].astype(str) + ">"
                            + g["destination_airport"].astype(str), sort=False)
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    for grp in np.split(order, bounds):
        acc = grp[acc_mask[grp]]
        if len(acc) == 0:
            continue
        ta = np.sort(t_h[acc])
        mean_acc[grp] = tons[acc].mean()
        tm = t_h[grp]
        if len(ta) == 1:
            nearest_dt[grp] = np.abs(tm - ta[0])
        else:
            j = np.searchsorted(ta, tm).clip(1, len(ta) - 1)
            nearest_dt[grp] = np.minimum(np.abs(tm - ta[j - 1]),
                                         np.abs(tm - ta[j]))

    out = {}
    for ranker, key in [("model", g["pred_log"].to_numpy()),
                        ("oracle", g["contrail_CO2_km"].to_numpy())]:
        rk = np.argsort(key)[::-1]
        n_max = int(round(len(g) * CONTOUR_THRESHOLDS.max() / 100))
        sel = rk[:n_max]
        sv = tons[sel] - mean_acc[sel]
        if ranker == "oracle":
            sv = np.maximum(sv, 0.0)
        sv = np.where(np.isnan(mean_acc[sel]), 0.0, sv)
        dts = nearest_dt[sel]
        R = np.zeros((len(CONTOUR_THRESHOLDS), len(CONTOUR_WINDOWS)))
        for wi, w in enumerate(CONTOUR_WINDOWS):
            cum = np.cumsum(np.where(dts <= w, sv, 0.0))
            for ki, k in enumerate(CONTOUR_THRESHOLDS):
                n_flag = int(round(len(g) * k / 100))
                R[ki, wi] = 100 * cum[n_flag - 1] / total
        out[("All 2021 flights", ranker)] = R
    return out


# Diverging scale keyed to Fig. 3 (Steve, 2026-12-10): white at 0, RdBu
# blues ending in the Fig. 3 perfect-foresight blue (#1f4e79) for
# reductions, one 10-point bin in the Fig. 3 model red (#d1495b) for
# forcing increases (R < 0).
# NEG_COLORS run from the lowest bin up to 0.
NEG_FLOOR = -10
NEG_COLORS = ["#d1495b"]
UNDER_COLOR = "#9d3140"   # only if a surface ever falls below NEG_FLOOR
POS_RAMP = ["#f7f7f7", "#d1e5f0", "#92c5de", "#4393c3", "#1f4e79"]
OVER_COLOR = "#163a5a"


def contour_figure(surfaces: dict):
    """surfaces: {(cust_label, ranker): R}"""
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.ndimage import gaussian_filter
    # Diverging scale: white at 0, blues for reductions (deepest beyond net
    # zero), pale reds for INCREASES in forcing (backfiring swaps, R < 0),
    # so more and less warming are never the same colour (referee 2).
    cmap = LinearSegmentedColormap.from_list("reduction", POS_RAMP, N=256)

    # Display-only smoothing: the raw surfaces are step functions of
    # individual flights entering the flagged set / window, which reads
    # as plotting artifacts. Bars and CSV stay exact.
    surfaces = {k: gaussian_filter(R, sigma=1.4) for k, R in surfaces.items()}

    vmax = max(R.max() for R in surfaces.values())
    # Saturate above 110%: the smoothed max (~135%) lives in a sliver of one
    # panel, and letting it stretch the scale starves every panel of the
    # blues. Values beyond the top edge collapse into the "over" arrow.
    top = min(np.ceil(vmax / 10) * 10, 110)
    levels = np.arange(NEG_FLOOR, top + 1, 10)
    n_pos = int(top // 10)
    # Discrete bin colors: the warm NEG_COLORS below 0 (net INCREASE in
    # forcing from backfiring swaps), then the positive bins sampled across
    # the FULL ramp so the top bin (net cooling) is the deepest blue.
    from matplotlib.colors import ListedColormap, to_hex
    pos = [to_hex(c) for c in cmap(np.linspace(0, 1, n_pos))]
    bin_cmap = ListedColormap(NEG_COLORS + pos)
    bin_cmap.set_under(UNDER_COLOR)
    bin_cmap.set_over(OVER_COLOR)

    vmin = min(R.min() for R in surfaces.values())
    extend = {(False, False): "neither", (True, False): "min",
              (False, True): "max", (True, True): "both"}[
        (vmin < NEG_FLOOR, vmax > top)]

    row_labels = list(dict.fromkeys(k[0] for k in surfaces))
    fig, axes = plt.subplots(len(row_labels), 2,
                             figsize=(12.5, 4.4 * len(row_labels)),
                             sharex=True, sharey=True)
    K, W = np.meshgrid(CONTOUR_THRESHOLDS, CONTOUR_WINDOWS, indexing="ij")
    cust_labels = row_labels
    for row, cl in enumerate(cust_labels):
        for col, (ranker, rname) in enumerate(
                [("model", "Model"), ("oracle", "Perfect foresight")]):
            ax = axes[row, col]
            R = surfaces[(cl, ranker)]
            cf = ax.contourf(K, W, R, levels=levels, cmap=bin_cmap,
                             extend=extend)
            thin = [l for l in levels if not (R.max() > 100 and l == 100)]
            cl_lines = ax.contour(K, W, R, levels=thin, colors="black",
                                  linewidths=0.6, alpha=0.6)
            ax.clabel(cl_lines, fmt="%.0f%%", fontsize=7.5,
                      colors=["white" if l >= 70 else "black"
                              for l in cl_lines.levels])
            if R.max() > 100:
                # beyond this line replacements are net-COOLING: the
                # customer's residual contrail forcing goes negative
                l100 = ax.contour(K, W, R, levels=[100], colors="black",
                                  linewidths=1.8)
                ax.clabel(l100, fmt="net zero", fontsize=8, colors="black")
            ax.set_yscale("log")
            ax.set_yticks([1, 2, 4, 8, 16, 32, 48])
            ax.set_yticklabels(["1", "2", "4", "8", "16", "32", "48"])
            # sqrt scale: tick k^2 sits at position k, so ticks are the
            # perfect squares, evenly spaced along the axis
            ax.set_xscale("function", functions=(
                lambda x: np.sqrt(np.maximum(x, 0)), lambda x: x ** 2))
            sq = [1, 4, 9, 16, 25, 36, 49, 64, 81, 100]
            ax.set_xticks(sq)
            ax.set_xticklabels([str(v) for v in sq])
            ax.set_xlim(1, 100)
            ax.minorticks_off()
            ax.set_title(f"({chr(ord('a') + 2*row + col)}) {cl} — {rname}",
                         fontsize=11)
            if row == len(cust_labels) - 1:
                ax.set_xlabel("Worst flights avoided (%)")
            if col == 0:
                ax.set_ylabel("Rebooking window (±h)")
    cbar = fig.colorbar(cf, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("Reduction in contrail-equivalent forcing (%)")
    cbar.set_ticks([NEG_FLOOR] + list(np.arange(0, top + 1, 20)))

    for ext in ("png", "pdf", "eps"):
        fig.savefig(OUT / f"fig4{SUFFIX}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote fig4.{{png,pdf,eps}} (contours)")


def main():
    t0 = time.time()
    print(f"Loading model {MODEL_PATH.name} ...")
    bundle = joblib.load(MODEL_PATH)

    if REVISION and not PRED_CACHE.exists():
        build_gaia2025_predictions()
    if not PRED_CACHE.exists():
        raise SystemExit(
            f"Predictions cache {PRED_CACHE.name} not found — run "
            "demand_shift.py first to build it."
        )

    print(f"Loading 2021 predictions {PRED_CACHE.name} ...")
    db = pd.read_parquet(PRED_CACHE)
    threshold_log = db["pred_log"].quantile(THRESHOLD_QUANTILE)
    print(f"  {len(db):,} predictions; "
          f"top-{int((1-THRESHOLD_QUANTILE)*100)}% threshold pred_log = {threshold_log:.4f}")

    print("Building same-route acceptable-alternative index ...")
    db_acceptable = db[db["pred_log"] < threshold_log][[
        "origin_airport", "destination_airport", "first_waypoint_time",
        "contrail_CO2_km", "total_flight_distance_km", "pred_log",
    ]].copy()
    db_acc_by_route = {
        key: g.sort_values("first_waypoint_time")
        for key, g in db_acceptable.groupby(
            ["origin_airport", "destination_airport"]
        )
    }
    print(f"  {len(db_acceptable):,} acceptable alternatives across "
          f"{len(db_acc_by_route):,} routes")

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.0))
    grids = []
    surfaces = {}
    for ax, cust, letter in zip(axes, CUSTOMERS, "ab"):
        print(f"\n=== {cust.label} ===")
        cust_log = cust.loader()
        if REVISION:
            # the company's flights, with forcing from the new labels
            cust_log = cust_log[["flight_id"]].merge(
                db[["flight_id", "contrail_CO2_km",
                    "total_flight_distance_km"]], on="flight_id")
            cust_log["co2_eq_tons"] = (cust_log["contrail_CO2_km"]
                                       * cust_log["total_flight_distance_km"]
                                       / 1000.0)
            cust_log = cust_log[["flight_id", "co2_eq_tons"]]
        merged = cust_log.merge(
            db[["flight_id", "origin_airport", "destination_airport",
                "first_waypoint_time", "pred_log",
                "total_flight_distance_km"]],
            on="flight_id", how="inner",
        ).dropna(subset=["co2_eq_tons", "first_waypoint_time"])
        # actual per-km forcing: the oracle ranks on this so that both
        # columns define "worst" on the same per-km basis as the model
        merged["actual_per_km"] = (merged["co2_eq_tons"]
                                   / merged["total_flight_distance_km"])
        total = merged["co2_eq_tons"].sum()
        print(f"  {len(merged):,} flights matched, {total:.0f} tCO2e")

        grid = window_grid(merged, db_acc_by_route)
        if N_BOOT:
            grid = grid.merge(bootstrap_grid(merged, db_acc_by_route),
                              on=["ranker", "threshold_pct", "window_h"], how="left")
            print(f"  bootstrap ({N_BOOT} resamples): worst 10%, ±16 h, model: "
                  + ", ".join(f"{r.pct_remaining:.0f}% [{r.pct_remaining_p05:.0f}, {r.pct_remaining_p95:.0f}]"
                              for r in grid[(grid.ranker == "model") & (grid.threshold_pct == 10)
                                            & (grid.window_h == 16)].itertuples()))
        grid.insert(0, "customer", cust.name)
        grids.append(grid)
        for ranker in ("model", "oracle"):
            surfaces[(cust.label, ranker)] = reduction_surface(
                merged, db_acc_by_route, ranker)
        merged_panel(ax, grid, total,
                     f"({letter}) {cust.label} "
                     f"(n={len(merged)}, {total:.0f} tCO₂e)")

    add_legend(fig)
    pd.concat(grids, ignore_index=True).to_csv(
        OUT / f"figS2_avoidance_summary{SUFFIX}.csv", index=False)

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(OUT / f"figS2_avoidance{SUFFIX}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"figS2_avoidance{SUFFIX}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"figS2_avoidance{SUFFIX}.eps", bbox_inches="tight")
    plt.close(fig)
    print("Global reduction surfaces (all 2021 flights) ...")
    surfaces.update(global_surfaces(db, threshold_log))
    # All-flights panels lead the figure; customers follow
    row_order = ["All 2021 flights"] + [c.label for c in CUSTOMERS]
    surfaces = {(cl, rk): surfaces[(cl, rk)]
                for cl in row_order for rk in ("model", "oracle")}
    # the numbers behind the contours, for the text
    pd.DataFrame([dict(panel=cl, ranker=rk, threshold_pct=k, window_h=w,
                       reduction_pct=R[ki, wi])
                  for (cl, rk), R in surfaces.items()
                  for ki, k in enumerate(CONTOUR_THRESHOLDS)
                  for wi, w in enumerate(CONTOUR_WINDOWS)]
                 ).to_csv(OUT / f"fig4_surfaces{SUFFIX}.csv", index=False)
    contour_figure(surfaces)
    print(f"\nWrote fig4 (contours), figS2_avoidance (bars) + summary CSV "
          f"in {time.time()-t0:.0f}s")


def replot():
    """--replot: redraw Fig. 4 from the saved fig4_surfaces CSV (style
    changes only; no predictions, swaps or bootstrap are rerun)."""
    df = pd.read_csv(OUT / f"fig4_surfaces{SUFFIX}.csv")
    df["panel"] = df["panel"].str.replace("Customer", "Company")  # pre-2026-12-09 CSVs
    surfaces = {}
    for (cl, rk), g in df.groupby(["panel", "ranker"], sort=False):
        R = (g.pivot(index="threshold_pct", columns="window_h",
                     values="reduction_pct")
             .reindex(index=CONTOUR_THRESHOLDS, columns=CONTOUR_WINDOWS))
        assert not R.isna().any().any(), (cl, rk)
        surfaces[(cl, rk)] = R.to_numpy()
    contour_figure(surfaces)


def company_sizes() -> dict:
    """Flights matched to the 2021 corpus per company (as in main())."""
    db = pd.read_parquet(PRED_CACHE, columns=["flight_id", "first_waypoint_time",
                                              "contrail_CO2_km"])
    return {c.name: len(c.loader()[["flight_id"]].merge(db, on="flight_id")
                        .dropna(subset=["first_waypoint_time", "contrail_CO2_km"]))
            for c in CUSTOMERS}


def replot_s2():
    """--replot-s2: Supplementary Fig. 2 from the saved summary CSV, drawn
    at its SI print width in house style (companies stacked vertically,
    direct labels as in the hand-edited original-submission figure)."""
    from si_style import HINDSIGHT, ORIGINAL, SMALL, WIDTH, save, sjd, style
    from matplotlib.patches import FancyArrowPatch
    grid = pd.read_csv(OUT / f"figS2_avoidance_summary{SUFFIX}.csv")
    sizes = company_sizes()
    bar_w, off = 0.13, 0.36
    centers = {k: 1.35 + i * 1.45 for i, k in enumerate(THRESHOLDS_PCT)}
    grey = "#666666"
    with style():
        fig, axes = sjd.panels(2, 1, width=WIDTH, aspect=0.5, hgap=0.34,
                               left=0.55, right=0.05, top=0.62, bottom=0.42)
        for ax, cust, letter in zip(axes[:, 0], CUSTOMERS, "ab"):
            g = grid[grid.customer == cust.name]
            first = g.iloc[0]
            total = first.total_after * 100 / first.pct_remaining
            ax.set_xlim(-0.5, centers[THRESHOLDS_PCT[-1]] + 0.75)
            ax.set_ylim(0, 122)
            # original
            ax.bar([0], [100], width=0.42, color=ORIGINAL, zorder=3)
            ax.text(0, 3, "100%", rotation=90, ha="center", va="bottom",
                    color="white", fontsize=SMALL, fontweight="bold", zorder=4)
            ax.text(0, 97, f"n = {sizes[cust.name]:,}", rotation=90, ha="center",
                    va="top", color="white", fontsize=SMALL, zorder=4)
            ax.axhline(80, color="#999999", ls=(0, (4, 3)), lw=0.8, zorder=1)
            ax.text(0.5, 81, "−20%", ha="center", va="bottom",
                    color=grey, fontsize=SMALL)
            for k in THRESHOLDS_PCT:
                for ri, (ranker, shades, name, col) in enumerate(
                        [("model", MODEL_SHADES, "Model", MODEL_SHADES[2]),
                         ("oracle", ORACLE_SHADES, "Hindsight", HINDSIGHT)]):
                    cl = centers[k] + (ri - 0.5) * 2 * off
                    sub = g[(g.ranker == ranker) & (g.threshold_pct == k)]
                    anytime = sub[~np.isfinite(sub.window_h)].iloc[0]
                    ax.plot([cl - 2.15 * bar_w, cl + 2.15 * bar_w],
                            [anytime.pct_remaining] * 2, color="black", lw=1.6,
                            zorder=6, solid_capstyle="butt")
                    for wi, w in enumerate(WINDOWS_H):
                        r = sub[sub.window_h == w].iloc[0]
                        x = cl + (wi - 1.5) * bar_w
                        base = 100 * r.base_tons / total
                        repl = 100 * r.replacement_tons / total
                        ax.bar([x], [base], width=bar_w, color=shades[wi],
                               edgecolor=shades[wi], linewidth=0.4, zorder=3)
                        if repl > 0.05:
                            ax.bar([x], [repl], width=bar_w, bottom=base,
                                   facecolor="white", edgecolor=shades[wi],
                                   linewidth=0.9, zorder=3)
                        ax.plot([x, x], [r.pct_remaining_p05, r.pct_remaining_p95],
                                color="black", lw=0.5, zorder=7)
                        ch = r.pct_remaining - 100
                        txt = "0%" if abs(ch) < 0.5 else f"{ch:+.0f}%".replace("-", "−")
                        ylab = 2 if anytime.pct_remaining > 20 else anytime.pct_remaining + 2.5
                        ax.text(x, ylab, txt, rotation=90, ha="center", va="bottom",
                                fontsize=SMALL, fontweight="bold", zorder=8,
                                color="white" if wi >= 2 else "black")
                    ax.text(cl, -4, name, ha="center", va="top", color=col,
                            fontweight="bold", clip_on=False)
                ax.text(centers[k], 124, f"Worst {k}% of\nflights avoided",
                        ha="center", va="bottom", color=grey, fontsize=SMALL,
                        clip_on=False)
            ax.text(0, -4, "Original", ha="center", va="top", fontweight="bold",
                    clip_on=False)
            ax.set_xticks([])
            ax.set_ylabel("Contrail forcing (%)")
            ax.set_yticks(range(0, 101, 20))
            ax.text(-0.5, 124, cust.label, ha="left", va="bottom", fontweight="bold",
                    fontsize=1.09 * sjd.mpl.rcParams["font.size"] + 1, clip_on=False)
            sjd.letter(ax, letter, "top left")

            # window labels with leaders, and the travel-time arrow, on the
            # first model cluster
            c0 = centers[THRESHOLDS_PCT[0]] - off
            sub = g[(g.ranker == "model") & (g.threshold_pct == THRESHOLDS_PCT[0])]
            for wi, w in enumerate(WINDOWS_H):
                x = c0 + (wi - 1.5) * bar_w
                top = sub[sub.window_h == w].iloc[0].pct_remaining_p95
                ax.annotate(f"±{w} h", xy=(x, top + 0.8),
                            xytext=(x + (wi - 1.5) * 0.11, 104 + 5.5 * (wi % 2)),
                            ha="center", va="bottom", fontsize=SMALL, color=grey,
                            arrowprops=dict(arrowstyle="-", lw=0.4, color=grey,
                                            shrinkA=0.5, shrinkB=0))
            yarr = 34
            ax.add_patch(FancyArrowPatch((c0 - 2 * bar_w, yarr), (c0 + 2 * bar_w, yarr),
                                         arrowstyle="<|-|>", mutation_scale=7,
                                         lw=1.0, color="black", zorder=9))
            ax.text(c0, yarr + 2.5, "Travel time\nflexibility", ha="center",
                    va="bottom", fontsize=SMALL, zorder=9)
            # what the black dash and the open tops are, once per panel
            ch = centers[THRESHOLDS_PCT[0]] + off
            dash = g[(g.ranker == "oracle") & (g.threshold_pct == THRESHOLDS_PCT[0])
                     & ~np.isfinite(g.window_h)].iloc[0].pct_remaining
            ax.annotate("Rebooked at any time\n(average alternative)",
                        xy=(ch + 1.5 * bar_w, dash), xytext=(ch - 0.02, 104),
                        ha="left", va="bottom", fontsize=SMALL, color="black",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="black",
                                        shrinkA=0.5, shrinkB=0, relpos=(0.25, 0)))
            k3 = THRESHOLDS_PCT[2]
            c3 = centers[k3] - off + 1.5 * bar_w
            r3 = g[(g.ranker == "model") & (g.threshold_pct == k3) & (g.window_h == 16)].iloc[0]
            top3 = 100 * (r3.base_tons + r3.replacement_tons / 2) / total
            ax.annotate("Replacement flights\n(open tops)", xy=(c3 + 0.5 * bar_w, top3),
                        xytext=(c3 + 0.25, 104), ha="left", va="bottom",
                        fontsize=SMALL, color="black",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="black",
                                        shrinkA=0.5, shrinkB=0, relpos=(0, 0)))
        save(fig, "figS2_avoidance")


if __name__ == "__main__":
    if "--replot-s2" in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        replot_s2()
    elif "--replot" in sys.argv:
        replot()
    else:
        main()
