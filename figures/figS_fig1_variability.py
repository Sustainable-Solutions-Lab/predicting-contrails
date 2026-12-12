"""
SI figure: how variable are the flights behind the Fig. 1 means?

A referee asked for the standard deviation of the populations averaged in
Fig. 1b (map) and Fig. 1c (region matrix). Panel a maps the standard
deviation of per-passenger-km forcing across the flights whose great-circle
tracks cross each 1-degree cell (same waypoints, smoothing and sample as
fig1_map.py); panel b gives the standard deviation for every region pair of
Fig. 1c, with the number of flights behind each cell written in the CSV.

Run:  python figures/figS_fig1_variability.py --gaia2025
Outputs (Plots/Working/Revision script outputs): figS_fig1_variability.{png,pdf},
figS_fig1_variability_matrix.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "experiments"))
sys.path.insert(0, str(Path.home() / ".claude/skills/paper-figures/scripts"))
import sjd_style as sjd  # noqa: E402
from common import REVISION_PLOTS  # noqa: E402
from fig1_map import (COASTLINE_PATH, LAT_BINS, LON_BINS,  # noqa: E402
                      MIN_FLIGHTS_PER_CELL, NB_WAYPOINTS, SAMPLE_FLIGHTS,
                      SMOOTH_SIGMA, load_gaia2025)
from fig1c_matrix import COL_ORDER, MIN_FLIGHTS, ROW_ORDER, assign_region  # noqa: E402
from schedule_features import waypoints  # noqa: E402

assert "--gaia2025" in sys.argv, "run with --gaia2025 (revision corpus)"
OUT = REVISION_PLOTS
# sequential ramp (the warm half of Spectral, monotone in lightness): the
# referee objected to a diverging palette for a quantity with no centre
SEQ = ["#ffffd9", "#fee08b", "#fdae61", "#f46d43", "#d53e4f", "#9e0142"]
CMAP = LinearSegmentedColormap.from_list("warm_seq", SEQ, N=256)
CMAP.set_bad("white")
VMAX_SD = 1.0            # GJ / passenger-km


def map_sd(df: pd.DataFrame):
    """Per-cell standard deviation of per-passenger-km forcing over the
    waypoints of sampled flights, smoothed like the Fig. 1b mean."""
    jpkm = df["Joulesperpasskm"].to_numpy(np.float64) / 1e9
    lon, lat = waypoints(df["OriginLon"].to_numpy(np.float64),
                         df["OriginLat"].to_numpy(np.float64),
                         df["DestinationLon"].to_numpy(np.float64),
                         df["DestinationLat"].to_numpy(np.float64), NB_WAYPOINTS)
    w = np.repeat(jpkm, NB_WAYPOINTS)
    lon_edges = np.linspace(-180, 180, LON_BINS + 1)
    lat_edges = np.linspace(-60, 80, LAT_BINS + 1)
    bins = [lon_edges, lat_edges]
    s1, _, _ = np.histogram2d(lon.ravel(), lat.ravel(), bins=bins, weights=w)
    s2, _, _ = np.histogram2d(lon.ravel(), lat.ravel(), bins=bins, weights=w * w)
    n, _, _ = np.histogram2d(lon.ravel(), lat.ravel(), bins=bins)
    s1, s2, n = (gaussian_filter(a, sigma=SMOOTH_SIGMA) for a in (s1, s2, n))
    ok = n > MIN_FLIGHTS_PER_CELL
    mean = np.divide(s1, n, out=np.full_like(s1, np.nan), where=ok)
    var = np.divide(s2, n, out=np.full_like(s1, np.nan), where=ok) - mean ** 2
    sd = np.sqrt(np.clip(var, 0, None))
    return mean, sd, lon_edges, lat_edges


def matrix_sd(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["origin_region"] = assign_region(df["OriginLat"].to_numpy(), df["OriginLon"].to_numpy())
    df["dest_region"] = assign_region(df["DestinationLat"].to_numpy(), df["DestinationLon"].to_numpy())
    df["gj"] = df["Joulesperpasskm"] / 1e9
    known = df[(df["origin_region"] != "Other") & (df["dest_region"] != "Other")]
    g = known.groupby(["origin_region", "dest_region"])["gj"]
    t = g.agg(["mean", "std", "count"]).reset_index()
    t["sem"] = t["std"] / np.sqrt(t["count"])
    t["cv"] = t["std"] / t["mean"]
    return t


CACHE = HERE.parent / "experiments/outputs/figS_fig1_variability_map.npz"


def lon_label(v, _=None):
    v = int(round(v))
    return "0" if v == 0 else f"{abs(v)}°{'E' if v > 0 else 'W'}"


def lat_label(v, _=None):
    v = int(round(v))
    return "Eq" if v == 0 else f"{abs(v)}°{'N' if v > 0 else 'S'}"


def main():
    t0 = time.time()
    if CACHE.exists() and "--rebuild" not in sys.argv:
        z = np.load(CACHE)
        sd, lon_e, lat_e = z["sd"], z["lon_e"], z["lat_e"]
        tab = pd.read_csv(OUT / "figS_fig1_variability_matrix.csv")
    else:
        df_all = load_gaia2025(None)
        print(f"loaded {len(df_all):,} flights ({time.time() - t0:.0f}s)", flush=True)
        sample = df_all.sample(SAMPLE_FLIGHTS, random_state=42).reset_index(drop=True)
        mean, sd, lon_e, lat_e = map_sd(sample)
        np.savez_compressed(CACHE, sd=sd, mean=mean, lon_e=lon_e, lat_e=lat_e)
        print(f"map done ({time.time() - t0:.0f}s)", flush=True)
        tab = matrix_sd(df_all)
        tab.to_csv(OUT / "figS_fig1_variability_matrix.csv", index=False)
    sd_mat = (tab.set_index(["origin_region", "dest_region"])["std"].unstack()
              .reindex(index=ROW_ORDER, columns=COL_ORDER))
    n_mat = (tab.set_index(["origin_region", "dest_region"])["count"].unstack()
             .reindex(index=ROW_ORDER, columns=COL_ORDER))
    sd_mat = sd_mat.where(n_mat >= MIN_FLIGHTS)

    from matplotlib.patches import Rectangle
    from si_style import SMALL, WIDTH, save, style
    with style():
        W = WIDTH
        map_w = 4.5
        map_h = map_w * 140 / 360
        mat = 3.0
        top, gap, bottom = 0.3, 0.75, 1.25
        H = top + map_h + gap + mat + bottom
        fig = plt.figure(figsize=(W, H))
        ax_map = fig.add_axes((0.45 / W, (H - top - map_h) / H, map_w / W, map_h / H))
        ax_mat = fig.add_axes((1.35 / W, bottom / H, mat / W, mat / H))
        norm = colors.Normalize(vmin=0, vmax=VMAX_SD, clip=True)

        im = ax_map.imshow(np.ma.masked_invalid(sd.T),
                           extent=[lon_e[0], lon_e[-1], lat_e[0], lat_e[-1]],
                           origin="lower", cmap=CMAP, norm=norm,
                           interpolation="bicubic", aspect="auto", zorder=1)
        if COASTLINE_PATH.exists():
            gpd.read_file(COASTLINE_PATH).boundary.plot(ax=ax_map, color="#222222",
                                                        lw=0.3, zorder=10)
        ax_map.set_xlim(-180, 180)
        ax_map.set_ylim(-60, 80)
        ax_map.set_xticks([-180, -120, -60, 0, 60, 120, 180])
        ax_map.set_yticks([-60, -30, 0, 30, 60])
        ax_map.xaxis.set_major_formatter(plt.FuncFormatter(lon_label))
        ax_map.yaxis.set_major_formatter(plt.FuncFormatter(lat_label))
        ax_map.set_title("Spread of forcing among flights crossing each cell")
        sjd.letter(ax_map, "a", "bottom left")
        sjd.colorbar(fig, im, ax_map, "Standard deviation\n(GJ/passenger-km)",
                     orientation="vertical", length=0.85, extend="max")

        vals = sd_mat.to_numpy(float)
        n = len(ROW_ORDER)
        mesh = ax_mat.pcolormesh(np.ma.masked_invalid(vals[::-1]), cmap=CMAP, norm=norm,
                                 edgecolors="black", linewidth=0.4)
        for r in range(n):
            for c in range(n):
                v = vals[r, c]
                if np.isnan(v):
                    continue
                ax_mat.text(c + 0.5, (n - 1 - r) + 0.5, f"{v:.2f}", ha="center",
                            va="center", fontsize=SMALL, fontweight="bold",
                            color="white" if v / VMAX_SD > 0.75 else "#111111")
        # empty cells keep a black outline, as on Fig. 1c
        for r in range(n):
            for c in range(n):
                ax_mat.add_patch(Rectangle((c, n - 1 - r), 1, 1, fill=False,
                                           edgecolor="black", lw=0.4, zorder=4))
        for r, origin in enumerate(ROW_ORDER):
            c = COL_ORDER.index(origin)
            ax_mat.add_patch(Rectangle((c, n - 1 - r), 1, 1, fill=False,
                                       edgecolor="black", lw=1.8, zorder=5))
        ax_mat.set_xticks(np.arange(n) + 0.5)
        ax_mat.set_xticklabels(COL_ORDER, rotation=45, ha="right",
                               rotation_mode="anchor")
        ax_mat.set_yticks(np.arange(n) + 0.5)
        ax_mat.set_yticklabels(ROW_ORDER[::-1])
        ax_mat.tick_params(length=0)
        ax_mat.set_xlabel("Destination region")
        ax_mat.set_ylabel("Origin region")
        ax_mat.yaxis.label.set_y(0.8)
        ax_mat.set_xlim(0, n)
        ax_mat.set_ylim(0, n)
        for sp in ax_mat.spines.values():
            sp.set_visible(False)
        ax_mat.set_title("Spread of forcing by region pair")
        ax_mat.text(-0.02, 1.01, "b", transform=ax_mat.transAxes, ha="right",
                    va="bottom", fontsize=1.27 * sjd.mpl.rcParams["font.size"],
                    fontweight="bold", gid="panel-letter")
        sjd.colorbar(fig, mesh, ax_mat, "Standard deviation\n(GJ/passenger-km)",
                     orientation="vertical", length=0.6, extend="max")
        save(fig, "figS_fig1_variability", out=OUT)
    print(f"wrote figS_fig1_variability ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
