#!/usr/bin/env python3
"""How much do the training labels depend on the weather input?

The labels (GAIA, CoCiP on ERA5) and the "hindsight" benchmark both treat
one reanalysis as the true weather. This script reruns CoCiP (pycontrails,
GAIA-like settings: vPM activation, Unterstrasser ice survival, the
latitude-corrected exponential-boost humidity scaling) on the same
schedule-only trajectories under different weather inputs:

  hres_gaia    ERA5 reanalysis (ARCO, thinned to 0.5 deg, 3-hourly) - reference
  hres_hist    same, histogram-matching humidity scaling
  hres_none    same, no humidity scaling (rhi_adj = 1)
  ens0..ens9   the ten ERA5 ensemble members (0.5 deg, 3-hourly, CDS)
  gfs_none     NOAA GFS (an independent forecast system and assimilation),
               3- and 6-hour forecasts from successive 6-hourly cycles,
               thinned to 0.5 deg, no humidity scaling
  gfs_gaia     same, with the ERA5-calibrated humidity scaling used for
               the labels (for a like-for-like comparison)

and asks (report step):
  1. label spread: per-flight forcing and rank across members;
  2. robustness: the out-of-time model's (trained 2019-23) predicted worst
     10% capture of forcing under each weather input;
  3. a weather-aware ceiling: hindsight ranked on one member and scored on
     another, versus hindsight scored on its own member.

Steps (each resumable; outputs beside this file):
  python met_uncertainty.py sample [--per-day 2000]
  python met_uncertainty.py fetch            # CDS ensemble, ~2 GB per day
  python met_uncertainty.py fetch-hres       # ARCO reanalysis, ~0.7 GB per day
  python met_uncertainty.py fetch-gfs        # NOAA S3 byte ranges, ~0.5 GB per day
  python met_uncertainty.py run [--workers 6] [--configs ...] [--dates ...]
  python met_uncertainty.py report
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "experiments"))

DATES = [f"2025-{m:02d}-15" for m in range(1, 13)]
LEVELS = [175, 200, 225, 250, 300, 350]
SAMPLE = HERE / "met_unc_sample.parquet"
RUNS = HERE / "met_unc_runs"
CACHE = HERE / "met_unc_cache"  # ~30 GB, regenerable; Dropbox-ignored (fileprovider xattr)
MODEL = REPO / "experiments/outputs/gaia2025_ood_2019-23.joblib"
GAIA_DAYS = None  # set in sample()
MEMBERS = list(range(10))
CONFIGS = (["hres_gaia", "hres_hist", "hres_none"] + [f"ens{m}" for m in MEMBERS]
           + ["gfs_none", "gfs_gaia"])
GFS_LEVELS = [150, 200, 250, 300, 350, 400]  # GFS has no 175/225 hPa
GFS_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{c:%Y%m%d}/{c:%H}/atmos/gfs.t{c:%H}z.pgrb2.0p25.f{f:03d}"
GFS_PL = {"TMP": "air_temperature", "SPFH": "specific_humidity",
          "UGRD": "eastward_wind", "VGRD": "northward_wind",
          "VVEL": "lagrangian_tendency_of_air_pressure",
          "ICMR": "ice_water_mixing_ratio"}
GFS_RAD = {"USWRF": "toa_upward_shortwave_flux", "ULWRF": "toa_upward_longwave_flux"}
CHUNK = 100  # flights per Cocip.eval call

ENS_PL = {  # CDS name -> pycontrails standard name
    "temperature": "air_temperature",
    "specific_humidity": "specific_humidity",
    "u_component_of_wind": "eastward_wind",
    "v_component_of_wind": "northward_wind",
    "vertical_velocity": "lagrangian_tendency_of_air_pressure",
    "specific_cloud_ice_water_content": "mass_fraction_of_cloud_ice_in_air",
}
ENS_SL = ["top_net_solar_radiation", "top_net_thermal_radiation"]


def window(date: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    d0 = pd.Timestamp(date)
    return d0 - pd.Timedelta("3h"), d0 + pd.Timedelta("42h")


# ── sample ────────────────────────────────────────────────────────────────
def sample(per_day: int, seed: int = 11) -> None:
    import joblib
    from common import MODEL_FEATS, load_corpus
    from pycontrails.models.ps_model import PSFlight

    bundle = joblib.load(MODEL)
    assert bundle["features"] == MODEL_FEATS
    cols = list(dict.fromkeys(
        MODEL_FEATS + ["flight_id", "first_waypoint_time", "ef_sum",
                       "contrail_CO2_km", "OriginLon", "DestinationLon",
                       "aircraft_type_icao"]))
    d = load_corpus([2025], cols)
    d["first_waypoint_time"] = pd.to_datetime(
        d["first_waypoint_time"]).dt.tz_localize(None)
    ps = set(PSFlight().aircraft_engine_params)
    gaia = (REPO.parent / "WS Corp contrails (w Silas)/GAIA2019-25/2025")
    rng = np.random.default_rng(seed)
    parts = []
    for date in DATES:
        d0 = pd.Timestamp(date)
        day = d[(d["first_waypoint_time"] >= d0)
                & (d["first_waypoint_time"] < d0 + pd.Timedelta("1D"))]
        day = day[day["aircraft_type_icao"].isin(ps)]
        t = pd.read_parquet(gaia / f"{d0:%Y%m%d}.parquet",
                            columns=["flight_id", "last_waypoint_time"])
        day = day.merge(t, on="flight_id", how="inner")
        take = day.sample(min(per_day, len(day)),
                          random_state=int(rng.integers(1 << 31)))
        take = take.assign(date=date)
        print(f"  {date}: {len(day):,} PS-supported flights -> {len(take):,}")
        parts.append(take)
    s = pd.concat(parts, ignore_index=True)
    s["last_waypoint_time"] = pd.to_datetime(
        s["last_waypoint_time"]).dt.tz_localize(None)
    s["flight_duration_h"] = ((s["last_waypoint_time"] - s["first_waypoint_time"])
                              .dt.total_seconds() / 3600)
    s = s[s["flight_duration_h"].between(0.3, 20)]
    X = s[MODEL_FEATS].copy()
    X["aircraft_type_icao"] = pd.Categorical(X["aircraft_type_icao"],
                                             categories=bundle["categories"])
    s["pred"] = bundle["model"].predict(X).astype(float)
    s.to_parquet(SAMPLE)
    print(f"Saved {len(s):,} flights -> {SAMPLE.name}")


# ── fetch ─────────────────────────────────────────────────────────────────
def _cds_days(date: str) -> list[tuple[str, list[str]]]:
    """(day, times) requests covering the window at 3-hourly steps."""
    t0, t1 = window(date)
    steps = pd.date_range(t0, t1, freq="3h")
    out: dict[str, list[str]] = {}
    for s in steps:
        out.setdefault(f"{s:%Y-%m-%d}", []).append(f"{s:%H:%M}")
    return list(out.items())


def fetch(dates: list[str]) -> None:
    import cdsapi
    import xarray as xr
    c = cdsapi.Client(quiet=True)
    for date in dates:
        for kind, ds_name, extra in [
            ("pl", "reanalysis-era5-pressure-levels",
             {"variable": list(ENS_PL), "pressure_level": [str(l) for l in LEVELS]}),
            ("sl", "reanalysis-era5-single-levels", {"variable": ENS_SL}),
        ]:
            out = CACHE / f"ens_{kind}_{date}.nc"
            if out.exists():
                print(f"  {out.name}: cached")
                continue
            pieces = []
            for day, times in _cds_days(date):
                part = CACHE / f"_ens_{kind}_{date}_{day}.nc"
                if not part.exists():
                    t = time.time()
                    y, m, dd = day.split("-")
                    c.retrieve(ds_name, {"product_type": ["ensemble_members"],
                                         "year": y, "month": m, "day": dd,
                                         "time": times, "data_format": "netcdf",
                                         "grid": [0.5, 0.5], **extra},
                               str(part))
                    print(f"  {part.name}: {time.time() - t:.0f}s", flush=True)
                pieces.append(part)
            ds = xr.concat([xr.open_dataset(p) for p in pieces], dim="valid_time")
            ds.to_netcdf(out)
            for p in pieces:
                p.unlink()
            print(f"  {out.name}: {out.stat().st_size / 1e9:.2f} GB", flush=True)


# ── GFS ───────────────────────────────────────────────────────────────────
def _gfs_cycle(v: pd.Timestamp) -> tuple[pd.Timestamp, int]:
    """Cycle and lead for valid time v: the 3- or 6-hour forecast of the
    latest cycle at least 3 h earlier (closest to an analysis that still
    carries the TOA radiation averages)."""
    lead = 6 if v.hour % 6 == 0 else 3
    return v - pd.Timedelta(hours=lead), lead


def _gfs_grab(cycle: pd.Timestamp, lead: int, want, dest: Path) -> Path:
    """Download only the GRIB messages matching want(var, level) by HTTP
    byte range, using the .idx inventory."""
    import requests
    if dest.exists():
        return dest
    url = GFS_URL.format(c=cycle, f=lead)
    idx = requests.get(url + ".idx", timeout=60)
    idx.raise_for_status()
    lines = [l.split(":") for l in idx.text.strip().splitlines()]
    spans = []
    for i, l in enumerate(lines):
        if want(l[3], l[4]):
            end = int(lines[i + 1][1]) - 1 if i + 1 < len(lines) else ""
            spans.append((int(l[1]), end))
    tmp = dest.with_suffix(".part")
    with open(tmp, "wb") as fh:
        for a, b in spans:
            for attempt in range(4):
                try:
                    r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                    r.raise_for_status()
                    fh.write(r.content)
                    break
                except Exception:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    time.sleep(5 * (attempt + 1))
    tmp.rename(dest)
    return dest


def _gfs_open(path: Path, kind: str):
    import xarray as xr
    if kind == "pl":
        ds = xr.open_dataset(path, engine="cfgrib", indexpath="",
                             backend_kwargs={"filter_by_keys": {"typeOfLevel": "isobaricInhPa"}})
        ds = ds.rename({"t": "air_temperature", "q": "specific_humidity",
                        "u": "eastward_wind", "v": "northward_wind",
                        "w": "lagrangian_tendency_of_air_pressure",
                        "icmr": "ice_water_mixing_ratio", "isobaricInhPa": "level"})
    else:
        ds = xr.open_dataset(path, engine="cfgrib", indexpath="",
                             backend_kwargs={"filter_by_keys": {"typeOfLevel": "nominalTop"}})
        ds = ds.rename({"suswrf": "toa_upward_shortwave_flux",
                        "sulwrf": "toa_upward_longwave_flux"})
    drop = [c for c in ("step", "time", "nominalTop", "valid_time") if c in ds.coords]
    ds = ds.drop_vars(drop)
    # thin 0.25 -> 0.5 deg to match the ERA5 runs
    ds = ds.isel(latitude=slice(None, None, 2), longitude=slice(None, None, 2))
    return ds.load()


def fetch_gfs(dates: list[str]) -> None:
    import xarray as xr
    raw = CACHE / "gfs_raw"
    raw.mkdir(parents=True, exist_ok=True)
    lev = {f"{l} mb" for l in GFS_LEVELS}
    for date in dates:
        out_pl, out_rad = CACHE / f"gfs_pl_{date}.nc", CACHE / f"gfs_rad_{date}.nc"
        if out_pl.exists() and out_rad.exists():
            print(f"  {date}: cached")
            continue
        t = time.time()
        t0, t1 = window(date)
        pls, rads = [], {}
        for v in pd.date_range(t0, t1, freq="3h"):
            c, lead = _gfs_cycle(v)
            f_pl = _gfs_grab(c, lead, lambda var, l: var in GFS_PL and l in lev,
                             raw / f"pl_{c:%Y%m%d%H}_f{lead:03d}.grib2")
            pls.append(_gfs_open(f_pl, "pl").expand_dims(time=[v.to_datetime64()]))
            for ld in (3, 6):  # both leads of this cycle, for the 3-6 h average
                f_rad = _gfs_grab(c, ld, lambda var, l: var in GFS_RAD and l == "top of atmosphere",
                                  raw / f"rad_{c:%Y%m%d%H}_f{ld:03d}.grib2")
                rads[(c, ld)] = _gfs_open(f_rad, "rad")
        met = xr.concat(pls, dim="time").transpose("longitude", "latitude", "level", "time")
        # convert ice mixing ratio (kg/kg dry air) to mass fraction ~ same at these values
        met = met.rename({"ice_water_mixing_ratio": "mass_fraction_of_cloud_ice_in_air"})
        # TOA averages: GFS f003 = 0-3 h mean, f006 = 0-6 h mean, so the 3-6 h
        # mean is 2*f006 - f003. Each 3-h mean is stamped at its midpoint.
        steps = []
        for (c, ld) in sorted(k for k in rads if k[1] == 3):
            a03, a06 = rads[(c, 3)], rads[(c, 6)]
            steps.append(a03.expand_dims(time=[(c + pd.Timedelta("1.5h")).to_datetime64()]))
            steps.append((2 * a06 - a03).expand_dims(time=[(c + pd.Timedelta("4.5h")).to_datetime64()]))
        rad = xr.concat(steps, dim="time").sortby("time")
        rad = rad.expand_dims(level=[-1.0]).transpose("longitude", "latitude", "level", "time")
        for vname in rad.data_vars:
            rad[vname] = rad[vname].clip(min=0)
            rad[vname].attrs["units"] = "W m**-2"
        met.to_netcdf(out_pl)
        rad.to_netcdf(out_rad)
        print(f"  {date}: GFS {len(pls)} steps, {time.time() - t:.0f}s", flush=True)


def load_gfs(date: str):
    import xarray as xr
    from pycontrails import MetDataset
    out = []
    for kind in ("pl", "rad"):
        ds = xr.open_dataset(CACHE / f"gfs_{kind}_{date}.nc").load()
        ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180))
        ds = ds.sortby(["longitude", "latitude", "time"])
        ds.attrs.update(provider="NCEP", dataset="GFS", product="forecast")
        out.append(MetDataset(ds))
    return out[0], out[1]


# ── met loaders ───────────────────────────────────────────────────────────
def _wrap(ds, product: str):
    from pycontrails import MetDataset
    ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180))
    ds = ds.sortby(["longitude", "latitude"])
    if "level" not in ds.dims:
        ds = ds.expand_dims(level=[-1.0])
    ds.attrs.update(provider="ECMWF", dataset="ERA5", product=product)
    return MetDataset(ds)


def load_ens(date: str, member: int):
    import xarray as xr
    t0, t1 = window(date)
    pl = xr.open_dataset(CACHE / f"ens_pl_{date}.nc").sel(number=member)
    sl = xr.open_dataset(CACHE / f"ens_sl_{date}.nc").sel(number=member)
    short = {"t": "air_temperature", "q": "specific_humidity",
             "u": "eastward_wind", "v": "northward_wind",
             "w": "lagrangian_tendency_of_air_pressure",
             "ciwc": "mass_fraction_of_cloud_ice_in_air",
             "tsr": "top_net_solar_radiation", "ttr": "top_net_thermal_radiation"}

    def tidy(ds):
        ds = ds.rename({"valid_time": "time"})
        if "pressure_level" in ds.dims:
            ds = ds.rename({"pressure_level": "level"})
        ds = ds.drop_vars([v for v in ("number", "expver") if v in ds.variables])
        ds = ds.rename({k: v for k, v in short.items() if k in ds.data_vars})
        return ds.sel(time=slice(t0, t1)).sortby("time").load()

    met = tidy(pl)
    rad = tidy(sl)
    for v in rad.data_vars:
        rad[v].attrs["units"] = "J m**-2"
    return _wrap(met, "ensemble"), _wrap(rad, "ensemble")


def load_hres(date: str):
    import pycontrails_crossval as pcv
    pcv.MET_CACHE = CACHE
    t0, t1 = window(date)
    met = pcv._arco(t0, t1, list(pcv.MET_RENAME), "met", levels=LEVELS)
    rad = pcv._arco(t0, t1, ["top_net_solar_radiation",
                             "top_net_thermal_radiation"], "rad", time_step=1)
    return met, rad


# ── run ───────────────────────────────────────────────────────────────────
def _flight(row):
    import pycontrails_crossval as pcv
    return pcv.build_flight(row)


def run_one(args) -> str:
    date, cfg, flights = args
    from pycontrails.models.cocip import Cocip
    from pycontrails.models.humidity_scaling import (
        ConstantHumidityScaling,
        ExponentialBoostLatitudeCorrectionHumidityScaling, HistogramMatching)
    from pycontrails.models.ps_model import PSFlight

    out = RUNS / f"{date}_{cfg}.parquet"
    if out.exists():
        return f"{out.name}: exists"
    t = time.time()
    if cfg.startswith("ens"):
        met, rad = load_ens(date, int(cfg[3:]))
    elif cfg.startswith("gfs"):
        met, rad = load_gfs(date)
    else:
        met, rad = load_hres(date)
    hs = {"hres_hist": HistogramMatching(),
          "hres_none": ConstantHumidityScaling(rhi_adj=1.0),
          "gfs_none": ConstantHumidityScaling(rhi_adj=1.0)}.get(
        cfg, ExponentialBoostLatitudeCorrectionHumidityScaling())
    cocip = Cocip(met=met, rad=rad, aircraft_performance=PSFlight(),
                  humidity_scaling=hs, max_age=np.timedelta64(12, "h"),
                  vpm_activation=True, unterstrasser_ice_survival_fraction=True)
    recs = []
    rows = list(flights.itertuples())
    for i in range(0, len(rows), CHUNK):
        batch = rows[i:i + CHUNK]
        fls = [_flight(r) for r in batch]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = cocip.eval(fls)
            efs = [float(np.nansum(f["ef"])) if "ef" in f.data else 0.0 for f in res]
            ok = [True] * len(batch)
        except Exception as e:  # noqa: BLE001 - fall back to one at a time
            print(f"  {date} {cfg} chunk {i}: {type(e).__name__}: {str(e)[:80]}; "
                  "per-flight", flush=True)
            efs, ok = [], []
            for f in fls:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        r = cocip.eval(f)
                    efs.append(float(np.nansum(r["ef"])) if "ef" in r.data else 0.0)
                    ok.append(True)
                except Exception:  # noqa: BLE001
                    efs.append(np.nan)
                    ok.append(False)
        for r, ef, k in zip(batch, efs, ok):
            recs.append({"flight_id": r.flight_id, "date": date, "config": cfg,
                         "ef_J": ef, "ok": k})
    RUNS.mkdir(exist_ok=True)
    pd.DataFrame(recs).to_parquet(out)
    return f"{out.name}: {len(recs)} flights, {time.time() - t:.0f}s"


def run(dates: list[str], configs: list[str], workers: int, limit: int | None) -> None:
    s = pd.read_parquet(SAMPLE)
    jobs = []
    for date in dates:
        fl = s[s["date"] == date]
        if limit:
            fl = fl.head(limit)
        for cfg in configs:
            if cfg.startswith("ens") and not (CACHE / f"ens_pl_{date}.nc").exists():
                print(f"  skip {date} {cfg}: ensemble not fetched")
                continue
            if cfg.startswith("gfs") and not (CACHE / f"gfs_rad_{date}.nc").exists():
                print(f"  skip {date} {cfg}: GFS not fetched")
                continue
            jobs.append((date, cfg, fl))
    print(f"{len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(run_one, j) for j in jobs]):
            print(" ", f.result(), flush=True)


# ── report ────────────────────────────────────────────────────────────────
def capture(score: np.ndarray, w: np.ndarray, k: float = 0.10) -> float:
    n = int(round(k * len(w)))
    order = np.argsort(score, kind="stable")[::-1][:n]
    return 100 * w[order].sum() / w.sum()


def report() -> None:
    """Each weather input is compared with the ERA5 reference (hres_gaia) on
    the flights both cover; the ensemble block uses days with all members."""
    from scipy.stats import spearmanr
    s = pd.read_parquet(SAMPLE).set_index("flight_id")
    r = pd.concat([pd.read_parquet(p) for p in sorted(RUNS.glob("*.parquet"))])
    wide = r.pivot_table(index="flight_id", columns="config", values="ef_J")
    have = [c for c in CONFIGS if c in wide]
    d_all = s.join(wide[have], how="inner")
    ref = "hres_gaia"
    rows = []
    for c in have:
        d = d_all.dropna(subset=[c, ref])
        km = d["total_flight_distance_km"].to_numpy()
        w, wref = d[c].to_numpy() / km, d[ref].to_numpy() / km
        pred, gaia = d["pred"].to_numpy(), d["contrail_CO2_km"].to_numpy()
        rows.append({
            "weather": c, "n": len(d), "days": d["date"].nunique(),
            "share_forming_pct": 100 * np.mean(w != 0),
            "net_EJ_per_1000_flights": d[c].sum() / 1e18 / len(d) * 1000,
            "model_worst10_capture_pct": capture(pred, w),
            "hindsight_own_pct": capture(w, w),
            "era5_hindsight_capture_pct": capture(wref, w),
            "gaia_label_worst10_capture_pct": capture(gaia, w),
            "model_on_era5_same_flights_pct": capture(pred, wref),
            "spearman_era5": spearmanr(wref, w).correlation,
            "spearman_era5_forming": spearmanr(wref[(w != 0) & (wref != 0)],
                                               w[(w != 0) & (wref != 0)]).correlation,
            "spearman_model": spearmanr(pred, w).correlation,
        })
    tab = pd.DataFrame(rows)
    print(tab.round(2).to_string(index=False))
    out = REPO / "experiments/outputs/met_uncertainty.csv"
    tab.to_csv(out, index=False)

    ens = [c for c in have if c.startswith("ens")]
    if ens:
        d = d_all.dropna(subset=ens)
        km = d["total_flight_distance_km"].to_numpy()
        perkm = {c: d[c].to_numpy() / km for c in ens}
        E = np.vstack([perkm[c] for c in ens])
        form = E != 0
        pair = [spearmanr(perkm[a], perkm[b]).correlation
                for i, a in enumerate(ens) for b in ens[i + 1:]]
        cross = [capture(perkm[a], perkm[b]) for a in ens for b in ens if a != b]
        own = [capture(perkm[a], perkm[a]) for a in ens]
        mc = [capture(d["pred"].to_numpy(), perkm[c]) for c in ens]
        print(f"\nensemble: {len(d):,} flights on {d['date'].nunique()} days, {len(ens)} members")
        print(f"  forming in all members {100 * form.all(0).mean():.1f}%, "
              f"in any {100 * form.any(0).mean():.1f}%")
        print(f"  member-pair Spearman: median {np.median(pair):.2f} "
              f"[{min(pair):.2f}, {max(pair):.2f}]")
        print(f"  hindsight own member: {np.mean(own):.0f}% ; ranked on another "
              f"member: {np.mean(cross):.0f}% [{min(cross):.0f}, {max(cross):.0f}]")
        print(f"  model worst-10% capture across members: {np.mean(mc):.0f}% "
              f"[{min(mc):.0f}, {max(mc):.0f}]")
        pd.DataFrame({"pair": [f"{a}->{b}" for a in ens for b in ens if a != b],
                      "capture_pct": cross}).to_csv(
            REPO / "experiments/outputs/met_uncertainty_cross.csv", index=False)
    print(f"wrote {out.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "fetch", "fetch-hres", "fetch-gfs", "run", "report"])
    ap.add_argument("--per-day", type=int, default=2000)
    ap.add_argument("--dates", nargs="+", default=DATES)
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None,
                    help="pilot: first N sampled flights per day")
    a = ap.parse_args()
    if not CACHE.exists():
        import subprocess
        CACHE.mkdir()
        subprocess.run(["xattr", "-w", "com.apple.fileprovider.ignore#P", "1",
                        str(CACHE)], check=False)
    if a.step == "sample":
        sample(a.per_day)
    elif a.step == "fetch":
        fetch(a.dates)
    elif a.step == "fetch-gfs":
        fetch_gfs(a.dates)
    elif a.step == "fetch-hres":   # serial, so parallel runs never race on the cache
        for date in a.dates:
            load_hres(date)
    elif a.step == "run":
        run(a.dates, a.configs, a.workers, a.limit)
    else:
        report()


if __name__ == "__main__":
    main()
