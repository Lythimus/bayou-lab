"""Candidate TROPOMI NO2 inputs for the surface-no2 model, tested against config S.

Kept apart from sno2.py so the shipped model is unaffected unless the pass rule holds.

Subcommands: download | features | train | score. DATA is a surface-no2 data folder with GEOS-CF v2
tables; RAW holds the orbit windows and can be on a network share.
Source: Sentinel-5P OFFL L2 NO2 on AWS (s3://meeo-s5p), read in part, about 3 MB per orbit.
"""
import argparse
import csv
import datetime as dt
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "scripts"))
sys.path.append(str(HERE.parent / "satellite-nox"))
import sno2  # noqa: E402
import sno2_traffic  # noqa: E402
import snox  # noqa: E402

CONFIG = "S-tropomi"
COLS = ["trop_near", "trop_mean_15km", "trop_max_15km"]
TROP_COLS = COLS + ["trop_good_share"]
LATS = (22.0, 41.0)                         # satellite track latitudes kept
LONS = (-90.0, -95.0, -100.0, -106.5)       # an orbit is wanted when its swath can reach any of these
EARTH_KM = 6371.0
UMOL = 6.02214e4                            # mol/m2 to 1e15 molecules/cm2
STUB_BYTES = 200e6                          # the archive holds some cut-off files; whole ones are hundreds of MB
QA_MIN = 75                                 # stored as percent; the product guide's "above 0.75"
NEAR_KM, MEAN_KM = 12.0, 15.0
SHARE_MIN = 0.25
GEO_P95_KM = 3.0                            # pixels are 5.5 x 3.5 km or larger

# Pass rule approved by the user 2026-12-26, before any TROPOMI value was compared with surface NO2.
# Target rows: station-days with no TEMPO NO2 and a usable TROPOMI reading.
TARGET_CUT = 0.03
CONTROL_SHARE = 0.5     # the shuffled control must gain less than this share of the real gain
TARGET_ROWS_MIN = 1000  # below this the test is void
PEAK = 28.1             # ppb: highest 10% of station-days
FOLD_SEEDS = (1, 2, 3, 4, 5)
BOOT = 5000


# ---------------------------------------------------------------- orbit windows

def xyz(la, lo):
    import numpy as np
    la, lo = np.radians(np.asarray(la, float)), np.radians(np.asarray(lo, float))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def track_frame(sla, slo):
    """Unit vectors at each scanline: position below the satellite, along track, and across track."""
    import numpy as np
    p = xyz(sla, slo)
    t = np.gradient(p, axis=0)
    t -= (t * p).sum(-1, keepdims=True) * p
    t /= np.linalg.norm(t, axis=-1, keepdims=True)
    return p, t, np.cross(t, p)


def pixel_offsets(z):
    """Along- and across-track offset of each ground pixel, from an orbit with real geolocation.
    The full latitude and longitude arrays cost more than the NO2 itself, and the viewing geometry
    repeats from orbit to orbit, so every other orbit is placed from its satellite track."""
    import numpy as np
    _, t, c = track_frame(z["sla"], z["slo"])
    q = xyz(z["lat"], z["lon"])
    return (np.median(np.einsum("ijk,ik->ij", q, t), 0), np.median(np.einsum("ijk,ik->ij", q, c), 0))


def pixel_xyz(sla, slo, offsets):
    import numpy as np
    p, t, c = track_frame(sla, slo)
    al, cr = offsets
    return (p[:, None] * np.sqrt(1 - al ** 2 - cr ** 2)[None, :, None]
            + t[:, None] * al[None, :, None] + c[:, None] * cr[None, :, None])


def day_orbits(day):
    """Orbits that can see the study area on a day; the newest file when an orbit was reissued."""
    best = {}
    for lon in LONS:
        for o in snox.candidate_orbits(day, lon, "OFFL"):
            if o["size"] < STUB_BYTES:
                continue
            k = best.get(o["orbit"])
            if k is None or o["key"] > k["key"]:
                best[o["orbit"]] = o
    return [best[k] for k in sorted(best)]


def read_window(url, geo):
    import h5py
    import numpy as np
    f = snox.open_remote(url, block_size=2 ** 15)
    try:
        try:
            prod = h5py.File(f, "r")["PRODUCT"]
        except OSError as e:
            if "truncated file" not in str(e):
                raise
            print(f"cut off in the archive, saved as empty: {url.rsplit('/', 1)[-1]}", flush=True)
            return None, f.cache.total_requested_bytes
        g = prod["SUPPORT_DATA/GEOLOCATIONS"]
        sla, slo = g["satellite_latitude"][0], g["satellite_longitude"][0]
        # The ascending pass is the daylit one; the night side crosses the same latitudes.
        r = np.where((np.gradient(sla) > 0) & (sla > LATS[0]) & (sla < LATS[1]))[0]
        if not len(r):
            return None, f.cache.total_requested_bytes
        s = slice(int(r.min()), int(r.max()) + 1)
        d = {"sla": sla[s], "slo": slo[s], "qa": prod["qa_value"][0, s],
             "no2": prod["nitrogendioxide_tropospheric_column"][0, s].astype("float32")}
        if geo:
            d.update(lat=prod["latitude"][0, s], lon=prod["longitude"][0, s])
        return d, f.cache.total_requested_bytes
    finally:
        f.close()


def fetch_orbit(key, raw, geo=False):
    """Save one orbit's window; returns bytes read (0 when already saved)."""
    import numpy as np
    out = Path(raw) / ("geo" if geo else "orbits") / (Path(key).stem + ".npz")
    if out.exists():
        return 0
    d, n = snox._retry(lambda: read_window(snox.AWS + "/" + key, geo), Path(key).name)
    if d is None:
        d = {"sla": np.zeros(0)}
    tmp = out.with_suffix(".part")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **d)
    os.replace(tmp, out)
    return n


def study_days(data):
    with open(Path(data) / "features" / "table_P.csv") as fh:
        return sorted({r["date"] for r in csv.DictReader(fh)})


def download(data, raw, workers, max_gb):
    for s in ("orbits", "geo"):
        (Path(raw) / s).mkdir(parents=True, exist_ok=True)
    days = study_days(data)
    with ThreadPoolExecutor(12) as ex:
        found = list(ex.map(lambda d: day_orbits(dt.date.fromisoformat(d)), days))
    (Path(raw) / "orbits.json").write_text(json.dumps(
        {d: [Path(o["key"]).stem for o in l] for d, l in zip(days, found)}))
    keys = [o["key"] for l in found for o in l]
    print(f"{len(days)} days, {len(keys)} orbits, {sum(not l for l in found)} days with none",
          flush=True)
    geo = [l[0]["key"] for l in found[::90] if l]       # about one a quarter, for the position check
    used = 0
    with ProcessPoolExecutor(workers) as ex:
        used += sum(ex.map(fetch_orbit, geo, [raw] * len(geo), [True] * len(geo)))
        for i in range(0, len(keys), 120):
            part = keys[i:i + 120]
            used += sum(ex.map(fetch_orbit, part, [raw] * len(part)))
            print(f"{dt.datetime.now():%H:%M:%S} {i + len(part)}/{len(keys)} orbits, "
                  f"{used / 1e9:.2f} GB read", flush=True)
            if used > max_gb * 1e9:
                sno2.die(f"stopped at the --max-gb limit ({max_gb}); rerun with a higher one to go on")


# ---------------------------------------------------------------- features

def calibrate(raw):
    """Pixel offsets from the first orbit with geolocation, checked on every other one."""
    import numpy as np
    files = sorted((Path(raw) / "geo").glob("*.npz"))
    if len(files) < 2:
        sno2.die("fewer than two orbits with geolocation; run download")
    z = [np.load(f) for f in files]
    off = pixel_offsets(z[0])
    err = [np.linalg.norm(pixel_xyz(x["sla"], x["slo"], off) - xyz(x["lat"], x["lon"]), axis=-1)
           * EARTH_KM for x in z[1:]]
    p95 = [float(np.percentile(e, 95)) for e in err]
    print(f"pixel positions on {len(err)} other orbits: median "
          f"{np.median(np.concatenate([e.ravel() for e in err])):.2f} km, "
          f"95th percentile {min(p95):.2f} to {max(p95):.2f} km")
    if max(p95) > GEO_P95_KM:
        sno2.die("rebuilt pixel positions are too far off")
    return off


def site_features(pix, qa, no2, q):
    """Features at one site from one orbit, or None when the swath misses it."""
    import numpy as np
    km = np.linalg.norm(pix - q, axis=-1) * EARTH_KM
    if not km.size or km.min() > NEAR_KM:
        return None
    near = km <= MEAN_KM
    good = near & (qa > QA_MIN) & (qa <= 100) & (np.abs(no2) < 1)   # the fill value is about 1e37
    share = float(good.sum() / near.sum())
    out = dict.fromkeys(COLS, float("nan"))
    out["trop_good_share"] = share
    if share >= SHARE_MIN:
        v = no2[good].astype(float) * UMOL
        d = km[good]
        out.update(trop_mean_15km=float(v.mean()), trop_max_15km=float(v.max()))
        if d.min() <= NEAR_KM:
            out["trop_near"] = float(v[d.argmin()])
    return out


def orbit_features(path, off, cells):
    import numpy as np
    z = np.load(path)
    if not len(z["sla"]):
        return {}
    pix, qa, no2 = pixel_xyz(z["sla"], z["slo"], off), z["qa"], z["no2"]
    out = {}
    for s, (la, lo) in cells.items():
        q = xyz(la, lo)
        m = (np.abs(pix - q) < 1.1 * MEAN_KM / EARTH_KM).all(-1)
        f = site_features(pix[m], qa[m], no2[m], q)
        if f:
            out[s] = f
    return out


def shuffle_days(t, seed=0):
    """Control: each site's usable readings swapped among its usable days of the same month. Which
    days have a reading stays the same, so any gain left is from availability and the monthly level."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = t.copy()
    ok = t[t["trop_mean_15km"].notna()]
    for _, idx in ok.groupby(["site", ok["date"].str[:7]]).groups.items():
        out.loc[idx, TROP_COLS] = t.loc[rng.permutation(idx), TROP_COLS].to_numpy()
    return out


def features(data, raw):
    import pandas as pd
    off = calibrate(raw)
    cells = {s["site"]: sno2.cell_centre(s["cell_i"], s["cell_j"]) for s in sno2.read_sites(data)}
    listing = json.loads((Path(raw) / "orbits.json").read_text())
    jobs = [(d, Path(raw) / "orbits" / (n + ".npz")) for d, l in listing.items() for n in l]
    lost = [p.name for _, p in jobs if not p.exists()]
    if lost:
        sno2.die(f"{len(lost)} listed orbits are not downloaded; run download")
    best = {}
    with ProcessPoolExecutor(6) as ex:
        n = len(jobs)
        for (d, _), r in zip(jobs, ex.map(orbit_features, [j[1] for j in jobs], [off] * n,
                                          [cells] * n, chunksize=8)):
            for s, f in r.items():
                k = best.get((s, d))
                if k is None or f["trop_good_share"] > k["trop_good_share"]:
                    best[s, d] = f
    t = pd.read_csv(Path(data) / "features" / "table_P.csv", usecols=["site", "date"])
    x = pd.DataFrame([best.get(k, {}) for k in zip(t["site"], t["date"])], columns=TROP_COLS)
    t = pd.concat([t, x], axis=1)
    d = Path(data) / "static"
    d.mkdir(exist_ok=True)
    t.to_csv(d / "tropomi.csv", index=False, float_format="%.6g")
    shuffle_days(t).to_csv(d / "tropomi_shuffled.csv", index=False, float_format="%.6g")
    s, _ = sno2.load_table(data, "S")
    s = with_tropomi(data, s)
    m, u = s["no2_mean"].isna(), s["trop_mean_15km"].notna()
    print(f"tropomi: {len(t)} station-days; config S rows with a usable reading: "
          f"{u[~m].mean():.1%} with TEMPO, {u[m].mean():.1%} of {m.sum()} without; "
          f"target rows {(m & u).sum()} on {s.loc[m & u, 'date'].nunique()} days")


# ---------------------------------------------------------------- training and the pass rule

def with_tropomi(data, t, name="tropomi.csv"):
    import pandas as pd
    x = pd.read_csv(Path(data) / "static" / name)
    out = t.merge(x, on=["site", "date"], how="left", validate="one_to_one", indicator="_m")
    if (out["_m"] != "both").any():
        sno2.die("some station-days have no TROPOMI row; run features")
    return out.drop(columns="_m")


def train(data, trials):
    base = sno2.load_table

    def load(d, config):
        t, feats = base(d, "S" if config == CONFIG else config)
        return (with_tropomi(d, t), feats + TROP_COLS) if config == CONFIG else (t, feats)

    # sno2.train reads its table through this name; everything else (folds, tuning, seeds) is unchanged.
    sno2.load_table = load
    try:
        sno2.train(data, CONFIG, trials, list(FOLD_SEEDS))
    finally:
        sno2.load_table = base


def groups(t):
    """Row masks. An outage is taken as no TEMPO cloud value either."""
    import numpy as np
    miss, use = t["no2_mean"].isna().to_numpy(), t["trop_mean_15km"].notna().to_numpy()
    nocloud = t["eff_cloud_fraction_mean"].isna().to_numpy()
    return {"target": miss & use, "all": np.ones(len(t), bool), "with_tempo": ~miss,
            "target_outage": miss & use & nocloud, "target_cloudy": miss & use & ~nocloud,
            "louisiana": t["site"].str.startswith("22-").to_numpy()}


def summary(y, preds, masks):
    """Pooled RMSE by group and peak-day bias, each the mean over fold seeds."""
    import numpy as np
    err = np.array(preds) - y
    out = {k: float(np.sqrt((err[:, m] ** 2).mean(axis=1)).mean()) for k, m in masks.items()
           if m.any()}
    return {**out, "peak_bias": float(err[:, y >= PEAK].mean())}


def day_interval(y, base, new, days, n=BOOT):
    """95% interval of the RMSE difference (new minus base), resampling whole days: sites share a
    day's weather, so its rows are not independent."""
    import numpy as np
    u, i = np.unique(days, return_inverse=True)
    sums = [np.array([np.bincount(i, (p - y) ** 2, len(u)) for p in preds]) for preds in (base, new)]
    count = np.bincount(i, minlength=len(u))
    pick = np.random.default_rng(0).integers(0, len(u), (n, len(u)))
    total = count[pick].sum(1)
    rm = [np.sqrt(s[:, pick].sum(2) / total).mean(0) for s in sums]
    return [float(v) for v in np.percentile(rm[1] - rm[0], [2.5, 97.5])]


def verdict(base, new, control, interval):
    gain, cgain = base["target"] - new["target"], base["target"] - control["target"]
    r = {"target_cut": 1 - new["target"] / base["target"],
         "target_3pct": new["target"] <= (1 - TARGET_CUT) * base["target"],
         "interval_below_zero": interval[1] < 0,
         "all_not_worse": new["all"] <= base["all"],
         "control_gains_less_than_half": gain > 0 and cgain < CONTROL_SHARE * gain}
    r["pass"] = all(r[k] for k in ("target_3pct", "interval_below_zero", "all_not_worse",
                                   "control_gains_less_than_half"))
    return r


def score(data, baseline, max_drift):
    import numpy as np
    import pandas as pd
    res = Path(data) / "results"
    pS = json.loads((Path(baseline) / "S_params.json").read_text())["params"]
    new = json.loads((res / f"{CONFIG}.json").read_text())
    if sorted(new["seeds"]) != [str(s) for s in FOLD_SEEDS] or new["trials"] < 100:
        sno2.die(f"{CONFIG}.json is not a full run (100 trials, fold seeds 1-5)")
    t, feats = sno2.load_table(data, "S")
    tt = with_tropomi(data, t)
    masks = groups(tt)
    tm = masks["target"]
    if tm.sum() < TARGET_ROWS_MIN:
        sno2.die(f"test void: only {tm.sum()} target rows")

    def recorded(folder, config, seed):
        r = pd.read_csv(Path(folder) / f"{config}_oof_seed{seed}.csv")
        if list(r["site"]) != list(t["site"]) or list(r["date"]) != list(t["date"]):
            sno2.die(f"{config} predictions are not on table_S's rows")
        return r["pred"].to_numpy()

    rerun = [sno2.oof_predict(t, feats, pS, sno2.folds(t, s)) for s in FOLD_SEEDS]
    drift = float(np.sqrt(np.mean((rerun[0] - recorded(baseline, "S", 1)) ** 2)))
    if drift > max_drift:
        sno2.die(f"test void: config S does not reproduce the recorded baseline (RMS difference "
                 f"{drift:.2f} ppb): check that the tables are the GEOS-CF v2 ones")
    cols, y = feats + TROP_COLS, t["y"].to_numpy()
    mine = [recorded(res, CONFIG, s) for s in FOLD_SEEDS]
    shuf = with_tropomi(data, t, "tropomi_shuffled.csv")
    ctrl = [sno2.oof_predict(shuf, cols, new["params"], sno2.folds(t, s)) for s in FOLD_SEEDS]
    base, ours, control = (summary(y, p, masks) for p in (rerun, mine, ctrl))
    interval = day_interval(y[tm], [p[tm] for p in rerun], [p[tm] for p in mine],
                            t["date"].to_numpy()[tm])

    fit, roads = sno2_traffic.seeded_predictions, sno2_traffic.near_road_scores
    tp, _ = sno2.load_table(data, "P")
    nr = tp[tp["near_road"] == 1].reset_index(drop=True)
    late = (t["date"] >= "2025").to_numpy()
    held = {k: v[late] for k, v in masks.items() if k in ("target", "all")}
    out = {"config": CONFIG, "baseline_drift": drift,
           "rows": {k: int(m.sum()) for k, m in masks.items()}, "target_days":
           int(t.loc[tm, "date"].nunique()), "S": base, CONFIG: ours, "control_shuffled": control,
           "target_difference_95": interval,
           "near_road_rmse": {"S": roads(nr, fit(t, nr, feats, pS))["rmse"],
                              CONFIG: roads(nr, fit(tt, with_tropomi(data, nr), cols,
                                                    new["params"]))["rmse"]},
           "train_before_2025_test_2025": {
               "S": summary(y[late], fit(t[~late], t[late], feats, pS), held),
               CONFIG: summary(y[late], fit(tt[~late], tt[late], cols, new["params"]), held)},
           **verdict(base, ours, control, interval)}
    (res / f"{CONFIG}_verdict.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("pass rule: PASSED" if out["pass"] else "pass rule: FAILED (UNVALIDATED; config S stays)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, hlp in (("download", "TROPOMI orbit windows, about 4.6 GB read for the full period"),
                      ("features", "TROPOMI features for every station-day, and the shuffled control"),
                      ("train", "tune and cross-validate config S plus TROPOMI"),
                      ("score", "apply the pass rule")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--data", required=True)
        if name in ("download", "features"):
            p.add_argument("--raw", required=True)
        if name == "download":
            p.add_argument("--workers", type=int, default=12)
            p.add_argument("--max-gb", type=float, default=5.5)
        if name == "train":
            p.add_argument("--trials", type=int, default=100)
        if name == "score":
            p.add_argument("--baseline", required=True, help="results folder of the recorded S run")
            # LightGBM predictions move by about 0.8 ppb RMS when inputs change by one part in 1e9, as
            # they can between machines; a table built from GEOS-CF v1 differs by about 1.7.
            p.add_argument("--max-drift", type=float, default=1.0,
                           help="largest accepted RMS difference (ppb) from the recorded baseline")
    a = ap.parse_args()
    if a.cmd == "download":
        download(a.data, a.raw, a.workers, a.max_gb)
    elif a.cmd == "features":
        features(a.data, a.raw)
    elif a.cmd == "train":
        train(a.data, a.trials)
    else:
        score(a.data, a.baseline, a.max_drift)


if __name__ == "__main__":
    main()
