"""Daily maximum 8-hour ozone: a model given the day's nearby monitors, tested against plain interpolation.

Kept apart from sno2.py so the NO2 model is unaffected.

Subcommands: sites | fetch | table | baseline | train | score. DATA holds downloads and can be on a network
share; WORK holds the table, tuning and results and must be a local disk (SQLite).
"""
import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "scripts"))
import sno2  # noqa: E402

NEIGHBOUR = ["o3_idw", "o3_nearest", "o3_nearest_km", "o3_krige"]
GEOS = ["geos_o3_mda8"] + [f for f in sno2.GCF2_FEATS if f != "geos_o3"] + ["zpbl_afternoon"]
WIND = ["u", "v", "th_to", "divergence", "vorticity"]
FEATS = sno2.GRIDMET_FEATS + WIND + sno2.TIME_FEATS + GEOS + sno2.STATIC_COLS + sno2.AEF_FEATS
CONFIG = "O"
FOLD_SEEDS = (1, 2, 3, 4, 5)
BLOCK_KM = 50.0
POWERS = (1, 1.5, 2, 2.5, 3, 4)
RANGES_KM = (50, 100, 200, 400, 800)
NUGGETS = (.01, .05, .1, .2)
MAX_DOWNLOAD = 500e6

# Pass rule approved by the user 2026-12-27, before any model input was compared with ozone.
CUT = 0.10
HIGH = 70.0             # ppb: the 2015 standard's level
SITES_MIN, ROWS_MIN = 75, 50000


# ---------------------------------------------------------------- monitors

def clean(r):
    """One row per site and day. EPA's 'Excluded' rows drop hours a state blamed on an exceptional event;
    where a day has both versions, the one with every measured hour is kept."""
    r = r[r["Latitude"].between(sno2.S, sno2.N, inclusive="left")
          & r["Longitude"].between(sno2.W, sno2.E, inclusive="left")
          & r["Date Local"].between(sno2.START.isoformat(), sno2.END.isoformat())
          & (r["Observation Percent"] >= 75)].copy()
    r["site"] = [f"{int(a):02d}-{int(b):03d}-{int(c):04d}"
                 for a, b, c in zip(r["State Code"], r["County Code"], r["Site Num"])]
    r["y"] = (r["1st Max Value"] * 1000).round(3)
    r["date"], r["cut"] = r["Date Local"], r["Event Type"] == "Excluded"
    return (r.sort_values(["site", "date", "POC", "cut"]).drop_duplicates(["site", "date"])
            .reset_index(drop=True))


def sites(data):
    import pandas as pd
    d = Path(data) / "aqs"
    cols = ["State Code", "County Code", "Site Num", "POC", "Latitude", "Longitude", "State Name",
            "County Name", "Date Local", "Event Type", "Observation Percent", "1st Max Value"]
    for y in (2023, 2024, 2025):
        sno2.http_get(f"{sno2.AQS}daily_44201_{y}.zip", d / f"daily_44201_{y}.zip")
    t = clean(pd.concat([pd.read_csv(d / f"daily_44201_{y}.zip", usecols=cols, low_memory=False)
                         for y in (2023, 2024, 2025)]))
    t[["site", "date", "y"]].to_csv(d / "daily_max.csv", index=False)
    g = t.groupby("site").agg(lat=("Latitude", "first"), lon=("Longitude", "first"),
                              state=("State Name", "first"), county=("County Name", "first"),
                              days=("y", "size")).reset_index()
    ij = [sno2.cell_index(a, b) for a, b in zip(g["lat"], g["lon"])]
    # sno2.read_sites needs the column; ozone sites are not screened for roads.
    g["near_road"], g["cell_i"], g["cell_j"] = 0, [i for i, _ in ij], [j for _, j in ij]
    g.to_csv(d / "sites.csv", index=False)
    print(f"sites: {len(g)}, site-days {len(t)}, above {HIGH:.0f} ppb {(t['y'] > HIGH).sum()}")


def fetch(data):
    ss, tiles = sno2.read_sites(data), sno2.aef_index(data)
    need = set()
    for s in ss:
        la, lo = sno2.S + s["cell_i"] * sno2.RES, sno2.W + s["cell_j"] * sno2.RES
        for t in sno2.aef_tiles_for((la, la + sno2.RES, lo, lo + sno2.RES), tiles):
            need.add(f"{t['utm_zone']}_{Path(t['path']).stem}.npz")
    have = Path(data) / "aef" / f"ovr{sno2.AEF_OVR}"
    new = [n for n in need if not (have / n).exists()]
    est = len(new) * sno2.AEF_TILE_BYTES + len(ss) * (19e6 / 59 + 10e6 / 59)
    print(f"fetch: {len(ss)} sites, {len(new)} new AlphaEarth tiles, about {est / 1e6:.0f} MB", flush=True)
    if est > MAX_DOWNLOAD:
        sno2.die("over the agreed 500 MB")
    sno2.fetch_gridmet(data, workers=6)
    sno2.fetch_static(data)
    sno2.fetch_aef(data)


# ---------------------------------------------------------------- inputs

def mda8(h):
    """Highest 8-hour mean over windows starting 07:00 to 23:00 local standard time, as EPA's 2015 standard
    counts it. h: hourly values from 00:00, at least 31 of them, hours first."""
    import numpy as np
    c = np.cumsum(np.concatenate([np.zeros((1,) + h.shape[1:]), h]), axis=0)
    return ((c[15:32] - c[7:24]) / 8).max(axis=0)


def geos(blocks):
    """{feature: (day, lat, lon)} from the hourly GEOS-CF v2 blocks."""
    import numpy as np
    days = list(sno2.daterange(sno2.START, sno2.END + dt.timedelta(days=1)))

    def read(d):
        with np.load(Path(blocks) / f"{d.isoformat()}.npz") as z:
            return {f: np.where(z[f] > 1e14, np.nan, z[f]) * sno2.GCF2_VARS[f][2] for f in sno2.GCF2_FEATS}
    with ThreadPoolExecutor(16) as ex:
        h = list(ex.map(read, days))
    out = {f: np.stack([x[f].mean(0) for x in h[:-1]]) for f in GEOS if f in sno2.GCF2_VARS}
    out["geos_o3_mda8"] = np.stack([mda8(np.concatenate([a["geos_o3"], b["geos_o3"][:7]]))
                                    for a, b in zip(h, h[1:])])
    out["zpbl_afternoon"] = np.stack([x["ZPBL"][12:18].mean(0) for x in h[:-1]])
    return days[:-1], out


def bilinear(g, lat, lon, la, lo):
    import numpy as np
    fi, fj = np.interp(la, lat, np.arange(len(lat))), np.interp(lo, lon, np.arange(len(lon)))
    i, j = min(int(fi), len(lat) - 2), min(int(fj), len(lon) - 2)
    y, x = fi - i, fj - j
    return ((1 - y) * (1 - x) * g[:, i, j] + (1 - y) * x * g[:, i, j + 1]
            + y * (1 - x) * g[:, i + 1, j] + y * x * g[:, i + 1, j + 1])


def table(data, work, blocks):
    import numpy as np
    import pandas as pd
    d = Path(data)
    t = pd.read_csv(d / "aqs" / "daily_max.csv")
    ss = sno2.read_sites(data)
    days, g = geos(blocks)
    lat, lon = sno2.gcf_axes()
    ds = [x.isoformat() for x in days]

    def one(s):
        la, lo = sno2.cell_centre(s["cell_i"], s["cell_j"])
        m = pd.DataFrame.from_dict(sno2.gridmet_site(d / "gridmet" / s["site"], la, lo), orient="index")
        m = m.reindex(ds)
        th = np.radians(m["th"])
        m["u"], m["v"], m["th_to"] = -m["vs"] * np.sin(th), -m["vs"] * np.cos(th), (m["th"] + 180) % 360
        for f in GEOS:
            m[f] = bilinear(g[f], lat, lon, la, lo)
        return m.assign(site=s["site"], state=s["state"], lat=s["lat"], lon=s["lon"]).rename_axis("date").reset_index()
    x = pd.concat([one(s) for s in ss])
    when = pd.to_datetime(x["date"])
    for name, v, n in (("month", when.dt.month, 12), ("day", when.dt.dayofyear, 365.25)):
        x[f"{name}_sin"], x[f"{name}_cos"] = np.sin(2 * np.pi * v / n), np.cos(2 * np.pi * v / n)
    for part in ("static", "aef"):
        x = x.merge(pd.read_csv(d / part / "sites.csv"), on="site", validate="many_to_one")
    t = t.merge(x, on=["site", "date"], how="left", validate="one_to_one").sort_values(["site", "date"])
    if t["state"].isna().any():
        sno2.die("some site-days have no inputs")
    Path(work).mkdir(parents=True, exist_ok=True)
    t[["site", "date", "state", "lat", "lon", "y"] + FEATS].to_csv(Path(work) / "table_O.csv", index=False,
                                                                    float_format="%.7g")
    blank = t[FEATS].isna().mean()
    print(f"table: {len(t)} rows, {t['site'].nunique()} sites, {len(FEATS)} inputs plus {len(NEIGHBOUR)} from "
          f"neighbours; blank: {blank[blank > 0].round(3).to_dict() or 'none'}")


# ---------------------------------------------------------------- interpolation

def distances(la, lo):
    import numpy as np
    la, lo = np.radians(np.asarray(la)), np.radians(np.asarray(lo))
    a = (np.sin((la[:, None] - la) / 2) ** 2
         + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))


def neighbours(Y, K, train, power):
    """(inverse-distance mean, nearest value, its distance), each day x site, from training sites that
    reported that day. A site is never its own neighbour. Blank where no other site reported."""
    import numpy as np
    w = 1 / np.maximum(K, 1.0) ** power
    np.fill_diagonal(w, 0)
    w[:, ~train] = 0
    ok = np.isfinite(Y)
    with np.errstate(invalid="ignore", divide="ignore"):
        idw = (np.where(ok, Y, 0) @ w.T) / (ok.astype(float) @ w.T)
    near, dist = np.full(Y.shape, np.nan), np.full(Y.shape, np.nan)
    rows = np.arange(len(Y))
    for s in range(Y.shape[1]):
        order = np.array([j for j in np.argsort(K[s]) if j != s and train[j]])
        first = ok[:, order].argmax(1)
        hit = ok[rows, order[first]]
        near[hit, s] = Y[rows, order[first]][hit]
        dist[hit, s] = K[s][order[first]][hit]
    return idw, near, dist


def krige(Y, K, train, range_km, nugget):
    """Ordinary kriging of each day's values, exponential covariance: held-out sites from every reporting
    training site, and each training site from the others. Days with the same reporting sites share one solve."""
    import numpy as np
    C = np.exp(-K / range_km)
    out = np.full(Y.shape, np.nan)
    use = np.isfinite(Y) & train
    pats, inv = np.unique(use, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    held = np.flatnonzero(~train)
    for p, pat in enumerate(pats):
        s = np.flatnonzero(pat)
        if not len(s):
            continue
        A = np.ones((len(s) + 1, len(s) + 1))
        A[:-1, :-1] = C[np.ix_(s, s)] + nugget * np.eye(len(s))
        A[-1, -1] = 0
        b = np.vstack([C[np.ix_(s, held)], np.ones(len(held))])
        Ai = np.linalg.inv(A)
        d = np.flatnonzero(inv == p)
        z = Y[np.ix_(d, s)]
        out[np.ix_(d, held)] = z @ (Ai @ b)[:-1]
        if len(s) > 1:
            # Leave-one-out kriging in closed form: value minus (A^-1 z)_i / (A^-1)_ii.
            out[np.ix_(d, s)] = z - (z @ Ai[:-1, :-1]) / np.diag(Ai)[:-1]
    return out


def blocks(la, lo):
    """Group label per site: chains of sites less than BLOCK_KM apart share a group."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    return fcluster(linkage(squareform(distances(la, lo), checks=False), "single"), BLOCK_KM, "distance")


class Panel:
    """The table's ozone as day x site, and the way back to its rows."""

    def __init__(self, t):
        import numpy as np
        g = t.groupby("site")[["lat", "lon", "state"]].first()
        self.names = g.index.to_numpy()
        self.K = distances(g["lat"], g["lon"])
        self.block = blocks(g["lat"], g["lon"])
        self.s = g.index.get_indexer(t["site"])
        ds, self.d = np.unique(t["date"], return_inverse=True)
        self.Y = np.full((len(ds), len(g)), np.nan)
        self.Y[self.d, self.s] = t["y"]

    def training(self, tr):
        import numpy as np
        m = np.zeros(len(self.names), bool)
        m[np.unique(self.s[tr])] = True
        return m

    def inputs(self, tr, base, Y=None):
        import numpy as np
        Y, train = self.Y if Y is None else Y, self.training(tr)
        a = neighbours(Y, self.K, train, base["idw_power"]) + (krige(Y, self.K, train, *base["krige_args"]),)
        return np.column_stack([x[self.d, self.s] for x in a])


def block_folds(t, panel, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    return list(cv.split(t, t["state"], groups=panel.block[panel.s]))


def interpolate(panel, fl, method, *args):
    """Held-out predictions for every table row."""
    import numpy as np
    out = np.full(len(panel.s), np.nan)
    for tr, te in fl:
        train = panel.training(tr)
        a = (neighbours(panel.Y, panel.K, train, *args)[0] if method == "idw"
             else krige(panel.Y, panel.K, train, *args))
        out[te] = a[panel.d[te], panel.s[te]]
    return out


def rmse(y, p):
    import numpy as np
    return float(np.sqrt(np.mean((p - y) ** 2)))


def load(work):
    import pandas as pd
    return pd.read_csv(Path(work) / "table_O.csv")


def baseline(work):
    import warnings
    t = load(work)
    p, y = Panel(t), t["y"].to_numpy()
    warnings.filterwarnings("ignore", message="The least populated class")
    fl = sno2.folds(t, 0)
    todo = [("idw", (q,)) for q in POWERS] + [("krige", (r, n)) for r in RANGES_KM for n in NUGGETS]
    got = {(m, a): rmse(y, interpolate(p, fl, m, *a)) for m, a in todo}
    best = min(got, key=got.get)
    power, kr = (min((k for k in got if k[0] == m), key=got.get)[1] for m in ("idw", "krige"))
    power = power[0]
    res = Path(work) / "results"
    res.mkdir(exist_ok=True)
    (res / "baseline.json").write_text(json.dumps(
        {"method": best[0], "args": best[1], "rmse_seed0": got[best], "idw_power": power,
         "krige_args": kr,
         "all": {f"{m} {a}": v for (m, a), v in got.items()}}, indent=1))
    print(f"baseline: {best[0]} {best[1]} RMSE {got[best]:.3f} on fold seed 0; best power {power} "
          f"{got['idw', (power,)]:.3f}")


# ---------------------------------------------------------------- the model

def _fit(X, nb, y, tr, te, params, kw):
    import numpy as np
    f = X if nb is None else np.hstack([X, nb])
    return te, sno2.lgb_model(params, n_jobs=1, **kw).fit(f[tr], y[tr]).predict(f[te])


def fold_inputs(panel, fl, base):
    return [panel.inputs(tr, base).astype("float32") for tr, _ in fl]


def oof(X, y, nbs, fl, params, **kw):
    import numpy as np
    from joblib import Parallel, delayed
    out = np.full(len(y), np.nan)
    for te, p in Parallel(n_jobs=min(len(fl), os.cpu_count() or 1))(
            delayed(_fit)(X, nb, y, tr, te, params, kw) for nb, (tr, te) in zip(nbs, fl)):
        out[te] = p
    return out


def arrays(t):
    return t[FEATS].to_numpy("float32"), t["y"].to_numpy(float)


def train(work, trials):
    import numpy as np
    import optuna
    t, res = load(work), Path(work) / "results"
    base = json.loads((res / "baseline.json").read_text())
    sno2.check_reshuffled(t, FOLD_SEEDS)
    p, (X, y) = Panel(t), arrays(t)
    fl = sno2.folds(t, 0)
    nbs = fold_inputs(p, fl, base)

    def objective(tr):
        q = {"n_estimators": tr.suggest_int("n_estimators", 300, 800),
             "num_leaves": tr.suggest_int("num_leaves", 20, 200),
             "learning_rate": tr.suggest_float("learning_rate", 0.01, 0.2, log=True),
             "subsample": tr.suggest_float("subsample", 0.7, 1.0),
             "colsample_bytree": tr.suggest_float("colsample_bytree", 0.6, 1.0),
             "min_child_samples": tr.suggest_int("min_child_samples", 5, 50),
             "reg_lambda": tr.suggest_float("reg_lambda", 0.01, 5.0, log=True)}
        t0 = time.time()
        v = rmse(y, oof(X, y, nbs, fl, q))
        print(f"{dt.datetime.now():%H:%M} trial {tr.number} {time.time() - t0:.0f} s", flush=True)
        return v
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    store = f"sqlite:///{(res / f'{CONFIG}_study.db').resolve()}"
    try:
        done = sum(x.state == optuna.trial.TrialState.COMPLETE
                   for x in optuna.load_study(study_name=CONFIG, storage=store).trials)
    except KeyError:
        done = 0
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=done),
                                study_name=CONFIG, load_if_exists=True, storage=store)
    if done < trials:
        study.optimize(objective, n_trials=trials - done)
    params = study.best_params
    for kind, make in (("site", lambda s: sno2.folds(t, s)), ("block", lambda s: block_folds(t, p, s))):
        for s in FOLD_SEEDS:
            f = make(s)
            pred = oof(X, y, fold_inputs(p, f, base), f, params)
            np.save(res / f"{CONFIG}_{kind}_seed{s}.npy", pred)
    (res / f"{CONFIG}_params.json").write_text(json.dumps(
        {"params": params, "trials": max(done, trials), "rows": len(t),
         "tuned_rmse_seed0": study.best_value}, indent=1))
    print("train: done", flush=True)


# ---------------------------------------------------------------- the pass rule

def leaks(panel, fl, base):
    """True if changing held-out ozone changes any input of any fold."""
    import numpy as np
    for tr, te in fl:
        Y = panel.Y.copy()
        Y[:, np.unique(panel.s[te])] += 1000
        if not np.array_equal(panel.inputs(tr, base), panel.inputs(tr, base, Y), equal_nan=True):
            return True
    return False


def site_interval(y, base, new, sites, n=2000):
    """95% interval of the RMSE difference (new minus base), resampling whole sites."""
    import numpy as np
    u, i = np.unique(sites, return_inverse=True)
    sums = [np.array([np.bincount(i, (p - y) ** 2, len(u)) for p in preds]) for preds in (base, new)]
    pick = np.random.default_rng(0).integers(0, len(u), (n, len(u)))
    total = np.bincount(i, minlength=len(u))[pick].sum(1)
    r = [np.sqrt(s[:, pick].sum(2) / total).mean(0) for s in sums]
    return [float(v) for v in np.percentile(r[1] - r[0], [2.5, 97.5])]


def verdict(base, new, interval, base_block, new_block):
    r = {"all_cut": 1 - new["all"] / base["all"],
         "1_all_10pct": new["all"] <= (1 - CUT) * base["all"],
         "2_interval_below_zero": interval[1] < 0,
         "3_over70_not_higher": new["over70"] <= base["over70"],
         "4_louisiana_not_higher": new["louisiana"] <= base["louisiana"],
         "5_blocks_lower": new_block < base_block}
    r["pass"] = all(v for k, v in r.items() if k[0].isdigit())
    return r


def summary(t, preds, masks):
    import numpy as np
    y, out = t["y"].to_numpy(), {}
    for k, m in masks.items():
        out[k] = float(np.mean([rmse(y[m], p[m]) for p in preds]))
    out["bias_over70"] = float(np.mean([(p - y)[masks["over70"]].mean() for p in preds]))
    r2 = []
    for p in preds:
        g = t.assign(p=p).groupby("site")[["y", "p"]].mean()
        r2.append(1 - ((g["y"] - g["p"]) ** 2).sum() / ((g["y"] - g["y"].mean()) ** 2).sum())
    return {**out, "site_mean_r2": float(np.mean(r2))}


def near_large_nox(t, raw):
    """Rows of sites with 500 t/yr or more of inventoried NOx within 5 km."""
    import sno2_nox
    src = sno2_nox.read_nei(raw)
    hit = []
    for s, g in t.groupby("site")[["lat", "lon"]].first().iterrows():
        near = sum(f["tons"] for f in src.values()
                   if math.hypot(*sno2_nox.km(g["lat"], g["lon"], f["lat"], f["lon"])) <= 5)
        if near >= 500:
            hit.append(s)
    return t["site"].isin(hit).to_numpy()


def score(work, nox_raw):
    import numpy as np
    t, res = load(work), Path(work) / "results"
    if t["site"].nunique() < SITES_MIN or len(t) < ROWS_MIN:
        sno2.die("test void: too few sites or site-days")
    cfg = json.loads((res / f"{CONFIG}_params.json").read_text())
    if cfg["trials"] < 100 or cfg["rows"] != len(t):
        sno2.die("not a full run (100 trials on this table)")
    base = json.loads((res / "baseline.json").read_text())
    p, (X, y) = Panel(t), arrays(t)
    site = [sno2.folds(t, s) for s in FOLD_SEEDS]
    block = [block_folds(t, p, s) for s in FOLD_SEEDS]
    if any(leaks(p, f, base) for f in site + block):
        sno2.die("test void: held-out ozone reaches an input")
    flat = [interpolate(p, f, base["method"], *base["args"]) for f in site]
    flat_b = [interpolate(p, f, base["method"], *base["args"]) for f in block]
    mine, mine_b = ([np.load(res / f"{CONFIG}_{k}_seed{s}.npy") for s in FOLD_SEEDS]
                    for k in ("site", "block"))
    if not all(np.isfinite(a).all() for a in flat + flat_b + mine + mine_b):
        sno2.die("some rows have no prediction")
    masks = {"all": np.ones(len(t), bool), "over70": y > HIGH,
             "louisiana": t["site"].str.startswith("22-").to_numpy()}
    if nox_raw:
        masks["near_large_nox"] = near_large_nox(t, nox_raw)
    a, b = summary(t, flat, masks), summary(t, mine, masks)
    ab, bb = summary(t, flat_b, masks), summary(t, mine_b, masks)
    interval = site_interval(y, flat, mine, t["site"].to_numpy())
    q, f1 = cfg["params"], site[0]
    nb1 = fold_inputs(p, f1, base)
    no_nb = oof(X, y, [None] * 10, f1, q)
    lo, hi = (oof(X, y, nb1, f1, q, objective="quantile", alpha=v) for v in (.05, .95))
    late = (t["date"] >= "2025").to_numpy()
    every = np.hstack([X, p.inputs(np.arange(len(t)), base)])
    m = sno2.lgb_model(q).fit(every[~late], y[~late])
    out = {"rows": {k: int(v.sum()) for k, v in masks.items()}, "sites": int(t["site"].nunique()),
           "baseline": {k: base[k] for k in ("method", "args")},
           "interpolation": a, "model": b, "per_seed": [[rmse(y, u), rmse(y, v)] for u, v in zip(flat, mine)],
           "difference_95": interval, "blocks": {"interpolation": ab, "model": bb},
           "reported": {
               "geos_cf_alone": rmse(y, t["geos_o3_mda8"].to_numpy()),
               "no_neighbours_seed1": rmse(y, no_nb),
               "interval90_coverage": float(np.mean((y >= lo) & (y <= hi))),
               "test_2025": {"model": rmse(y[late], m.predict(every[late])),
                             "interpolation": rmse(y[late], every[late, -1])}},
           **verdict(a, b, interval, ab["all"], bb["all"])}
    (res / f"{CONFIG}_verdict.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("pass rule: PASSED" if out["pass"] else "pass rule: FAILED (UNVALIDATED)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sites", "fetch", "table", "baseline", "train", "score"):
        q = sub.add_parser(name)
        if name in ("sites", "fetch", "table"):
            q.add_argument("--data", required=True)
        if name not in ("sites", "fetch"):
            q.add_argument("--work", required=True)
        if name == "table":
            q.add_argument("--blocks", required=True, help="folder of hourly GEOS-CF v2 day files")
        if name == "train":
            q.add_argument("--trials", type=int, default=100)
        if name == "score":
            q.add_argument("--nox-raw", help="folder holding the NEI zip, for the near-source row")
    a = ap.parse_args()
    {"sites": lambda: sites(a.data), "fetch": lambda: fetch(a.data),
     "table": lambda: table(a.data, a.work, a.blocks), "baseline": lambda: baseline(a.work),
     "train": lambda: train(a.work, a.trials), "score": lambda: score(a.work, a.nox_raw)}[a.cmd]()


if __name__ == "__main__":
    main()
