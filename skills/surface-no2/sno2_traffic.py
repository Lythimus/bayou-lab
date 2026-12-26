"""Candidate traffic-volume (AADT) inputs for the surface-no2 model, tested against config S.

Kept apart from sno2.py so the shipped model is unaffected unless the pass rule holds.

Subcommands: fetch | train | score. DATA is a surface-no2 data folder with GEOS-CF v2 tables.
Source: FHWA Highway Performance Monitoring System, 2024 national layer (no key).
"""
import argparse
import csv
import json
import math
import subprocess
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sno2  # noqa: E402

HPMS = ("https://services.arcgis.com/xOi1kZaI0eWDREZv/arcgis/rest/services/"
        "HPMS_National_2024_FullJoin_FHWA/FeatureServer/0/query")
CONFIG = "S-traffic"
TRAFFIC_COLS = ["vkt_cell", "vkt_1km", "vkt_5km", "truck_vkt_1km", "dist_aadt50k_km"]
# One-way and two-way mainline. Ramps (4) are left out: some carry the adjoining freeway's count.
MAINLINE = (1, 2)
# Local streets (class 7) are counted in Louisiana but mostly not in Texas, so using them would make
# the features mean different things in the two states.
CLASSES = (1, 2, 3, 4, 5, 6)
# Truck counts are near-complete in both states only for interstates, freeways and principal arterials.
TRUCK_CLASSES = (1, 2, 3)
BUSY = 50000
BUSY_CAP_KM = 25.0      # a cell with no such road this close gets the cap
KM_LAT = 111.32
SEARCH_KM = (5.0, 12.0, BUSY_CAP_KM)
PAGE = 2000

# Pass rule approved by the user 2026-12-26, before any traffic value was compared with NO2.
NEAR_ROAD_MAX = 9.41    # ppb: 10% below config S's 10.46
NEAR_ROAD_CUT = 0.10
SITES_MIN = 6           # of the 8 near-road sites
OTHER_MAX = 5.99        # ppb: config S's 5.961 plus 0.5%
MODEL_SEEDS = (1, 2, 3, 4, 5)
FOLD_SEEDS = (1, 2, 3, 4, 5)


# ---------------------------------------------------------------- geometry, km from the cell centre

def to_km(path, la, lo):
    kx = KM_LAT * math.cos(math.radians(la))
    return [((p[0] - lo) * kx, (p[1] - la) * KM_LAT) for p in path]


def length_in_circle(a, b, r):
    dx, dy = b[0] - a[0], b[1] - a[1]
    A = dx * dx + dy * dy
    if A == 0:
        return 0.0
    B = a[0] * dx + a[1] * dy
    disc = B * B - A * (a[0] ** 2 + a[1] ** 2 - r * r)
    if disc <= 0:
        return 0.0
    q = math.sqrt(disc)
    return max(0.0, min(1.0, (-B + q) / A) - max(0.0, (-B - q) / A)) * math.sqrt(A)


def length_in_box(a, b, hx, hy):
    t0, t1 = 0.0, 1.0
    for p, d, h in ((a[0], b[0] - a[0], hx), (a[1], b[1] - a[1], hy)):
        if d == 0:
            if abs(p) > h:
                return 0.0
            continue
        lo, hi = sorted(((-h - p) / d, (h - p) / d))
        t0, t1 = max(t0, lo), min(t1, hi)
    return max(0.0, t1 - t0) * math.hypot(b[0] - a[0], b[1] - a[1])


def distance(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    A = dx * dx + dy * dy
    t = 0.0 if A == 0 else max(0.0, min(1.0, -(a[0] * dx + a[1] * dy) / A))
    return math.hypot(a[0] + t * dx, a[1] + t * dy)


def traffic_features(la, lo, near, busy):
    """(feature dict, coverage dict) for the cell centred on la, lo.

    near: segments around the cell; busy: segments with AADT >= BUSY within BUSY_CAP_KM. Both are
    ArcGIS features in lon/lat. Coverage is the share of eligible road length within 5 km that has a
    count, and of class 1-3 length within 1 km that has truck counts."""
    hx = sno2.RES / 2 * KM_LAT * math.cos(math.radians(la))
    hy = sno2.RES / 2 * KM_LAT
    out = dict.fromkeys(TRAFFIC_COLS, 0.0)
    len_all = len_counted = truck_all = truck_counted = 0.0
    for f in near:
        at = f["attributes"]
        if at["FACILITY_TYPE"] not in MAINLINE or at["F_SYSTEM"] not in CLASSES:
            continue
        cell = one = five = 0.0
        for path in f.get("geometry", {}).get("paths", []):
            pts = to_km(path, la, lo)
            for a, b in zip(pts, pts[1:]):
                cell += length_in_box(a, b, hx, hy)
                one += length_in_circle(a, b, 1.0)
                five += length_in_circle(a, b, 5.0)
        len_all += five
        n = at["AADT"]
        if n:
            len_counted += five
            out["vkt_cell"] += n * cell
            out["vkt_1km"] += n * one
            out["vkt_5km"] += n * five
        if at["F_SYSTEM"] in TRUCK_CLASSES:
            truck_all += one
            su, co = at["AADT_SINGLE_UNIT"], at["AADT_COMBINATION"]
            if su is not None and co is not None:
                truck_counted += one
                out["truck_vkt_1km"] += (su + co) * one
    if truck_all and not truck_counted:
        out["truck_vkt_1km"] = float("nan")     # major roads here, but nobody counted their trucks
    d = BUSY_CAP_KM
    for f in busy:
        at = f["attributes"]
        if at["FACILITY_TYPE"] not in MAINLINE or (at["AADT"] or 0) < BUSY:
            continue
        for path in f.get("geometry", {}).get("paths", []):
            pts = to_km(path, la, lo)
            d = min([d] + [distance(a, b) for a, b in zip(pts, pts[1:])])
    out["dist_aadt50k_km"] = d
    share = lambda x, y: x / y if y else float("nan")
    return out, {"counted_5km": share(len_counted, len_all),
                 "truck_counted_1km": share(truck_counted, truck_all)}


# ---------------------------------------------------------------- download

def query(params, tries=3):
    # curl, not urllib: it uses the system trust store, which some networks' TLS needs.
    url = HPMS + "?" + urllib.parse.urlencode({**params, "f": "json"})
    msg = ""
    for _ in range(tries):
        r = subprocess.run(["curl", "-sS", "--compressed", "-m", "60", "-A", sno2.UA["User-Agent"], url],
                           capture_output=True, text=True)
        try:
            d = json.loads(r.stdout)
        except ValueError:
            msg = r.stderr or r.stdout[:200]
            continue
        if "error" not in d:
            return d
        msg = str(d["error"])
    sno2.die(f"HPMS query failed after {tries} tries: {msg}")


def segments(la, lo, km, where):
    """Every matching segment in the box reaching km from la, lo. Pages until the server has no more."""
    dy = km / KM_LAT
    dx = dy / math.cos(math.radians(la))
    q = {"where": where, "geometry": f"{lo - dx},{la - dy},{lo + dx},{la + dy}",
         "geometryType": "esriGeometryEnvelope", "inSR": 4326, "outSR": 4326,
         "spatialRel": "esriSpatialRelIntersects", "orderByFields": "OBJECTID",
         "outFields": "OBJECTID,F_SYSTEM,FACILITY_TYPE,AADT,AADT_SINGLE_UNIT,AADT_COMBINATION",
         "maxAllowableOffset": 0.00005, "geometryPrecision": 6, "resultRecordCount": PAGE}
    out = []
    while True:
        d = query({**q, "resultOffset": len(out)})
        out += d["features"]
        if not d.get("exceededTransferLimit"):
            break
        if not d["features"]:
            sno2.die("HPMS paging stalled: the server reported more segments but returned none")
    if len({f["attributes"]["OBJECTID"] for f in out}) != len(out):
        sno2.die("HPMS paging returned a segment twice")
    return out


def cell_segments(cache, i, j):
    p = Path(cache) / f"{i}_{j}.json"
    if p.exists():
        d = json.loads(p.read_text())
        return d["near"], d["busy"]
    la, lo = sno2.cell_centre(i, j)
    where = (f"FACILITY_TYPE IN ({','.join(map(str, MAINLINE))}) "
             f"AND F_SYSTEM IN ({','.join(map(str, CLASSES))})")
    # The server times out when asked to filter by AADT over a wide box, so the filter runs here and
    # the box widens only until the nearest busy road lies inside it, when no nearer one can be missed.
    for km in SEARCH_KM:
        found = segments(la, lo, km, where)
        if km == SEARCH_KM[0]:
            near = found
        busy = [f for f in found if (f["attributes"]["AADT"] or 0) >= BUSY]
        if traffic_features(la, lo, [], busy)[0]["dist_aadt50k_km"] <= km:
            break
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps({"near": near, "busy": busy}))
    tmp.replace(p)
    return near, busy


def fetch(data):
    d = Path(data) / "static"
    sites = sno2.read_sites(data)

    def one(s):
        near, busy = cell_segments(d / "hpms2024", s["cell_i"], s["cell_j"])
        return traffic_features(*sno2.cell_centre(s["cell_i"], s["cell_j"]), near, busy)

    with ThreadPoolExecutor(6) as ex:
        got = list(ex.map(one, sites))
    cov = ["counted_5km", "truck_counted_1km"]
    with open(d / "traffic.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site"] + TRAFFIC_COLS + cov)
        for s, (v, c) in zip(sites, got):
            w.writerow([s["site"]] + [f"{v[k]:.6g}" for k in TRAFFIC_COLS] + [f"{c[k]:.4f}" for k in cov])
    for st in sorted({s["state"] for s in sites}):
        for k in cov:
            x = sorted(c[k] for s, (_, c) in zip(sites, got) if s["state"] == st and math.isfinite(c[k]))
            if x:
                print(f"{st} {k}: median {x[len(x) // 2]:.2f}, lowest {x[0]:.2f} ({len(x)} sites)")
    print(f"traffic: {len(sites)} sites -> {d / 'traffic.csv'}")


# ---------------------------------------------------------------- training and the pass rule

def with_traffic(data, t):
    tr = sno2.read_keyed(Path(data) / "static" / "traffic.csv")
    missing = sorted(set(t["site"]) - {k[0] for k in tr})
    if missing:
        sno2.die(f"no traffic row for {missing}; run fetch")
    t = t.copy()
    for c in TRAFFIC_COLS:
        t[c] = t["site"].map(lambda s, c=c: float(tr[(s,)][c]))
    return t


def train(data, trials):
    base = sno2.load_table

    def load(d, config):
        t, feats = base(d, "S" if config == CONFIG else config)
        return (with_traffic(d, t), feats + TRAFFIC_COLS) if config == CONFIG else (t, feats)

    # sno2.train reads its table through this name; everything else (folds, tuning, seeds) is unchanged.
    sno2.load_table = load
    try:
        sno2.train(data, CONFIG, trials, list(FOLD_SEEDS))
    finally:
        sno2.load_table = base


def seeded_predictions(tr, te, feats, params):
    import numpy as np
    out = []
    for sd in MODEL_SEEDS:
        m = sno2.lgb_model(params).set_params(random_state=sd)
        out.append(m.fit(tr[feats], tr["y"]).predict(te[feats]))
    return np.array(out)


def near_road_scores(te, preds):
    """RMSE pooled over near-road rows, and per site, each the mean over model seeds."""
    import numpy as np
    err2 = (preds - te["y"].to_numpy()) ** 2
    sites = te["site"].to_numpy()
    return {"rmse": float(np.sqrt(err2.mean(axis=1)).mean()),
            "by_site": {s: float(np.sqrt(err2[:, sites == s].mean(axis=1)).mean())
                        for s in sorted(set(sites))}}


def verdict(base, new, other_rmse):
    """The three parts of the pass rule. The 10% cut must hold against the recorded config S and
    against S as rerun here, so a baseline that reruns worse cannot make the test easier."""
    better = sum(new["by_site"][s] < base["by_site"][s] for s in base["by_site"])
    r = {"near_road_10pct": new["rmse"] <= NEAR_ROAD_MAX
         and new["rmse"] <= (1 - NEAR_ROAD_CUT) * base["rmse"],
         "sites_improved": better, "near_road_sites": better >= SITES_MIN,
         "others_not_worse": other_rmse <= OTHER_MAX}
    r["pass"] = r["near_road_10pct"] and r["near_road_sites"] and r["others_not_worse"]
    return r


def baseline_drift(data, results, params):
    """RMS difference between fold seed 1 predictions of S rerun on this table and the recorded ones.
    Large when the table is not the one the baseline was made from (GEOS-CF v1, say)."""
    import numpy as np
    import pandas as pd
    t, feats = sno2.load_table(data, "S")
    ref = pd.read_csv(Path(results) / "S_oof_seed1.csv")
    if list(ref["site"]) != list(t["site"]) or list(ref["date"]) != list(t["date"]):
        sno2.die("table_S rows differ from the recorded baseline's")
    p = sno2.oof_predict(t, feats, params, sno2.folds(t, 1))
    return float(np.sqrt(np.mean((p - ref["pred"].to_numpy()) ** 2)))


def score(data, baseline, max_drift):
    res = Path(data) / "results"
    pS = json.loads((Path(baseline) / "S_params.json").read_text())["params"]
    new = json.loads((res / f"{CONFIG}.json").read_text())
    if sorted(new["seeds"]) != [str(s) for s in FOLD_SEEDS] or new["trials"] < 100:
        sno2.die(f"{CONFIG}.json is not a full run (100 trials, fold seeds 1-5)")
    drift = baseline_drift(data, baseline, pS)
    if drift > max_drift:
        sno2.die(f"config S does not reproduce the recorded baseline (RMS difference {drift:.2f} ppb): "
                 "check that the tables are the GEOS-CF v2 ones")
    t, feats = sno2.load_table(data, "S")
    tp, _ = sno2.load_table(data, "P")
    nr = tp[tp["near_road"] == 1].reset_index(drop=True)
    base = near_road_scores(nr, seeded_predictions(t, nr, feats, pS))
    ours = near_road_scores(nr, seeded_predictions(with_traffic(data, t), with_traffic(data, nr),
                                                   feats + TRAFFIC_COLS, new["params"]))
    out = {"config": CONFIG, "baseline_drift": drift, "S": base, CONFIG: ours,
           "others_rmse": new["rmse_mean"], **verdict(base, ours, new["rmse_mean"])}
    # Reported, not gated: near-road sites in training, scored out of fold with config P's settings.
    pP = json.loads((Path(baseline) / "P_params.json").read_text())["params"]
    tpt, near = with_traffic(data, tp), (tp["near_road"] == 1).to_numpy()
    for name, tab, cols in (("P", tp, feats), ("P-traffic", tpt, feats + TRAFFIC_COLS)):
        r = [sno2.oof_predict(tab, cols, pP, sno2.folds(tab, s)) for s in FOLD_SEEDS]
        out[f"{name}_near_road_oof_rmse"] = sum(
            sno2.metrics(tab[near].reset_index(drop=True), p[near])["rmse"] for p in r) / len(r)
    (res / f"{CONFIG}_verdict.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("pass rule: PASSED" if out["pass"] else "pass rule: FAILED (UNVALIDATED; config S stays)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, hlp in (("fetch", "road segments and features at every site"),
                      ("train", "tune and cross-validate config S plus traffic"),
                      ("score", "apply the pass rule")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--data", required=True)
        if name == "train":
            p.add_argument("--trials", type=int, default=100)
        if name == "score":
            p.add_argument("--baseline", required=True, help="results folder of the recorded S and P runs")
            # LightGBM predictions move by about 0.8 ppb RMS when inputs change by one part in 1e9, as
            # they can between machines; a table built from GEOS-CF v1 differs by about 1.7.
            p.add_argument("--max-drift", type=float, default=1.0,
                           help="largest accepted RMS difference (ppb) from the recorded baseline")
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.data)
    elif a.cmd == "train":
        train(a.data, a.trials)
    else:
        score(a.data, a.baseline, a.max_drift)


if __name__ == "__main__":
    main()
