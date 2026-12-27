"""Candidate facility-NOx inputs for the surface-no2 model, tested against config S.

Kept apart from sno2.py so the shipped model is unaffected unless the pass rule holds.

Subcommands: download | features | train | score. DATA is a surface-no2 data folder with GEOS-CF v2
tables; RAW holds the EPA files (about 190 MB) and can be on a network share.
Sources: EPA 2023 National Emissions Inventory facility totals; EPA CAMPD daily unit emissions.
"""
import argparse
import csv
import io
import json
import math
import re
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "scripts"))
import sno2  # noqa: E402
import sno2_traffic  # noqa: E402

NEI_ZIP = "eis_report_38234_2023NEI_facility_summary_21jul2026.zip"
NEI_CSV = "emis_sum_fac_38234.csv"
NEI_URL = "https://gaftp.epa.gov/air/nei/2023/data_summaries/" + NEI_ZIP
CAMPD_URL = "https://api.epa.gov/easey/bulk-files/emissions/daily/state/"
PLANTS_URL = "https://api.epa.gov/easey/facilities-mgmt/facilities/attributes"
STATES = ("la", "tx", "ms", "ar", "ok")
YEARS = (2023, 2024, 2025)
NEI_YEAR = 2023

CONFIG = "S-nox"
NOX_COLS = ["nox_5km", "nox_20km", "dist_nox100_km", "nox_upwind", "egu_upwind"]
KM_LAT = 111.32
UPWIND_KM = 50.0
SIGMA_DEG = 30.0
D_MIN = 1.0             # km
WS_MIN = 1.0            # m/s
BIG_T, BIG_CAP_KM = 100.0, 25.0
MATCH_KM = 1.5
# Plants whose neighbour looks like the better match. St. Charles Power Station reports to the inventory
# as J. Wayne Leonard; Plaquemine Cogen is inside Dow, next to a tank terminal named Plaquemine.
SAME_PLANT = {"60926": "wayne leonard", "55419": "dow chemical"}
CHECK_T = 500.0         # matches this large are listed for checking by hand

# Pass rule approved by the user 2026-12-26, before any emissions value was compared with NO2.
# Non-near-road sites with 500 t/yr or more of NEI NOx within 5 km.
TARGET = ("22-005-0004", "22-019-0008", "22-033-0009", "22-121-0001", "48-029-0059", "48-113-0069",
          "48-201-0026", "48-201-0416", "48-201-1015", "48-201-1035", "48-245-0009", "48-349-1051",
          "48-361-1001")
TARGET_MAX = 6.39       # ppb: 5% below config S's 6.73
TARGET_CUT = 0.05
SITES_MIN = 10          # of the 13
OTHER_MAX = 5.70        # ppb: config S's 5.67 plus 0.5%
PEAK = 28.1             # ppb: highest 10% of station-days
FOLD_SEEDS = (1, 2, 3, 4, 5)


# ---------------------------------------------------------------- sources

def download(raw):
    import requests
    import bayou_creds
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)

    def get(job):
        name, url = job
        p = raw / name
        if p.exists():
            return
        tmp = p.with_suffix(".part")
        with requests.get(url, timeout=120, stream=True) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for c in r.iter_content(1 << 20):
                    fh.write(c)
        tmp.replace(p)

    names = [f"emissions-daily-{y}-{s}.csv" for y in YEARS for s in STATES]
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(get, [(NEI_ZIP, NEI_URL)] + [(n, CAMPD_URL + n) for n in names]))
    if not (raw / "plants.json").exists():
        key = bayou_creds.get("CAMPD_API_KEY") or "DEMO_KEY"
        plants = {}
        for y in YEARS:
            page = 1
            while True:
                r = requests.get(PLANTS_URL, timeout=120, headers={"x-api-key": key}, params={
                    "year": y, "stateCode": "|".join(s.upper() for s in STATES),
                    "page": page, "perPage": 500})
                r.raise_for_status()
                items = r.json()
                items = items["items"] if isinstance(items, dict) else items
                for x in items:
                    if x["latitude"] and x["longitude"]:
                        plants[str(x["facilityId"])] = {"lat": x["latitude"], "lon": x["longitude"],
                                                        "name": x["facilityName"]}
                if len(items) < 500:
                    break
                page += 1
        (raw / "plants.json").write_text(json.dumps(plants))
    print(f"raw files in {raw}")


def read_nei(raw):
    """Facility NOx, tons in 2023, within reach of the study box."""
    out = {}
    pad = 0.6
    with zipfile.ZipFile(Path(raw) / NEI_ZIP) as z, z.open(NEI_CSV) as fh:
        ix = {c: i for i, c in enumerate(next(csv.reader([fh.readline().decode()])))}
        for line in fh:
            if b"NOX" not in line:
                continue
            r = next(csv.reader([line.decode("utf-8", "replace")]))
            if r[ix["pollutant code"]] != "NOX" or not r[ix["site latitude"]]:
                continue
            la, lo = float(r[ix["site latitude"]]), float(r[ix["site longitude"]])
            if not (sno2.S - pad < la < sno2.N + pad and sno2.W - pad < lo < sno2.E + pad):
                continue
            if r[ix["emissions uom"]] != "TON":
                sno2.die(f"unexpected NEI unit {r[ix['emissions uom']]}")
            f = out.setdefault(r[ix["eis facility id"]],
                               {"lat": la, "lon": lo, "tons": 0.0, "name": r[ix["site name"]]})
            f["tons"] += float(r[ix["total emissions"]] or 0)
    return out


def read_campd(raw):
    """{plant: {date: tons}}. A unit that did not run has a blank mass, which counts as zero."""
    out = defaultdict(lambda: defaultdict(float))
    blank = 0
    for y in YEARS:
        for s in STATES:
            text = (Path(raw) / f"emissions-daily-{y}-{s}.csv").read_text()
            for r in csv.DictReader(io.StringIO(text)):
                m = r["NOx Mass (short tons)"]
                blank += not m and float(r["Sum of the Operating Time"] or 0) > 0
                out[r["Facility ID"]][r["Date"]] += float(m or 0)
    print(f"CAMPD: {len(out)} plants; {blank} running unit-days without a NOx mass counted as zero")
    return out


# ---------------------------------------------------------------- one emissions list from both sources

def km(la0, lo0, la, lo):
    return ((lo - lo0) * KM_LAT * math.cos(math.radians(la0)), (la - la0) * KM_LAT)


def words(name):
    return {w for w in re.findall(r"[a-z]{4,}", name.lower())
            if w not in ("plant", "power", "station", "generating", "energy", "company", "electric",
                         "facility", "center")}


def match(plants, nei, annual):
    """{plant: NEI facility or None}. Several facilities can share a fence, so shared words in
    the name decide first, then whether the facility's tons can hold the plant's (a cogeneration unit is reported
    inside its larger host), then distance."""
    out = {}
    for p, a in plants.items():
        best = None
        for k, f in nei.items():
            if abs(f["lat"] - a["lat"]) > 0.02:
                continue
            r = math.hypot(*km(a["lat"], a["lon"], f["lat"], f["lon"]))
            if r > MATCH_KM or SAME_PLANT.get(p, "") not in f["name"].lower():
                continue
            rank = (-len(words(a["name"]) & words(f["name"])), f["tons"] < 0.9 * annual.get(p, 0), r)
            if best is None or rank < best[0]:
                best = (rank, k)
        out[p] = best and best[1]
    return out


def merge(nei, plants, daily, matched):
    """Sources with annual tons, a steady daily rate, and the CAMPD plant whose day is added to it."""
    annual = {p: sum(v for d, v in daily.get(p, {}).items() if d.startswith(str(NEI_YEAR)))
              for p in plants}
    metered = defaultdict(float)
    for p, k in matched.items():
        if k:
            metered[k] += annual[p]
    src = []
    for k, f in nei.items():
        rest = max(f["tons"] - metered.get(k, 0.0), 0.0)
        src.append({"lat": f["lat"], "lon": f["lon"], "annual": rest, "steady": rest / 365, "plant": None})
    for p, a in plants.items():
        at = nei[matched[p]] if matched[p] else a
        src.append({"lat": at["lat"], "lon": at["lon"], "annual": annual[p], "steady": 0.0, "plant": p})
    return src


# ---------------------------------------------------------------- features at a cell centre

def layout(la, lo, src):
    """Sources within reach of a cell, those at one spot joined into a single facility."""
    spots = {}
    for s in src:
        x, y = km(la, lo, s["lat"], s["lon"])
        if math.hypot(x, y) <= UPWIND_KM:
            o = spots.setdefault((s["lat"], s["lon"]),
                                 {"x": x, "y": y, "annual": 0.0, "steady": 0.0, "plants": []})
            o["annual"] += s["annual"]
            o["steady"] += s["steady"]
            if s["plant"]:
                o["plants"].append(s["plant"])
    return list(spots.values())


def annual_features(near):
    d = [(math.hypot(o["x"], o["y"]), o["annual"]) for o in near]
    return {"nox_5km": sum(t for r, t in d if r <= 5),
            "nox_20km": sum(t / max(r, D_MIN) for r, t in d if r <= 20),
            "dist_nox100_km": min([r for r, t in d if t >= BIG_T] + [BIG_CAP_KM])}


def upwind_features(near, daily, date, u, v):
    """u, v point where the wind blows to, so a facility is upwind when the way from it to the cell
    runs along (u, v)."""
    ws = math.hypot(u, v)
    if not math.isfinite(ws):
        return {"nox_upwind": math.nan, "egu_upwind": math.nan}
    total = egu = 0.0
    for o in near:
        r = math.hypot(o["x"], o["y"])
        if r < D_MIN or ws == 0:
            w = 1.0             # no meaningful direction
        else:
            c = -(o["x"] * u + o["y"] * v) / (r * ws)
            w = math.exp(-0.5 * (math.degrees(math.acos(max(-1.0, min(1.0, c)))) / SIGMA_DEG) ** 2)
        w /= max(r, D_MIN) * max(ws, WS_MIN)
        e = sum(daily[p].get(date, 0.0) for p in o["plants"] if p in daily)
        egu += w * e
        total += w * (o["steady"] + e)
    return {"nox_upwind": total, "egu_upwind": egu}


def features(data, raw):
    import numpy as np
    nei, daily = read_nei(raw), read_campd(raw)
    plants = json.loads((Path(raw) / "plants.json").read_text())
    lost = {p: sum(v.values()) for p, v in daily.items() if p not in plants}
    print(f"NEI: {len(nei)} facilities, {sum(f['tons'] for f in nei.values()):.0f} t; "
          f"CAMPD plants without coordinates: {len(lost)} ({sum(lost.values()):.0f} t)")
    sites = sno2.read_sites(data)
    cells = {s["site"]: sno2.cell_centre(s["cell_i"], s["cell_j"]) for s in sites}
    plants = {p: a for p, a in plants.items()
              if any(math.hypot(*km(la, lo, a["lat"], a["lon"])) <= UPWIND_KM + 10
                     for la, lo in cells.values())}
    annual = {p: sum(v for d, v in daily.get(p, {}).items() if d.startswith(str(NEI_YEAR)))
              for p in plants}
    matched = match(plants, nei, annual)
    d = Path(data) / "static"
    d.mkdir(exist_ok=True)
    with open(d / "nox_matches.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["plant", "name", "campd_tons", "nei_id", "nei_name", "nei_tons", "check"])
        for p in sorted(plants, key=lambda p: -annual[p]):
            f = nei.get(matched[p]) or {"name": "", "tons": 0.0}
            w.writerow([p, plants[p]["name"], round(annual[p], 1), matched[p] or "", f["name"],
                        round(f["tons"], 1), int(max(annual[p], f["tons"]) >= CHECK_T)])
    src = merge(nei, plants, daily, matched)
    near = {s: layout(*c, src) for s, c in cells.items()}
    fixed = {s: annual_features(n) for s, n in near.items()}
    order = sorted(cells)
    donor = dict(zip(order, np.random.default_rng(0).permutation(order)))
    with open(Path(data) / "features" / "table_P.csv") as fh:
        rows = [(r["site"], r["date"], float(r["u"] or "nan"), float(r["v"] or "nan"))
                for r in csv.DictReader(fh)]
    # The control keeps each row's own wind and takes the facilities of another site.
    for name, frm in (("nox.csv", {s: s for s in order}), ("nox_shuffled.csv", donor)):
        with open(d / name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["site", "date"] + NOX_COLS)
            for s, day, u, v in rows:
                f = {**fixed[frm[s]], **upwind_features(near[frm[s]], daily, day, u, v)}
                w.writerow([s, day] + [f"{f[c]:.6g}" for c in NOX_COLS])
    print(f"nox: {len(rows)} station-days at {len(cells)} sites -> {d / 'nox.csv'}")


# ---------------------------------------------------------------- training and the pass rule

def with_nox(data, t, name="nox.csv"):
    import pandas as pd
    x = pd.read_csv(Path(data) / "static" / name)
    out = t.merge(x, on=["site", "date"], how="left", validate="one_to_one")
    if out["nox_5km"].isna().any():
        sno2.die("some station-days have no NOx row; run features")
    return out


def train(data, trials):
    base = sno2.load_table

    def load(d, config):
        t, feats = base(d, "S" if config == CONFIG else config)
        return (with_nox(d, t), feats + NOX_COLS) if config == CONFIG else (t, feats)

    # sno2.train reads its table through this name; everything else (folds, tuning, seeds) is unchanged.
    sno2.load_table = load
    try:
        sno2.train(data, CONFIG, trials, list(FOLD_SEEDS))
    finally:
        sno2.load_table = base


def summary(t, preds):
    """Pooled RMSE by group, per-site RMSE and peak-day bias, each the mean over fold seeds."""
    import numpy as np
    y, site = t["y"].to_numpy(), t["site"].to_numpy()
    err = np.array(preds) - y
    rm = lambda m: float(np.sqrt((err[:, m] ** 2).mean(axis=1)).mean())  # noqa: E731
    target, la = np.isin(site, TARGET), np.char.startswith(site.astype(str), "22-")
    return {"target_rmse": rm(target), "others_rmse": rm(~target), "all_rmse": rm(y > -np.inf),
            "louisiana_rmse": rm(la), "peak_bias": float(err[:, y >= PEAK].mean()),
            "by_site": {s: rm(site == s) for s in TARGET}}


def verdict(base, new):
    """The three parts of the pass rule. The cut must hold against the recorded config S and against
    S as rerun here, so a baseline that reruns worse cannot make the test easier."""
    better = sum(new["by_site"][s] < base["by_site"][s] for s in TARGET)
    r = {"target_5pct": new["target_rmse"] <= TARGET_MAX
         and new["target_rmse"] <= (1 - TARGET_CUT) * base["target_rmse"],
         "sites_improved": better, "target_sites": better >= SITES_MIN,
         "others_not_worse": new["others_rmse"] <= OTHER_MAX}
    r["pass"] = r["target_5pct"] and r["target_sites"] and r["others_not_worse"]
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

    def recorded(folder, config, seed):
        r = pd.read_csv(Path(folder) / f"{config}_oof_seed{seed}.csv")
        if list(r["site"]) != list(t["site"]) or list(r["date"]) != list(t["date"]):
            sno2.die(f"{config} predictions are not on table_S's rows")
        return r["pred"].to_numpy()

    rerun = [sno2.oof_predict(t, feats, pS, sno2.folds(t, s)) for s in FOLD_SEEDS]
    drift = float(np.sqrt(np.mean((rerun[0] - recorded(baseline, "S", 1)) ** 2)))
    if drift > max_drift:
        sno2.die(f"config S does not reproduce the recorded baseline (RMS difference {drift:.2f} ppb): "
                 "check that the tables are the GEOS-CF v2 ones")
    cols = feats + NOX_COLS
    base = summary(t, rerun)
    ours = summary(t, [recorded(res, CONFIG, s) for s in FOLD_SEEDS])
    shuf = with_nox(data, t, "nox_shuffled.csv")
    control = summary(t, [sno2.oof_predict(shuf, cols, new["params"], sno2.folds(t, s))
                          for s in FOLD_SEEDS])
    tp, _ = sno2.load_table(data, "P")
    nr = tp[tp["near_road"] == 1].reset_index(drop=True)
    roads = sno2_traffic.near_road_scores
    fit = sno2_traffic.seeded_predictions
    out = {"config": CONFIG, "baseline_drift": drift, "S": base, CONFIG: ours,
           "control_shuffled": control,
           "near_road_rmse": {"S": roads(nr, fit(t, nr, feats, pS))["rmse"],
                              CONFIG: roads(nr, fit(with_nox(data, t), with_nox(data, nr), cols,
                                                    new["params"]))["rmse"]},
           **verdict(base, ours)}
    (res / f"{CONFIG}_verdict.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("pass rule: PASSED" if out["pass"] else "pass rule: FAILED (UNVALIDATED; config S stays)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download", help="EPA files, about 190 MB")
    p.add_argument("--raw", required=True)
    p = sub.add_parser("features", help="NOx features for every station-day, and the shuffled control")
    p.add_argument("--data", required=True)
    p.add_argument("--raw", required=True)
    p = sub.add_parser("train", help="tune and cross-validate config S plus facility NOx")
    p.add_argument("--data", required=True)
    p.add_argument("--trials", type=int, default=100)
    p = sub.add_parser("score", help="apply the pass rule")
    p.add_argument("--data", required=True)
    p.add_argument("--baseline", required=True, help="results folder of the recorded S run")
    # LightGBM predictions move by about 0.8 ppb RMS when inputs change by one part in 1e9, as they
    # can between machines; a table built from GEOS-CF v1 differs by about 1.7.
    p.add_argument("--max-drift", type=float, default=1.0,
                   help="largest accepted RMS difference (ppb) from the recorded baseline")
    a = ap.parse_args()
    if a.cmd == "download":
        download(a.raw)
    elif a.cmd == "features":
        features(a.data, a.raw)
    elif a.cmd == "train":
        train(a.data, a.trials)
    else:
        score(a.data, a.baseline, a.max_drift)


if __name__ == "__main__":
    main()
