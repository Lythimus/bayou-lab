#!/usr/bin/env python3
"""Carbon Mapper CO2 plume rates against CAMPD hourly stack CO2 and GHGRP annual totals.

  sco2.py health
  sco2.py validate [--out F]      the pre-declared tests (A) and (B) in SKILL.md
  sco2.py facility --lat L --lon L [--radius-km 1] [--ghgrp-id N] [--out F]

Standard library only. Carbon Mapper data is fetched live and never cached (its licence can be
revoked); CAMPD and GHGRP answers are cached under ~/.cache/bayou-lab/satellite-co2.
Exit: 0 ok or passed, 1 test failed, 2 usage, 3 no data, 5 source down or run INCOMPLETE, 6 no CAMPD key.
"""
import argparse
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median

# Stored keys come from scripts/bayou_creds.py: environment, then the OS keyring, then the file.
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
try:
    import bayou_creds
except ImportError:  # a copy of this skill folder alone carries no stored keys
    bayou_creds = None

CM = "https://api.carbonmapper.org/api/v1/catalog"
CAMPD = "https://api.epa.gov/easey"
EF = "https://data.epa.gov/efservice"
CACHE = Path.home() / ".cache" / "bayou-lab" / "satellite-co2"
AIR, SAT = {"ang", "av3", "GAO"}, {"emi", "tan"}
SHORT_TON = 0.90718474
GHG_YEAR = 2023
CREDIT = "Data by Carbon Mapper (carbonmapper.org), non-commercial, share-alike."

# The pass rule. SKILL.md declares it; changing a number here after a run is post hoc.
START, END = "2021-01-01", "2026-09-30"
NEAR_KM, SECOND_KM, INDUSTRY_KM = 1.0, 5.0, 2.0
FLOOR_TPH, INDUSTRY_T = 100.0, 100_000.0
A_MIN, B_MIN = (100, 40), (15, 4)
A_BAND, WIDE_BAND, B_BAND = (0.80, 1.25), (0.70, 1.43), (0.67, 1.50)
RHO_MIN, FACTOR2_MIN = 0.6, 2 / 3
BOOT, SEED = 10_000, 20261225
# Outcome of `validate`, set by hand after a run: None (not run), False or True.
VALIDATED = False  # 2026-12-25: (A) and (B) both failed

EASTERN = set("CT DE GA IN KY MA MD ME MI NC NH NJ NY OH PA RI SC VA VT WV DC FL".split())
MOUNTAIN = set("AZ CO ID MT NM UT WY".split())
PACIFIC = set("CA NV OR WA".split())


class SourceError(Exception):
    pass


def http_json(url, headers=None, tries=5, timeout=60):
    err = None
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bayou-lab-satellite-co2/1", **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}"
            if e.code in (400, 401, 403, 404, 429):  # 429: CAMPD allows 1,000 calls an hour
                break
        except (OSError, ValueError) as e:
            err = type(e).__name__
        time.sleep(1.5 * (t + 1))
    raise SourceError(f"{url.split('?')[0]}: {err}")


def cached(name, fetch):
    p = CACHE / name
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    body = fetch()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(body), encoding="utf-8")
    tmp.replace(p)
    return body


def km(lat1, lon1, lat2, lon2):
    r = math.pi / 180
    h = (math.sin((lat2 - lat1) * r / 2) ** 2
         + math.cos(lat1 * r) * math.cos(lat2 * r) * math.sin((lon2 - lon1) * r / 2) ** 2)
    return 12742 * math.asin(math.sqrt(h))


def std_offset(state, lon):
    """Hours from UTC to local standard time, which CAMPD keeps all year."""
    if (state == "KY" and lon < -86) or (state == "IN" and lon < -87) or (state == "FL" and lon < -85.2):
        return -6
    if state in EASTERN or (state == "TN" and lon > -85.3):
        return -5
    if state in MOUNTAIN or (state == "TX" and lon < -105) or (state in ("NE", "SD", "ND") and lon < -102):
        return -7
    return -8 if state in PACIFIC else -6


def local_time(stamp, state, lon):
    return datetime.fromisoformat(stamp[:19]) + timedelta(hours=std_offset(state, lon))


def ranks(v):
    order = sorted(range(len(v)), key=v.__getitem__)
    out, i = [0.0] * len(v), 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    sa, sb = sum((i - ma) ** 2 for i in a), sum((j - mb) ** 2 for j in b)
    return sum((i - ma) * (j - mb) for i, j in zip(a, b)) / math.sqrt(sa * sb) if sa and sb else float("nan")


def plant_interval(rows, n=BOOT, seed=SEED):
    """95% interval of the median ratio, resampling whole plants."""
    by = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r["ratio"])
    groups, rng, meds = [by[k] for k in sorted(by)], random.Random(seed), []
    for _ in range(n):
        meds.append(median([v for g in rng.choices(groups, k=len(groups)) for v in g]))
    meds.sort()
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]


def summary(rows, boot=True):
    if not rows:
        return {"plant_days": 0, "plants": 0}
    q = [r["ratio"] for r in rows]
    s = {"plant_days": len(rows), "plants": len({r["id"] for r in rows}), "median": median(q),
         "min": min(q), "max": max(q), "factor2": sum(0.5 <= v <= 2 for v in q) / len(q)}
    if len(rows) > 2:
        s["rho"] = spearman([r["sat_tph"] for r in rows], [r["stack_tph"] for r in rows])
    if boot:
        s["ci"] = plant_interval(rows)
    return s


def inside(v, band):
    return v is not None and band[0] <= v <= band[1]


def judge_a(s):
    lo, hi = s.get("ci", (None, None))
    return {"sample": s["plant_days"] >= A_MIN[0] and s["plants"] >= A_MIN[1],
            "median": inside(s.get("median"), A_BAND),
            "interval": inside(lo, WIDE_BAND) and inside(hi, WIDE_BAND),
            "rank correlation": s.get("rho", -1) >= RHO_MIN,
            "factor of 2": s.get("factor2", 0) >= FACTOR2_MIN}


def judge_b(s):
    return {"sample": s["plant_days"] >= B_MIN[0] and s["plants"] >= B_MIN[1],
            "median": inside(s.get("median"), B_BAND)}


def plumes(params):
    """All matching CO2 plumes, paged."""
    out = []
    while True:
        q = urllib.parse.urlencode(params + [("plume_gas", "CO2"), ("sort", "asc"), ("limit", 1000),
                                             ("offset", len(out))])
        items = http_json(f"{CM}/plumes/annotated?{q}", timeout=120)["items"]
        out += items
        if len(items) < 1000:
            return out


def campd_key():
    k = os.environ.get("CAMPD_API_KEY") or os.environ.get("CAMPD_KEY")
    return k or (bayou_creds.get("CAMPD_API_KEY") if bayou_creds else None)


def campd(path, key):
    b = http_json(f"{CAMPD}/{path}", {"x-api-key": key})
    return b["items"] if isinstance(b, dict) else b


def plants(year, key):
    def fetch():
        fac, page = {}, 1
        while True:
            rows = campd(f"facilities-mgmt/facilities/attributes?year={year}&page={page}&perPage=500", key)
            for u in rows:
                if u["latitude"] and u["longitude"]:
                    fac[u["facilityId"]] = [u["facilityName"], u["stateCode"], u["latitude"], u["longitude"]]
            if len(rows) < 500:
                return [[i, *v] for i, v in fac.items()]
            page += 1
    return cached(f"plants-{year}.json", fetch)


def stack_file(fid, day):
    return CACHE / "stack" / f"{fid}-{day}.json"


def fetch_stacks(day, fids, key):
    """Cache {hour: metric t CO2 over all units} for several plants on one day, in one CAMPD query.
    An hour with no CO2 reported is absent."""
    rows, page = [], 1
    while True:
        b = campd(f"emissions-mgmt/emissions/apportioned/hourly?facilityId={'%7C'.join(map(str, fids))}"
                  f"&beginDate={day}&endDate={day}&page={page}&perPage=500", key)
        rows += b
        if len(b) < 500:
            break
        page += 1
    out = {f: {} for f in fids}
    for r in rows:
        if r["co2Mass"]:
            h = out[r["facilityId"]]
            h[r["hour"]] = h.get(r["hour"], 0) + r["co2Mass"] * SHORT_TON
    for f, h in out.items():
        cached(f"stack/{f}-{day}.json", lambda h=h: h)


def stack_day(fid, day):
    return {int(h): v for h, v in json.loads(stack_file(fid, day).read_text(encoding="utf-8")).items()}


def ghgrp_state(st):
    keep = ("facility_id", "facility_name", "latitude", "longitude", "reported_subparts")
    return cached(f"ghgrp-{GHG_YEAR}-{st}.json", lambda: [
        {k: r[k] for k in keep}
        for r in http_json(f"{EF}/PUB_DIM_FACILITY/STATE/{st}/YEAR/{GHG_YEAR}/JSON") if r["latitude"] and r["longitude"]])


def ghgrp_total(fid, year=GHG_YEAR):
    return cached(f"ghgrp-total/{fid}-{year}.json", lambda: sum(
        float(r["co2e_emission"] or 0)
        for r in http_json(f"{EF}/PUB_FACTS_SUBP_GHG_EMISSION/FACILITY_ID/{fid}/YEAR/{year}/JSON")))


def match(rows, fac_by_year):
    """Group rated electricity plumes by plant and local day, with the sample's distance rules."""
    days = {}
    for p in rows:
        if p["sector"] != "1A1" or not START <= p["scene_timestamp"][:10]:
            continue
        lon, lat = p["geometry_json"]["coordinates"][:2]
        near = sorted((km(lat, lon, f[3], f[4]), f) for f in fac_by_year.get(p["scene_timestamp"][:4], [])
                      if abs(f[3] - lat) < 0.1)
        if not near or near[0][0] >= NEAR_KM or (len(near) > 1 and near[1][0] < SECOND_KM):
            continue
        fid, name, state, flat, flon = near[0][1]
        t = local_time(p["scene_timestamp"], state, flon)
        day = t.date().isoformat()
        if not START <= day <= END:
            continue
        d = days.setdefault((fid, day), {"id": fid, "name": name, "state": state, "lat": flat, "lon": flon,
                                         "day": day, "scenes": {}, "hidden": False})
        if p["emission_auto"] is None:
            d["hidden"] = True
            continue
        s = d["scenes"].setdefault(p["scene_id"], {"hour": t.hour, "inst": p["instrument"], "tph": 0.0})
        s["tph"] += p["emission_auto"] / 1000
    return [d for d in days.values() if d["scenes"]]


def plant_day(d, stack, insts=None):
    """One plant-day's ratio, or None if off, unreported or under the floor."""
    sc = [s for s in d["scenes"].values() if insts is None or s["inst"] in insts]
    hours = {s["hour"] for s in sc}
    if not hours:
        return None
    ref = sum(stack.get(h, 0) for h in hours) / len(hours)
    if ref < FLOOR_TPH:
        return None
    sat = median([s["tph"] for s in sc])
    return {"id": d["id"], "name": d["name"], "state": d["state"], "day": d["day"], "hidden": d["hidden"],
            "sat_tph": sat, "stack_tph": ref, "ratio": sat / ref}


def show(label, s):
    if not s["plant_days"]:
        print(f"{label}: no plant-days")
        return
    ci = f", 95% interval {s['ci'][0]:.2f}-{s['ci'][1]:.2f}" if "ci" in s else ""
    rho = f", rank correlation {s['rho']:.2f}" if "rho" in s else ""
    print(f"{label}: {s['plant_days']} plant-days at {s['plants']} plants; median ratio {s['median']:.2f}{ci}{rho}; "
          f"{s['factor2']:.0%} within a factor of 2; range {s['min']:.2f}-{s['max']:.2f}")


def validate(a):
    key = campd_key()
    if not key:
        print("No CAMPD_API_KEY. Register free at https://api.data.gov/signup/")
        return 6
    failed = []
    years = [str(y) for y in range(int(START[:4]), int(END[:4]) + 1)]
    with ThreadPoolExecutor(8) as ex:
        fut = ex.submit(plumes, [("bbox", v) for v in (-125, 24, -66, 50)])
        fac = dict(zip(years, ex.map(lambda y: plants(y, key), years)))
        days = match(fut.result(), fac)

        def stack(item):
            try:
                fetch_stacks(item[0], sorted(item[1]), key)
            except SourceError as e:
                failed.append(str(e))
        todo = {}
        for d in days:
            if not stack_file(d["id"], d["day"]).exists():
                todo.setdefault(d["day"], set()).add(d["id"])
        states = sorted({f[2] for y in fac.values() for f in y})
        stacks_f = [ex.submit(stack, i) for i in todo.items()]
        ghg = [r for rows in map(ghgrp_state, states) for r in rows]
        for f in stacks_f:
            f.result()
    if failed:
        print(f"INCOMPLETE, no verdict: {len(failed)} of {len(todo)} stack lookups failed ({failed[0]}). "
              "Finished ones are cached; after HTTP 429, rerun in an hour.")
        return 5
    stacks = [stack_day(d["id"], d["day"]) for d in days]
    kept = [(d, s) for d, s in zip(days, stacks) if plant_day(d, s)]
    # Large industrial neighbours, for (A) only.
    pairs = [(d["id"], r["facility_id"]) for d in {d["id"]: d for d, _ in kept if d["state"] != "LA"}.values()
             for r in ghg if abs(r["latitude"] - d["lat"]) < 0.05
             and km(d["lat"], d["lon"], r["latitude"], r["longitude"]) <= INDUSTRY_KM
             and "D" not in (r["reported_subparts"] or "").split(",")]
    unknown = []

    def large(fid):
        try:
            return ghgrp_total(fid) >= INDUSTRY_T
        except SourceError:
            unknown.append(fid)
            return True
    nb = sorted({f for _, f in pairs})
    with ThreadPoolExecutor(3) as ex:
        big = {f for f, b in zip(nb, ex.map(large, nb)) if b}
    crowded = {i for i, f in pairs if f in big}
    in_a = [(d, s) for d, s in kept if d["state"] != "LA" and d["id"] not in crowded]
    in_b = [(d, s) for d, s in kept if d["state"] == "LA"]

    def rows(sel, insts=None):
        return [r for r in (plant_day(d, s, insts) for d, s in sel) if r]
    ra, rb = rows(in_a), rows(in_b)
    sa, sb = summary(ra), summary(rb)
    print(f"{len(days)} matched plant-days, {len(kept)} at or above {FLOOR_TPH:.0f} t/h; {len(crowded)} plants dropped "
          f"from (A) for large neighbours" + (f"; {len(unknown)} neighbour totals unavailable, counted as large" if unknown else ""))
    show("(A) national", sa)
    ja, jb = judge_a(sa), judge_b(sb)
    print("    " + ", ".join(f"{k} {'met' if v else 'MISSED'}" for k, v in ja.items()))
    groups = {n: summary(rows(in_a, g)) for n, g in (("aircraft", AIR), ("satellites", SAT))}
    gok = {n: inside(s.get("median"), WIDE_BAND) for n, s in groups.items()}
    for n, s in groups.items():
        show(f"    {n} [{'met' if gok[n] else 'MISSED'}]", s)
    show("(B) Louisiana", sb)
    print("    " + ", ".join(f"{k} {'met' if v else 'MISSED'}" for k, v in jb.items()))
    print("\nReported only:")
    for i in sorted(AIR | SAT):
        show(f"  (A) {i}", summary(rows(in_a, {i}), boot=False))
    mid = median([r["stack_tph"] for r in ra]) if ra else 0
    show(f"  (A) stack CO2 under {mid:.0f} t/h", summary([r for r in ra if r["stack_tph"] < mid], boot=False))
    show(f"  (A) stack CO2 from {mid:.0f} t/h", summary([r for r in ra if r["stack_tph"] >= mid], boot=False))
    show("  (A) no hidden plume at the plant", summary([r for r in ra if not r["hidden"]], boot=False))
    for n in sorted({r["name"] for r in rb}):
        show(f"  (B) {n}", summary([r for r in rb if r["name"] == n], boot=False))
    pa, pb = all(ja.values()) and any(gok.values()), all(jb.values())
    only = "" if all(gok.values()) else " (" + ", ".join(n for n, v in gok.items() if v) + " only)"
    print(f"\n(A) {'PASS' + only if pa else 'FAIL'}   (B) {'PASS' if pb else 'FAIL'}\n{CREDIT}")
    if a.out:
        Path(a.out).write_text(json.dumps({"credit": CREDIT, "A": {**sa, "judged": ja, "groups": groups},
                                           "B": {**sb, "judged": jb}, "rows_a": ra, "rows_b": rb}, indent=1), encoding="utf-8")
    return 0 if pa and pb else 1


def facility(a):
    dlat, dlon = a.radius_km / 111, a.radius_km / (111 * math.cos(math.radians(a.lat)))
    rows = plumes([("bbox", round(v, 5)) for v in (a.lon - dlon, a.lat - dlat, a.lon + dlon, a.lat + dlat)])
    rows = [p for p in rows if km(a.lat, a.lon, *p["geometry_json"]["coordinates"][1::-1]) <= a.radius_km]
    pt = json.dumps({"type": "Point", "coordinates": [a.lon, a.lat]})
    scenes, off = [], 0
    while True:
        q = urllib.parse.urlencode({"intersects": pt, "not_cloudy": "true", "limit": 500, "offset": off})
        b = http_json(f"{CM}/scenes/annotated?{q}")["items"]
        scenes += b
        off += len(b)
        if len(b) < 500:
            break
    by, hidden = {}, 0
    for p in rows:
        if p["emission_auto"] is None:
            hidden += 1
            continue
        k = p["scene_id"]
        by.setdefault(k, [p["scene_timestamp"][:10], 0.0])[1] += p["emission_auto"] / 1000
    days = {}
    for day, tph in by.values():
        days.setdefault(day, []).append(tph)
    vals = sorted(median(v) for v in days.values())
    print({None: "UNVALIDATED (test not run).", False: "UNVALIDATED: the test against stack monitors failed. Not a finding.",
           True: "EXPLORATORY: passed at power plants; not tested at refineries or chemical plants."}[VALIDATED])
    print(f"{len(rows)} CO2 plumes within {a.radius_km:g} km ({hidden} with the rate hidden); rated plumes on {len(vals)} days; "
          f"clear scenes over the point on {len({s['timestamp'][:10] for s in scenes})} days.")
    print("Nearness does not show which plant a plume came from.")
    out = {"credit": CREDIT, "validated": VALIDATED, "days": days}
    if vals:
        print(f"Plume-day rate: median {median(vals):.0f} t CO2/h, range {vals[0]:.0f}-{vals[-1]:.0f}")
        if a.ghgrp_id:
            rep = http_json(f"{EF}/PUB_FACTS_SUBP_GHG_EMISSION/FACILITY_ID/{a.ghgrp_id}/YEAR/{GHG_YEAR}/JSON")
            tph = sum(float(r["co2e_emission"] or 0) for r in rep if r["gas_id"] == 1) / 8760
            if not tph:
                print(f"GHGRP {a.ghgrp_id}: no CO2 reported for {GHG_YEAR}")
            else:
                q = [v / tph for v in vals]
                print(f"GHGRP {GHG_YEAR} CO2: {tph:.0f} t/h averaged over the year. Plume-day ratio: median {median(q):.2f}, "
                      f"range {q[0]:.2f}-{q[-1]:.2f}, {len(q)} days")
                out["ghgrp_tph"] = tph
        if len(vals) < 5:
            print("Fewer than 5 days: do not present a ratio.")
    print(CREDIT)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0 if vals else 3


def health(_):
    ok = True
    for n, u in (("Carbon Mapper plumes", f"{CM}/plumes/annotated?plume_gas=CO2&limit=1"),
                 ("Envirofacts GHGRP", f"{EF}/PUB_DIM_FACILITY/STATE/LA/YEAR/{GHG_YEAR}/ROWS/0:0/JSON")):
        try:
            http_json(u, tries=2)
            print(f"{n}: ok")
        except SourceError as e:
            ok = False
            print(f"{n}: FAILED {e}")
    print("CAMPD_API_KEY:", "present" if campd_key() else "missing (needed by validate only)")
    return 0 if ok else 5


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health").set_defaults(f=health)
    v = sub.add_parser("validate")
    v.set_defaults(f=validate)
    v.add_argument("--out")
    p = sub.add_parser("facility")
    p.set_defaults(f=facility)
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--radius-km", type=float, default=1.0)
    p.add_argument("--ghgrp-id", type=int)
    p.add_argument("--out")
    a = ap.parse_args()
    try:
        sys.exit(a.f(a))
    except SourceError as e:
        print(f"SOURCE FAILED: {e}")
        sys.exit(5)


if __name__ == "__main__":
    main()
