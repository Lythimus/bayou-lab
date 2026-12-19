"""Test-set builder for complaint-trace's validation (SKILL.md, Validation status).

Everything personal (complainant names, addresses, phone numbers, T-numbers, the PDFs) lives in
the data dir on the share. stdout carries counts only. Nothing here reads a wind speed or
direction: `wind_availability` reports a station, its distance and whether it has observations.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
from contextlib import contextmanager
from datetime import date

import numpy as np
import pandas as pd

import ctrace_core as core  # also puts ../monitor-wind on sys.path
import mwind

Stop = mwind.Stop

# Recipe copied from bayou skills/ldeq-edms-search/SKILL.md, "Finding the complaints about a
# facility" (verified there 2026-12-17). The server ignores description keywords, so WORDS is
# applied client-side.
EDMS_URL = "https://edms.deq.louisiana.gov/edmsv2/documentSearch/filter"
FUNCS = ["Single Point of Contact (SPOC)", "Incidents - Emergency", "Incidents - Non-Emergency"]
WORDS = re.compile(r"complain|citizen|odou?r|smell|dust|particulate|smoke|flaring|\bFIF\b", re.I)
START, END = "2024-01-01", "2025-12-31"
PAGE = 500

T_RE = re.compile(r"\bT[- ]?(\d{6})\b")
# Parish catch-all AIs (83544 + alphabetical place) and the citizen-email AI: complaints LDEQ
# tied to no facility, so they carry no named source to test against.
CATCHALL = set(range(83545, 83609)) | {206086}

# First matching group wins. Odor is tested first because it is by far the commonest and a
# description that mentions both a smell and dust is filed as an odor complaint by LDEQ.
KINDS = [("odor", re.compile(r"odou?r|smell", re.I)), ("dust", re.compile(r"dust|particulate", re.I)),
         ("smoke", re.compile(r"smoke|burn", re.I)), ("flaring", re.compile(r"flar", re.I))]

SEED = 20261217
BATCH = 20
# Census interpolates along a street segment; an exact match is taken to be within this bound.
# The sheet's 500 m rule needs a number, and a non-exact match gets none.
GEOCODE_EXACT_M = 100
CENSUS_URL = "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress"

SHEET_COLS = [
    "seq", "t_number", "doc_ids", "kind", "downloaded",
    "obs_time_local", "obs_time_quote",
    "location_text", "location_quote", "lat", "lon", "geocode_match", "geocode_m",
    "inv_time_local", "inv_location_text",
    "finding", "finding_quote", "names_facility",
    "named_ai", "named_name", "named_quote", "named_lat", "named_lon", "named_coord_source",
    "wind_station", "wind_km", "wind_obs_in_hour",
    "qualifies", "exclusion",
]


# --- pool ---------------------------------------------------------------------------------------

def _ais(d: dict) -> set[int]:
    out = set()
    for a in d.get("aiNumbers") or []:
        try:
            out.add(int(a))
        except (TypeError, ValueError):
            continue
    return out


def _kind(desc: str) -> str:
    for name, rx in KINDS:
        if rx.search(desc):
            return name
    return "other"


def pool(docs: list[dict]) -> pd.DataFrame:
    """Complaint incidents under a facility's AI, one row per T-number.

    Counts that explain what was left out are in `.attrs`: docs_kept (Air Quality, complaint
    words, a facility AI), no_t_number (kept documents naming no T-number) and catchall_only.
    """
    kept, catchall_only, no_t = 0, 0, 0
    rows: dict[str, dict] = {}
    for d in sorted(docs, key=lambda x: (x.get("documentDate") or "", str(x.get("id")))):
        desc = d.get("description") or ""
        if "Air Quality" not in (d.get("media") or []) or not WORDS.search(desc):
            continue
        ais = _ais(d)
        if not ais or not (ais - CATCHALL):
            catchall_only += 1
            continue
        kept += 1
        ts = sorted(set(T_RE.findall(desc)))
        if not ts:
            no_t += 1
            continue
        for t in ts:
            r = rows.setdefault("T" + t, {"t_number": "T" + t, "doc_ids": [], "ais": set(),
                                          "first_date": (d.get("documentDate") or "")[:10], "kind": "other"})
            r["doc_ids"].append(str(d["id"]))
            r["ais"] |= ais - CATCHALL
            k = _kind(desc)
            if r["kind"] == "other":
                r["kind"] = k
    out = pd.DataFrame([{**r, "doc_ids": ";".join(dict.fromkeys(r["doc_ids"])),
                         "ais": ";".join(str(a) for a in sorted(r["ais"]))} for r in rows.values()],
                       columns=["t_number", "doc_ids", "ais", "first_date", "kind"])
    out = out.sort_values("t_number").reset_index(drop=True)
    out.attrs.update({"docs_kept": kept, "no_t_number": no_t, "catchall_only": catchall_only})
    return out


def order(t_numbers: list[str]) -> list[str]:
    ts = sorted(t_numbers)
    random.Random(SEED).shuffle(ts)
    return ts


def batches(doc_ids: list[str], n: int = BATCH) -> list[list[str]]:
    return [doc_ids[i:i + n] for i in range(0, len(doc_ids), n)]


# --- EDMS ---------------------------------------------------------------------------------------

def edms_body(skip: int, page: int = PAGE) -> dict:
    return {"filter": {"numberOfRecordsPerPage": page, "skip": skip, "totalCount": 0, "filters": [],
                       "keywords": [], "keywordValues": [], "descriptionMode": "Exact",
                       "contentSearchMode": "Exact", "descriptionFuzzy": False,
                       "documentDateRange": {"start": START + "T00:00:00Z", "end": END + "T23:59:59Z"},
                       "entryDateRange": {"start": None, "end": None}, "aiInformation": ""},
            "refinerFilter": {"documentDates": [], "functions": FUNCS, "medias": ["Air Quality"],
                              "documentTypes": [], "documentSubtypes": [], "ais": [], "activities": [],
                              "classifications": [], "pwsids": []},
            "start": skip, "rows": page, "sort": "documentDate", "asc": True, "highlight": False}


def _post(body: dict) -> dict:
    import requests

    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    try:
        r = requests.post(EDMS_URL, json=body, timeout=180,
                          headers={"accept": "application/json", "user-agent": "Mozilla/5.0 (bayou-ldeq-edms-search)"})
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError) as e:
        raise Stop(5, f"LDEQ EDMS search failed: {e}") from e


def edms_fetch(post=None, page: int = PAGE) -> list[dict]:
    post = post or _post
    docs, skip = [], 0
    while True:
        j = post(edms_body(skip, page))
        docs += j["data"]
        skip += len(j["data"])
        if not j["data"] or skip >= j["total"]:
            return docs


# --- sheet, freeze ------------------------------------------------------------------------------

def _p(data_dir: str, name: str) -> str:
    return os.path.join(data_dir, name)


def _refuse_if_frozen(data_dir: str, what: str) -> None:
    if os.path.exists(_p(data_dir, "freeze.json")):
        raise Stop(4, f"the sheet is frozen (freeze.json in the data dir); {what} would change it")


def read_sheet(path: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def build_sheet(pool_df: pd.DataFrame) -> pd.DataFrame:
    docs = dict(zip(pool_df["t_number"], pool_df["doc_ids"]))
    kinds = dict(zip(pool_df["t_number"], pool_df["kind"]))
    ordered = order(list(docs))
    sh = pd.DataFrame({c: [""] * len(ordered) for c in SHEET_COLS})
    sh["seq"] = [str(i + 1) for i in range(len(ordered))]
    sh["t_number"] = ordered
    sh["doc_ids"] = [docs[t] for t in ordered]
    sh["kind"] = [kinds[t] for t in ordered]
    return sh


def freeze(sheet_path: str, data_dir: str | None = None) -> dict:
    data_dir = data_dir or os.path.dirname(os.path.abspath(sheet_path))
    # A second freeze would bless whatever edits were made since the first.
    if os.path.exists(_p(data_dir, "freeze.json")):
        raise Stop(4, "the sheet is already frozen; freeze.json is never rewritten")
    with open(sheet_path, "rb") as fh:
        raw = fh.read()
    rec = {"sha256": hashlib.sha256(raw).hexdigest(), "rows": len(read_sheet(sheet_path)),
           "date": date.today().isoformat()}
    with open(_p(data_dir, "freeze.json"), "w") as fh:
        json.dump(rec, fh)
    return rec


def check_frozen(sheet_path: str, data_dir: str) -> None:
    try:
        with open(_p(data_dir, "freeze.json")) as fh:
            rec = json.load(fh)
    except (OSError, ValueError) as e:
        raise Stop(4, "the sheet has not been frozen (no readable freeze.json)") from e
    with open(sheet_path, "rb") as fh:
        got = hashlib.sha256(fh.read()).hexdigest()
    if got != rec.get("sha256"):
        raise Stop(4, "the sheet differs from the frozen copy (SHA-256 mismatch)")


# --- geocode ------------------------------------------------------------------------------------

def geocode_text(a: str, b: str, city: str) -> str:
    """A cross-street location as the one-line form the Census geocoder takes."""
    return f"{a} & {b}, {city}, LA"


def _census(addr: str) -> list[dict]:
    import requests

    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    try:
        r = requests.get(CENSUS_URL, params={"address": addr, "benchmark": "Public_AR_Current", "format": "json"},
                         timeout=60, headers={"User-Agent": "bayou-lab complaint-trace"})
        r.raise_for_status()
        return r.json()["result"]["addressMatches"]
    except (requests.RequestException, ValueError, KeyError) as e:
        raise Stop(5, f"Census geocoder failed: {e}") from e


def geocode(text: str, cache_path: str, fetch=None) -> dict:
    """lat, lon, match and an error bound `m` for one location; cached in the data dir.

    The geocoder returns no exactness flag, so a result whose house number differs from the
    request's is called Non_Exact. A non-exact match has m = "unknown" and so fails the 500 m rule.
    """
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as fh:
            cache = json.load(fh)
    key = " ".join(text.lower().split())
    if key in cache:
        return cache[key]
    ms = (fetch or _census)(text)
    if not ms:
        res = {"lat": None, "lon": None, "match": "No_Match", "m": "unknown"}
    else:
        m = ms[0]
        want = re.match(r"\s*(\d+)\b", text)
        got = re.match(r"\s*(\d+)\b", m.get("matchedAddress", ""))
        if want:
            exact = got is not None and got.group(1) == want.group(1)
        else:
            # A street with no house number only pins a point when it is a cross-street pair.
            exact = bool(re.search(r"\s(&|and)\s", text, re.I))
        res = {"lat": float(m["coordinates"]["y"]), "lon": float(m["coordinates"]["x"]),
               "match": "Match" if exact else "Non_Exact", "m": GEOCODE_EXACT_M if exact else "unknown"}
    cache[key] = res
    with open(cache_path + ".part", "w") as fh:
        json.dump(cache, fh)
    os.replace(cache_path + ".part", cache_path)
    return res


def fill_geocode(data_dir: str, fetch=None) -> int:
    _refuse_if_frozen(data_dir, "geocoding")
    path = _p(data_dir, "sheet.csv")
    sh = read_sheet(path)
    n = 0
    for i, r in sh.iterrows():
        if not r["location_text"].strip() or r["lat"].strip():
            continue
        g = geocode(r["location_text"], _p(data_dir, "geocode-cache.json"), fetch)
        sh.loc[i, "geocode_match"] = g["match"]
        sh.loc[i, "geocode_m"] = str(g["m"])
        if g["lat"] is not None:
            sh.loc[i, "lat"], sh.loc[i, "lon"] = str(g["lat"]), str(g["lon"])
        n += 1
    sh.to_csv(path, index=False)
    return n


# --- wind availability (no speed, no direction) -------------------------------------------------

def wind_availability(t_utc, lat: float, lon: float) -> dict:
    """Nearest wind station with observations in the complaint hour: station, km, n_obs.

    Counts rows only. Speeds and directions are read into frames but never returned, printed or
    stored, so the availability pass cannot leak the wind before the sheet is frozen.
    """
    import ctrace

    hour = pd.Timestamp(t_utc).tz_convert("UTC").floor("h")
    cands: list[dict] = []
    try:
        sites = ctrace.aqs_wind_sites(lat, lon, hour.year, km=25.0)
    except Stop:
        sites = []
    for s in sites:
        try:
            h = mwind.read_aqs_wind(s["rows_path"], s["site_id"], s["poc"])
        except Stop:
            continue
        n = int(((h["hour_utc"] == hour) & h["ws"].notna()).sum())
        cands.append({"station": str(s["site_id"]), "km": float(s["km"]), "n_obs": n})
    near = mwind.nearest_asos(lat, lon)
    if near:
        st = near[0]
        try:
            obs = mwind.fetch_asos(st["id"], hour, hour + pd.Timedelta(minutes=59))
            n = int(((obs["time_utc"] >= hour) & (obs["time_utc"] < hour + pd.Timedelta(hours=1))).sum())
        except Stop:
            n = 0
        cands.append({"station": st["id"], "km": float(st["km"]), "n_obs": n})
    if not cands:
        return {"station": "", "km": None, "n_obs": 0}
    live = [c for c in cands if c["n_obs"] > 0] or cands
    return min(live, key=lambda c: c["km"])


def fill_wind(data_dir: str) -> int:
    _refuse_if_frozen(data_dir, "wind-check")
    path = _p(data_dir, "sheet.csv")
    sh = read_sheet(path)
    n = 0
    for i, r in sh.iterrows():
        if not (r["obs_time_local"].strip() and r["lat"].strip() and r["lon"].strip()) or r["wind_station"]:
            continue
        try:
            t = core.to_utc(r["obs_time_local"])["utc"]
        except ValueError:
            continue
        w = wind_availability(t, float(r["lat"]), float(r["lon"]))
        sh.loc[i, "wind_station"] = w["station"]
        sh.loc[i, "wind_km"] = "" if w["km"] is None else f"{w['km']:.1f}"
        sh.loc[i, "wind_obs_in_hour"] = "yes" if w["n_obs"] > 0 else "no"
        n += 1
    sh.to_csv(path, index=False)
    return n


# --- validate cone (Test C) --------------------------------------------------------------------

GEOCODE_MAX_M = 500
NAMED_MIN_KM, NAMED_MAX_KM = 0.3, 20.0
STATION_NEAR_KM = 10.0
SHIFT_WINDOW_DAYS = 61
EXIT = {"PASS": 0, "FAIL": 1, "INCOMPLETE": 5}
_YES = ("yes", "y", "true", "1")


@contextmanager
def aqs_year_cache(places: list[tuple[float, float]]):
    """Serve ctrace.aqs_wind_sites from one AirData query per year.

    Each query takes about 35 s, so a per-complaint call would dominate the run. One query
    centred on the complaints and wide enough for all of them is filtered per complaint here.
    """
    import ctrace

    orig = ctrace.aqs_wind_sites
    la = [p[0] for p in places] or [0.0]
    lo = [p[1] for p in places] or [0.0]
    clat, clon = float(np.mean(la)), float(np.mean(lo))
    radius = max([float(core.mw.haversine_km(clat, clon, a, b)) for a, b in places] or [0.0]) + 25.0
    store: dict = {}

    def cached(lat, lon, year, km=10.0):
        if year not in store:
            store[year] = orig(clat, clon, year, km=radius)
        out = [{**s, "km": float(core.mw.haversine_km(lat, lon, s["lat"], s["lon"]))} for s in store[year]]
        return sorted((s for s in out if s["km"] <= km), key=lambda s: s["km"])

    ctrace.aqs_wind_sites = cached
    try:
        yield
    finally:
        ctrace.aqs_wind_sites = orig


def _asos_inputs(st: str, lo, hi):
    obs = mwind.fetch_asos(st, lo, hi)
    # A NaN here would read as True downstream and turn a steady hour into "variable".
    obs = obs.assign(variable=obs["variable"].map(lambda v: bool(v) if pd.notna(v) else False).astype(bool))
    return core.mw.hourly_from_obs(obs), obs


def shift_inputs(src: dict, t_utc, lat: float, lon: float) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Hourly wind and raw observations for the +-61 days around a complaint, from the same
    source wind_at used. ASOS comes in one cached fetch for the whole window.

    An AQS monitor with no rows in the window (its year not cached) falls back to the nearest
    ASOS station, the same order wind_at follows, so the complaint keeps a baseline instead of
    every shifted day reading as missing wind.
    """
    import ctrace

    t = pd.Timestamp(t_utc)
    lo, hi = t - pd.Timedelta(days=SHIFT_WINDOW_DAYS), t + pd.Timedelta(days=SHIFT_WINDOW_DAYS)
    if src["kind"] == "asos":
        return _asos_inputs(src["id"], lo, hi)
    poc = str(src.get("name", "")).split()[-1]
    paths = [s["rows_path"] for y in sorted({lo.year, hi.year}) for s in ctrace.aqs_wind_sites(lat, lon, y)
             if s["site_id"] == src["id"] and str(s["poc"]) == poc]
    if paths:
        return mwind.read_aqs_wind(",".join(paths), src["id"], poc).assign(n_obs=1), None
    near = mwind.nearest_asos(lat, lon)
    if not near:
        return pd.DataFrame(columns=["hour_utc", "ws", "wd", "n_obs", "calm", "variable"]), None
    return _asos_inputs(near[0]["id"], lo, hi)


def _yes(v) -> bool:
    return str(v).strip().lower() in _YES


def _qualify(r, eric) -> tuple[dict | None, str | None]:
    """A sheet row's scoring inputs, or the rule it fails. Rules are SKILL.md's four, in order."""
    import ctrace

    when = r["obs_time_local"].strip()
    if not re.search(r"\d{1,2}:\d{2}", when):
        return None, "time"
    try:
        t = core.to_utc(when)["utc"]
    except ValueError:
        return None, "time"
    try:
        lat, lon, m = float(r["lat"]), float(r["lon"]), float(r["geocode_m"])
    except ValueError:
        return None, "location"
    if m > GEOCODE_MAX_M:
        return None, "location"
    if not _yes(r["names_facility"]):
        return None, "not named"
    pts, _ = ctrace.release_points(lat, lon, ctrace.eric_year(t, eric), core.RADIUS_KM, eric)
    try:
        pos = core.named_position({**r.to_dict(), "lat": lat, "lon": lon}, pts)
    except ValueError:
        return None, "named position"
    km = float(core.mw.haversine_km(lat, lon, pos[0], pos[1]))
    if not NAMED_MIN_KM <= km <= NAMED_MAX_KM:
        return None, "named distance"
    return {"t": t, "lat": lat, "lon": lon, "pos": pos, "points": pts, "ai": r["named_ai"].strip(),
            "named_km": km}, None


def _group_stats(rows: list[dict], n: int) -> dict:
    scored = [r for r in rows if r["scored"]]
    hits = sum(r["hit"] for r in scored)
    rate = hits / len(scored) if scored else None
    p, _ = core.shift_baseline([r["table"] for r in scored], observed=rate or 0.0, n=n) if scored else (None, None)
    miss: dict = {}
    for r in rows:
        if not r["scored"]:
            miss[r["reason"]] = miss.get(r["reason"], 0) + 1
    other = [r["other"] for r in scored]
    return {"scored": len(scored), "hits": int(hits), "rate": rate, "p": p,
            "verdict": core.verdict(len(scored), int(hits), 1.0 if p is None else p),
            "no_answer": dict(sorted(miss.items())),
            "median_other_in_cone": float(np.median(other)) if other else None}


def _qualified(data_dir: str) -> tuple[pd.DataFrame, list[dict], dict, int]:
    """(sheet, qualifying complaints in sheet order, excluded counts by rule, repeats merged).

    Sheet order is the seeded order, so "the first N" of any selection means the same N each run.
    """
    import ctrace

    sheet = _p(data_dir, "sheet.csv")
    check_frozen(sheet, data_dir)
    sh = read_sheet(sheet)
    eric = ctrace.load_eric()
    excluded: dict = {}
    recs = []
    for _, r in sh.iterrows():
        q, why = _qualify(r, eric)
        if q is None:
            excluded[why] = excluded.get(why, 0) + 1
        else:
            recs.append(q)
    if recs:
        keep = core.cluster(pd.DataFrame({"named_ai": [x["ai"] or None for x in recs],
                                          "hour_utc": [x["t"].floor("h") for x in recs]}))
    else:
        keep = pd.Series([], dtype=bool)
    clustered_out = int((~keep).sum())
    return sh, [x for x, k in zip(recs, keep) if k], excluded, clustered_out


def _cone_row(x: dict, baseline: bool = True) -> dict:
    """One qualifying complaint's cone result. `baseline` adds the shifted-day table, which needs
    a year of wind around the complaint; Test H only needs to know whether the cone answered."""
    import ctrace

    row = {"scored": False, "reason": None, "km": None, "eric": x["pos"][2].startswith("eric")}
    try:
        w, _ = ctrace.wind_at(x["t"], x["lat"], x["lon"])
    except Stop as e:
        if e.code not in (3, 4):
            raise
        row["reason"] = "no station"
        return row
    row["km"] = w["source"]["km"]
    if not w["answer"]:
        row["reason"] = w["reason"]
        return row
    reach = core.cone_reach_km(w["ws"])
    hit = core._in_cone(x["lat"], x["lon"], x["pos"], w)
    fac = core.facility_table(core.classify_points(x["points"], x["lat"], x["lon"], w["wd"], reach)) \
        if len(x["points"]) else pd.DataFrame(columns=["ai", "status"])
    others = fac[(fac["status"] == "inside") & (fac["ai"].map(core._ai_key) != core._ai_key(x["ai"]))]
    row.update(scored=True, hit=bool(hit), other=len(others), cone_tab=fac)
    if baseline:
        hourly, obs = shift_inputs(w["source"], x["t"], x["lat"], x["lon"])
        row["table"] = core.shift_table(hourly, obs, x["t"], (x["lat"], x["lon"]), x["pos"])
    return row


def run_cone(data_dir: str, n: int = 999) -> dict:
    sh, recs, excluded, clustered_out = _qualified(data_dir)
    rows = []
    with aqs_year_cache([(x["lat"], x["lon"]) for x in recs]):
        for x in recs:
            rows.append(_cone_row(x))

    def near(r):
        return r["km"] is not None and r["km"] <= STATION_NEAR_KM

    def far(r):
        return r["km"] is not None and r["km"] > STATION_NEAR_KM

    groups = {"all": rows, "station_le_10km": [r for r in rows if near(r)],
              "station_10_25km": [r for r in rows if far(r)],
              "eric": [r for r in rows if r["eric"]], "non_eric": [r for r in rows if not r["eric"]]}
    stats = {k: _group_stats(v, n) for k, v in groups.items()}
    allg = stats["all"]
    res = {"test": "C", "run_date": date.today().isoformat(), "replicates": n,
           "rows": len(sh), "excluded": dict(sorted(excluded.items())), "qualifying": len(rows) + clustered_out,
           "clustered_out": clustered_out, "verdict": allg["verdict"], "groups": stats}
    with open(_p(data_dir, "test-C-result.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    return res


def _print_cone(res: dict) -> None:
    print(f"sheet rows: {res['rows']}; excluded: {sum(res['excluded'].values())} "
          f"{res['excluded']}; qualifying: {res['qualifying']}; repeats merged: {res['clustered_out']}")
    for k, g in res["groups"].items():
        rate = "n/a" if g["rate"] is None else f"{g['rate']:.0%}"
        p = "n/a" if g["p"] is None else f"{g['p']:.3f}"
        med = "n/a" if g["median_other_in_cone"] is None else f"{g['median_other_in_cone']:g}"
        print(f"{k}: scored {g['scored']}, hits {g['hits']}, rate {rate}, p {p}, "
              f"median other facilities in cone {med}, no answer {g['no_answer']}")
    print(f"Test C: {res['verdict']}")
    if res["verdict"] == "FAIL":
        print("UNVALIDATED: cone failed its pre-declared rule (SKILL.md, Validation status).")


# --- Test H: the HYSPLIT ensemble ---------------------------------------------------------------

H_CAP_COMPARE = 15
H_NAMED_MAX_KM = 10.0
H_HOURS = 6.0


def _day_period_bytes(day) -> int:
    """Bytes in one 3-hour period of that day's NAM12 archive file, from its index record."""
    import ctrace

    url = ctrace.NAM12_URL.format(y=day.year, m=day.month, d=day.day)
    try:
        return core.arl_layout(ctrace._range_get(url, 0, ctrace.HEAD_BYTES - 1))["period_bytes"]
    except ValueError as e:
        raise Stop(5, f"{url}: {e}") from e


def met_bytes_needed(starts: list, met_dir: str, hours_back: float = H_HOURS) -> int:
    """Bytes `fetch_met` would download for these trajectory starts, taken in this order.

    It follows fetch_met's own rule: a day is skipped when a cut already on disk holds the needed
    periods. A cut planned for an earlier start in this list counts too, so a day shared by many
    complaints is paid for once.
    """
    import ctrace

    os.makedirs(met_dir, exist_ok=True)
    planned: dict = {}
    pb: dict = {}
    need = 0
    for start in starts:
        by_day: dict = {}
        for day, idx in core.met_periods(start, hours_back):
            by_day.setdefault(day, []).append(idx)
        for day, idxs in by_day.items():
            lo, hi = idxs[0], idxs[-1]
            if any(a <= lo and hi <= b for a, b in planned.get(day, [])):
                continue
            if ctrace._cut_covering(met_dir, day, lo, hi):
                continue
            if day not in pb:
                pb[day] = _day_period_bytes(day)
            need += (hi - lo + 1) * pb[day]
            planned.setdefault(day, []).append((lo, hi))
    return need


def _hy_start(x: dict) -> pd.Timestamp:
    return x["t"].floor("h") + pd.Timedelta(hours=1)


def _trace(x: dict, hdir: str, met_dir: str, yes: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(members' endpoints at both heights, facility table) for one complaint."""
    import shutil
    import tempfile

    import ctrace

    files = ctrace.fetch_met(_hy_start(x), H_HOURS, met_dir, yes)
    work = tempfile.mkdtemp(prefix="ctrace-hysplit-")
    try:
        runs = [ctrace.run_ens(hdir, os.path.join(work, f"h{h:g}"), _hy_start(x), x["lat"], x["lon"], h,
                               H_HOURS, files).assign(run_h=h) for h in ctrace.HEIGHTS_M]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    traj = pd.concat(runs, ignore_index=True)
    tab, _ = ctrace.hysplit_table(traj, x["points"], x["lat"], x["lon"], core.RADIUS_KM)
    return traj, tab


def _named_hit(x: dict, traj: pd.DataFrame, tab: pd.DataFrame) -> bool:
    key = core._ai_key(x["ai"])
    mine = tab[tab["ai"].map(core._ai_key) == key]
    if len(mine):
        return bool((mine["status"] == "passed near").any())
    # No ERIC release point of this AI within the radius: its position came from EDMS or FRS.
    one = pd.DataFrame([{"lat": x["pos"][0], "lon": x["pos"][1]}])
    return bool(core.passed_near(traj, one)["hit"].iloc[0])


def run_hysplit(data_dir: str, yes: bool = False, n: int = 999) -> dict:
    import ctrace

    sh, recs, excluded, clustered_out = _qualified(data_dir)
    scored_x, answered = [], []
    unscored: dict = {}
    with aqs_year_cache([(x["lat"], x["lon"]) for x in recs]):
        for x in recs:
            row = _cone_row(x, baseline=False)
            if row["scored"] and x["named_km"] <= H_NAMED_MAX_KM:
                answered.append((x, row))
                continue
            why = row["reason"] if not row["scored"] else "named distance"
            unscored[why] = unscored.get(why, 0) + 1
            scored_x.append(x)
    compare = answered[:H_CAP_COMPARE]
    todo = scored_x + [x for x, _ in compare]

    met_dir = os.path.join(data_dir, "met")
    need = met_bytes_needed([_hy_start(x) for x in todo], met_dir)
    hdir = ctrace.find_hysplit() if todo else None
    if todo and not hdir:
        raise Stop(3, "install HYSPLIT (NOAA ARL, hysplit-5.x) and set HYSPLIT_DIR to its folder; "
                      "it needs exec/hyts_ens and bdyfiles/")
    if need / 1e6 > ctrace.MET_GATE_MB and not yes:
        raise Stop(4, f"weather download of {need / 1e9:.1f} GB for {len(todo)} complaints "
                      f"({len(scored_x)} H-scored, {len(compare)} H-compare) is over the "
                      f"{ctrace.MET_GATE_MB:.0f} MB gate; agree the size with the user, then pass --yes-download")

    complaints, facs = [], []
    for x in scored_x:
        traj, tab = _trace(x, hdir, met_dir, yes)
        complaints.append({"named_ai": x["ai"], "named_km": x["named_km"], "hit": _named_hit(x, traj, tab)})
        facs.append(pd.DataFrame({"ai": tab["ai"], "km": tab["km"], "hit": tab["status"] == "passed near"}))
    hits = sum(c["hit"] for c in complaints)
    rate = hits / len(complaints) if complaints else None
    p, _ = core.decoy_baseline(complaints, facs, n=n) if complaints else (None, None)
    _, left_out = core.decoy_pools(complaints, facs)
    verdict = core.verdict(len(complaints), int(hits), 1.0 if p is None else p)

    cmp_rows = []
    for x, row in compare:
        _, tab = _trace(x, hdir, met_dir, yes)
        cmp_rows.append(core.changed_answer(row["cone_tab"], tab, x["ai"]))
    changed = sum(r["changed"] for r in cmp_rows)
    res = {"test": "H", "run_date": date.today().isoformat(), "replicates": n, "rows": len(sh),
           "excluded": dict(sorted(excluded.items())), "qualifying": len(recs) + clustered_out,
           "clustered_out": clustered_out, "met_gb": round(need / 1e9, 2), "verdict": verdict,
           "scored": {"scored": len(complaints), "hits": int(hits), "rate": rate, "p": p, "verdict": verdict,
                      "left_out_no_decoy": left_out, "cone_unscored": dict(sorted(unscored.items()))},
           "compare": {"n": len(cmp_rows), "changed": int(changed), "unchanged": len(cmp_rows) - int(changed),
                       "mean_jaccard": float(np.mean([r["jaccard"] for r in cmp_rows])) if cmp_rows else None}}
    with open(_p(data_dir, "test-H-result.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    return res


def _print_hysplit(res: dict) -> None:
    print(f"sheet rows: {res['rows']}; excluded: {sum(res['excluded'].values())} "
          f"{res['excluded']}; qualifying: {res['qualifying']}; repeats merged: {res['clustered_out']}")
    s, c = res["scored"], res["compare"]
    rate = "n/a" if s["rate"] is None else f"{s['rate']:.0%}"
    p = "n/a" if s["p"] is None else f"{s['p']:.3f}"
    print(f"H-scored: {s['scored']} (cone could not score: {s['cone_unscored']}), hits {s['hits']}, "
          f"rate {rate}, p {p}, left out with no decoy {s['left_out_no_decoy']}")
    print(f"H-compare: {c['n']} cone-answered; HYSPLIT changed the answer on {c['changed']}, "
          f"did not on {c['unchanged']} (no pass rule)")
    print(f"weather needed: {res['met_gb']:.2f} GB")
    print(f"Test H: {res['verdict']}")
    if res["verdict"] == "FAIL":
        print("UNVALIDATED: hysplit failed its pre-declared rule (SKILL.md, Validation status).")


def cmd_validate(a) -> int:
    d = a.data_dir
    if not os.path.isdir(d):
        raise Stop(2, f"data dir {d} does not exist")
    if a.validate_cmd == "hysplit":
        res = run_hysplit(d, a.yes_download, a.n)
        _print_hysplit(res)
    else:
        res = run_cone(d, a.n)
        _print_cone(res)
    return EXIT[res["verdict"]]


# --- CLI ----------------------------------------------------------------------------------------

def add_parsers(sub) -> None:
    t = sub.add_parser("testset", help="build, annotate-support and freeze the validation test set")
    ts = t.add_subparsers(dest="testset_cmd", required=True)
    for name, h in [("pool", "search EDMS and write pool.csv and pool-docs.json"),
                    ("sheet", "write the blank annotation sheet in seeded order and the download batches"),
                    ("geocode", "geocode the sheet's location_text through the Census geocoder"),
                    ("wind-check", "record wind-station availability (no speed or direction)"),
                    ("freeze", "record the sheet's SHA-256")]:
        p = ts.add_parser(name, help=h)
        p.add_argument("--data-dir", required=True, help="the share folder holding the test set")
        if name == "sheet":
            p.add_argument("--force", action="store_true", help="rebuild even if the sheet holds annotations")
        p.set_defaults(func=cmd_testset)
    v = sub.add_parser("validate", help="run a pre-declared validation test on the frozen sheet")
    vs = v.add_subparsers(dest="validate_cmd", required=True)
    c = vs.add_parser("cone", help="Test C: is the named facility inside the wind cone")
    c.add_argument("--data-dir", required=True, help="the share folder holding the frozen test set")
    c.add_argument("--n", type=int, default=999, help="baseline replicates (default 999)")
    c.set_defaults(func=cmd_validate)
    h = vs.add_parser("hysplit", help="Test H: is the named facility passed near by a HYSPLIT backward ensemble")
    h.add_argument("--data-dir", required=True, help="the share folder holding the frozen test set")
    h.add_argument("--n", type=int, default=999, help="decoy replicates (default 999)")
    h.add_argument("--yes-download", action="store_true", help="agree to the weather download over the size gate")
    h.set_defaults(func=cmd_validate)


def cmd_testset(a) -> int:
    d = a.data_dir
    if not os.path.isdir(d):
        raise Stop(2, f"data dir {d} does not exist")
    c = a.testset_cmd
    if c == "pool":
        docs = edms_fetch()
        p = pool(docs)
        keep = {str(i) for ids in p["doc_ids"] for i in ids.split(";")}
        with open(_p(d, "pool-docs.json"), "w") as fh:
            json.dump([x for x in docs if str(x["id"]) in keep], fh)
        p.to_csv(_p(d, "pool.csv"), index=False)
        print(f"EDMS Air Quality incident documents fetched: {len(docs)}")
        print(f"documents kept (facility AI, complaint words): {p.attrs['docs_kept']}")
        print(f"  with no T-number: {p.attrs['no_t_number']}")
        print(f"dropped, catch-all AIs only: {p.attrs['catchall_only']}")
        print(f"T-numbers: {len(p)}")
        for k, n in p["kind"].value_counts().items():
            print(f"  {k}: {n}")
        return 0
    if c == "sheet":
        _refuse_if_frozen(d, "rewriting the sheet")
        if os.path.exists(_p(d, "sheet.csv")) and not a.force:
            old = read_sheet(_p(d, "sheet.csv"))
            work = [c for c in SHEET_COLS if c in old and c not in ("seq", "t_number", "doc_ids", "kind")]
            if old[work].apply(lambda col: col.str.strip() != "").any().any():
                raise Stop(4, "sheet.csv holds annotations; pass --force to discard them")
        if not os.path.exists(_p(d, "pool.csv")):
            raise Stop(3, "pool.csv not found; run `testset pool` first")
        sh = build_sheet(read_sheet(_p(d, "pool.csv")))
        sh.to_csv(_p(d, "sheet.csv"), index=False)
        ids = list(dict.fromkeys(i for v in sh["doc_ids"] for i in v.split(";")))
        with open(_p(d, "batches.txt"), "w") as fh:
            for b in batches(ids):
                fh.write(" ".join(b) + "\n")
        print(f"sheet rows: {len(sh)}; documents: {len(ids)}; batches of {BATCH}: {len(batches(ids))}")
        return 0
    if c == "geocode":
        print(f"geocoded rows: {fill_geocode(d)}")
        return 0
    if c == "wind-check":
        print(f"rows checked: {fill_wind(d)}")
        return 0
    rec = freeze(_p(d, "sheet.csv"), d)
    print(f"frozen {rec['rows']} rows, sha256 {rec['sha256']}, {rec['date']}")
    return 0
