#!/usr/bin/env python3
"""complaint-trace: wind at a complaint and the sources upwind of it.

This module holds the I/O side (wind sources, subprocess calls); the arithmetic is in
ctrace_core.py. Outputs are leads, not violation evidence.
"""
from __future__ import annotations

import argparse
import atexit
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

import ctrace_core as core  # also puts ../monitor-wind on sys.path
import ctrace_testset
import mwind

Stop = mwind.Stop

WIND_CODES = "61101,61102,61103,61104"
AQS_TIMEOUT_S = 900


def bayou_root() -> str | None:
    r = os.environ.get("BAYOU_ROOT")
    if r:
        return r
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sib = os.path.join(os.path.dirname(here), "bayou")
    if os.path.isdir(os.path.join(sib, "skills")):
        return sib
    cache = os.path.join(os.path.dirname(os.path.dirname(here)), "bayou")
    if os.path.isdir(cache):
        import re

        vs = sorted(os.listdir(cache), key=lambda s: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)])
        if vs:
            return os.path.join(cache, vs[-1])
    return None


def aqs_wind_sites(lat: float, lon: float, year: int, km: float = 10.0) -> list[dict]:
    """AQS wind monitors within `km` of a point, from the cached AirData hourly_WIND zip only.

    Never downloads: aqs.py is run without --yes, so a zip that is missing or stale (a national
    file of tens of MB) makes it exit non-zero and this returns []. One dict per site/POC with its
    rows in a temp CSV, which is removed at exit.
    """
    root = bayou_root()
    if not root:
        return []
    script = os.path.join(root, "skills", "public-air-monitors", "aqs.py")
    tmp = tempfile.mkdtemp(prefix="ctrace-aqs-")
    atexit.register(shutil.rmtree, tmp, True)
    out = os.path.join(tmp, "wind.csv")
    cmd = [sys.executable, script, "airdata", "--file", "hourly_WIND", "--year", str(year),
           "--near", f"{lat},{lon}", "--radius-km", str(km), "--param", WIND_CODES, "--out", out]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=AQS_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if r.returncode != 0 or not os.path.exists(out):
        return []
    rows = pd.read_csv(out, dtype=str, keep_default_na=False)
    sites = []
    for (sid, poc), g in rows.groupby(["site_id", "poc"], sort=True):
        la, lo = float(g["latitude"].iloc[0]), float(g["longitude"].iloc[0])
        path = os.path.join(tmp, f"{sid}_{poc}.csv")
        g.to_csv(path, index=False)
        sites.append({"site_id": sid, "poc": poc, "lat": la, "lon": lo,
                      "km": float(core.mw.haversine_km(lat, lon, la, lo)), "rows_path": path})
    return sorted(sites, key=lambda s: s["km"])


def _aqs_candidates(lat: float, lon: float, hours: list[pd.Timestamp]) -> tuple[list[dict], list[str]]:
    """Sites with their hourly wind, nearest first, merged across the years the two hours span."""
    years = sorted({h.year for h in hours})
    by_key, warns = {}, []
    for y in years:
        found = aqs_wind_sites(lat, lon, y)
        if not found:
            warns.append(f"AQS wind for {y} not cached or no monitor within {mwind.WARN_KM:g} km; using ASOS")
            continue
        for s in found:
            k = (s["site_id"], s["poc"])
            if k in by_key:
                by_key[k]["rows_path"] += "," + s["rows_path"]
            else:
                by_key[k] = dict(s)
    return sorted(by_key.values(), key=lambda s: s["km"]), warns


def _complete(hourly: pd.DataFrame, hours: list[pd.Timestamp]) -> bool:
    got = hourly[hourly["hour_utc"].isin(hours) & hourly["ws"].notna()]
    return got["hour_utc"].nunique() == len(hours)


def _gate(km: float, max_km: float, label: str) -> list[str]:
    return mwind._station_gate(km, max_km, label)


def wind_at(t_utc, lat: float, lon: float, station: str | None = None, wind_file: str | None = None,
            max_station_km: float = 25.0) -> tuple[dict, list[str]]:
    """The two-hour wind behind a complaint and where it came from.

    Order: a monitor-wind hourly file, a named ASOS station, an AQS wind monitor within 10 km that
    has both hours, then the nearest ASOS. The result carries `source` (kind, id, name, km).
    """
    t = pd.Timestamp(t_utc)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    hours = core.wind_hours(t)
    warns: list[str] = []

    if wind_file:
        hourly, meta = mwind.read_joined(wind_file)
        src = dict(meta.get("wind") or {})
        src = {"kind": "file", "id": src.get("id") or src.get("site_id") or os.path.basename(wind_file),
               "name": src.get("name", ""), "km": src.get("km")}
        out = core.wind_sample(hourly, t)
        out["source"] = src
        return out, list(meta.get("warnings", []))

    if station is None:
        sites, aw = _aqs_candidates(lat, lon, hours)
        warns += aw
        for s in sites:
            try:
                hourly = mwind.read_aqs_wind(s["rows_path"], s["site_id"], s["poc"])
            except Stop:
                continue
            if not _complete(hourly, hours):
                warns.append(f"AQS wind site {s['site_id']} ({s['km']:.1f} km) lacks wind for both hours")
                continue
            hourly = hourly.assign(n_obs=1)
            out = core.wind_sample(hourly, t)
            out["source"] = {"kind": "aqs-site", "id": s["site_id"], "name": f"POC {s['poc']}", "km": s["km"]}
            return out, warns
        near = mwind.nearest_asos(lat, lon)
        if not near:
            raise Stop(3, "no ASOS station found near the complaint; pass --station or --wind-file")
        st = near[0]
    else:
        st = mwind.asos_station(station)
        if st is None:
            raise Stop(2, f"station {station} not in IEM network LA_ASOS")
        st["km"] = float(core.mw.haversine_km(lat, lon, st["lat"], st["lon"]))

    warns += _gate(st["km"], max_station_km, f"ASOS {st['id']} ({st['name']})")
    day = t.normalize()
    obs = mwind.fetch_asos(st["id"], day - pd.Timedelta(days=1), day + pd.Timedelta(hours=47, minutes=59))
    # A NaN here would read as True downstream and turn a steady hour into "variable".
    obs = obs.assign(variable=obs["variable"].map(lambda v: bool(v) if pd.notna(v) else False).astype(bool))
    out = core.wind_sample(core.mw.hourly_from_obs(obs), t, obs)
    out["source"] = {"kind": "asos", "id": st["id"], "name": st["name"], "km": st["km"]}
    return out, warns



POLLUTANTS = ("VOC, Total - tons", "Particulate matter (10 microns or less) - tons", "Hydrogen sulfide - lb",
              "Sulfur dioxide - tons", "Nitrogen Oxides - tons")
_BASELINE_YEAR = "1900"  # ERIC's legacy pseudo-year; never the inventory year for a complaint.


def load_eric():
    root = bayou_root()
    path = os.path.join(root, "skills", "ldeq-eric-emissions", "eric.py") if root else None
    if not path or not os.path.exists(path):
        raise Stop(3, "bayou's ldeq-eric-emissions/eric.py not found; set BAYOU_ROOT")
    spec = importlib.util.spec_from_file_location("eric", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def eric_year(t_utc, eric=None) -> int:
    """Latest ERIC inventory year not after the complaint's year."""
    eric = eric or load_eric()
    year = pd.Timestamp(t_utc).year
    have = sorted(int(y) for y in eric.available_years() if str(y) != _BASELINE_YEAR)
    ok = [y for y in have if y <= year]
    return ok[-1] if ok else have[0]


def _coord(v):
    # xlrd gives "" for a blank cell; 0 is a placeholder, not a place off Africa.
    return float(v) if isinstance(v, (int, float)) and v != 0 else None


def release_points(lat: float, lon: float, year: int, radius_km: float = 25.0, eric=None):
    """ERIC release points within `radius_km`, unioned over POLLUTANTS and keyed per stack.

    Rows without usable coordinates are counted in meta["skipped_no_coords"], never placed at 0,0.
    """
    eric = eric or load_eric()
    by: dict = {}
    retrieved = None
    for name in POLLUTANTS:
        code = eric.code_for(eric.resolve_one(name), year)
        if not code:
            continue
        rep = eric.radius_report(year, code, lat, lon, radius_km * 1000.0)
        retrieved = rep.get("retrieved") or retrieved
        for r in (rep.get("actual") or {}).get("rows", []):
            rp = r.get("Release Point ID") or r.get("Source ID")
            d = by.setdefault((r["AI Number"], rp), {
                "ai": r["AI Number"], "ai_name": r.get("AI Name"), "rp_id": rp,
                "source": r.get("Source Description"), "source_type": r.get("Source Type"),
                "lat": _coord(r.get("Release Point Latitude (dec. deg)")),
                "lon": _coord(r.get("Release Point Longitude (dec. deg)")), "pollutants": []})
            short = name.split(" - ")[0]
            if short not in d["pollutants"]:
                d["pollutants"].append(short)
    kept = [d for d in by.values() if d["lat"] is not None and d["lon"] is not None]
    cols = ["ai", "ai_name", "rp_id", "source", "source_type", "lat", "lon", "pollutants"]
    df = pd.DataFrame(kept, columns=cols)
    meta = {"year": year, "pollutants": list(POLLUTANTS), "skipped_no_coords": len(by) - len(kept),
            "retrieved": retrieved}
    return df, meta



# --- validation tier, limits and outputs -----------------------------------------------------

# Validation results (SKILL.md, Validation status). None = not run, True = PASS, False = FAIL,
# "incomplete" = too few cases to score. C is the cone's local check, H the HYSPLIT method.
# Changed only by recording a validation run.
VALIDATION = {"C": None, "H": None}

LIMITS = (
    "**Limits.** This output is a lead, not evidence. A cone or trajectory that places a release "
    "point upwind says only that the wind could have carried air from that direction; it does not "
    "show the facility caused the complaint, and a facility outside it is not cleared. Complaints "
    "are tested against the sources the inventory lists, so a nearby facility that is not "
    "inventoried cannot appear, and a facility that draws complaints can look upwind more often "
    "simply because residents name it (circularity). Wind at a distant station, terrain, "
    "recirculation, and several sources on one bearing all weaken the reading. Under La. R.S. "
    "30:2383.10, monitoring data cannot by itself show that a stationary source is in violation."
)
CAMRA = (
    "**Data source & limitations (CAMRA).** An input to this output came from a low-cost sensor, "
    "not an EPA Federal Reference or Equivalent Method instrument under 40 CFR Parts 50/58. Under "
    "Louisiana's Community Air Monitoring Reliability Act (La. R.S. 30:2383.1 et seq.), data from "
    "non-FRM/FEM monitors cannot by itself demonstrate that a stationary source is in violation of "
    "environmental law or a permit, and is not offered here as such. It is provided for public "
    "awareness, investigation and research, and to support a request for official monitoring or "
    "investigation by LDEQ/EPA, not as a legal conclusion."
)


def tier(cmd: str) -> tuple[str, bool]:
    """(tier line, validated?) for a command, from VALIDATION."""
    key = "H" if cmd == "hysplit" else "C"
    v = VALIDATION[key]
    if v is False:
        return ("Tier: failed. UNVALIDATED: a validation test failed (SKILL.md, Validation "
                "status). This output is not a finding."), False
    if v is True:
        return (f"Tier: exploratory. Local validation {key} passed (SKILL.md, Validation status); "
                "read the output as a lead."), True
    return ("Tier: exploratory. Validation is pending or incomplete (SKILL.md, Validation "
            "status); read the output as a lead."), False


def write_outputs(out_dir: str, stem: str, cmd: str, title: str, meta: dict, table: pd.DataFrame,
                  body: list[str]) -> None:
    """Write <stem>.md, <stem>.csv and <stem>.json. The report ends with LIMITS."""
    os.makedirs(out_dir, exist_ok=True)
    line, _ = tier(cmd)
    out = [f"# {title}", "", line, ""]
    out += [f"WARNING: {w}" for w in meta.get("warnings", [])]
    out += [""] + body + [""]
    if meta.get("sensor_input"):
        out += [CAMRA, ""]
    out.append(LIMITS)
    with open(os.path.join(out_dir, f"{stem}.md"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    table.to_csv(os.path.join(out_dir, f"{stem}.csv"), index=False)
    rows = json.loads(table.to_json(orient="records"))
    with open(os.path.join(out_dir, f"{stem}.json"), "w") as fh:
        json.dump({"command": cmd, "tier": line, "meta": meta, "rows": rows}, fh, indent=2, default=str)


def read_incident(path: str) -> dict:
    """Time, place and text from a bayou incident-log record (one JSON file)."""
    try:
        with open(path) as fh:
            rec = json.load(fh)
        time_text = rec["observed"]["start_utc"]
        loc = rec["location"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Stop(2, f"{path}: not a bayou incident-log record ({e})") from e
    lat, lon = loc.get("lat"), loc.get("lon")
    if lat is None or lon is None:
        raise Stop(2, f"{path}: the incident has no coordinates; geocode it or pass --lat/--lon")
    return {"time_text": time_text, "lat": float(lat), "lon": float(lon),
            "description": rec.get("description") or "", "type": rec.get("type")}


def _fmt_km(v) -> str:
    return "unknown km" if v is None or pd.isna(v) else f"{float(v):.1f} km"


def _hour_line(h: dict) -> str:
    if h["ws"] is None or pd.isna(h["ws"]):
        return f"- {h['hour']:%Y-%m-%d %H:00}Z: no wind"
    wd = "variable" if pd.isna(h["wd"]) else f"{h['wd']:.0f} deg"
    flag = " (calm)" if h["calm"] else " (variable)" if h["variable"] else ""
    return f"- {h['hour']:%Y-%m-%d %H:00}Z: {h['ws']:.1f} m/s from {wd}, {h['n_obs']} obs{flag}"


def _cone_body(tm: dict, tz: str, radius: float, wind: dict,
               table: pd.DataFrame, meta_pts: dict) -> list[str]:
    src = wind["source"]
    b = [f"Complaint time: {tm['local']} local = {tm['utc']:%Y-%m-%d %H:%M}Z"]
    if tm["ambiguous"]:
        alt = tm["alt_utc"]
        b += [f"AMBIGUOUS TIME: this local time occurs twice (daylight saving ends). Reading 1 "
              f"(used): {tm['local']} = {tm['utc']:%Y-%m-%d %H:%M}Z. Reading 2: "
              f"{alt.tz_convert(tz).isoformat()} = {alt:%Y-%m-%d %H:%M}Z. Rerun with an explicit "
              "offset in --time to trace the other reading."]
    b += [f"Wind source: {src['kind']} {src['id']} {src.get('name') or ''}".rstrip()
          + f", {_fmt_km(src.get('km'))} from the complaint", "", "Wind, per hour:"]
    b += [_hour_line(h) for h in wind["per_hour"]]
    if wind["answer"]:
        reach = core.cone_reach_km(wind["ws"])
        b += ["", f"Answer: wind from {wind['wd']:.0f} deg at {wind['ws']:.1f} m/s; cone half-width "
              f"{core.HALF_WIDTH:g} deg, reach {reach:.1f} km (two-hour travel, bounded "
              f"{core.REACH_MIN_KM:g}-{core.REACH_MAX_KM:g} km)."]
    else:
        b += ["", f"Wind answer: no answer: {wind['reason']}. The cone cannot be drawn."]
    b += [f"Release points: ERIC {meta_pts['year']} inventory within {radius:g} km, "
          f"{meta_pts['skipped_no_coords']} skipped for lacking coordinates.", ""]
    n_in = int((table["status"] == "inside").sum()) if len(table) else 0
    if wind["answer"]:
        b.append(f"{n_in} facilities have a release point inside the cone.")
    else:
        b += ["No facility can be placed in or out of the cone. Candidates are listed by distance "
              "with status `no answer`. HYSPLIT (`hysplit`) is the second method for this case.",
              f"{len(table)} facilities have a release point within {radius:g} km."]
    b.append("")
    if len(table):
        b += ["| facility | AI | status | km | bearing | offset | release pts | flag |",
              "|---|---|---|---|---|---|---|---|"]
        for r in table.itertuples():
            off = "" if pd.isna(r.offset) else f"{r.offset:+.0f}"
            far = f"far (> {core.FAR_KM:g} km)" if r.far else ""
            b.append(f"| {r.ai_name} | {r.ai} | {r.status} | {r.km:.1f} | {r.bearing:.0f} | {off} | "
                     f"{r.n_rp} | {far} |")
    else:
        b.append("No release points within the radius.")
    if len(table) and table["far"].any():
        b += ["", f"`far` marks a facility whose nearest release point is more than {core.FAR_KM:g} "
              "km away; the wind at that distance is the least certain."]
    return b


def _table_for(points: pd.DataFrame, lat: float, lon: float, wind: dict, radius: float) -> pd.DataFrame:
    cols = ["ai", "ai_name", "status", "km", "bearing", "offset", "rp_id", "n_rp", "far"]
    if points.empty:
        return pd.DataFrame(columns=cols)
    if wind["answer"]:
        axis, reach = wind["wd"], core.cone_reach_km(wind["ws"])
    else:
        axis, reach = None, None
    t = core.facility_table(core.classify_points(points, lat, lon, axis, reach, radius))
    # Inside first, then by distance, so the reader meets the answer before the context.
    return t.assign(_r=t["status"].map(core._RANK)).sort_values(["_r", "km"], kind="stable") \
            .drop(columns="_r").reset_index(drop=True)


def cmd_cone(a) -> int:
    if a.incident:
        inc = read_incident(a.incident)
        time_text, lat, lon = inc["time_text"], inc["lat"], inc["lon"]
    else:
        if not a.time or a.lat is None or a.lon is None:
            raise Stop(2, "give --incident, or --time with --lat and --lon")
        time_text, lat, lon = a.time, a.lat, a.lon
    try:
        tm = core.to_utc(time_text, a.tz)
    except ValueError as e:
        raise Stop(2, str(e)) from e
    wind, warns = wind_at(tm["utc"], lat, lon, a.station, a.wind_file, a.max_station_km)
    year = eric_year(tm["utc"])
    points, pmeta = release_points(lat, lon, year, a.radius)
    table = _table_for(points, lat, lon, wind, a.radius)
    if tm["ambiguous"]:
        warns.append("ambiguous local time: the earlier reading was traced; see the report for both")
    body = _cone_body(tm, a.tz, a.radius, wind, table, pmeta)
    meta = {"time": {"local": tm["local"], "utc": str(tm["utc"]), "ambiguous": tm["ambiguous"],
                     "alt_utc": None if tm["alt_utc"] is None else str(tm["alt_utc"])},
            "wind": {"source": wind["source"], "answer": wind["answer"], "reason": wind["reason"],
                     "ws": None if pd.isna(wind["ws"]) else wind["ws"],
                     "wd": None if pd.isna(wind["wd"]) else wind["wd"]},
            "points": pmeta, "radius_km": a.radius, "warnings": warns, "sensor_input": a.sensor_input}
    write_outputs(a.out, "cone", "cone", "Complaint trace: wind cone", meta, table, body)
    line, _ = tier("cone")
    print(line)
    n_in = int((table["status"] == "inside").sum()) if len(table) else 0
    print(f"{len(table)} facilities, {n_in} inside; wrote {os.path.join(a.out, 'cone.md')}")
    return 0


# --- ARL weather for HYSPLIT ----------------------------------------------------------------

NAM12_URL = "https://www.ready.noaa.gov/data/archives/nam12/{y:04d}/{m:02d}/{y:04d}{m:02d}{d:02d}_nam12"
HEAD_BYTES = 8192
MET_GATE_MB = 50.0


def _range_get(url: str, first: int, last: int, timeout: int = 300) -> bytes:
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    import requests

    try:
        r = requests.get(url, headers={"Range": f"bytes={first}-{last}", "User-Agent": "bayou-lab complaint-trace"},
                         timeout=timeout)
    except requests.RequestException as e:
        raise Stop(5, f"source down: {url}: {e}") from e
    if r.status_code == 404:
        raise Stop(3, f"no NAM12 archive file at {url}")
    if r.status_code != 206:
        # A 200 would mean the server ignored the range and sent the whole day.
        raise Stop(5, f"source down: {url}: HTTP {r.status_code} for a byte range")
    return r.content


def _period_label_ok(label: bytes, day, idx: int) -> bool:
    if label[14:18] != b"INDX":
        return False
    try:
        y, m, d, h = (int(label[i:i + 2]) for i in (0, 2, 4, 6))
    except ValueError:
        return False
    return (2000 + y, m, d, h) == (day.year, day.month, day.day, idx * core.PERIOD_H)


def _cut_name(day, lo: int, hi: int) -> str:
    return f"{day:%Y%m%d}_nam12_{lo * core.PERIOD_H:02d}-{hi * core.PERIOD_H:02d}.bin"


def _cut_covering(met_dir: str, day, lo: int, hi: int) -> str | None:
    """A cut file already on disk for this day that holds periods lo..hi intact."""
    for name in sorted(os.listdir(met_dir)):
        m = re.fullmatch(rf"{day:%Y%m%d}_nam12_(\d\d)-(\d\d)\.bin", name)
        if not m:
            continue
        flo, fhi = int(m[1]) // core.PERIOD_H, int(m[2]) // core.PERIOD_H
        if flo > lo or fhi < hi:
            continue
        path = os.path.join(met_dir, name)
        try:
            with open(path, "rb") as f:
                pb = core.arl_layout(f.read(HEAD_BYTES))["period_bytes"]
        except ValueError:
            continue
        if os.path.getsize(path) != (fhi - flo + 1) * pb:
            continue
        # A renamed or hand-placed file can have the right size, so every period label is checked.
        with open(path, "rb") as f:
            labels_ok = True
            for k in range(fhi - flo + 1):
                f.seek(k * pb)
                labels_ok &= _period_label_ok(f.read(core.ARL_LABEL), day, flo + k)
        if labels_ok:
            return path
    return None


def fetch_met(start_utc, hours_back: float, met_dir: str, yes: bool) -> list[str]:
    """Cut the NAM12 periods a trace needs from NOAA's daily files, one cut file per UTC day.

    A day is reused only when an existing cut file already holds every period it needs; otherwise
    that day's whole needed range is read again.
    """
    os.makedirs(met_dir, exist_ok=True)
    by_day: dict = {}
    for day, idx in core.met_periods(start_utc, hours_back):
        by_day.setdefault(day, []).append(idx)
    plan, paths = [], []
    for day, idxs in by_day.items():
        lo, hi = idxs[0], idxs[-1]
        # hyts_ens aborts on an ARL file holding one period (a trace that ends at 00 UTC needs
        # only that day's first period), so every cut carries a neighbouring period.
        if lo == hi:
            if hi < core.PERIODS_PER_DAY - 1:
                hi += 1
            else:
                lo -= 1
        have = _cut_covering(met_dir, day, lo, hi)
        if have:
            paths.append(have)
            continue
        url = NAM12_URL.format(y=day.year, m=day.month, d=day.day)
        try:
            pb = core.arl_layout(_range_get(url, 0, HEAD_BYTES - 1))["period_bytes"]
        except ValueError as e:
            raise Stop(5, f"{url}: {e}") from e
        plan.append((day, lo, hi, url, pb))
        paths.append(os.path.join(met_dir, _cut_name(day, lo, hi)))
    need = sum((hi - lo + 1) * pb for _, lo, hi, _, pb in plan)
    if need / 1e6 > MET_GATE_MB and not yes:
        raise Stop(4, f"weather download of {need / 1e6:.0f} MB is over the {MET_GATE_MB:.0f} MB gate; "
                      "agree the size with the user, then pass --yes-download")
    for day, lo, hi, url, pb in plan:
        final = os.path.join(met_dir, _cut_name(day, lo, hi))
        part = final + ".part"
        try:
            with open(part, "wb") as f:
                for idx in range(lo, hi + 1):
                    blob = _range_get(url, idx * pb, (idx + 1) * pb - 1)
                    if len(blob) != pb or not _period_label_ok(blob[:core.ARL_LABEL], day, idx):
                        raise Stop(5, f"{url}: period {idx} is not the expected INDX period for {day}")
                    f.write(blob)
            os.replace(part, final)
        finally:
            if os.path.exists(part):
                os.remove(part)
    return paths


# --- HYSPLIT run ----------------------------------------------------------------------------

RUN_TIMEOUT_S = 600
HEIGHTS_M = (10.0, 100.0)
MET_DIR_DEFAULT = "~/.cache/bayou-lab/complaint-trace/met"


def find_hysplit() -> str | None:
    """The HYSPLIT install folder: HYSPLIT_DIR, else the parent of the folder holding hyts_ens on PATH.

    A folder counts only with exec/hyts_ens and bdyfiles/ (the terrain and land-use files the
    model reads at start-up). A HYSPLIT_DIR that is set but wrong is not second-guessed from PATH.
    """
    env = os.environ.get("HYSPLIT_DIR")
    if env:
        cand = [os.path.abspath(os.path.expanduser(env))]
    else:
        exe = shutil.which("hyts_ens")
        # realpath: a hyts_ens symlinked into a bin folder must lead back to the real install.
        cand = [os.path.dirname(os.path.dirname(os.path.realpath(exe)))] if exe else []
    for c in cand:
        if os.access(os.path.join(c, "exec", "hyts_ens"), os.X_OK) and os.path.isdir(os.path.join(c, "bdyfiles")):
            return c
    return None


# Ensemble, from the HYSPLIT 5.5.0 user guide (Trajectory / Special Runs / Ensemble) and read
# against a run of the bundled sample data:
#   hyts_ens repeats one backward trajectory 27 times. Each member shifts the start position by
#   one weather-grid cell in x, in y, or neither (-1, 0, +1 each) and by 0.01 sigma in the
#   vertical (about 250 m near the ground), 3 x 3 x 3 = 27. The members therefore sample how
#   sensitive the path is to small errors in the gridded wind; they are not independent
#   forecasts. The guide advises a start height of at least about 250 m because the vertical
#   offset goes both ways; the 10 m and 100 m heights used here are below that, so the lower
#   members are shifted against the ground and the spread is not symmetric.
#   The documented defaults (one grid cell, 0.01 sigma) are the ones wanted, and the run needs no
#   SETUP.CFG: tdump is the default output name and endpoints are written hourly by default, so
#   none is written. hyts_ens starts only the first start point in CONTROL (checked on 5.5.0),
#   so each height is its own run, and the output holds one trajectory per member.
#   The tdump header is: met-grid count, one line per grid, the trajectory count with direction
#   and vertical-motion method, one line per start point, the diagnostic-variable list, then one
#   row per member and output time (age in hours is negative for a backward run).
def run_ens(hdir: str, work: str, start_utc, lat: float, lon: float, height_m: float,
            hours_back: float, met_files: list[str]) -> pd.DataFrame:
    """One backward ensemble run from a single start height; the members' endpoints."""
    os.makedirs(work, exist_ok=True)
    # Weather files are linked next to CONTROL and named "./": HYSPLIT limits the length of the
    # directory and file strings in CONTROL, and a cache path can exceed it.
    met = []
    for path in met_files:
        link = os.path.join(work, os.path.basename(path))
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(path), link)
        met.append(("./", os.path.basename(path)))
    with open(os.path.join(work, "CONTROL"), "w") as fh:
        fh.write(core.control_text(start_utc, lat, lon, height_m, hours_back, met, "./", "tdump"))
    # The terrain files are found through an absolute path so the run does not depend on where
    # the work folder sits relative to the install.
    src = os.path.join(hdir, "bdyfiles", "ASCDATA.CFG")
    head = open(src).read().splitlines()[:5] if os.path.exists(src) else [
        "-90.0  -180.0  lat/lon of lower left corner (last record in file)",
        "1.0     1.0    lat/lon spacing in degrees between data points",
        "180     360    lat/lon number of data points", "2              default land use category",
        "0.2            default roughness length (meters)"]
    with open(os.path.join(work, "ASCDATA.CFG"), "w") as fh:
        fh.write("\n".join(head + [f"'{os.path.join(hdir, 'bdyfiles')}/'  directory location of data files"]) + "\n")
    exe = os.path.join(hdir, "exec", "hyts_ens")
    try:
        r = subprocess.run([exe], cwd=work, capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        raise Stop(5, f"hyts_ens did not finish in {RUN_TIMEOUT_S} s") from e
    except OSError as e:
        raise Stop(5, f"could not run {exe}: {e}") from e
    tail = "\n".join((r.stdout + r.stderr).splitlines()[-20:])
    if r.returncode != 0:
        raise Stop(5, f"hyts_ens exited {r.returncode}:\n{tail}")
    out = os.path.join(work, "tdump")
    df = core.read_tdump(open(out).read()) if os.path.exists(out) else None
    if df is None or df.empty:
        msg = os.path.join(work, "MESSAGE")
        more = "\n".join(open(msg).read().splitlines()[-20:]) if os.path.exists(msg) else tail
        raise Stop(5, f"hyts_ens wrote no trajectories:\n{more}")
    return df


# --- hysplit command ------------------------------------------------------------------------

def _join_heights(v) -> str:
    return ", ".join(x for x in str(v).split(",") if x) if isinstance(v, str) else ""


def hysplit_table(traj: pd.DataFrame, points: pd.DataFrame, lat: float, lon: float,
                  radius: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(table, release points in range with their hit flags).

    The table has one row per facility: passed near if any release point was, with the nearest
    approach. The second frame is what the members plot needs, so passed_near runs once.
    """
    cols = ["ai", "ai_name", "status", "min_km", "heights", "km", "rp_id", "n_rp"]
    if points.empty:
        return pd.DataFrame(columns=cols), points

    d = points.copy()
    d["km"] = core.mw.haversine_km(lat, lon, d["lat"].to_numpy(float), d["lon"].to_numpy(float))
    d = d[d["km"] <= radius]
    if d.empty:
        return pd.DataFrame(columns=cols), d
    d = core.passed_near(traj, d)
    rows = []
    for ai, g in d.groupby("ai", sort=False):
        near = g.sort_values("min_km", na_position="last").iloc[0]
        hs = sorted({h for v in g.loc[g["hit"], "heights"] for h in v.split(",") if h}, key=float)
        rows.append({"ai": ai, "ai_name": near["ai_name"],
                     "status": "passed near" if g["hit"].any() else "not passed near",
                     "min_km": near["min_km"], "heights": ",".join(hs), "km": near["km"],
                     "rp_id": near["rp_id"], "n_rp": len(g)})
    t = pd.DataFrame(rows, columns=cols)
    t["_r"] = (t["status"] != "passed near").astype(int)
    t = t.sort_values(["_r", "min_km"], kind="stable", na_position="last").drop(columns="_r").reset_index(drop=True)
    return t, d


def plot_members(path: str, traj: pd.DataFrame, points: pd.DataFrame, lat: float, lon: float, title: str) -> None:
    """Member paths for each start height, release points coloured by hit, the complaint marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7))
    colors = {10.0: "tab:blue", 100.0: "tab:orange"}
    for h, g in traj.groupby("run_h", sort=True):
        c = colors.get(h, "tab:green")
        for i, (_, m) in enumerate(g.groupby("member")):
            m = m.sort_values("age_h", ascending=False)
            ax.plot(m["lon"], m["lat"], color=c, alpha=0.25, lw=0.8)
            w = m[m["age_h"] >= -core.FIRST_H]
            ax.plot(w["lon"], w["lat"], color=c, alpha=0.7, lw=1.6, label=f"{h:g} m start" if i == 0 else None)
    pad = 0.06
    x0, x1 = min(traj["lon"].min(), lon) - pad, max(traj["lon"].max(), lon) + pad
    y0, y1 = min(traj["lat"].min(), lat) - pad, max(traj["lat"].max(), lat) + pad
    if len(points):
        inside = points[points["lon"].between(x0, x1) & points["lat"].between(y0, y1)]
        for hit, col, lab in ((True, "red", "release point, passed near"), (False, "0.45", "release point, not passed near")):
            s = inside[inside["hit"] == hit]
            ax.scatter(s["lon"], s["lat"], c=col, s=34, marker="s", edgecolors="k", linewidths=0.4, label=lab if len(s) else None, zorder=4)
    ax.scatter([lon], [lat], marker="*", s=240, c="gold", edgecolors="k", zorder=5, label="complaint")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(1.0 / np.cos(np.radians(lat)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _hysplit_body(tm: dict, tz: str, start, hours: float, n_members: dict, met_n: int, radius: float,
                  table: pd.DataFrame, meta_pts: dict) -> list[str]:
    b = [f"Complaint time: {tm['local']} local = {tm['utc']:%Y-%m-%d %H:%M}Z"]
    if tm["ambiguous"]:
        alt = tm["alt_utc"]
        b += [f"AMBIGUOUS TIME: this local time occurs twice (daylight saving ends). Reading 1 "
              f"(used): {tm['local']} = {tm['utc']:%Y-%m-%d %H:%M}Z. Reading 2: "
              f"{alt.tz_convert(tz).isoformat()} = {alt:%Y-%m-%d %H:%M}Z. Rerun with an explicit "
              "offset in --time to trace the other reading."]
    runs = "; ".join(f"{h:g} m: {n} members" for h, n in n_members.items())
    b += [f"HYSPLIT backward run from {start:%Y-%m-%d %H:%M}Z (the end of the complaint hour), "
          f"{hours:g} h back, NAM 12 km weather ({met_n} file{'s' if met_n != 1 else ''}), start heights "
          f"above ground: {runs}.",
          "The members offset the weather grid by one cell horizontally and 0.01 sigma vertically; "
          "they show how much the path depends on small wind errors, not independent forecasts.",
          f"A release point counts as passed near when any member at either height comes within "
          f"{core.PASS_KM:g} km of it between trajectory age 0 and -{core.FIRST_H:g} h.",
          "At the 10 m and 100 m starts the ensemble's vertical-offset members can follow a different "
          "branch than the unshifted start (HYSPLIT's guide advises starts of at least about 250 m), "
          "so \"any member passed near\" is generous.",
          f"Release points: ERIC {meta_pts['year']} inventory within {radius:g} km, "
          f"{meta_pts['skipped_no_coords']} skipped for lacking coordinates.", ""]
    n_hit = int((table["status"] == "passed near").sum()) if len(table) else 0
    b.append(f"{n_hit} {'facility' if n_hit == 1 else 'facilities'} passed near; "
             f"{len(table)} {'facility has' if len(table) == 1 else 'facilities have'} a release point within {radius:g} km.")
    b.append("")
    if len(table):
        b += ["| facility | AI | status | min km | height (m) | release pts |", "|---|---|---|---|---|---|"]
        for r in table.itertuples():
            mk = "n/a" if pd.isna(r.min_km) else f"{r.min_km:.1f}"
            b.append(f"| {r.ai_name} | {r.ai} | {r.status} | {mk} | {_join_heights(r.heights)} | {r.n_rp} |")
        b += ["", "`min km` is the closest any member at any height came to the facility's nearest "
              f"release point in the first {core.FIRST_H:g} h; `height` lists the start heights that came within "
              f"{core.PASS_KM:g} km."]
    else:
        b.append("No release points within the radius.")
    return b


def cmd_hysplit(a) -> int:
    if a.incident:
        inc = read_incident(a.incident)
        time_text, lat, lon = inc["time_text"], inc["lat"], inc["lon"]
    else:
        if not a.time or a.lat is None or a.lon is None:
            raise Stop(2, "give --incident, or --time with --lat and --lon")
        time_text, lat, lon = a.time, a.lat, a.lon
    try:
        tm = core.to_utc(time_text, a.tz)
    except ValueError as e:
        raise Stop(2, str(e)) from e
    hdir = find_hysplit()
    if not hdir:
        env = os.environ.get("HYSPLIT_DIR")
        why = f"HYSPLIT_DIR={env} has no exec/hyts_ens with bdyfiles/; " if env else ""
        raise Stop(3, why + "install HYSPLIT (NOAA ARL, hysplit-5.x) and set HYSPLIT_DIR to its folder, "
                            "or put its exec directory on PATH; it needs exec/hyts_ens and bdyfiles/")
    start = tm["utc"].floor("h") + pd.Timedelta(hours=1)
    year = eric_year(tm["utc"])
    points, pmeta = release_points(lat, lon, year, a.radius)
    met_dir = os.path.expanduser(a.met_dir or os.environ.get("CTRACE_MET_DIR") or MET_DIR_DEFAULT)
    met_files = fetch_met(start, a.hours, met_dir, a.yes_download)
    work = tempfile.mkdtemp(prefix="ctrace-hysplit-")
    try:
        runs = []
        for h in HEIGHTS_M:
            df = run_ens(hdir, os.path.join(work, f"h{h:g}"), start, lat, lon, h, a.hours, met_files)
            runs.append(df.assign(run_h=h))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    traj = pd.concat(runs, ignore_index=True)
    table, flagged = hysplit_table(traj, points, lat, lon, a.radius)
    warns = []
    if tm["ambiguous"]:
        warns.append("ambiguous local time: the earlier reading was traced; see the report for both")
    n_members = {h: int(g["member"].nunique()) for h, g in traj.groupby("run_h", sort=True)}
    body = _hysplit_body(tm, a.tz, start, a.hours, n_members, len(met_files), a.radius, table, pmeta)
    meta = {"time": {"local": tm["local"], "utc": str(tm["utc"]), "ambiguous": tm["ambiguous"],
                     "alt_utc": None if tm["alt_utc"] is None else str(tm["alt_utc"])},
            "run": {"start_utc": str(start), "hours_back": a.hours, "heights_m": list(HEIGHTS_M),
                    "members": {f"{h:g}": n for h, n in n_members.items()}, "met": a.met,
                    "met_files": [os.path.basename(f) for f in met_files],
                    "pass_km": core.PASS_KM, "first_h": core.FIRST_H},
            "points": pmeta, "radius_km": a.radius, "warnings": warns, "sensor_input": a.sensor_input}
    write_outputs(a.out, "hysplit", "hysplit", "Complaint trace: HYSPLIT backward ensemble", meta, table, body)
    plot_members(os.path.join(a.out, "hysplit-members.png"), traj, flagged, lat, lon,
                 f"Backward ensemble from {start:%Y-%m-%d %H:%M}Z, {a.hours:g} h; bold = first {core.FIRST_H:g} h")
    line, _ = tier("hysplit")
    print(line)
    n_hit = int((table["status"] == "passed near").sum()) if len(table) else 0
    print(f"{len(table)} facilities, {n_hit} passed near; wrote {os.path.join(a.out, 'hysplit.md')}")
    return 0


# --- health ---------------------------------------------------------------------------------

def _hysplit_version(hdir: str, timeout: float = 5.0) -> str | None:
    """First version-looking token hyts_ens prints, or None.

    Run with no stdin and in an empty folder: with no CONTROL file it may prompt or fail, and
    either way it must not hang health.
    """
    with tempfile.TemporaryDirectory(prefix="ctrace-ver-") as d:
        try:
            r = subprocess.run([os.path.join(hdir, "exec", "hyts_ens")], cwd=d, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=timeout)
        except (subprocess.TimeoutExpired, OSError):
            return None
    m = re.search(r"\d+(?:\.\d+)+", r.stdout + r.stderr)
    return m.group(0) if m else None


def _aqs_cached_years() -> list[int]:
    """Years of hourly_WIND zips in aqs.py's cache; never downloads."""
    import glob

    cache = os.path.expanduser("~/.cache/bayou/aqs-airdata")
    root = bayou_root()
    path = os.path.join(root, "skills", "public-air-monitors", "aqs.py") if root else None
    if path and os.path.exists(path):
        try:
            spec = importlib.util.spec_from_file_location("aqs", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cache = mod.CACHE
        except Exception:
            pass
    return sorted(int(m.group(1)) for f in glob.glob(os.path.join(cache, "hourly_WIND_*.zip"))
                  if (m := re.search(r"_(\d{4})\.zip$", f)))


def cmd_health(a) -> int:
    ok = True
    try:
        mwind._get(mwind.IEM_NET, params={"network": "LA_ASOS"}, timeout=30)
        print("ok    IEM ASOS network")
    except Stop as e:
        ok = False
        print(f"DOWN  IEM ASOS network: {e}")
    yrs = _aqs_cached_years()
    print(f"{'ok' if yrs else 'absent':5} AQS hourly_WIND cached years"
          f"{': ' + ', '.join(map(str, yrs)) if yrs else ' (none; aqs.py needs --yes to download)'}")
    try:
        eric = load_eric()
        newest = max(int(y) for y in eric.available_years() if str(y) != _BASELINE_YEAR)
        print(f"ok    bayou {bayou_root()}; eric.py importable, newest year {newest}")
    except Exception as e:
        ok = False
        print(f"DOWN  bayou / eric.py: {e}")
    hdir = find_hysplit()
    if hdir:
        v = _hysplit_version(hdir)
        print(f"ok    HYSPLIT {hdir}{', version ' + v if v else ' (hyts_ens printed no version)'}")
    else:
        print("absent HYSPLIT (only `hysplit` needs it; set HYSPLIT_DIR)")
    try:
        day = pd.Timestamp("2025-10-01")
        _range_get(NAM12_URL.format(y=day.year, m=day.month, d=day.day), 0, HEAD_BYTES - 1, timeout=30)
        print("ok    ARL NAM12 archive head")
    except Stop as e:
        print(f"DOWN  ARL NAM12 archive head (only `hysplit` needs it): {e}")
    if a.data_dir:
        try:
            with tempfile.NamedTemporaryFile(dir=a.data_dir):
                pass
            print("ok    --data-dir writable")
        except OSError as e:
            print(f"DOWN  --data-dir not writable: {e.strerror}")
    return 0 if ok else 5


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ctrace.py", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cone", help="the wind cone behind one complaint and the release points in it")
    c.add_argument("--time", help="complaint time; text without an offset is local time in --tz")
    c.add_argument("--tz", default="America/Chicago")
    c.add_argument("--lat", type=float)
    c.add_argument("--lon", type=float)
    c.add_argument("--incident", help="a bayou incident-log record (JSON); gives time and place")
    c.add_argument("--radius", type=float, default=core.RADIUS_KM, help="km (default 25)")
    w = c.add_mutually_exclusive_group()
    w.add_argument("--station", help="ASOS station id, instead of the nearest wind source")
    w.add_argument("--wind-file", help="a monitor-wind hourly file")
    c.add_argument("--max-station-km", type=float, default=25.0)
    c.add_argument("--sensor-input", action="store_true", help="the complaint rests on a low-cost sensor")
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_cone)
    h = sub.add_parser("hysplit", help="a HYSPLIT backward ensemble from one complaint and the release points it passed near")
    h.add_argument("--time", help="complaint time; text without an offset is local time in --tz")
    h.add_argument("--tz", default="America/Chicago")
    h.add_argument("--lat", type=float)
    h.add_argument("--lon", type=float)
    h.add_argument("--incident", help="a bayou incident-log record (JSON); gives time and place")
    h.add_argument("--hours", type=float, default=6.0, help="hours to trace back (default 6)")
    h.add_argument("--met", choices=["nam12"], default="nam12")
    h.add_argument("--met-dir", help="weather cache (default CTRACE_MET_DIR, else ~/.cache/bayou-lab/complaint-trace/met)")
    h.add_argument("--yes-download", action="store_true", help="agree to a weather download over the size gate")
    h.add_argument("--radius", type=float, default=core.RADIUS_KM, help="km (default 25)")
    h.add_argument("--sensor-input", action="store_true", help="the complaint rests on a low-cost sensor")
    h.add_argument("--out", required=True)
    h.set_defaults(func=cmd_hysplit)
    hl = sub.add_parser("health", help="check the sources, bayou and HYSPLIT")
    hl.add_argument("--data-dir", help="also check that this folder is writable")
    hl.set_defaults(func=cmd_health)
    ctrace_testset.add_parsers(sub)
    return p


def main(argv=None) -> int:
    p = build_parser()
    try:
        a = p.parse_args(argv)
    except SystemExit as e:
        return 0 if e.code in (0, None) else 2
    try:
        return a.func(a)
    except Stop as e:
        print(str(e), file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
