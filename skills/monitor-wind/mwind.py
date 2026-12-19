#!/usr/bin/env python3
"""monitor-wind: a reference monitor's hourly record against wind.

Run through uv (see SKILL.md for the full line):
  uv run -q --no-project --with numpy --with pandas --with scipy --with matplotlib \
      --with requests --with truststore python3 mwind.py <command> ...

Exit codes: 1 test failed, 2 usage, 3 no data, 4 gate refused, 5 source down or INCOMPLETE.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

import mwind_core as core

KT_MS = 0.514444
MPH_MS = 0.44704
CACHE = os.path.expanduser("~/.cache/bayou-lab/monitor-wind")

# IEM answers HTTP 429 to a client that sends uncached requests back to back, which a sheet of
# complaints at different stations does. Spacing them out keeps a long run under the limit.
IEM_PAUSE_S = float(os.environ.get("MWIND_IEM_PAUSE_S", "10"))
_last_iem = [0.0]
R_CACHE = os.path.expanduser("~/.cache/bayou-lab/R")
IEM_ASOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_NET = "https://mesonet.agron.iastate.edu/geojson/network.php"
AIRDATA_LIST = "https://aqs.epa.gov/aqsweb/airdata/file_list.csv"
# An airport this far from the monitor may not see the same wind; past MAX_KM it is refused.
WARN_KM, MAX_KM = 10.0, 25.0
SPEED_CODES = {"61101": "scalar", "61103": "resultant"}
DIR_CODES = {"61102": "scalar", "61104": "resultant"}


class Stop(Exception):
    """A clean stop with an exit code and a message for the user."""

    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code


# --- HTTP -------------------------------------------------------------------------------------

def _get(url: str, params=None, timeout=120) -> bytes:
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    import requests

    try:
        r = requests.get(url, params=params, timeout=timeout,
                         headers={"User-Agent": "bayou-lab monitor-wind"})
        r.raise_for_status()
    except requests.RequestException as e:
        raise Stop(5, f"source down: {url}: {e}") from e
    return r.content


# --- readers ----------------------------------------------------------------------------------

def _read_ref_rows(path: str) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in path.split(",")]
    df = pd.concat(frames, ignore_index=True)
    need = {"site_id", "poc", "parameter_code", "sample_start_utc", "value"}
    if not need <= set(df.columns):
        raise Stop(2, f"{path}: not bayou reference-schema rows (missing {sorted(need - set(df.columns))})")
    return df


def _one_monitor(df: pd.DataFrame, site, poc, codes, what: str) -> pd.DataFrame:
    if site:
        df = df[df["site_id"] == site]
    if poc:
        df = df[df["poc"] == str(poc)]
    if codes:
        df = df[df["parameter_code"].isin(codes)]
    if df.empty:
        raise Stop(3, f"no {what} rows left after --site/--poc/--param")
    return df


def read_reference(path: str, site: str | None, poc: str | None, param: str | None):
    """Pollutant rows from bayou reference-schema CSV(s) for exactly one site/POC/parameter.

    Several monitors in the input stop with exit 2 and the list, rather than mixing them.
    """
    df = _one_monitor(_read_ref_rows(path), site, poc, [param] if param else None, "pollutant")
    keys = sorted(set(zip(df["site_id"], df["poc"], df["parameter_code"])))
    if len(keys) > 1:
        listing = "\n".join(f"  {s}/{p}/{c}" for s, p, c in keys)
        raise Stop(2, f"{len(keys)} monitors (site/POC/parameter) in {path}; choose one with "
                      f"--site, --poc and --param:\n{listing}")
    first = df.iloc[0]
    out = pd.DataFrame({
        "hour_utc": pd.to_datetime(df["sample_start_utc"], utc=True),
        "value": pd.to_numeric(df["value"], errors="coerce"),
    }).dropna(subset=["value"])
    n0 = len(out)
    out = out.drop_duplicates("hour_utc", keep="first").sort_values("hour_utc").reset_index(drop=True)
    meta = {
        "site_id": first["site_id"], "poc": first["poc"], "parameter_code": first["parameter_code"],
        "parameter": first.get("parameter", ""), "unit": first.get("unit", ""),
        "lat": _float(first.get("latitude")), "lon": _float(first.get("longitude")),
        "method_type": first.get("method_type", ""),
        "durations": sorted(set(df.get("duration", pd.Series([""])))),
        "rows": int(len(out)), "duplicate_hours_dropped": int(n0 - len(out)),
    }
    return out, meta


def _float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def read_plain(path: str, time_col: str, tz: str, value_col: str) -> pd.DataFrame:
    """A plain CSV. `tz` is required: AQS local times are standard time all year, so name it
    (e.g. Etc/GMT+6 for CST) rather than letting a DST zone shift every reading.

    Readings more often than hourly (sensors) are averaged into UTC hours [h, h+1). An hour is
    kept when it holds at least 75% of the readings the file's median spacing implies; what was
    done is recorded in attrs["averaged"].
    """
    if not tz:
        raise Stop(2, "--tz is required for a plain CSV")
    df = pd.read_csv(path)
    for c in (time_col, value_col):
        if c not in df.columns:
            raise Stop(2, f"{path}: no column {c!r}")
    t = pd.to_datetime(df[time_col])
    if t.dt.tz is None:
        try:
            t = t.dt.tz_localize(tz, ambiguous="raise", nonexistent="raise")
        except Exception as e:  # pytz/zoneinfo ambiguous or nonexistent local times
            raise Stop(2, f"{path}: local time {e} cannot be placed in {tz} (a daylight-saving "
                          f"change repeats or skips it). Give times in UTC, or a fixed-offset zone "
                          f"such as Etc/GMT+6 if the logger kept standard time all year.") from e
    out = pd.DataFrame({"t": t.dt.tz_convert("UTC"),
                        "value": pd.to_numeric(df[value_col], errors="coerce")}).dropna()
    out = out.drop_duplicates("t").sort_values("t")
    out["hour_utc"] = out["t"].dt.floor("h")
    if (out["t"] == out["hour_utc"]).all():
        return out[["hour_utc", "value"]].reset_index(drop=True)
    step = float(out["t"].diff().dropna().median() / pd.Timedelta(minutes=1))
    need = max(1, int(np.ceil(0.75 * 60.0 / step)))
    g = out.groupby("hour_utc")["value"].agg(["mean", "size"])
    keep = g[g["size"] >= need]
    h = pd.DataFrame({"hour_utc": keep.index, "value": keep["mean"].to_numpy()})
    h.attrs["averaged"] = {"interval_min": step, "min_per_hour": need,
                           "hours_dropped_incomplete": int((g["size"] < need).sum()),
                           "rows": int(len(df))}
    return h.reset_index(drop=True)


def _speed_ms(values: pd.Series, units: pd.Series) -> pd.Series:
    u = units.str.lower()
    f = np.where(u.str.contains("knot"), KT_MS,
                 np.where(u.str.contains("mile"), MPH_MS, 1.0))
    return values * f


def read_aqs_wind(path: str, site: str | None, poc: str | None) -> pd.DataFrame:
    """Hourly wind from reference-schema rows of AirData hourly_WIND.

    61101/61102 are scalar speed/direction and 61103/61104 the resultant (vector) pair. The
    resultant pair is used for an hour when both halves are present, since it is the same
    u/v averaging the ASOS path uses; otherwise the scalar pair.
    """
    df = _one_monitor(_read_ref_rows(path), site, poc,
                      list(SPEED_CODES) + list(DIR_CODES), "wind")
    keys = sorted(set(zip(df["site_id"], df["poc"])))
    if len(keys) > 1:
        listing = "\n".join(f"  {s}/{p}" for s, p in keys)
        raise Stop(2, f"{len(keys)} wind monitors (site/POC) in {path}; choose one with "
                      f"--wind-site and --wind-poc:\n{listing}")
    df = df.assign(t=pd.to_datetime(df["sample_start_utc"], utc=True),
                   v=pd.to_numeric(df["value"], errors="coerce"))
    sp = df[df["parameter_code"].isin(SPEED_CODES)].copy()
    sp["v"] = _speed_ms(sp["v"], sp["unit"].fillna(""))
    piv_s = sp.pivot_table(index="t", columns="parameter_code", values="v", aggfunc="first")
    piv_d = df[df["parameter_code"].isin(DIR_CODES)].pivot_table(
        index="t", columns="parameter_code", values="v", aggfunc="first")
    w = piv_s.join(piv_d, how="outer")
    for c in ("61101", "61102", "61103", "61104"):
        if c not in w:
            w[c] = np.nan
    res = w["61103"].notna() & w["61104"].notna()
    out = pd.DataFrame({
        "hour_utc": w.index,
        "ws": np.where(res, w["61103"], w["61101"]),
        "wd": np.where(res, w["61104"], w["61102"]),
        "pair": np.where(res, "resultant", "scalar"),
    }).dropna(subset=["ws"]).reset_index(drop=True)
    out["wd"] = out["wd"] % 360.0
    out["calm"] = out["ws"] < core.CALM_MS
    out["variable"] = ~out["calm"] & out["wd"].isna()
    first = df.iloc[0]
    out.attrs["meta"] = {"site_id": first["site_id"], "poc": first["poc"],
                         "lat": _float(first.get("latitude")), "lon": _float(first.get("longitude"))}
    return out


def fetch_asos(station: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> pd.DataFrame:
    """ASOS observations from IEM in [start_utc, end_utc], cached by station and window.

    IEM's day2 is exclusive, so the request runs one day past end_utc and is trimmed here.
    Returns time_utc, ws_ms, wd_deg, variable (VRB or a missing direction with wind blowing).
    """
    st = station.upper()
    st = st[1:] if len(st) == 4 and st.startswith("K") else st
    s, e = pd.Timestamp(start_utc).tz_convert("UTC"), pd.Timestamp(end_utc).tz_convert("UTC")
    d2 = (e + pd.Timedelta(days=1)).normalize()
    os.makedirs(os.path.join(CACHE, "asos"), exist_ok=True)
    cpath = os.path.join(CACHE, "asos", f"{st}_{s:%Y%m%d}_{d2:%Y%m%d}.csv")
    if os.path.exists(cpath):
        with open(cpath, "rb") as fh:
            body = fh.read()
    else:
        params = [("station", st), ("data", "drct"), ("data", "sknt"),
                  ("year1", s.year), ("month1", s.month), ("day1", s.day),
                  ("year2", d2.year), ("month2", d2.month), ("day2", d2.day),
                  ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"),
                  ("missing", "M"), ("trace", "T"), ("direct", "no"),
                  ("report_type", "3"), ("report_type", "4")]
        wait = _last_iem[0] + IEM_PAUSE_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            body = _get(IEM_ASOS, params=params, timeout=600)
        finally:
            _last_iem[0] = time.monotonic()
        with open(cpath + ".part", "wb") as fh:
            fh.write(body)
        os.replace(cpath + ".part", cpath)
    raw = pd.read_csv(io.BytesIO(body), dtype=str)
    if raw.empty or "valid" not in raw:
        raise Stop(3, f"IEM returned no observations for {st} {s:%Y-%m-%d}..{e:%Y-%m-%d}")
    t = pd.to_datetime(raw["valid"], utc=True)
    ws = pd.to_numeric(raw["sknt"], errors="coerce") * KT_MS
    wd = pd.to_numeric(raw["drct"], errors="coerce")
    obs = pd.DataFrame({"time_utc": t, "ws_ms": ws, "wd_deg": wd})
    obs["variable"] = obs["wd_deg"].isna() & (obs["ws_ms"] > 0)
    obs = obs.dropna(subset=["ws_ms"])
    return obs[(obs["time_utc"] >= s) & (obs["time_utc"] <= e)].reset_index(drop=True)


def nearest_asos(lat: float, lon: float, network: str = "LA_ASOS") -> list[dict]:
    g = json.loads(_get(IEM_NET, params={"network": network}))
    out = []
    for f in g.get("features", []):
        x, y = f["geometry"]["coordinates"][:2]
        p = f.get("properties", {})
        out.append({"id": p.get("sid") or f.get("id"), "name": p.get("sname", ""),
                    "lat": float(y), "lon": float(x),
                    "km": float(core.haversine_km(lat, lon, y, x))})
    return sorted(out, key=lambda d: d["km"])


def asos_station(station: str, network: str = "LA_ASOS") -> dict | None:
    g = json.loads(_get(IEM_NET, params={"network": network}))
    st = station.upper()
    st = st[1:] if len(st) == 4 and st.startswith("K") else st
    for f in g.get("features", []):
        p = f.get("properties", {})
        if (p.get("sid") or f.get("id")) == st:
            x, y = f["geometry"]["coordinates"][:2]
            return {"id": st, "name": p.get("sname", ""), "lat": float(y), "lon": float(x)}
    return None


def join(pol: pd.DataFrame, wind: pd.DataFrame) -> pd.DataFrame:
    """Inner join on the UTC hour. Local clock times never enter the key."""
    w = wind[["hour_utc", "ws", "wd", "calm", "variable"]].drop_duplicates("hour_utc")
    j = pol[["hour_utc", "value"]].merge(w, on="hour_utc", how="inner")
    return j.sort_values("hour_utc").reset_index(drop=True)


# --- joined-file I/O --------------------------------------------------------------------------

def write_joined(df: pd.DataFrame, meta: dict, path: str) -> None:
    with open(path, "w") as fh:
        fh.write("# monitor-wind joined hourly file (UTC hour-beginning)\n")
        fh.write("# meta: " + json.dumps(meta, sort_keys=True, default=str) + "\n")
        for line in meta.get("warnings", []):
            fh.write(f"# WARNING: {line}\n")
        out = df.copy()
        out["hour_utc"] = out["hour_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        out.to_csv(fh, index=False)


def read_joined(path: str) -> tuple[pd.DataFrame, dict]:
    meta, skip = {}, 0
    with open(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            skip += 1
            if line.startswith("# meta: "):
                meta = json.loads(line[len("# meta: "):])
    df = pd.read_csv(path, skiprows=skip)
    df["hour_utc"] = pd.to_datetime(df["hour_utc"], utc=True)
    for c in ("calm", "variable"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    return df, meta


# --- commands ---------------------------------------------------------------------------------

def _station_gate(km: float, max_km: float, label: str) -> list[str]:
    if km > max_km:
        raise Stop(4, f"{label} is {km:.1f} km from the monitor, beyond {max_km:g} km; its wind may "
                      f"not be the monitor's. Use site wind (--wind), or raise --max-station-km "
                      f"and say so in the output.")
    if km > WARN_KM:
        return [f"{label} is {km:.1f} km from the monitor (more than {WARN_KM:g} km); "
                f"local winds there may differ."]
    return []


def cmd_join(a) -> int:
    if a.pollutant:
        pol, pmeta = read_reference(a.pollutant, a.site, a.poc, a.param)
    else:
        pol = read_plain(a.plain, a.time_col, a.tz, a.value_col)
        pmeta = {"lat": a.lat, "lon": a.lon, "source_file": os.path.basename(a.plain)}
        if "averaged" in pol.attrs:
            pmeta["averaged"] = pol.attrs["averaged"]
            av = pol.attrs["averaged"]
            print(f"averaged {av['rows']} readings ({av['interval_min']:g} min apart) into hours; "
                  f"{av['hours_dropped_incomplete']} hours with fewer than {av['min_per_hour']} "
                  f"readings dropped")
    if a.lat is not None:
        pmeta["lat"], pmeta["lon"] = a.lat, a.lon
    pmeta["low_cost"] = bool(a.low_cost)
    if pol.empty:
        raise Stop(3, "no pollutant hours")
    lat, lon = pmeta.get("lat"), pmeta.get("lon")
    warnings = []
    if a.wind:
        wind = read_aqs_wind(a.wind, a.wind_site, a.wind_poc)
        wm = wind.attrs["meta"]
        km = float(core.haversine_km(lat, lon, wm["lat"], wm["lon"])) if lat == lat else float("nan")
        src = {"kind": "aqs-site", "site_id": wm["site_id"], "poc": wm["poc"], "km": km,
               "pairs": wind["pair"].value_counts().to_dict()}
        if km == km:
            warnings += _station_gate(km, a.max_station_km, f"wind site {wm['site_id']}")
    else:
        if lat is None or lat != lat:
            raise Stop(2, "monitor coordinates unknown; give --lat and --lon")
        if a.asos_auto:
            cands = nearest_asos(lat, lon, a.network)
            if not cands:
                raise Stop(5, f"IEM network {a.network} listed no stations")
            st = cands[0]
        else:
            st = asos_station(a.asos, a.network)
            if st is None:
                raise Stop(2, f"station {a.asos} not in IEM network {a.network}")
            st["km"] = float(core.haversine_km(lat, lon, st["lat"], st["lon"]))
        warnings += _station_gate(st["km"], a.max_station_km, f"ASOS {st['id']} ({st['name']})")
        s = pol["hour_utc"].min()
        e = pol["hour_utc"].max() + pd.Timedelta(minutes=59)
        wind = core.hourly_from_obs(fetch_asos(st["id"], s, e))
        src = {"kind": "asos", "station": st["id"], "name": st["name"], "km": round(st["km"], 2),
               "bearing_deg": round(float(core.bearing_deg(lat, lon, st["lat"], st["lon"])), 1)}
    j = join(pol, wind)
    if j.empty:
        raise Stop(3, "no hour has both a pollutant value and wind")
    counts = {"pollutant_hours": int(len(pol)), "wind_hours": int(len(wind)),
              "joined": int(len(j)), "calm": int(j["calm"].sum()),
              "variable": int(j["variable"].sum())}
    meta = dict(monitor=pmeta, wind=src, counts=counts, warnings=warnings,
                period=[f"{j['hour_utc'].min():%Y-%m-%dT%H:%MZ}", f"{j['hour_utc'].max():%Y-%m-%dT%H:%MZ}"])
    write_joined(j, meta, a.out)
    for w in warnings:
        print("WARNING: " + w)
    print(f"wind: {json.dumps(src, default=str)}")
    print("hours: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    print(f"-> {a.out}")
    return 0


def cmd_health(a) -> int:
    ok = True
    for label, url, params in (("IEM ASOS network", IEM_NET, {"network": "LA_ASOS"}),
                               ("AirData file list", AIRDATA_LIST, None)):
        try:
            _get(url, params=params, timeout=30)
            print(f"ok    {label}")
        except Stop as e:
            ok = False
            print(f"DOWN  {label}: {e}")
    r = shutil.which("Rscript")
    libs = sorted(glob.glob(os.path.join(R_CACHE, "openair-*")))
    print(f"{'ok' if r else 'absent':5} Rscript (only `validate openair` needs it){'' if not r else ': ' + r}")
    print(f"{'ok' if libs else 'absent':5} openair cache library{': ' + os.path.basename(libs[-1]) if libs else ''}")
    return 0 if ok else 5


# --- tiers, limits and reports ----------------------------------------------------------------

# Validation results (SKILL.md, Validation status). None = not yet run, True = PASS,
# False = FAIL, "incomplete" = too few sites. Changed only by recording a validation run.
# Test A, 2026-12-16, openair 3.2.0 on mydata: counts PASS, surfaces PASS.
# Test B, 2026-12-16: INCOMPLETE (no site could be scored).
VALIDATION = {"A_counts": True, "A_surface": True, "B": "incomplete"}

LIMITS = (
    "**Limits.** This output is a lead, not evidence. A sector with a high conditional "
    "probability says that when concentrations were high the wind tended to come from that "
    "direction; it does not identify a source, and a facility whose bearing falls in or near it is "
    "named only as lying on that bearing. Wind at a distant station, terrain, recirculation and "
    "several sources on one bearing all weaken the reading. Under La. R.S. 30:2383.10, monitoring "
    "data cannot by itself show that a stationary source is in violation."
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
EXPERIMENTAL = ("EXPERIMENTAL (exploratory): no validation stands behind this command "
                "(SKILL.md, Validation status). Its output is not a finding.")


def tier(cmd: str) -> tuple[str, bool]:
    """(tier line, validated?) for a command, from VALIDATION."""
    a, s, b = VALIDATION["A_counts"], VALIDATION["A_surface"], VALIDATION["B"]
    if cmd in ("sectors", "cpf-series"):
        return "Tier: exploratory. " + EXPERIMENTAL, False
    if a is False or (cmd in ("cpf", "roses") and b is False):
        return ("Tier: failed. UNVALIDATED: a validation test failed (SKILL.md, Validation "
                "status). This output is not a finding."), False
    if cmd == "polar":
        if a is True and s is True:
            return "Tier: published method (openair polarPlot reproduced, test A).", True
        return ("Tier: exploratory. The smoothed surface has not reproduced openair's "
                "(test A); read it as a picture of the data, not a result."), False
    if a is True and b is True:
        return ("Tier: published method (openair counts reproduced, test A; Louisiana "
                "source-oriented SO2 monitors, test B)."), True
    return ("Tier: exploratory. Validation is pending or incomplete (SKILL.md, Validation "
            "status); read the output as a lead."), False


def write_report(path: str, cmd: str, title: str, meta: dict, body: list[str]) -> None:
    line, _ = tier(cmd)
    out = [f"# {title}", "", line, ""]
    w = meta.get("wind") or {}
    if w:
        out.append(f"Wind: {json.dumps(w, default=str)}")
    for x in meta.get("warnings", []):
        out.append(f"WARNING: {x}")
    out += [""] + body + ["", LIMITS]
    if (meta.get("monitor") or {}).get("low_cost"):
        out += ["", CAMRA]
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_sector_bars(table: pd.DataFrame, cols: list[str], title: str, path: str,
                     cands: list[dict] | None = None, width: float = 30) -> None:
    """Stacked polar bars, north up and clockwise, with candidate bearings drawn as rays."""
    plt = _plt()
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    th = np.deg2rad(table.index.to_numpy(dtype=float))
    bottom = np.zeros(len(table))
    cmap = plt.get_cmap("viridis", max(len(cols), 2))
    for i, c in enumerate(cols):
        vals = table[c].fillna(0).to_numpy(dtype=float)
        ax.bar(th, vals, width=np.deg2rad(width) * 0.95, bottom=bottom, color=cmap(i),
               edgecolor="white", label=str(c))
        bottom = bottom + vals
    top = float(bottom.max()) if len(bottom) else 1.0
    for c in cands or []:
        ax.plot([np.deg2rad(c["bearing"])] * 2, [0, top * 1.05], color="crimson", lw=1)
        ax.annotate(c["name"][:24], (np.deg2rad(c["bearing"]), top * 1.05), fontsize=7,
                    color="crimson")
    ax.set_title(title, fontsize=10)
    if len(cols) > 1:
        ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(1.0, 0.0))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def load_candidates(sources: list[str] | None, cand_file: str | None, lat: float, lon: float,
                    width: float = 30) -> list[dict]:
    """Candidate sources from NAME,lat,lon strings and/or bayou `eric.py sources --json`."""
    cands = []
    if cand_file:
        with open(cand_file) as fh:
            j = json.load(fh)
        for r in (j.get("sources", []) if isinstance(j, dict) else j):
            if isinstance(r.get("lat"), (int, float)) and isinstance(r.get("lon"), (int, float)):
                name = "%s: %s" % (r.get("ai_name") or r.get("ai") or "",
                                   r.get("source") or r.get("release_point_id") or "?")
                cands.append({"name": name, "lat": float(r["lat"]), "lon": float(r["lon"])})
    for s in sources or []:
        try:
            name, la, lo = s.rsplit(",", 2)
            cands.append({"name": name, "lat": float(la), "lon": float(lo)})
        except ValueError as e:
            raise Stop(2, f"--source takes NAME,lat,lon, got {s!r}") from e
    if cands and (lat is None or lat != lat):
        raise Stop(2, "monitor coordinates unknown, so bearings cannot be computed")
    for c in cands:
        c["bearing"] = round(float(core.bearing_deg(lat, lon, c["lat"], c["lon"])), 1)
        c["km"] = round(float(core.haversine_km(lat, lon, c["lat"], c["lon"])), 2)
        c["sector"] = int(core.sector_of(np.array([c["bearing"]]), width)[0])
    return cands


def _md_table(df: pd.DataFrame, floatfmt="{:.3g}") -> list[str]:
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v)
                                     for v in r) + " |")
    return out


def _counts_line(attrs: dict) -> str:
    return (f"Hours: {attrs.get('hours')} joined; {attrs.get('calm')} calm (< {core.CALM_MS} m/s) "
            f"and {attrs.get('variable')} variable, both excluded from directions; "
            f"{attrs.get('directional')} with a direction.")


def cmd_roses(a) -> int:
    df, meta = read_joined(a.joined)
    os.makedirs(a.out, exist_ok=True)
    try:
        wr = core.wind_rose(df, a.width)
        v = df["value"].dropna()
        breaks = a.breaks or sorted(set(np.round(np.percentile(v, [0, 50, 75, 90, 95]), 6)))
        pr = core.pollution_rose(df, a.width, [float(x) for x in breaks])
        pc = core.percentile_rose(df, a.width)
        pf = core.polar_freq(df, ws_int=1.0, wd_width=10, stat="mean")
    except core.NoData as e:
        raise Stop(3, str(e)) from e
    wr.to_csv(os.path.join(a.out, "wind-rose.csv"))
    pr.to_csv(os.path.join(a.out, "pollution-rose.csv"))
    pc.to_csv(os.path.join(a.out, "percentile-rose.csv"))
    pf.to_csv(os.path.join(a.out, "polar-freq-mean.csv"), index=False)
    m = meta.get("monitor") or {}
    cands = load_candidates(a.source, a.candidates, m.get("lat"), m.get("lon"), a.width)
    plot_sector_bars(wr, list(wr.columns), "Wind rose (% of hours with a direction, m/s bands)",
                     os.path.join(a.out, "wind-rose.png"), cands, a.width)
    plot_sector_bars(pr, list(pr.columns), "Pollution rose (% of hours, concentration bands)",
                     os.path.join(a.out, "pollution-rose.png"), cands, a.width)
    body = [_counts_line(wr.attrs), "", "Percentile rose (concentration by sector):", ""]
    body += _md_table(pc.reset_index())
    write_report(os.path.join(a.out, "roses-report.md"), "roses", "Wind and pollution roses",
                 meta, body)
    print(tier("roses")[0])
    print(f"-> {a.out}")
    return 0


def parse_duration_h(text: str) -> float:
    """'24h', '14d', '1 HOUR', '24 HOURS', '1 DAY' -> hours."""
    import re

    m = re.fullmatch(r"\s*([\d.]+)\s*([a-zA-Z]+)\s*", str(text))
    if not m:
        raise Stop(2, f"cannot read duration {text!r}")
    n, u = float(m.group(1)), m.group(2).lower()
    if u in ("h", "hr", "hour", "hours"):
        return n
    if u in ("d", "day", "days"):
        return n * 24
    if u in ("m", "min", "minute", "minutes"):
        return n / 60
    raise Stop(2, f"cannot read duration unit {u!r}")


def wind_for(a, start, end, lat, lon) -> tuple[pd.DataFrame, dict, list[str]]:
    """Hourly wind for sample work: a joined/hourly file, AQS site rows, or an ASOS station."""
    if getattr(a, "wind_hourly", None):
        w, m = read_joined(a.wind_hourly)
        return w, m.get("wind") or {"kind": "hourly-file"}, list(m.get("warnings", []))
    if getattr(a, "wind", None):
        w = read_aqs_wind(a.wind, a.wind_site, a.wind_poc)
        return w, {"kind": "aqs-site", **w.attrs["meta"]}, []
    if getattr(a, "asos", None):
        st = asos_station(a.asos, a.network)
        if st is None:
            raise Stop(2, f"station {a.asos} not in IEM network {a.network}")
        warns = []
        if lat is not None and lat == lat:
            st["km"] = float(core.haversine_km(lat, lon, st["lat"], st["lon"]))
            warns = _station_gate(st["km"], a.max_station_km, f"ASOS {st['id']} ({st['name']})")
        else:
            warns = [f"monitor coordinates not given, so the distance to ASOS {st['id']} is unchecked"]
        w = core.hourly_from_obs(fetch_asos(st["id"], start, end))
        return w, {"kind": "asos", **st}, warns
    raise Stop(2, "give a wind source: --wind-hourly, --wind or --asos")


def read_samples(a) -> tuple[pd.DataFrame, dict]:
    """Sample rows with start_utc and end_utc, plus the monitor's coordinates when known."""
    if getattr(a, "reference", False):
        df = _read_ref_rows(a.samples)
        start = pd.to_datetime(df["sample_start_utc"].where(df["sample_start_utc"] != ""), utc=True)
        if start.isna().any():
            if not a.tz:
                raise Stop(2, "some rows lack sample_start_utc; give --tz for sample_start_local "
                              "(AQS local times are standard time: Etc/GMT+6 in Louisiana)")
            loc = pd.to_datetime(df["sample_start_local"]).dt.tz_localize(a.tz).dt.tz_convert("UTC")
            start = start.fillna(loc)
        dur = df["duration"].map(parse_duration_h)
        out = df[["site_id", "poc", "parameter_code", "sample_start_local", "value"]].copy()
        out["start_utc"] = start
        out["end_utc"] = start + pd.to_timedelta(dur, unit="h")
        first = df.iloc[0]
        return out, {"lat": _float(first.get("latitude")), "lon": _float(first.get("longitude"))}
    df = pd.read_csv(a.samples)
    col = a.start_col or a.time_col
    if not col or col not in df.columns:
        raise Stop(2, f"{a.samples}: give --start-col (or --time-col) naming a column")
    if not a.tz:
        raise Stop(2, "--tz is required for sample times (Etc/GMT+6 for AQS local standard time)")
    t = pd.to_datetime(df[col])
    start = (t.dt.tz_localize(a.tz) if t.dt.tz is None else t).dt.tz_convert("UTC")
    out = df.copy()
    out["start_utc"] = start
    if a.end_col:
        e = pd.to_datetime(df[a.end_col])
        out["end_utc"] = (e.dt.tz_localize(a.tz) if e.dt.tz is None else e).dt.tz_convert("UTC")
    elif a.duration:
        out["end_utc"] = start + pd.Timedelta(hours=parse_duration_h(a.duration))
    else:
        raise Stop(2, "give --end-col or --duration")
    return out, {"lat": a.lat, "lon": a.lon}


def cmd_sectors(a) -> int:
    smp, mon = read_samples(a)
    mon["low_cost"] = bool(a.low_cost)
    if smp.empty:
        raise Stop(3, "no samples")
    w, src, warns = wind_for(a, smp["start_utc"].min(), smp["end_utc"].max(), mon["lat"], mon["lon"])
    sec = core.sample_sectors(w, smp, a.width, a.min_frac, a.min_cover)
    out = pd.concat([smp.reset_index(drop=True), sec.reset_index(drop=True)], axis=1)
    for c in ("start_utc", "end_utc"):
        out[c] = out[c].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, "sectors.csv"), index=False)
    vc = out["dominant"].value_counts()
    body = [f"Samples: {len(out)}; labelled with a sector: {int((out['dominant'] != 'mixed').sum())}; "
            f"mixed: {int(vc.get('mixed', 0))}.",
            f"Rule: a sector holding >= {a.min_frac:.0%} of a sample's hours with a direction, "
            f"those hours covering >= {a.min_cover:.0%} of the sample; calm and variable hours "
            f"count against coverage; a tie is mixed.", "",
            "Dominant-sector counts:", ""] + [f"- {k}: {v}" for k, v in vc.items()]
    meta = {"monitor": mon, "wind": src, "warnings": warns}
    write_report(os.path.join(a.out, "sectors-report.md"), "sectors", "Per-sample wind sectors",
                 meta, body)
    print(tier("sectors")[0])
    print(f"{len(out)} samples -> {a.out}")
    return 0


def cmd_cpf(a) -> int:
    if a.series:
        return cmd_cpf_series(a)
    if not a.joined:
        raise Stop(2, "give --joined (hourly) or --series (multi-hour samples)")
    df, meta = read_joined(a.joined)
    if a.low_cost:
        meta["monitor"] = {**(meta.get("monitor") or {}), "low_cost": True}
    return _cpf_out(a, df, meta, "cpf", 1.0, [])


def cmd_cpf_series(a) -> int:
    if not a.duration:
        raise Stop(2, "--series needs --duration (e.g. 24h)")
    a.samples, a.start_col = a.series, a.time_col
    smp, mon = read_samples(a)
    mon["low_cost"] = bool(a.low_cost)
    if a.value_col not in smp.columns:
        raise Stop(2, f"{a.series}: no column {a.value_col!r}")
    w, src, warns = wind_for(a, smp["start_utc"].min(), smp["end_utc"].max(), mon["lat"], mon["lon"])
    sec = core.sample_sectors(w, smp, a.width, a.min_frac, a.min_cover)
    lab = sec["dominant"] != "mixed"
    df = pd.DataFrame({"hour_utc": smp["start_utc"], "value": pd.to_numeric(smp[a.value_col], errors="coerce"),
                       "ws": 1.0, "wd": pd.to_numeric(sec["dominant"].where(lab), errors="coerce"),
                       "calm": False, "variable": False})[lab.to_numpy()].dropna(subset=["value"])
    meta = {"monitor": mon, "wind": src, "warnings": warns}
    note = [f"Series: {os.path.basename(a.series)}, column {a.value_col!r}; {len(smp)} samples of "
            f"{a.duration}, {int(lab.sum())} labelled with a dominant sector, {int((~lab).sum())} mixed "
            f"and left out. Built to read source-apportionment's contributions.csv (its Date "
            f"column is the AQS local-standard sample start).", ""]
    return _cpf_out(a, df, meta, "cpf-series", parse_duration_h(a.duration), note)


def _cpf_out(a, df, meta, cmd, step_h, pre_body) -> int:
    os.makedirs(a.out, exist_ok=True)
    try:
        table, thr = core.cpf(df, a.pct, a.width, a.min_n)
    except core.NoData as e:
        raise Stop(3, str(e)) from e
    peak = core.cpf_peak(table)
    thin = table.loc[~table["eligible"], "center_deg"].tolist()
    if peak is None:
        raise Stop(3, f"every sector has n < {a.min_n} hours with a direction "
                      f"({table.attrs['directional']} in all); no peak can be named. "
                      f"Use a longer period.")
    pinfo = {}
    try:
        p = core.cpf_permutation(df, a.pct, a.width, a.min_n, n_perm=a.n_perm, step_h=step_h,
                                 info=pinfo)
    except core.NoData as e:
        p = None
        meta.setdefault("warnings", []).append(f"no permutation test: {e}")
    m = meta.get("monitor") or {}
    cands = load_candidates(a.source, a.candidates, m.get("lat"), m.get("lon"), a.width)
    for c in cands:
        c["relation"] = core.sector_relation(c["bearing"], peak, a.width)
    table.to_csv(os.path.join(a.out, "cpf.csv"), index=False)
    t, validated = tier(cmd)
    summary = {"tier": t, "validated": validated, "peak_deg": peak, "p": p,
               "threshold": thr, "pct": a.pct, "width": a.width, "min_n": a.min_n,
               "n_perm": a.n_perm, "n_perm_used": pinfo.get("n_used"),
               "n_perm_drawn": pinfo.get("n_drawn"), "ineligible_sectors": thin, "counts": dict(table.attrs),
               "candidates": cands, "wind": meta.get("wind"), "period": meta.get("period")}
    with open(os.path.join(a.out, "cpf.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    plot_sector_bars(table.set_index("center_deg")[["cpf"]],
                     ["cpf"], f"CPF, {a.pct}th percentile (peak {peak}°)",
                     os.path.join(a.out, "cpf-rose.png"), cands, a.width)
    ptxt = "not run" if p is None else (
        f"{p:.3g} ({pinfo['n_used']} usable circular shifts of at least 7 days, of "
        f"{pinfo['n_drawn']} drawn; a shift that leaves no sector with {a.min_n} hours is not used)")
    body = pre_body + [_counts_line(table.attrs),
            f"Threshold: {thr:.4g} ({a.pct}th percentile of non-calm hours).",
            f"Peak sector: {peak}° (±{a.width / 2:g}°), CPF {table.set_index('center_deg').loc[peak, 'cpf']:.3f}; "
            f"permutation p = {ptxt}.",
            f"Sectors with n < {a.min_n} (shown, never the peak): "
            f"{', '.join(f'{x}°' for x in thin) or 'none'}.", ""]
    body += _md_table(table)
    if cands:
        body += ["", "Candidate bearings from the monitor:", ""]
        for c in sorted(cands, key=lambda c: c["km"]):
            body.append(f"- The bearing of {c['name']} ({c['bearing']:.0f}°, {c['km']:.1f} km, "
                        f"sector {c['sector']}°) {c['relation']}.")
    write_report(os.path.join(a.out, "cpf-report.md"), cmd, "Conditional probability function",
                 meta, body)
    print(t)
    print(f"peak {peak}°, p {ptxt}; ineligible: {thin or 'none'}")
    print(f"-> {a.out}")
    return 0


def plot_polar(surf: dict, title: str, path: str, cands: list[dict] | None = None) -> None:
    """The surface in u/v space with north up, rings every 2 m/s and candidate bearings."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 6))
    up = surf["upper"]
    z = np.ma.masked_invalid(surf["z"])
    m = ax.pcolormesh(surf["grid_u"], surf["grid_v"], z, shading="auto", cmap="viridis")
    fig.colorbar(m, ax=ax, shrink=0.8)
    th = np.linspace(0, 2 * np.pi, 361)
    for r in np.arange(2, up + 1e-9, 2):
        ax.plot(r * np.sin(th), r * np.cos(th), color="grey", lw=0.5)
        ax.annotate(f"{r:g} m/s", (r * np.sin(np.pi / 4), r * np.cos(np.pi / 4)), fontsize=6,
                    color="grey")
    for c in cands or []:
        b = np.deg2rad(c["bearing"])
        ax.plot([0, up * np.sin(b)], [0, up * np.cos(b)], color="crimson", lw=1)
        ax.annotate(c["name"][:24], (up * np.sin(b), up * np.cos(b)), fontsize=7, color="crimson")
    ax.set_aspect("equal")
    ax.set_xlim(-up, up), ax.set_ylim(-up, up)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(title + "\n(direction the wind blows from; N up)", fontsize=10)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def cmd_polar(a) -> int:
    df, meta = read_joined(a.joined)
    os.makedirs(a.out, exist_ok=True)
    try:
        surf = core.polar_surface(df, a.stat, a.pct)
    except core.NoData as e:
        raise Stop(3, str(e)) from e
    m = meta.get("monitor") or {}
    cands = load_candidates(a.source, a.candidates, m.get("lat"), m.get("lon"))
    tag = f"polar-{a.stat}"
    grid = pd.DataFrame({"u": surf["grid_u"].ravel(), "v": surf["grid_v"].ravel(),
                         "z": surf["z"].ravel()}).dropna()
    grid.to_csv(os.path.join(a.out, f"{tag}-grid.csv"), index=False)
    surf["bins"].to_csv(os.path.join(a.out, f"{tag}-bins.csv"), index=False)
    label = "mean" if a.stat == "mean" else f"CPF at the {a.pct:g}th percentile (CBPF)"
    plot_polar(surf, f"Bivariate polar plot: {label}", os.path.join(a.out, f"{tag}.png"), cands)
    zi = int(np.nanargmax(surf["z"]))
    pu, pv = surf["grid_u"].ravel()[zi], surf["grid_v"].ravel()[zi]
    body = [f"Statistic: {label}; {surf['bins'].attrs['hours']} hours in "
            f"{len(surf['bins'])} speed x direction bins "
            f"({surf['bins'].attrs['wd_width']}° x {POLAR_WS_NOTE}).",
            f"Smoothing: thin-plate spline, GCV-chosen smoothing {surf['lam']:.3g}"
            + (" (at the edge of the searched range; the surface may be over- or under-smoothed)"
               if surf["lam_at_edge"] else "") + ".",
            f"Highest cell: {np.rad2deg(np.arctan2(pu, pv)) % 360:.0f}°, "
            f"{np.hypot(pu, pv):.1f} m/s, value {np.nanmax(surf['z']):.3g}."]
    if cands:
        body += ["", "Candidate bearings from the monitor (drawn on the plot):", ""]
        body += [f"- {c['name']}: {c['bearing']:.0f}°, {c['km']:.1f} km" for c in cands]
    write_report(os.path.join(a.out, "polar-report.md"), "polar", "Bivariate polar plot", meta, body)
    print(tier("polar")[0])
    print(f"-> {a.out}")
    return 0


POLAR_WS_NOTE = "30 speed bins from 0 to the maximum speed"


def _add_sample_wind_args(p):
    p.add_argument("--wind-hourly", help="a file written by `join` (its wind columns are used)")
    p.add_argument("--wind", help="reference-schema rows of AirData hourly_WIND")
    p.add_argument("--wind-site"), p.add_argument("--wind-poc")
    p.add_argument("--asos", help="ASOS station id")
    p.add_argument("--network", default="LA_ASOS")
    p.add_argument("--max-station-km", type=float, default=MAX_KM)
    p.add_argument("--tz", help="time zone of sample times (Etc/GMT+6 = AQS Louisiana local standard)")
    p.add_argument("--lat", type=float), p.add_argument("--lon", type=float)
    p.add_argument("--min-frac", type=float, default=0.5)
    p.add_argument("--min-cover", type=float, default=0.75)
    p.add_argument("--low-cost", action="store_true",
                   help="the pollutant data is from a low-cost (non-FRM/FEM) sensor: adds the CAMRA block")


def _add_cand_args(p):
    p.add_argument("--source", action="append", help="candidate NAME,lat,lon (repeatable)")
    p.add_argument("--candidates", help="bayou eric.py sources --json output")


def _dir_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    return round(total / 1e6, 1)


def cmd_validate_openair(a) -> int:
    """Test A (SKILL.md, Validation status): the skill's statistics against openair in R."""
    import datetime as dt

    import mwind_validate as val

    if not shutil.which("Rscript"):
        raise Stop(5, "INCOMPLETE: Rscript not found; test A runs openair in R")
    lib = val.openair_lib(R_CACHE)
    if a.install:
        try:
            lib = val.install_openair(R_CACHE)
        except RuntimeError as e:
            raise Stop(5, f"INCOMPLETE: installing openair failed:\n{e}")
        print(f"openair library: {os.path.basename(lib)} ({_dir_mb(lib)} MB)")
    if lib is None:
        raise Stop(5, f"INCOMPLETE: no openair library under {R_CACHE}; run with --install")
    os.makedirs(CACHE, exist_ok=True)
    tag = "mydata" if a.synthetic is None else f"synthetic-{a.synthetic}"
    oracle_json = os.path.join(CACHE, f"oracle-{os.path.basename(lib)}-{tag}.json")
    try:
        oa = val.run_oracle(lib, oracle_json, a.width, a.ws_int, a.synthetic)
    except RuntimeError as e:
        raise Stop(5, f"INCOMPLETE: oracle.R failed:\n{e}")
    items = val.score_openair(oa)
    res = {"test": "A", "date": dt.date.today().isoformat(), "data": oa["data"],
           "openair_version": oa["openair_version"], "r_version": oa["r_version"],
           "library": os.path.basename(lib), "library_mb": _dir_mb(lib),
           "width": oa["width"], "ws_int": oa["ws_int"], **val.summary(items), "items": items,
           "session": oa["session"]}
    out = a.out or os.path.join(
        CACHE, "test-A-result.json" if a.synthetic is None else f"test-A-{tag}.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for x in items:
        extra = (f"r={x['r']:.4f} peak openair {x['peak_oa_deg']:.0f} python "
                 f"{x['peak_py_deg']:.0f} (diff {x['peak_diff_deg']:.1f}) blank "
                 f"{100 * x['blank_frac']:.2f}%") if x["kind"] == "surface" and x["r"] is not None \
            else (f"max |diff| {x['max_abs_diff']:.3g}" if x.get("max_abs_diff") is not None else "")
        print(f"{'PASS' if x['ok'] else 'FAIL'}  {x['item']}: {extra} {x['detail']}".rstrip())
    print(f"\nopenair {res['openair_version']} on {res['data']}: counts "
          f"{'PASS' if res['counts_pass'] else 'FAIL'}, surfaces "
          f"{'PASS' if res['surface_pass'] else 'FAIL'}. Wrote {out}")
    return 0 if res["counts_pass"] and res["surface_pass"] else 1


def cmd_validate_sources(a) -> int:
    """Test B (SKILL.md, Validation status): CPF at source-oriented Louisiana SO2 monitors.

    Reads <data-dir>/testB/<site>_so2.csv and, when present, <site>_wind.csv (reference-schema
    rows from bayou's aqs.py airdata); without site wind, the nearest ASOS within 10 km.
    """
    import datetime as dt

    import mwind_validate as val

    with open(a.sites) as fh:
        spec = json.load(fh)
    out = a.out or os.path.join(CACHE, "test-B")
    os.makedirs(out, exist_ok=True)
    hours = int((val.B_END - val.B_START) / pd.Timedelta(hours=1))
    results = []
    for s in spec["sites"]:
        sid, poc = s["site_id"], str(s.get("poc") or "") or None
        r = {k: s.get(k) for k in ("site_id", "poc", "facility", "document", "coord_source")}
        r.update(scored=False, excluded=[], fac_lat=s["fac_lat"], fac_lon=s["fac_lon"])
        results.append(r)
        so2_path = os.path.join(a.data_dir, "testB", f"{sid}_so2.csv")
        if not os.path.exists(so2_path):
            r["excluded"].append(f"no SO2 rows ({os.path.basename(so2_path)} missing)")
            continue
        pol, pm = read_reference(so2_path, sid, poc, "42401")
        pol = pol[(pol["hour_utc"] >= val.B_START) & (pol["hour_utc"] < val.B_END)]
        lat, lon = pm["lat"], pm["lon"]
        km = float(core.haversine_km(lat, lon, s["fac_lat"], s["fac_lon"]))
        frac = len(pol) / hours
        wind_path = os.path.join(a.data_dir, "testB", f"{sid}_wind.csv")
        wind, wsrc, wind_km = None, None, None
        # aqs.py writes a header-only file when a site has no wind rows; that is no site wind
        site_wind = os.path.exists(wind_path) and not _read_ref_rows(wind_path).empty
        if site_wind:
            wind = read_aqs_wind(wind_path, sid, None)
            wsrc, wind_km = {"kind": "aqs-site", "site_id": sid}, 0.0
        else:
            cands = nearest_asos(lat, lon, a.network)
            if cands:
                st = cands[0]
                wind_km = float(st["km"])
                wsrc = {"kind": "asos", "station": st["id"], "name": st["name"],
                        "km": round(wind_km, 2)}
                if wind_km <= val.B_WIND_KM:
                    wind = core.hourly_from_obs(
                        fetch_asos(st["id"], val.B_START, val.B_END - pd.Timedelta(minutes=1)))
        r.update(monitor_lat=lat, monitor_lon=lon, km=round(km, 3), so2_fraction=round(frac, 4),
                 wind=wsrc)
        r["excluded"] = val.inclusion(km, frac, wind_km)
        if r["excluded"]:
            continue
        j = join(pol, wind)
        try:
            sc = val.score_site(j, lat, lon, s["fac_lat"], s["fac_lon"], n_perm=a.n_perm)
        except core.NoData as e:
            r["excluded"].append(f"no statistic: {e}")
            continue
        table = sc.pop("table")
        r.update(sc, scored=True, joined_hours=int(len(j)), counts=dict(table.attrs))
        plot_sector_bars(table.set_index("center_deg")[["cpf"]], ["cpf"],
                         f"{sid}: CPF, 90th percentile (peak {sc['peak_deg']}°)",
                         os.path.join(out, f"{sid}-cpf-rose.png"),
                         [{"name": s["facility"], "bearing": sc["bearing_deg"], "km": km}],
                         val.B_WIDTH)
    passes = [r["pass"] for r in results if r["scored"]]
    verdict = val.overall(passes)
    res = {"test": "B", "date": dt.date.today().isoformat(), "overall": verdict,
           "scored": len(passes), "passed": int(sum(passes)), "n_perm": a.n_perm,
           "sites_file": os.path.basename(a.sites), "sites": results,
           "unscored": spec.get("unscored", [])}
    with open(os.path.join(out, "test-B-result.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    for r in results:
        if r["scored"]:
            print(f"{'PASS' if r['pass'] else 'FAIL'}  {r['site_id']} {r['facility']}: peak "
                  f"{r['peak_deg']}°, source bearing {r['bearing_deg']:.0f}° "
                  f"({r['km']:.1f} km) {r['relation']}; p = {r['p']:.3g}")
        else:
            print(f"OUT   {r['site_id']} {r['facility']}: {'; '.join(r['excluded'])}")
    for u in res["unscored"]:
        print(f"UNSCORED {u.get('site_id')}: {u.get('reason', '')}")
    print(f"\ntest B: {verdict} ({res['passed']} of {res['scored']} scored sites pass). "
          f"Wrote {out}")
    return {"PASS": 0, "FAIL": 1, "INCOMPLETE": 5}[verdict]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mwind.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    j = sub.add_parser("join", help="join pollutant hours to wind hours (UTC)")
    src = j.add_mutually_exclusive_group(required=True)
    src.add_argument("--pollutant", help="bayou reference-schema CSV(s), comma-separated")
    src.add_argument("--plain", help="plain CSV with --time-col, --value-col and --tz")
    j.add_argument("--site"), j.add_argument("--poc"), j.add_argument("--param")
    j.add_argument("--time-col"), j.add_argument("--value-col"), j.add_argument("--tz")
    j.add_argument("--lat", type=float), j.add_argument("--lon", type=float)
    w = j.add_mutually_exclusive_group(required=True)
    w.add_argument("--wind", help="reference-schema rows of AirData hourly_WIND for the site")
    w.add_argument("--asos", help="ASOS station id, e.g. MSY")
    w.add_argument("--asos-auto", action="store_true", help="nearest ASOS station in --network")
    j.add_argument("--wind-site"), j.add_argument("--wind-poc")
    j.add_argument("--network", default="LA_ASOS")
    j.add_argument("--max-station-km", type=float, default=MAX_KM)
    j.add_argument("--low-cost", action="store_true",
                   help="the pollutant data is from a low-cost (non-FRM/FEM) sensor: adds the CAMRA block")
    j.add_argument("--out", required=True)
    j.set_defaults(func=cmd_join)

    r = sub.add_parser("roses", help="wind, pollution and percentile roses; polar frequency")
    r.add_argument("--joined", required=True)
    r.add_argument("--width", type=float, default=30)
    r.add_argument("--breaks", type=float, nargs="+", help="concentration band edges")
    _add_cand_args(r)
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_roses)

    c = sub.add_parser("cpf", help="conditional probability function with a permutation test")
    c.add_argument("--joined", help="hourly file from `join`")
    c.add_argument("--series", help="EXPERIMENTAL: multi-hour sample series, e.g. contributions.csv")
    c.add_argument("--time-col"), c.add_argument("--value-col"), c.add_argument("--duration")
    c.add_argument("--end-col")
    _add_sample_wind_args(c)
    c.add_argument("--pct", type=float, default=90)
    c.add_argument("--width", type=float, default=30)
    c.add_argument("--min-n", type=int, default=30)
    c.add_argument("--n-perm", type=int, default=999)
    _add_cand_args(c)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_cpf)

    pp = sub.add_parser("polar", help="smoothed surface over wind speed and direction (CBPF)")
    pp.add_argument("--joined", required=True)
    pp.add_argument("--stat", choices=["mean", "cpf"], default="mean")
    pp.add_argument("--pct", type=float, default=90)
    _add_cand_args(pp)
    pp.add_argument("--out", required=True)
    pp.set_defaults(func=cmd_polar)

    q = sub.add_parser("sectors", help="EXPERIMENTAL: wind sector of each multi-hour sample")
    q.add_argument("--samples", required=True)
    q.add_argument("--reference", action="store_true", help="samples are bayou reference-schema rows")
    q.add_argument("--start-col"), q.add_argument("--end-col"), q.add_argument("--duration")
    q.add_argument("--time-col", help=argparse.SUPPRESS)
    q.add_argument("--width", type=float, default=30)
    _add_sample_wind_args(q)
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_sectors)

    v = sub.add_parser("validate", help="run a validation test (SKILL.md, Validation status)")
    vs = v.add_subparsers(dest="which", required=True)
    vo = vs.add_parser("openair", help="test A: reproduce openair's statistics (needs R)")
    vo.add_argument("--install", action="store_true",
                    help="install CRAN openair into ~/.cache/bayou-lab/R/openair-<version>")
    vo.add_argument("--synthetic", type=int, metavar="SEED",
                    help="run on a seeded synthetic frame instead of openair's mydata")
    vo.add_argument("--width", type=float, default=30.0, help="rose sector width (default 30)")
    vo.add_argument("--ws-int", type=float, default=2.0, help="wind-rose speed step (default 2)")
    vo.add_argument("--out", help="result JSON (default: the cache's test-A-result.json)")
    vo.set_defaults(func=cmd_validate_openair)
    vb = vs.add_parser("sources", help="test B: CPF at Louisiana source-oriented SO2 monitors")
    vb.add_argument("--data-dir", required=True, help="holds testB/<site>_so2.csv (and _wind.csv)")
    vb.add_argument("--sites", required=True, help="the frozen testB-sites.json")
    vb.add_argument("--n-perm", type=int, default=999)
    vb.add_argument("--network", default="LA_ASOS", help="IEM ASOS network for nearest station")
    vb.add_argument("--out", help="result folder (default: the cache's test-B)")
    vb.set_defaults(func=cmd_validate_sources)

    h = sub.add_parser("health", help="check the sources and the optional R oracle")
    h.set_defaults(func=cmd_health)
    return p


def main(argv=None) -> int:
    p = build_parser()
    try:
        a = p.parse_args(argv)
    except SystemExit as e:
        return int(e.code or 0) if e.code in (0, None) else 2
    try:
        return a.func(a)
    except Stop as e:
        print(str(e), file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
