#!/usr/bin/env python3
"""monitor-normalise: change at a monitor around a dated event, and breakpoints in its record.

Run through uv (see SKILL.md for the full line):
  uv run -q --no-project --with numpy --with pandas --with requests --with truststore \
      python3 mnorm.py <command> ...

Exit codes: 2 usage, 3 no data, 4 gate refused, 5 source down or R missing.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "monitor-wind"))
import mwind  # noqa: E402
import mwind_core  # noqa: E402
import stepcore  # noqa: E402

Stop = mwind.Stop
R_LIB = os.path.expanduser("~/.cache/bayou-lab/R/monitor-normalise")
CACHE = os.path.expanduser("~/.cache/bayou-lab/monitor-normalise")
MET = ["air_temp", "rh", "pressure"]
INHG_HPA = 33.8639
N_REFITS, N_TREES, N_DRAWS, BLOCK_DAYS = 50, 300, 10, 7
# Half the cores: a full set of refits runs for many minutes and the machine is in use.
THREADS = int(os.environ.get("MNORM_THREADS", 0)) or max(1, (os.cpu_count() or 2) // 2)
LIMITS = os.path.join(HERE, "step_limits.json")
# The years the limits in step_limits.json come from.
LIMIT_YEARS = ("2013-01-01", "2019-01-01")
NO2, PPB, MIN_PPB, SECTOR_WIDTH = "42602", "parts per billion", 5.0, 60

# Set from the results recorded in SKILL.md, Validation status. `step` has a tier for each use, in
# step_limits.json.
TIER = {"breaks": "exploratory"}


# --- pure statistics --------------------------------------------------------------------------

def in_sector(wd, lo: float, hi: float) -> np.ndarray:
    """True where lo <= wd < hi clockwise; a sector may cross north (330 to 30)."""
    wd = np.asarray(wd, float)
    return ((wd - lo) % 360) < ((hi - lo) % 360 or 360)


def windows(date: str) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    d = pd.Timestamp(date)
    return d - pd.DateOffset(months=12), d, d + pd.DateOffset(months=12)


def pick_controls(target: dict, monitors: list[dict], lim: dict) -> tuple[list[dict], list[str]]:
    """Monitors of the same pollutant at the right distance, with a reason for each one dropped."""
    used, dropped = [], []
    for m in monitors:
        d = float(stepcore.km(target["lat"], target["lon"], m["lat"], m["lon"]))
        if m["id"] == target["id"]:
            why = "the target"
        elif m["param"] != target["param"]:
            why = f"another pollutant ({m['param']})"
        elif not lim["min_km"] <= d <= lim["max_km"]:
            why = f"{d:.0f} km away, outside {lim['min_km']}-{lim['max_km']} km"
        else:
            used.append({**m, "km": d})
            continue
        dropped.append(f"{m['id']}: {why}")
    return used, dropped


def step_tier(lim: dict, param: str, unit: str, mean_before: float, sector) -> str:
    """The tested tier, for the kind of series the test used; anything else is untested."""
    if param != NO2 or unit.strip().lower() != PPB or not mean_before >= MIN_PPB:
        return "failed"
    return lim["sector" if sector else "all"]["tier"]


# --- data -------------------------------------------------------------------------------------

def load(path: str, tz: str, sector=None, exclude=()) -> tuple[pd.DataFrame, dict, dict]:
    df, meta = mwind.read_joined(path)
    miss = [c for c in MET if c not in df]
    if miss:
        raise Stop(2, f"{path} has no {', '.join(miss)}; run `weather` on it first")
    df["local"] = df["hour_utc"].dt.tz_convert(tz).dt.tz_localize(None)
    counts = {"joined": len(df)}
    df = df[~df["calm"] & ~df["variable"]].dropna(subset=["value", "ws", "wd", *MET])
    counts["with all weather"] = len(df)
    df = _without(df, exclude)
    counts["after exclusions"] = len(df)
    if sector:
        df = df[in_sector(df["wd"], *sector)]
        counts["in sector"] = len(df)
    if df.empty:
        raise Stop(3, "no usable hours")
    return df.reset_index(drop=True), meta, counts


def load_limits(path: str | None = None) -> dict:
    with open(path or LIMITS) as fh:
        return json.load(fh)


def _codes(c: pd.Series) -> pd.Series:
    """AQS method codes as three digits: a CSV round trip turns 074 into 74."""
    n = pd.to_numeric(c, errors="coerce")
    return n.map(lambda v: f"{int(v):03d}", na_action="ignore").astype(object)


def _read_joined_monitor(path: str, tz: str) -> dict:
    d, meta = mwind.read_joined(path)
    mon = meta.get("monitor", {})
    if not {"site_id", "poc", "parameter_code", "lat", "lon"} <= set(mon):
        raise Stop(2, f"{path} does not name its monitor; join it from bayou reference rows")
    df = pd.DataFrame({"utc": d["hour_utc"].dt.tz_localize(None),
                       "local": d["hour_utc"].dt.tz_convert(tz).dt.tz_localize(None), "value": d["value"]})
    for c in ("ws", *MET):
        if c in d:
            df[c] = d[c]
    # Light and variable winds have no direction worth using.
    df["wd"] = d["wd"].where(~d["calm"] & ~d["variable"])
    if "method_code" in d:
        df["mc"] = _codes(d["method_code"])
    return {"id": f"{mon['site_id']}-{mon['poc']}", "lat": float(mon["lat"]), "lon": float(mon["lon"]),
            "param": str(mon["parameter_code"]), "unit": mon.get("unit", ""), "df": df, "meta": meta}


def read_monitors(paths: str, tz: str) -> list[dict]:
    """Every monitor in comma-separated files: each written by `weather` or monitor-wind `join`, or holding
    bayou reference rows.

    Reference files are read as one table, because EPA's downloads come one calendar year to a file and
    every window spans two or more.
    """
    out, ref = [], []
    for path in paths.split(","):
        with open(path) as fh:
            is_joined = fh.readline().startswith("#")
        if is_joined:
            out.append(_read_joined_monitor(path, tz))
        else:
            ref.append(path)
    return out + (_read_ref_monitors(",".join(ref), tz) if ref else [])


def _read_ref_monitors(paths: str, tz: str) -> list[dict]:
    # A column that only some of the files have is missing, not empty, in the others.
    raw = mwind._read_ref_rows(paths).fillna("")
    if "duration" in raw:
        raw = raw[raw["duration"].str.upper().isin(["", "1 HOUR"])]
    utc = pd.to_datetime(raw["sample_start_utc"], utc=True)
    local = utc.dt.tz_convert(tz).dt.tz_localize(None)
    if "sample_start_local" in raw:
        # The monitor's own clock, where given: controls can be in another time zone.
        local = pd.to_datetime(raw["sample_start_local"].str[:16], errors="coerce").fillna(local)
    df = pd.DataFrame({"utc": utc.dt.tz_localize(None), "local": local,
                       "value": pd.to_numeric(raw["value"], errors="coerce")})
    if "method_code" in raw:
        df["mc"] = _codes(raw["method_code"])
    out = []
    for (site, poc, param), d in df.groupby([raw["site_id"], raw["poc"], raw["parameter_code"]]):
        first = raw.loc[d.index[0]]
        d = d.dropna(subset=["value"]).drop_duplicates("utc").sort_values("utc").reset_index(drop=True)
        out.append({"id": f"{site}-{poc}", "lat": mwind._float(first.get("latitude")),
                    "lon": mwind._float(first.get("longitude")), "param": param,
                    "unit": first.get("unit", ""), "df": d, "meta": {}})
    return out


def coverage(df: pd.DataFrame, date: str) -> dict:
    a, d, b = windows(date)
    pre, post = df[(df["local"] >= a) & (df["local"] < d)], df[(df["local"] >= d) & (df["local"] < b)]
    return {"hours before": len(pre), "hours after": len(post),
            "months before": pre["local"].dt.to_period("M").nunique(),
            "months after": post["local"].dt.to_period("M").nunique(),
            "mean before": float(pre["value"].mean()) if len(pre) else float("nan"),
            "raw ratio": float(post["value"].mean() / pre["value"].mean()) if len(pre) and len(post)
            else float("nan")}


def fetch_met(station: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Hourly means of temperature, humidity and pressure, one IEM request per year, cached."""
    st = station.upper()
    st = st[1:] if len(st) == 4 and st.startswith("K") else st
    os.makedirs(CACHE, exist_ok=True)
    frames = []
    for y in range(start.year, end.year + 1):
        path = os.path.join(CACHE, f"{st}_{y}_met.csv")
        if not os.path.exists(path):
            params = [("station", st), ("data", "tmpf"), ("data", "relh"), ("data", "alti"),
                      ("year1", y), ("month1", 1), ("day1", 1),
                      ("year2", y + 1), ("month2", 1), ("day2", 1),
                      ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"),
                      ("missing", "M"), ("trace", "T"), ("direct", "no"),
                      ("report_type", "3"), ("report_type", "4")]
            body = mwind._get(mwind.IEM_ASOS, params=params, timeout=600)
            head = pd.read_csv(io.BytesIO(body), dtype=str)
            if head.empty or "valid" not in head:
                raise Stop(3, f"IEM returned no weather for {st} in {y}")
            # A current year is still growing, so caching it would freeze it.
            if y < pd.Timestamp.now(tz="UTC").year:
                with open(path + ".part", "wb") as fh:
                    fh.write(body)
                os.replace(path + ".part", path)
            frames.append(head)
        else:
            frames.append(pd.read_csv(path, dtype=str))
    raw = pd.concat(frames, ignore_index=True)
    num = lambda c: pd.to_numeric(raw[c], errors="coerce")  # noqa: E731
    obs = pd.DataFrame({"hour_utc": pd.to_datetime(raw["valid"], utc=True).dt.floor("h"),
                        "air_temp": (num("tmpf") - 32) / 1.8, "rh": num("relh"),
                        "pressure": num("alti") * INHG_HPA})
    return obs.groupby("hour_utc")[MET].mean().reset_index()


def read_noaa(paths: list[str]) -> tuple[pd.DataFrame, dict]:
    """Airport observations from NOAA global-hourly station-year files (ISD codes)."""
    cols = ["DATE", "LATITUDE", "LONGITUDE", "REPORT_TYPE", "WND", "TMP", "DEW", "MA1"]
    raw = pd.concat([pd.read_csv(p, dtype=str, usecols=lambda c: c in cols) for p in paths],
                    ignore_index=True).reindex(columns=cols)
    # Daily and monthly summary rows carry no hourly weather.
    raw = raw[raw["REPORT_TYPE"].str.strip().isin(["FM-15", "FM-16"])]
    if raw.empty:
        raise Stop(3, "no airport reports in the NOAA files")
    # Two station ids can hold the same report in the year an id changed.
    raw = raw.drop_duplicates("DATE").reset_index(drop=True)

    def field(col, value, flag, missing, scale):
        parts = raw[col].fillna("").str.split(",", expand=True).reindex(columns=range(5))
        v = pd.to_numeric(parts[value], errors="coerce")
        # ISD quality codes 2, 3, 6 and 7 mark suspect or erroneous values.
        return v.where((v != missing) & ~parts[flag].isin(["2", "3", "6", "7"])) / scale

    ws = field("WND", 3, 4, 9999, 10.0)
    wd = field("WND", 0, 1, 999, 1.0) % 360
    t, td = field("TMP", 0, 1, 9999, 10.0), field("DEW", 0, 1, 9999, 10.0)
    es = lambda x: np.exp(17.625 * x / (243.04 + x))  # noqa: E731
    obs = pd.DataFrame({"time_utc": pd.to_datetime(raw["DATE"], utc=True), "ws_ms": ws, "wd_deg": wd,
                        "variable": wd.isna() & (ws > 0), "air_temp": t,
                        "rh": (100 * es(td) / es(t)).clip(upper=100),
                        "pressure": field("MA1", 0, 1, 99999, 10.0)})
    return obs, {"lat": float(raw["LATITUDE"].iloc[-1]), "lon": float(raw["LONGITUDE"].iloc[-1])}


def hourly_met(obs: pd.DataFrame) -> pd.DataFrame:
    return obs.assign(hour_utc=obs["time_utc"].dt.floor("h")).groupby("hour_utc")[MET].mean().reset_index()


# --- R ----------------------------------------------------------------------------------------

def _rscript(args: list[str], timeout=None) -> str:
    env = {**os.environ, "R_LIBS_USER": R_LIB}
    try:
        r = subprocess.run(["nice", "-n", "10", "Rscript", os.path.join(HERE, "normalise.R"), *args],
                           capture_output=True, text=True, env=env, timeout=timeout)
    except FileNotFoundError as e:
        raise Stop(5, "Rscript not found; install R, then `health --install`") from e
    if r.returncode:
        raise Stop(5, f"R failed: {r.stderr.strip()[-1500:]}")
    return r.stdout


def normalise(df: pd.DataFrame, out: str, tag: str, seed: int, start, end,
              refits=N_REFITS, met=("ws", "wd", *MET)) -> pd.DataFrame:
    """Daily weather-normalised means per refit over [start, end), local standard time."""
    os.makedirs(out, exist_ok=True)
    src, cfg = os.path.join(out, f"{tag}-input.csv"), os.path.join(out, f"{tag}-config.json")
    dst = os.path.join(out, f"{tag}-daily.csv")
    d = df[["local", "value", *met]].copy()
    d["local"] = d["local"].dt.strftime("%Y-%m-%d %H:%M:%S")
    d.to_csv(src, index=False)
    with open(cfg, "w") as fh:
        json.dump({"start": f"{pd.Timestamp(start):%Y-%m-%d}", "end": f"{pd.Timestamp(end):%Y-%m-%d}",
                   "refits": refits, "trees": N_TREES, "draws": N_DRAWS, "block_days": BLOCK_DAYS,
                   "threads": THREADS, "seed": seed, "met": list(met)}, fh)
    print(_rscript(["normalise", src, cfg, dst]).strip(), flush=True)
    r = pd.read_csv(dst, parse_dates=["day"])
    os.remove(src)
    return r


# --- commands ---------------------------------------------------------------------------------

def tier_line(t: str) -> str:
    return (f"UNVALIDATED: the test covered only hourly NO2 averaging {MIN_PPB:g} ppb or more (SKILL.md)." if t == "failed"
            else f"Evidence tier: {t} (SKILL.md, Validation status).")


CAVEAT = ("A step on a date is not a cause: an instrument change, or another source in the same "
          "direction, gives the same step. A lead, not evidence of a violation "
          "(La. R.S. 30:2383.10).")


SCOPE = ("Tested only at monitors with 3 or more controls and an airport weather station within 25 km; "
         "remote monitors were not tested.")


def _emit(out: str, name: str, lines: list[str], data: dict) -> None:
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{name}.json"), "w") as fh:
        json.dump(data, fh, indent=1, default=str)
    with open(os.path.join(out, f"{name}.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def _notes(meta: dict) -> list[str]:
    n = [f"WARNING: {w}" for w in meta.get("warnings", [])]
    if meta.get("monitor", {}).get("low_cost"):
        n.append("Low-cost sensor data: CAMRA (La. R.S. 30:2383.1 et seq.) limits its use; see "
                 "bayou's louisiana-camra-guidelines.md.")
    return n


def cmd_health(a) -> int:
    if a.install:
        os.makedirs(R_LIB, exist_ok=True)
        r = subprocess.run(["Rscript", "-e",
                            'l <- Sys.getenv("R_LIBS_USER"); .libPaths(l); '
                            'if (!requireNamespace("renv", quietly = TRUE)) '
                            'install.packages("renv", lib = l, repos = "https://cloud.r-project.org"); '
                            'renv::restore(lockfile = commandArgs(TRUE)[1], library = l, prompt = FALSE)',
                            os.path.join(HERE, "renv.lock")],
                           env={**os.environ, "R_LIBS_USER": R_LIB})
        if r.returncode:
            raise Stop(5, "renv could not restore the R packages")
    print(_rscript(["versions", os.path.join(HERE, "renv.lock")]).strip())
    return 0


def _add_codes(out: pd.DataFrame, path: str, mon: dict) -> pd.DataFrame:
    """Put the monitor's AQS method codes back on joined hours, so `step` can refuse a changed instrument."""
    raw = mwind._read_ref_rows(path)
    if "method_code" not in raw:
        return out
    raw = raw[(raw["site_id"] == str(mon.get("site_id"))) & (raw["poc"] == str(mon.get("poc")))
              & (raw["parameter_code"] == str(mon.get("parameter_code")))
              & pd.to_numeric(raw["value"], errors="coerce").notna()]
    if raw.empty:
        raise Stop(2, f"{path} has no rows for the monitor in the joined file")
    codes = pd.DataFrame({"hour_utc": pd.to_datetime(raw["sample_start_utc"], utc=True),
                          "method_code": raw["method_code"]}).drop_duplicates("hour_utc")
    return out.drop(columns="method_code", errors="ignore").merge(codes, on="hour_utc", how="left")


def _weather_noaa(a) -> int:
    """Pollutant rows joined to wind and weather from NOAA files, without monitor-wind's `join`."""
    if not a.pollutant:
        raise Stop(2, "--noaa needs --pollutant (bayou reference-schema rows)")
    pol, pmeta = mwind.read_reference(a.pollutant, a.site, a.poc, a.param)
    obs, st = read_noaa(a.noaa.split(","))
    km = float(mwind_core.haversine_km(pmeta["lat"], pmeta["lon"], st["lat"], st["lon"]))
    warn = mwind._station_gate(km, a.max_station_km, "the NOAA station")
    wind = mwind_core.hourly_from_obs(obs.dropna(subset=["ws_ms"]))
    out = mwind.join(pol, wind).merge(hourly_met(obs), on="hour_utc", how="left")
    if out.empty:
        raise Stop(3, "no hour has both a pollutant value and wind")
    out = _add_codes(out, a.pollutant, pmeta)
    pmeta["low_cost"] = bool(a.low_cost)
    src = {"kind": "noaa", "files": [os.path.basename(f) for f in a.noaa.split(",")],
           "km": round(km, 2)}
    mwind.write_joined(out, {"monitor": pmeta, "wind": src, "weather": src, "warnings": warn}, a.out)
    print(f"weather: NOAA station, {km:.1f} km; {len(pol)} pollutant hours, {len(out)} joined\n-> {a.out}")
    return 0


def cmd_weather(a) -> int:
    if a.noaa:
        return _weather_noaa(a)
    if not a.joined or not a.asos:
        raise Stop(2, "give --joined with --asos, or --pollutant with --noaa")
    df, meta = mwind.read_joined(a.joined)
    mon = meta.get("monitor", {})
    st = mwind.asos_station(a.asos, a.network)
    if st is None:
        raise Stop(2, f"station {a.asos} not in IEM network {a.network}")
    km = float(mwind_core.haversine_km(float(mon["lat"]), float(mon["lon"]), st["lat"], st["lon"]))
    warn = mwind._station_gate(km, a.max_station_km, f"ASOS {st['id']} ({st['name']})")
    met = fetch_met(st["id"], df["hour_utc"].min(), df["hour_utc"].max())
    out = df.drop(columns=[c for c in MET if c in df]).merge(met, on="hour_utc", how="left")
    if a.pollutant:
        out = _add_codes(out, a.pollutant, mon)
    meta["weather"] = {"station": st["id"], "km": round(km, 2)}
    meta["warnings"] = sorted(set(meta.get("warnings", []) + warn))
    mwind.write_joined(out, meta, a.out)
    have = {c: f"{100 * out[c].notna().mean():.1f}%" for c in MET}
    print(f"weather: {st['id']}, {km:.1f} km; hours with a value {have}\n-> {a.out}")
    return 0


def _pair(text: str) -> tuple[float, float]:
    lo, hi = (float(x) % 360 for x in text.split(","))
    return lo, hi


def _spans(items) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    return [tuple(pd.Timestamp(x) for x in i.split(":")) for i in items or []]


def _without(df: pd.DataFrame, spans) -> pd.DataFrame:
    for a, b in spans:
        # The last named day is left out too.
        df = df[(df["local"] < a) | (df["local"] >= b + pd.Timedelta(days=1))]
    return df


def _lacks_codes(df: pd.DataFrame, date: str) -> bool:
    d = df[stepcore.slots(df["local"], date)[0] >= 0].dropna(subset=["value"])
    return "mc" not in d or bool(d["mc"].isna().any())


def _step_target(a, lim: dict) -> tuple[dict, list[str]]:
    found = read_monitors(a.data, a.tz)
    if len(found) != 1:
        raise Stop(2, f"{a.data} holds {len(found)} monitors; give one: {', '.join(m['id'] for m in found)}")
    t = found[0]
    if a.sector and "wd" not in t["df"]:
        raise Stop(2, "--sector needs wind in --data; run `weather` on it first")
    t["df"] = _without(t["df"], _spans(a.exclude))
    codes, warn = stepcore.method_codes(t["df"], a.date), []
    if len(codes) > 1:
        raise Stop(4, f"the instrument method changed inside the window (AQS codes {', '.join(codes)}); "
                      "that alone can make a step")
    if not codes:
        warn.append("no method codes in --data; check that the instrument did not change")
    elif _lacks_codes(t["df"], a.date):
        warn.append("some hours in --data have no method code; check that the instrument did not change")
    s, _, e = windows(a.date)
    if s < pd.Timestamp(LIMIT_YEARS[0]) or e > pd.Timestamp(LIMIT_YEARS[1]):
        warn.append(f"the limits come from 2013-2018 and this window runs {s:%Y-%m-%d} to {e:%Y-%m-%d}; "
                    "drift may differ, above all across 2020")
    if a.sector and (a.sector[1] - a.sector[0]) % 360 != SECTOR_WIDTH:
        warn.append(f"the sector limits come from {SECTOR_WIDTH}-degree sectors")
    return t, warn


def cmd_step(a) -> int:
    lim = load_limits()
    t, warn = _step_target(a, lim)
    need = stepcore.ALL_HOURS

    def change(df, side):
        return (stepcore.log_change(df, a.date, stepcore.SECTOR_HOURS, side) if a.sector
                else stepcore.log_change(df, a.date, need))

    full, df, dropped = t["df"], t["df"], []
    if a.sector:
        df = df[in_sector(df["wd"], *a.sector)]
    try:
        if not stepcore.eligible(full, a.date, need):
            raise stepcore.Refused(f"fewer than {stepcore.MIN_SLOTS} months with {need} hours on both sides")
        raw = change(df, stepcore.SECTOR_TARGET)
        near, dropped = pick_controls(t, read_monitors(a.controls, a.tz), lim)
        ready = {}
        for m in near:
            m["df"] = _without(m["df"], _spans(a.exclude))
            codes = stepcore.method_codes(m["df"], a.date)
            if len(codes) > 1:
                dropped.append(f"{m['id']}: method changed ({', '.join(codes)})")
            elif not stepcore.eligible(m["df"], a.date, need):
                dropped.append(f"{m['id']}: too few months with data")
            else:
                ready[m["id"]] = m
        used, keep = [], stepcore.one_poc(ready)
        dropped += [f"{i}: another monitor at this site is used" for i in ready if i not in keep]
        for i in keep:
            c = ready[i]["df"]
            if a.sector:
                c = c[c["utc"].isin(df["utc"])]
            try:
                used.append({"id": i, "km": ready[i]["km"], "log": change(c, stepcore.SECTOR_CONTROL)})
            except stepcore.Refused as e:
                dropped.append(f"{i}: {e}")
        est = stepcore.adjust(raw, [u["log"] for u in used], lim["min_controls"])
    except stepcore.Refused as e:
        raise Stop(4, "\n  ".join([str(e), *(f"left out: {d}" for d in dropped)])) from e
    uncoded = [u["id"] for u in used if _lacks_codes(ready[u["id"]]["df"], a.date)]
    if uncoded:
        warn.append(f"controls with hours lacking a method code: {', '.join(uncoded)}")
    used.sort(key=lambda u: u["km"])
    lo_hi = lim["sector" if a.sector else "all"]
    ratio, lo, hi = stepcore.interval(est, (lo_hi["q05"], lo_hi["q95"]))
    cov = coverage(df, a.date)
    before = coverage(full, a.date)["mean before"]
    tier = step_tier(lim, t["param"], t["unit"], before, a.sector)
    shown = f"{ratio:.3f} (90% interval {lo:.3f} to {hi:.3f})"
    reading = ["An interval that excludes 1 means more change than monitors usually drift, not that this source "
               "did it.", "An interval that holds 1 does not show that nothing changed."]
    if tier == "failed":
        # Other series drift by other amounts: SO2 by far more than NO2.
        lo = hi = None
        shown = f"{ratio:.3f} (no interval: the limits come from the tested kind of series)"
        reading = ["Without an interval this ratio cannot be told from ordinary drift."]
    where = f"wind {a.sector[0]:g}-{a.sector[1]:g} degrees" if a.sector else "all winds"
    ctl = [{"id": u["id"], "km": round(u["km"], 1), "ratio": float(np.exp(u["log"]))} for u in used]
    _emit(a.out, "step", [
        f"# Change at {t['id']} across {a.date} ({where})", "", tier_line(tier),
        *_notes(t["meta"]), *[f"WARNING: {w}" for w in warn], "",
        f"- After/before ratio, beyond the change at the controls: {shown}",
        f"- Raw ratio, nothing removed: {cov['raw ratio']:.3f}",
        f"- Hours: {cov['hours before']} before, {cov['hours after']} after; mean before, all winds: "
        f"{before:.1f} {t['unit']}",
        f"- {len(ctl)} controls: " + "; ".join(f"{c['id']} ({c['km']:.0f} km, {c['ratio']:.3f})" for c in ctl),
        *([f"- Left out: {'; '.join(dropped)}"] if dropped else []), "",
        *reading, SCOPE, CAVEAT],
        {"monitor": t["id"], "date": a.date, "sector": a.sector, "tier": tier, "ratio": ratio, "lo": lo, "hi": hi,
         "raw_ratio": cov["raw ratio"], "coverage": cov, "controls": ctl, "dropped": dropped, "warnings": warn})
    return 0


def cmd_breaks(a) -> int:
    df, meta, counts = load(a.data, a.tz, a.sector, _spans(a.exclude))
    end = df["local"].max().normalize() + pd.Timedelta(days=1)
    normalise(df, a.out, "breaks", a.seed, df["local"].min().normalize(), end)
    raw = _rscript(["breaks", os.path.join(a.out, "breaks-daily.csv"), str(a.min_weeks)])
    found = json.loads(raw)
    rows = [f"- {b['date']} (95% interval {b['lo']} to {b['hi']})" for b in found] or ["- none"]
    _emit(a.out, "breaks", ["# Breakpoints in the weekly normalised series", "", tier_line(TIER["breaks"]),
                            *_notes(meta), "", *rows, "",
                            "A smooth series still wanders, so the test finds more breaks than there "
                            "were events. Read a break only against a date known beforehand.",
                            "", CAVEAT], {"breaks": found, "counts": counts})
    return 0


def cmd_validate(a) -> int:
    os.makedirs(a.out, exist_ok=True)
    print(_rscript(["london", a.out, str(THREADS)]))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("health")
    h.add_argument("--install", action="store_true", help="restore the pinned R packages")
    h.set_defaults(fn=cmd_health)
    w = sub.add_parser("weather", help="add temperature, humidity and pressure to a joined file")
    w.add_argument("--joined", help="a file written by monitor-wind `join`")
    w.add_argument("--asos", help="ASOS station id, read from IEM")
    w.add_argument("--pollutant", help="bayou reference-schema CSVs; with --joined, adds the "
                                       "method codes that `step` checks")
    w.add_argument("--noaa", help="comma-separated NOAA global-hourly station-year CSVs")
    w.add_argument("--site"), w.add_argument("--poc"), w.add_argument("--param")
    w.add_argument("--low-cost", action="store_true", help="with --pollutant: not an FRM/FEM monitor")
    w.add_argument("--network", default="LA_ASOS")
    w.add_argument("--max-station-km", type=float, default=mwind.MAX_KM)
    w.add_argument("--out", required=True)
    w.set_defaults(fn=cmd_weather)

    s = sub.add_parser("step", help="after/before ratio around one date, against control monitors")
    b = sub.add_parser("breaks", help="breakpoints in the normalised series")
    s.add_argument("--data", required=True, help="one monitor: a file written by `weather`, or bayou reference rows")
    s.add_argument("--controls", required=True,
                   help="comma-separated files of the same pollutant at monitors 20-300 km away")
    s.add_argument("--date", required=True)
    b.add_argument("--data", required=True, help="a file written by `weather`")
    b.add_argument("--min-weeks", type=int, default=26)
    b.add_argument("--seed", type=int, default=1)
    for q in (s, b):
        q.add_argument("--tz", default="Etc/GMT+6", help="local standard time, where the data do not give it")
        q.add_argument("--sector", type=_pair, help="LO,HI wind degrees, clockwise")
        q.add_argument("--exclude", action="append", help="YYYY-MM-DD:YYYY-MM-DD, both days left out")
        q.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_step), b.set_defaults(fn=cmd_breaks)
    v = sub.add_parser("validate")
    v.add_argument("test", choices=["london"])
    v.add_argument("--out", required=True)
    v.set_defaults(fn=cmd_validate)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except Stop as e:
        print(f"mnorm: {e}", file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
