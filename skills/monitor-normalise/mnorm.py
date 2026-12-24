#!/usr/bin/env python3
"""monitor-normalise: weather-normalised change at a monitor around a dated event.

Run through uv (see SKILL.md for the full line):
  uv run -q --no-project --with numpy --with pandas --with requests --with truststore \
      python3 mnorm.py <command> ...

Exit codes: 1 test failed, 2 usage, 3 no data, 4 gate refused, 5 source down or R missing.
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

Stop = mwind.Stop
R_LIB = os.path.expanduser("~/.cache/bayou-lab/R/monitor-normalise")
CACHE = os.path.expanduser("~/.cache/bayou-lab/monitor-normalise")
MET = ["air_temp", "rh", "pressure"]
INHG_HPA = 33.8639
N_REFITS, N_TREES, N_DRAWS, BLOCK_DAYS = 50, 300, 10, 7
# Half the cores: a full set of refits runs for many minutes and the machine is in use.
THREADS = int(os.environ.get("MNORM_THREADS", 0)) or max(1, (os.cpu_count() or 2) // 2)
MIN_COVER = 0.75

A0_SEED, A0_N, A0_MAX_FALSE = 20261224, 20, 4
A_DATE, A_SECTOR = "2016-01-01", (45.0, 105.0)
A_SIZES, A_SEEDS = (0.8, 0.7, 0.5), (1, 2, 3, 4, 5)
A_TOL, A_MIN_COVER = 0.10, 4

# Set from the results recorded in SKILL.md, Validation status.
TIER = {"step": "failed", "breaks": "exploratory"}


# --- pure statistics --------------------------------------------------------------------------

def in_sector(wd, lo: float, hi: float) -> np.ndarray:
    """True where lo <= wd < hi clockwise; a sector may cross north (330 to 30)."""
    wd = np.asarray(wd, float)
    return ((wd - lo) % 360) < ((hi - lo) % 360 or 360)


def windows(date: str) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    d = pd.Timestamp(date)
    return d - pd.DateOffset(months=12), d, d + pd.DateOffset(months=12)


def step_ratios(daily: pd.DataFrame, date: str) -> np.ndarray:
    """After/before ratio for each refit, from daily normalised means (day, refit, value)."""
    a, d, b = windows(date)
    piv = daily.pivot(index="day", columns="refit", values="value")
    pre, post = piv[(piv.index >= a) & (piv.index < d)], piv[(piv.index >= d) & (piv.index < b)]
    if pre.empty or post.empty:
        raise Stop(3, f"no normalised days on one side of {date}")
    return (post.mean() / pre.mean()).to_numpy()


def summarise(ratios: np.ndarray) -> dict:
    lo, mid, hi = np.percentile(ratios, [5, 50, 95])
    return {"ratio": float(mid), "lo": float(lo), "hi": float(hi)}


def excludes_one(s: dict) -> bool:
    return s["lo"] > 1 or s["hi"] < 1


def placebo_dates() -> list[str]:
    days = pd.date_range("2014-01-01", "2017-12-31", freq="D")
    pick = np.random.default_rng(A0_SEED).choice(len(days), A0_N, replace=False)
    return [f"{days[i]:%Y-%m-%d}" for i in sorted(pick)]


def score_a(rows: list[dict]) -> dict:
    out = {}
    for size in A_SIZES:
        r = [x for x in rows if x["true"] == size]
        near = sum(abs(x["ratio"] - size) <= A_TOL for x in r)
        cover = sum(x["lo"] <= size <= x["hi"] for x in r)
        out[size] = {"n": len(r), "within": near, "covers": cover,
                     "pass": len(r) == len(A_SEEDS) and near == len(r) and cover >= A_MIN_COVER}
    return out


def inject(df: pd.DataFrame, factor: float, date: str, lo: float, hi: float) -> pd.DataFrame:
    out = df.copy()
    hit = in_sector(out["wd"], lo, hi) & (out["local"] >= pd.Timestamp(date))
    out.loc[hit, "value"] *= factor
    return out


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
    for a, b in exclude:
        # The last named day is left out too.
        df = df[(df["local"] < a) | (df["local"] >= b + pd.Timedelta(days=1))]
    counts["after exclusions"] = len(df)
    if sector:
        df = df[in_sector(df["wd"], *sector)]
        counts["in sector"] = len(df)
    if df.empty:
        raise Stop(3, "no usable hours")
    return df.reset_index(drop=True), meta, counts


def coverage(df: pd.DataFrame, date: str) -> dict:
    a, d, b = windows(date)
    pre, post = df[(df["local"] >= a) & (df["local"] < d)], df[(df["local"] >= d) & (df["local"] < b)]
    return {"hours before": len(pre), "hours after": len(post),
            "months before": pre["local"].dt.to_period("M").nunique(),
            "months after": post["local"].dt.to_period("M").nunique(),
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

def tier_line(cmd: str) -> str:
    t = TIER[cmd]
    return ("UNVALIDATED: this method failed its pre-declared test (SKILL.md)." if t == "failed"
            else f"Evidence tier: {t} (SKILL.md, Validation status).")


CAVEAT = ("A step on a date is not a cause: an instrument change, or another source in the same "
          "direction, gives the same step. A lead, not evidence of a violation "
          "(La. R.S. 30:2383.10).")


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


def cmd_step(a) -> int:
    df, meta, counts = load(a.data, a.tz, a.sector, _spans(a.exclude))
    cov = coverage(df, a.date)
    if min(cov["months before"], cov["months after"]) < 12 * MIN_COVER:
        raise Stop(4, f"too few months with data around {a.date}: {cov}")
    s, _, e = windows(a.date)
    daily = normalise(df, a.out, "step", a.seed, s, e)
    r = summarise(step_ratios(daily, a.date))
    where = f"wind {a.sector[0]:g}-{a.sector[1]:g} degrees" if a.sector else "all winds"
    _emit(a.out, "step", [
        f"# Weather-normalised change at {a.date} ({where})", "", tier_line("step"), *_notes(meta), "",
        f"- After/before ratio: {r['ratio']:.3f} (90% interval {r['lo']:.3f} to {r['hi']:.3f}), "
        f"12 months each side, {N_REFITS} refits",
        f"- Raw ratio, weather not removed: {cov['raw ratio']:.3f}",
        f"- Hours: {counts}; {cov['hours before']} before, {cov['hours after']} after",
        "", CAVEAT], {"date": a.date, "sector": a.sector, **r, "coverage": cov, "counts": counts})
    return 0


def cmd_breaks(a) -> int:
    df, meta, counts = load(a.data, a.tz, a.sector, _spans(a.exclude))
    end = df["local"].max().normalize() + pd.Timedelta(days=1)
    normalise(df, a.out, "breaks", a.seed, df["local"].min().normalize(), end)
    raw = _rscript(["breaks", os.path.join(a.out, "breaks-daily.csv"), str(a.min_weeks)])
    found = json.loads(raw)
    rows = [f"- {b['date']} (95% interval {b['lo']} to {b['hi']})" for b in found] or ["- none"]
    _emit(a.out, "breaks", ["# Breakpoints in the weekly normalised series", "", tier_line("breaks"),
                            *_notes(meta), "", *rows, "",
                            "A smooth series still wanders, so the test finds more breaks than there "
                            "were events. Read a break only against a date known beforehand.",
                            "", CAVEAT], {"breaks": found, "counts": counts})
    return 0


def validate_a0(a) -> bool:
    dates, res = placebo_dates(), {}
    for tag, sector in (("a0-all", None), ("a0-sector", A_SECTOR)):
        df, _, counts = load(a.data, a.tz, sector)
        daily = normalise(df, a.out, tag, A0_SEED, "2013-01-01", "2019-01-01", a.refits)
        rows = [{"date": d, **summarise(step_ratios(daily, d))} for d in dates]
        n = sum(excludes_one(r) for r in rows)
        res[tag] = {"counts": counts, "excludes_no_change": n, "rows": rows}
        print(f"{tag}: interval excludes no change at {n} of {len(rows)}", flush=True)
    ok = res["a0-all"]["excludes_no_change"] <= A0_MAX_FALSE
    lines = [f"# A0 (false alarms): {'PASS' if ok else 'FAIL'}", ""]
    for tag, r in res.items():
        lines += [f"## {tag}: {r['excludes_no_change']} of {A0_N}", ""]
        lines += [f"- {x['date']}: {x['ratio']:.3f} ({x['lo']:.3f} to {x['hi']:.3f})"
                  + (" *" if excludes_one(x) else "") for x in r["rows"]] + [""]
    _emit(a.out, "a0", lines, {"pass": ok, **res})
    return ok


def validate_a(a) -> bool:
    df, _, counts = load(a.data, a.tz, A_SECTOR)
    s, _, e = windows(A_DATE)
    rows = []
    for size in A_SIZES:
        for seed in A_SEEDS:
            daily = normalise(inject(df, size, A_DATE, *A_SECTOR), a.out,
                              f"a-{size}-{seed}", seed, s, e, a.refits)
            rows.append({"true": size, "seed": seed, **summarise(step_ratios(daily, A_DATE))})
            print(rows[-1], flush=True)
    sc = score_a(rows)
    ok = all(v["pass"] for v in sc.values())
    lines = [f"# A (recovery): {'PASS' if ok else 'FAIL'}", ""]
    lines += [f"- true {k}: within 10 points {v['within']}/{v['n']}, covered {v['covers']}/{v['n']}, "
              f"{'pass' if v['pass'] else 'fail'}" for k, v in sc.items()] + [""]
    lines += [f"- {r['true']} seed {r['seed']}: {r['ratio']:.3f} ({r['lo']:.3f} to {r['hi']:.3f})"
              for r in rows]
    _emit(a.out, "a", lines, {"pass": ok, "score": {str(k): v for k, v in sc.items()},
                              "rows": rows, "counts": counts})
    return ok


def cmd_validate(a) -> int:
    if a.test == "london":
        os.makedirs(a.out, exist_ok=True)
        print(_rscript(["london", a.out, str(THREADS)]))
        return 0
    if not a.data:
        raise Stop(2, "--data is needed")
    return 0 if (validate_a0 if a.test == "a0" else validate_a)(a) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("health")
    h.add_argument("--install", action="store_true", help="restore the pinned R packages")
    h.set_defaults(fn=cmd_health)
    w = sub.add_parser("weather", help="add temperature, humidity and pressure to a joined file")
    w.add_argument("--joined", help="a file written by monitor-wind `join`")
    w.add_argument("--asos", help="ASOS station id, read from IEM")
    w.add_argument("--pollutant", help="bayou reference-schema CSV, with --noaa")
    w.add_argument("--noaa", help="comma-separated NOAA global-hourly station-year CSVs")
    w.add_argument("--site"), w.add_argument("--poc"), w.add_argument("--param")
    w.add_argument("--low-cost", action="store_true", help="with --pollutant: not an FRM/FEM monitor")
    w.add_argument("--network", default="LA_ASOS")
    w.add_argument("--max-station-km", type=float, default=mwind.MAX_KM)
    w.add_argument("--out", required=True)
    w.set_defaults(fn=cmd_weather)

    def common(q, need_data=True):
        q.add_argument("--data", required=need_data, help="a file written by `weather`")
        q.add_argument("--tz", default="Etc/GMT+6", help="local standard time of the monitor")
        q.add_argument("--out", required=True)

    s = sub.add_parser("step", help="after/before ratio around one date")
    b = sub.add_parser("breaks", help="breakpoints in the normalised series")
    for q in (s, b):
        common(q)
        q.add_argument("--sector", type=_pair, help="LO,HI wind degrees, clockwise")
        q.add_argument("--exclude", action="append", help="YYYY-MM-DD:YYYY-MM-DD, both days left out")
        q.add_argument("--seed", type=int, default=1)
    s.add_argument("--date", required=True)
    b.add_argument("--min-weeks", type=int, default=26)
    s.set_defaults(fn=cmd_step), b.set_defaults(fn=cmd_breaks)
    v = sub.add_parser("validate")
    v.add_argument("test", choices=["a0", "a", "london"])
    common(v, need_data=False)
    v.add_argument("--refits", type=int, default=N_REFITS, help=argparse.SUPPRESS)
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
