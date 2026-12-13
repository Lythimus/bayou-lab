#!/usr/bin/env python3
"""Low-cost sensor collocation audit with EPA sensortoolkit 1.1.0.

Run through uv with the pins in SKILL.md. The statistics are sensortoolkit's own functions,
called in the order and with the arguments its SensorEvaluation uses, so that a result here is
the number EPA's toolkit would print for the same data. See SKILL.md, Validation status.
"""
import argparse
import contextlib
import io
import json
import math
import os
import re
import subprocess
import sys
import urllib.request

# Set from the Validation status results in SKILL.md. Until (A) passes, audit output is UNVALIDATED.
VALIDATED_A = True    # metric computation reproduces EPA's published case study (test A, 2026-12-09)
VALIDATED_A2 = False  # bayou reference-schema reader reproduces it with AQS data

GATE_MB = 50
CACHE = os.path.expanduser("~/.cache/bayou-lab/sensor-collocation")
DURANGO_URL = "https://pasteur.epa.gov/uploads/10.23719/1531904/"
DURANGO_FILES = ["PA01_durango_pm25pm10.csv", "PA03_durango_pm25pm10.csv",
                 "PA05_durango_pm25pm10.csv", "ref-met_durango_may.csv"]

# AQS parameter codes for the pollutants sensortoolkit has EPA targets for.
AQS_CODE = {"PM25": "88101", "PM10": "81102", "O3": "44201", "NO2": "42602",
            "SO2": "42401", "CO": "42101"}
DISPLAY = {"PM25": "PM2.5", "PM10": "PM10", "O3": "O₃", "NO2": "NO₂", "SO2": "SO₂", "CO": "CO"}
UNIT = {"PM25": "µg/m³", "PM10": "µg/m³", "O3": "ppb", "NO2": "ppb", "SO2": "ppb", "CO": "ppm"}

EXIT_FAIL, EXIT_USAGE, EXIT_NODATA, EXIT_GATE, EXIT_INCOMPLETE = 1, 2, 3, 4, 5

BANNER = ("UNVALIDATED: the computation behind these numbers has not reproduced EPA's published "
          "sensortoolkit case study (SKILL.md, Validation status). These numbers are not findings.")
READER_NOTE = ("The bayou reference-schema reader has not yet been checked against AQS data (SKILL.md, test A2); "
               "the reference values it read should be spot-checked against the source.")


def validated_a():
    """VALIDATED_A, unless this machine's last `validate durango` run failed (e.g. after a dependency change)."""
    try:
        with open(os.path.join(CACHE, "validation", "durango.json")) as f:
            return VALIDATED_A and json.load(f).get("verdict") != "FAIL"
    except (OSError, ValueError):
        return VALIDATED_A


class Stop(Exception):
    def __init__(self, msg, code):
        super().__init__(msg)
        self.code = code


@contextlib.contextmanager
def quiet(verbose=False):
    """sensortoolkit prints progress on stdout; keep it off the result stream."""
    if verbose:
        with contextlib.redirect_stdout(sys.stderr):
            yield
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            yield


def libs():
    import numpy as np
    import pandas as pd
    import sensortoolkit as stk
    return np, pd, stk


# ---------------------------------------------------------------- time zones

def parse_tz(tz):
    """'UTC', 'UTC-7' / 'UTC+05:30' (fixed offsets, no daylight saving) or an IANA name."""
    import pytz
    if tz is None or tz.upper() in ("UTC", "Z", "GMT"):
        return pytz.UTC
    m = re.fullmatch(r"(?:UTC|GMT)?([+-])(\d{1,2})(?::?(\d{2}))?", tz.strip(), re.I)
    if m:
        mins = int(m.group(2)) * 60 + int(m.group(3) or 0)
        return pytz.FixedOffset(mins if m.group(1) == "+" else -mins)
    return pytz.timezone(tz)


def to_utc_index(series, tz):
    """Parse a time column to a tz-aware UTC index. Numbers are taken as Unix seconds (UTC)."""
    _, pd, _ = libs()
    s = series
    if pd.api.types.is_numeric_dtype(s):
        return pd.DatetimeIndex(pd.to_datetime(s, unit="s", utc=True))
    parsed = pd.to_datetime(s, errors="coerce")
    if not pd.api.types.is_datetime64_any_dtype(parsed):
        # Offsets that change partway (local time across a daylight-saving switch) leave pandas
        # 1.3 with an object index; utc=True resolves each stamp by its own offset.
        return pd.DatetimeIndex(pd.to_datetime(s, errors="coerce", utc=True))
    idx = pd.DatetimeIndex(parsed)
    if idx.tz is not None:
        return idx.tz_convert("UTC")
    return idx.tz_localize(parse_tz(tz), ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")


# ---------------------------------------------------------------- readers

TIME_GUESS = ["datetime", "DateTime", "time_stamp", "timestamp", "UTCDateTime", "Date", "date", "time"]


def pick(cols, wanted, guesses, what, required=True):
    if wanted:
        if wanted not in cols:
            raise Stop(f"column {wanted!r} not in file (columns: {', '.join(cols)})", EXIT_USAGE)
        return wanted
    for g in guesses:
        if g in cols:
            return g
    if required:
        raise Stop(f"no {what} column found; pass it explicitly (columns: {', '.join(cols)})", EXIT_USAGE)
    return None


def read_sensor(path, param, a):
    """One sensor's CSV -> SDFS-style frame: UTC index, <param>_Value, Temp_Value (°C), RH_Value."""
    np, pd, _ = libs()
    raw = pd.read_csv(path)
    cols = list(raw.columns)
    tcol = pick(cols, a.time_col, TIME_GUESS, "time")
    vguess = {"PM25": ["PM25_Value", "pm2.5_atm", "pm2.5_atm_a", "PM25a_ATM", "pm2.5_cf_1", "PM2.5"],
              "PM10": ["PM10_Value", "pm10.0_atm", "PM10a_ATM", "PM10"]}.get(param, [f"{param}_Value", param])
    vcol = pick(cols, a.value_col, vguess, f"{param} value")
    rcol = pick(cols, a.rh_col, ["RH_Value", "humidity", "RH", "rh"], "RH", required=False)
    tpcol = pick(cols, a.temp_col, ["Temp_Value", "temperature", "Temp", "temp"], "temperature", required=False)
    idx = to_utc_index(raw[tcol], a.sensor_tz)
    df = pd.DataFrame(index=idx)
    df.index.name = "DateTime"
    df[f"{param}_Value"] = pd.to_numeric(raw[vcol], errors="coerce").values
    if tpcol:
        t = pd.to_numeric(raw[tpcol], errors="coerce").values
        df["Temp_Value"] = (t - 32) * 5 / 9 if a.temp_unit == "F" else t
    if rcol:
        df["RH_Value"] = pd.to_numeric(raw[rcol], errors="coerce").values
    df = df[df.index.notna()].sort_index()
    if df[f"{param}_Value"].count() < 3:
        raise Stop(f"{path}: fewer than 3 numeric {param} values in column {vcol!r}", EXIT_NODATA)
    return df, {"file": os.path.basename(path), "time_col": tcol, "value_col": vcol,
                "rh_col": rcol, "temp_col": tpcol}


def unit_kind(u):
    u = u.lower()
    if "carbon" in u:
        return None
    if "million" in u:
        return "ppm"
    if "billion" in u:
        return "ppb"
    if "microgram" in u or "ug/m3" in u or "µg/m³" in u:
        return "µg/m³"
    return None


def is_bayou_schema(cols):
    return {"sample_start_utc", "parameter_code", "method_type", "value"}.issubset(cols)


def read_reference(path, param, a):
    """Hourly reference -> UTC hourly grid with <param>_Value, <param>_Method, RH/Temp if given."""
    np, pd, _ = libs()
    raw = pd.read_csv(path, dtype=str)
    cols = list(raw.columns)
    info = {"file": os.path.basename(path)}
    if is_bayou_schema(cols):
        info["format"] = "bayou reference-data schema"
        r = raw[raw["parameter_code"] == AQS_CODE[param]]
        r = r[r["method_type"].isin(["FRM", "FEM"])]
        r = r[r["duration"].fillna("").str.upper().str.startswith("1 HOUR")]
        if a.ref_site:
            r = r[r["site_id"] == a.ref_site]
        if a.ref_poc:
            r = r[r["poc"] == str(a.ref_poc)]
        if a.ref_method_match:
            r = r[r["method_name"].fillna("").str.contains(a.ref_method_match, case=False, regex=False)]
        mons = sorted(set(r["monitor_id"]))
        if not mons:
            raise Stop(f"{path}: no 1-hour FRM/FEM rows for parameter {AQS_CODE[param]}", EXIT_NODATA)
        if len(mons) > 1:
            desc = r.groupby("monitor_id")["method_name"].first()
            raise Stop("more than one reference monitor; choose with --ref-site/--ref-poc/--ref-method-match:\n  "
                       + "\n  ".join(f"{m}: {desc[m]}" for m in mons), EXIT_USAGE)
        info.update(monitor_id=mons[0], site_name=r["site_name"].fillna("").iloc[0], method_type=r["method_type"].iloc[0],
                    unit=r["unit"].iloc[0], latitude=r["latitude"].iloc[0], longitude=r["longitude"].iloc[0])
        method = r["method_name"].iloc[0]
        idx = pd.DatetimeIndex(pd.to_datetime(r["sample_start_utc"], utc=True))
        vals = pd.to_numeric(r["value"], errors="coerce").values
        units = sorted(set(r["unit"].fillna("")))
        kinds = {unit_kind(u) for u in units}
        if len(kinds) != 1 or None in kinds:
            raise Stop(f"{path}: reference unit {units} is not one of µg/m³, ppm or ppb", EXIT_USAGE)
        kind = kinds.pop()
        # bayou carries AQS units as published; AQS reports O3 in ppm, sensortoolkit's targets are ppb.
        if kind == "ppm" and UNIT[param] == "ppb":
            vals = vals * 1000
            info["unit_converted"] = "ppm to ppb (x1000)"
        elif kind != UNIT[param]:
            raise Stop(f"{path}: reference is in {units[0]}, but {DISPLAY[param]} is scored in {UNIT[param]}",
                       EXIT_USAGE)
        ref = pd.DataFrame({f"{param}_Value": vals}, index=idx)
    else:
        info["format"] = "plain CSV"
        tcol = pick(cols, a.ref_time_col, TIME_GUESS, "reference time")
        vcol = pick(cols, a.ref_value_col, [f"{param}_Value", param, "PM25" if param == "PM25" else param],
                    "reference value")
        if not a.ref_method:
            raise Stop("a plain-CSV reference needs --ref-method (the FRM/FEM make and model)", EXIT_USAGE)
        method = a.ref_method
        idx = to_utc_index(raw[tcol], a.ref_tz)
        ref = pd.DataFrame({f"{param}_Value": pd.to_numeric(raw[vcol], errors="coerce").values}, index=idx)
        rcol = pick(cols, a.ref_rh_col, ["RH_Value", "RELHUM", "RH"], "reference RH", required=False)
        tcol2 = pick(cols, a.ref_temp_col, ["Temp_Value", "TEMP", "Temp"], "reference temperature", required=False)
        if rcol:
            ref["RH_Value"] = pd.to_numeric(raw[rcol], errors="coerce").values
        if tcol2:
            ref["Temp_Value"] = pd.to_numeric(raw[tcol2], errors="coerce").values
        info.update(time_col=tcol, value_col=vcol, rh_col=rcol, temp_col=tcol2)
    ref = ref[ref.index.notna()]
    off = (ref.index != ref.index.floor("H")).sum()
    if off:
        # Sub-hourly or hour-ending stamps would fall off the hour grid below and be dropped, not averaged.
        raise Stop(f"{path}: {off} reference times are not on the hour; give hourly values stamped at the "
                   f"start of each hour", EXIT_USAGE)
    ref = ref.groupby(level=0).mean().sort_index()
    grid = pd.date_range(ref.index.min().floor("H"), ref.index.max().floor("H"), freq="H", tz="UTC")
    ref = ref.reindex(grid)
    ref.index.name = "DateTime"
    # sensortoolkit names the reference from the first non-null method label, so every hour carries it.
    ref[f"{param}_Method"] = method
    info["method"] = method
    return ref, info


# ---------------------------------------------------------------- evaluation

def evaluate(full_list, serials, ref_h, param, name="sensor", verbose=False, correction=None):
    """The SensorEvaluation sequence: average, deployment dict, CV, RMSE, reference stats, regressions."""
    np, pd, stk = libs()
    from sensortoolkit.datetime_utils import sensor_averaging, interval_averaging
    from sensortoolkit.deploy import deployment_period, construct_deploy_dict, deploy_ref_stats
    from sensortoolkit.calculate import cv, rmse, regression_stats
    if correction == "purpleair-us":
        if param != "PM25":
            raise Stop("--correction purpleair-us is a PM2.5 equation; it cannot be applied to " + param, EXIT_USAGE)
        from sensortoolkit.model import purpleair_us_corr
        out = []
        for df in full_list:
            if "RH_Value" not in df:
                raise Stop("--correction purpleair-us needs sensor RH", EXIT_USAGE)
            lost = int((df[f"{param}_Value"].notna() & df["RH_Value"].isna()).sum())
            if lost:
                print(f"warning: --correction drops {lost} sensor records that have PM but no RH", file=sys.stderr)
            df = purpleair_us_corr(df.copy(), param)
            df[f"{param}_Value"] = df.pop(f"{param}_corrected")
            out.append(df)
        full_list = out
    with quiet(verbose):
        data = sensor_averaging(full_list, sensor_serials=serials, name=name, write_to_file=False)
        hourly = [data["1-hour"][s] for s in serials.values()]
        daily = [data["24-hour"][s] for s in serials.values()]
        full = [data["full"][s] for s in serials.values()]
        ref_d = interval_averaging(ref_h, freq="D", interval_count=24, thres=0.75)
        dep_df = deployment_period(full, name, serials)
        deploy = construct_deploy_dict(dep_df, full, hourly, daily, name, {}, {})
        if len(deploy["Deployment Groups"]) > 1:
            # sensortoolkit splits sensors whose first or last record differs by more than a day into
            # separate groups and computes precision per group; one audit covers one common period.
            spans = "\n  ".join(f"{r.Sensor_Serial}: {r.Begin} to {r.End}" for r in dep_df.itertuples())
            raise Stop("the sensors' records do not cover the same period (within one day); trim the files "
                       "to a common period:\n  " + spans, EXIT_USAGE)
        multi = len(full_list) > 1
        if multi:
            deploy = cv(hourly, deploy, param=param)
        deploy = rmse(hourly, ref_h, deploy, param=param)
        ref_name = ref_h[f"{param}_Method"].dropna().unique()[0]
        deploy = deploy_ref_stats(deploy, ref_h.copy(), param=param, ref_name=ref_name)
        if multi:
            deploy = cv(daily, deploy, param=param)
        deploy = rmse(daily, ref_d, deploy, param=param)
        deploy = deploy_ref_stats(deploy, ref_d.copy(), param=param, ref_name=ref_name)
        h_stats = regression_stats(hourly if multi else hourly[0], ref_h, deploy, param, serials, verbose=False)
        d_stats = regression_stats(daily if multi else daily[0], ref_d, deploy, param, serials, verbose=False)
    return {"hourly": hourly, "daily": daily, "ref_h": ref_h, "ref_d": ref_d, "deploy": deploy,
            "h_stats": h_stats, "d_stats": d_stats, "serials": serials, "param": param}


def humidity_split(ev, threshold=75.0):
    """Exploratory: per-sensor 1-hour regression on hours above and at/below an RH threshold.

    Reference RH is preferred: a PurpleAir's internal RH reads low because the board warms the air.
    """
    np, pd, _ = libs()
    from sensortoolkit.calculate import regression_stats
    p = ev["param"]
    ref_h = ev["ref_h"]
    if "RH_Value" in ref_h and ref_h["RH_Value"].count() > 0:
        rh, src = ref_h["RH_Value"], "reference monitor"
    else:
        rhs = [h["RH_Value"] for h in ev["hourly"] if "RH_Value" in h]
        if not rhs:
            return {"source": None, "note": "no RH in sensor or reference data"}
        rh, src = pd.concat(rhs, axis=1).mean(axis=1), "sensor (internal; reads low)"
    paired = pd.concat([h[f"{p}_Value"] for h in ev["hourly"]], axis=1).notna().any(axis=1)
    paired &= ref_h[f"{p}_Value"].reindex(paired.index).notna()
    rh_p = rh.reindex(paired.index)[paired]
    out = {"source": src, "threshold": threshold, "paired_hours_with_rh": int(rh_p.count()),
           "hours_above": int((rh_p > threshold).sum()),
           "share_above": round(float((rh_p > threshold).mean() * 100), 1) if rh_p.count() else None,
           "rh_min": None if rh_p.dropna().empty else round(float(rh_p.min()), 1),
           "rh_max": None if rh_p.dropna().empty else round(float(rh_p.max()), 1),
           "strata": {}}
    sat = round(float((rh_p >= 99).mean() * 100), 1) if rh_p.count() else 0.0
    if src.startswith("sensor") and sat > 10:
        # A PurpleAir's internal RH usually reads below ambient; long runs at 99-100% point to a
        # wet or failing element, which also skews any RH-based correction.
        out["saturated_note"] = (f"the sensor's RH read 99% or more in {sat}% of paired hours, which suggests a "
                                 f"saturated or failing humidity element; the split and any RH-based correction "
                                 f"are unreliable")
    for label, mask in (("above", rh > threshold), ("at_or_below", rh <= threshold)):
        masked = []
        for h in ev["hourly"]:
            m = h.copy()
            m.loc[~mask.reindex(m.index).fillna(False), f"{p}_Value"] = np.nan
            masked.append(m)
        rows = []
        with quiet():
            try:
                st = regression_stats(masked if len(masked) > 1 else masked[0], ref_h, ev["deploy"], p,
                                      ev["serials"], verbose=False)
            except Exception as e:   # a stratum with almost no hours
                out["strata"][label] = {"error": str(e)}
                continue
        for _, r in st.iterrows():
            if r["Reference"] == "Metric Average:":
                continue
            rows.append({"sensor": r["Sensor_Serial"], "n": None if pd.isna(r["N"]) else int(r["N"]),
                         "r2": fnum(r["R$^2$"]), "slope": fnum(r["Slope"]),
                         "intercept": fnum(r["Intercept"]), "rmse": fnum(r["Sensor RMSE"])})
        out["strata"][label] = rows
    return out


def fnum(x, nd=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else round(x, nd)


# ---------------------------------------------------------------- targets and summary

def targets(param):
    _, _, stk = libs()
    with quiet():
        t = stk.Parameter(param).PerformanceTargets.get_all_metrics()
    flat = {}
    for cat in t.values():
        for k, v in cat.items():
            b = v.get("bounds")
            if b and tuple(b) != (0, 0):
                flat[k] = tuple(b)
    return flat


def within(x, b):
    return x is not None and b[0] <= x <= b[1]


def summarize(ev, sensor_info, ref_info, humidity, correction=None):
    _, pd, _ = libs()
    p = ev["param"]
    grp = ev["deploy"]["Deployment Groups"]["Group 1"]
    tg = targets(p)
    sensors = []
    for n, serial in ev["serials"].items():
        row = {"sensor": serial, "file": sensor_info[int(n) - 1]["file"],
               "recording_interval": grp["sensors"][n].get("recording_interval"),
               "deploy_issues": grp["sensors"][n].get("deploy_issues") == "True"}
        for label, st in (("1h", ev["h_stats"]), ("24h", ev["d_stats"])):
            r = st[st["Sensor_Serial"] == serial].iloc[0]
            row[label] = {"r2": fnum(r["R$^2$"]), "slope": fnum(r["Slope"]), "intercept": fnum(r["Intercept"]),
                          "rmse": fnum(r["Sensor RMSE"]), "n": None if pd.isna(r["N"]) else int(r["N"]),
                          "uptime": grp["sensors"][n].get("uptime_1-hour" if label == "1h" else "uptime_24-hour")}
        sensors.append(row)
    dep = {}
    for label, suf in (("1h", "_1-hour"), ("24h", "_24-hour")):
        err = grp.get(p, {}).get("Error", {})
        prc = grp.get(p, {}).get("Precision", {})
        ref = grp.get(p, {}).get("Reference", {})
        dep[label] = {"rmse": err.get("rmse" + suf), "nrmse": err.get("nrmse" + suf),
                      "cv": prc.get("cv" + suf), "sd": prc.get("std" + suf), "n_concurrent": prc.get("n" + suf),
                      "ref_min": ref.get("conc_min" + suf), "ref_max": ref.get("conc_max" + suf),
                      "ref_mean": ref.get("conc_mean" + suf),
                      "ref_periods_above_goal": ref.get("n_exceed_conc_goal" + suf)}
    # Scoring as in EPA's reports: device metrics per sensor; error met if RMSE or NRMSE is; precision if SD or CV is.
    score = {}
    for label in ("1h", "24h"):
        s = {}
        for k, key in (("R^2", "r2"), ("Slope", "slope"), ("Intercept", "intercept")):
            if k in tg:
                s[key] = sum(within(x[label][key], tg[k]) for x in sensors)
        d = dep[label]
        s["error"] = within(d["rmse"], tg["RMSE"]) or ("NRMSE" in tg and within(d["nrmse"], tg["NRMSE"]))
        if d["sd"] is not None:
            s["precision"] = within(d["sd"], tg["SD"]) or within(d["cv"], tg["CV"])
        else:
            s["precision"] = None
        score[label] = s
    days = (grp["sensors"] and pd.Timedelta(grp["eval_duration"]).total_seconds() / 86400)
    gaps = []
    if len(sensors) < 3:
        gaps.append(f"{len(sensors)} sensor(s): EPA recommends at least three identical sensors"
                    + ("; precision (SD, CV) cannot be computed from one" if len(sensors) == 1 else ""))
    if days < 30:
        gaps.append(f"deployment of {days:.1f} days: EPA's base test runs at least 30 consecutive days")
    n24 = min((x["24h"]["n"] or 0) for x in sensors)
    if n24 < 23:
        gaps.append(f"{n24} valid 24-hour pairs for the weakest sensor: EPA's ideal is at least 23 over 30 days")
    goal = dep["24h"]["ref_periods_above_goal"]
    if p == "PM25" and not goal:
        gaps.append("no 24-hour reference average above 25 µg/m³: EPA's goal is at least one, "
                    "so that a low concentration range does not depress R²")
    if humidity.get("saturated_note"):
        gaps.append(humidity["saturated_note"])
    if humidity.get("share_above"):
        gaps.append(f"{humidity['share_above']}% of paired hours had RH above {humidity['threshold']:g}% "
                    f"({humidity['source']}); EPA's case study could not speak to those conditions")
    tier = "UNVALIDATED" if not validated_a() else ("exploratory" if correction else "published method")
    return {"tier": tier,
            "reference_reader_validated": VALIDATED_A2 if ref_info.get("format", "").startswith("bayou") else None,
            "param": p, "unit": UNIT[p], "correction": correction,
            "deployment": {"start_utc": grp["eval_start"], "end_utc": grp["eval_end"],
                           "days": round(days, 2), "n_sensors": len(sensors)},
            "reference": ref_info, "sensors": sensors, "deployment_metrics": dep,
            "targets": {k: list(v) for k, v in tg.items()}, "score": score,
            "humidity": humidity, "protocol_gaps": gaps,
            "sensortoolkit_version": ev["deploy"].get("sensortoolkit Version")}


def fmt(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def report_md(s):
    p, u = s["param"], s["unit"]
    t = s["targets"]
    L = []
    if s["tier"] == "UNVALIDATED":
        L += [f"**{BANNER}**", ""]
    if s["reference_reader_validated"] is False:
        L += [f"*{READER_NOTE}*", ""]
    L += [f"# Collocation audit: {DISPLAY[p]} sensors against {s['reference'].get('method')}", "",
          f"- Deployment: {s['deployment']['start_utc']} to {s['deployment']['end_utc']} "
          f"({s['deployment']['days']} days), {s['deployment']['n_sensors']} sensor(s).",
          f"- Reference: {s['reference'].get('method')}"
          + (f", AQS monitor {s['reference']['monitor_id']}"
             + (f" ({s['reference']['site_name']})" if s['reference'].get('site_name') else "")
             + f", {s['reference'].get('method_type')}" if s['reference'].get('monitor_id') else "")
          + f"; file {s['reference']['file']}.",
          f"- Correction applied to sensor data: {s['correction'] or 'none (out-of-the-box)'}.",
          f"- Computed with EPA sensortoolkit {s['sensortoolkit_version']}; tier: {s['tier']}.", ""]
    d1, d24 = s["deployment_metrics"]["1h"], s["deployment_metrics"]["24h"]
    L += [f"Reference range: 1-hour {fmt(d1['ref_min'],1)}–{fmt(d1['ref_max'],1)}, mean {fmt(d1['ref_mean'],1)}; "
          f"24-hour {fmt(d24['ref_min'],1)}–{fmt(d24['ref_max'],1)}, mean {fmt(d24['ref_mean'],1)} {u}.", ""]
    L += ["## Sensor against reference", "",
          "| Sensor | Interval | R² | Slope | Intercept | RMSE | N | Uptime % |", "|---|---|---|---|---|---|---|---|"]
    for x in s["sensors"]:
        for lab in ("1h", "24h"):
            m = x[lab]
            L.append(f"| {x['sensor']} | {lab} | {fmt(m['r2'])} | {fmt(m['slope'])} | {fmt(m['intercept'])} | "
                     f"{fmt(m['rmse'])} | {m['n'] if m['n'] is not None else '–'} | {fmt(m['uptime'],0)} |")
    L += ["", "EPA targets: " + "; ".join(f"{k} {v[0]}–{v[1]}" for k, v in t.items()) + ". "
          "Error is met if RMSE or NRMSE is within target; precision if SD or CV is "
          "(EPA/600/R-20/280). For PM2.5, EPA's base test compares 24-hour averages.", "",
          "## Deployment metrics", "", "| Interval | RMSE | NRMSE % | CV % | SD | Concurrent pairs |",
          "|---|---|---|---|---|---|"]
    for lab, d in (("1h", d1), ("24h", d24)):
        L.append(f"| {lab} | {fmt(d['rmse'],1)} | {fmt(d['nrmse'],1)} | {fmt(d['cv'],1)} | {fmt(d['sd'],1)} | "
                 f"{d['n_concurrent'] if d['n_concurrent'] is not None else '–'} |")
    L += ["", "## Against EPA's targets", ""]
    n = s["deployment"]["n_sensors"]
    for lab in ("1h", "24h"):
        sc = s["score"][lab]
        parts = [f"{k} {sc[k]} of {n}" for k in ("r2", "slope", "intercept") if k in sc]
        parts.append("error " + ("met" if sc["error"] else "not met"))
        parts.append("precision " + ({True: "met", False: "not met", None: "not computable"}[sc["precision"]]))
        L.append(f"- {lab}: " + ", ".join(parts) + ".")
    h = s["humidity"]
    L += ["", "## Humidity (exploratory)", ""]
    if h.get("source"):
        L.append(f"RH from the {h['source']}: {h['rh_min']}–{h['rh_max']}%. {h['hours_above']} of "
                 f"{h['paired_hours_with_rh']} paired hours ({h['share_above']}%) were above {h['threshold']:.0f}%.")
        for lab, name in (("above", f"RH > {h['threshold']:.0f}%"), ("at_or_below", f"RH ≤ {h['threshold']:.0f}%")):
            rows = h["strata"].get(lab)
            if isinstance(rows, list) and rows:
                L.append(f"- {name}: " + "; ".join(
                    f"{r['sensor']} N={r['n']}, R² {fmt(r['r2'])}, slope {fmt(r['slope'])}, RMSE {fmt(r['rmse'])}"
                    for r in rows))
    else:
        L.append(h.get("note", "no RH data"))
    if s["protocol_gaps"]:
        L += ["", "## Where this deployment falls short of EPA's base-test protocol", ""]
        L += [f"- {g}" for g in s["protocol_gaps"]]
    L += ["", "## Data limitations and uncertainty (for release with the data)", "", limitations_block(s)]
    return "\n".join(L) + "\n"


def limitations_block(s):
    p, u = s["param"], s["unit"]
    d24 = s["deployment_metrics"]["24h"]
    xs = s["sensors"]
    slopes = [x["24h"]["slope"] for x in xs if x["24h"]["slope"] is not None]
    r2s = [x["24h"]["r2"] for x in xs if x["24h"]["r2"] is not None]
    h = s["humidity"]
    rng = lambda v: (f"{min(v):.2f}" if len(v) == 1 or min(v) == max(v) else f"{min(v):.2f}–{max(v):.2f}") if v else "–"
    txt = (f"> **Data source, accuracy and limitations.** These {DISPLAY[p]} readings come from "
           f"{s['deployment']['n_sensors']} low-cost sensor(s), not from an EPA Federal Reference Method or "
           f"Federal Equivalent Method instrument under 40 CFR Parts 50 and 58. The sensors were run beside "
           f"{s['reference'].get('method')} from {s['deployment']['start_utc'][:10]} to "
           f"{s['deployment']['end_utc'][:10]}. Over that period, 24-hour sensor averages tracked the reference "
           f"with R² {rng(r2s)} and slope {rng(slopes)}, and differed from it by {fmt(d24['rmse'],1)} {u} "
           f"(RMSE). The reference ranged from {fmt(d24['ref_min'],1)} to {fmt(d24['ref_max'],1)} {u} "
           f"as 24-hour averages; readings outside that range, or under other weather, may be less accurate. ")
    if h.get("saturated_note"):
        txt += (f"The sensor's humidity readings look faulty ({h['saturated_note']}), so no humidity "
                f"figure is given here. ")
    elif h.get("share_above") is not None:
        txt += (f"{h['share_above']}% of the comparison hours had relative humidity above {h['threshold']:g}%; the EPA "
                f"case study behind these methods was run in dry conditions and could not speak to humid ones. ")
    txt += (f"The comparison follows U.S. EPA's performance targets for air sensors "
            f"(EPA/600/R-20/280 and companion reports), which are voluntary and for non-regulatory "
            f"supplemental and informational monitoring; in EPA's words, \"testing results do not constitute "
            f"certification or endorsement by the U.S. EPA.\" Under Louisiana's Community Air Monitoring "
            f"Reliability Act (La. R.S. 30:2383.1 et seq.), data from non-FRM/FEM monitors cannot by itself "
            f"demonstrate that a stationary source is in violation of environmental law or a permit, and is "
            f"not offered here as such. It is provided for public awareness, investigative and research "
            f"purposes, and to support a request for official monitoring by LDEQ or EPA.")
    if s["tier"] == "UNVALIDATED":
        txt = f"> **{BANNER}**\n>\n" + txt
    return txt


# ---------------------------------------------------------------- commands

def cmd_health(a):
    out = {}
    try:
        np, pd, stk = libs()
        import statsmodels
        out.update(python=sys.version.split()[0], sensortoolkit=stk.__version__ if hasattr(stk, "__version__") else "?",
                   pandas=pd.__version__, numpy=np.__version__, statsmodels=statsmodels.__version__)
        with quiet():
            targets("PM25")
        out["targets_readable"] = True
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    root = bayou_root()
    out["bayou_root_found"] = bool(root)
    out["aqs_py"] = bool(root and os.path.isfile(os.path.join(root, "skills/public-air-monitors/aqs.py")))
    out["validated_A"] = validated_a()
    out["validated_A2"] = VALIDATED_A2
    print(json.dumps(out, indent=2))
    return 0 if "error" not in out else EXIT_INCOMPLETE


def cmd_audit(a):
    if not a.sensor:
        raise Stop("give at least one --sensor CSV", EXIT_USAGE)
    full, infos = [], []
    for path in a.sensor:
        df, info = read_sensor(path, a.param, a)
        full.append(df)
        infos.append(info)
    names = a.name or [os.path.splitext(os.path.basename(p))[0] for p in a.sensor]
    if len(names) != len(full):
        raise Stop("give one --name per --sensor", EXIT_USAGE)
    if len(set(names)) != len(names):
        # sensortoolkit keys every result by name, so a repeated name reports one sensor twice.
        raise Stop("sensor names repeat (" + ", ".join(names) + "); give a distinct --name per --sensor", EXIT_USAGE)
    serials = {str(i): n for i, n in enumerate(names, 1)}
    if a.correction == "purpleair-us" and a.param != "PM25":
        raise Stop("--correction purpleair-us is a PM2.5 equation; it cannot be applied to " + a.param, EXIT_USAGE)
    if a.correction == "purpleair-us":
        # Barkjohn et al. 2021 fit the US-wide equation on pm2.5_cf_1; on pm2.5_atm it gives a different answer.
        off = [i["value_col"] for i in infos if "cf_1" not in i["value_col"].lower() and "cf1" not in i["value_col"].lower()]
        if off:
            print(f"warning: --correction purpleair-us was fit on pm2.5_cf_1, but the value column is "
                  f"{', '.join(sorted(set(off)))}; set --value-col pm2.5_cf_1", file=sys.stderr)
    ref_h, ref_info = read_reference(a.reference, a.param, a)
    ev = evaluate(full, serials, ref_h, a.param, verbose=a.verbose, correction=a.correction)
    hum = humidity_split(ev, a.rh_threshold)
    s = summarize(ev, infos, ref_info, hum, a.correction)
    md = report_md(s)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "audit.json"), "w") as f:
            json.dump(s, f, indent=2, default=str)
        with open(os.path.join(a.out, "audit.md"), "w") as f:
            f.write(md)
        print(f"wrote {os.path.join(a.out, 'audit.md')} and audit.json", file=sys.stderr)
    print(md)
    return 0


# ---------------------------------------------------------------- validation

PUBLISHED = {
    # Supplemental1_CaseStudy_PM25_Testing_Report.pdf p.2 (Kumar et al. 2025): value, decimals printed
    "sensor": {
        "PA01": {"1h": {"r2": (0.64, 2), "slope": (0.61, 2), "intercept": (-1.76, 2), "uptime": (97, 0), "n": (676, None)},
                 "24h": {"r2": (0.49, 2), "slope": (0.58, 2), "intercept": (-1.56, 2), "uptime": (97, 0), "n": (28, None)}},
        "PA03": {"1h": {"r2": (0.66, 2), "slope": (0.71, 2), "intercept": (-1.95, 2), "uptime": (95, 0), "n": (658, None)},
                 "24h": {"r2": (0.50, 2), "slope": (0.65, 2), "intercept": (-1.59, 2), "uptime": (97, 0), "n": (28, None)}},
        "PA05": {"1h": {"r2": (0.65, 2), "slope": (0.61, 2), "intercept": (-1.41, 2), "uptime": (95, 0), "n": (660, None)},
                 "24h": {"r2": (0.52, 2), "slope": (0.58, 2), "intercept": (-1.23, 2), "uptime": (97, 0), "n": (28, None)}},
    },
    "deployment": {
        "1h": {"rmse": (4.6, 1), "nrmse": (69.2, 1), "cv": (12.0, 1), "sd": (0.3, 1), "n_concurrent": (608, None),
               "ref_min": (1.6, 1), "ref_max": (32.0, 1), "ref_mean": (6.7, 1)},
        "24h": {"rmse": (4.4, 1), "nrmse": (64.0, 1), "cv": (9.1, 1), "sd": (0.2, 1), "n_concurrent": (28, None),
                "ref_min": (4.2, 1), "ref_max": (11.4, 1), "ref_mean": (6.8, 1)},
    },
    # Kumar et al. 2025 Section 3: "RMSE = 4.42–4.94 µg/m3" at 1 hour, per sensor.
    "sensor_rmse_1h_range": ((4.42, 2), (4.94, 2)),
}


def matches(x, pub, nd):
    if x is None:
        return False
    if nd is None:
        return int(x) == pub
    return abs(float(x) - pub) <= 0.5 * 10 ** (-nd) + 1e-9


def compare_published(s):
    rows = []
    for x in s["sensors"]:
        for lab in ("1h", "24h"):
            for k, (pub, nd) in PUBLISHED["sensor"][x["sensor"]][lab].items():
                v = x[lab][k]
                rows.append((f"{x['sensor']} {lab} {k}", v, pub, nd, matches(v, pub, nd)))
    for lab in ("1h", "24h"):
        for k, (pub, nd) in PUBLISHED["deployment"][lab].items():
            v = s["deployment_metrics"][lab][k]
            rows.append((f"deployment {lab} {k}", v, pub, nd, matches(v, pub, nd)))
    rm = [x["1h"]["rmse"] for x in s["sensors"]]
    (lo, lnd), (hi, hnd) = PUBLISHED["sensor_rmse_1h_range"]
    rows.append(("per-sensor 1h RMSE, lowest", min(rm), lo, lnd, matches(min(rm), lo, lnd)))
    rows.append(("per-sensor 1h RMSE, highest", max(rm), hi, hnd, matches(max(rm), hi, hnd)))
    return rows


def fetch(url, dest, budget):
    """Download once into the cache; budget is a one-item list of bytes left under the gate."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60)
    size = int(head.headers.get("Content-Length") or 0)
    if not size:
        raise Stop(f"{url} gave no size, so the {GATE_MB} MB gate cannot be checked; not downloaded", EXIT_GATE)
    if size > budget[0]:
        raise Stop(f"{url} is {size / 1e6:.1f} MB, over the {GATE_MB} MB gate left", EXIT_GATE)
    budget[0] -= size
    data = urllib.request.urlopen(url, timeout=120).read()
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dest)


def durango_files(max_mb):
    d = os.path.join(CACHE, "durango")
    os.makedirs(d, exist_ok=True)
    budget = [max_mb * 1e6]
    try:
        for f in DURANGO_FILES:
            fetch(DURANGO_URL + f, os.path.join(d, f), budget)
    except Stop:
        raise
    except Exception as e:
        raise Stop(f"INCOMPLETE: could not read {DURANGO_URL}: {type(e).__name__}: {e}", EXIT_INCOMPLETE)
    return d


def peak_hour(times, temps):
    """Hour of day (file clock) at which mean temperature peaks."""
    _, pd, _ = libs()
    s = pd.Series(temps.values, index=pd.DatetimeIndex(times))
    return int(s.groupby(s.index.hour).mean().idxmax())


def zone_from_peak(h):
    if 12 <= h <= 18:
        return "UTC-7"     # Phoenix: MST all year
    if h >= 19 or h <= 2:
        return "UTC"
    return None


def durango_timezones(d):
    """Settle each file's clock from temperature alone (SKILL.md, test A), before any PM value is used."""
    np, pd, _ = libs()
    sens = [pd.read_csv(os.path.join(d, f)) for f in DURANGO_FILES[:3]]
    ref = pd.read_csv(os.path.join(d, DURANGO_FILES[3]))
    st = pd.concat([pd.Series(pd.to_numeric(s["Temp"], errors="coerce").values,
                              index=pd.to_datetime(s["datetime"])) for s in sens])
    sh = peak_hour(st.index, st)
    rh = peak_hour(pd.to_datetime(ref["Date"]), pd.to_numeric(ref["TEMP"], errors="coerce"))
    sz, rz = zone_from_peak(sh), zone_from_peak(rh)
    info = {"sensor_temp_peak_hour": sh, "sensor_tz": sz, "reference_temp_peak_hour": rh, "reference_tz": rz}
    if not sz or not rz:
        raise Stop("INCOMPLETE: temperature peak outside both windows: " + json.dumps(info), EXIT_INCOMPLETE)
    s_utc = pd.Series(((st - 32) * 5 / 9).values, index=to_utc_index(pd.Series(st.index), sz))
    s_h = s_utc.groupby(s_utc.index.floor("H")).mean()
    r_utc = pd.Series(pd.to_numeric(ref["TEMP"], errors="coerce").values,
                      index=to_utc_index(pd.to_datetime(ref["Date"]), rz))
    r_utc = r_utc.groupby(level=0).mean()
    corr = {}
    for lag in range(-3, 4):
        corr[lag] = round(float(s_h.corr(r_utc.shift(lag, freq="H"))), 4)
    info["temp_r_by_lag_hours"] = corr
    # Temperature cannot resolve one hour (a sun-heated housing runs ahead of air temperature), so
    # the check only rejects offsets of two hours or more. The files are used as given, at lag 0.
    if abs(max(corr, key=corr.get)) > 1 or corr[0] < 0.95:
        raise Stop("INCOMPLETE: temperature lag check failed: " + json.dumps(info), EXIT_INCOMPLETE)
    return info


class Args:
    pass


def durango_args(d, tz):
    a = Args()
    a.time_col, a.value_col, a.rh_col, a.temp_col, a.temp_unit = "datetime", "PM25a_ATM", "RH", "Temp", "F"
    a.sensor_tz = tz["sensor_tz"]
    a.ref_time_col, a.ref_value_col, a.ref_rh_col, a.ref_temp_col = "Date", "PM25", "RELHUM", "TEMP"
    a.ref_tz = tz["reference_tz"]
    a.ref_method = "Teledyne T640X"
    a.ref_site = a.ref_poc = a.ref_method_match = None
    return a


def run_durango(d, tz, ref_path=None, ref_args=None, verbose=False):
    a = durango_args(d, tz)
    full, infos = [], []
    for f in DURANGO_FILES[:3]:
        df, info = read_sensor(os.path.join(d, f), "PM25", a)
        full.append(df)
        infos.append(info)
    serials = {"1": "PA01", "2": "PA03", "3": "PA05"}
    if ref_args:
        for k, v in ref_args.items():
            setattr(a, k, v)
    ref_h, ref_info = read_reference(ref_path or os.path.join(d, DURANGO_FILES[3]), "PM25", a)
    ev = evaluate(full, serials, ref_h, "PM25", name="PurpleAir", verbose=verbose)
    hum = humidity_split(ev)
    return summarize(ev, infos, ref_info, hum), ev


def cmd_validate(a):
    d = durango_files(a.max_mb)
    tz = durango_timezones(d)
    print("time zones (from temperature only): " + json.dumps(tz))
    if a.test == "durango":
        s, _ = run_durango(d, tz, verbose=a.verbose)
        rows = compare_published(s)
        print(f"\n{'quantity':34s} {'skill':>10s} {'published':>10s}  match")
        for name, v, pub, nd, ok in rows:
            vs = "–" if v is None else (f"{v:.4f}" if nd is not None else str(v))
            print(f"{name:34s} {vs:>10s} {pub!s:>10s}  {'yes' if ok else 'NO'}")
        n_ok = sum(r[4] for r in rows)
        verdict = "PASS" if n_ok == len(rows) else "FAIL"
        print(f"\n(A) {verdict}: {n_ok} of {len(rows)} published values matched.")
        if verdict == "FAIL":
            print(BANNER + " audit now prints UNVALIDATED on this machine.")
        out = os.path.join(CACHE, "validation")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "durango.json"), "w") as f:
            json.dump({"verdict": verdict, "timezones": tz, "rows": rows, "summary": s}, f, indent=2, default=str)
        return 0 if verdict == "PASS" else EXIT_FAIL
    return validate_aqs(a, d, tz)


def bayou_root():
    r = os.environ.get("BAYOU_ROOT")
    if r:
        return r
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sib = os.path.join(os.path.dirname(here), "bayou")
    if os.path.isdir(os.path.join(sib, "skills")):
        return sib
    cache = os.path.join(os.path.dirname(os.path.dirname(here)), "bayou")
    if os.path.isdir(cache):
        vs = sorted(os.listdir(cache), key=lambda s: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)])
        if vs:
            return os.path.join(cache, vs[-1])
    return None


def validate_aqs(a, d, tz):
    np, pd, _ = libs()
    root = bayou_root()
    if not root:
        raise Stop("bayou not found; set BAYOU_ROOT", EXIT_INCOMPLETE)
    aqs = os.path.join(root, "skills/public-air-monitors/aqs.py")
    out = os.path.join(CACHE, "durango", "aqs_88101_2019_04-013-9812.csv")
    if not os.path.exists(out):
        cmd = [sys.executable, "-I", aqs, "airdata", "--file", "hourly_88101", "--year", "2019", "--state", "AZ",
               "--county", "013", "--site", "9812", "--method-type", "FEM",
               "--from", "2019-04-30", "--to", "2019-06-01", "--out", out]
        if a.yes:
            cmd.append("--yes")
        r = subprocess.run(cmd, capture_output=True, text=True)
        sys.stderr.write(r.stderr)
        if r.returncode != 0:
            code = EXIT_GATE if r.returncode == 2 and "--yes" in r.stderr else EXIT_INCOMPLETE
            raise Stop(f"aqs.py exited {r.returncode}; (A2) not run", code)
    s, ev = run_durango(d, tz, ref_path=out, ref_args={"ref_site": "04-013-9812", "ref_method_match": "T640"},
                        verbose=a.verbose)
    county, _ = read_reference(os.path.join(d, DURANGO_FILES[3]), "PM25", durango_args(d, tz))
    both = pd.concat([ev["ref_h"]["PM25_Value"].rename("aqs"), county["PM25_Value"].rename("county")],
                     axis=1).dropna()
    agree = float(((both["aqs"] - both["county"]).abs() <= 0.1 + 1e-9).mean() * 100) if len(both) else 0.0
    c1 = agree >= 95.0
    pub = PUBLISHED["sensor"]
    c2 = all(abs(x[lab]["r2"] - pub[x["sensor"]][lab]["r2"][0]) <= 0.02 + 1e-9
             and abs(x[lab]["slope"] - pub[x["sensor"]][lab]["slope"][0]) <= 0.02 + 1e-9
             and abs(x[lab]["intercept"] - pub[x["sensor"]][lab]["intercept"][0]) <= 0.10 + 1e-9
             for x in s["sensors"] for lab in ("1h", "24h"))
    dm = s["deployment_metrics"]
    c3 = all(abs(dm[lab]["rmse"] - PUBLISHED["deployment"][lab]["rmse"][0]) <= 0.2 + 1e-9
             and abs(dm[lab]["nrmse"] - PUBLISHED["deployment"][lab]["nrmse"][0]) <= 3.0 + 1e-9
             for lab in ("1h", "24h"))
    print(f"hours in both: {len(both)}; within 0.1 µg/m³: {agree:.1f}% -> {'met' if c1 else 'missed'}")
    for x in s["sensors"]:
        for lab in ("1h", "24h"):
            m = x[lab]
            print(f"{x['sensor']} {lab}: R² {m['r2']:.4f} slope {m['slope']:.4f} intercept {m['intercept']:.4f}")
    print(f"metrics within tolerance -> {'met' if c2 else 'missed'}")
    for lab in ("1h", "24h"):
        print(f"deployment {lab}: RMSE {dm[lab]['rmse']} NRMSE {dm[lab]['nrmse']}")
    print(f"RMSE/NRMSE within tolerance -> {'met' if c3 else 'missed'}")
    verdict = "PASS" if (c1 and c2 and c3) else "FAIL"
    print(f"\n(A2) {verdict}")
    if verdict == "FAIL":
        print("UNVALIDATED: the bayou reference-schema reader did not reproduce the case study; "
              "audits read through it are not findings.")
    return 0 if verdict == "PASS" else EXIT_FAIL


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    au = sub.add_parser("audit")
    au.add_argument("--sensor", action="append", help="sensor CSV; repeat for each collocated unit")
    au.add_argument("--name", action="append", help="label per --sensor (default: file name)")
    au.add_argument("--reference", required=True, help="bayou reference-schema CSV (aqs.py) or a plain CSV")
    au.add_argument("--param", default="PM25", choices=sorted(AQS_CODE))
    au.add_argument("--time-col")
    au.add_argument("--value-col")
    au.add_argument("--rh-col")
    au.add_argument("--temp-col")
    au.add_argument("--temp-unit", choices=["C", "F"], default="C")
    au.add_argument("--sensor-tz", default="UTC", help="UTC (default), UTC-6, or an IANA name; ignored for Unix times")
    au.add_argument("--ref-site", help="bayou schema: site_id, e.g. 22-033-0009")
    au.add_argument("--ref-poc", help="bayou schema: POC")
    au.add_argument("--ref-method-match", help="bayou schema: keep rows whose method_name contains this")
    au.add_argument("--ref-time-col")
    au.add_argument("--ref-value-col")
    au.add_argument("--ref-rh-col")
    au.add_argument("--ref-temp-col")
    au.add_argument("--ref-tz", default="UTC")
    au.add_argument("--ref-method", help="plain CSV: the FRM/FEM make and model")
    au.add_argument("--correction", choices=["purpleair-us"],
                    help="exploratory: EPA's US-wide PurpleAir correction (sensortoolkit purpleair_us_corr), "
                         "fit on pm2.5_cf_1: use --value-col pm2.5_cf_1")
    au.add_argument("--rh-threshold", type=float, default=75.0)
    au.add_argument("--out", help="directory for audit.md and audit.json")
    au.add_argument("--verbose", action="store_true")
    va = sub.add_parser("validate")
    va.add_argument("test", choices=["durango", "aqs"])
    va.add_argument("--max-mb", type=float, default=GATE_MB)
    va.add_argument("--yes", action="store_true", help="aqs: let aqs.py download the 2019 hourly 88101 zip")
    va.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    try:
        return {"health": cmd_health, "audit": cmd_audit, "validate": cmd_validate}[a.cmd](a)
    except Stop as e:
        print(str(e), file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
