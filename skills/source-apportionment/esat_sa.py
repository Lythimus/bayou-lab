#!/usr/bin/env python3
"""Receptor-model source apportionment of speciated monitor data with EPA ESAT.

  health                                  versions and the validation state
  prepare --rows F [--rows F ...] --out DIR [selection and uncertainty options]
      bayou reference-schema rows -> con.csv, unc.csv, species.csv, prepare.json (PMF5 rules)
  run --data DIR --factors K | K1-K2 --out DIR [--strong/--weak/--bad S,...] [--models 20]
      [--bootstrap N] [--total NAME]
      a K range writes the Q/Qexp scan only; a single K writes profiles, contributions, fit
  validate batonrouge | aqs | synthetic   tests (A), (A2) and (S) of SKILL.md

Run under: uv run -q --no-project --python 3.12 --with esat==2025.0.1 python -I esat_sa.py ...
Exit: 0 ok, 1 test failed, 2 usage, 3 no data, 4 gate refused, 5 source down or INCOMPLETE.
"""
import argparse
import contextlib
import hashlib
import io
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
import urllib.request

VALIDATED_A = True    # ESAT reproduces the PMF5 Baton Rouge example (test A, PASS 2026-12-09)
VALIDATED_A2 = False  # prepare rebuilt the example's matrices from AQS rows (test A2, FAIL 2026-12-09)

EXIT_FAIL, EXIT_USAGE, EXIT_NODATA, EXIT_GATE, EXIT_INCOMPLETE = 1, 2, 3, 4, 5
CACHE = os.path.expanduser("~/.cache/bayou-lab/source-apportionment")

ESAT_COMMIT = "82d25373bf90473b2d4bee10a48aad66bf443a13"
BR_FILES = {
    "Dataset-BatonRouge-con.csv": "367020085b9c26f0965bf9d6915bdd356126644b7c04081d8cd28be37dea70b5",
    "Dataset-BatonRouge-unc.csv": "8e907b3eb84f3c22f47e047904fa8768327ee32660af01ffe589afeb6fa02c1d",
}
RAW = "https://raw.githubusercontent.com/quanted/esat/%s/data/%s"

# EPA PMF 5.0 User Guide (EPA/600/R-14/108), Table 7: S/N per species, as printed.
BR_SN = {
    "124-Trimethylbenzene": 5.46, "224-Trimethylpentane": 5.67, "234-Trimethylpentane": 5.55,
    "23-Dimethylbutane": 5.51, "23-Dimethylpentane": 5.48, "2-Methylheptane": 5.08,
    "3-Methylhexane": 5.65, "3-Methylpentane": 5.62, "Acetylene": 5.67, "Benzene": 5.67,
    "Cis-2-Butene": 3.28, "Cis-2-Pentene": 5.10, "Ethane": 5.67, "Ethylbenzene": 5.67,
    "Ethylene": 5.67, "Isobutane": 5.67, "Isopentane": 5.67, "Isoprene": 5.56,
    "Isopropylbenzene": 2.32, "M_P Xylene": 5.67, "M-Diethylbenzene": 2.66, "M-Ethyltoluene": 5.53,
    "N-Butane": 5.67, "N-Decane": 5.20, "N-Heptane": 5.67, "N-Hexane": 5.62, "N-Nonane": 5.43,
    "N-Octane": 5.58, "N-Pentane": 5.67, "N-Propylbenzene": 3.76, "N-Undecane": 5.03,
    "O-Ethyltoluene": 5.00, "O-Xylene": 5.67, "Propane": 5.67, "Propylene": 5.67, "Styrene": 4.95,
    "Toluene": 5.67, "Trans-2-Butene": 3.16, "Trans-2-Pentene": 5.43, "Unidentified": 1.00,
    "TNMOC": 0.75,
}
# Table 8, after the re-run: the categories behind Figures 74 and 78. Everything else is Bad.
BR_STRONG = ["224-Trimethylpentane", "Acetylene", "Benzene", "Ethylbenzene", "N-Butane", "N-Heptane",
             "O-Xylene", "Propane", "Toluene"]
BR_WEAK = ["2-Methylheptane", "Ethylene", "Isobutane", "Isopentane", "N-Decane", "N-Hexane", "N-Nonane",
           "N-Octane", "N-Pentane", "O-Ethyltoluene", "Propylene", "TNMOC"]
# Figure 78 legend and section 8.3.6, with the tolerances declared in SKILL.md.
BR_TARGETS = [
    ("TNMOC share, refinery", "Refinery", "TNMOC", 27.0, 7.0),
    ("TNMOC share, evaporative gasoline", "Evaporative gasoline", "TNMOC", 32.7, 7.0),
    ("TNMOC share, gasoline exhaust", "Gasoline exhaust", "TNMOC", 35.3, 7.0),
    ("TNMOC share, diesel exhaust", "Diesel exhaust", "TNMOC", 5.0, 4.0),
    ("acetylene share, gasoline exhaust", "Gasoline exhaust", "Acetylene", 84.0, 10.0),
    ("acetylene share, refinery", "Refinery", "Acetylene", 14.0, 10.0),
]
BR_NAMING = [("Diesel exhaust", "N-Decane"), ("Gasoline exhaust", "O-Xylene"),
             ("Evaporative gasoline", "Isopentane")]

BANNER = ("UNVALIDATED: ESAT has not reproduced EPA's published PMF5 example with these settings "
          "(SKILL.md, Validation status, test A). These factors are not findings.")
BUILDER_NOTE = ("The matrices were built from bayou's schema by `prepare`, whose rebuild of the PMF5 example "
                "from AQS (test A2) has not passed. Treat the result as UNVALIDATED.")
GUARD = ("Factors are statistical groupings of co-varying species. A factor named here resembles a source "
         "type by its leading species only; no wind-direction or tracer analysis has been done, and no factor "
         "is a particular facility. Under La. R.S. 30:2383.10 monitoring data cannot by itself show that a "
         "stationary source is in violation; this is a lead for further work, not evidence.")

EXPERIMENTAL = ("EXPERIMENTAL (exploratory): a sampler x period factorization of one compound across a fenceline "
                "network. No published method or test stands behind it (SKILL.md, Sampler layout). Its factors are "
                "spatial patterns, sets of samplers that rise and fall together; they are not sources and not findings.")

SCHEMA_NEEDED = ["source", "site_id", "poc", "site_name", "parameter_code", "parameter", "method_type",
                 "sample_start_local", "duration", "statistic", "value", "unit", "mdl", "qualifier"]


class Stop(Exception):
    def __init__(self, msg, code):
        super().__init__(msg)
        self.code = code


def libs():
    import numpy as np
    import pandas as pd
    return np, pd


@contextlib.contextmanager
def quiet(verbose=False):
    """ESAT logs every model and step through the root logger; keep it off the result stream."""
    if verbose:
        yield
        return
    root = logging.getLogger()
    old = root.level
    root.setLevel(logging.ERROR)
    for name in ("esat", "esat_eval"):
        logging.getLogger(name).setLevel(logging.ERROR)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            yield
    finally:
        root.setLevel(old)


def silence_loggers():
    # ESAT modules call logging.basicConfig at import; quiet them once imported.
    for name in list(logging.root.manager.loggerDict):
        if name.startswith("esat"):
            logging.getLogger(name).setLevel(logging.ERROR)
    logging.getLogger().setLevel(logging.ERROR)


def stub_idlelib():
    """esat 2025.0.1's model/sa.py imports idlelib.textview.ViewWindow and never uses it. That import needs
    Tk, which Homebrew and many server Pythons lack, so stand in an empty module when Tk is missing."""
    try:
        import idlelib.textview  # noqa: F401
    except ImportError:
        import types
        m = types.ModuleType("idlelib.textview")
        m.ViewWindow = None
        sys.modules["idlelib.textview"] = m


# At import, not only in esat_mods: BatchSA's worker processes are spawned, re-import this module, and
# unpickle SA objects, which imports esat.model.sa again.
stub_idlelib()


def esat_mods():
    with quiet():
        from esat.data.datahandler import DataHandler
        from esat.model.batch_sa import BatchSA
        from esat.error.bootstrap import Bootstrap
    silence_loggers()
    return DataHandler, BatchSA, Bootstrap


def tier_state(builder_checked, layout="species"):
    """(validated, notes) for a run, from the constants and this machine's last validate results."""
    notes = [EXPERIMENTAL] if layout == "sampler" else []
    a = VALIDATED_A
    last = read_json(os.path.join(CACHE, "validation", "batonrouge.json"))
    if last and last.get("verdict") == "FAIL":
        a = False
    if a is not True:
        notes.append(BANNER)
    if builder_checked is False and VALIDATED_A2 is not True:
        notes.append(BUILDER_NOTE)
    ok = a is True and (builder_checked is not False or VALIDATED_A2 is True) and layout != "sampler"
    return ok, notes


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def split_list(s):
    return [x.strip() for x in (s or "").split(",") if x.strip()]


# ---------------------------------------------------------------- prepare

def read_rows(paths):
    np, pd = libs()
    frames = []
    for p in paths:
        try:
            df = pd.read_csv(p, dtype=str, keep_default_na=False)
        except (OSError, ValueError) as e:
            raise Stop(f"{p}: {e}", EXIT_USAGE)
        missing = [c for c in SCHEMA_NEEDED if c not in df.columns]
        if missing:
            raise Stop(f"{p}: not bayou reference-schema rows (missing {', '.join(missing)}); "
                       "write them with bayou:public-air-monitors aqs.py", EXIT_USAGE)
        df["_file"] = p
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        raise Stop("no rows in the input files", EXIT_NODATA)
    return df


def select_rows(df, a):
    """Narrow the rows to one site, one duration and one POC per parameter, or stop and list the choices."""
    np, pd = libs()
    notes = []
    if a.params:
        df = df[df["parameter_code"].isin(split_list(a.params))]
    if a.date_from:
        df = df[df["sample_start_local"].str[:10] >= a.date_from]
    if a.date_to:
        df = df[df["sample_start_local"].str[:10] <= a.date_to]
    stats = sorted(df["statistic"].unique())
    if "daily_mean" in stats and not a.allow_daily:
        raise Stop("the rows include AirData daily means (statistic daily_mean). They carry no MDL, so PMF5's "
                   "below-detection rule cannot be applied. Use sample rows (hourly files or aqs.py datamart), "
                   "or pass --allow-daily to use them with the error fraction only", EXIT_USAGE)
    sites = df.groupby("site_id").size()
    if a.site:
        df = df[df["site_id"] == a.site]
    elif len(sites) > 1:
        raise Stop("rows from more than one site; one matrix is one receptor. Choose with --site:\n  "
                   + "\n  ".join(f"{s}: {n} rows" for s, n in sites.items()), EXIT_USAGE)
    durs = df.groupby("duration").size()
    if a.duration:
        df = df[df["duration"] == a.duration]
    elif len(durs) > 1:
        raise Stop("rows with more than one sample duration; a 1-hour and a 24-hour sample cannot share a "
                   "matrix. Choose with --duration:\n  " + "\n  ".join(f"{d!r}: {n} rows" for d, n in durs.items()),
                   EXIT_USAGE)
    if df.empty:
        raise Stop("no rows left after the selection", EXIT_NODATA)
    chosen = {}
    for pair in split_list(a.poc):
        code, _, poc = pair.partition(":")
        chosen[code] = poc
    pocs = df.groupby("parameter_code")["poc"].unique()
    multi = {c: sorted(p) for c, p in pocs.items() if len(p) > 1 and c not in chosen}
    if multi:
        raise Stop("more than one POC (instrument) for some parameters; name one per parameter with "
                   "--poc CODE:POC,...\n  " + "\n  ".join(f"{c}: POCs {', '.join(p)}" for c, p in multi.items()),
                   EXIT_USAGE)
    for code, poc in chosen.items():
        df = df[(df["parameter_code"] != code) | (df["poc"] == poc)]
    units = df.groupby("parameter_code")["unit"].unique()
    mixed = {c: list(u) for c, u in units.items() if len(u) > 1}
    if mixed:
        raise Stop("a parameter is reported in more than one unit; nothing is converted:\n  "
                   + "\n  ".join(f"{c}: {', '.join(u)}" for c, u in mixed.items()), EXIT_USAGE)
    dup = df.duplicated(["sample_start_local", "parameter_code"], keep=False)
    if dup.any():
        ex = df[dup].sort_values(["parameter_code", "sample_start_local"]).head(6)
        raise Stop("more than one row per sample time and parameter after the selection, e.g.\n  "
                   + "\n  ".join(f"{r.parameter_code} {r.sample_start_local} poc {r.poc}" for r in ex.itertuples()),
                   EXIT_USAGE)
    return df, notes


def select_sampler_rows(df, a):
    """EXPERIMENTAL layout: one compound at many samplers of one network; columns become samplers.

    Two-week Method 325 periods vary in length and a refinery may resubmit a quarter, so: periods outside
    --min-days..--max-days are dropped and listed; repeated sampler-period rows with one value keep the
    highest report ID (as fenceline.js keeps rows), and differing values stop the run.
    """
    np, pd = libs()
    notes = []
    if a.params:
        df = df[df["parameter_code"].isin(split_list(a.params))]
    if a.date_from:
        df = df[df["sample_start_local"].str[:10] >= a.date_from]
    if a.date_to:
        df = df[df["sample_start_local"].str[:10] <= a.date_to]
    params = df.groupby("parameter_code")["parameter"].first()
    if len(params) != 1:
        raise Stop("--by sampler takes one compound; the rows hold " + ", ".join(f"{c} {n}" for c, n in params.items())
                   + ". Choose with --params", EXIT_USAGE)
    sites = df.groupby(["site_id", "site_name"]).size()
    if a.site:
        df = df[df["site_id"].isin(split_list(a.site))]
    elif df["site_id"].nunique() > 1:
        raise Stop("rows under more than one site ID. A facility can appear under several FRS IDs; if these are "
                   "one network, name them all with --site ID,ID:\n  "
                   + "\n  ".join(f"{s} {n}: {c} rows" for (s, n), c in sites.items()), EXIT_USAGE)
    days = pd.to_numeric(df["duration"].str.extract(r"(\d+)\s*DAY", expand=False), errors="coerce")
    keep = days.between(a.min_days, a.max_days)
    if (~keep).any():
        gone = df[~keep].groupby("duration").size()
        notes.append("Periods outside %d-%d days left out: %s." % (a.min_days, a.max_days,
                     ", ".join(f"{d} ({n} rows)" for d, n in gone.items())))
    df = df[keep]
    nocoord = sorted(df[df["validity"].str.contains("no_coordinates")]["monitor_id"].unique())
    if nocoord and not a.keep_uncoordinated:
        df = df[~df["monitor_id"].isin(nocoord)]
        notes.append("Samplers without coordinates left out (often field duplicates, which would form a factor "
                     "of their own): " + ", ".join(nocoord) + ". --keep-uncoordinated keeps them.")
    if a.exclude:
        df = df[~df["monitor_id"].isin(split_list(a.exclude))]
    units = df["unit"].unique()
    if len(units) > 1:
        raise Stop("more than one unit: " + ", ".join(units), EXIT_USAGE)
    df = df.assign(_rid=pd.to_numeric(df["report_id"], errors="coerce").fillna(-1))
    grp = df.groupby(["monitor_id", "sample_start_local"])
    differ = grp["value"].nunique() > 1
    if differ.any():
        ex = differ[differ].index[:6]
        raise Stop("a sampler and period carry different values in different rows, e.g. "
                   + "; ".join(f"{m} {t}" for m, t in ex), EXIT_USAGE)
    n0 = len(df)
    df = df.sort_values("_rid").drop_duplicates(["monitor_id", "sample_start_local"], keep="last")
    if len(df) < n0:
        notes.append(f"{n0 - len(df)} repeated sampler-period rows (resubmissions, same value) kept once, "
                     "from the highest report ID.")
    if df.empty:
        raise Stop("no rows left after the selection", EXIT_NODATA)
    info = {}
    for m, g in df.groupby("monitor_id"):
        info[m] = {"latitude": g["latitude"].iloc[0], "longitude": g["longitude"].iloc[0],
                   "flagged_outlier": int(g["validity"].str.contains("outlier").sum())}
    flagged = sum(v["flagged_outlier"] for v in info.values())
    if flagged:
        notes.append(f"{flagged} values the facility flagged as outliers are kept as reported.")
    df = df.assign(_col=df["monitor_id"])
    return df.drop(columns=["_rid"]), notes, info


def sn_pmf5_program(C, U):
    """S/N as PMF5's program computed it: mean |x - s| / s. The guide's Eq. 5-3, which ESAT follows, gives a
    value below its uncertainty 0 instead; this form reproduces all 41 S/N values in the guide's Table 7."""
    return ((C - U).abs() / U).mean()


def species_names(df):
    """Column name per parameter code: the published name, with the code when two codes share a name."""
    names = df.groupby("parameter_code")["parameter"].first()
    counts = names.value_counts()
    return {c: (n if counts[n] == 1 else f"{n} ({c})") for c, n in names.items()}


def build_matrices(df, unc_eq, ef, total=None, ef_by_code=None):
    """PMF5 concentration and uncertainty matrices from schema rows.

    At or below the MDL: concentration MDL/2, uncertainty 5/6 MDL (Polissar et al. 1998; PMF5 Eq. 5-1).
    Above: uncertainty sqrt((EF*c)^2 + (0.5*MDL)^2) (PMF5 Eq. 5-2), or EF*c (`fraction`, the Baton Rouge
    example's rule). Missing: the species median, uncertainty 4x the median (PMF5's missing-value rule).
    A total variable (e.g. TNMOC) gets uncertainty 4x its concentration, as in the PMF5 example files, so
    that the factors explain it rather than being fitted to it.
    `ef_by_code` maps AQS parameter codes to their own error fraction; other species take `ef`. Published
    studies often give carbon fractions a larger one than elements and ions.
    """
    np, pd = libs()
    if "_col" in df.columns:
        key = df["_col"]
    else:
        key = df["parameter_code"].map(species_names(df))
    d = df.assign(species=key,
                  v=pd.to_numeric(df["value"], errors="coerce"),
                  m=pd.to_numeric(df["mdl"], errors="coerce"))
    V = d.pivot(index="sample_start_local", columns="species", values="v").sort_index()
    M = d.pivot(index="sample_start_local", columns="species", values="m").reindex(V.index)
    V = V[sorted(V.columns)]
    M = M[V.columns]
    efs = pd.Series(float(ef), index=V.columns)
    if ef_by_code:
        if "_col" in df.columns:
            raise Stop("--ef-code applies to species columns, not --by sampler", EXIT_USAGE)
        names = species_names(df)
        unknown = sorted(set(ef_by_code) - set(names))
        if unknown:
            raise Stop("--ef-code: no rows for parameter code(s) " + ", ".join(unknown), EXIT_USAGE)
        for code, f in ef_by_code.items():
            efs[names[code]] = f
    counts = {}
    has_mdl = M.notna() & (M > 0)
    present = V.notna()
    below = present & has_mdl & (V <= M)
    nonpos_no_mdl = present & ~has_mdl & (V <= 0)
    C = V.copy()
    U = pd.DataFrame(np.nan, index=V.index, columns=V.columns)
    C[below] = M[below] / 2.0
    U[below] = M[below] * 5.0 / 6.0
    above = present & ~below & ~nonpos_no_mdl
    if unc_eq == "pmf5":
        mdl_term = (0.5 * M.where(has_mdl, 0.0)) ** 2
        U[above] = np.sqrt((V[above] * efs) ** 2 + mdl_term[above])
    else:
        U[above] = V[above] * efs
    C[nonpos_no_mdl] = np.nan
    missing = C.isna()
    all_missing = [s for s in C.columns if missing[s].all()]
    C = C.drop(columns=all_missing)
    U = U.drop(columns=all_missing)
    missing = missing.drop(columns=all_missing)
    empty_rows = missing.all(axis=1)
    C, U, missing = C[~empty_rows], U[~empty_rows], missing[~empty_rows]
    med = C.median()
    for s in C.columns:
        C.loc[missing[s], s] = med[s]
        U.loc[missing[s], s] = 4.0 * med[s]
    if total is not None and total in C.columns:
        U[total] = 4.0 * C[total]
    for s in C.columns:
        n = len(C)
        counts[s] = {"samples": n, "missing_pct": round(100.0 * missing[s].sum() / n, 1),
                     "below_mdl_pct": round(100.0 * below[s].reindex(C.index).sum() / n, 1),
                     "mdl_unknown_pct": round(100.0 * (~has_mdl[s].reindex(C.index) &
                                                       present[s].reindex(C.index)).sum() / n, 1),
                     "nonpositive_no_mdl": int(nonpos_no_mdl[s].reindex(C.index).sum())}
    return C, U, counts, all_missing, int(empty_rows.sum())


def cmd_prepare(a):
    np, pd = libs()
    DataHandler, _, _ = esat_mods()
    if not 0 < a.ef < 1:
        raise Stop("--ef is a fraction (0.15 means 15%)", EXIT_USAGE)
    df = read_rows(a.rows)
    sampler = a.by == "sampler"
    if sampler:
        if a.ef_given is None:
            raise Stop("--by sampler needs --ef: Method 325 results carry no per-sample uncertainty, so the error "
                       "fraction is your stated assumption (try 0.15 and 0.30 and compare)", EXIT_USAGE)
        if a.total:
            raise Stop("--total does not apply to --by sampler", EXIT_USAGE)
        df, notes, sampler_info = select_sampler_rows(df, a)
    else:
        df, notes = select_rows(df, a)
    if a.total and a.total not in set(species_names(df).values()):
        raise Stop(f"--total: no species {a.total!r} in the rows", EXIT_USAGE)
    C, U, counts, dropped, empty = build_matrices(df, a.unc, a.ef, a.total, a.ef_by_code)
    if C.shape[0] < 2 * C.shape[1] or C.shape[0] < 30:
        notes.append(f"Only {C.shape[0]} samples for {C.shape[1]} species. PMF needs many more samples than "
                     "species; factors from a matrix this small are unstable.")
    C.index.name = U.index.name = "Date"
    with quiet():
        dh = DataHandler.load_dataframe(C, U)
    sn = dh.metrics["S/N"]
    sn_prog = sn_pmf5_program(C, U)
    names = species_names(df)
    code_of = {v: k for k, v in names.items()}
    unit_of = df.groupby("parameter_code")["unit"].first()
    if sampler:
        only = df["parameter_code"].iloc[0]
        code_of = {s: only for s in C.columns}
    total = a.total
    rows = []
    for s in C.columns:
        c = counts[s]
        cat, why = "strong", ""
        if sn[s] < 0.5:
            cat, why = "bad", "S/N < 0.5 (PMF5 guide)"
        elif sn[s] < 1.0:
            cat, why = "weak", "0.5 <= S/N < 1 (PMF5 guide)"
        if c["missing_pct"] > 50:
            cat, why = "bad", "over half the samples missing, so mostly the median (this skill's rule)"
        if total and s == total:
            cat, why = "weak", "total variable (PMF5 sets it Weak; uncertainty 4x concentration)"
        extra = sampler_info.get(s, {}) if sampler else {}
        rows.append({"species": s, "parameter_code": code_of.get(s, ""), "unit": unit_of.get(code_of.get(s), ""),
                     **extra,
                     "sn": round(float(sn[s]), 3), "sn_pmf5_program": round(float(sn_prog[s]), 3), **c,
                     "suggested": cat, "why": why})
    os.makedirs(a.out, exist_ok=True)
    C.to_csv(os.path.join(a.out, "con.csv"))
    U.to_csv(os.path.join(a.out, "unc.csv"))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "species.csv"), index=False)
    meta = {
        "builder": "prepare", "builder_checked": VALIDATED_A2 is True, "layout": a.by,
        "parameter": sorted(df["parameter"].unique()) if sampler else None,
        "inputs": a.rows, "site_id": sorted(df["site_id"].unique()), "site_name": sorted(df["site_name"].unique()),
        "duration": sorted(df["duration"].unique()), "sources": sorted(df["source"].unique()),
        "first": C.index[0], "last": C.index[-1], "samples": int(C.shape[0]), "species": int(C.shape[1]),
        "units": sorted(set(unit_of.values)), "uncertainty": a.unc, "error_fraction": a.ef,
        "error_fraction_by_code": a.ef_by_code or None, "total": total,
        "dropped_all_missing": dropped, "dropped_empty_samples": empty, "notes": notes,
        "rules": "below MDL: MDL/2, unc 5/6 MDL; missing: median, unc 4x median; "
                 + ("above MDL: sqrt((EF*c)^2+(MDL/2)^2)" if a.unc == "pmf5" else "above MDL: EF*c"),
    }
    with open(os.path.join(a.out, "prepare.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    if sampler:
        print("NOTE: " + EXPERIMENTAL)
    print(f"{C.shape[0]} samples x {C.shape[1]} {'samplers' if sampler else 'species'} "
          f"({meta['first']} to {meta['last']}), "
          f"site {', '.join(meta['site_id'])}, duration {', '.join(meta['duration'])} -> {a.out}")
    if dropped:
        print("dropped (no values): " + ", ".join(dropped))
    sugg = pd.DataFrame(rows)
    for cat in ("weak", "bad"):
        lst = sugg[sugg["suggested"] == cat]["species"].tolist()
        if lst:
            print(f"suggested {cat}: " + ", ".join(lst))
    if len(meta["units"]) > 1:
        print("units differ between species: " + ", ".join(meta["units"]) + " (shares of a total need one unit)")
    for n in notes:
        print("NOTE: " + n)
    if not meta["builder_checked"]:
        print("NOTE: " + BUILDER_NOTE)
    return 0


# ---------------------------------------------------------------- run

def load_data(d):
    np, pd = libs()
    try:
        C = pd.read_csv(os.path.join(d, "con.csv"), index_col=0)
        U = pd.read_csv(os.path.join(d, "unc.csv"), index_col=0)
    except OSError as e:
        raise Stop(f"{d}: needs con.csv and unc.csv ({e})", EXIT_USAGE)
    if list(C.columns) != list(U.columns) or C.shape != U.shape:
        raise Stop(f"{d}: con.csv and unc.csv differ in shape or columns", EXIT_USAGE)
    if C.isna().any().any() or U.isna().any().any():
        raise Stop(f"{d}: blank cells; build the matrices with `prepare` (it fills missing values by PMF5's rule)",
                   EXIT_USAGE)
    if (U <= 0).any().any():
        raise Stop(f"{d}: uncertainties must be positive", EXIT_USAGE)
    meta = read_json(os.path.join(d, "prepare.json")) or {}
    species = None
    p = os.path.join(d, "species.csv")
    if os.path.exists(p):
        species = pd.read_csv(p)
    return C, U, meta, species


def categories(C, species, a):
    cat = {s: "strong" for s in C.columns}
    if species is not None and not a.ignore_suggested:
        for r in species.itertuples():
            if r.species in cat:
                cat[r.species] = r.suggested
    for name, lst in (("strong", a.strong), ("weak", a.weak), ("bad", a.bad)):
        for s in split_list(lst):
            if s not in cat:
                raise Stop(f"--{name}: no species {s!r}; species are: " + ", ".join(C.columns), EXIT_USAGE)
            cat[s] = name
    if a.total:
        if a.total not in cat:
            raise Stop(f"--total: no species {a.total!r}", EXIT_USAGE)
        if cat[a.total] == "strong":
            cat[a.total] = "weak"
    return cat


def fit_batch(C, U, cat, k, a, models=None):
    np, pd = libs()
    DataHandler, BatchSA, _ = esat_mods()
    with quiet(a.verbose):
        dh = DataHandler.load_dataframe(C, U)
        for s, c in cat.items():
            dh.set_category(s, c)
        V, Uw = dh.get_data()
        batch = BatchSA(V=V, U=Uw, factors=k, models=models or a.models, method=a.method, seed=a.seed,
                        max_iter=a.max_iter, converge_delta=0.1, converge_n=100, best_robust=True,
                        parallel=True, verbose=False)
        batch.train()
    return dh, batch


def q_expected(n, cat, k):
    """PMF5: (non-weak data values) - (elements of G and F)."""
    m_model = sum(1 for c in cat.values() if c != "bad")
    m_strong = sum(1 for c in cat.values() if c == "strong")
    return n * m_strong - k * (n + m_model)


def species_shares(H, W):
    """PMF5 '% of species': each factor's share of each species' modeled total."""
    np, _ = libs()
    tot = H * W.sum(axis=0)[:, None]
    s = tot.sum(axis=0)
    s[s == 0] = np.nan
    return 100.0 * tot / s


def solution(dh, batch):
    np, pd = libs()
    i = batch.best_model
    m = batch.results[i]
    feats = list(dh.features)
    H, W = np.asarray(m.H), np.asarray(m.W)
    shares = species_shares(H, W)
    fac = [f"Factor {j + 1}" for j in range(H.shape[0])]
    prof = pd.DataFrame(H.T, index=feats, columns=fac)
    pct = pd.DataFrame(shares.T, index=feats, columns=fac)
    contrib = pd.DataFrame(W, index=dh.input_data_df.index, columns=fac)
    V = dh.input_data_df.to_numpy(dtype=float)
    Ud = dh.uncertainty_data_df.to_numpy(dtype=float)
    WH = W @ H
    res = (V - WH) / Ud
    fit = []
    for j, s in enumerate(feats):
        r = np.corrcoef(V[:, j], WH[:, j])[0, 1] if np.std(V[:, j]) > 0 and np.std(WH[:, j]) > 0 else float("nan")
        fit.append({"species": s, "r2": round(float(r * r), 3) if r == r else None,
                    "scaled_resid_gt3_pct": round(100.0 * float((np.abs(res[:, j]) > 3).mean()), 1),
                    "obs_mean": float(V[:, j].mean()), "pred_mean": float(WH[:, j].mean())})
    qs = [r.Qrobust for r in batch.results if r is not None]
    qt = [r.Qtrue for r in batch.results if r is not None]
    conv = sum(1 for r in batch.results if r is not None and r.converged)
    return {"model": i, "H": H, "W": W, "profiles": prof, "pct": pct, "contrib": contrib, "fit": fit,
            "Qrobust": float(m.Qrobust), "Qtrue": float(m.Qtrue),
            "Qrobust_range": [float(min(qs)), float(np.median(qs)), float(max(qs))],
            "Qtrue_range": [float(min(qt)), float(np.median(qt)), float(max(qt))],
            "converged": conv, "models": len(qs)}


def leading(pct, factor, n=6, floor=25.0):
    col = pct[factor].dropna().sort_values(ascending=False)
    return [(s, round(float(v), 1)) for s, v in col.items() if v >= floor][:n] or \
           [(s, round(float(v), 1)) for s, v in col.head(3).items()]


def pmf5_mapping(bs, base_W):
    """PMF5's bootstrap mapping (User Guide section 5): each bootstrap factor goes to the base factor whose
    contributions, over the same resampled samples, correlate best with it, if r >= 0.6; otherwise unmapped.
    ESAT's own table correlates per-species factor totals and thresholds r^2, which a total variable such as
    TNMOC dominates, so it is reported separately."""
    np, pd = libs()
    k = base_W.shape[1]
    table = np.zeros((k, k + 1))
    for r in bs.bs_results.values():
        Wb = np.asarray(r["model"].W, dtype=float)
        Wr = base_W[np.asarray(r["index"])]
        for i in range(k):
            rs = []
            for j in range(k):
                if np.std(Wb[:, i]) > 0 and np.std(Wr[:, j]) > 0:
                    rs.append(np.corrcoef(Wb[:, i], Wr[:, j])[0, 1])
                else:
                    rs.append(-1.0)
            j = int(np.argmax(rs))
            table[i, j if rs[j] >= 0.6 else k] += 1
    cols = [f"Base Factor {j + 1}" for j in range(k)] + ["Unmapped"]
    df = pd.DataFrame(table, columns=cols)
    df.insert(0, "Boot Factors", [f"Boot Factor {i + 1}" for i in range(k)])
    return df


def run_bootstrap(dh, batch, n, seed):
    """(PMF5-style mapping, ESAT's own mapping table)."""
    np, _ = libs()
    _, _, Bootstrap = esat_mods()
    base = batch.results[batch.best_model]
    with quiet():
        bs = Bootstrap(sa=base, feature_labels=list(dh.features),
                       model_selected=batch.best_model, bootstrap_n=n, block_size=max(int(dh.optimal_block), 1),
                       threshold=0.6, parallel=True, seed=seed)
        bs.run()
    return pmf5_mapping(bs, np.asarray(base.W, dtype=float)), bs.mapping_df


def cmd_run(a):
    np, pd = libs()
    C, U, meta, species = load_data(a.data)
    cat = categories(C, species, a)
    builder_checked = meta.get("builder_checked") if meta.get("builder") == "prepare" else None
    layout = meta.get("layout") or "species"
    ok, notes = tier_state(builder_checked, layout)
    os.makedirs(a.out, exist_ok=True)
    kr = re.fullmatch(r"(\d+)(?:-(\d+))?", a.factors)
    if not kr:
        raise Stop("--factors is K or K1-K2", EXIT_USAGE)
    k1, k2 = int(kr.group(1)), int(kr.group(2) or kr.group(1))
    if k1 < 2 or k2 < k1 or k2 > 15:
        raise Stop("--factors must be 2-15", EXIT_USAGE)
    n = C.shape[0]
    if k1 != k2:
        rows = []
        for k in range(k1, k2 + 1):
            dh, batch = fit_batch(C, U, cat, k, a)
            s = solution(dh, batch)
            qe = q_expected(n, cat, k)
            rows.append({"factors": k, "Qrobust": round(s["Qrobust"], 1), "Qtrue": round(s["Qtrue"], 1),
                         "Qexp": qe, "Qrobust/Qexp": round(s["Qrobust"] / qe, 3) if qe > 0 else None,
                         "Qrobust_min_med_max": [round(x, 1) for x in s["Qrobust_range"]],
                         "converged": f"{s['converged']}/{s['models']}"})
            print(f"K={k}: Q(robust) {s['Qrobust']:.1f}, Qexp {qe}, Q/Qexp "
                  f"{rows[-1]['Qrobust/Qexp']}, models converged {rows[-1]['converged']}, "
                  f"Q(robust) range across models {s['Qrobust_range'][0]:.1f}-{s['Qrobust_range'][2]:.1f}")
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "kscan.csv"), index=False)
        print("Q/Qexp falls as factors are added; there is no automatic choice. Pick K where the drop levels off "
              "and the factors make physical sense, then run a single K.")
        for x in notes:
            print(x)
        return 0
    dh, batch = fit_batch(C, U, cat, k1, a)
    s = solution(dh, batch)
    qe = q_expected(n, cat, k1)
    bs, bs_esat = run_bootstrap(dh, batch, a.bootstrap, a.seed) if a.bootstrap else (None, None)
    s["profiles"].to_csv(os.path.join(a.out, "profiles.csv"))
    s["pct"].round(2).to_csv(os.path.join(a.out, "species_share_pct.csv"))
    s["contrib"].to_csv(os.path.join(a.out, "contributions.csv"))
    pd.DataFrame(s["fit"]).to_csv(os.path.join(a.out, "species_fit.csv"), index=False)
    if bs is not None:
        bs.to_csv(os.path.join(a.out, "bootstrap_mapping.csv"), index=False)
        bs_esat.to_csv(os.path.join(a.out, "bootstrap_mapping_esat.csv"), index=False)
    total_share = None
    if a.total and a.total in s["pct"].index:
        total_share = {f: round(float(v), 1) for f, v in s["pct"].loc[a.total].items()}
    result = {
        "validated": ok, "notes": notes, "guard": GUARD, "data": a.data, "prepare": meta,
        "layout": layout, "factors": k1, "models": a.models, "method": a.method, "seed": a.seed,
        "categories": cat, "samples": n, "Qrobust": s["Qrobust"], "Qtrue": s["Qtrue"], "Qexp": qe,
        "Qrobust_min_med_max": s["Qrobust_range"], "converged": f"{s['converged']}/{s['models']}",
        "best_model": s["model"] + 1,
        "leading_species": {f: leading(s["pct"], f) for f in s["pct"].columns},
        "total_variable": a.total, "total_share_pct": total_share,
        "poorly_fit": [f["species"] for f in s["fit"] if f["scaled_resid_gt3_pct"] > 10 or (f["r2"] or 0) < 0.5],
        "bootstrap": None if bs is None else bs.to_dict(orient="records"),
        "bootstrap_esat_table": None if bs_esat is None else bs_esat.to_dict(orient="records"),
    }
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)
    write_report(a.out, result, s)
    print(open(os.path.join(a.out, "report.md")).read())
    return 0


def write_report(out, r, s):
    L = []
    for n in r["notes"]:
        L += [f"**{n}**", ""]
    pm = r.get("prepare") or {}
    smp = r.get("layout") == "sampler"
    term = "samplers" if smp else "species"
    L += ["# ESAT source apportionment" + (" (EXPERIMENTAL sampler layout)" if smp else ""), ""]
    if pm:
        L += [f"- Receptor: {', '.join(pm.get('site_id', []))} {', '.join(pm.get('site_name', []))}; "
              f"duration {', '.join(pm.get('duration', []))}; {pm.get('first')} to {pm.get('last')}; "
              f"units {', '.join(pm.get('units', []))}.",
              f"- Matrices: {pm.get('rules')}; error fraction {pm.get('error_fraction')}."]
    used = sum(1 for c in r["categories"].values() if c != "bad")
    weak = [k for k, c in r["categories"].items() if c == "weak"]
    bad = [k for k, c in r["categories"].items() if c == "bad"]
    if smp:
        L += [f"- Compound: {', '.join(pm.get('parameter') or [])}; columns are samplers, rows are periods. "
              "Sampler coordinates are in the prepare directory's species.csv."]
    L += [f"- {r['samples']} samples, {used} {term} in the model ({len(weak)} weak, uncertainty ×3); "
          f"excluded: {', '.join(bad) or 'none'}.",
          f"- {r['factors']} factors, {r['models']} {r['method'].upper()} models, seed {r['seed']}; "
          f"model {r['best_model']} has the lowest Q(robust).",
          f"- Q(robust) {r['Qrobust']:.1f}, Q(true) {r['Qtrue']:.1f}, Qexp {r['Qexp']}; Q(robust) across models "
          f"{r['Qrobust_min_med_max'][0]:.1f} / {r['Qrobust_min_med_max'][1]:.1f} / "
          f"{r['Qrobust_min_med_max'][2]:.1f} (min / median / max); converged {r['converged']}.", ""]
    if r["Qexp"] > 0 and r["Qrobust"] / r["Qexp"] > 2:
        L += [f"Q(robust)/Qexp is {r['Qrobust'] / r['Qexp']:.1f}. Well above 1 means the uncertainties are too "
              "small for this data (raise the error fraction in `prepare`), or the data hold more sources than "
              "factors. Read the factors with that in mind.", ""]
    L += [f"## Factors (leading {term} by share of each one's modeled total)", ""]
    for f, lst in r["leading_species"].items():
        tot = f"; {r['total_share_pct'][f]}% of {r['total_variable']}" if r.get("total_share_pct") else ""
        L.append(f"- **{f}**{tot}: " + ", ".join(f"{sp} {v}%" for sp, v in lst))
    if smp:
        L += ["", "Each factor is a set of samplers that rise and fall together. Map its leading samplers and set its "
              "contribution series against wind for the same periods before reading anything into it; a factor "
              "on one side of the fenceline is a direction to look, not a source.", ""]
    else:
        L += ["", "Factors are unnamed. Name one only by comparing its profile (profiles.csv, "
              "species_share_pct.csv) with measured source profiles, and say that the name is a resemblance.", ""]
    high_q = r["Qexp"] > 0 and r["Qrobust"] / r["Qexp"] > 2
    if r["poorly_fit"] and high_q:
        L += [f"## Poorly fit {term}", "",
              f"{len(r['poorly_fit'])} {term} have R² below 0.5 or over 10% of scaled residuals beyond ±3. With "
              "Q/Qexp this high the likely cause is uncertainties set too small, not the columns: raise the error "
              "fraction before changing categories. The list is in species_fit.csv.", ""]
    elif r["poorly_fit"]:
        L += [f"## Poorly fit {term}", "",
              "R² below 0.5 or more than 10% of scaled residuals beyond ±3: " + ", ".join(r["poorly_fit"])
              + ". Consider Weak or Bad, then re-run.", ""]
    if r["bootstrap"]:
        L += ["## Bootstrap mapping (PMF5's rule: contributions correlated, r ≥ 0.6)", ""]
        for row in r["bootstrap"]:
            L.append("- " + ", ".join(f"{k}: {v:g}" if isinstance(v, (int, float)) else f"{k}: {v}"
                                      for k, v in row.items()))
        L += ["", "A base factor mapped in fewer than 80% of runs is not stable enough to interpret.", ""]
    L += ["## Limits", "", r["guard"], "",
          "Files: profiles.csv (factor profiles, input units), species_share_pct.csv, contributions.csv "
          "(per sample), species_fit.csv, result.json."]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")


# ---------------------------------------------------------------- validate

def fetch_pinned():
    d = os.path.join(CACHE, "batonrouge", ESAT_COMMIT[:12])
    os.makedirs(d, exist_ok=True)
    paths = {}
    for name, sha in BR_FILES.items():
        p = os.path.join(d, name)
        if not os.path.exists(p):
            try:
                with urllib.request.urlopen(RAW % (ESAT_COMMIT, name), timeout=120) as r:
                    body = r.read()
            except OSError as e:
                raise Stop(f"could not fetch {name}: {e}", EXIT_INCOMPLETE)
            with open(p, "wb") as f:
                f.write(body)
        got = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if got != sha:
            os.remove(p)
            raise Stop(f"{name}: sha256 {got} is not the pinned {sha}", EXIT_INCOMPLETE)
        paths[name] = p
    return paths


def br_frames():
    np, pd = libs()
    p = fetch_pinned()
    C = pd.read_csv(p["Dataset-BatonRouge-con.csv"], index_col=0)
    U = pd.read_csv(p["Dataset-BatonRouge-unc.csv"], index_col=0)
    return C, U


def name_factors(pct):
    """SKILL.md (A) naming rule: tracer maxima, refinery the remainder; None if not one-to-one."""
    names = {}
    for label, tracer in BR_NAMING:
        f = pct.loc[tracer].idxmax()
        if f in names:
            return None, f"{label} and {names[f]} both pick {f} (by {tracer})"
        names[f] = label
    rest = [f for f in pct.columns if f not in names]
    if len(rest) != 1:
        return None, "naming left more or fewer than one factor"
    names[rest[0]] = "Refinery"
    return names, ""


def validate_batonrouge(a):
    np, pd = libs()
    DataHandler, _, _ = esat_mods()
    C, U = br_frames()
    with quiet():
        dh = DataHandler.load_dataframe(C, U)
    sn = dh.metrics["S/N"]
    sn_prog = sn_pmf5_program(C, U)
    gate = []
    for s, want in BR_SN.items():
        got = float(sn_prog[s])
        gate.append({"species": s, "table7": want, "pmf5_program": round(got, 4), "esat_eq_5_3": round(float(sn[s]), 4),
                     "match": round(got, 2) == want})
    out = os.path.join(CACHE, "validation")
    os.makedirs(out, exist_ok=True)
    nmiss = sum(1 for g in gate if not g["match"])
    n_esat = sum(1 for g in gate if round(g["esat_eq_5_3"], 2) == g["table7"])
    print(f"input gate (amended): mean(|x-s|/s) matches Table 7 for {len(gate) - nmiss} of {len(gate)} species "
          f"(ESAT's Eq. 5-3 S/N: {n_esat} of {len(gate)})")
    if nmiss:
        for g in gate:
            if not g["match"]:
                print(f"  {g['species']}: Table 7 {g['table7']}, mean(|x-s|/s) {g['pmf5_program']}")
        with open(os.path.join(out, "batonrouge.json"), "w") as f:
            json.dump({"verdict": "INCOMPLETE", "gate": gate}, f, indent=2)
        raise Stop("INCOMPLETE: the S/N gate failed, so the files or the S/N formula differ from the guide's",
                   EXIT_INCOMPLETE)
    cat = {s: "bad" for s in C.columns}
    cat.update({s: "strong" for s in BR_STRONG})
    cat.update({s: "weak" for s in BR_WEAK})
    a.seed, a.method, a.max_iter = 25, "ls-nmf", 20000
    models = 100 if a.diagnostic else 20
    dh, batch = fit_batch(C, U, cat, 4, a, models=models)
    s = solution(dh, batch)
    names, why = name_factors(s["pct"])
    checks = []
    if names:
        inv = {v: k for k, v in names.items()}
        for label, fac, sp, want, tol in BR_TARGETS:
            got = float(s["pct"].loc[sp, inv[fac]])
            checks.append({"value": label, "published": want, "esat": round(got, 2), "tolerance": tol,
                           "pass": abs(got - want) <= tol})
    verdict = "PASS" if names and all(c["pass"] for c in checks) else "FAIL"
    bs = bs_esat = None
    if a.bootstrap:
        m1, m2 = run_bootstrap(dh, batch, a.bootstrap, 25)
        bs, bs_esat = m1.to_dict(orient="records"), m2.to_dict(orient="records")
    res = {"verdict": verdict, "post_hoc_diagnostic": bool(a.diagnostic), "models": models,
           "naming": names, "naming_problem": why, "checks": checks, "gate": gate,
           "Qrobust": s["Qrobust"], "Qtrue": s["Qtrue"], "Qrobust_min_med_max": s["Qrobust_range"],
           "converged": f"{s['converged']}/{s['models']}", "best_model": s["model"] + 1,
           "leading_species": {(names or {}).get(f, f): leading(s["pct"], f) for f in s["pct"].columns},
           "shares_pct": {(names or {}).get(f, f): {sp: round(float(v), 1) for sp, v in s["pct"][f].items()}
                          for f in s["pct"].columns},
           "bootstrap": bs, "bootstrap_esat_table": bs_esat}
    name = "batonrouge_diagnostic.json" if a.diagnostic else "batonrouge.json"
    with open(os.path.join(out, name), "w") as f:
        json.dump(res, f, indent=2, default=str)
    print(f"{models} models, best model {res['best_model']}, Q(robust) {s['Qrobust']:.1f} "
          f"(range {s['Qrobust_range'][0]:.1f}-{s['Qrobust_range'][2]:.1f}), Q(true) {s['Qtrue']:.1f}, "
          f"converged {res['converged']}")
    if names:
        print("naming: " + ", ".join(f"{f} = {n}" for f, n in sorted(names.items())))
    else:
        print("naming not one-to-one: " + why)
    for c in checks:
        print(f"  {'ok  ' if c['pass'] else 'MISS'} {c['value']}: published {c['published']}, "
              f"ESAT {c['esat']} (±{c['tolerance']})")
    for f, lst in res["leading_species"].items():
        print(f"  {f}: " + ", ".join(f"{sp} {v}%" for sp, v in lst))
    for title, tab in (("bootstrap mapping, PMF5's rule (contributions, r >= 0.6)", bs),
                       ("bootstrap mapping, ESAT's table (species totals, r^2 >= 0.6)", bs_esat)):
        if tab:
            print(title + ":")
            for row in tab:
                print("  " + ", ".join(f"{k}: {v}" for k, v in row.items()))
    print(f"(A) {'diagnostic ' if a.diagnostic else ''}verdict: {verdict}"
          + ("" if verdict == "PASS" else " (UNVALIDATED)"))
    return 0 if verdict == "PASS" else EXIT_FAIL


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


def norm_name(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def aqs_param_list(aqs_path):
    """PAMS parameter codes and names from the Data Mart, through bayou's own credential and fetch helpers."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("bayou_aqs", aqs_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    email, key = mod.credential("AQS_EMAIL"), mod.credential("AQS_KEY")
    if not (email and key):
        raise Stop("AQS_EMAIL/AQS_KEY not set; (A2) needs the Data Mart (see bayou:public-air-monitors)",
                   EXIT_INCOMPLETE)
    import urllib.parse
    url = mod.DATAMART + "list/parametersByClass?" + urllib.parse.urlencode({"email": email, "key": key, "pc": "PAMS"})
    try:
        body = json.loads(mod.fetch(url).decode("utf-8", "replace"))
    except Exception as e:  # bayou's fetch raises its own SourceError
        raise Stop(f"Data Mart parameter list: {e}", EXIT_INCOMPLETE)
    return {str(r["code"]): r["value_represented"] for r in body.get("Data") or []}


def validate_aqs(a):
    np, pd = libs()
    root = bayou_root()
    if not root:
        raise Stop("bayou not found; set BAYOU_ROOT", EXIT_INCOMPLETE)
    aqs = os.path.join(root, "skills/public-air-monitors/aqs.py")
    C, U = br_frames()
    out = os.path.join(CACHE, "validation")
    rows_dir = os.path.join(CACHE, "aqs-batonrouge")
    os.makedirs(rows_dir, exist_ok=True)
    plist = aqs_param_list(aqs)
    by_norm = {}
    for code, name in plist.items():
        by_norm.setdefault(norm_name(name), []).append(code)
    alias = {"tnmoc": "totalnmocnonmethaneorganiccompound"}
    namemap, unmatched = {}, []
    for s in C.columns:
        k = alias.get(norm_name(s), norm_name(s))
        codes = by_norm.get(k, [])
        if len(codes) == 1:
            namemap[s] = codes[0]
        else:
            unmatched.append(f"{s} ({len(codes)} AQS names)")
    print(f"name map: {len(namemap)} of {len(C.columns)} species matched; unmatched: {', '.join(unmatched) or 'none'}")
    if len(namemap) < 35:
        raise Stop("INCOMPLETE: fewer than 35 species matched by name", EXIT_INCOMPLETE)
    codes = sorted(set(namemap.values()))
    files = []
    for i in range(0, len(codes), 5):
        chunk = codes[i:i + 5]
        p = os.path.join(rows_dir, "dm_" + "_".join(chunk) + ".csv")
        if not os.path.exists(p):
            if i:
                time.sleep(6)  # the Data Mart asks for a pause between requests
            cmd = [sys.executable, "-I", aqs, "datamart", "--param", ",".join(chunk), "--county", "22-033",
                   "--from", "2005-06-01", "--to", "2006-09-30", "--out", p + ".part"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            sys.stderr.write(r.stderr)
            if r.returncode not in (0, 3):
                raise Stop(f"aqs.py datamart exited {r.returncode}; (A2) INCOMPLETE", EXIT_INCOMPLETE)
            if r.returncode == 0:
                os.replace(p + ".part", p)
            else:
                open(p, "w").close()
        if os.path.getsize(p):
            files.append(p)
    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
    want_t = pd.to_datetime(C.index, format="%m/%d/%Y %H:%M").strftime("%Y-%m-%dT%H:%M")
    df = df[df["duration"].str.contains("3 HOUR", case=False)]
    hits = df[df["sample_start_local"].isin(set(want_t))].groupby("site_id")["sample_start_local"].nunique()
    print("3-hour sample times found per site: " + ", ".join(f"{k} {v}" for k, v in hits.items()))
    good = hits[hits >= 290]
    struct = {"name_map": namemap, "unmatched": unmatched, "times_by_site": hits.to_dict()}
    if len(good) != 1:
        with open(os.path.join(out, "aqs.json"), "w") as f:
            json.dump({"verdict": "INCOMPLETE", **struct}, f, indent=2, default=str)
        raise Stop("INCOMPLETE: not exactly one 22-033 site with at least 290 of the 307 sample times", EXIT_INCOMPLETE)
    site = good.index[0]
    d = df[(df["site_id"] == site) & df["parameter_code"].isin(codes)]
    pocs = d.groupby("parameter_code")["poc"].unique()
    multi = {c: list(p) for c, p in pocs.items() if len(p) > 1}
    if multi:
        # One POC per parameter: the one with the most rows at the guide's times, recorded.
        for c in multi:
            sub = d[(d["parameter_code"] == c) & d["sample_start_local"].isin(set(want_t))]
            keep = sub.groupby("poc").size().idxmax()
            d = d[(d["parameter_code"] != c) | (d["poc"] == keep)]
            struct.setdefault("poc_chosen", {})[c] = keep
    # As declared before the first run: no total-variable treatment, so TNMOC is compared as a species.
    Cp, Up, counts, dropped, _ = build_matrices(d, "fraction", 0.15)
    inv = {v: k for k, v in namemap.items()}
    code_by_col = species_names(d)
    Cp = Cp.rename(columns={code_by_col[c]: inv[c] for c in code_by_col if c in inv})
    Up = Up.rename(columns={code_by_col[c]: inv[c] for c in code_by_col if c in inv})
    Cg = C.copy()
    Ug = U.copy()
    Cg.index = Ug.index = want_t
    common_t = [t for t in want_t if t in Cp.index]
    cols = [s for s in namemap if s in Cp.columns]
    Cg, Ug = Cg.loc[common_t, cols], Ug.loc[common_t, cols]
    Cq, Uq = Cp.loc[common_t, cols], Up.loc[common_t, cols]

    def share(x, g):
        tol = np.maximum(0.01, 0.01 * np.abs(g.to_numpy()))
        return float((np.abs(x.to_numpy() - g.to_numpy()) <= tol).mean()), tol

    c_ok, tol = share(Cq, Cg)
    u_ok, _ = share(Uq, Ug)
    verdict = "PASS" if c_ok >= 0.95 and u_ok >= 0.95 else "FAIL"
    per = []
    for s in cols:
        ct = np.maximum(0.01, 0.01 * Cg[s].abs())
        ut = np.maximum(0.01, 0.01 * Ug[s].abs())
        per.append({"species": s, "code": namemap[s], "conc_match": round(float(((Cq[s] - Cg[s]).abs() <= ct).mean()), 3),
                    "unc_match": round(float(((Uq[s] - Ug[s]).abs() <= ut).mean()), 3)})
    res = {"verdict": verdict, "site": site, "times_compared": len(common_t), "species_compared": len(cols),
           "conc_cells_matching": round(c_ok, 4), "unc_cells_matching": round(u_ok, 4), "per_species": per, **struct}
    with open(os.path.join(out, "aqs.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)
    print(f"site {site}: {len(common_t)} times x {len(cols)} species compared")
    print(f"concentration cells matching: {100 * c_ok:.1f}% (need 95)")
    print(f"uncertainty cells matching: {100 * u_ok:.1f}% (need 95)")
    for p in sorted(per, key=lambda x: x["conc_match"])[:8]:
        print(f"  lowest: {p['species']} conc {p['conc_match']}, unc {p['unc_match']}")
    print(f"(A2) verdict: {verdict}" + ("" if verdict == "PASS" else " (UNVALIDATED)"))
    return 0 if verdict == "PASS" else EXIT_FAIL


def validate_synthetic(a):
    np, pd = libs()
    stub_idlelib()
    with quiet():
        from esat_eval.simulator import Simulator
    silence_loggers()
    with quiet(a.verbose):
        sim = Simulator(seed=42, factors_n=6, features_n=30, samples_n=300, verbose=False)
        Vd, Ud = sim.get_data()
    cat = {s: "strong" for s in Vd.columns}
    a.seed, a.method, a.max_iter = 42, "ls-nmf", 20000
    dh, batch = fit_batch(Vd, Ud, cat, 6, a, models=20)
    with quiet(a.verbose):
        sim.compare(batch_sa=batch)
    mr = sim.factor_compare.model_results.get(batch.best_model) if sim.factor_compare else None
    if not mr:
        raise Stop("INCOMPLETE: FactorCompare has no mapping for the lowest-Q model", EXIT_INCOMPLETE)
    r2 = [float(x) for x in mr["best_factor_r"]]
    verdict = "PASS" if min(r2) >= 0.80 and float(np.mean(r2)) >= 0.90 else "FAIL"
    res = {"verdict": verdict, "best_model": batch.best_model + 1, "profile_r2": r2, "mean": float(np.mean(r2)),
           "contribution_r2": [float(x) for x in mr["best_contribution_r"]], "factor_map": mr["factor_map"]}
    out = os.path.join(CACHE, "validation")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "synthetic.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)
    print(f"lowest-Q model {res['best_model']}: profile R² " + ", ".join(f"{x:.3f}" for x in r2)
          + f" (mean {res['mean']:.3f}); contribution R² "
          + ", ".join(f"{x:.3f}" for x in res["contribution_r2"]))
    print(f"(S) verdict: {verdict}")
    return 0 if verdict == "PASS" else EXIT_FAIL


def cmd_validate(a):
    return {"batonrouge": validate_batonrouge, "aqs": validate_aqs, "synthetic": validate_synthetic}[a.test](a)


def cmd_health(a):
    import platform
    np, pd = libs()
    try:
        from importlib.metadata import version
        ev = version("esat")
    except Exception as e:
        raise Stop(f"esat not importable: {e}", EXIT_INCOMPLETE)
    esat_mods()
    print(f"python {platform.python_version()}, esat {ev}, numpy {np.__version__}, pandas {pd.__version__}")
    print(f"test A (PMF5 Baton Rouge): {VALIDATED_A}; test A2 (AQS rebuild): {VALIDATED_A2}")
    last = read_json(os.path.join(CACHE, "validation", "batonrouge.json"))
    if last:
        print(f"this machine's last validate batonrouge: {last.get('verdict')}")
    print("bayou: " + (bayou_root() or "not found (set BAYOU_ROOT)"))
    return 0


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--verbose", action="store_true", help="show ESAT's own logging")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    pr = sub.add_parser("prepare", help="bayou schema rows -> PMF5 concentration and uncertainty matrices")
    pr.add_argument("--rows", action="append", required=True, help="bayou reference-schema CSV (repeatable)")
    pr.add_argument("--out", required=True)
    pr.add_argument("--site", help="SS-CCC-NNNN, when the rows hold more than one site")
    pr.add_argument("--duration", help="sample duration as published, e.g. '1 HOUR', '3 HOURS', '24 HOUR'")
    pr.add_argument("--poc", help="CODE:POC,... where a parameter has more than one instrument")
    pr.add_argument("--params", help="keep only these AQS parameter codes")
    pr.add_argument("--from", dest="date_from")
    pr.add_argument("--to", dest="date_to")
    pr.add_argument("--unc", choices=["pmf5", "fraction"], default="pmf5",
                    help="above-MDL uncertainty: PMF5 Eq. 5-2 (default) or EF x concentration")
    pr.add_argument("--ef", type=float, default=None, dest="ef_given",
                    help="error fraction (default 0.15, the PMF5 example's; required with --by sampler)")
    pr.add_argument("--ef-code", action="append", default=[], metavar="CODE=F",
                    help="error fraction for one AQS parameter code, overriding --ef (repeatable)")
    pr.add_argument("--by", choices=["species", "sampler"], default="species",
                    help="columns are species (default) or, EXPERIMENTAL, the samplers of a one-compound network")
    pr.add_argument("--min-days", type=int, default=10, help="sampler layout: shortest period kept (days)")
    pr.add_argument("--max-days", type=int, default=21, help="sampler layout: longest period kept (days)")
    pr.add_argument("--keep-uncoordinated", action="store_true",
                    help="sampler layout: keep samplers with no coordinates (often field duplicates)")
    pr.add_argument("--exclude", help="sampler layout: sampler names to leave out, comma-separated")
    pr.add_argument("--total", help="species that is a total (e.g. TNMOC); set Weak, as PMF5 does")
    pr.add_argument("--allow-daily", action="store_true", help="accept AirData daily means (no MDL)")
    r = sub.add_parser("run", help="ESAT batch for K factors, or a Q/Qexp scan over K1-K2")
    r.add_argument("--data", required=True, help="directory with con.csv and unc.csv (from prepare)")
    r.add_argument("--factors", required=True, help="K, or K1-K2 for a scan")
    r.add_argument("--out", required=True)
    r.add_argument("--strong")
    r.add_argument("--weak")
    r.add_argument("--bad")
    r.add_argument("--ignore-suggested", action="store_true", help="start every species Strong")
    r.add_argument("--total", help="total variable: set Weak, and report each factor's share of it")
    r.add_argument("--models", type=int, default=20)
    r.add_argument("--method", choices=["ls-nmf", "ws-nmf"], default="ls-nmf")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--max-iter", type=int, default=20000)
    r.add_argument("--bootstrap", type=int, default=0, help="bootstrap runs (PMF5 suggests 100)")
    v = sub.add_parser("validate")
    v.add_argument("test", choices=["batonrouge", "aqs", "synthetic"])
    v.add_argument("--bootstrap", type=int, default=0, help="batonrouge: also report a bootstrap mapping")
    v.add_argument("--diagnostic", action="store_true", help="batonrouge: the declared post hoc rerun (100 models)")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd == "prepare":
        a.ef = 0.15 if a.ef_given is None else a.ef_given
        a.ef_by_code = {}
        for item in a.ef_code:
            code, _, f = item.partition("=")
            try:
                a.ef_by_code[code.strip()] = float(f)
            except ValueError:
                print(f"--ef-code takes CODE=F, e.g. 88324=0.15 (got {item!r})", file=sys.stderr)
                return EXIT_USAGE
            if not 0 < a.ef_by_code[code.strip()] < 1:
                print("--ef-code: F is a fraction (0.15 means 15%)", file=sys.stderr)
                return EXIT_USAGE
    try:
        return {"health": cmd_health, "prepare": cmd_prepare, "run": cmd_run, "validate": cmd_validate}[a.cmd](a)
    except Stop as e:
        print(str(e), file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
