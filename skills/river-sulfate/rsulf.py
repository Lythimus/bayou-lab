#!/usr/bin/env python3
"""Sulfate trends in rivers with flow and season removed, and sulfate beyond sea salt.

Run through uv with the pins in SKILL.md; Validation status there says what each command may claim.
Exit: 0 ok or passed, 1 test failed, 2 usage, 3 no data, 4 download gate, 5 source changed or INCOMPLETE.
"""
import argparse
import io
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser("~/.cache/bayou-lab")
R_LIB = os.environ.get("RSULF_R_LIB", CACHE + "/R-4.5")
WQP = "https://www.waterqualitydata.us/data/Result/search"
WQP3 = "https://www.waterqualitydata.us/wqx3/Result/search"
NWIS = "https://waterservices.usgs.gov/nwis/dv/"
S_TO_SO4 = 96.06 / 32.06
SALT_ERROR = (0.065, 0.042)     # relative error of sulfate and chloride, from field replicates
SALT = 0.140            # sulfate to chloride by mass in seawater
CODES = {"Sulfate": ("00945", "00946"), "Chloride": ("00940", "00941")}
NBOOT = 100
JOBS = max(1, (os.cpu_count() or 2) * 3 // 4)
SEED = 20
START, END = 2006, 2024     # water years compared at the Louisiana sites
FIRST = 2005                # first water year of samples there
START_AT = {"LADEQWPD_WQX-0013": 2008}      # its gauge has no flow before water year 2008

# The Louisiana sites tested, each with the gauge its flow comes from.
SITES = {"LADEQWPD_WQX-0055": "07374000", "LADEQWPD_WQX-0053": "07374000", "LADEQWPD_WQX-0051": "07374000",
         "USGS-07373420": "07374000", "USGS-07374525": "07374000", "ARDEQH2O_WQX-OUA0013": "07364200",
         "LADEQWPD_WQX-0033": "07375500", "LADEQWPD_WQX-0116": "07376000", "LADEQWPD_WQX-0105": "02489500",
         "LADEQWPD_WQX-0013": "07367005", "LADEQWPD_WQX-0293": "07381000", "USGS-08028200": "08028000",
         "LADEQWPD_WQX-0030": "07385700", "LADEQWPD_WQX-0159": "07369500"}
AGENCY_PAIRS = {"Belle Chasse": ("LADEQWPD_WQX-0051", "USGS-07374525"),
                "St. Francisville": ("LADEQWPD_WQX-0055", "USGS-07373420")}
CHANGES = (0, 25, -25)

# The pass rule. SKILL.md declares it; changing a number here after a run is post hoc.
A_INSIDE, A_MEDIAN, A_DIRECTION = 0.80, 5.0, 0.90
B_HELD, B_FALSE, B_MEDIAN = 34, 4, 5.0
C_DIFF = 15.0
D_RATIO, D_ZERO, D_CHLORIDE = (0.95, 1.05), 0.80, 10000.0
# Outcome of the declared tests, set by hand after a run. A missing key means not run.
VERDICT = {"A": True, "B": False, "C": True, "D": False}    # 2026-12-27

LEAD = ("A trend is not a cause and says nothing about where the sulfur came from. A lead, not evidence of a "
        "violation.")


class Stop(Exception):
    def __init__(self, msg, code):
        super().__init__(msg)
        self.code = code


# --- samples ----------------------------------------------------------------------------------

OLD = {"OrganizationIdentifier": "org", "ActivityTypeCode": "type", "ActivityStartDate": "date",
       "MonitoringLocationIdentifier": "site", "ResultDetectionConditionText": "cond", "ResultMeasureValue": "val",
       "ResultMeasure/MeasureUnitCode": "unit", "ResultSampleFractionText": "frac", "MethodSpeciationName": "spec",
       "USGSPCode": "pcode", "DetectionQuantitationLimitMeasure/MeasureValue": "lim",
       "DetectionQuantitationLimitMeasure/MeasureUnitCode": "limunit"}
WQX3 = {"Org_Identifier": "org", "Activity_TypeCode": "type", "Activity_StartDate": "date", "Location_Identifier": "site",
        "Result_ResultDetectionCondition": "cond", "Result_Measure": "val", "Result_MeasureUnit": "unit",
        "Result_SampleFraction": "frac", "Result_MethodSpeciation": "spec", "USGSpcode": "pcode",
        "DetectionLimit_MeasureA": "lim", "DetectionLimit_MeasureUnitA": "limunit"}


def read_portal(paths) -> pd.DataFrame:
    """Water Quality Portal result files, in either the older or the WQX 3.0 layout."""
    out = []
    for p in paths:
        head = pd.read_csv(p, nrows=0).columns
        m = OLD if "ActivityStartDate" in head else WQX3
        if set(m) - set(head):
            raise Stop(f"INCOMPLETE: {os.path.basename(p)} lacks columns {sorted(set(m) - set(head))}", 5)
        out.append(pd.read_csv(p, usecols=list(m), dtype=str).rename(columns=m))
    return pd.concat(out, ignore_index=True)


def _scale(unit: pd.Series, spec: pd.Series) -> pd.Series:
    u = unit.fillna("").str.lower().str.strip()
    base = u.str.replace(r"\s+as\s+.*$", "", regex=True)
    k = base.map({"mg/l": 1.0, "ppm": 1.0, "ug/l": 1e-3, "ppb": 1e-3, "g/l": 1e3})
    as_s = u.str.fullmatch(r".* as s") | spec.fillna("").str.lower().str.strip().eq("as s")
    return k * np.where(as_s, S_TO_SO4, 1.0)


def _usable(raw: pd.DataFrame, what: str) -> pd.DataFrame:
    a = raw.copy()
    usgs = a.org.fillna("").str.startswith("USGS")
    a = a[~usgs | a.pcode.isin(CODES[what])]
    val, k = pd.to_numeric(a.val, errors="coerce"), _scale(a.unit, a.spec)
    a["value"] = val * k
    # Non-detects often leave the result unit blank and give one for the limit only.
    a["limit"] = pd.to_numeric(a.lim, errors="coerce") * _scale(a.limunit.fillna(a.unit), a.spec)
    a["date"] = pd.to_datetime(a.date)
    a["nd"] = a.cond.fillna("").str.contains("not detect|non-detect|below|less than", case=False, regex=True) | (val <= 0)
    return a


def clean(raw: pd.DataFrame, what: str = "Sulfate") -> pd.DataFrame:
    """One row per site and day in mg/L: low and high bound the concentration, equal when detected."""
    a = _usable(raw, what)
    a = a[~a["type"].fillna("").str.contains("Quality Control|Blank|Blind", regex=True)]
    first = (a[a.limit > 0].sort_values("date").groupby("org").limit.first())
    bad = a.nd & ((a.limit <= 0) | (a.limit.isna() & (a.value <= 0)))
    a.loc[bad, "limit"] = a.org[bad].map(first)
    a["low"], a["high"] = a.value.where(~a.nd, 0.0), a.value.where(~a.nd, a.limit)
    a = a[a.high > 0]
    a["rank"] = 2 * (~a.frac.fillna("").str.contains("Dissolved|Filtered", case=False, regex=True)).astype(int) + a.nd.astype(int)
    a = a[a["rank"] == a.groupby(["site", "date"])["rank"].transform("min")]
    g = a.groupby(["site", "date"], sort=True)
    o = g[["low", "high"]].median()
    o["detected"], o["org"] = ~g.nd.first(), g.org.first()
    return o.reset_index()


def limits_in_force(c: pd.DataFrame, raw: pd.DataFrame, what: str = "Sulfate") -> np.ndarray:
    """The reporting limit each sample faced: its own if a non-detect, else its agency's median that year.

    A detected result can carry a limit raised by dilution, which would not have applied to a weaker sample.
    """
    a = _usable(raw, what)
    a = a[a.limit > 0]
    med = a.groupby([a.org, a.date.dt.year]).limit.median()
    out = []
    for org, date, high, det in zip(c.org, c.date, c.high, c.detected):
        m = med[org] if org in med.index.get_level_values(0) else pd.Series(dtype=float)
        out.append(high if not det else m.iloc[np.argmin(np.abs(m.index.values - date.year))] if len(m) else 0.0)
    return np.array(out, float)


def replicate_pairs(raw: pd.DataFrame, what: str = "Sulfate") -> pd.DataFrame:
    """Each field replicate beside the routine result of the same site, day, code and fraction."""
    a = _usable(raw, what)
    a = a[~a.nd & (a.value > 0)]
    key = ["site", "date", "pcode", "frac"]
    a[["pcode", "frac"]] = a[["pcode", "frac"]].fillna("")
    qc = a["type"].fillna("").str.contains("Quality Control|Blank|Blind", regex=True)
    main = a[~qc].groupby(key).value.median().rename("main")
    rep = a[a["type"].fillna("").str.contains("Field Replicate")]
    return rep.merge(main.reset_index(), on=key)[["site", "date", "main", "value"]]


# --- flow -------------------------------------------------------------------------------------

def parse_rdb(text: str) -> pd.Series:
    rows = [x.split("\t") for x in text.splitlines() if x and not x.startswith("#")]
    if len(rows) < 3:
        return pd.Series(dtype=float)
    t = pd.DataFrame(rows[2:], columns=rows[0])
    cols = [c for c in t if c.endswith("_00060_00003")]
    if not cols:
        raise Stop("INCOMPLETE: no daily mean flow column in the USGS file", 5)
    q = t[cols].apply(pd.to_numeric, errors="coerce").bfill(axis=1).iloc[:, 0]
    q.index = pd.to_datetime(t.datetime)
    q.index.name = None
    q = q[q > -9e5]
    return q[~q.index.duplicated()].sort_index()


def fill_gaps(q: pd.Series, most: int = 7) -> pd.Series:
    """Fill gaps of `most` days or fewer on a log scale; leave longer ones missing."""
    full = q.reindex(pd.date_range(q.index[0], q.index[-1]))
    miss = full.isna()
    run = miss.groupby((~miss).cumsum()).transform("sum")
    lq = np.log(full.where(full > 0)).interpolate()
    return full.where(~(miss & (run <= most)), np.exp(lq)).dropna()


def water_year(d) -> np.ndarray:
    d = pd.DatetimeIndex(d)
    return np.asarray(d.year + (d.month > 9))


# --- WRTDS ------------------------------------------------------------------------------------

def write_job(folder: Path, s: pd.DataFrame, q: pd.Series, y1: int, y2: int, nboot: int = NBOOT) -> None:
    """Inputs for wrtds.R. Samples on days without flow are dropped."""
    s = s[s.date.isin(q.index)]
    for y in (y1, y2):
        got = (water_year(q.index) == y).mean() * len(q) / 365
        if got < 0.9:
            raise Stop(f"INCOMPLETE: {folder.name}: flow covers {got:.0%} of water year {y}; 90% is needed", 5)
        if not (water_year(s.date).min() <= y <= water_year(s.date).max()):
            raise Stop(f"INCOMPLETE: {folder.name}: no samples reach water year {y}", 5)
    folder.mkdir(parents=True, exist_ok=True)
    s.assign(detected=s.detected.astype(int))[["date", "low", "high", "detected"]].to_csv(folder / "sample.csv", index=False)
    q.rename("q").rename_axis("date").to_csv(folder / "daily.csv")
    pd.DataFrame([{"y1": y1, "y2": y2, "nboot": nboot}]).to_csv(folder / "job.csv", index=False)


def rscript(*args) -> str:
    env = {**os.environ, "R_LIBS_USER": R_LIB, "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
    try:
        r = subprocess.run(["nice", "-n", "10", "Rscript", *map(str, args)], capture_output=True, text=True, env=env)
    except FileNotFoundError as e:
        raise Stop("Rscript not found: install R, then `health --install`", 5) from e
    if r.returncode:
        raise Stop(f"INCOMPLETE: R failed: {r.stderr.strip()[-600:]}", 5)
    return r.stdout


def run_jobs(folders) -> list[str]:
    """Fit every unfinished job, several at once. Returns the failures."""
    todo = [f for f in folders if not (f / "out.csv").exists()]

    def one(f):
        try:
            rscript(os.path.join(HERE, "wrtds.R"), f)
            print(f"  done {f.parent.name}/{f.name}", flush=True)
        except Stop as e:
            return f"{f.parent.name}/{f.name}: {e}"
    with ThreadPoolExecutor(JOBS) as ex:
        return [x for x in ex.map(one, todo) if x]


def result(folder: Path, what: str = "conc") -> dict:
    p = folder / "out.csv"
    if not p.exists():
        raise Stop(f"INCOMPLETE: no result for {folder.parent.name}/{folder.name}", 5)
    return pd.read_csv(p).set_index("what").loc[what].to_dict()


# --- sea salt ---------------------------------------------------------------------------------

def relative_error(a, b) -> float:
    """Relative error of one measurement: 90% of paired log differences fall within 1.645 sqrt(2) of it."""
    return float(np.quantile(np.abs(np.log(np.asarray(a) / np.asarray(b))), 0.90) / (1.645 * np.sqrt(2)))


def sea_salt(t: pd.DataFrame, s_so4: float, s_cl: float) -> pd.DataFrame:
    """Sulfate beyond sea salt (mg/L) with a 90% interval. A non-detect counts from zero to its limit."""
    salt = SALT * t.cl
    half = lambda so4: 1.645 * np.hypot(s_so4 * so4, s_cl * salt)
    mid = np.where(t.so4_low < t.so4_high, t.so4_high / 2, t.so4_high)
    return t.assign(excess=mid - salt, lo=t.so4_low - salt - half(t.so4_low), hi=t.so4_high - salt + half(t.so4_high),
                    ratio=mid / salt)


# --- simulated sulfate ------------------------------------------------------------------------

ERROR_DAYS = 30.0


def true_factor(dates, pct: float, start: int = START) -> np.ndarray:
    """Constant yearly rate that changes concentration by pct between water years start and END."""
    y = (pd.DatetimeIndex(dates) - pd.Timestamp(start, 4, 1)).days / 365.25
    return (1 + pct / 100) ** (np.asarray(y) / (END - start))


def correlated_error(day: np.ndarray, g) -> np.ndarray:
    e = g.normal(size=len(day))
    r = np.exp(-np.diff(day) / ERROR_DAYS)
    for i in range(1, len(day)):
        e[i] = r[i - 1] * e[i - 1] + np.sqrt(1 - r[i - 1] ** 2) * e[i]
    return e


def simulate(s: pd.DataFrame, q: pd.Series, pct: float, seed, start: int = START) -> pd.DataFrame:
    """Replace concentrations with draws from a log-linear flow and season model of known trend."""
    s = s.sort_values("date").reset_index(drop=True)
    lq = np.log(np.maximum(q.reindex(s.date).to_numpy(), q[q > 0].min()))
    t = 2 * np.pi * s.date.dt.dayofyear.to_numpy() / 365.25
    X = np.column_stack([np.ones(len(s)), lq, np.sin(t), np.cos(t)])
    y = np.log(np.where(s.detected, s.high, s.high / 2))
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    sd = np.sqrt(((y - X @ b) ** 2).sum() / (len(s) - 4))
    day = (s.date - s.date.iloc[0]).dt.days.to_numpy(float)
    c = np.exp(X @ b + sd * correlated_error(day, np.random.default_rng(seed))) * true_factor(s.date, pct, start)
    lim = s.limit.to_numpy(float)
    det = c >= lim
    return s.assign(low=np.where(det, c, 0.0), high=np.where(det, c, lim), detected=det)


# --- scores -----------------------------------------------------------------------------------

def _complete(t: pd.DataFrame, name: str) -> None:
    if not len(t) or t.isna().any().any():
        raise Stop(f"INCOMPLETE: test {name} has missing runs", 5)


def score_a(t: pd.DataFrame) -> dict:
    _complete(t, "A")
    inside = float(((t["pub"] >= t.lo) & (t["pub"] <= t.hi)).mean())
    med = float((t.est - t["pub"]).abs().median())
    k = t[(t.pub_lo > 0) | (t.pub_hi < 0)]
    way = float((np.sign(k.est) == np.sign(k["pub"])).mean()) if len(k) else float("nan")
    return {"n": len(t), "inside": inside, "median_diff": med, "direction": way, "n_direction": len(k),
            "pass": [inside >= A_INSIDE, med <= A_MEDIAN, bool(way >= A_DIRECTION)]}


def score_b(t: pd.DataFrame) -> dict:
    _complete(t, "B")
    held = int(((t.true >= t.lo) & (t.true <= t.hi)).sum())
    z = t[t.true == 0]
    false = int(((z.lo > 0) | (z.hi < 0)).sum())
    med = float((t.est - t.true).abs().median())
    return {"n": len(t), "held": held, "false_alarms": false, "median_error": med,
            "pass": [held >= B_HELD, false <= B_FALSE, med <= B_MEDIAN]}


def score_c(est1: float, est2: float, boot1, boot2) -> dict:
    d = np.subtract.outer(np.asarray(boot1), np.asarray(boot2))
    lo, hi = np.quantile(d, [0.05, 0.95])
    return {"diff": est1 - est2, "lo": float(lo), "hi": float(hi),
            "pass": [bool(abs(est1 - est2) <= C_DIFF), bool(lo <= 0 <= hi)]}


def score_d(t: pd.DataFrame) -> dict:
    _complete(t[["ratio", "lo", "hi"]], "D")
    r = float(t.groupby("site").ratio.median().median())
    z = float(((t.lo <= 0) & (t.hi >= 0)).mean())
    return {"n": len(t), "sites": int(t.site.nunique()), "ratio": r, "zero": z,
            "pass": [D_RATIO[0] <= r <= D_RATIO[1], z >= D_ZERO]}


def tier(site: str, v: dict, censored_pct: float) -> str:
    """The label a trend at this site may carry, given the test outcomes."""
    ldeq = site.startswith("LADEQ")
    if not (v.get("A") and v.get("B") and (v.get("C") or not ldeq)):
        return "UNVALIDATED: the trend method has not passed all of its declared tests (SKILL.md). Not a finding."
    if site not in SITES or (ldeq and censored_pct > 10):
        return "Evidence tier: exploratory (SKILL.md, Validation status)."
    return "Evidence tier: published method (SKILL.md, Validation status)."


# --- downloads --------------------------------------------------------------------------------

def curl(url: str, out: Path) -> None:
    if out.exists() and out.stat().st_size:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    r = subprocess.run(["curl", "-sSL", "--retry", "2", "-m", "300", "-w", "%{http_code}", "-o", str(part), url],
                       capture_output=True, text=True)
    if r.stdout.strip() != "200":
        part.unlink(missing_ok=True)
        raise Stop(f"INCOMPLETE: {url.split('?')[0]} answered {r.stdout.strip() or r.stderr.strip()[:200]}", 5)
    part.replace(out)


def sample_files(site: str, c: str, data: Path) -> list[Path]:
    """The Portal's older service has no USGS samples after early 2024; the newer one does."""
    names = [f"{c}-{site}.csv"] + ([f"{c}-{site}-wqx3.csv"] if site.startswith("USGS-") else [])
    return [data / "samples" / n for n in names]


def fetch_samples(site: str, data: Path) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_.]+-[A-Za-z0-9_.\-]+", site):
        raise Stop("site must be a Portal id such as LADEQWPD_WQX-0055", 2)
    for c in ("Sulfate", "Chloride"):
        old, *new = sample_files(site, c, data)
        curl(f"{WQP}?siteid={site}&characteristicName={c}&startDateLo=10-01-1990&mimeType=csv"
             "&dataProfile=resultPhysChem&providers=NWIS&providers=STORET", old)
        for p in new:
            curl(f"{WQP3}?siteid={site}&characteristicName={c}&startDateLo=01-01-2024&mimeType=csv"
                 "&dataProfile=fullPhysChem&providers=NWIS", p)


def fetch_flow(gauge: str, data: Path) -> None:
    if not re.fullmatch(r"\d{8,15}", gauge):
        raise Stop("gauge must be a USGS site number such as 07374000", 2)
    curl(f"{NWIS}?format=rdb&sites={gauge}&startDT=1990-10-01&parameterCd=00060&statCd=00003", data / "flow" / f"{gauge}.rdb")


# --- commands ---------------------------------------------------------------------------------

def cmd_health(a) -> int:
    if a.install:
        os.makedirs(R_LIB, exist_ok=True)
        code = ('l <- Sys.getenv("R_LIBS_USER"); .libPaths(l); options(repos="https://cloud.r-project.org"); '
                'install.packages(c("EGRET", "EGRETci"), lib=l)')
        if subprocess.run(["Rscript", "-e", code], env={**os.environ, "R_LIBS_USER": R_LIB}).returncode:
            raise Stop("R could not install EGRET and EGRETci", 5)
    print(rscript(os.path.join(HERE, "wrtds.R"), "versions").strip())
    return 0


def site_inputs(a):
    data = Path(a.data)
    s = read_portal(sample_files(a.site, "Sulfate", data))
    c = clean(s)
    if not len(c):
        raise Stop(f"no usable sulfate at {a.site}", 3)
    return s, c, fill_gaps(parse_rdb((data / "flow" / f"{a.gauge}.rdb").read_text()))


def cmd_trend(a) -> int:
    data = Path(a.data)
    a.start = a.start or START_AT.get(a.site, START)
    fetch_samples(a.site, data)
    fetch_flow(a.gauge, data)
    _, c, q = site_inputs(a)
    wy = water_year(c.date)
    c = c[(wy >= a.start - 1) & (wy <= a.end)]
    if len(c) < 60:
        raise Stop(f"{len(c)} usable sample days at {a.site}; 60 are needed", 3)
    job = data / "trends" / f"{a.site}-{a.start}-{a.end}"
    shutil.rmtree(job, ignore_errors=True)
    write_job(job, c, q, a.start, a.end)
    bad = run_jobs([job])
    if bad:
        raise Stop(bad[0], 5)
    nd = 100 * (~c.detected).mean()
    print(tier(a.site, VERDICT, nd))
    if a.site in SITES and SITES[a.site] != a.gauge:
        print(f"WARNING: the tests paired this site with gauge {SITES[a.site]}, not {a.gauge}.")
    print(f"{a.site}, gauge {a.gauge}, {len(c)} sample days, {nd:.0f}% below the reporting limit")
    for w, name in (("conc", "concentration"), ("load", "load")):
        r = result(job, w)
        print(f"  {name}: {r['est']:+.0f}% from water year {a.start} to {a.end}, 90% interval {r['lo']:+.0f}% to {r['hi']:+.0f}%")
    print(LEAD)
    return 0


def cmd_seasalt(a) -> int:
    data = Path(a.data)
    fetch_samples(a.site, data)
    s, c = (clean(read_portal(sample_files(a.site, x, data)), x) for x in ("Sulfate", "Chloride"))
    t = s.merge(c[c.detected][["site", "date", "high"]].rename(columns={"high": "cl"}), on=["site", "date"])
    if not len(t):
        raise Stop(f"no day with both sulfate and chloride at {a.site}", 3)
    t = sea_salt(t.rename(columns={"low": "so4_low", "high": "so4_high"}), *SALT_ERROR)
    print("Evidence tier: exploratory (SKILL.md)." if VERDICT.get("D") else
          "UNVALIDATED: the sea-salt interval failed its declared test (SKILL.md). Not a finding.")
    t[["date", "so4_low", "so4_high", "cl", "excess", "lo", "hi"]].round(2).to_csv(data / f"seasalt-{a.site}.csv", index=False)
    print(f"{a.site}: {len(t)} days, median sulfate beyond sea salt {t.excess.median():.1f} mg/L; "
          f"above zero with 90% confidence on {(t.lo > 0).mean():.0%} of days")
    print("Treats all chloride as sea salt, so brine, wells or sewage make it an underestimate.")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("health")
    h.add_argument("--install", action="store_true")
    h.set_defaults(f=cmd_health)
    x = sub.add_parser("seasalt")
    x.add_argument("--data", required=True)
    x.add_argument("--site", required=True)
    x.set_defaults(f=cmd_seasalt)
    t = sub.add_parser("trend")
    t.add_argument("--data", required=True)
    t.add_argument("--site", required=True)
    t.add_argument("--gauge", required=True)
    t.add_argument("--start", type=int, help="first water year (default 2006, or 2008 at LADEQWPD_WQX-0013)")
    t.add_argument("--end", type=int, default=END)
    t.set_defaults(f=cmd_trend)
    a = p.parse_args(argv)
    try:
        return a.f(a)
    except Stop as e:
        print(e, file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
