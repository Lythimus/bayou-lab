#!/usr/bin/env python3
"""Excess rounding at a policy threshold (Andarge, Ghanem, Keiser & Lade 2025).

Run through uv with the pins in SKILL.md. Lead values are held in ug/L so that the three-decimal
mg/L points are whole numbers. See SKILL.md, Validation status, for what each command may claim.
"""
import argparse
import csv
import io
import json
import math
import os
import sys
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor

# The simulation already runs several processes; threaded linear algebra on top only slows it.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
from scipy.optimize import minimize
from scipy.special import betainc, betaln

# Set from the results recorded in SKILL.md: "unvalidated" or "published method". The latter covers only what
# `tier` allows; everything else is exploratory.
TIER = "published method"
CHECKED_YEARS = ((2011, 2015), (2016, 2020))

URL = "https://echo.epa.gov/files/echodownloads/SDWA_latest_downloads.zip"
MEMBERS = ("SDWA_LCR_SAMPLES.csv", "SDWA_PUB_WATER_SYSTEMS.csv")
GATE_MB = 50
EXIT_FAIL, EXIT_USAGE, EXIT_NODATA, EXIT_GATE, EXIT_INCOMPLETE = 1, 2, 3, 4, 5
BANNER = "UNVALIDATED: this method has not passed its declared tests (SKILL.md). Not a finding."
EXPLORATORY = ("EXPLORATORY: a lead, not a finding. Only national lead results at 0.005 mg/L for 2011-2015 and 2016-2020 "
               "have a published value to compare with (SKILL.md, Validation status).")
PUBLISHED = ("PUBLISHED METHOD for small and medium systems at 0.005 mg/L. EXPLORATORY: large systems, 0.015 mg/L and any "
             "state comparison (SKILL.md, Validation status).")
CAVEAT = ("A cluster is a question about lab and reporting practice, not evidence of intent, and the method "
          "cannot say which systems are involved.")
TOL = 1e-6

# (threshold, censoring window, comparison points), all in ug/L.
LCR = [(5.0, (3.5, 7.5), (1, 2, 3, 8, 9)),
       (15.0, (13.5, 17.5), (10, 11, 12, 13, 18, 19, 20))]
SIZES = {"small": (1, 3300), "medium": (3301, 50000), "large": (50001, math.inf)}

# The authors downloaded EPA's file in 2021.
PAPER_VINTAGE = 2021
# Published values at 0.005 mg/L: excess rounding %, its standard error, sample size.
PAPER = {("small", "pre"): (0.535, 0.083, 57774), ("small", "post"): (0.070, 0.074, 44858),
         ("medium", "pre"): (3.114, 0.261, 13223), ("medium", "post"): (0.052, 0.169, 9908),
         ("large", "pre"): (1.260, 0.718, 1613), ("large", "post"): (-0.151, 0.496, 1581)}


def tier(years=None, exclude=None):
    """Tier of a run: only the national results for the paper's two periods were checked."""
    if TIER == "published method" and (years not in CHECKED_YEARS or exclude):
        return "exploratory"
    return TIER


def banner(name):
    return {"unvalidated": BANNER, "exploratory": EXPLORATORY, "published method": PUBLISHED}[name]


class Stop(Exception):
    def __init__(self, msg, code):
        super().__init__(msg)
        self.code = code


# ---------------------------------------------------------------- distribution and fit

def gb2_logpdf(x, th):
    a, b, p, q = np.exp(th)
    lz = a * (np.log(x) - th[1])
    return th[0] + p * lz - np.log(x) - betaln(p, q) - (p + q) * np.logaddexp(0, lz)


def gb2_cdf(x, th):
    a, b, p, q = np.exp(th)
    lz = a * (np.log(np.asarray(x, float)) - th[1])
    return betainc(p, q, 1 / (1 + np.exp(-lz)))


def gb2_draw(n, th, rng):
    a, b, p, q = np.exp(th)
    return b * (rng.gamma(p, size=n) / rng.gamma(q, size=n)) ** (1 / a)


def fit(cells, w, windows, start=None):
    """Censored maximum likelihood on weighted distinct values. Returns (theta, converged)."""
    inside = np.zeros(len(cells), bool)
    cens = []
    for lo, hi in windows:
        m = (cells > lo) & (cells < hi)
        inside |= m
        cens.append((lo, hi, w[m].sum()))
    x, wx, n = cells[~inside], w[~inside], w.sum()

    def nll(th):
        s = wx @ gb2_logpdf(x, th)
        for lo, hi, k in cens:
            if k:
                s += k * np.log(max(gb2_cdf(hi, th) - gb2_cdf(lo, th), 1e-300))
        return -s / n if np.isfinite(s) else 1e10

    if start is None:
        lx = np.log(x)
        mid = np.average(lx, weights=wx)
        sd = math.sqrt(np.average((lx - mid) ** 2, weights=wx)) or 1.0
        starts = [(math.log(k / sd), mid + d, p, q) for k in (1.0, 2.5) for d in (0.0,)
                  for p, q in ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1.5, 1.5))]
    else:
        starts = [start]
    box = [(-4, 4), (math.log(x.min()) - 5, math.log(x.max()) + 5), (-5, 6), (-5, 6)]
    best = None
    for s in starts:
        s = [min(max(v, lo + 1e-3), hi - 1e-3) for v, (lo, hi) in zip(s, box)]
        r = minimize(nll, s, method="L-BFGS-B", bounds=box, options={"maxiter": 500})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, bool(best.success) and best.fun < 1e9


# ---------------------------------------------------------------- estimator

def measures(cells, w, th, spec, half):
    """Eq. 16-18 for one threshold, as shares of all reports."""
    c, _, points = spec
    n = w.sum()

    def around(r):
        inn = (cells >= r - half - TOL) & (cells < r + half - TOL)
        return w[inn].sum(), w[np.abs(cells - r) < TOL].sum()

    in_c, at_c = around(c)
    model = float(gb2_cdf(c + half, th) - gb2_cdf(c - half, th))
    pairs = [p for p in (around(r) for r in points) if p[0] > 0]
    if not pairs:
        raise Stop("no reports in any comparison interval, so honest rounding cannot be measured", EXIT_NODATA)
    cond = [k / m for m, k in pairs]
    pooled = sum(k for _, k in pairs) / sum(m for m, _ in pairs)
    at = at_c / n
    return {"observed_interval": in_c / n, "model_interval": model, "delta": in_c / n - model,
            "at_threshold": at, "eta_s": at - np.mean(cond) * model, "eta_p": at - pooled * model,
            "eta_lb": at - max(cond) * model, "eta_ub": at - min(cond) * model}


def analyse(x, cluster, specs, half, boot=200, seed=1):
    """Point estimates plus cluster-bootstrap standard errors for each threshold in `specs`."""
    rng = np.random.default_rng(seed)
    cells, inv = np.unique(np.round(x, 6), return_inverse=True)
    _, cl = np.unique(cluster, return_inverse=True)
    k = cl.max() + 1
    w = np.bincount(inv, minlength=len(cells)).astype(float)
    windows = [s[1] for s in specs]
    th, ok = fit(cells, w, windows)
    if not ok:
        raise Stop("the distribution fit did not converge", EXIT_NODATA)
    out = [measures(cells, w, th, s, half) for s in specs]
    draws, bad = [], 0
    for _ in range(boot):
        cw = np.bincount(rng.integers(0, k, k), minlength=k)
        bw = np.bincount(inv, weights=cw[cl], minlength=len(cells))
        bt, good = fit(cells, bw, windows, th)
        if not good:
            bad += 1
            continue
        try:
            draws.append([measures(cells, bw, bt, s, half) for s in specs])
        except Stop:
            bad += 1
    if boot and len(draws) < 0.9 * boot:
        raise Stop(f"{bad} of {boot} bootstrap fits failed, so there is no usable standard error", EXIT_NODATA)
    for i, m in enumerate(out):
        m["threshold"] = specs[i][0]
        for key in ("delta", "eta_s", "eta_p"):
            m[key + "_se"] = float(np.std([d[i][key] for d in draws], ddof=1)) if boot else None
    # Honest rounding never carries a value across a half-unit edge, so the fit is checked at those edges.
    edges = np.arange(half, np.quantile(x, 0.99) + half, 2 * half)
    edges = np.array([e for e in edges if not any(lo < e < hi for lo, hi in windows)])
    ecdf = np.array([w[cells < e - TOL].sum() for e in edges]) / w.sum()
    gap = float(np.max(np.abs(ecdf - gb2_cdf(edges, th)))) if len(edges) else None
    return {"n": len(x), "systems": int(k), "theta": [float(t) for t in th], "fit_gap": gap,
            "boot_failed": bad, "thresholds": out}


def significant(m, key):
    return m[key + "_se"] > 0 and abs(m[key]) > 1.96 * m[key + "_se"]


# ---------------------------------------------------------------- EPA data

class RangeFile(io.RawIOBase):
    """Seekable view of a remote file, so single zip members can be read without the whole archive."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            self.modified = r.headers.get("Last-Modified")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = [off, self.pos + off, self.size + off][whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            if r.status != 206:
                raise Stop("the server ignored the byte range; refusing to pull the whole archive", EXIT_INCOMPLETE)
            data = r.read()
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch(data, yes):
    src = RangeFile(URL)
    z = zipfile.ZipFile(io.BufferedReader(src, 1 << 21))
    info = {m: z.getinfo(m) for m in MEMBERS}
    mb = sum(i.compress_size for i in info.values()) / 1e6
    print(f"{', '.join(MEMBERS)}: {mb:.1f} MB to download, "
          f"{sum(i.file_size for i in info.values()) / 1e6:.0f} MB on disk (EPA file of {src.modified})")
    if mb > GATE_MB and not yes:
        raise Stop(f"over the {GATE_MB} MB gate: rerun with --yes once the user agrees", EXIT_GATE)
    os.makedirs(data, exist_ok=True)
    for m in MEMBERS:
        part = os.path.join(data, m + ".part")
        with z.open(m) as fi, open(part, "wb") as fo:
            while chunk := fi.read(1 << 20):
                fo.write(chunk)
        os.replace(part, os.path.join(data, m))
        print("saved", m)
    with open(os.path.join(data, "source.json"), "w") as f:
        json.dump({"url": URL, "last_modified": src.modified}, f)


def rows(path, need):
    try:
        f = open(path, newline="", encoding="utf-8", errors="replace")
    except OSError as e:
        raise Stop(f"{e}; run `fetch --data DIR` first", EXIT_NODATA)
    with f:
        r = csv.DictReader(f)
        missing = [c for c in need if c not in (r.fieldnames or [])]
        if missing:
            raise Stop(f"{os.path.basename(path)} lacks columns {missing}; it has {r.fieldnames}", EXIT_INCOMPLETE)
        yield from r


def year_of(s):
    """Year from EPA's MM/DD/YYYY or an ISO date."""
    s = s.strip()[:10]
    y = s[-4:] if "/" in s else s[:4]
    return int(y) if y.isdigit() else None


def load_lcr(data, vintage=None):
    """Detected 90th-percentile lead reports from active systems, plus a count of what was dropped.

    A report belongs to the year its sampling period starts. `vintage` rebuilds the file as EPA held it at the end
    of that year: later-received reports are left out and systems closed since are kept."""
    systems = {}
    for r in rows(os.path.join(data, MEMBERS[1]), ("PWSID", "PWS_ACTIVITY_CODE", "PWS_DEACTIVATION_DATE",
                                                       "POPULATION_SERVED_COUNT")):
        closed = year_of(r["PWS_DEACTIVATION_DATE"]) if vintage else None
        if r["PWS_ACTIVITY_CODE"].strip() == "A" or (closed and closed >= vintage):
            pop = r["POPULATION_SERVED_COUNT"].strip()
            systems[r["PWSID"].strip()] = int(float(pop)) if pop else 0
    need = ("PWSID", "SAMPLE_ID", "SAMPLING_START_DATE", "SAMPLE_FIRST_REPORTED_DATE", "CONTAMINANT_CODE", "RESULT_SIGN_CODE",
            "SAMPLE_MEASURE", "UNIT_OF_MEASURE")
    seen, out = set(), []
    drop = dict.fromkeys(("duplicate", "no value", "zero or non-detect", "over 100 mg/L", "other unit",
                          "no date", "received later", "inactive or unlisted system"), 0)
    for r in rows(os.path.join(data, MEMBERS[0]), need):
        if r["CONTAMINANT_CODE"].strip() != "PB90":
            continue
        pws, key = r["PWSID"].strip(), (r["PWSID"].strip(), r["SAMPLE_ID"].strip())
        year = year_of(r["SAMPLING_START_DATE"])
        try:
            v = float(r["SAMPLE_MEASURE"])
        except ValueError:
            v = None
        why = ("duplicate" if key in seen else "no value" if v is None
               else "zero or non-detect" if v <= 0 or r["RESULT_SIGN_CODE"].strip() in ("<", "L")
               else "other unit" if r["UNIT_OF_MEASURE"].strip().lower() not in ("mg/l", "")
               else "over 100 mg/L" if v > 100 else "no date" if year is None
               else "received later" if vintage and (year_of(r["SAMPLE_FIRST_REPORTED_DATE"]) or 9999) > vintage
               else "inactive or unlisted system" if pws not in systems else None)
        seen.add(key)
        if why:
            drop[why] += 1
        else:
            out.append((v * 1000, year, systems[pws], pws))
    if not out:
        raise Stop("no usable lead reports in the file", EXIT_NODATA)
    x, yr, pop, pws = zip(*out)
    return {"x": np.array(x), "year": np.array(yr), "pop": np.array(pop), "pws": np.array(pws),
            "state": np.array([p[:2] for p in pws]), "dropped": drop}


def pick(d, size=None, years=None, state=None, exclude=None):
    m = np.ones(len(d["x"]), bool)
    if size:
        m &= (d["pop"] >= SIZES[size][0]) & (d["pop"] <= SIZES[size][1])
    if years:
        m &= (d["year"] >= years[0]) & (d["year"] <= years[1])
    if state:
        m &= d["state"] == state
    if exclude:
        m &= d["state"] != exclude
    return m


# ---------------------------------------------------------------- simulation

def snap(x):
    """Group unrounded values so the fit sees hundreds of cells, not thousands.

    Every interval and window edge is a multiple of 0.05, so a 0.05 cell centred off those multiples keeps each
    value on its own side of every edge and never lands on a threshold. Below 0.5 and above 25 there are no
    edges, and the cells are logarithmic."""
    mid = np.floor(x / 0.05) * 0.05 + 0.025
    logc = np.exp((np.floor(np.log(x) / 0.02) + 0.5) * 0.02)
    return np.where(x < 0.5, np.minimum(logc, 0.4999), np.where(x > 25, np.maximum(logc, 25.0001), mid))


def simulate_once(job):
    th, p_round, share, n, boot, seed = job
    rng = np.random.default_rng(seed)
    c, (_, top), _ = LCR[0]
    xn = gb2_draw(n, th, rng)
    rounded = (rng.random(n) < p_round) & (np.floor(xn + 0.5) >= 1)
    x = np.where(rounded, np.floor(xn + 0.5), snap(xn))
    move = share / float(gb2_cdf(top, th) - gb2_cdf(c, th))
    x[(rng.random(n) < move) & (xn > c) & (xn < top)] = c
    # Values moved from just above the threshold would, in part, have been rounded to it anyway.
    truth = share - move * p_round * float(gb2_cdf(c + 0.5, th) - gb2_cdf(c, th))
    try:
        m = analyse(x, np.arange(n), LCR[:1], 0.5, boot, seed)["thresholds"][0]
    except Stop:
        return None
    covered = {k: abs(m[k] - truth) <= 1.96 * m[k + "_se"] + 1e-12 for k in ("eta_s", "eta_p")}
    return truth, m["eta_s"], m["eta_p"], covered["eta_s"], covered["eta_p"], significant(m, "delta"), m["eta_s_se"]


# ---------------------------------------------------------------- output

def pct(v):
    return f"{100 * v:.3f}%"


def show(title, r, unit="mg/L", scale=1000.0):
    print(f"\n{title}: {r['n']:,} reports, {r['systems']:,} systems; largest fit gap {pct(r['fit_gap'])}")
    if r["fit_gap"] > 0.02:
        print("  WARNING: the fitted curve misses the data by over 2 points somewhere; do not rely on this block.")
    for m in r["thresholds"]:
        print(f"  at {m['threshold'] / scale:g} {unit}: {pct(m['at_threshold'])} of reports exactly there")
        print(f"    excess rounding {pct(m['eta_s'])} (SE {pct(m['eta_s_se'])}, "
              f"{'significant' if significant(m, 'eta_s') else 'not significant'} at 5%); about "
              f"{m['eta_s'] * r['n']:.0f} reports")
        print(f"    pooled weighting {pct(m['eta_p'])}; bounds {pct(m['eta_lb'])} to {pct(m['eta_ub'])}")
        print(f"    in the roundable interval: observed {pct(m['observed_interval'])}, expected "
              f"{pct(m['model_interval'])}, difference {pct(m['delta'])} (SE {pct(m['delta_se'])})")


def wilson(k, n):
    if not n:
        return 0.0, 1.0
    p, z = k / n, 1.96
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)


def state_rounding(x, spec=LCR[0], half=0.5):
    """Of the reports that could round to a point, how many sit exactly on it: at the threshold, and pooled over
    the comparison points. Returns ((k, n), (k, n))."""
    def around(r):
        return int((np.abs(x - r) < TOL).sum()), int(((x >= r - half - TOL) & (x < r + half - TOL)).sum())

    rest = [around(r) for r in spec[2]]
    return around(spec[0]), (sum(k for k, _ in rest), sum(n for _, n in rest))


def place_state(d, state, years):
    """A state's rounding at 0.005 mg/L against its own rounding at the comparison points, beside the other states.

    The raw share at the threshold is not ranked: a state whose labs round everything would lead that list."""
    print(f"\n{state}, {years[0]}-{years[1]}, at 0.005 mg/L (EXPLORATORY: no published check). Share of nearby "
          "reports that sit exactly on the round number:")
    out = {}
    for size in SIZES:
        base = pick(d, size, years)
        (k, n), (kr, nr) = state_rounding(d["x"][base & (d["state"] == state)])
        if n < 10 or nr < 10:
            print(f"  {size}: {k} of {n} at the threshold; under 10 reports to compare, so nothing is said")
            continue
        here, others = base & (d["state"] == state), base & (d["state"] != state)
        (K, N), (KR, NR) = state_rounding(d["x"][base & (d["state"] != state)])
        a, b = wilson(k, n), wilson(kr, nr)
        # Where nearly every report is already rounded, none are left to be over-rounded and the test is blind.
        apart = "CANNOT TELL, because nearly every report here is rounded" if kr / nr > 0.9 else \
            "higher at the threshold" if a[0] > b[1] else "lower at the threshold" if a[1] < b[0] else \
            "not distinguishable"
        out[size] = {"threshold": (k, n), "elsewhere": (kr, nr), "reading": apart}
        print(f"  {size}: at 0.005 {k} of {n} ({k / n:.0%}, 95% {a[0]:.0%} to {a[1]:.0%}); at the comparison points "
              f"{kr} of {nr} ({kr / nr:.0%}, 95% {b[0]:.0%} to {b[1]:.0%}): {apart}. "
              f"Other states: {K / N:.0%} and {KR / NR:.0%}")
        lo, hi = wilson(n, int(here.sum()))
        print(f"    reports between 0.0045 and 0.0055, of all {here.sum():,} detected: {n / here.sum():.1%} "
              f"(95% {lo:.1%} to {hi:.1%}); other states {N / others.sum():.1%}")
    return out


# ---------------------------------------------------------------- commands

def cmd_lcr(a):
    d = load_lcr(a.data)
    years = (a.start, a.end)
    print(banner(tier(years, a.exclude_state)))
    print("Dropped:", ", ".join(f"{k} {v:,}" for k, v in d["dropped"].items()))
    res = {}
    for size in ([a.size] if a.size else SIZES):
        m = pick(d, size, years, exclude=a.exclude_state)
        if m.sum() < 500:
            print(f"\n{size}: only {m.sum()} reports, too few to fit")
            continue
        res[size] = analyse(d["x"][m], d["pws"][m], LCR, 0.5, a.boot)
        show(f"{size} systems, {years[0]}-{years[1]}", res[size])
    if a.state:
        res["state"] = place_state(d, a.state, years)
    print("\n" + CAVEAT)
    return res


def cmd_test(a):
    lo, hi = a.window
    half, t = a.unit / 2, a.threshold
    if not lo < t - half or not hi > t + half:
        raise Stop("--window must reach past the values that round to the threshold on both sides", EXIT_USAGE)
    if any((p + half - lo) / a.unit > TOL and (hi - p + half) / a.unit > TOL for p in a.points):
        raise Stop("a comparison point's rounding interval overlaps --window", EXIT_USAGE)
    need = [a.value_col] + ([a.cluster_col] if a.cluster_col else [])
    x, cl, skipped = [], [], 0
    for i, r in enumerate(rows(a.csv, need)):
        try:
            v = float(r[a.value_col])
        except (TypeError, ValueError):
            v = 0.0
        if not (v > 0 and math.isfinite(v)):
            skipped += 1
            continue
        x.append(v)
        cl.append(r[a.cluster_col] if a.cluster_col else i)
    if len(x) < 500:
        raise Stop(f"{len(x)} positive values; the method needs at least 500", EXIT_NODATA)
    print(banner(tier()))
    print(f"Left out {skipped} blank, non-numeric, zero or negative values.")
    # Working in rounding units makes the rounded points whole numbers whatever the data's units.
    u = a.unit
    spec = (t / u, (lo / u, hi / u), tuple(p / u for p in a.points))
    r = analyse(np.array(x) / u, np.array(cl), [spec], 0.5, a.boot)
    show(a.csv, r, "(data units)", 1 / u)
    print("\nManipulation is assumed to move values down to the threshold.", CAVEAT)
    return r


def cmd_national(a):
    d = load_lcr(a.data, PAPER_VINTAGE)
    print("Dropped:", ", ".join(f"{k} {v:,}" for k, v in d["dropped"].items()))
    res, incomplete, checks = {}, [], []
    for period, years in (("pre", (2011, 2015)), ("post", (2016, 2020))):
        for size in SIZES:
            m = pick(d, size, years)
            r = res[f"{size} {period}"] = analyse(d["x"][m], d["pws"][m], LCR, 0.5, a.boot)
            show(f"{size} systems, {years[0]}-{years[1]}", r)
            eta, se, n = PAPER[size, period]
            print(f"  published at 0.005: {eta}% (SE {se}), n {n:,}; sample size off by {100 * (r['n'] / n - 1):+.1f}%")
            if size == "large":
                continue
            if abs(r["n"] / n - 1) > 0.15:
                incomplete.append(f"{size} {period}")
            e, sig = r["thresholds"][0], significant(r["thresholds"][0], "eta_s")
            if period == "pre":
                band = {"medium": 0.52, "small": 0.17}[size]
                checks.append((f"{size} 2011-2015 within {band} of {eta}", abs(100 * e["eta_s"] - eta) <= band))
                checks.append((f"{size} 2011-2015 significant", sig))
            else:
                checks.append((f"{size} 2016-2020 not significant", not sig))
    for size in ("small", "medium"):
        m = pick(d, size, (2011, 2015), exclude="AL")
        r = res[f"{size} pre without AL"] = analyse(d["x"][m], d["pws"][m], LCR, 0.5, a.boot)
        show(f"not scored: {size} systems, 2011-2015, without Alabama", r)
    print()
    for name, ok in checks:
        print("PASS" if ok else "FAIL", name)
    verdict = "INCOMPLETE" if incomplete else "PASS" if all(ok for _, ok in checks) else "FAIL"
    if incomplete:
        print("Sample size more than 15% from the paper's:", ", ".join(incomplete))
    print("Test (A):", verdict)
    save(a.data, "validate-national", {"verdict": verdict, "checks": [[n, bool(o)] for n, o in checks], "results": res})
    return verdict


def cmd_simulate(a):
    d = load_lcr(a.data, PAPER_VINTAGE)
    m = pick(d, "medium", (2011, 2015))
    th = tuple(analyse(d["x"][m], d["pws"][m], LCR, 0.5, 0)["theta"])
    print("log parameters (a, b, p, q):", [round(t, 4) for t in th])
    ok, table = True, []
    with ProcessPoolExecutor(a.jobs, initializer=os.nice, initargs=(15,)) as pool:
        for i_s, share in enumerate((0.0, 0.025, 0.05)):
            for i_r, pr in enumerate((0.0, 0.05, 0.10)):
                number = 3 * i_s + i_r + 1
                if a.only and number != a.only:
                    continue
                jobs = [(th, pr, share, 15000, a.boot, 100_000 * (number - 1) + i) for i in range(a.runs)]
                got = [g for g in pool.map(simulate_once, jobs, chunksize=5)]
                good = np.array([g for g in got if g is not None], float)
                failed = len(got) - len(good)
                cov = good[:, 3].sum() / a.runs
                rej = good[:, 5].mean()
                passed = cov >= 0.90 and (share > 0 or rej <= 0.08)
                ok &= passed
                row = {"shifted": share, "rounding": pr, "truth": good[0, 0], "eta_s": good[:, 1].mean(),
                       "eta_p": good[:, 2].mean(), "sd": good[:, 1].std(ddof=1), "se": good[:, 6].mean(),
                       "coverage_s": cov, "coverage_p": good[:, 4].sum() / a.runs, "reject_delta": rej,
                       "failed_runs": failed, "pass": bool(passed)}
                table.append(row)
                print(f"shifted {pct(share)} rounding {pr:.0%}: true {pct(row['truth'])}, simple {pct(row['eta_s'])}, "
                      f"pooled {pct(row['eta_p'])}; coverage {cov:.1%} (pooled {row['coverage_p']:.1%}); "
                      f"interval test rejects {rej:.1%}; failed {failed}; {'PASS' if passed else 'FAIL'}", flush=True)
    verdict = "PASS" if ok else "FAIL"
    if a.runs < 500 or a.boot < 200:
        verdict = "INCOMPLETE (fewer runs than declared)"
    if a.only:
        verdict = f"INCOMPLETE (setting {a.only} of 9 alone: {verdict})"
    print("Test (B):", verdict)
    save(a.data, "validate-simulate" + (f"-{a.only}" if a.only else ""), {"verdict": verdict, "theta": th, "runs": a.runs, "table": table})
    return verdict


def save(folder, name, obj):
    path = os.path.join(folder, name + ".json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    print("wrote", path)


def cmd_health(a):
    src = RangeFile(URL)
    names = zipfile.ZipFile(io.BufferedReader(src, 1 << 16)).namelist()
    missing = [m for m in MEMBERS if m not in names]
    print(f"EPA file dated {src.modified}: " + (f"MISSING {missing}" if missing else "both tables present"))
    if missing:
        raise Stop("EPA renamed or dropped a table", EXIT_INCOMPLETE)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("health")
    q = s.add_parser("fetch")
    q.add_argument("--data", required=True)
    q.add_argument("--yes", action="store_true")
    q = s.add_parser("lcr")
    q.add_argument("--data", required=True)
    q.add_argument("--size", choices=SIZES)
    q.add_argument("--start", type=int, default=2016)
    q.add_argument("--end", type=int, default=2020)
    q.add_argument("--state", type=str.upper)
    q.add_argument("--exclude-state", type=str.upper)
    q.add_argument("--boot", type=int, default=200)
    q.add_argument("--out")
    q = s.add_parser("test")
    q.add_argument("--csv", required=True)
    q.add_argument("--value-col", required=True)
    q.add_argument("--cluster-col")
    q.add_argument("--threshold", type=float, required=True)
    q.add_argument("--unit", type=float, required=True, help="rounding step, e.g. 0.001")
    q.add_argument("--window", type=float, nargs=2, required=True, metavar=("LO", "HI"))
    q.add_argument("--points", type=float, nargs="+", required=True)
    q.add_argument("--boot", type=int, default=200)
    q.add_argument("--out")
    v = s.add_parser("validate").add_subparsers(dest="which", required=True)
    q = v.add_parser("national")
    q.add_argument("--data", required=True)
    q.add_argument("--boot", type=int, default=200)
    q = v.add_parser("simulate")
    q.add_argument("--data", required=True)
    q.add_argument("--only", type=int, choices=range(1, 10), help="run one of the nine settings, with its own seeds")
    q.add_argument("--runs", type=int, default=500)
    q.add_argument("--boot", type=int, default=200)
    q.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = p.parse_args(argv)
    try:
        if getattr(a, "boot", 200) < 50:
            raise Stop("--boot under 50 gives no usable standard error", EXIT_USAGE)
        if a.cmd == "health":
            cmd_health(a)
        elif a.cmd == "fetch":
            fetch(a.data, a.yes)
        elif a.cmd == "validate":
            verdict = (cmd_national if a.which == "national" else cmd_simulate)(a)
            return 0 if verdict == "PASS" else EXIT_FAIL if verdict == "FAIL" else EXIT_INCOMPLETE
        else:
            res = (cmd_lcr if a.cmd == "lcr" else cmd_test)(a)
            if a.out:
                with open(a.out, "w") as f:
                    name = tier((a.start, a.end), a.exclude_state) if a.cmd == "lcr" else tier()
                    json.dump({"tier": name, "tier_note": banner(name), "caveat": CAVEAT, "results": res}, f, indent=1)
        return 0
    except Stop as e:
        print("STOP:", e, file=sys.stderr)
        return e.code
    except (urllib.error.URLError, zipfile.BadZipFile, TimeoutError) as e:
        print("STOP: EPA source problem:", e, file=sys.stderr)
        return EXIT_INCOMPLETE


if __name__ == "__main__":
    sys.exit(main())
