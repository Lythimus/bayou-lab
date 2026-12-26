#!/usr/bin/env python3
"""Which permitted dischargers are likely to fail a Clean Water Act inspection, and who gets inspected.

Run through uv with the pins in SKILL.md; Validation status there says what each command may claim.
Written from the published description of Hino, Benami & Brooks (2018). None of the authors' code
(CC BY-SA) is included.
Exit: 0 ok or passed, 1 test failed, 2 usage, 3 no data, 4 download gate, 5 source changed or INCOMPLETE.
"""
import argparse
import csv
import io
import json
import math
import os
import struct
import sys
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ZIP = "https://echo.epa.gov/files/echodownloads/npdes_downloads.zip"
TABLES = {  # table: (permit id column, columns kept)
    "ICIS_FACILITIES": ("NPDES_ID", "FACILITY_UIN FACILITY_NAME CITY COUNTY_CODE GEOCODE_LATITUDE GEOCODE_LONGITUDE IMPAIRED_WATERS"),
    "ICIS_PERMITS": ("EXTERNAL_PERMIT_NMBR", "FACILITY_TYPE_INDICATOR PERMIT_TYPE_CODE MAJOR_MINOR_STATUS_FLAG PERMIT_STATUS_CODE "
                     "TOTAL_DESIGN_FLOW_NMBR ORIGINAL_ISSUE_DATE EFFECTIVE_DATE EXPIRATION_DATE TERMINATION_DATE"),
    "NPDES_SICS": ("NPDES_ID", "SIC_CODE PRIMARY_INDICATOR_FLAG"),
    "NPDES_INSPECTIONS": ("NPDES_ID", "ACTIVITY_ID ACTUAL_BEGIN_DATE ACTUAL_END_DATE STATE_EPA_FLAG"),
    "NPDES_SE_VIOLATIONS": ("NPDES_ID", "NPDES_VIOLATION_ID SINGLE_EVENT_VIOLATION_DATE"),
    "NPDES_FORMAL_ENFORCEMENT_ACTIONS": ("NPDES_ID", "ACTIVITY_ID SETTLEMENT_ENTERED_DATE"),
    "NPDES_INFORMAL_ENFORCEMENT_ACTIONS": ("NPDES_ID", "ACTIVITY_ID ACHIEVED_DATE"),
    "NPDES_QNCR_HISTORY": ("NPDES_ID", "YEARQTR HLRNC NUME90Q NUMCVDT NUMPSCH NUMD8090Q"),
}
# Tables whose record numbers date the entry: (number, event date).
DATED = {"NPDES_INSPECTIONS": ("ACTIVITY_ID", "ACTUAL_END_DATE"), "NPDES_SE_VIOLATIONS": ("NPDES_VIOLATION_ID", "SINGLE_EVENT_VIOLATION_DATE"),
         "NPDES_FORMAL_ENFORCEMENT_ACTIONS": ("ACTIVITY_ID", "SETTLEMENT_ENTERED_DATE"),
         "NPDES_INFORMAL_ENFORCEMENT_ACTIONS": ("ACTIVITY_ID", "ACHIEVED_DATE")}
LAG_DAYS = 730      # newest inspections left out of training: their violations are still being entered
HINO = "https://stacks.stanford.edu/file/hr919hp5420/"
HINO_FILES = ("fac.final.hist.Rdata", "NPDES_INSPECTIONS.csv")
CENPOP = "https://www2.census.gov/geo/docs/reference/cenpop2020/blkgrp/CenPop2020_Mean_BG{}.txt"
ACS = "https://data.census.gov/api/access/data/table?id=ACSDT5Y{}.{}&g=040XX00US{}%241500000"
FIPS = {"AL": "01", "AR": "05", "LA": "22", "MS": "28", "OK": "40", "TX": "48"}
GATE_MB = 50
SEED = 20261225
JOBS = max(1, (os.cpu_count() or 2) * 3 // 4)

# The pass rule. SKILL.md declares it; changing a number here after a run is post hoc.
A_R1, A_R4, A_MATCH = 6.5, (1.5, 2.5), 0.15
B_YEARS = (2021, 2022, 2023, 2024)
B_AUC, B_AUC_LO, B_LIFT = 0.65, 0.60, 1.75
# Outcome of the declared tests, set by hand after a run: None (not run), False or True.
VALIDATED = True  # 2026-12-25: A0, A1 passed; B passed under the amendment

LEAD = "A score is a question to ask the agency, never a violation. Check the permit's own record first."


class Stop(Exception):
    def __init__(self, msg, code):
        super().__init__(msg)
        self.code = code


def banner(state="LA"):
    if VALIDATED is None or VALIDATED is False:
        return "UNVALIDATED: the score has not passed its declared tests (SKILL.md). Not a finding."
    if state != "LA":
        return "EXPLORATORY: the forward test was run on Louisiana only. " + LEAD
    return "PUBLISHED METHOD, tested on Louisiana inspections of 2021-2024. " + LEAD


# ---------------------------------------------------------------- download

def _open(url, a=None, b=None, method="GET"):
    h = {"User-Agent": "bayou-lab-violation-risk/1"}
    if a is not None:
        h["Range"] = f"bytes={a}-{b}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=h, method=method), timeout=300)


class _Remote(io.RawIOBase):
    """Read-only seekable view of a remote file, for the zip directory."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(_open(url, method="HEAD").headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, o, w=0):
        self.pos = {0: o, 1: self.pos + o, 2: self.size + o}[w]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        d = _open(self.url, self.pos, min(self.pos + len(buf), self.size) - 1).read()
        buf[:len(d)] = d
        self.pos += len(d)
        return len(d)


def members():
    z = zipfile.ZipFile(io.BufferedReader(_Remote(ZIP), 1 << 18))
    have = {i.filename: i for i in z.infolist()}
    gone = [t for t in TABLES if t + ".csv" not in have]
    if gone:
        raise Stop(f"EPA's zip no longer holds {', '.join(gone)}", 5)
    return [have[t + ".csv"] for t in TABLES]


def _member(info, folder):
    out, tmp = folder / info.filename, folder / (info.filename + ".part")
    size = 30 + len(info.filename) + 1024 + info.compress_size
    r = _open(ZIP, info.header_offset, info.header_offset + size)
    if r.status != 206:
        raise Stop("EPA's server ignored the range request", 5)
    r.read(sum(struct.unpack("<HH", r.read(30)[26:30])))
    d, left, crc = zlib.decompressobj(-15), info.compress_size, 0
    with open(tmp, "wb") as f:
        while left:
            b = r.read(min(1 << 20, left))
            if not b:
                raise Stop(f"{info.filename}: download cut short", 5)
            left -= len(b)
            o = d.decompress(b)
            crc = zlib.crc32(o, crc)
            f.write(o)
        o = d.flush()
        crc = zlib.crc32(o, crc)
        f.write(o)
    if crc != info.CRC:
        raise Stop(f"{info.filename}: checksum mismatch", 5)
    os.replace(tmp, out)
    return info.filename


def cmd_fetch(a):
    folder = Path(a.data) / ("hino" if a.hino else "echo")
    if a.hino:
        todo = [(f, int(_open(HINO + f, method="HEAD").headers["Content-Length"])) for f in HINO_FILES]
    else:
        todo = [(i, i.compress_size) for i in members()]
    mb = sum(s for _, s in todo) / 1e6
    print(f"{len(todo)} files, {mb:.0f} MB to download into {folder}")
    if mb > GATE_MB and not a.yes:
        raise Stop(f"over {GATE_MB} MB: get the user's agreement to the size, then add --yes", 4)
    folder.mkdir(parents=True, exist_ok=True)

    def plain(f):
        with _open(HINO + f) as r, open(folder / (f + ".part"), "wb") as o:
            while b := r.read(1 << 20):
                o.write(b)
        os.replace(folder / (f + ".part"), folder / f)
        return f
    with ThreadPoolExecutor(4) as ex:
        for n in ex.map(plain if a.hino else lambda i: _member(i, folder), [t for t, _ in todo]):
            print("got", n, flush=True)
    if not a.hino:
        d = todo[0][0].date_time
        (folder / "DATE.txt").write_text("%04d-%02d-%02d" % d[:3])
        print("EPA file date", "%04d-%02d-%02d" % d[:3])


def cmd_health(a):
    ms = members()
    print(f"EPA discharge-permit zip: {len(ms)} tables, {sum(i.compress_size for i in ms) / 1e6:.0f} MB, dated "
          + "%04d-%02d-%02d" % ms[0].date_time[:3])
    for f in HINO_FILES:
        print("Stanford", f, _open(HINO + f, method="HEAD").status)
    print("Census block-group centres", _open(CENPOP.format("22"), method="HEAD").status)


# ---------------------------------------------------------------- one state's tables

def _subset(src, dst, idcol, cols, state):
    tmp = Path(str(dst) + ".part")
    with open(src, encoding="utf-8", errors="replace", newline="") as f, open(tmp, "w", encoding="utf-8", newline="") as o:
        r = csv.reader(f)
        head = next(r)
        missing = [c for c in [idcol, *cols] if c not in head]
        if missing:
            raise Stop(f"{Path(src).name}: columns gone: {', '.join(missing)}", 5)
        k = head.index(idcol)
        pick = [head.index(c) for c in cols]
        w = csv.writer(o)
        w.writerow(["npdes", *cols])
        for row in r:
            if row[k][:2] == state:
                w.writerow([row[k], *(row[j] for j in pick)])
    os.replace(tmp, dst)


def _day(s):
    """Dates as whole days since 1970; missing or unreadable is NaN."""
    d = pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")
    return (d - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)


def entered(number, day_):
    """Estimated entry day of each record. Numbers are issued in time order within a two-digit prefix, and a
    record cannot be entered before its event, so the newest event dates among earlier numbers bound it from below."""
    number = pd.Series(number, dtype=str).reset_index(drop=True)
    d = pd.Series(np.asarray(day_, float))
    d = d.where(d <= day(pd.Timestamp.today()))          # typing errors in the future
    out = d.copy()
    n = pd.to_numeric(number, errors="coerce")
    for _, i in n[n.notna() & d.notna()].groupby([number.str.len(), number.str[:2]]).groups.items():
        o = n[i].sort_values().index
        if len(o) >= 301:
            out[o] = np.maximum(d[o], d[o].rolling(301, center=True, min_periods=1).quantile(0.98).cummax())
    return out.to_numpy()


def _extract(echo, sub, table, state):
    idcol, cols = TABLES[table][0], TABLES[table][1].split()
    dst = sub / f"{table}.csv"
    if table not in DATED:
        return _subset(echo / f"{table}.csv", dst, idcol, cols, state)
    num, date = DATED[table]                             # the numbering is national, so date it before cutting to one state
    head = pd.read_csv(echo / f"{table}.csv", nrows=0).columns
    missing = [c for c in [idcol, *cols] if c not in head]
    if missing:
        raise Stop(f"{table}: columns gone: {', '.join(missing)}", 5)
    t = pd.read_csv(echo / f"{table}.csv", dtype=str, usecols=[idcol, *cols], encoding_errors="replace").rename(columns={idcol: "npdes"})
    t["entered"] = entered(t[num], _day(t[date]))
    tmp = Path(str(dst) + ".part")
    t[t.npdes.str[:2] == state].to_csv(tmp, index=False)
    os.replace(tmp, dst)


def day(text):
    return (pd.Timestamp(text) - pd.Timestamp("1970-01-01")).days


def quarter_end(yq):
    """Last day of an EPA fiscal quarter such as 20241 (October-December 2023)."""
    y, q = int(yq) // 10, int(yq) % 10
    end = {1: f"{y - 1}-12-31", 2: f"{y}-03-31", 3: f"{y}-06-30", 4: f"{y}-09-30"}[q]
    return day(end)


class Events:
    """Dated rows per permit; count(p, t, w) sums a weight over days t-w <= d < t."""
    SPAN = 100_000

    def __init__(self, permits, days, weights=None):
        ok = np.isfinite(days) & (permits >= 0) & (days > 0)
        key = permits[ok].astype(np.int64) * self.SPAN + days[ok].astype(np.int64)
        order = np.argsort(key, kind="stable")
        self.key = key[order]
        w = np.ones(len(key)) if weights is None else np.nan_to_num(np.asarray(weights, float)[ok])
        self.cum = np.concatenate([[0.0], np.cumsum(w[order])])

    def count(self, p, t, window=None):
        p, t = np.asarray(p, np.int64), np.asarray(t, np.int64)
        hi = np.searchsorted(self.key, p * self.SPAN + t)
        lo_day = np.zeros_like(t) if window is None else np.maximum(t - window, 0)
        return self.cum[hi] - self.cum[np.searchsorted(self.key, p * self.SPAN + lo_day)]

    def since(self, p, t):
        """Days since the last event before t; NaN if none."""
        p, t = np.asarray(p, np.int64), np.asarray(t, np.int64)
        i = np.searchsorted(self.key, p * self.SPAN + t) - 1
        k = self.key[np.maximum(i, 0)] if len(self.key) else np.full(len(p), -1)
        return np.where((i >= 0) & (k // self.SPAN == p), t - k % self.SPAN, np.nan)


def permit_class(n):
    """Kind of permit, from a Louisiana permit number; other states differ only by letter 3."""
    if n[2:3] == "G":
        return "general_sewage" if n[:2] == "LA" and n[3:5] in ("53", "54", "56", "57") else "general_other"
    return {"R": "stormwater", "0": "individual"}.get(n[2:3], "other")


SIC_DIVISION = [(0, 9, "farm"), (10, 14, "mining"), (15, 17, "construction"), (20, 39, "manufacturing"), (40, 49, "utility"),
                (50, 51, "wholesale"), (52, 59, "retail"), (60, 67, "finance"), (70, 89, "services"), (90, 99, "public")]


class State:
    """One state's permits, inspections and history, with features as they stood on any date."""

    def __init__(self, data, state):
        echo, sub = Path(data) / "echo", Path(data) / f"state_{state}"
        if not echo.is_dir():
            raise Stop(f"{echo} not found; run fetch first", 3)
        sub.mkdir(exist_ok=True)
        todo = [t for t in TABLES if not (sub / f"{t}.csv").exists()
                or (sub / f"{t}.csv").stat().st_mtime < (echo / f"{t}.csv").stat().st_mtime]
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda t: _extract(echo, sub, t, state), todo))
        d = {t: pd.read_csv(sub / f"{t}.csv", dtype=str) for t in TABLES}
        for t in DATED:
            d[t]["entered"] = pd.to_numeric(d[t].entered)
        stamp = echo / "DATE.txt"
        self.state, self.date = state, stamp.read_text().strip() if stamp.exists() else "unknown"

        v = d["ICIS_PERMITS"]
        # "Unpermitted facility" numbers are opened because of a problem; they are not permits.
        v = v[(v.PERMIT_TYPE_CODE != "UFT") & (v.npdes.str[2] != "U")].copy()
        if v.empty:
            raise Stop(f"no permits for {state}", 3)
        for c in ("ORIGINAL_ISSUE_DATE", "EFFECTIVE_DATE", "EXPIRATION_DATE", "TERMINATION_DATE"):
            v[c] = _day(v[c])
        v = v[v.EFFECTIVE_DATE.notna()].sort_values(["npdes", "EFFECTIVE_DATE"])
        self.ids = pd.Index(v.npdes.unique())
        v["p"] = self.ids.get_indexer(v.npdes)
        self.versions = v.reset_index(drop=True)
        self.vkey = (v.p.to_numpy(np.int64) * Events.SPAN + np.maximum(v.EFFECTIVE_DATE.to_numpy(), 0).astype(np.int64))
        self.vfirst = np.searchsorted(self.versions.p.to_numpy(), np.arange(len(self.ids)))
        self.vlast = np.searchsorted(self.versions.p.to_numpy(), np.arange(len(self.ids)), side="right") - 1

        f = d["ICIS_FACILITIES"].drop_duplicates("npdes").set_index("npdes").reindex(self.ids)
        self.fac = pd.DataFrame({"name": f.FACILITY_NAME, "city": f.CITY, "county": f.COUNTY_CODE,
                                 "lat": pd.to_numeric(f.GEOCODE_LATITUDE, errors="coerce"),
                                 "lon": pd.to_numeric(f.GEOCODE_LONGITUDE, errors="coerce")})
        self.impaired = f.IMPAIRED_WATERS.notna().to_numpy(float)
        s = d["NPDES_SICS"].sort_values("PRIMARY_INDICATOR_FLAG", ascending=False).drop_duplicates("npdes").set_index("npdes")
        two = pd.to_numeric(s.SIC_CODE.reindex(self.ids).str.zfill(4).str[:2], errors="coerce").to_numpy()
        self.sic = np.full(len(self.ids), "none", object)
        for lo, hi, name in SIC_DIVISION:
            self.sic[(two >= lo) & (two <= hi)] = name
        self.cls = np.array([permit_class(n) for n in self.ids], object)

        sev = d["NPDES_SE_VIOLATIONS"]
        sev = sev.assign(p=self.ids.get_indexer(sev.npdes), d=_day(sev.SINGLE_EVENT_VIOLATION_DATE)).dropna(subset=["d"])
        sev = sev[sev.p >= 0]
        i = d["NPDES_INSPECTIONS"]
        i = i.assign(p=self.ids.get_indexer(i.npdes), d=_day(i.ACTUAL_END_DATE), b=_day(i.ACTUAL_BEGIN_DATE))
        i = i[(i.p >= 0) & i.d.notna()].copy()
        # A failed inspection has a violation dated to its first or last day; `known` is when that was entered.
        known = sev.groupby(["p", "d"]).entered.min()
        at = lambda day_: known.reindex(pd.MultiIndex.from_arrays([i.p, day_])).to_numpy()
        i["known"] = np.fmin(at(i.d), at(i.b))
        i["d"] = np.fmin(i.d, i.b)                       # history stops at the first day
        self.insp = i.groupby(["p", "d"], as_index=False).agg(known=("known", "min"), entered=("entered", "min"))
        self.insp["fail"] = self.insp.known.notna()
        self.insp = self.insp.sort_values(["d", "p"]).reset_index(drop=True)

        q = d["NPDES_QNCR_HISTORY"]
        q = q.assign(p=self.ids.get_indexer(q.npdes))
        q = q[(q.p >= 0) & q.YEARQTR.str.fullmatch(r"\d{4}[1-4]")]
        ends = {k: quarter_end(k) for k in q.YEARQTR.unique()}
        self.q = pd.DataFrame({"p": q.p, "end": q.YEARQTR.map(ends).astype(float),
                               **{c: pd.to_numeric(q[c], errors="coerce").fillna(0)
                                  for c in ("NUME90Q", "NUMCVDT", "NUMPSCH", "NUMD8090Q")}})
        ev = lambda t, c="entered": Events(t.p.to_numpy(), t[c].to_numpy(float))
        en = lambda t: d[t].assign(p=self.ids.get_indexer(d[t].npdes))
        self.visits = ev(self.insp, "d")                 # by true date: for reporting, never a predictor
        self.e = {"insp": ev(self.insp), "fail": ev(self.insp, "known"), "sev": ev(sev),
                  "formal": ev(en("NPDES_FORMAL_ENFORCEMENT_ACTIONS")),
                  "informal": ev(en("NPDES_INFORMAL_ENFORCEMENT_ACTIONS"))}
        # A quarter counts as known 45 days after it ends.
        known = self.q.end.to_numpy() + 45
        self.eq = {c: Events(self.q.p.to_numpy(), known, self.q[c]) for c in ("NUME90Q", "NUMCVDT", "NUMPSCH", "NUMD8090Q")}

    def version_at(self, p, t):
        """Row of the permit version in force at t; the first version if t is earlier."""
        i = np.searchsorted(self.vkey, np.asarray(p, np.int64) * Events.SPAN + np.asarray(t, np.int64), side="right") - 1
        return np.maximum(i, self.vfirst[p])

    def active(self, t):
        """Permits in force on day t: started, not terminated, and not expired without renewal."""
        p = np.arange(len(self.ids))
        i = self.version_at(p, np.full(len(p), t))
        v = self.versions.iloc[i]
        later = i < self.vlast
        term, exp = v.TERMINATION_DATE.to_numpy(), v.EXPIRATION_DATE.to_numpy()
        return p[(v.EFFECTIVE_DATE.to_numpy() <= t) & ~(term <= t)
                 & (~(exp < t) | (v.PERMIT_STATUS_CODE.to_numpy() == "ADC") | later)]

    def features(self, p, t):
        """Predictors from records entered before day t. No location and nothing about who lives nearby."""
        p, t = np.asarray(p, np.int64), np.asarray(t, np.int64)
        v = self.versions.iloc[self.version_at(p, t)]
        x = {"major": (v.MAJOR_MINOR_STATUS_FLAG == "M").to_numpy(float),
             "public_sewer": (v.FACILITY_TYPE_INDICATOR == "POTW").to_numpy(float),
             "flow": pd.to_numeric(v.TOTAL_DESIGN_FLOW_NMBR, errors="coerce").to_numpy(),
             "permit_age": t - v.ORIGINAL_ISSUE_DATE.to_numpy(),
             "past_expiry": t - v.EXPIRATION_DATE.to_numpy(),
             "impaired_water": self.impaired[p]}
        for k in ("individual", "general_sewage", "general_other", "stormwater", "other"):
            x["class_" + k] = (self.cls[p] == k).astype(float)
        for *_, k in SIC_DIVISION:
            x["sic_" + k] = (self.sic[p] == k).astype(float)
        for k, w in (("1y", 365), ("2y", 730), ("5y", 1826)):
            x["insp_" + k] = self.e["insp"].count(p, t, w)
        x["insp_since"] = self.e["insp"].since(p, t)
        x["fail_5y"] = self.e["fail"].count(p, t, 1826)
        x["fail_since"] = self.e["fail"].since(p, t)
        with np.errstate(invalid="ignore", divide="ignore"):
            x["fail_share"] = np.where(x["insp_5y"] > 0, np.minimum(x["fail_5y"] / x["insp_5y"], 1), np.nan)
        x["sev_5y"] = self.e["sev"].count(p, t, 1826)
        for k in ("formal", "informal"):
            x[k + "_5y"] = self.e[k].count(p, t, 1826)
        for c, e in self.eq.items():
            x[c + "_1y"], x[c + "_3y"] = e.count(p, t, 365), e.count(p, t, 1096)
        return pd.DataFrame(x)

    def training(self, before, since="2012-01-01"):
        """Inspections old enough to have their violations entered, labelled as the file stood on day `before`."""
        i = self.insp[(self.insp.d < before - LAG_DAYS) & (self.insp.d >= day(since))]
        i = i.assign(fail=i.known < before)
        return i, self.features(i.p, i.d)


def forest(kind, trees, seed, leaf=5):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    cls = RandomForestClassifier if kind == "class" else RandomForestRegressor
    return cls(trees, min_samples_leaf=leaf, max_features="sqrt" if kind == "class" else 1 / 3, n_jobs=JOBS, random_state=seed)


def auc(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    return (rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else float("nan")


def top_tenth(s, rng):
    """The highest-scored tenth, ties broken at random."""
    k = max(1, round(len(s) / 10))
    return np.lexsort((rng.random(len(s)), -np.asarray(s)))[:k]


# ---------------------------------------------------------------- score

def cmd_score(a):
    st = State(a.data, a.state)
    t = day(a.as_of or st.date)
    tr, x = st.training(t)
    p = st.active(t)
    z = st.features(p, np.full(len(p), t))
    m = forest("class", 500, SEED).fit(x, tr.fail)
    s = m.predict_proba(z)[:, 1]
    rng = np.random.default_rng(SEED)
    groups = tr.groupby("p").indices
    keys = list(groups)
    draws = []
    for k in range(a.refits):
        idx = np.concatenate([groups[keys[j]] for j in rng.integers(len(keys), size=len(keys))])
        draws.append(forest("class", 100, k).fit(x.iloc[idx], tr.fail.iloc[idx]).predict_proba(z)[:, 1])
    lo, hi = np.percentile(draws, [5, 95], axis=0)
    since = st.visits.since(p, np.full(len(p), t))
    out = pd.DataFrame({"npdes": st.ids[p], "name": st.fac.name.to_numpy()[p], "city": st.fac.city.to_numpy()[p],
                        "county": st.fac.county.to_numpy()[p], "class": st.cls[p], "major": z.major.astype(int),
                        "score": s.round(3), "low": lo.round(3), "high": hi.round(3),
                        "years_since_inspection": (since / 365.25).round(1), "failed_inspections_5y": z.fail_5y.astype(int),
                        "limit_exceedances_3y": z.NUME90Q_3y.astype(int)})
    out["top_tenth"] = 0
    out.loc[top_tenth(s, rng), "top_tenth"] = 1
    out = out.sort_values("score", ascending=False)
    print(banner(a.state))
    print(f"{a.state}: {len(p):,} permits in force on {a.as_of or st.date}, scored by {len(tr):,} past inspections "
          f"({tr.fail.mean():.1%} failed). EPA file {st.date}.")
    gap = out[(out.top_tenth == 1) & ~(out.years_since_inspection < a.years)]
    if a.county:
        gap = gap[gap.county.isin([c.strip().upper() for c in a.county.split(",")])]
    print(f"Top-scored tenth with no recorded inspection in {a.years} years: {len(gap):,}"
          + (f" in {a.county}" if a.county else f" of {int(out.top_tenth.sum()):,}"))
    print(gap.head(a.top).drop(columns=["top_tenth", "city"]).to_string(index=False))
    if a.out:
        out.insert(0, "tier", banner(a.state).split(":")[0].split(",")[0])
        out.to_csv(a.out, index=False)
        print("wrote", a.out)


# ---------------------------------------------------------------- who lives nearby

def neighbours(data, state):
    """Block groups with population centre, population, people of color and low-income counts."""
    if state not in FIPS:
        raise Stop(f"no census code here for {state}; add it to FIPS", 2)
    f = Path(data) / f"state_{state}" / "blockgroups.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"geoid": str})
    c = pd.read_csv(io.StringIO(_open(CENPOP.format(FIPS[state])).read().decode("utf-8-sig")), dtype=str)
    c["geoid"] = c.STATEFP + c.COUNTYFP + c.TRACTCE + c.BLKGRPCE
    c = c.set_index("geoid")[["LATITUDE", "LONGITUDE"]].astype(float)
    for year in range(pd.Timestamp.today().year - 1, pd.Timestamp.today().year - 5, -1):
        got = {}
        for t in ("B03002", "C17002"):
            try:
                body = json.load(_open(ACS.format(year, t, FIPS[state]))).get("response") or {}
            except Exception:  # an unreleased year answers with an error
                break
            if not body.get("data"):
                break
            r = pd.DataFrame(body["data"][1:], columns=body["data"][0])
            got[t] = r.set_index(r.GEO_ID.str.split("US").str[1])
        if len(got) == 2:
            break
    else:
        raise Stop("no ACS 5-year release answered", 5)
    n = lambda t, k: pd.to_numeric(got[t][f"{t}_{k:03d}E"], errors="coerce").clip(lower=0)
    b = pd.DataFrame({"pop": n("B03002", 1), "poc": n("B03002", 1) - n("B03002", 3), "pov_n": n("C17002", 1),
                      "low": sum(n("C17002", k) for k in range(2, 8))}).join(c, how="inner").rename_axis("geoid").reset_index()
    b["acs"] = year
    b.to_csv(f, index=False)
    return b


def around(lat, lon, b, miles=1.0):
    """People-of-color and low-income share of block groups centred within `miles`, else of the nearest one."""
    from scipy.spatial import cKDTree
    k = np.cos(np.radians(np.nanmean(b.LATITUDE)))
    xy = lambda la, lo: np.column_stack([np.asarray(la) * 69.05, np.asarray(lo) * 69.17 * k])
    b = b[b["pop"] > 0].reset_index(drop=True)
    tree = cKDTree(xy(b.LATITUDE, b.LONGITUDE))
    pt = xy(lat, lon)
    near = tree.query(pt)[1]
    v = b[["pop", "poc", "pov_n", "low"]].to_numpy(float)
    out = np.array([v[h if h else [n]].sum(axis=0) for h, n in zip(tree.query_ball_point(pt, miles), near)])
    with np.errstate(invalid="ignore", divide="ignore"):
        return out[:, 1] / out[:, 0], out[:, 3] / out[:, 2], out[:, 0]


def logit(x, y, ridge=1e-6, steps=50):
    """Logistic regression by Newton's method; x includes its own constant."""
    b = np.zeros(x.shape[1])
    for _ in range(steps):
        m = 1 / (1 + np.exp(-np.clip(x @ b, -30, 30)))
        g = np.linalg.solve((x * (m * (1 - m))[:, None]).T @ x + ridge * np.eye(len(b)), x.T @ (y - m) - ridge * b)
        b += g
        if np.abs(g).max() < 1e-8:
            break
    return b


def dummies(k):
    return np.column_stack([k == u for u in np.unique(k)[1:]] or [np.empty((len(k), 0))]).astype(float)


def cmd_audit(a):
    st = State(a.data, a.state)
    t0, t1 = day(a.start), day(a.end) + 1
    tr, x = st.training(t0)
    p = st.active(t0)
    s = forest("class", 500, SEED).fit(x, tr.fail).predict_proba(st.features(p, np.full(len(p), t0)))[:, 1]
    n = len(p)
    ok = st.fac.lat.notna().to_numpy()[p] & st.fac.lon.notna().to_numpy()[p]
    p, s = p[ok], s[ok]
    b = neighbours(a.data, a.state)
    poc, low, pop = around(st.fac.lat.to_numpy()[p], st.fac.lon.to_numpy()[p], b)
    keep = np.isfinite(poc) & np.isfinite(low)
    p, s, poc, low, pop = p[keep], s[keep], poc[keep], low[keep], pop[keep]
    seen = st.visits.count(p, np.full(len(p), t1), t1 - t0) > 0
    rank = pd.Series(s).rank(method="first").to_numpy()
    tenth = np.ceil(rank / len(s) * 10).astype(int)
    major = (st.versions.iloc[st.version_at(p, np.full(len(p), t0))].MAJOR_MINOR_STATUS_FLAG == "M").to_numpy(float)
    county = st.fac.county.fillna("?").to_numpy()[p]
    cls = st.cls[p]
    print("EXPLORATORY: no published result checks this audit. " + ("" if VALIDATED else banner(a.state)))
    print(f"{a.state}: {n:,} permits in force on {a.start}; {len(p):,} with coordinates. Score uses records before that date; "
          f"inspected means any recorded inspection {a.start} to {a.end}. ACS {int(b.acs.iloc[0])} five-year, 1 mile.")
    d = pd.DataFrame({"seen": seen, "tenth": tenth, "poc": poc, "low": low, "cls": cls, "s": s})
    print("\nBy risk tenth (10 = highest score)")
    print(d.groupby("tenth").agg(permits=("seen", "size"), inspected=("seen", "mean"), score=("s", "mean"),
                                 poc=("poc", "mean")).round(3).to_string())
    d["poc_quarter"] = pd.qcut(d.poc.rank(method="first"), 4, labels=[1, 2, 3, 4])
    print("\nBy share of people of color nearby (4 = highest quarter)")
    print(d.groupby("poc_quarter", observed=True).agg(permits=("seen", "size"), poc=("poc", "mean"), score=("s", "mean"),
                                                       inspected=("seen", "mean")).round(3).to_string())
    print("\nTop three risk tenths only")
    print(d[d.tenth >= 8].groupby("poc_quarter", observed=True).agg(permits=("seen", "size"),
                                                                    inspected=("seen", "mean")).round(3).to_string())
    print("\nBy permit class")
    print(d.groupby("cls").agg(permits=("seen", "size"), inspected=("seen", "mean"), score=("s", "mean"),
                               poc=("poc", "mean")).round(3).to_string())
    X = np.column_stack([np.ones(len(p)), poc * 10, low * 10, np.log1p(pop), major, dummies(tenth), dummies(cls)])
    fit = logit(X, seen.astype(float))
    rng = np.random.default_rng(SEED)
    groups = list(pd.Series(county).groupby(county).indices.values())
    draws = []
    for _ in range(a.draws):
        i = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        draws.append(logit(X[i], seen[i].astype(float))[1:3])
    lo, hi = np.exp(np.percentile(draws, [2.5, 97.5], axis=0))
    print("\nOdds of being inspected, holding risk tenth, permit class, major status and population nearby equal")
    for j, name in ((0, "10 points more people of color"), (1, "10 points more low-income people")):
        print(f"  {name}: x{math.exp(fit[j + 1]):.3f} (95% {lo[j]:.3f} to {hi[j]:.3f}, parishes or counties resampled)")


def cmd_compare(a):
    """Whether-it-exceeds against how-many-exceedances, after Benami et al. (2021)."""
    st = State(a.data, a.state)
    b = neighbours(a.data, a.state)

    def year(y):
        t = day(f"{y}-01-01")
        q = st.q[(st.q.end >= t) & (st.q.end < day(f"{y + 1}-01-01"))]
        g = q.groupby("p").NUME90Q.sum()
        p = np.intersect1d(st.active(t), g.index.to_numpy())
        return p, st.features(p, np.full(len(p), t)), g.reindex(p).to_numpy()
    _, x, c = year(a.year - 1)
    p, z, truth = year(a.year)
    cap = np.percentile(c, 99)
    s_any = forest("class", 500, SEED).fit(x, c > 0).predict_proba(z)[:, 1]
    s_num = forest("reg", 500, SEED).fit(x, np.minimum(c, cap)).predict(z)
    ok = st.fac.lat.notna().to_numpy()[p]
    poc, low = np.full(len(p), np.nan), np.full(len(p), np.nan)
    poc[ok], low[ok], _ = around(st.fac.lat.to_numpy()[p][ok], st.fac.lon.to_numpy()[p][ok], b)
    print("EXPLORATORY: reported, not scored (SKILL.md, test C).")
    print(f"{a.state} {a.year}: {len(p):,} permits with quarterly records, {(truth > 0).mean():.1%} exceeded a limit. "
          f"AUC for any exceedance {auc(truth > 0, s_any):.3f}.")
    rng = np.random.default_rng(SEED)
    rows = {"all permits": np.arange(len(p)), "top tenth, whether": top_tenth(s_any, rng), "top tenth, how many": top_tenth(s_num, rng)}
    print(pd.DataFrame({k: {"permits": len(i), "exceeded": (truth[i] > 0).mean(), "share of exceedances": truth[i].sum() / truth.sum(),
                            "people of color nearby": np.nanmean(poc[i]), "low income nearby": np.nanmean(low[i])}
                        for k, i in rows.items()}).T.round(3).to_string())
    both = len(np.intersect1d(rows["top tenth, whether"], rows["top tenth, how many"])) / len(rows["top tenth, whether"])
    print(f"Overlap of the two lists: {both:.0%}")


# ---------------------------------------------------------------- validation

def bins(score):
    return np.minimum((np.asarray(score) / 0.05).astype(int), 19)


def reallocate(f, rng, floor=0.01):
    """Expected failure rate of each reallocation. `f` has state, major, rate (calibrated), score, budget by state."""
    f = f.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    budget = f.attrs["budget"]
    total = sum(budget.values())
    rate, major, st = f.rate.to_numpy(), f.major.to_numpy(bool), f.state.to_numpy()
    out = {"R1 national": rate[:total].mean()}
    pick2, pick4 = np.zeros(len(f), bool), np.zeros(len(f), bool)
    for s, n in budget.items():
        i = np.flatnonzero(st == s)
        pick2[i[:n]] = True
        big, small = i[major[i]], i[~major[i]]
        got = rng.choice(big, min(n, round(len(big) / 2), len(big)), replace=False)
        got = np.concatenate([got, rng.choice(small, min(n - len(got), round(len(small) * floor)), replace=False)])
        pick4[got.astype(int)] = True
        rest = i[~pick4[i]]
        pick4[rest[:max(0, n - len(got))]] = True
    out["R2 state budgets"] = rate[pick2].mean()
    pick3 = np.zeros(len(f), bool)
    pick3[rng.choice(len(f), round(len(f) * floor), replace=False)] = True
    pick3[np.flatnonzero(~pick3)[:total - pick3.sum()]] = True
    out["R3 national, random minimum"] = rate[pick3].mean()
    out["R4 state, majors, random minimum"] = rate[pick4].mean()
    return out


HINO_X = ("FAC_CHESAPEAKE_BAY_FLG FAC_INDIAN_CNTRY_FLG FAC_US_MEX_BORDER_FLG FAC_FEDERAL_FLG FAC_PERCENT_MINORITY FAC_POP_DEN "
          "AIR_FLAG SDWIS_FLAG RCRA_FLAG TRI_FLAG GHG_FLAG FAC_IMP_WATER_FLG EJSCREEN_FLAG_US multiple_IDs n_IDs SIC_AG_f SIC_MINE_f "
          "SIC_CONS_f SIC_MANU_f SIC_UTIL_f SIC_WHOL_f SIC_RETA_f SIC_FINA_f SIC_SERV_f SIC_PUBL_f num.facilities.cty "
          "num.facilities.st PERMIT_MAJOR PERMIT_MINOR time.since.insp prox.1yr prox.2yr prox.5yr").split()


def validate_hino(a):
    import pyreadr
    folder = Path(a.data) / "hino"
    if not folder.is_dir():
        raise Stop("run fetch --hino first", 3)
    d = pyreadr.read_r(str(folder / HINO_FILES[0]))["fac.final.hist"]
    rng = np.random.default_rng(SEED)
    d = d.iloc[rng.permutation(len(d))]
    ins = d.cat == "INS"
    d = pd.concat([d[ins].drop_duplicates("REGISTRY_ID"), d[~ins]])       # one inspection at random per facility
    ins = (d.cat == "INS").to_numpy()
    y = d.X1.notna().to_numpy(float)
    since = pd.to_numeric(d["time.since.insp"], errors="coerce")
    d["time.since.insp"] = since.where(since != 99999)
    d["time.since.insp"] = d["time.since.insp"].fillna(d.loc[ins, "time.since.insp"].median())
    x = pd.get_dummies(d[["FAC_STATE", "Party", *HINO_X]].astype({"FAC_STATE": str, "Party": str}), dtype=float)
    fold = rng.integers(5, size=len(d))
    score = np.zeros(len(d))
    for k in range(5):
        m = forest("reg", 200, k).fit(x[ins & (fold != k)], y[ins & (fold != k)])
        score[fold == k] = m.predict(x[fold == k])
    g = pd.Series(y[ins]).groupby(bins(score[ins])).mean()
    v = pd.read_csv(folder / HINO_FILES[1], dtype=str, usecols=["REGISTRY_ID", "ACTUAL_END_DATE"])
    v["year"] = pd.to_numeric(v.ACTUAL_END_DATE.str[-4:], errors="coerce")
    v = v[v.year.between(2012, 2016)].drop_duplicates(["REGISTRY_ID", "year"])
    state = d.set_index("REGISTRY_ID").FAC_STATE.astype(str)
    v["state"] = v.REGISTRY_ID.map(state)
    f = pd.DataFrame({"state": d.FAC_STATE.astype(str).to_numpy(), "major": d.PERMIT_MAJOR.astype(bool).to_numpy(), "score": score,
                      "rate": g.reindex(range(20)).ffill().to_numpy()[bins(score)]})
    f.attrs["budget"] = {s: round(n / 5) for s, n in v.groupby("state").size().items()}
    base = y[ins].mean()
    print(f"{ins.sum():,} inspected and {(~ins).sum():,} other facilities; base failure rate {base:.4f}; "
          f"{sum(f.attrs['budget'].values()):,} inspections a year; AUC {auc(y[ins], score[ins]):.3f}")
    res = {k: r / base for k, r in reallocate(f, rng).items()}
    for k, r in res.items():
        print(f"  {k}: {r:.2f} times the base rate")
    r1, r4 = res["R1 national"], res["R4 state, majors, random minimum"]
    ok = [("R1 at least 6.5", r1 >= A_R1), ("R4 between 1.5 and 2.5", A_R4[0] <= r4 <= A_R4[1])]
    if a.reference:
        for name, mine, ref in zip(("R1", "R4"), (r1, r4), a.reference):
            ok.append((f"{name} within 15% of the authors' script ({ref:.2f})", abs(mine / ref - 1) <= A_MATCH))
    else:
        print("  no --reference R1 R4 given: the comparison with the authors' script was not made")
    return ok


def validate_forward(a):
    st = State(a.data, "LA")
    parts = []
    for y in B_YEARS:
        t = day(f"{y}-01-01")
        tr, x = st.training(t)
        te = st.insp[(st.insp.d >= t) & (st.insp.d < day(f"{y + 1}-01-01"))]
        z = st.features(te.p, te.d)
        s = forest("class", 500, SEED).fit(x, tr.fail).predict_proba(z)[:, 1]
        parts.append(pd.DataFrame({"year": y, "p": te.p.to_numpy(), "fail": te.fail.to_numpy(), "s": s, "rule": z.sev_5y.to_numpy()}))
        print(f"  {y}: trained on {len(tr):,}, scored {len(te):,}, failed {te.fail.mean():.1%}, AUC {auc(te.fail, s):.3f}", flush=True)
    d = pd.concat(parts, ignore_index=True)
    rng = np.random.default_rng(SEED)
    full, rule = auc(d.fail, d.s), auc(d.fail, d.rule)
    top = np.concatenate([g.index.to_numpy()[top_tenth(g.s, rng)] for _, g in d.groupby("year")])
    lift = d.fail[top].mean() / d.fail.mean()
    groups = list(d.groupby("p").indices.values())
    boot = []
    for _ in range(1000):
        i = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        boot.append(auc(d.fail.to_numpy()[i], d.s.to_numpy()[i]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"  pooled: {len(d):,} inspections of {len(groups):,} permits, AUC {full:.3f} (95% {lo:.3f} to {hi:.3f}); "
          f"one-line rule {rule:.3f}; top tenth fails {d.fail[top].mean():.1%} against {d.fail.mean():.1%}, {lift:.2f} times")
    return [("AUC at least 0.65", full >= B_AUC), ("lower end above 0.60", lo > B_AUC_LO),
            ("top tenth at least 1.75 times", lift >= B_LIFT), ("AUC above the one-line rule", full > rule)]


def cmd_validate(a):
    ok = {"hino": validate_hino, "forward": validate_forward}[a.test](a)
    for name, good in ok:
        print(("PASS " if good else "FAIL ") + name)
    if a.test == "hino" and not a.reference:
        raise Stop("INCOMPLETE: test (A1) needs --reference", 5)
    return 0 if all(g for _, g in ok) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("health")
    for c in ("fetch", "score", "audit", "compare", "validate"):
        s = sp.add_parser(c)
        s.add_argument("--data", required=True, help="folder for EPA's tables")
        if c in ("score", "audit", "compare"):
            s.add_argument("--state", default="LA", type=str.upper)
        if c == "fetch":
            s.add_argument("--hino", action="store_true", help="the study's own files, for validate hino")
            s.add_argument("--yes", action="store_true", help="the user agreed to the printed size")
        if c == "score":
            s.add_argument("--as-of", help="YYYY-MM-DD; default the EPA file date")
            s.add_argument("--years", type=float, default=5, help="list top permits not inspected for this long")
            s.add_argument("--county", help="county codes, e.g. LA089,LA093,LA095")
            s.add_argument("--top", type=int, default=25)
            s.add_argument("--refits", type=int, default=50)
            s.add_argument("--out")
        if c == "audit":
            s.add_argument("--start", default="2020-01-01")
            s.add_argument("--end", default="2024-12-31")
            s.add_argument("--draws", type=int, default=500)
        if c == "compare":
            s.add_argument("--year", type=int, default=2024)
        if c == "validate":
            s.add_argument("test", choices=("hino", "forward"))
            s.add_argument("--reference", nargs=2, type=float, metavar=("R1", "R4"), help="the authors' script's multipliers")
    a = ap.parse_args(argv)
    try:
        return globals()["cmd_" + a.cmd](a) or 0
    except Stop as e:
        print(f"vrisk: {e}", file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
