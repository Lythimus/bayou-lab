#!/usr/bin/env python3
"""Multi-year ammonia emission of a place from IASI monthly maps, and a lookup of published ethylene sources.

  snh3.py health
  snh3.py ammonia --lat L --lon L [--first 2008] [--last 2024] [--reported-tons T] [--out F]
  snh3.py ethylene --lat L --lon L [--radius-km 50]
  snh3.py tune                  settings compared at sites already seen (Europe, North America)
  snh3.py validate [--out F]    the pre-declared test at unseen industrial sites, in SKILL.md

Standard library only. Windows of the maps are read from CEDA's OPeNDAP server and cached under
~/.cache/bayou-lab/satellite-ammonia.
Exit: 0 ok or passed, 1 test failed, 2 usage, 3 no data, 5 source down or run INCOMPLETE.
"""
import argparse
import array
import csv
import io
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import median

DAP = ("https://dap.ceda.ac.uk/thredds/dodsC/neodc/esacci/precursors/data/IASI_NH3_L3/v4R/MERGED/{y}/"
       "ESACCI-PREC-L3C-NH3-ANNI-IASI_MERGED-{y}{m:02d}-fv4.0.1R.nc")
DAMMERS = "https://acp.copernicus.org/articles/19/12261/2019/acp-19-12261-2019-supplement.zip"
DAMMERS_CSV = "final_source_list_fixed_sig_life_v2.2_draft2_{}.csv"
FRANCO = "https://zenodo.org/api/records/7085725/files/C2H4_SourceData.zip/content"
CACHE = Path.home() / ".cache" / "bayou-lab" / "satellite-ammonia"
CREDIT = ("Data: ESA Precursors for Aerosols and Ozone CCI, IASI NH3 L3 v4R (ULB-LATMOS), via CEDA; "
          "ethylene catalogue: Franco et al. 2022, doi 10.5281/zenodo.7085725, CC BY 4.0.")

STEP = 0.2                      # grid spacing, degrees
G_PER_MOL = 17.031
MONTHS = range(4, 10)           # April to September, the season Dammers et al. used
TAU = 2.5                       # hours, the fixed lifetime of Dammers et al.
TAU_RANGE = (1.2, 3.5)          # about one standard deviation around their free fits
TAU_LONG = 12.0                 # Van Damme et al. 2018
HOURS = 8760
SHORT_TON = 0.90718474          # t

# The settings and the pass rule. SKILL.md declares them; changing a number after a run is post hoc.
DECAY_KM, FIT_KM = 30, 60       # plume decay length; cells within this distance are fitted
SPREAD_KM = 15.0                # Gaussian spread, as in Dammers et al.
FIRST, LAST = 2008, 2017
ISOLATED_KM = 50
MIN_SITES, BAND, RHO_MIN, FACTOR2_MIN = 25, (0.67, 1.5), 0.6, 2 / 3
# A listed site counts as industrial if its name says so. Fixed before any test site was estimated.
INDUSTRIAL = re.compile(
    r"ammonia|fertili|synfuel|refiner|chemic|syngas|sng_plant|methanol|gasification|MEG_Plant|MTO|CTL|soda|azot|amonil|amurco|upsom|"
    r"nitrogen|LLC|Novomoskovsk|Nevinnomyssk|Togliatti|Khor_Al_Zubair|Pusri|Hydrogen|Acron|Oxochem|Thal_I|Trombay|Vijaipur|Phulpur|Hazira", re.I)
SEEN = {"North_America": (19, 56, -125, -73), "Europe_wide": (34, 62, -12, 50)}
UNSEEN = [(19.7, 51, 100, 133.5), (28, 34, 17, 52), (19, 27, 57, 79.5), (-13, -8.5, -39.5, -35), (35, 61.5, 47, 76),
          (-9.5, 16, 94.5, 120), (42.5, 57.5, 82.5, 89), (-29, -24, 26.5, 32), (-42, -37, 171.5, 177)]
# Outcome of `validate`, set by hand after a run: None (not run), False or True. Passed 2026-12-25.
VALIDATED = True


class SourceError(Exception):
    pass


def get(url, tries=4, timeout=60, headers=None):
    err = None
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bayou-lab-satellite-ammonia/1", **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}"
            if e.code in (400, 401, 403, 404):
                break
        except OSError as e:
            err = type(e).__name__
        time.sleep(1.5 * (t + 1))
    raise SourceError(f"{url.split('?')[0]}: {err}")


def cached(name, fetch):
    p = CACHE / name
    if not p.exists():
        body = fetch()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        tmp.write_bytes(body)
        tmp.replace(p)
    return p.read_bytes()


def km(lat1, lon1, lat2, lon2):
    r = math.pi / 180
    h = (math.sin((lat2 - lat1) * r / 2) ** 2
         + math.cos(lat1 * r) * math.cos(lat2 * r) * math.sin((lon2 - lon1) * r / 2) ** 2)
    return 12742 * math.asin(math.sqrt(h))


# ---- maps ----

def dap_floats(body, n):
    """The one float array in a DAP2 binary reply."""
    head, sep, data = body.partition(b"\nData:\n")
    if not sep or len(data) < 8 + 4 * n or int.from_bytes(data[:4], "big") != n:
        raise SourceError(f"unexpected OPeNDAP reply: {body[:120]!r}")
    a = array.array("f", data[8:8 + 4 * n])
    if sys.byteorder == "little":
        a.byteswap()
    return a


def axes():
    """First latitude, its step and first longitude of the grid, read from the server."""
    def fetch():
        u = DAP.format(y=2015, m=6)
        lat = dap_floats(get(f"{u}.dods?latitude%5B0:1:899%5D"), 900)
        lon = dap_floats(get(f"{u}.dods?longitude%5B0:1:1799%5D"), 1800)
        return json.dumps([lat[0], lat[1] - lat[0], lon[0], lon[1] - lon[0]]).encode()
    lat0, dlat, lon0, dlon = json.loads(cached("axes.json", fetch))
    if abs(abs(dlat) - STEP) > 1e-3 or abs(dlon - STEP) > 1e-3:
        raise SourceError(f"the grid changed: steps {dlat}, {dlon}")
    return lat0, math.copysign(STEP, dlat), lon0


class Window:
    """Yearly sums of column x observations, and of observations, over a lat/lon box."""

    def __init__(self, box, years, load=None):
        self.lat0, self.dlat, self.lon0 = (axes() if load is None else (-89.9, STEP, -179.9))
        south, north, west, east = box
        i = sorted(round((v - self.lat0) / self.dlat) for v in (south, north))
        self.i0, self.i1 = max(i[0], 0), min(i[1], 899)
        self.j0, self.j1 = (min(max(round((v - self.lon0) / STEP), 0), 1799) for v in (west, east))
        self.w, self.h = self.j1 - self.j0 + 1, self.i1 - self.i0 + 1
        self.years = {}
        todo = [(y, m) for y in years for m in MONTHS]
        with ThreadPoolExecutor(4) as ex:
            for (y, _), (col, num) in zip(todo, ex.map(load or self.month, todo)):
                s, n = self.years.setdefault(y, ([0.0] * (self.w * self.h), [0.0] * (self.w * self.h)))
                for k, (c, q) in enumerate(zip(col, num)):
                    if c == c and q == q and q > 0:
                        s[k] += c * q
                        n[k] += q

    def month(self, ym):
        out, n = [], self.w * self.h
        for v in ("nh3_total_column_am", "number_of_observations_am"):
            url = (f"{DAP.format(y=ym[0], m=ym[1])}.dods?{v}.{v}"
                   f"%5B0:1:0%5D%5B{self.i0}:1:{self.i1}%5D%5B{self.j0}:1:{self.j1}%5D")

            def fetch(url=url):
                body = get(url, timeout=90)
                dap_floats(body, n)     # never cache an error page
                return body
            out.append(dap_floats(cached(f"map/{v}-{ym[0]}{ym[1]:02d}-{self.i0}-{self.i1}-{self.j0}-{self.j1}.dods", fetch), n))
        return out

    def center(self, k):
        i, j = divmod(k, self.w)
        return self.lat0 + (self.i0 + i) * self.dlat, self.lon0 + (self.j0 + j) * STEP

    def mean(self, years=None):
        """Observation-weighted mean column in mol/m2 per cell; nan where never observed."""
        ys = [self.years[y] for y in (years or self.years)]
        return [(sum(s[k] for s, _ in ys) / t if (t := sum(n[k] for _, n in ys)) else math.nan)
                for k in range(self.w * self.h)]


@lru_cache(None)
def plume(decay, step=4):
    """Unit source averaged over winds from every direction, per km2, every `step` km of distance.

    The plume decays as exp(-distance / decay) downwind and is blurred by a Gaussian of SPREAD_KM."""
    turn, ds, out = [math.cos(math.pi * (k + 0.5) / 24) for k in range(24)], 3.0, []
    for r in range(0, 200, step):
        t = 0.0
        for k in range(int(5 * decay / ds) + 1):
            x = (k + 0.5) * ds
            t += math.exp(-x / decay) * ds / decay * sum(
                math.exp(-(r * r + x * x - 2 * r * x * c) / (2 * SPREAD_KM ** 2)) for c in turn) / len(turn)
        out.append(t / (2 * math.pi * SPREAD_KM ** 2))
    return out


def solve(a, b):
    m = [r[:] + [v] for r, v in zip(a, b)]
    for i in range(len(b)):
        p = max(range(i, len(b)), key=lambda k: abs(m[k][i]))
        m[i], m[p] = m[p], m[i]
        for k in range(len(b)):
            if k != i:
                f = m[k][i] / m[i][i]
                m[k] = [u - f * v for u, v in zip(m[k], m[i])]
    return [m[i][-1] / m[i][i] for i in range(len(b))]


def cells(win, lat, lon, decay=None, reach=None):
    """[(cell, regressors)] within reach of the site; empty if the window does not hold them all."""
    prof, step, reach, c = plume(decay or DECAY_KM), 4, reach or FIT_KM, math.cos(math.radians(lat))
    ci, cj = (lat - win.lat0) / win.dlat - win.i0, (lon - win.lon0) / STEP - win.j0
    di, dj, out = reach / (111.2 * STEP), reach / (111.2 * STEP * c), []
    if ci - di < 0 or cj - dj < 0 or ci + di > win.h - 1 or cj + dj > win.w - 1:
        return []
    for i in range(int(ci - di), min(win.h, int(ci + di) + 2)):
        for j in range(int(cj - dj), min(win.w, int(cj + dj) + 2)):
            k = i * win.w + j
            a, o = win.center(k)
            d = km(lat, lon, a, o)
            if d <= reach:
                n, q = divmod(d / step, 1)
                g = prof[int(n)] * (1 - q) + prof[int(n) + 1] * q
                out.append((k, (1.0, a - lat, (o - lon) * c, g * 1e4)))
    return out


def plume_tonnes(field, near):
    """Ammonia in the plume, tonnes: least squares of a sloping background plus one plume. None if too few cells were seen."""
    seen = [(x, field[k] * 1e6) for k, x in near if field[k] == field[k]]
    if not seen or len(seen) < 0.7 * len(near):
        return None
    a = [[sum(x[p] * x[q] for x, _ in seen) for q in range(4)] for p in range(4)]
    b = [sum(x[p] * v for x, v in seen) for p in range(4)]
    return solve(a, b)[3] * 1e4 * G_PER_MOL / 1e6      # umol/m2 per 1e-4/km2, km2 to m2, g to t


def kt_per_year(tonnes, tau=TAU):
    """Steady state: what is in the air is the emission rate times the lifetime."""
    return tonnes / tau * HOURS / 1000


# ---- published values ----

def dammers(run="IASI_A_10year"):
    z = zipfile.ZipFile(io.BytesIO(cached("dammers-supplement.zip", lambda: get(DAMMERS))))
    rows, k = csv.DictReader(io.StringIO(z.read(DAMMERS_CSV.format(run)).decode("utf-8"))), run.replace("_10year", "")
    return [{"name": r["Name"], "lat": float(r["lat"]), "lon": float(r["lon"]), "region": r[f"region_{k}"],
             "kt": float(r[f"Emission_{k}"])} for r in rows]


def isolated(sites):
    return [s for s in sites if all(o is s or km(s["lat"], s["lon"], o["lat"], o["lon"]) > ISOLATED_KM for o in sites)]


def was_seen(s):
    """North America was the first test; Europe set the method, except where the first map window did not reach."""
    return s["region"] == "North_America" or (s["region"] == "Europe_wide" and s["lat"] >= 34 and s["lon"] <= 49.5)


class RangeFile(io.RawIOBase):
    """A remote file read by byte ranges, so that one member of a large zip can be fetched alone."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "bayou-lab-satellite-ammonia/1"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                self.size = int(r.headers["Content-Range"].split("/")[1])
        except (OSError, TypeError) as e:
            raise SourceError(f"{url}: {e}") from None

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        d = get(self.url, headers={"Range": f"bytes={self.pos}-{min(self.size, self.pos + len(b)) - 1}"})
        b[:len(d)] = d
        self.pos += len(d)
        return len(d)


def sheet_rows(xlsx):
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    z = zipfile.ZipFile(io.BytesIO(xlsx))
    text = ["".join(t.text or "" for t in s.iter(ns + "t")) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(ns + "row"):
        out = {}
        for c in row.iter(ns + "c"):
            v = c.find(ns + "v")
            if v is not None:
                out[re.match("[A-Z]+", c.get("r")).group()] = text[int(v.text)] if c.get("t") == "s" else v.text
        yield out


def ethylene_catalogue():
    def fetch():
        z = zipfile.ZipFile(io.BufferedReader(RangeFile(FRANCO), 1 << 16))
        return z.read(next(n for n in z.namelist() if n.endswith("Fig3.xlsx")))
    rows, head, out = sheet_rows(cached("franco-fig3.xlsx", fetch)), None, []
    for r in rows:
        if head is None:
            if "Lat" in r.values():
                head = {k: re.sub(r"\s+", " ", v) for k, v in r.items()}
            continue
        d = {head[k]: v for k, v in r.items() if k in head}
        if "Lat" in d and "Lon" in d:
            kinds = [k for k in list(head.values())[4:] if d.get(k) in ("1", "1.0")]
            out.append({"country": d.get("Country", ""), "name": d["Name"], "lat": float(d["Lat"]), "lon": float(d["Lon"]), "kinds": kinds})
    if len(out) < 300:
        raise SourceError(f"ethylene catalogue: read {len(out)} rows, expected about 336")
    return out


# ---- statistics ----

def ranks(v):
    order, out, i = sorted(range(len(v)), key=v.__getitem__), [0.0] * len(v), 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    ma, mb = sum(a) / max(len(a), 1), sum(b) / max(len(b), 1)
    sa, sb = sum((i - ma) ** 2 for i in a), sum((j - mb) ** 2 for j in b)
    return sum((i - ma) * (j - mb) for i, j in zip(a, b)) / math.sqrt(sa * sb) if sa and sb else math.nan


def score(rows):
    """Zero and negative estimates stay in and count as misses."""
    q = [r["est"] / r["kt"] for r in rows]
    return {"sites": len(rows), "median": median(q) if q else math.nan, "rho": spearman([r["est"] for r in rows], [r["kt"] for r in rows]),
            "factor2": sum(0.5 <= v <= 2 for v in q) / max(len(q), 1)}


def compare(sites, wins, decay=None, reach=None):
    """Estimates at the sites; each uses the first window that holds it."""
    rows, unseen = [], []
    for s in sites:
        near, field = next(((n, f) for w, f in wins if (n := cells(w, s["lat"], s["lon"], decay, reach))), ([], None))
        t = plume_tonnes(field, near) if near else None
        if t is None:
            unseen.append(s["name"])
        else:
            rows.append({**s, "est": kt_per_year(t)})
    return rows, unseen


def windows(boxes):
    return [(w, w.mean()) for w in (Window(b, range(FIRST, LAST + 1)) for b in boxes)]


def judge(s):
    return {"sites": s["sites"] >= MIN_SITES, "median": BAND[0] <= s["median"] <= BAND[1], "rank correlation": s["rho"] >= RHO_MIN,
            "factor of 2": s["factor2"] >= FACTOR2_MIN}


def line(label, rows):
    s = score(rows)
    print(f"{label}: {s['sites']} sites, median ratio {s['median']:.2f}, rank correlation {s['rho']:.2f}, within a factor of 2 {s['factor2']:.0%}")


# ---- commands ----

def tune(_):
    print("Only sites already seen: Europe and North America. The industrial test sites are not read here.")
    sites, wins = [s for s in isolated(dammers()) if was_seen(s)], windows(SEEN.values())
    for decay in (20, 25, 30, 40):
        for reach in (50, 60, 75, 100):
            rows, _ = compare(sites, wins, decay, reach)
            line(f"decay {decay} km, fit within {reach:3} km, industrial", [r for r in rows if INDUSTRIAL.search(r["name"])])
            line(f"{'other':>42}", [r for r in rows if not INDUSTRIAL.search(r["name"])])
    return 0


def validate(a):
    sites = [s for s in isolated(dammers()) if INDUSTRIAL.search(s["name"]) and not was_seen(s)]
    rows, unseen = compare(sites, windows(UNSEEN))
    for r in sorted(rows, key=lambda r: -r["kt"]):
        print(f"  {r['name'][:46]:46} published {r['kt']:6.1f}  here {r['est']:6.1f} kt/yr  ratio {r['est'] / r['kt']:.2f}")
    s = score(rows)
    j = judge(s)
    line("Unseen industrial sites", rows)
    print(f"  not seen well enough: {', '.join(unseen) or 'none'}")
    print("  " + ", ".join(f"{k} {'met' if v else 'MISSED'}" for k, v in j.items()))
    print("PASS" if all(j.values()) else "FAIL")
    print("Reported only:")
    line("  China region", [r for r in rows if r["region"] == "China"])
    line("  elsewhere", [r for r in rows if r["region"] != "China"])
    cris = dammers("CrIS")
    pair = [(r, c) for r in rows for c in cris if km(r["lat"], r["lon"], c["lat"], c["lon"]) < 10]
    line("  here against CrIS", [{**r, "kt": c["kt"]} for r, c in pair])
    line("  published IASI against CrIS, same sites", [{"est": r["kt"], "kt": c["kt"]} for r, c in pair])
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": s, "judged": j, "unseen": unseen, "rows": rows}, indent=1), encoding="utf-8")
    return 0 if all(j.values()) else 1


def placebo(win, field, lat, lon):
    """The same fit at places 1 degree apart, 110 to 400 km away."""
    out = []
    for di in range(-4, 5):
        for dj in range(-4, 5):
            a, o = lat + di, lon + dj
            if 110 <= km(lat, lon, a, o) <= 400:
                t = plume_tonnes(field, cells(win, a, o))
                if t is not None:
                    out.append(kt_per_year(t))
    return out


def ammonia(a):
    if not 2008 <= a.first <= a.last <= 2024:
        print("--first and --last must lie in 2008-2024 (complete April-September seasons).")
        return 2
    win = Window((a.lat - 5.5, a.lat + 5.5, a.lon - 6.5, a.lon + 6.5), range(a.first, a.last + 1))
    field, near = win.mean(), cells(win, a.lat, a.lon)
    t = plume_tonnes(field, near)
    print({None: "UNVALIDATED (test not run).", False: "UNVALIDATED: the test against published estimates failed. Not a finding.",
           True: "EXPLORATORY: agrees with published satellite estimates at 47 industrial sites (median ratio 1.11, 77% within a factor of 2).\n"
                 "Single sites were off by up to a factor of 3 or more. Never checked against a stack measurement."}[VALIDATED])
    if t is None:
        print("Too few observations around this point.")
        return 3
    years, rng, boot = list(win.years), random.Random(20261225), []
    for _ in range(300 if len(years) > 1 else 0):
        # Only the cells this place uses are averaged.
        pick = [win.years[y] for y in rng.choices(years, k=len(years))]
        sub = {k: (sum(s[k] for s, _ in pick) / n if (n := sum(q[k] for _, q in pick)) else math.nan)
               for k, _ in near}
        b = plume_tonnes(sub, near)
        if b is not None:
            boot.append(kt_per_year(b))
    boot.sort()
    est, others = kt_per_year(t), placebo(win, field, a.lat, a.lon)
    beat = sum(o < est for o in others)
    print(f"Ammonia plume centred on {a.lat}, {a.lon}, April-September {a.first}-{a.last}:")
    print(f"  {est:.1f} kt/yr at a lifetime of {TAU} h"
          + (f"; {boot[int(.025 * len(boot))]:.1f}-{boot[int(.975 * len(boot)) - 1]:.1f} from resampling years" if len(boot) > 40 else ""))
    print(f"  {kt_per_year(t, TAU_RANGE[1]):.1f}-{kt_per_year(t, TAU_RANGE[0]):.1f} kt/yr for lifetimes of {TAU_RANGE[1]}-{TAU_RANGE[0]} h; "
          f"{kt_per_year(t, TAU_LONG):.1f} at {TAU_LONG:.0f} h")
    print(f"  Higher than {beat} of {len(others)} other places 110-400 km away."
          + ("" if others and beat >= 0.95 * len(others) else " It does not stand out from the region: report no emission."))
    if a.reported_tons:
        rep = a.reported_tons * SHORT_TON / 1000
        print(f"  Reported: {rep:.2f} kt/yr. Ratio {est / rep:.1f} ({kt_per_year(t, TAU_RANGE[1]) / rep:.1f}-{kt_per_year(t, TAU_RANGE[0]) / rep:.1f} "
              "over the lifetime range). Reported tons must cover every nearby source, weighted by distance (SKILL.md); farms and cities report none.")
    print(CREDIT)
    if a.out:
        Path(a.out).write_text(json.dumps({"validated": VALIDATED, "lat": a.lat, "lon": a.lon, "years": years, "kt_per_year": est, "bootstrap": boot,
                                           "tonnes_in_air": t, "elsewhere": others, "reported_short_tons": a.reported_tons, "credit": CREDIT}, indent=1), encoding="utf-8")
    return 0


def ethylene(a):
    near = sorted((km(a.lat, a.lon, s["lat"], s["lon"]), s["name"], s) for s in ethylene_catalogue())
    hit = [(d, s) for d, _, s in near if d <= a.radius_km]
    print("Published ethylene sources seen by IASI, 2008-2020 (Franco et al. 2022). Detection only: no rate is published for any US site.")
    for d, s in hit or [(d, s) for d, _, s in near[:1]]:
        print(f"  {'' if hit else 'none in range; nearest: '}{s['name']}, {s['country']}: {d:.0f} km, {', '.join(s['kinds']) or 'no category'}")
    print("A place missing from the list was not picked out; that does not mean it emits none.\n" + CREDIT)
    return 0 if hit else 3


def health(_):
    ok = True
    for n, f in (("CEDA ammonia maps", lambda: get(DAP.format(y=2024, m=9) + ".dds", tries=2)), ("Dammers supplement", dammers),
                 ("Franco catalogue", ethylene_catalogue)):
        try:
            f()
            print(f"{n}: ok")
        except SourceError as e:
            ok = False
            print(f"{n}: FAILED {e}")
    return 0 if ok else 5


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("health", health), ("tune", tune)):
        sub.add_parser(n).set_defaults(f=f)
    v = sub.add_parser("validate")
    v.add_argument("--out")
    v.set_defaults(f=validate)
    for n, f in (("ammonia", ammonia), ("ethylene", ethylene)):
        p = sub.add_parser(n)
        p.add_argument("--lat", type=float, required=True)
        p.add_argument("--lon", type=float, required=True)
        p.set_defaults(f=f)
        if n == "ammonia":
            p.add_argument("--first", type=int, default=2008)
            p.add_argument("--last", type=int, default=2024)
            p.add_argument("--reported-tons", type=float, help="short tons a year from all nearby sources, weighted by distance as in SKILL.md")
            p.add_argument("--out")
        else:
            p.add_argument("--radius-km", type=float, default=50)
    a = ap.parse_args()
    try:
        sys.exit(a.f(a))
    except SourceError as e:
        print(f"SOURCE FAILED, no result: {e}")
        sys.exit(5)


if __name__ == "__main__":
    main()
