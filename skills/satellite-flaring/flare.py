"""Daytime gas-flare detection from Sentinel-2 L1C with the DAFI v2 rule (MSI only).

Subcommands: health | catalog | scan | compare | validate reproduce. See SKILL.md.
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Stored keys come from scripts/bayou_creds.py: environment, then the OS keyring, then the file.
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
try:
    import bayou_creds
except ImportError:  # a copy of this skill folder alone carries no stored keys
    bayou_creds = None

import numpy as np

CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "bayou-lab" / "satellite-flaring"
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"

# Results of tests (A) and (A2) as recorded in SKILL.md. Change only together with that section.
# (A2) was declared after (A) failed, so passing it earns exploratory, not published method.
TEST_A = "FAIL 2026-12-10 (recall 18 of 23 sites, 20 needed)"
TEST_A2 = "PASS 2026-12-10 (recall 30 of 30, median OF ratio 1.03, Spearman 0.98, controls 0 of 20)"
TIER_PASS = "published method (DAFI v2, MSI; Faruolo et al., ERL 19:114053, 2024)"

# TOA solar irradiance (W m-2 um-1) from each satellite's MTD_MSIL1C.xml. The NHI ratio
# needs them because bands differ in E_sun; the absolute thresholds need them too.
ESUN = {
    "S2A": {"B05": 1424.64, "B8A": 955.32, "B11": 245.59},
    "S2B": {"B05": 1425.78, "B8A": 953.93, "B11": 247.08},
    "S2C": {"B05": 1410.66, "B8A": 957.92, "B11": 246.31},
}
EP_L11, EP_L05 = 70.0, 70.0          # extreme pixel, MSI (ERL 2024 Fig. 1)
OF_SITE = 0.05                       # threshold in DAFI's shipped catalogue files
LINK_M = 50.0                        # 25 m buffers dissolve when centres are < 50 m apart
PIX = 20.0
MAXN = 100                           # acquisitions per request; a half-year never exceeds it

DAFI_FILES = {
    "GF_2023": {".dbf": "1EdbuIaE16QmIK9_z6KsDZxHZ-OfOxnUg", ".shp": "1ZQlLUGqUYpm0J2QGG9zmhZrdUiAJZlCj",
                ".shx": "1bQqmHMaKYr8RqXQmOse50QCRnV654idY", ".prj": "19ib26s9eqnqFey3FZ6mTbu2W6kZc-5yx"},
    "GF_2025": {".dbf": "1TZYC-WrKjzVTW_HZblCoQTpKZGQ77mPR", ".shp": "1Gpgmy1ArH0e9XMDQsPxHt0ROIcafKhmS",
                ".shx": "1BU4osxenyQHvZ4J_CIJitOY1NfwqtfR_", ".prj": "1DIV03cZb5dWDBvuMrr2VSeBDSAHlyTp1"},
}
GF_2023_SHA = {".dbf": "138958a5d23811c757802c56c22035a2909c53547387e0016c36ddac0426a13b",
               ".shp": "00d5743adbef69dc50dbec11f7b5a97c8ec8c5ddf8b9f616d951ac47f5d695f8"}

EVALSCRIPT = """//VERSION=3
var MAXN=%d;
function setup(){return{input:[{bands:["B05","B8A","B11","sunZenithAngles","CLP","dataMask"],
 units:["REFLECTANCE","REFLECTANCE","REFLECTANCE","DEGREES","DN","DN"]}],
 output:{bands:6*MAXN,sampleType:"FLOAT32"},mosaicking:"ORBIT"};}
function updateOutputMetadata(scenes,inputMetadata,outputMetadata){
 outputMetadata.userData={n:scenes.orbits.length,norm:inputMetadata.normalizationFactor,
  orbits:scenes.orbits.map(function(o){return {from:o.dateFrom,tiles:o.tiles.map(function(t){return t.dataPath;})};})};}
function evaluatePixel(samples){var o=new Array(6*MAXN).fill(NaN);var n=Math.min(samples.length,MAXN);
 for(var i=0;i<n;i++){var s=samples[i];o[6*i]=s.B05;o[6*i+1]=s.B8A;o[6*i+2]=s.B11;
  o[6*i+3]=s.sunZenithAngles;o[6*i+4]=s.CLP;o[6*i+5]=s.dataMask;}return o;}
""" % MAXN

EXIT_FAIL, EXIT_USAGE, EXIT_NODATA, EXIT_GATE, EXIT_SOURCE = 1, 2, 3, 4, 5


class SourceError(Exception):
    """Network, credential, quota or service failure: the run is INCOMPLETE, not a miss."""


# ---------------------------------------------------------------- credentials and HTTP

def read_creds():
    if bayou_creds is None:
        return {}
    names = ("CDSE_CLIENT_ID", "CDSE_CLIENT_SECRET")
    return {n: v for n in names for v in [bayou_creds.get(n)] if v}


class SH:
    def __init__(self, ledger=None):
        c = read_creds()
        self.cid, self.secret = c.get("CDSE_CLIENT_ID"), c.get("CDSE_CLIENT_SECRET")
        if not (self.cid and self.secret):
            raise SourceError("CDSE_CLIENT_ID / CDSE_CLIENT_SECRET not set (environment, keyring or ~/.claude/bayou-credentials.md)")
        self.tok, self.tok_t = None, 0.0
        self.ledger = ledger
        self.pu = 0.0
        self.requests = 0
        self._lock = threading.Lock()
        self._count = threading.Lock()

    def token(self):
        with self._lock:
            return self._token()

    def _token(self):
        if self.tok and time.time() - self.tok_t < 400:
            return self.tok
        data = urllib.parse.urlencode({"grant_type": "client_credentials", "client_id": self.cid,
                                       "client_secret": self.secret}).encode()
        try:
            with urllib.request.urlopen(TOKEN_URL, data, timeout=60) as r:
                self.tok = json.load(r)["access_token"]
        except (urllib.error.URLError, KeyError, ValueError) as exc:
            raise SourceError(f"CDSE token request failed: {exc}") from None
        self.tok_t = time.time()
        return self.tok

    def process(self, body):
        """POST a process request, using the on-disk cache when the same body was sent before."""
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:32]
        path = CACHE / "sh" / f"{key}.tar"
        if path.exists():
            return path.read_bytes(), 0.0
        if self.ledger:
            self.ledger.check()
        last = None
        for attempt in range(4):
            req = urllib.request.Request(PROCESS_URL, data=json.dumps(body).encode(), headers={
                "Authorization": "Bearer " + self.token(), "Content-Type": "application/json",
                "Accept": "application/x-tar"})
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    blob = r.read()
                    pu = float(r.headers.get("x-processingunits-spent") or 0)
                break
            except urllib.error.HTTPError as exc:
                msg = exc.read()[:400].decode(errors="replace")
                last = f"HTTP {exc.code}: {msg}"
                if exc.code == 401:
                    self.tok = None
                elif exc.code not in (429, 500, 502, 503, 504):
                    raise SourceError(last) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(15 * (attempt + 1))
        else:
            raise SourceError(f"Sentinel Hub process failed after retries: {last}")
        with self._count:
            self.pu += pu
            self.requests += 1
        if self.ledger:
            self.ledger.add(pu)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{threading.get_ident()}.part")
        tmp.write_bytes(blob)
        tmp.replace(path)
        return blob, pu


class Ledger:
    """Processing units and requests charged to a declared budget (cached replies are free)."""

    def __init__(self, path, cap_pu, cap_req):
        self.path, self.cap_pu, self.cap_req = path, cap_pu, cap_req
        self.d = json.loads(path.read_text()) if path.exists() else {"pu": 0.0, "requests": 0}
        self._lock = threading.Lock()

    def check(self):
        if self.d["pu"] >= self.cap_pu or self.d["requests"] >= self.cap_req:
            raise SourceError(f"budget reached: {self.d['pu']:.1f} PU, {self.d['requests']} requests "
                              f"(caps {self.cap_pu} PU, {self.cap_req})")

    def add(self, pu):
        with self._lock:
            self.d["pu"] += pu
            self.d["requests"] += 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.d))


# ---------------------------------------------------------------- geometry

def utm_epsg(lat, lon):
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def transformer(epsg, inverse=False):
    from pyproj import Transformer
    if inverse:
        return Transformer.from_crs(epsg, 4326, always_xy=True)
    return Transformer.from_crs(4326, epsg, always_xy=True)


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def window(lat, lon, radius_m):
    """A box snapped to the 20 m Sentinel-2 grid of the point's UTM zone."""
    epsg = utm_epsg(lat, lon)
    x, y = transformer(epsg).transform(lon, lat)
    x0 = math.floor((x - radius_m) / PIX) * PIX
    y0 = math.floor((y - radius_m) / PIX) * PIX
    x1 = math.ceil((x + radius_m) / PIX) * PIX
    y1 = math.ceil((y + radius_m) / PIX) * PIX
    return epsg, (x0, y0, x1, y1), (x, y)


# ---------------------------------------------------------------- Sentinel Hub reads

def sun_factor(day):
    """ESA's U: inverse squared Earth-Sun distance on that day of year."""
    doy = day.timetuple().tm_yday
    return 1.0 / (1 - 0.01672 * math.cos(math.radians(0.9856 * (doy - 4)))) ** 2


def parse_orbit(o):
    path = o["tiles"][0] if o["tiles"] else ""
    m = re.search(r"(S2[ABCD])_MSIL1C_(\d{8}T\d{6})_N(\d{4})", path)
    if not m:
        raise SourceError(f"unexpected product path in Sentinel Hub metadata: {path[:120]}")
    when = dt.datetime.strptime(m.group(2), "%Y%m%dT%H%M%S").replace(tzinfo=dt.timezone.utc)
    product = re.search(r"(S2[ABCD]_MSIL1C_[^/]+?)\.SAFE", path)
    return {"sat": m.group(1), "time": when, "baseline": m.group(3),
            "product": product.group(1) if product else path.split("/")[-1]}


def read_chunk(sh, epsg, box, t0, t1):
    """Every acquisition in [t0, t1) over the box, split in halves if more than MAXN."""
    import tifffile
    body = {
        "input": {"bounds": {"bbox": list(box), "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{epsg}"}},
                  "data": [{"type": "sentinel-2-l1c",
                            "dataFilter": {"timeRange": {"from": t0.strftime("%Y-%m-%dT00:00:00Z"),
                                                         "to": (t1 - dt.timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")}},
                            "processing": {"harmonizeValues": True, "upsampling": "NEAREST", "downsampling": "NEAREST"}}]},
        "output": {"resx": PIX, "resy": PIX,
                   "responses": [{"identifier": "default", "format": {"type": "image/tiff"}},
                                 {"identifier": "userdata", "format": {"type": "application/json"}}]},
        "evalscript": EVALSCRIPT,
    }
    blob, _ = sh.process(body)
    tf = tarfile.open(fileobj=io.BytesIO(blob))
    ud = json.load(tf.extractfile("userdata.json"))
    n = ud["n"]
    if n > MAXN:
        mid = t0 + (t1 - t0) / 2
        mid = dt.datetime(mid.year, mid.month, mid.day, tzinfo=dt.timezone.utc)
        if mid <= t0:
            raise SourceError(f"more than {MAXN} acquisitions in one day at this point")
        return read_chunk(sh, epsg, box, t0, mid) + read_chunk(sh, epsg, box, mid, t1)
    if n == 0:
        return []
    arr = tifffile.imread(io.BytesIO(tf.extractfile("default.tif").read()))
    if arr.ndim == 3 and arr.shape[-1] == 6 * MAXN:
        arr = np.moveaxis(arr, -1, 0)
    if arr.shape[0] != 6 * MAXN:
        raise SourceError(f"unexpected band count {arr.shape}")
    out = []
    for i, o in enumerate(ud["orbits"]):
        meta = parse_orbit(o)
        b = arr[6 * i:6 * i + 6].astype("float64")
        out.append({**meta, "B05": b[0], "B8A": b[1], "B11": b[2], "sza": b[3], "clp": b[4], "mask": b[5] > 0})
    return out


def half_years(start, end):
    t = dt.datetime(start.year, start.month, start.day, tzinfo=dt.timezone.utc)
    stop = dt.datetime(end.year, end.month, end.day, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)
    while t < stop:
        nxt = dt.datetime(t.year + (t.month > 6), 7 if t.month <= 6 else 1, 1, tzinfo=dt.timezone.utc)
        yield t, min(nxt, stop)
        t = nxt


def hot_pixels(s):
    """DAFI v2 HP_daily for one acquisition: NHI_SWNIR > 0 OR extreme pixel."""
    e = ESUN.get(s["sat"], ESUN["S2A"])
    k = sun_factor(s["time"].date()) * np.cos(np.radians(s["sza"])) / math.pi
    l05, l8a, l11 = s["B05"] * e["B05"] * k, s["B8A"] * e["B8A"] * k, s["B11"] * e["B11"] * k
    with np.errstate(invalid="ignore", divide="ignore"):
        nhi = (l11 - l8a) / (l11 + l8a)
    valid = s["mask"] & np.isfinite(nhi)
    ep = valid & (l11 >= EP_L11) & (l05 < EP_L05)
    hp = valid & ((nhi > 0) | ep)
    return hp, ep, nhi, l11, valid


def acquisitions(sh, lat, lon, radius_m, start, end):
    epsg, box, xy = window(lat, lon, radius_m)
    scenes = []
    for t0, t1 in half_years(start, end):
        scenes += read_chunk(sh, epsg, box, t0, t1)
    # Sentinel Hub lists orbits newest first; same-day duplicates (two baselines) are not
    # expected with ORBIT mosaicking, but drop them so N counts acquisitions once.
    seen, uniq = set(), []
    for s in sorted(scenes, key=lambda s: s["time"]):
        if s["time"] in seen:
            continue
        seen.add(s["time"])
        uniq.append(s)
    return epsg, box, xy, uniq


def pixel_of(scenes, shape):
    hp_sum = np.zeros(shape)
    n = np.zeros(shape)
    rows = []
    first = np.full(shape, None, dtype=object)
    last = np.full(shape, None, dtype=object)
    for s in scenes:
        hp, ep, nhi, l11, valid = hot_pixels(s)
        hp_sum += hp
        n += valid
        for r, c in zip(*np.nonzero(hp)):
            d = s["time"].date().isoformat()
            first[r, c] = first[r, c] or d
            last[r, c] = d
        rows.append((s, hp, ep, nhi, l11, valid))
    with np.errstate(invalid="ignore", divide="ignore"):
        of = np.where(n > 0, hp_sum / n, np.nan)
    return of, n, hp_sum, rows, first, last


def pixel_centres(box, shape):
    x0, y0, x1, y1 = box
    h, w = shape
    xs = x0 + PIX * (np.arange(w) + 0.5)
    ys = y1 - PIX * (np.arange(h) + 0.5)
    return np.meshgrid(xs, ys)


def persistence(of):
    if of >= 0.30:
        return "high"
    if of >= 0.20:
        return "mid-high"
    if of >= 0.15:
        return "mid-low"
    return "low"


def group_sites(of, box, epsg, first, last, threshold=OF_SITE):
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    X, Y = pixel_centres(box, of.shape)
    idx = np.argwhere(np.nan_to_num(of) >= threshold)
    if len(idx) == 0:
        return []
    pts = np.column_stack([X[idx[:, 0], idx[:, 1]], Y[idx[:, 0], idx[:, 1]]])
    pairs = cKDTree(pts).query_pairs(LINK_M - 1e-6, output_type="ndarray")
    from scipy.sparse import coo_matrix
    m = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(pts), len(pts))) if len(pairs) else coo_matrix((len(pts), len(pts)))
    _, lab = connected_components(m, directed=False)
    inv = transformer(epsg, inverse=True)
    sites = []
    for k in np.unique(lab):
        sel = lab == k
        cells = idx[sel]
        ofs = of[cells[:, 0], cells[:, 1]]
        cx, cy = pts[sel].mean(axis=0)
        lon, lat = inv.transform(cx, cy)
        firsts = [first[r, c] for r, c in cells if first[r, c]]
        lasts = [last[r, c] for r, c in cells if last[r, c]]
        sites.append({"lat": round(lat, 5), "lon": round(lon, 5), "pixels": int(sel.sum()),
                      "of_max": round(float(ofs.max()), 4), "persistence": persistence(float(ofs.max())),
                      "first_hot": min(firsts) if firsts else None, "last_hot": max(lasts) if lasts else None})
    return sorted(sites, key=lambda s: -s["of_max"])


def tier_line():
    if TEST_A.startswith("PASS"):
        return f"Tier: {TIER_PASS}. Test (A): {TEST_A}."
    if TEST_A2.startswith("PASS"):
        return (f"Tier: exploratory. Test (A) {TEST_A}; test (A2), declared after (A) failed, "
                f"{TEST_A2}. Detections are leads, not findings.")
    return f"UNVALIDATED: test (A) {TEST_A}; detections are not findings."


# ---------------------------------------------------------------- subcommands

def cmd_health(a):
    c = read_creds()
    ok = bool(c.get("CDSE_CLIENT_ID") and c.get("CDSE_CLIENT_SECRET"))
    print(f"CDSE_CLIENT_ID/SECRET present: {ok}")
    if ok:
        try:
            SH().token()
            print("CDSE token: issued")
        except SourceError as exc:
            print(f"CDSE token: FAILED ({exc})")
            return EXIT_SOURCE
    for mod in ("numpy", "scipy", "tifffile", "shapefile", "pyproj"):
        try:
            __import__(mod)
            print(f"{mod}: ok")
        except ImportError:
            print(f"{mod}: MISSING")
            return EXIT_SOURCE
    print(tier_line())
    return 0 if ok else EXIT_SOURCE


def fetch_dafi(name):
    d = CACHE / "dafi"
    d.mkdir(parents=True, exist_ok=True)
    for ext, fid in DAFI_FILES[name].items():
        p = d / f"{name}{ext}"
        if p.exists() and p.stat().st_size > 0:
            continue
        url = f"https://drive.usercontent.google.com/download?id={fid}&export=download"
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                blob = r.read()
        except urllib.error.URLError as exc:
            raise SourceError(f"DAFI catalogue download failed ({name}{ext}): {exc}") from None
        if blob[:15].lower().startswith(b"<!doctype html") or blob[:5] == b"<html":
            raise SourceError(f"DAFI catalogue download returned a web page, not {name}{ext}; the Drive link may have moved")
        p.write_bytes(blob)
    return d / name


def read_dafi(name):
    import shapefile
    r = shapefile.Reader(str(fetch_dafi(name)))
    fields = [f[0] for f in r.fields[1:]]
    return [dict(zip(fields, rec)) for rec in r.records()]


def cmd_catalog(a):
    out = []
    for name, window_label in (("GF_2023", "2013-2023"), ("GF_2025", "2013-2025")):
        for rec in read_dafi(name):
            d = haversine_m(a.lat, a.lon, rec["Lat"], rec["Lon"])
            if d <= a.radius_km * 1000:
                out.append({"catalogue": window_label, "lat": rec["Lat"], "lon": rec["Lon"],
                            "distance_km": round(d / 1000, 2), "country": rec["Country"],
                            "sensor": rec["Source Col"], "of_oli_pct": rec["OF_OLI_%"],
                            "of_msi_pct": rec["OF_MSI_%"], "class_oli": rec["OF_OLI_cla"] or None,
                            "class_msi": rec["OF_MSI_cla"] or None})
    out.sort(key=lambda r: (r["catalogue"], r["distance_km"]))
    print(f"DAFI catalogue sites within {a.radius_km} km of {a.lat}, {a.lon}: {len(out)}")
    print("Source: Faruolo et al. (CNR), DAFI v2 catalogue files, OF >= 5% per file. Credit CNR-IMIOT; cite ERL 19:114053 (2024).")
    for r in out:
        print(json.dumps(r))
    if not out:
        print("None. DAFI misses flares below ~1,800 K, intermittent flares and enclosed combustors; absence is not evidence of no flaring.")
    return 0


def parse_date(s):
    return dt.date.fromisoformat(s)


def cmd_scan(a):
    if a.radius_m > 2000:
        print("--radius-m is at most 2000", file=sys.stderr)
        return EXIT_USAGE
    start, end = parse_date(a.start), parse_date(a.end)
    if end < start:
        return EXIT_USAGE
    days = (end - start).days + 1
    epsg, box, xy = window(a.lat, a.lon, a.radius_m)
    px = ((box[2] - box[0]) / PIX) * ((box[3] - box[1]) / PIX)
    est_n = days * 0.45
    est_pu = est_n * 0.035 * max(1.0, px / (512 * 512 * 0.01))
    print(f"Estimate: up to ~{est_n:.0f} acquisitions, ~{est_pu:.0f} processing units, ~{len(list(half_years(start, end)))} requests (cached replies are free)")
    if est_pu > 500 and not a.yes:
        print("Over 500 PU; rerun with --yes to proceed.", file=sys.stderr)
        return EXIT_GATE
    try:
        sh = SH()
        epsg, box, xy, scenes = acquisitions(sh, a.lat, a.lon, a.radius_m, start, end)
    except SourceError as exc:
        print(f"INCOMPLETE: {exc}", file=sys.stderr)
        return EXIT_SOURCE
    if not scenes:
        print("No Sentinel-2 L1C acquisitions over the window.")
        return EXIT_NODATA
    shape = scenes[0]["mask"].shape
    of, n, hp_sum, rows, first, last = pixel_of(scenes, shape)
    sites = group_sites(of, box, epsg, first, last)
    X, Y = pixel_centres(box, shape)
    dist = np.hypot(X - xy[0], Y - xy[1])
    centre = np.unravel_index(np.argmin(dist), shape)
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "scenes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_utc", "satellite", "baseline", "product", "data_share", "clp_at_point",
                    "hot_pixels", "extreme_pixels", "max_nhi_swnir", "max_l11"])
        for s, hp, ep, nhi, l11, valid in rows:
            clp = s["clp"][centre]
            w.writerow([s["time"].isoformat().replace("+00:00", "Z"), s["sat"], s["baseline"], s["product"],
                        round(float(valid.mean()), 3), None if not np.isfinite(clp) else round(float(clp) / 255, 3),
                        int(hp.sum()), int(ep.sum()),
                        round(float(np.nanmax(np.where(valid, nhi, np.nan))), 4) if valid.any() else None,
                        round(float(np.nanmax(np.where(valid, l11, np.nan))), 2) if valid.any() else None])
    with open(outdir / "sites.json", "w") as f:
        json.dump({"tier": tier_line(), "point": [a.lat, a.lon], "radius_m": a.radius_m,
                   "start": a.start, "end": a.end, "acquisitions": len(scenes), "sites": sites}, f, indent=1)
    with open(outdir / "sites.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["lat", "lon", "pixels", "of_max", "persistence", "first_hot", "last_hot"])
        w.writeheader()
        w.writerows(sites)
    write_report(outdir, a, scenes, rows, sites, centre, sh)
    print(tier_line())
    print(f"{len(scenes)} acquisitions, {sum(1 for r in rows if r[1].any())} with a hot pixel; {len(sites)} site(s) with OF >= 5%")
    for s in sites:
        print(json.dumps(s))
    print(f"Wrote {outdir}/scenes.csv, sites.json, sites.csv, report.md ({sh.pu:.2f} PU, {sh.requests} new requests)")
    return 0


def write_report(outdir, a, scenes, rows, sites, centre, sh):
    months = {}
    for s, hp, ep, nhi, l11, valid in rows:
        k = s["time"].strftime("%Y-%m")
        m = months.setdefault(k, [0, 0, 0])
        m[0] += 1
        clp = s["clp"][centre]
        m[1] += int(np.isfinite(clp) and clp / 255 < 0.4)
        m[2] += int(hp.any())
    lines = [f"# Daytime flaring scan, {a.lat}, {a.lon}", "", f"**{tier_line()}**", "",
             f"Window: {2 * a.radius_m} m square on the 20 m Sentinel-2 grid; {a.start} to {a.end}; "
             f"{len(scenes)} Sentinel-2 L1C acquisitions (Copernicus Data Space Sentinel Hub, harmonized).",
             "", "## Sites (pixels with occurrence frequency >= 5%, grouped within 25 m buffers)", ""]
    if sites:
        lines.append("| lat | lon | pixels | highest OF | persistence | first hot | last hot |")
        lines.append("|---|---|---|---|---|---|---|")
        for s in sites:
            lines.append(f"| {s['lat']} | {s['lon']} | {s['pixels']} | {s['of_max']:.1%} | {s['persistence']} | {s['first_hot']} | {s['last_hot']} |")
    else:
        lines.append("None. A non-detection is not evidence of no flaring (see caveats).")
    lines += ["", "OF is the share of all acquisitions with data, cloudy or clear, on which the pixel was hot. "
              "It is not a share of time and not a volume.", "",
              "## Month by month", "", "| month | acquisitions | clear at point (CLP < 0.4) | with a hot pixel |", "|---|---|---|---|"]
    lines += [f"| {k} | {v[0]} | {v[1]} | {v[2]} |" for k, v in sorted(months.items())]
    lines += ["", "## Caveats", "",
              "- Daytime only, about 10:30 local; one look every 2-5 days. Night flaring, short upsets and anything under cloud are missed.",
              "- DAFI is biased to flares above ~1,800 K and to persistent ones; enclosed combustors are invisible. No detection does not mean no flaring.",
              "- Hot industrial equipment (furnaces, kilns) can also trip the test. Check each site against imagery before calling it a flare.",
              "- Radiance is not flared volume; band 11 saturates on large flares.",
              "- A lead for questions to the operator or LDEQ, never violation evidence. Present with method and limits (CAMRA, La. R.S. 30:2383.1 et seq.).",
              "", f"Method: DAFI v2 (Faruolo et al., ERL 19:114053, 2024), MSI only. Cost of this run: {sh.pu:.2f} processing units, {sh.requests} new requests."]
    (outdir / "report.md").write_text("\n".join(lines) + "\n")


def parse_event_time(s, end=False):
    s = s.strip()
    if not s:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        d = dt.date.fromisoformat(s)
        return ("date", d)
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return ("time", t)


def cmd_compare(a):
    scan = Path(a.scan_dir)
    with open(scan / "scenes.csv") as f:
        scenes = list(csv.DictReader(f))
    with open(a.reported) as f:
        events = list(csv.DictReader(f))
    if not events or not ({"date"} <= set(events[0]) or {"start", "end"} <= set(events[0])):
        print("reported CSV needs a 'date' column, or 'start' and 'end'", file=sys.stderr)
        return EXIT_USAGE
    spans = []
    for e in events:
        s = parse_event_time(e.get("start") or e.get("date", ""))
        t = parse_event_time(e.get("end") or e.get("date", "") or e.get("start", ""))
        if not s:
            continue
        lo = s[1] if s[0] == "date" else s[1].date()
        hi = (t or s)[1] if (t or s)[0] == "date" else (t or s)[1].date()
        spans.append((lo, hi, e))
    win = dt.timedelta(days=a.window_days)
    leads, quiet, unobservable = [], [], []
    for sc in scenes:
        day = dt.datetime.fromisoformat(sc["time_utc"].replace("Z", "+00:00")).date()
        hot = int(sc["hot_pixels"]) > 0
        near = [e for lo, hi, e in spans if lo - win <= day <= hi + win]
        if hot and not near:
            leads.append(sc)
    for lo, hi, e in spans:
        looks = [sc for sc in scenes if lo <= dt.datetime.fromisoformat(sc["time_utc"].replace("Z", "+00:00")).date() <= hi]
        clear = [sc for sc in looks if sc["clp_at_point"] not in ("", "None") and float(sc["clp_at_point"]) < 0.4]
        if clear and not any(int(sc["hot_pixels"]) > 0 for sc in clear):
            quiet.append((e, clear))
        elif not clear:
            unobservable.append(e)
    print("EXPLORATORY: matching satellite looks to reported events is untested; outputs are leads only.")
    print(f"Upstream detector: {json.load(open(scan / 'sites.json'))['tier']}")
    print(f"\nHot acquisitions with no reported event within {a.window_days} day(s): {len(leads)}")
    for sc in leads:
        print(f"  {sc['time_utc']}  hot pixels {sc['hot_pixels']}  max NHI {sc['max_nhi_swnir']}  max L11 {sc['max_l11']}")
    print(f"\nReported events spanning a clear look with no hot pixel: {len(quiet)} "
          "(not contradictions: enclosed, smokeless or low-rate flaring is invisible)")
    for e, clear in quiet:
        print(f"  {e.get('date') or e.get('start')} {e.get('source', '')}: clear looks {', '.join(sc['time_utc'][:10] for sc in clear)}")
    print(f"\nReported events with no clear look (cloud, night or between overpasses): {len(unobservable)}")
    for e in unobservable:
        print(f"  {e.get('date') or e.get('start')} {e.get('source', '')} {e.get('description', '')[:80]}")
    routine = sum(1 for sc in scenes if int(sc["hot_pixels"]) > 0)
    print(f"\n{routine} of {len(scenes)} acquisitions had a hot pixel. Routine flaring is often lawful and unreported; "
          "a hot day without a report is a question for the operator or LDEQ, not a finding.")
    return 0


# ---------------------------------------------------------------- test (A)

BOX = (26.0, 33.5, -104.5, -88.0)            # S, N, W, E
EXCLUDED = (30.053, -90.669)                 # read during the build
TEST_START, TEST_END = dt.date(2015, 6, 23), dt.date(2023, 12, 31)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_points():
    base = fetch_dafi("GF_2023")
    for ext, h in GF_2023_SHA.items():
        got = sha256(str(base) + ext)
        if got != h:
            raise SourceError(f"GF_2023{ext} SHA-256 {got} is not the declared reference {h}; stopping")
    g23, g25 = read_dafi("GF_2023"), read_dafi("GF_2025")
    s, n, w, e = BOX
    sites = [r for r in g23 if r["OF_MSI_%"] is not None and s <= r["Lat"] <= n and w <= r["Lon"] <= e]
    n_box = len(sites)
    sites = [r for r in sites if haversine_m(r["Lat"], r["Lon"], *EXCLUDED) > 500]
    rng = np.random.default_rng(20261210)
    avoid = [(r["Lat"], r["Lon"]) for r in g23 + g25] + [EXCLUDED]
    avoid = np.array(avoid)
    controls = []
    while len(controls) < 20:
        lat, lon = rng.uniform(s, n), rng.uniform(w, e)
        near = avoid[(np.abs(avoid[:, 0] - lat) < 0.05) & (np.abs(avoid[:, 1] - lon) < 0.06)]
        if any(haversine_m(lat, lon, a_, b_) < 3000 for a_, b_ in near):
            continue
        controls.append((round(float(lat), 5), round(float(lon), 5)))
    return n_box, sites, controls


def point_of(sh, lat, lon, area):
    """Highest pixel OF over the test window within `area`: 'radius' (100 m, test A and all
    controls) or 'trunc' (the catalogue point's truncation cell widened by 30 m, test A2)."""
    epsg, box, xy, scenes = acquisitions(sh, lat, lon, 150, TEST_START, TEST_END)
    if not scenes:
        return None, 0
    of, n, _, _, _, _ = pixel_of(scenes, scenes[0]["mask"].shape)
    X, Y = pixel_centres(box, of.shape)
    if area == "radius":
        sel = np.hypot(X - xy[0], Y - xy[1]) <= 100
    else:
        plon, plat = transformer(epsg, inverse=True).transform(X, Y)
        mlat = 30.0 / 111320.0
        mlon = 30.0 / (111320.0 * math.cos(math.radians(lat)))
        slat, slon = (1 if lat >= 0 else -1), (1 if lon >= 0 else -1)
        la0, la1 = sorted((lat, lat + 0.001 * slat))
        lo0, lo1 = sorted((lon, lon + 0.001 * slon))
        sel = (plat >= la0 - mlat) & (plat <= la1 + mlat) & (plon >= lo0 - mlon) & (plon <= lo1 + mlon)
    vals = of[sel & np.isfinite(of)]
    return (float(vals.max()) if vals.size else None), len(scenes)


def test2_points():
    """Test (A2): 30 unread GF_2023 MSI sites worldwide and 20 controls 1.5 km from them."""
    base = fetch_dafi("GF_2023")
    for ext, h in GF_2023_SHA.items():
        got = sha256(str(base) + ext)
        if got != h:
            raise SourceError(f"GF_2023{ext} SHA-256 {got} is not the declared reference {h}; stopping")
    g23, g25 = read_dafi("GF_2023"), read_dafi("GF_2025")
    s, n, w, e = BOX
    pool = [r for r in g23 if r["OF_MSI_%"] is not None and not (s <= r["Lat"] <= n and w <= r["Lon"] <= e)]
    rng = np.random.default_rng(20261211)
    sites = [pool[i] for i in rng.choice(len(pool), 30, replace=False)]
    allsites = np.array([(r["Lat"], r["Lon"]) for r in g23 + g25])
    controls = []
    for r in sites:
        if len(controls) == 20:
            break
        for _ in range(50):
            b = math.radians(rng.uniform(0, 360))
            dlat = 1500 * math.cos(b) / 111320.0
            dlon = 1500 * math.sin(b) / (111320.0 * math.cos(math.radians(r["Lat"])))
            lat, lon = r["Lat"] + dlat, r["Lon"] + dlon
            near = allsites[(np.abs(allsites[:, 0] - lat) < 0.03) & (np.abs(allsites[:, 1] - lon) < 0.06)]
            if all(haversine_m(lat, lon, a_, b_) >= 1000 for a_, b_ in near):
                controls.append((round(lat, 5), round(lon, 5)))
                break
    return len(pool), sites, controls


TESTS = {
    "reproduce": {"name": "A", "points": lambda: test_points(), "area": "radius", "n_sites": 23,
                  "recall": 20, "caps": (3000.0, 1500)},
    "reproduce2": {"name": "A2", "points": lambda: test2_points(), "area": "trunc", "n_sites": 30,
                   "recall": 26, "caps": (2000.0, 1500)},
}


def cmd_validate(a):
    spec = TESTS[a.which]
    name = spec["name"]
    try:
        n_pool, sites, controls = spec["points"]()
    except SourceError as exc:
        print(f"INCOMPLETE: {exc}", file=sys.stderr)
        return EXIT_SOURCE
    est_scenes = (TEST_END - TEST_START).days * 0.3
    print(f"Test ({name}): {len(sites)} sites (from {n_pool} eligible), {len(controls)} controls")
    print(f"Estimate: ~{est_scenes:.0f} acquisitions per point at most, ~{est_scenes * 0.035 * (len(sites) + len(controls)):.0f} PU, "
          f"~{17 * (len(sites) + len(controls))} requests; budget {spec['caps'][0]:.0f} PU / {spec['caps'][1]} requests")
    if a.dry_run:
        for r in sites:
            print("site", json.dumps({"lat": r["Lat"], "lon": r["Lon"], "country": r["Country"], "sensor": r["Source Col"], "of_msi_pct": r["OF_MSI_%"]}))
        for c in controls:
            print("control", json.dumps({"lat": c[0], "lon": c[1]}))
        return 0
    ledger = Ledger(CACHE / f"test-{name}-ledger.json", *spec["caps"])
    sh = SH(ledger)
    results, incomplete = [], []
    points = [("site", r["Lat"], r["Lon"], r["OF_MSI_%"]) for r in sites] + \
             [("control", c[0], c[1], None) for c in controls]

    def one(pt):
        kind, lat, lon, ref = pt
        try:
            of, nacq = point_of(sh, lat, lon, spec["area"] if kind == "site" else "radius")
        except SourceError as exc:
            print(f"{kind} {lat},{lon}: INCOMPLETE ({exc})", flush=True)
            return None, {"kind": kind, "lat": lat, "lon": lon, "error": str(exc)[:300]}
        row = {"kind": kind, "lat": lat, "lon": lon, "dafi_of_msi_pct": ref, "acquisitions": nacq,
               "skill_of_pct": None if of is None else round(100 * of, 2)}
        print(json.dumps(row), flush=True)
        return row, None

    # Points run concurrently because each multi-date request takes tens of seconds on the
    # server; the requests themselves are the same as a serial run.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=6) as pool:
        for row, bad in pool.map(one, points):
            if row:
                results.append(row)
            if bad:
                incomplete.append(bad)
    out = {"test": name, "run": dt.datetime.now(dt.timezone.utc).isoformat(), "ledger": ledger.d,
           "results": results, "incomplete": incomplete}
    if incomplete:
        out["verdict"] = "INCOMPLETE"
    else:
        S = [r for r in results if r["kind"] == "site"]
        C = [r for r in results if r["kind"] == "control"]
        found = sum(1 for r in S if (r["skill_of_pct"] or 0) >= 5)
        ratios = [(r["skill_of_pct"] or 0) / r["dafi_of_msi_pct"] for r in S]
        med = float(np.median(ratios))
        from scipy.stats import spearmanr
        rho = float(spearmanr([r["skill_of_pct"] or 0 for r in S], [r["dafi_of_msi_pct"] for r in S]).statistic)
        flagged = sum(1 for r in C if (r["skill_of_pct"] or 0) >= 5)
        c1, c2, c3 = found >= spec["recall"], (0.75 <= med <= 1.33 and rho >= 0.5), flagged <= 1
        complete = len(S) == spec["n_sites"] and len(C) == 20
        out.update({"recall": f"{found}/{len(S)}", "median_ratio": round(med, 3), "spearman": round(rho, 3),
                    "controls_flagged": f"{flagged}/{len(C)}", "criteria": [c1, c2, c3],
                    "verdict": ("PASS" if (c1 and c2 and c3) else "FAIL") if complete else "INCOMPLETE"})
    p = CACHE / f"test-{name}-result.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("results",)}, indent=1))
    print(f"Saved {p}")
    return {"PASS": 0, "FAIL": EXIT_FAIL}.get(out["verdict"], EXIT_SOURCE)


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(prog="flare.py", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    c = sub.add_parser("catalog")
    c.add_argument("--lat", type=float, required=True)
    c.add_argument("--lon", type=float, required=True)
    c.add_argument("--radius-km", type=float, default=5.0)
    s = sub.add_parser("scan")
    s.add_argument("--lat", type=float, required=True)
    s.add_argument("--lon", type=float, required=True)
    s.add_argument("--start", required=True)
    s.add_argument("--end", required=True)
    s.add_argument("--radius-m", type=float, default=300.0)
    s.add_argument("--out", default="flare-scan")
    s.add_argument("--yes", action="store_true")
    m = sub.add_parser("compare")
    m.add_argument("scan_dir")
    m.add_argument("--reported", required=True)
    m.add_argument("--window-days", type=int, default=1)
    v = sub.add_parser("validate")
    v.add_argument("which", choices=["reproduce", "reproduce2"])
    v.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    return {"health": cmd_health, "catalog": cmd_catalog, "scan": cmd_scan,
            "compare": cmd_compare, "validate": cmd_validate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
