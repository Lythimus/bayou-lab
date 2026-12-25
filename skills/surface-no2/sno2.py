"""Gulf South daily-maximum surface NO2 at 0.01 deg from TEMPO, gridMET, GEOS-CF and static layers.

Method from Murray, Kolker, Kirshenbaum & Hughes, ACS ES&T Air 3(11):3067-3081 (2026),
doi 10.1021/acsestair.6c00187, written from the article and its SI only.

Subcommands: health | fetch <input> | sites | features | train | report. See SKILL.md.
Every path to data is an argument: this script never chooses where data lives.
"""
import argparse
import csv
import datetime as dt
import io
import json
import math
import os
import sys
import time
import urllib.parse
import zipfile
from pathlib import Path

# Stored keys come from scripts/bayou_creds.py: environment, then the OS keyring, then the file.
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
try:
    import bayou_creds
except ImportError:  # a copy of this skill folder alone carries no stored keys
    bayou_creds = None

W, E, S, N = -98.9, -88.83, 28.6, 33.4          # article sec. 1.1
START, END = dt.date(2023, 8, 2), dt.date(2025, 6, 30)
RES = 0.01
# Grid cell centres. Cell i spans [S + i*RES, S + (i+1)*RES).
NLAT = int(round((N - S) / RES))
NLON = int(round((E - W) / RES))
LOCAL_OFFSET_H = -6   # AQS "Date Local" is local standard time; the whole box is in Central time
CLOUD_CUT = 0.2       # config S
TEST_RESULT = None    # set from validation/result.json when present

UA = {"User-Agent": "bayou-lab-surface-no2/1 (+research)"}


def die(msg):
    sys.exit(f"sno2: {msg}")


def cell_index(lat, lon):
    return int(math.floor((lat - S) / RES)), int(math.floor((lon - W) / RES))


def cell_centre(i, j):
    return S + (i + 0.5) * RES, W + (j + 0.5) * RES


def daterange(a=START, b=END):
    d = a
    while d <= b:
        yield d
        d += dt.timedelta(days=1)


# ---------------------------------------------------------------- downloads

def http_get(url, dest, session=None, timeout=300, retries=4):
    """Download url to dest atomically; skip if dest exists. Returns bytes written (0 if skipped)."""
    import requests
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    s = session or requests
    for k in range(retries):
        try:
            with s.get(url, headers=UA, timeout=timeout, stream=True) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                n = 0
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
                        n += len(chunk)
                tmp.replace(dest)
                return n
        except Exception as e:  # network errors are retried; HTTP 4xx is not worth retrying
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code and 400 <= code < 500 or k == retries - 1:
                raise
            time.sleep(5 * (k + 1))


AQS = "https://aqs.epa.gov/aqsweb/airdata/"


def fetch_aqs(data):
    out = Path(data) / "aqs"
    tot = 0
    for name in ["hourly_42602_2023.zip", "hourly_42602_2024.zip", "hourly_42602_2025.zip",
                 "aqs_monitors.zip", "aqs_sites.zip"]:
        tot += http_get(AQS + name, out / name)
    print(f"aqs: {tot/1e6:.1f} MB downloaded to {out}")


def read_zip_csv(path):
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(name) as fh:
            yield from csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"))


def site_id(r):
    num = r.get("Site Num") or r.get("Site Number")
    return f"{int(r['State Code']):02d}-{int(r['County Code']):03d}-{int(num):04d}"


def build_sites(data):
    """Daily maximum target and the site list. Writes aqs/daily_max.csv and aqs/sites.csv."""
    d = Path(data) / "aqs"
    hours = {}   # (site, poc, date) -> {hour: value}
    meta = {}
    for y in (2023, 2024, 2025):
        for r in read_zip_csv(d / f"hourly_42602_{y}.zip"):
            try:
                lat, lon = float(r["Latitude"]), float(r["Longitude"])
            except ValueError:
                continue
            if not (S <= lat < N and W <= lon < E):
                continue
            day = dt.date.fromisoformat(r["Date Local"])
            if not (START <= day <= END):
                continue
            if r["Sample Measurement"] in ("", None):
                continue
            sid = site_id(r)
            hours.setdefault((sid, int(r["POC"]), day), {})[int(r["Time Local"][:2])] = \
                float(r["Sample Measurement"])
            meta.setdefault(sid, {"site": sid, "lat": lat, "lon": lon,
                                  "state": r["State Name"], "county": r["County Name"],
                                  "name": r.get("Site Num", "")})
    # Days with any missing hour are dropped (article 2.1.1); lowest complete POC wins.
    best = {}
    for (sid, poc, day), h in hours.items():
        if len(h) < 24:
            continue
        k = (sid, day)
        if k not in best or poc < best[k][0]:
            best[k] = (poc, max(h.values()))
    rows = sorted((sid, day.isoformat(), poc, v) for (sid, day), (poc, v) in best.items())
    with open(d / "daily_max.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "date", "poc", "no2_max_ppb"])
        w.writerows(rows)
    near = near_road_sites(d, set(meta))
    sites_with_days = {r[0] for r in rows}
    with open(d / "sites.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "lat", "lon", "state", "county", "near_road", "cell_i", "cell_j", "days"])
        for sid in sorted(sites_with_days):
            m = meta[sid]
            i, j = cell_index(m["lat"], m["lon"])
            w.writerow([sid, m["lat"], m["lon"], m["state"], m["county"], int(sid in near), i, j,
                        sum(1 for r in rows if r[0] == sid)])
    print(f"sites: {len(sites_with_days)} with a complete day; {len(rows)} site-days; "
          f"near-road {len(near & sites_with_days)}")


def near_road_sites(d, sids):
    """EPA near-road monitors: 42602 monitors whose network or objective says near-road."""
    near = set()
    for r in read_zip_csv(d / "aqs_monitors.zip"):
        if r.get("Parameter Code") != "42602":
            continue
        try:
            sid = site_id(r)
        except ValueError:   # non-US rows carry letter state codes ("CC" is Canada)
            continue
        if sid not in sids:
            continue
        # The Networks field carries "NEAR ROAD" for the EPA near-road network (50 m of a road).
        if "NEAR ROAD" in str(r.get("Networks", "")).upper():
            near.add(sid)
    return near


# ---------------------------------------------------------------- GEOS-CF v1 (NCCS OPeNDAP)

GCF = "https://opendap.nccs.nasa.gov/dods/gmao/geos-cf/assim/"
GCF_VARS = {  # feature name -> (collection, variable, scale to feature units)
    "geos_no2": ("chm_tavg_1hr_g1440x721_v1", "no2", 1e9),     # mol/mol -> ppb
    "geos_o3": ("chm_tavg_1hr_g1440x721_v1", "o3", 1e9),
    "geos_co": ("chm_tavg_1hr_g1440x721_v1", "co", 1e9),
    "geos_hcho": ("chm_tavg_1hr_g1440x721_v1", "hcho", 1e9),
    "geos_so2": ("chm_tavg_1hr_g1440x721_v1", "so2", 1e9),
    "PM25_RH35_GCC": ("chm_tavg_1hr_g1440x721_v1", "pm25_rh35_gcc", 1.0),
    "ZPBL": ("met_tavg_1hr_g1440x721_x1", "zpbl", 1.0),
}
GCF_T0 = dt.datetime(2018, 1, 1, 0, 30)     # first time step of the v1 assim collections
# Model grid indices covering the study box with a one-cell margin for bilinear interpolation.
GCF_LAT = (474, 494)   # 28.5 .. 33.5 N
GCF_LON = (324, 366)   # -99.0 .. -88.5 E
GCF_BLOCK = 240        # hours per request: the server's cost is per time step, not per cell


def dods_first_array(raw):
    """First array of a DAP2 .dods response: XDR length twice, then big-endian float32."""
    import numpy as np
    k = raw.index(b"\nData:\n") + len(b"\nData:\n")
    n = int.from_bytes(raw[k:k + 4], "big")
    return np.frombuffer(raw[k + 8:k + 8 + 4 * n], dtype=">f4").astype("float32")


def gcf_hours():
    """UTC hour indices spanning local (UTC-6) days START..END."""
    t0 = dt.datetime.combine(START, dt.time(0)) - dt.timedelta(hours=LOCAL_OFFSET_H)
    t1 = dt.datetime.combine(END + dt.timedelta(days=1), dt.time(0)) - dt.timedelta(hours=LOCAL_OFFSET_H)
    k0 = int((t0 - GCF_T0).total_seconds() // 3600) + 1   # first stamp at or after t0 (stamps at :30)
    k1 = int((t1 - GCF_T0).total_seconds() // 3600)        # last stamp before t1
    return k0, k1


def fetch_geoscf(data, workers=3):
    import numpy as np
    import requests
    from concurrent.futures import ThreadPoolExecutor
    out = Path(data) / "geoscf" / "blocks"
    out.mkdir(parents=True, exist_ok=True)
    k0, k1 = gcf_hours()
    (la0, la1), (lo0, lo1) = GCF_LAT, GCF_LON
    shape = (la1 - la0 + 1, lo1 - lo0 + 1)
    jobs = []
    for feat, (coll, var, _) in GCF_VARS.items():
        for b in range(k0, k1 + 1, GCF_BLOCK):
            e = min(b + GCF_BLOCK - 1, k1)
            dest = out / f"{var}_{b}_{e}.npy"
            if not dest.exists():
                jobs.append((coll, var, b, e, dest))
    print(f"geoscf: {len(jobs)} blocks to fetch, hours {k0}..{k1}", flush=True)
    sess = requests.Session()
    moved = [0]

    def one(job):
        coll, var, b, e, dest = job
        # Chemistry fields carry a one-level lev axis; met surface fields such as zpbl do not.
        lev = "[0]" if coll.startswith("chm_") else ""
        url = f"{GCF}{coll}.dods?{var}.{var}[{b}:{e}]{lev}[{la0}:{la1}][{lo0}:{lo1}]"
        for k in range(5):
            try:
                r = sess.get(url, headers=UA, timeout=600)
                r.raise_for_status()
                a = dods_first_array(r.content).reshape((e - b + 1,) + shape)
                np.save(dest.with_suffix(".tmp.npy"), a)
                dest.with_suffix(".tmp.npy").replace(dest)
                moved[0] += len(r.content)
                return
            except Exception as ex:
                if k == 4:
                    print(f"FAILED {dest.name}: {ex!r}", flush=True)
                    return
                time.sleep(20 * (k + 1))

    with ThreadPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(one, jobs), 1):
            if n % 20 == 0:
                print(f"  {n}/{len(jobs)} blocks, {moved[0]/1e6:.0f} MB", flush=True)
    print(f"geoscf: done, {moved[0]/1e6:.0f} MB moved", flush=True)
    geoscf_daily(data)


def geoscf_daily(data):
    """Daily means over local days from the hourly blocks -> geoscf/daily.npz (feature units)."""
    import numpy as np
    d = Path(data) / "geoscf"
    k0, k1 = gcf_hours()
    days = list(daterange())
    out = {}
    for feat, (coll, var, scale) in GCF_VARS.items():
        blocks = sorted(d.glob(f"blocks/{var}_*.npy"), key=lambda p: int(p.stem.split("_")[-2]))
        if not blocks:
            continue
        hourly = np.concatenate([np.load(p) for p in blocks])
        if hourly.shape[0] != k1 - k0 + 1:
            die(f"geoscf {var}: {hourly.shape[0]} hours, expected {k1 - k0 + 1}; rerun fetch")
        hourly = np.where(hourly > 1e14, np.nan, hourly) * scale   # GrADS fill is 1e15
        out[feat] = hourly.reshape(len(days), 24, *hourly.shape[1:]).mean(axis=1).astype("float32")
    (la0, la1), (lo0, lo1) = GCF_LAT, GCF_LON
    np.savez_compressed(d / "daily.npz", lat=-90 + 0.25 * np.arange(la0, la1 + 1),
                        lon=-180 + 0.25 * np.arange(lo0, lo1 + 1),
                        dates=np.array([x.isoformat() for x in days]), **out)
    print(f"geoscf: daily means for {sorted(out)} -> {d/'daily.npz'}")


# ---------------------------------------------------------------- GEOS-CF v2 hindcast (NCCS datashare)

GCF2 = "https://portal.nccs.nasa.gov/datashare/gmao/geos-cf/v2_hindcast/ana/"
# One global file per hour, each variable a single gzipped global chunk (checked 2026-12-24), so
# the box cannot be cut out remotely but the other ~60 variables can be left behind. aqc holds the
# same NO2 array as chm in a file a tenth the size; only HCHO needs chm. v1's pm25_rh35_gcc is
# v2's PM25_RH35; the feature keeps its name.
GCF2_VARS = {  # feature name -> (collection, variable, scale to feature units, units expected)
    "geos_no2": ("aqc", "NO2", 1e9, "mol mol-1"),
    "geos_o3": ("aqc", "O3", 1e9, "mol mol-1"),
    "geos_co": ("aqc", "CO", 1e9, "mol mol-1"),
    "geos_hcho": ("chm", "HCHO", 1e9, "mol mol-1"),
    "geos_so2": ("aqc", "SO2", 1e9, "mol mol-1"),
    "PM25_RH35_GCC": ("aqc", "PM25_RH35", 1.0, "ug m-3"),
    "ZPBL": ("met", "ZPBL", 1.0, "m"),
}
GCF2_FEATS = list(GCF2_VARS)
GCF2_HINDCAST_END = dt.datetime(2025, 8, 4, 8, 30)     # its last hour; v2/ana starts the hour after
GCF2_ANA = "https://opendap.nccs.nasa.gov/dods/gmao/geos-cf/v2/ana/"      # subsets on the server
GCF2_HOUR_BYTES = 8.7e6             # moved per hour of data (measured 2026-12-24)
RANGE_BLOCK = 65536                 # metadata reads are rounded out to this
_SESSION = {}


def gcf2_stamps(day):
    """The 24 UTC half-hour stamps of one local (UTC-6) day."""
    t0 = dt.datetime.combine(day, dt.time(0, 30)) - dt.timedelta(hours=LOCAL_OFFSET_H)
    return [t0 + dt.timedelta(hours=h) for h in range(24)]


def gcf2_url(coll, stamp):
    return (f"{GCF2}Y{stamp:%Y}/M{stamp:%m}/D{stamp:%d}/CF2_hindcast.{coll}_tavg_1hr_glo_"
            f"L1440x721_slv.{stamp:%Y%m%d_%H%M}z.R0.nc4")


def range_get(url, a, b, retries=6):
    """Bytes [a, b) of url and the file's full size. A 404 is FileNotFoundError, not retried."""
    import requests
    s = _SESSION.setdefault(os.getpid(), None) or requests.Session()
    _SESSION[os.getpid()] = s
    for k in range(retries):
        try:
            r = s.get(url, headers={**UA, "Range": f"bytes={a}-{b - 1}"}, timeout=60)
            if r.status_code == 404:
                raise FileNotFoundError(url)
            r.raise_for_status()
            if r.status_code != 206:
                raise OSError(f"no range support (HTTP {r.status_code})")
            size = int(r.headers["Content-Range"].split("/")[1])
            if len(r.content) != min(b, size) - a:
                raise OSError(f"short read of {url}")
            return r.content, size
        except FileNotFoundError:
            raise
        except (requests.RequestException, OSError):
            if k == retries - 1:
                raise
            time.sleep(3 * (k + 1))


class RangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP ranges: small reads through a block cache, large ones
    (a variable's chunk) passed straight through."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        first, self.size = range_get(url, 0, RANGE_BLOCK)
        self.cache = {0: first}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def _block(self, k):
        if k not in self.cache:
            a = k * RANGE_BLOCK
            self.cache[k] = range_get(self.url, a, min(self.size, a + RANGE_BLOCK))[0]
        return self.cache[k]

    def readinto(self, buf):
        a, n = self.pos, max(0, min(len(buf), self.size - self.pos))
        if n > RANGE_BLOCK:
            d = range_get(self.url, a, a + n)[0]
        elif n:
            k0, k1 = a // RANGE_BLOCK, (a + n - 1) // RANGE_BLOCK
            d = b"".join(self._block(k) for k in range(k0, k1 + 1))[a - k0 * RANGE_BLOCK:][:n]
        else:
            return 0
        buf[:n] = d
        self.pos += n
        return n


def gcf_axes():
    """Latitudes and longitudes of the kept box, the same for v1 and v2."""
    import numpy as np
    (la0, la1), (lo0, lo1) = GCF_LAT, GCF_LON
    return -90 + 0.25 * np.arange(la0, la1 + 1), -180 + 0.25 * np.arange(lo0, lo1 + 1)


def _axis_slice(have, want, name):
    """Slice of a file's axis equal to the wanted coordinates; ValueError if it has none."""
    import numpy as np
    k = int(np.argmin(np.abs(have - want[0])))
    s = slice(k, k + len(want))
    if have[s].shape != want.shape or not np.allclose(have[s], want, atol=1e-6):
        raise ValueError(f"{name} axis does not contain the study box on a 0.25 degree grid")
    return s


def gcf2_hour(stamp):
    """Every feature's box for one hour, in the file's units. Checks the file's own time, grid
    and units, so a renamed or changed file is an error, not a wrong feature."""
    import h5py
    lat, lon = gcf_axes()
    out = {}
    for coll in dict.fromkeys(v[0] for v in GCF2_VARS.values()):
        url = gcf2_url(coll, stamp)
        with h5py.File(RangeFile(url), "r") as f:
            t = f["time"].attrs
            got = (int(t["begin_date"][0]), int(t["begin_time"][0]) + round(float(f["time"][0])) * 100)
            if got != (int(f"{stamp:%Y%m%d}"), int(f"{stamp:%H%M}00")):
                raise ValueError(f"{url} holds time {got}")
            sla, slo = _axis_slice(f["lat"][:], lat, "lat"), _axis_slice(f["lon"][:], lon, "lon")
            for feat, (c, var, _, unit) in GCF2_VARS.items():
                if c != coll:
                    continue
                u = f[var].attrs["units"]
                u = u.decode() if isinstance(u, bytes) else str(u)
                if u.strip() != unit:
                    raise ValueError(f"{url} {var} is in {u!r}, expected {unit!r}")
                a = f[var][...]
                out[feat] = a.reshape(a.shape[-2:])[sla, slo].astype("float32")
    return out


def _ana_get(query, timeout, tries=6):
    """GET from the subsetting server, which now and then accepts a request and never answers:
    give up early and ask again."""
    import requests
    for k in range(tries):
        try:
            r = requests.get(GCF2_ANA + query, headers=UA, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def gcf2_ana_span(coll="aqc"):
    """First and last hour of the running v2 analysis on the subsetting server."""
    import re
    r = _ana_get(f"{coll}_tavg_1hr_glo_L1440x721_slv.das", timeout=15)
    axis = re.search(r"\n\s*time \{(.*?)\}", r.text, re.S).group(1)      # lat and lon have these too
    ends = [dt.datetime.strptime(re.search(rf'String {k} "([^"]+)"', axis).group(1), "%H:%Mz%d%b%Y")
            for k in ("minimum", "maximum")]
    size = int(re.search(r'String grads_size "(\d+)"', axis).group(1))
    if size != (ends[1] - ends[0]).total_seconds() / 3600 + 1:
        raise ValueError(f"{coll}: {size} time steps do not fill {ends[0]} to {ends[1]} hourly")
    return tuple(ends)


def gcf2_ana_hours(stamps):
    """Every feature's box for consecutive hours of the running analysis: {feature: (n, lat, lon)}."""
    (la0, la1), (lo0, lo1) = GCF_LAT, GCF_LON
    out, span = {}, {}
    for feat, (coll, var, _, _) in GCF2_VARS.items():
        t0, t1 = span[coll] = span.get(coll) or gcf2_ana_span(coll)
        if stamps[0] < t0 or stamps[-1] > t1:
            raise ValueError(f"v2 analysis {coll} covers {t0} to {t1}, not {stamps[0]} to {stamps[-1]}")
        a = int((stamps[0] - t0).total_seconds() // 3600)
        b, v = a + len(stamps) - 1, var.lower()
        lev = "" if coll == "met" else "[0]"
        q = (f"{coll}_tavg_1hr_glo_L1440x721_slv.dods?{v}.{v}[{a}:{b}]{lev}"
             f"[{la0}:{la1}][{lo0}:{lo1}]")
        # The cost is per time step, so allow more time for longer requests.
        out[feat] = dods_first_array(_ana_get(q, timeout=30 + 3 * len(stamps)).content).reshape(
            len(stamps), la1 - la0 + 1, lo1 - lo0 + 1)
    return out


def gcf2_day(day):
    """{feature: (24, lat, lon)} for one local day, from the hindcast, the running analysis, or
    both on 2025-08-04, where one ends and the other starts."""
    import numpy as np
    stamps = gcf2_stamps(day)
    old = [t for t in stamps if t <= GCF2_HINDCAST_END]
    new = stamps[len(old):]
    hours = [gcf2_hour(t) for t in old]
    parts = {f: [h[f] for h in hours] for f in GCF2_FEATS}
    if new:
        for f, a in gcf2_ana_hours(new).items():
            parts[f].extend(a)
    return {f: np.stack(v) for f, v in parts.items()}


def _gcf2_block(data, day):
    return Path(data) / "geoscf" / "blocks_v2" / f"{day.isoformat()}.npz"


def _gcf2_day(job):
    """Fetch one local day's 24 hours into its block. Returns (day, None) or (day, reason)."""
    import numpy as np
    data, day = job
    try:
        hours = gcf2_day(day)
    except Exception as e:      # any failed hour fails the day; nothing is averaged over fewer
        return day, repr(e)
    dest = _gcf2_block(data, day)
    tmp = dest.with_name(dest.name + ".part")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **hours)
    tmp.replace(dest)
    return day, None


def fetch_geoscf_v2(data, start=START, end=END, workers=4, yes=False):
    """GEOS-CF v2 (hindcast, then the running analysis), one block per local day (resumable), then the same daily.npz v1
    writes. Workers are processes: h5py holds one lock for every file object in a process."""
    import numpy as np
    from multiprocessing import Pool
    if start < START or start > end:
        die(f"the v2 fetch needs {START} <= start <= end, got {start} to {end}")
    if gcf2_stamps(end)[-1] > GCF2_HINDCAST_END:
        last = gcf2_ana_span()[1]
        if gcf2_stamps(end)[-1] > last:
            die(f"GEOS-CF v2 runs to {last:%Y-%m-%d %H:%M}Z, which does not complete local day {end}")
    old = Path(data) / "geoscf" / "daily.npz"
    if old.exists() and geoscf_source(data) != "v2":
        die(f"{old} holds GEOS-CF v1; fetch v2 into a new --data folder")
    days = list(daterange(start, end))
    todo = [d for d in days if not _gcf2_block(data, d).exists()]
    hind = sum(t <= GCF2_HINDCAST_END for d in todo for t in gcf2_stamps(d))
    est = hind * GCF2_HOUR_BYTES + (len(todo) * 24 - hind) * 21 * 43 * 4 * len(GCF2_FEATS)
    print(f"geoscf v2: {len(todo)} of {len(days)} days to fetch, about {est / 1e9:.1f} GB to move "
          f"(about {len(days) * 0.6:.0f} MB kept)", flush=True)
    if est > GATE_BYTES and not yes:
        die(f"that is over the {GATE_BYTES / 1e6:.0f} MB gate; rerun with --yes to agree")
    _gcf2_block(data, start).parent.mkdir(parents=True, exist_ok=True)
    jobs, failed, t0 = [(str(data), d) for d in todo], [], time.time()

    def drain(results):
        for n, (day, err) in enumerate(results, 1):
            if err:
                failed.append(day)
                print(f"FAILED {day}: {err}", flush=True)
            if n % 10 == 0:
                left = (time.time() - t0) / n * (len(jobs) - n) / 3600
                print(f"  {n}/{len(jobs)} days, about {left:.1f} h left", flush=True)

    if workers == 1:
        drain(map(_gcf2_day, jobs))
    elif jobs:
        with Pool(workers) as pool:
            drain(pool.imap_unordered(_gcf2_day, jobs))
    if failed:
        die(f"geoscf v2: {len(failed)} days failed ({', '.join(map(str, sorted(failed)[:5]))}); "
            "rerun to retry them. daily.npz was not written")
    geoscf_daily_v2(data, days)


def geoscf_source(data):
    """"v1" or "v2": which GEOS-CF the data folder's daily.npz was made from."""
    import numpy as np
    with np.load(Path(data) / "geoscf" / "daily.npz") as z:
        return "v2" if "source" in z and str(z["source"]).startswith("v2") else "v1"


def geoscf_daily_v2(data, days):
    """Daily means over local days from the v2 blocks -> geoscf/daily.npz (feature units)."""
    import numpy as np
    out = {f: [] for f in GCF2_FEATS}
    for d in days:
        z = np.load(_gcf2_block(data, d))
        for f in GCF2_FEATS:
            h = z[f]
            if h.shape[0] != 24:
                die(f"geoscf v2 {d} {f}: {h.shape[0]} hours, expected 24")
            h = np.where(h > 1e14, np.nan, h) * GCF2_VARS[f][2]
            out[f].append(h.mean(axis=0).astype("float32"))
    lat, lon = gcf_axes()
    p = Path(data) / "geoscf" / "daily.npz"
    np.savez_compressed(p, lat=lat, lon=lon, dates=np.array([d.isoformat() for d in days]),
                        source=np.array("v2"), **{f: np.stack(v) for f, v in out.items()})
    print(f"geoscf v2: daily means for {sorted(out)} -> {p}")


# ---------------------------------------------------------------- gridMET (THREDDS NCSS)

GRIDMET = "http://thredds.northwestknowledge.net:8080/thredds/ncss/grid/agg_met_{v}_1979_CurrentYear_CONUS.nc"
GRIDMET_VARS = {"rmax": "daily_maximum_relative_humidity", "rmin": "daily_minimum_relative_humidity",
                "vpd": "daily_mean_vapor_pressure_deficit",
                "srad": "daily_mean_shortwave_radiation_at_surface",
                "tmmn": "daily_minimum_temperature", "tmmx": "daily_maximum_temperature",
                "vs": "daily_mean_wind_speed", "pr": "precipitation_amount",
                "th": "daily_mean_wind_direction"}
GRIDMET_HALF = 0.07   # window half-width, deg: at least 3x3 gridMET cells (1/24 deg) around a site


def read_sites(data):
    with open(Path(data) / "aqs" / "sites.csv") as fh:
        return [dict(r, lat=float(r["lat"]), lon=float(r["lon"]), cell_i=int(r["cell_i"]),
                     cell_j=int(r["cell_j"]), near_road=int(r["near_road"]))
                for r in csv.DictReader(fh)]


def fetch_gridmet(data, workers=3):
    import requests
    from concurrent.futures import ThreadPoolExecutor
    out = Path(data) / "gridmet"
    sess = requests.Session()
    jobs = []
    for s in read_sites(data):
        la, lo = cell_centre(s["cell_i"], s["cell_j"])
        for short, name in GRIDMET_VARS.items():
            q = {"var": name, "north": la + GRIDMET_HALF, "south": la - GRIDMET_HALF,
                 "west": lo - GRIDMET_HALF, "east": lo + GRIDMET_HALF,
                 "time_start": f"{START - dt.timedelta(days=1)}T00:00:00Z",
                 "time_end": f"{END}T00:00:00Z", "accept": "netcdf"}
            jobs.append((GRIDMET.format(v=short) + "?" + urllib.parse.urlencode(q),
                         out / s["site"] / f"{short}.nc"))
    with ThreadPoolExecutor(workers) as ex:
        n = sum(ex.map(lambda j: http_get(j[0], j[1], session=sess, timeout=120), jobs))
    print(f"gridmet: {n/1e6:.1f} MB for {len(jobs)} site-variables -> {out}")


# ---------------------------------------------------------------- AlphaEarth Foundations (source.coop)

AEF_INDEX = "https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet"
AEF_YEAR = 2024        # the article used the 2024 embeddings for every year
AEF_OVR = 3            # GDAL OVERVIEW_LEVEL 3 = 160 m (~40 pixels a cell); overview pixels are
                       # renormalized means of the 10 m pixels (README)


def aef_index(data):
    """Index rows (tiles) of the AEF year that intersect the box; cached as CSV."""
    p = Path(data) / "aef" / f"index_{AEF_YEAR}.csv"
    if p.exists():
        return list(csv.DictReader(open(p)))
    import duckdb
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    df = con.execute(
        f"SELECT crs, path, utm_zone, utm_west, utm_south, utm_east, utm_north "
        f"FROM read_parquet('{AEF_INDEX}') WHERE year = {AEF_YEAR} "
        f"AND wgs84_east > {W - 0.1} AND wgs84_west < {E + 0.1} "
        f"AND wgs84_north > {S - 0.1} AND wgs84_south < {N + 0.1}").fetchdf()
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return list(csv.DictReader(open(p)))


def aef_tiles_for(cell_box, tiles):
    """Tiles in the cell's own UTM zone whose pixel arrays intersect the cell (a cell can
    straddle two tiles)."""
    from pyproj import Transformer
    la0, la1, lo0, lo1 = cell_box
    zone = f"{int((0.5 * (lo0 + lo1) + 180) // 6) + 1}N"
    hit = []
    for t in tiles:
        if t["utm_zone"] != zone:
            continue
        tr = Transformer.from_crs("EPSG:4326", t["crs"], always_xy=True)
        xs, ys = tr.transform([lo0, lo1, lo0, lo1], [la0, la0, la1, la1])
        if (max(xs) > float(t["utm_west"]) and min(xs) < float(t["utm_east"])
                and max(ys) > float(t["utm_south"]) and min(ys) < float(t["utm_north"])):
            hit.append(t)
    return hit


_AEF_MEMO = {}


def aef_overview(data, tile):
    """Overview array (64, h, w) int8 and its affine, cached on disk."""
    import numpy as np
    import rasterio
    name = Path(tile["path"]).stem
    cache = Path(data) / "aef" / f"ovr{AEF_OVR}" / f"{tile['utm_zone']}_{name}.npz"
    if str(cache) in _AEF_MEMO:
        return _AEF_MEMO[str(cache)]
    if cache.exists():
        z = np.load(cache)
        if len(_AEF_MEMO) >= 4:          # a window touches a few tiles; each is ~16 MB
            _AEF_MEMO.pop(next(iter(_AEF_MEMO)))
        _AEF_MEMO[str(cache)] = (z["a"], tuple(z["t"]))
        return _AEF_MEMO[str(cache)]
    url = "/vsicurl/" + tile["path"].replace("s3://us-west-2.opendata.source.coop/",
                                             "https://data.source.coop/")
    # The raw TIFF is bottom-up (positive y resolution); reading it through its own affine
    # handles that without the README's VRT.
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(url, OVERVIEW_LEVEL=AEF_OVR) as ds:
            a = ds.read()
            t = tuple(ds.transform)[:6]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, a=a, t=np.array(t))
    return a, t


def aef_cell_vector(data, i, j, tiles):
    """Unit-length mean embedding of the overview pixels whose centres fall in cell (i, j)."""
    import numpy as np
    from pyproj import Transformer
    la0, lo0 = S + i * RES, W + j * RES
    box = (la0, la0 + RES, lo0, lo0 + RES)
    parts = []
    for tile in aef_tiles_for(box, tiles):
        a, t = aef_overview(data, tile)
        ta, tb, tc, td, te, tf = t
        h, w = a.shape[1:]
        cc, rr = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        x, y = ta * cc + tb * rr + tc, td * cc + te * rr + tf
        inv = Transformer.from_crs(tile["crs"], "EPSG:4326", always_xy=True)
        lon, lat = inv.transform(x, y)
        m = (lat >= box[0]) & (lat < box[1]) & (lon >= box[2]) & (lon < box[3])
        parts.append(a[:, m].astype("float32").T)      # (npix, 64)
    if not parts:
        return None
    v = np.concatenate(parts)
    v = v[(v != -128).all(axis=1)]
    if not len(v):
        return None
    v = np.sign(v) * (v / 127.5) ** 2               # README de-quantization
    mean = v.mean(axis=0)
    return mean / np.linalg.norm(mean)


def fetch_aef(data):
    import numpy as np
    tiles = aef_index(data)
    out = Path(data) / "aef" / "sites.csv"
    with open(out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["site"] + [f"A{k:02d}" for k in range(64)])
        for s in read_sites(data):
            v = aef_cell_vector(data, s["cell_i"], s["cell_j"], tiles)
            wr.writerow([s["site"]] + (["" for _ in range(64)] if v is None
                                       else [f"{x:.6f}" for x in v]))
    n = len(list((Path(data) / "aef" / f"ovr{AEF_OVR}").glob("*.npz")))
    print(f"aef: {len(tiles)} tiles in box, {n} overviews cached -> {out}")


# ---------------------------------------------------------------- static location layers

NLCD_WCS = ("https://www.mrlc.gov/geoserver/mrlc_display/wcs?service=WCS&version=2.0.1"
            "&request=GetCoverage&coverageid=mrlc_display__NLCD_2021_Impervious_L48"
            "&subsettingcrs=http://www.opengis.net/def/crs/EPSG/0/4326&format=image/geotiff")
# The article names CGIAR SRTM through Earth Engine; Copernicus GLO-90 is the public 90 m DEM
# readable without an account.
COPDEM = ("https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_{ns}{la:02d}_00_"
          "{ew}{lo:03d}_00_DEM/Copernicus_DSM_COG_30_{ns}{la:02d}_00_{ew}{lo:03d}_00_DEM.tif")
MODIS_VCF = "https://modis.ornl.gov/rst/api/v1/MOD44B/subset"
VCF_DATE = "A2023065"
VCF_BANDS = {"Percent_Tree_Cover": "Percent_Tree_Cover",
             "Percent_NonTree_Vegetation": "Percent_NonTree_Vegetation",
             "Percent_NonVegetated": "Percent_NonVegetated"}
WORLDPOP = ("https://data.worldpop.org/GIS/Population_Density/Global_2000_2020_1km_UNadj/2020/USA/"
            "usa_pd_2020_1km_UNadj.tif")
GRIP = "https://dataportaal.pbl.nl/downloads/GRIP4/GRIP4_density_total.zip"
STATIC_COLS = ["elevation", "impervious_area", "pop_density", "road_density",
               "Percent_Tree_Cover", "Percent_NonTree_Vegetation", "Percent_NonVegetated"]


def raster_cell_stat(path, box, how="mean", nodata=()):
    """Mean (or bilinear-at-centre) of a raster over a lon/lat cell, in the raster's own CRS."""
    import numpy as np
    import rasterio
    from rasterio.windows import from_bounds
    from pyproj import Transformer
    la0, la1, lo0, lo1 = box
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(path) as ds:
            # GRIP4's ASCII grid carries no CRS; it is geographic WGS84.
            tr = Transformer.from_crs("EPSG:4326", ds.crs or "EPSG:4326", always_xy=True)
            if how == "centre":
                x, y = tr.transform(0.5 * (lo0 + lo1), 0.5 * (la0 + la1))
                col, row = ~ds.transform * (x, y)
                c0, r0 = int(math.floor(col - 0.5)), int(math.floor(row - 0.5))
                win = rasterio.windows.Window(c0, r0, 2, 2)
                fill = ds.nodata if ds.nodata is not None else 0
                a = ds.read(1, window=win, boundless=True, fill_value=fill).astype("float64")
                fx, fy = (col - 0.5) - c0, (row - 0.5) - r0
                for nd in tuple(nodata) + ((ds.nodata,) if ds.nodata is not None else ()):
                    a[a == nd] = np.nan
                wts = np.array([[(1 - fy) * (1 - fx), (1 - fy) * fx], [fy * (1 - fx), fy * fx]])
                ok = np.isfinite(a)
                return float((a[ok] * wts[ok]).sum() / wts[ok].sum()) if ok.any() else float("nan")
            xs, ys = tr.transform([lo0, lo1, lo0, lo1], [la0, la0, la1, la1])
            win = from_bounds(min(xs), min(ys), max(xs), max(ys), ds.transform)
            a = ds.read(1, window=win.round_offsets().round_lengths(), boundless=True,
                        fill_value=ds.nodata if ds.nodata is not None else 0).astype("float64")
            for nd in tuple(nodata) + ((ds.nodata,) if ds.nodata is not None else ()):
                a[a == nd] = np.nan
            return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def static_for_cell(data, i, j, sess, vcf=None):
    """Static location values for cell (i, j). vcf: window-wide MODIS VCF subsets by band (from
    fetch_window); without it, a 1 km subset centred on the cell is fetched and cached."""
    import numpy as np
    la0, lo0 = S + i * RES, W + j * RES
    box = (la0, la0 + RES, lo0, lo0 + RES)
    out = {}
    d = Path(data) / "static"
    # NLCD 2021 percent impervious, 30 m: the cell mean, as a fraction. 127 is NLCD's fill.
    p = d / "nlcd" / f"{i}_{j}.tif"
    http_get(NLCD_WCS + f"&subset=Lat({la0},{la0 + RES})&subset=Long({lo0},{lo0 + RES})", p,
             session=sess, timeout=120)
    out["impervious_area"] = raster_cell_stat(p, box, nodata=(127, 255)) / 100.0
    la, lo = int(math.floor(la0)), int(math.floor(lo0))
    url = COPDEM.format(ns="N", la=la, ew="W", lo=-lo)
    out["elevation"] = raster_cell_stat("/vsicurl/" + url, box)
    wp = d / "worldpop" / Path(WORLDPOP).name     # server refuses range requests: whole file
    http_get(WORLDPOP, wp, session=sess)
    out["pop_density"] = raster_cell_stat(wp, box, how="centre")
    out["road_density"] = raster_cell_stat(grip_raster(data), box, how="centre")
    la_c, lo_c = cell_centre(i, j)
    if vcf is not None:
        for band, col in VCF_BANDS.items():
            out[col] = vcf_cell_from_subset(vcf[band], la_c, lo_c)
        return out
    p = d / "vcf" / f"{i}_{j}.json"
    if not p.exists():
        vals = {}
        for band in VCF_BANDS:
            q = {"latitude": la_c, "longitude": lo_c, "band": band, "startDate": VCF_DATE,
                 "endDate": VCF_DATE, "kmAboveBelow": 1, "kmLeftRight": 1}
            r = sess.get(MODIS_VCF, params=q, headers={**UA, "Accept": "application/json"},
                         timeout=600)
            r.raise_for_status()
            vals[band] = r.json()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(vals))
    vals = json.loads(p.read_text())
    for band, col in VCF_BANDS.items():
        out[col] = vcf_cell_from_subset(vals[band], la_c, lo_c)
    return out


MODIS_R = 6371007.181     # sphere radius of the MODIS sinusoidal grid, m


def vcf_pixel(subset, lat, lon):
    """(row from the north edge, column) of the subset pixel containing (lat, lon)."""
    x = MODIS_R * math.radians(lon) * math.cos(math.radians(lat))
    y = MODIS_R * math.radians(lat)
    cs, n = float(subset["cellsize"]), int(subset["nrows"])
    col = int(math.floor((x - float(subset["xllcorner"])) / cs))
    row = int(math.floor((float(subset["yllcorner"]) + n * cs - y) / cs))
    return row, col


def vcf_cell_from_subset(subset, lat, lon):
    """Mean of the 5 x 5 MODIS VCF pixels (250 m, about one 0.01 deg cell) centred on the pixel
    containing the cell centre. Data rows run north to south (checked against overlapping
    subsets, 2026-12-11). For a subset centred on the cell, that pixel is the middle one."""
    import numpy as np
    n = int(subset["nrows"])
    a = np.array(subset["subset"][0]["data"], dtype=float).reshape(n, -1)
    a[a > 100] = np.nan                  # 200 water, 253 fill
    r, c = vcf_pixel(subset, lat, lon)
    if r < 2 or c < 2 or r + 3 > a.shape[0] or c + 3 > a.shape[1]:
        die(f"VCF subset does not cover the 5x5 pixels around {lat:.4f}, {lon:.4f}")
    with __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(a[r - 2:r + 3, c - 2:c + 3]))


def grip_raster(data):
    d = Path(data) / "static" / "grip"
    z = d / "GRIP4_density_total.zip"
    http_get(GRIP, z)
    grid = d / "grip4_total_dens_m_km2.asc"     # metres of road per km2, all road types
    if not grid.exists():
        with zipfile.ZipFile(z) as zz:
            zz.extractall(d)
    return str(grid)


def fetch_static(data):
    # modis.ornl.gov chains to a root (SSL.com TLS RSA Root CA 2022) that some CA bundles lack;
    # the operating system's trust store has it.
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    import requests
    sess = requests.Session()
    out = Path(data) / "static" / "sites.csv"
    rows = []
    for s in read_sites(data):
        v = static_for_cell(data, s["cell_i"], s["cell_j"], sess)
        rows.append([s["site"]] + [f"{v[c]:.6g}" for c in STATIC_COLS])
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site"] + STATIC_COLS)
        w.writerows(rows)
    print(f"static: {len(rows)} sites -> {out}")


# ---------------------------------------------------------------- TEMPO daily features

TEMPO_RES = 0.02
HALF = 16              # window half-width in 0.01 deg cells: 15-cell sectors plus a 1-cell margin
MIN_OBS = 4            # article 2.1.2: a cell-day with fewer observations is discarded
MAX_MISSING = 0.05     # article 2.1.2: a scan with more missing box cells is discarded
TEMPO_STATS = ["no2_mean", "no2_median", "no2_max", "no2_min", "no2_std", "no2_range", "no2_iqr",
               "no2_cv", "no2_count", "no2_hour_first_data", "no2_hour_last_data",
               "no2_hour_of_min", "no2_hour_of_max", "no2_rise_time", "no2_morning_mean",
               "no2_afternoon_mean", "no2_morning_afternoon_ratio", "no2_trend",
               "no2_autocorr1", "no2_rate_change_mean", "no2_skew", "no2_kurtosis"]
SECTORS = [f"no2_mean_inpainted_dir{a:03d}_r15" for a in range(0, 360, 45)]
TEMPO_SPATIAL = ["no2_local_std", "no2_grad_mag", "pollution_grad_mag", "no2_laplacian",
                 "no2_mean_inpainted_max_9x9", "no2_mean_inpainted_mean_15x15",
                 "no2_mean_inpainted_max_15x15"] + SECTORS
TEMPO_COLS = (["eff_cloud_fraction_mean"] + TEMPO_STATS + TEMPO_SPATIAL)


TEMPO_COLLECTION = "C3685896708-LARC_CLOUD"
TEMPO_VARS = ["product/vertical_column_troposphere", "product/main_data_quality_flag",
              "support_data/eff_cloud_fraction"]
TEMPO_BOX = "[730:969][3455:3958]"        # the study box on the V04 grid: 240 x 504 cells
TEMPO_ORIGIN = (28.61, -98.89)            # its first latitude and longitude
TEMPO_GRANULE_BYTES = 1.4e6
LOGIN_HOST = "urs.earthdata.nasa.gov"


def earthdata_login():
    names = ("EARTHDATA_USERNAME", "EARTHDATA_PASSWORD")
    got = [(bayou_creds.get(n) if bayou_creds else os.environ.get(n)) for n in names]
    if not all(got):
        die("TEMPO needs a free Earthdata login: store EARTHDATA_USERNAME and EARTHDATA_PASSWORD "
            "with scripts/bayou_creds.py")
    return tuple(got)


def earthdata_session():
    """A session that logs in when OPeNDAP redirects to Earthdata, and gives the password to
    that host over https only."""
    import requests
    from requests.auth import _basic_auth_str
    header = _basic_auth_str(*earthdata_login())

    class Session(requests.Session):
        def rebuild_auth(self, prepared, response):
            prepared.headers.pop("Authorization", None)
            u = urllib.parse.urlsplit(prepared.url)
            if u.scheme == "https" and u.hostname == LOGIN_HOST:
                prepared.headers["Authorization"] = header

    s = Session()
    s.trust_env = False                    # a ~/.netrc must not add a login of its own
    return s


def _granule_local(name):
    t = dt.datetime.strptime(name.split("_")[4], "%Y%m%dT%H%M%SZ")
    return t + dt.timedelta(hours=LOCAL_OFFSET_H)


def tempo_catalogue(start, end):
    """V04 L3 granules (no extension) that touch the study box on local days start..end."""
    import requests
    t0 = dt.datetime.combine(start, dt.time(0)) - dt.timedelta(hours=LOCAL_OFFSET_H)
    t1 = dt.datetime.combine(end + dt.timedelta(days=1), dt.time(0)) - dt.timedelta(hours=LOCAL_OFFSET_H)
    q = {"collection_concept_id": TEMPO_COLLECTION, "page_size": 2000,
         "temporal": f"{t0:%Y-%m-%dT%H:%M:%SZ},{t1:%Y-%m-%dT%H:%M:%SZ}",
         "bounding_box": f"{W},{S},{E},{N}"}      # drops partial scans of other regions
    names, h = set(), dict(UA)
    while True:
        r = requests.get("https://cmr.earthdata.nasa.gov/search/granules.umm_json", params=q,
                         headers=h, timeout=120)
        r.raise_for_status()
        items = r.json()["items"]
        names.update(i["umm"]["GranuleUR"].removesuffix(".nc") for i in items)
        if not items or "CMR-Search-After" not in r.headers:
            break
        h["CMR-Search-After"] = r.headers["CMR-Search-After"]
    return sorted(n for n in names if start <= _granule_local(n).date() <= end)


def tempo_download(session, name, retries=5):
    """The study-box subset of one granule, as bytes."""
    import requests
    ce = ";".join([f"/{v}[0]{TEMPO_BOX}" for v in TEMPO_VARS]
                  + ["/latitude" + TEMPO_BOX.split("]")[0] + "]",
                     "/longitude[" + TEMPO_BOX.split("[")[2], "/time"])
    url = (f"https://opendap.earthdata.nasa.gov/collections/{TEMPO_COLLECTION}/granules/{name}.nc"
           f".dap.nc4?dap4.ce={urllib.parse.quote(ce, safe='')}")
    for k in range(retries):
        try:
            r = session.get(url, headers=UA, timeout=180)
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            code = getattr(e.response, "status_code", None)
            if code in (400, 401, 403, 404) or k == retries - 1:
                raise
            time.sleep(5 * (k + 1))


def check_granule(path):
    """Raise unless the file is the study box and every variable's values can be read. A damaged
    file can still open and show the right shapes, so the values are read too."""
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        lat, lon = ds["latitude"][:], ds["longitude"][:]
        if (lat.shape, lon.shape) != ((240,), (504,)) or \
                abs(lat[0] - TEMPO_ORIGIN[0]) > 1e-3 or abs(lon[0] - TEMPO_ORIGIN[1]) > 1e-3:
            raise ValueError("not the study box")
        for v in TEMPO_VARS:
            if ds[v].shape != (1, 240, 504):
                raise ValueError(f"{v} is not the study box")
            ds[v][...]                     # decompresses every chunk; RuntimeError if damaged


def fetch_tempo(tempo_dir, start=START, end=END, workers=4, yes=False):
    """Download the study-box subset of every V04 scan not already in tempo_dir."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    out = Path(tempo_dir)
    names = tempo_catalogue(start, end)
    have = {p.name for p in out.glob("TEMPO_NO2_L3_V04_*.nc4")} if out.is_dir() else set()
    todo = [n for n in names if f"{n}.nc4" not in have]
    est = len(todo) * TEMPO_GRANULE_BYTES
    print(f"tempo: {len(todo)} of {len(names)} granules to fetch, about {est / 1e9:.1f} GB", flush=True)
    if est > GATE_BYTES and not yes:
        die(f"that is over the {GATE_BYTES / 1e6:.0f} MB gate; rerun with --yes to agree")
    if not todo:
        return
    out.mkdir(parents=True, exist_ok=True)
    local, first = threading.local(), earthdata_session()
    lock = threading.Lock()                # the netCDF library is not thread-safe

    def one(name):
        s = getattr(local, "s", None)
        if s is None:
            s = local.s = earthdata_session() if workers > 1 else first
        tmp = out / f"{name}.part"
        try:
            tmp.write_bytes(tempo_download(s, name))
            with lock:
                check_granule(tmp)
            tmp.replace(out / f"{name}.nc4")
            return None
        except Exception as e:
            tmp.unlink(missing_ok=True)
            return f"{name}: {e!r}"

    failed, t0 = [], time.time()
    with ThreadPoolExecutor(workers) as ex:
        for n, err in enumerate(ex.map(one, todo), 1):
            if err:
                failed.append(err)
                print(f"FAILED {err}", flush=True)
            if n % 200 == 0:
                print(f"  {n}/{len(todo)} granules, about "
                      f"{(time.time() - t0) / n * (len(todo) - n) / 60:.0f} min left", flush=True)
    if failed:
        die(f"tempo: {len(failed)} granules failed; rerun to retry them")
    print(f"tempo: {len(todo)} granules -> {out}")


def tempo_files_by_day(tempo_dir):
    """Local (UTC-6) day -> [(local hour as float, path)]."""
    by = {}
    for p in sorted(Path(tempo_dir).glob("TEMPO_NO2_L3_V04_*.nc4")):
        t = dt.datetime.strptime(p.name.split("_")[4], "%Y%m%dT%H%M%SZ")
        loc = t + dt.timedelta(hours=LOCAL_OFFSET_H)
        by.setdefault(loc.date(), []).append((loc.hour + loc.minute / 60 + loc.second / 3600, p))
    return by


def sector_masks():
    import numpy as np
    yy, xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
    r = np.hypot(xx, yy)
    # Window rows run south to north, so +y is north; angles counter-clockwise from east.
    ang = np.degrees(np.arctan2(yy, xx)) % 360
    out = []
    for a in range(0, 360, 45):
        d = np.abs((ang - a + 180) % 360 - 180)
        out.append((r >= 1) & (r <= 15) & (d <= 22.5))
    return out


def read_scan(path):
    import netCDF4
    import numpy as np
    with netCDF4.Dataset(path) as ds:
        v = np.ma.filled(ds["product/vertical_column_troposphere"][0].astype("float64"), np.nan)
        q = np.ma.filled(ds["product/main_data_quality_flag"][0], 99)
        c = np.ma.filled(ds["support_data/eff_cloud_fraction"][0].astype("float64"), np.nan)
        lat0, lon0 = float(ds["latitude"][0]), float(ds["longitude"][0])
    return v / 1e15, q, c, lat0, lon0     # columns in 1e15 molecules cm-2


def inpaint(v, valid):
    """Median-initialized Navier-Stokes inpainting (article 2.1.2, SI S2)."""
    import cv2
    import numpy as np
    f = np.where(valid, v, np.nanmedian(v[valid])).astype("float32")
    return cv2.inpaint(f, (~valid).astype("uint8"), 3, cv2.INPAINT_NS).astype("float64")


def site_windows(sites):
    """Per site: the 0.01 deg cell-centre lat/lon of its (2*HALF+1)^2 window."""
    import numpy as np
    k = np.arange(-HALF, HALF + 1)
    out = []
    for s in sites:
        lat = S + (s["cell_i"] + k + 0.5) * RES
        lon = W + (s["cell_j"] + k + 0.5) * RES
        out.append(np.meshgrid(lat, lon, indexing="ij"))
    return out


def regrid(field, lat0, lon0, glat, glon, order=1):
    """Bilinear (order 1) or nearest (order 0) from the 0.02 deg TEMPO grid to given centres."""
    from scipy.ndimage import map_coordinates
    return map_coordinates(field, [(glat - lat0) / TEMPO_RES, (glon - lon0) / TEMPO_RES],
                           order=order, mode="nearest")


def nan_fill3(a):
    """Fill NaNs with the mean of valid 3x3 neighbours (normalized convolution)."""
    import numpy as np
    from scipy.ndimage import uniform_filter
    m = np.isfinite(a)
    num = uniform_filter(np.where(m, a, 0.0), 3, mode="nearest")
    den = uniform_filter(m.astype(float), 3, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(m, a, num / den)


def spatial_features(M, MX, masks):
    """Window features at the centre cell from the daily mean (M) and daily max (MX) fields."""
    import numpy as np
    from scipy.ndimage import sobel, laplace
    c = HALF
    out = {}
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        out["no2_local_std"] = float(np.nanstd(M[c - 1:c + 2, c - 1:c + 2]))
        Mf, MXf = nan_fill3(M), nan_fill3(MX)
        sub, subx = Mf[c - 2:c + 3, c - 2:c + 3], MXf[c - 2:c + 3, c - 2:c + 3]
        if np.isfinite(sub).all():
            gy, gx = sobel(sub, 0)[2, 2], sobel(sub, 1)[2, 2]
            out["no2_grad_mag"] = float(np.hypot(gx, gy) / 8)
            out["no2_laplacian"] = float(laplace(sub)[2, 2])
        else:
            out["no2_grad_mag"] = out["no2_laplacian"] = float("nan")
        if np.isfinite(subx).all():
            gy, gx = sobel(subx, 0)[2, 2], sobel(subx, 1)[2, 2]
            out["pollution_grad_mag"] = float(np.hypot(gx, gy) / 8)
        else:
            out["pollution_grad_mag"] = float("nan")
        out["no2_mean_inpainted_max_9x9"] = float(np.nanmax(M[c - 4:c + 5, c - 4:c + 5]))
        out["no2_mean_inpainted_mean_15x15"] = float(np.nanmean(M[c - 7:c + 8, c - 7:c + 8]))
        out["no2_mean_inpainted_max_15x15"] = float(np.nanmax(M[c - 7:c + 8, c - 7:c + 8]))
        for name, m in zip(SECTORS, masks):
            out[name] = float(np.nanmean(M[m]))
        # gradient of M at the centre, per cell, for the advection term
        if np.isfinite(sub).all():
            out["_dMdx"] = float((sub[2, 3] - sub[2, 1]) / 2)
            out["_dMdy"] = float((sub[3, 2] - sub[1, 2]) / 2)
        else:
            out["_dMdx"] = out["_dMdy"] = float("nan")
    return out


def temporal_stats(x, h):
    import numpy as np
    from scipy.stats import kurtosis, skew
    o = {k: float("nan") for k in TEMPO_STATS}
    o["no2_count"] = float(len(x))
    if len(x) < MIN_OBS:
        return o
    i_min, i_max = int(np.argmin(x)), int(np.argmax(x))
    mo, af = x[(h >= 7) & (h < 12)], x[(h >= 12) & (h <= 18)]
    o.update(no2_mean=x.mean(), no2_median=np.median(x), no2_max=x.max(), no2_min=x.min(),
             no2_std=x.std(), no2_range=x.max() - x.min(),
             no2_iqr=np.percentile(x, 75) - np.percentile(x, 25),
             no2_cv=x.std() / x.mean() if x.mean() != 0 else np.nan,
             no2_hour_first_data=h.min(), no2_hour_last_data=h.max(),
             no2_hour_of_min=h[i_min], no2_hour_of_max=h[i_max],
             no2_rise_time=h[i_max] - h[i_min],
             no2_morning_mean=mo.mean() if len(mo) else np.nan,
             no2_afternoon_mean=af.mean() if len(af) else np.nan,
             no2_trend=np.polyfit(h, x, 1)[0],
             no2_rate_change_mean=np.abs(np.diff(x)).mean(),
             no2_skew=skew(x), no2_kurtosis=kurtosis(x))
    if len(mo) and len(af) and o["no2_afternoon_mean"] != 0:
        o["no2_morning_afternoon_ratio"] = o["no2_morning_mean"] / o["no2_afternoon_mean"]
    if x[:-1].std() > 0 and x[1:].std() > 0:
        o["no2_autocorr1"] = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    return {k: float(v) for k, v in o.items()}


def tempo_day(args):
    """Both configurations' TEMPO features for every site on one local day."""
    import numpy as np
    day, scans, sites, wins = args
    masks = sector_masks()
    kept = []                       # (hour, P window, S window, cloud window)
    n_drop = 0
    for hour, path in sorted(scans):
        v, q, c, lat0, lon0 = read_scan(path)
        valid = np.isfinite(v) & (q == 0)
        if 1 - valid.mean() > MAX_MISSING:
            n_drop += 1
            continue
        full = inpaint(v, valid)
        per = []
        for glat, glon in wins:
            P = regrid(full, lat0, lon0, glat, glon)
            cw = regrid(np.nan_to_num(c, nan=1.0), lat0, lon0, glat, glon, order=0)
            # Config S: cloudy cells removed after the 5% rule and not inpainted.
            per.append((P, np.where(cw < CLOUD_CUT, P, np.nan), cw))
        kept.append((hour, per))
    rows = {"P": [], "S": []}
    hours = np.array([k[0] for k in kept])
    for si, s in enumerate(sites):
        for cfg, slot in (("P", 0), ("S", 1)):
            if kept:
                stack = np.stack([k[1][si][slot] for k in kept])        # (nscan, w, w)
                cloud = np.stack([k[1][si][2] for k in kept])
            n = np.isfinite(stack).sum(axis=0) if kept else None
            o = {"site": s["site"], "date": day.isoformat(), "scans_kept": len(kept),
                 "scans_dropped": n_drop}
            if kept:
                with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
                    __import__("warnings").simplefilter("ignore", RuntimeWarning)
                    M = np.where(n >= MIN_OBS, np.nanmean(stack, axis=0), np.nan)
                    MX = np.where(n >= MIN_OBS, np.nanmax(stack, axis=0), np.nan)
                x = stack[:, HALF, HALF]
                ok = np.isfinite(x)
                o.update(temporal_stats(x[ok], hours[ok]))
                o["eff_cloud_fraction_mean"] = float(np.mean(cloud[:, HALF, HALF]))
                o.update(spatial_features(M, MX, masks))
            else:
                o.update({k: float("nan") for k in TEMPO_COLS + ["_dMdx", "_dMdy"]})
                o["no2_count"] = 0.0
            rows[cfg].append(o)
    return rows


def build_tempo(tempo_dir, data, workers=None):
    from multiprocessing import Pool
    sites = read_sites(data)
    wins = site_windows(sites)
    by = tempo_files_by_day(tempo_dir)
    days = [d for d in daterange() if d in by]
    out = Path(data) / "features"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["site", "date", "scans_kept", "scans_dropped"] + TEMPO_COLS + ["_dMdx", "_dMdy"]
    fh = {c: open(out / f"tempo_{c}.csv", "w", newline="") for c in ("P", "S")}
    wr = {c: csv.DictWriter(fh[c], fieldnames=cols) for c in fh}
    for w in wr.values():
        w.writeheader()
    with Pool(workers or max(1, (os.cpu_count() or 2) - 2)) as pool:
        for n, rows in enumerate(pool.imap(tempo_day, [(d, by[d], sites, wins) for d in days]), 1):
            for c in rows:
                wr[c].writerows(rows[c])
            if n % 50 == 0:
                print(f"  tempo: {n}/{len(days)} days", flush=True)
    for f in fh.values():
        f.close()
    print(f"tempo: {len(days)} days with scans; features -> {out}")


# ---------------------------------------------------------------- training table

GRIDMET_FEATS = ["rmax", "rmin", "vpd", "srad", "tmmn", "tmmx", "vs", "pr"]
MET_ENG = ["u", "v", "th_to", "advection", "divergence", "vorticity", "stagnation_index"]
TIME_FEATS = ["month_sin", "month_cos", "day_sin", "day_cos"]
WIND_SECTOR = ["no2_mean_inpainted_unweightedwinddir", "no2_mean_inpainted_weighted_by_wind"]
GEOS_FEATS = list(GCF_VARS)
AEF_FEATS = [f"A{k:02d}" for k in range(64)]
CONVENTIONAL = (GRIDMET_FEATS + ["eff_cloud_fraction_mean"] + MET_ENG + TIME_FEATS + TEMPO_STATS
                + ["no2_local_std", "no2_grad_mag", "pollution_grad_mag", "no2_laplacian",
                   "no2_max_lag1", "no2_mean_inpainted_max_9x9", "no2_mean_inpainted_mean_15x15",
                   "no2_mean_inpainted_max_15x15"] + SECTORS + WIND_SECTOR + GEOS_FEATS
                + STATIC_COLS)
FEATURES = CONVENTIONAL + AEF_FEATS          # SI S4: 138
# Every feature whose SI S4 source names TEMPO (the S-noTEMPO baseline drops these).
TEMPO_SOURCED = (["eff_cloud_fraction_mean", "advection", "divergence", "vorticity",
                  "stagnation_index"] + [f for f in CONVENTIONAL if f.startswith("no2_")])


def gridmet_site(path_dir, la, lo):
    """Daily gridMET at a cell centre: bilinear for scalars, nearest for direction, plus
    divergence and vorticity of the wind from central differences on the gridMET grid."""
    import netCDF4
    import numpy as np
    out = {}
    grids = {}
    for short, name in GRIDMET_VARS.items():
        with netCDF4.Dataset(Path(path_dir) / f"{short}.nc") as ds:
            lat = np.asarray(ds["lat"][:], dtype=float)
            lon = np.asarray(ds["lon"][:], dtype=float)
            days = np.asarray(ds["day"][:], dtype=float)
            a = np.ma.filled(ds[name][:].astype(float), np.nan)       # (day, lat, lon)
        grids[short] = a
    dates = [dt.date(1900, 1, 1) + dt.timedelta(days=int(x)) for x in days]
    ii = np.argsort(lat)
    lat, lon_s = lat[ii], lon
    for k in grids:
        grids[k] = grids[k][:, ii, :]
    fi = np.interp(la, lat, np.arange(len(lat)))
    fj = np.interp(lo, lon_s, np.arange(len(lon_s)))
    i0, j0 = min(int(fi), len(lat) - 2), min(int(fj), len(lon_s) - 2)
    wy, wx = fi - i0, fj - j0
    for k in GRIDMET_FEATS:
        g = grids[k]
        out[k] = ((1 - wy) * (1 - wx) * g[:, i0, j0] + (1 - wy) * wx * g[:, i0, j0 + 1]
                  + wy * (1 - wx) * g[:, i0 + 1, j0] + wy * wx * g[:, i0 + 1, j0 + 1])
    ni, nj = int(round(fi)), int(round(fj))
    ni, nj = min(max(ni, 1), len(lat) - 2), min(max(nj, 1), len(lon_s) - 2)
    th = grids["th"][:, ni, nj]
    out["th"] = th
    rad = np.radians(grids["th"])
    U, V = -grids["vs"] * np.sin(rad), -grids["vs"] * np.cos(rad)   # th is where wind comes from
    dx = (lon_s[nj + 1] - lon_s[nj - 1]) * 111320 * math.cos(math.radians(la))
    dy = (lat[ni + 1] - lat[ni - 1]) * 110540
    dudx = (U[:, ni, nj + 1] - U[:, ni, nj - 1]) / dx
    dvdy = (V[:, ni + 1, nj] - V[:, ni - 1, nj]) / dy
    dvdx = (V[:, ni, nj + 1] - V[:, ni, nj - 1]) / dx
    dudy = (U[:, ni + 1, nj] - U[:, ni - 1, nj]) / dy
    out["divergence"], out["vorticity"] = dudx + dvdy, dvdx - dudy
    return {d.isoformat(): {k: float(v[n]) for k, v in out.items()} for n, d in enumerate(dates)}


def geoscf_site(data, la, lo):
    import numpy as np
    z = np.load(Path(data) / "geoscf" / "daily.npz")
    lat, lon, dates = z["lat"], z["lon"], [str(x) for x in z["dates"]]
    fi = np.interp(la, lat, np.arange(len(lat)))
    fj = np.interp(lo, lon, np.arange(len(lon)))
    i0, j0 = int(fi), int(fj)
    wy, wx = fi - i0, fj - j0
    out = {d: {} for d in dates}
    for f in GEOS_FEATS:
        if f not in z:
            continue
        g = z[f]
        v = ((1 - wy) * (1 - wx) * g[:, i0, j0] + (1 - wy) * wx * g[:, i0, j0 + 1]
             + wy * (1 - wx) * g[:, i0 + 1, j0] + wy * wx * g[:, i0 + 1, j0 + 1])
        for n, d in enumerate(dates):
            out[d][f] = float(v[n])
    return out


def read_keyed(path, key=("site",)):
    with open(path) as fh:
        return {tuple(r[k] for k in key): r for r in csv.DictReader(fh)}


def assemble_row(day, g, tp, pp, gc, static_row, aef_row):
    """Every FEATURES value for one place and day, from that day's gridMET (g), TEMPO (tp),
    the previous day's TEMPO (pp), GEOS-CF (gc) and the place's static and AEF rows. Values may
    be strings (from CSV) or floats; blanks and missing keys become NaN. Training and prediction
    both build rows here, so a map cell's features are computed as a monitor's were."""
    r = {}
    for k in GRIDMET_FEATS:
        r[k] = g.get(k, float("nan"))
    th, vs = g.get("th", float("nan")), g.get("vs", float("nan"))
    r["u"], r["v"] = -vs * math.sin(math.radians(th)), -vs * math.cos(math.radians(th))
    r["th_to"] = (th + 180) % 360
    r["divergence"], r["vorticity"] = g.get("divergence", float("nan")), g.get("vorticity", float("nan"))
    f = lambda k: float(tp[k]) if tp.get(k) not in (None, "") else float("nan")
    for k in TEMPO_COLS:
        r[k] = f(k)
    r["no2_max_lag1"] = float(pp["no2_max"]) if pp.get("no2_max") not in (None, "") else float("nan")
    r["advection"] = r["u"] * f("_dMdx") + r["v"] * f("_dMdy")
    r["stagnation_index"] = r["no2_mean"] / vs if vs and vs > 0 else float("nan")
    # The sector that faces the wind's source: gridMET th is the direction the wind
    # comes from (compass); sectors are counter-clockwise from east.
    if math.isfinite(th):
        k = int(round(((90 - th) % 360) / 45)) % 8
        r[WIND_SECTOR[0]] = r[SECTORS[k]]
        r[WIND_SECTOR[1]] = r[SECTORS[k]] * vs
    else:
        r[WIND_SECTOR[0]] = r[WIND_SECTOR[1]] = float("nan")
    dd = dt.date.fromisoformat(day)
    doy = dd.timetuple().tm_yday
    r["month_sin"], r["month_cos"] = math.sin(2 * math.pi * dd.month / 12), math.cos(2 * math.pi * dd.month / 12)
    r["day_sin"], r["day_cos"] = math.sin(2 * math.pi * doy / 365.25), math.cos(2 * math.pi * doy / 365.25)
    for k in GEOS_FEATS:
        r[k] = gc.get(k, float("nan"))
    for k in STATIC_COLS:
        r[k] = float(static_row[k])
    for k in AEF_FEATS:
        r[k] = float(aef_row[k])
    return r


def build_table(data):
    import numpy as np
    d = Path(data)
    sites = {s["site"]: s for s in read_sites(data)}
    aef = read_keyed(d / "aef" / "sites.csv")
    static = read_keyed(d / "static" / "sites.csv")
    target = list(csv.DictReader(open(d / "aqs" / "daily_max.csv")))
    for cfg in ("P", "S"):
        tempo = read_keyed(d / "features" / f"tempo_{cfg}.csv", ("site", "date"))
        rows = []
        cache_gm, cache_gc = {}, {}
        for t in target:
            sid, day = t["site"], t["date"]
            s = sites[sid]
            la, lo = cell_centre(s["cell_i"], s["cell_j"])
            if sid not in cache_gm:
                cache_gm[sid] = gridmet_site(d / "gridmet" / sid, la, lo)
                cache_gc[sid] = geoscf_site(data, la, lo)
            r = {"site": sid, "date": day, "state": s["state"], "near_road": s["near_road"],
                 "y": float(t["no2_max_ppb"])}
            prev = (dt.date.fromisoformat(day) - dt.timedelta(days=1)).isoformat()
            r.update(assemble_row(day, cache_gm[sid].get(day, {}), tempo.get((sid, day), {}),
                                  tempo.get((sid, prev), {}), cache_gc[sid].get(day, {}),
                                  static[(sid,)], aef[(sid,)]))
            rows.append(r)
        cols = ["site", "date", "state", "near_road", "y"] + FEATURES
        with open(d / "features" / f"table_{cfg}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        miss = [c for c in FEATURES if all(not math.isfinite(r[c]) for r in rows)]
        no_tempo = sum(1 for r in rows if not math.isfinite(r["no2_mean"]))
        print(f"table {cfg}: {len(rows)} rows, {len(FEATURES)} features; rows without TEMPO "
              f"features {no_tempo} ({100*no_tempo/len(rows):.1f}%); all-missing columns: {miss or 'none'}")


# ---------------------------------------------------------------- prediction window

TIGER_COUNTIES = ("https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/State_County/"
                  "MapServer/1/query")
STATE_FIPS = {"AL": "01", "AR": "05", "LA": "22", "MS": "28", "OK": "40", "TX": "48"}


def _window(i0, j0, i1, j1, polygon, name):
    i0, j0 = max(i0, 0), max(j0, 0)
    i1, j1 = min(i1, NLAT - 1), min(j1, NLON - 1)
    if i0 > i1 or j0 > j1:
        die(f"window {name} lies outside the model box (W {W}, E {E}, S {S}, N {N})")
    return {"i0": i0, "i1": i1, "j0": j0, "j1": j1, "polygon": polygon, "name": name,
            "cells": [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]}


def bbox_window(s, w, n, e):
    """Every 0.01 deg cell touched by the box, clipped to the model box."""
    if s > n or w > e:
        die(f"bbox needs S <= N and W <= E, got {s},{w},{n},{e}")
    if n <= S or s >= N or e <= W or w >= E:
        die(f"bbox {s},{w},{n},{e} lies outside the model box (W {W}, E {E}, S {S}, N {N})")
    i0, j0 = cell_index(s, w)
    i1, j1 = cell_index(n, e)
    return _window(i0, j0, i1, j1, None, f"bbox_{s}_{w}_{n}_{e}")


def parish_polygon(state, parish):
    """County or parish boundary (EPSG:4326 GeoJSON geometry) from Census TIGERweb."""
    import requests
    fips = STATE_FIPS.get(state.upper())
    if not fips:
        die(f"state {state} is not one the model box touches ({', '.join(STATE_FIPS)})")
    where = f"STATE='{fips}' AND BASENAME='{parish.replace(chr(39), chr(39) * 2)}'"
    r = requests.get(TIGER_COUNTIES, params={"where": where, "outFields": "NAME,GEOID",
                                             "outSR": 4326, "f": "geojson"},
                     headers=UA, timeout=120)
    r.raise_for_status()
    feats = r.json().get("features", [])
    if len(feats) != 1:
        die(f"TIGERweb returned {len(feats)} counties for {parish}, {state}; use the Census "
            "BASENAME (e.g. 'St. Charles')")
    return feats[0]["geometry"]


def parish_window(state, parish, margin_km):
    """The parish polygon buffered by margin_km in its UTM zone, as an envelope on the grid."""
    from pyproj import CRS, Transformer
    from shapely.geometry import shape
    from shapely.ops import transform
    geom = parish_polygon(state, parish)
    poly = shape(geom)
    c = poly.centroid
    utm = CRS.from_dict({"proj": "utm", "zone": int((c.x + 180) // 6) + 1, "datum": "WGS84"})
    fwd = Transformer.from_crs("EPSG:4326", utm, always_xy=True).transform
    inv = Transformer.from_crs(utm, "EPSG:4326", always_xy=True).transform
    buf = transform(inv, transform(fwd, poly).buffer(margin_km * 1000.0))
    w, s, e, n = buf.bounds
    i0, j0 = cell_index(s, w)
    i1, j1 = cell_index(n, e)
    name = parish.lower().replace(".", "").replace(" ", "_")
    return _window(i0, j0, i1, j1, geom, name)


def cell_name(i, j):
    return f"{i}_{j}"


GATE_BYTES = 50e6
AEF_TILE_BYTES = 16e6      # one cached overview (64 bands, level 3)


def window_bounds(win, pad=0.0):
    """(south, west, north, east) of the window's cell centres, padded by pad degrees."""
    s, w = cell_centre(win["i0"], win["j0"])
    n, e = cell_centre(win["i1"], win["j1"])
    return s - pad, w - pad, n + pad, e + pad


MODIS_CS = 231.656358264  # MOD44B pixel size on the sinusoidal grid, m


def vcf_request(win):
    """Centre and kmAboveBelow / kmLeftRight of one MODIS subset covering every window cell's
    5 x 5 pixels. The API returns the pixel holding the point plus floor(km * 1000 / 250)
    pixels each side (250 m nominal; the true pixel is 231.66 m, so a subset is narrower than
    the km asked for; probed 2026-12-11). Spans are measured on the sinusoidal grid, where x
    also shifts with latitude (about 88 km per degree at 90 W)."""
    s, w, n, e = window_bounds(win)
    la_c, lo_c = 0.5 * (s + n), 0.5 * (w + e)
    sx = lambda la, lo: (MODIS_R * math.radians(lo) * math.cos(math.radians(la)),
                         MODIS_R * math.radians(la))
    xc, yc = sx(la_c, lo_c)
    corners = [sx(la, lo) for la in (s, n) for lo in (w, e)]
    # Pixels needed each side: the offset, 2 for the slice, 2 for pixel rounding, 4 spare.
    px = lambda m: m / MODIS_CS + 8
    km_ew = math.ceil(px(max(abs(x - xc) for x, _ in corners)) * 250 / 1000)
    km_ns = math.ceil(px(max(abs(y - yc) for _, y in corners)) * 250 / 1000)
    return la_c, lo_c, km_ns, km_ew


def download_estimate(win, start, end, new_aef_tiles):
    """Bytes fetch_window may download: gridMET as float32 on its 1/24 deg grid, plus AEF
    overviews not yet cached. NLCD and VCF subsets are a few MB at parish scale."""
    s, w, n, e = window_bounds(win, GRIDMET_HALF)
    cells = (math.ceil((n - s) * 24) + 1) * (math.ceil((e - w) * 24) + 1)
    days = (end - start).days + 2
    return cells * days * len(GRIDMET_VARS) * 4 + new_aef_tiles * AEF_TILE_BYTES


def size_gate(nbytes, yes):
    if nbytes > GATE_BYTES and not yes:
        die(f"this window needs up to {nbytes / 1e6:.0f} MB of downloads (gate "
            f"{GATE_BYTES / 1e6:.0f} MB); rerun with --yes to agree")


def _aef_cache_path(data, tile):
    return Path(data) / "aef" / f"ovr{AEF_OVR}" / f"{tile['utm_zone']}_{Path(tile['path']).stem}.npz"


def fetch_window(data, win, wdir, yes, start=START, end=END):
    """Window-wide inputs: gridMET (one NCSS bbox request per variable), static.csv and aef.csv
    (cell, then the training columns, formatted as the training files are)."""
    try:
        import truststore            # modis.ornl.gov's root is in the OS store, not certifi's
        truststore.inject_into_ssl()
    except ImportError:
        pass
    import requests
    from concurrent.futures import ThreadPoolExecutor
    data, wdir = Path(data), Path(wdir)
    if not (data / "aqs" / "sites.csv").is_file():
        die(f"--data {data} is not readable or not a surface-no2 data folder")
    tiles = aef_index(data)
    need = {}
    for i, j in win["cells"]:
        la0, lo0 = S + i * RES, W + j * RES
        for t in aef_tiles_for((la0, la0 + RES, lo0, lo0 + RES), tiles):
            need[str(_aef_cache_path(data, t))] = t
    new = sum(1 for p in need if not Path(p).exists())
    est = download_estimate(win, start, end, new)
    print(f"window {win['name']}: {len(win['cells'])} cells, {len(need)} AEF tiles ({new} new); "
          f"downloads up to {est / 1e6:.0f} MB", flush=True)
    size_gate(est, yes)
    sess = requests.Session()

    s, w, n, e = window_bounds(win, GRIDMET_HALF)
    for short, name in GRIDMET_VARS.items():
        q = {"var": name, "north": n, "south": s, "west": w, "east": e,
             "time_start": f"{start - dt.timedelta(days=1)}T00:00:00Z",
             "time_end": f"{end}T00:00:00Z", "accept": "netcdf"}
        http_get(GRIDMET.format(v=short) + "?" + urllib.parse.urlencode(q),
                 wdir / "gridmet" / f"{short}.nc", session=sess, timeout=600)

    la_c, lo_c, km_ns, km_ew = vcf_request(win)
    if max(km_ns, km_ew) > 100:
        die(f"window spans more than 200 km ({2 * km_ns} x {2 * km_ew} km); the MODIS subset "
            "API stops at 100 km each side: use a smaller --bbox")
    vcf = {}
    for band in VCF_BANDS:
        p = wdir / "vcf" / f"{band}.json"
        if not p.exists():
            q = {"latitude": la_c, "longitude": lo_c, "band": band, "startDate": VCF_DATE,
                 "endDate": VCF_DATE, "kmAboveBelow": km_ns, "kmLeftRight": km_ew}
            r = sess.get(MODIS_VCF, params=q, headers={**UA, "Accept": "application/json"},
                         timeout=1800)
            r.raise_for_status()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(r.text)
        vcf[band] = json.loads(p.read_text())

    want = {cell_name(i, j) for i, j in win["cells"]}
    have = [{r["cell"] for r in csv.DictReader(open(wdir / f))} if (wdir / f).exists() else set()
            for f in ("static.csv", "aef.csv")]
    if have[0] == want and have[1] == want:
        print(f"window inputs already in {wdir}", flush=True)
        return
    # Shared whole-file downloads first, so worker threads never race to write them.
    http_get(WORLDPOP, data / "static" / "worldpop" / Path(WORLDPOP).name, session=sess)
    grip_raster(data)
    with ThreadPoolExecutor(4) as ex:
        vals = list(ex.map(lambda c: static_for_cell(data, c[0], c[1], sess, vcf), win["cells"]))
    with open(wdir / "static.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["cell", "cell_i", "cell_j"] + STATIC_COLS)
        for (i, j), v in zip(win["cells"], vals):
            wr.writerow([cell_name(i, j), i, j] + [f"{v[c]:.6g}" for c in STATIC_COLS])
    with open(wdir / "aef.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["cell"] + AEF_FEATS)
        for i, j in win["cells"]:
            v = aef_cell_vector(data, i, j, tiles)
            wr.writerow([cell_name(i, j)] + (["" for _ in AEF_FEATS] if v is None
                                             else [f"{x:.6f}" for x in v]))
    print(f"window inputs -> {wdir}", flush=True)


def _tempo_jobs(by, days, chunks):
    for d in days:
        if d in by:
            for ss, wins in chunks:
                yield d, by[d], ss, wins


def window_tempo(tempo_dir, win, days, workers=None, chunk=300):
    """Config-S TEMPO features at every window cell, keyed (cell, ISO date).

    Each cell is a pseudo-site handed to tempo_day, the function the training table was built
    with, so the features are the training features by construction. Cells go in chunks so a
    worker holds about chunk x scans x 3 x (2*HALF+1)^2 floats at once. Days with no scans
    are absent from the result."""
    from multiprocessing import Pool
    sites = [{"site": cell_name(i, j), "cell_i": i, "cell_j": j} for i, j in win["cells"]]
    chunks = [(sites[k:k + chunk], site_windows(sites[k:k + chunk]))
              for k in range(0, len(sites), chunk)]
    by = tempo_files_by_day(tempo_dir)
    out = {}
    with Pool(workers or max(1, min(8, (os.cpu_count() or 2) - 2))) as pool:
        for rows in pool.imap_unordered(tempo_day, _tempo_jobs(by, days, chunks)):
            for o in rows["S"]:
                out[(o["site"], o["date"])] = o
    return out


def window_table(data, wdir, win, days, tempo):
    """One row per window cell per day in days: cell, cell_i, cell_j, date, has_tempo and
    FEATURES. has_tempo is 1 when the cell-day kept TEMPO data after cloud screening."""
    import pandas as pd
    wdir = Path(wdir)
    static = read_keyed(wdir / "static.csv", ("cell",))
    aef = read_keyed(wdir / "aef.csv", ("cell",))
    rows = []
    for i, j in win["cells"]:
        cell = cell_name(i, j)
        if (cell,) not in static or (cell,) not in aef:
            die(f"cell {cell} missing from {wdir}/static.csv or aef.csv; rerun fetch_window")
        la, lo = cell_centre(i, j)
        gm = gridmet_site(wdir / "gridmet", la, lo)
        gc = geoscf_site(data, la, lo)
        for d in days:
            day = d.isoformat()
            prev = (d - dt.timedelta(days=1)).isoformat()
            f = assemble_row(day, gm.get(day, {}), tempo.get((cell, day), {}),
                             tempo.get((cell, prev), {}), gc.get(day, {}), static[(cell,)],
                             aef[(cell,)])
            r = {"cell": cell, "cell_i": i, "cell_j": j, "date": day,
                 "has_tempo": int(math.isfinite(f["no2_mean"]))}
            r.update((k, f[k]) for k in FEATURES)
            rows.append(r)
    return pd.DataFrame(rows, columns=["cell", "cell_i", "cell_j", "date", "has_tempo"] + FEATURES)


# ---------------------------------------------------------------- training and the pass rule

PAPER_RMSE = 6.975          # Table 2, LightGBM, conventional + AEF, re-randomized folds
RMSE_MAX = round(PAPER_RMSE * 1.10, 2)   # 7.67
SAT_MARGIN = 0.03


def load_table(data, config):
    import pandas as pd
    t = pd.read_csv(Path(data) / "features" / f"table_{'P' if config == 'P' else 'S'}.csv")
    if config != "P":
        t = t[t["near_road"] == 0].reset_index(drop=True)
    feats = [f for f in FEATURES if not (config == "S-noTEMPO" and f in TEMPO_SOURCED)]
    return t, feats


def folds(t, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    return list(cv.split(t, t["state"], groups=t["site"]))


def check_reshuffled(t, seeds):
    """Stop if the fold seeds do not re-randomize the folds. scikit-learn 1.8 and later keep most
    sites together whatever the seed (61-71% of same-fold pairs shared between seeds on the
    training sites, 4% with 1.7.2; checked 2026-12-24), which would make "4 of 5 seeds" one test
    counted five times."""
    from itertools import combinations
    pairs = []
    for sd in seeds:
        sites = [sorted(t["site"].iloc[te].unique()) for _, te in folds(t, sd)]
        pairs.append({p for f in sites for p in combinations(f, 2)})
    shared = [len(a & b) / max(1, len(a | b)) for a, b in combinations(pairs, 2)]
    if shared and sum(shared) / len(shared) > 0.3:
        import sklearn
        die(f"fold seeds share {100 * sum(shared) / len(shared):.0f}% of same-fold site pairs under "
            f"scikit-learn {sklearn.__version__}, so they are not independent; use scikit-learn 1.7.2")


def lgb_model(params, n_jobs=-1, **kw):
    import lightgbm as lgb
    return lgb.LGBMRegressor(subsample_freq=1, verbose=-1, n_jobs=n_jobs, random_state=0,
                             **params, **kw)


def _fit_fold(X, y, tr, te, params, kw):
    return te, lgb_model(params, n_jobs=1, **kw).fit(X[tr], y[tr]).predict(X[te])


def oof_predict(t, feats, params, fl, **kw):
    # One single-threaded process per fold: at ~26k rows LightGBM's own threading leaves
    # most cores idle, so fold-level parallelism is several times faster.
    import numpy as np
    from joblib import Parallel, delayed
    pred = np.full(len(t), np.nan)
    X, y = t[feats].to_numpy(dtype="float64"), t["y"].to_numpy(dtype="float64")
    jobs = min(len(fl), os.cpu_count() or 1)
    for te, p in Parallel(n_jobs=jobs)(delayed(_fit_fold)(X, y, tr, te, params, kw)
                                        for tr, te in fl):
        pred[te] = p
    return pred


def metrics(t, pred):
    import numpy as np
    y = t["y"].values
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    r2 = float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    df = t[["site", "date"]].copy()
    df["y"], df["p"], df["yr"] = y, pred, df["date"].str[:4]
    ann = df.groupby(["site", "yr"])[["y", "p"]].transform("mean")
    a = df.assign(ya=ann["y"], pa=ann["p"]).drop_duplicates(["site", "yr"])
    spatial = float(np.corrcoef(a["ya"], a["pa"])[0, 1] ** 2)
    temporal = float(np.corrcoef(df["y"] - ann["y"], df["p"] - ann["p"])[0, 1] ** 2)
    return {"rmse": rmse, "r2": r2, "spatial_r2": spatial, "temporal_r2": temporal,
            "pearson_r": float(np.corrcoef(y, pred)[0, 1]), "n": int(len(y))}


def train(data, config, trials, seeds):
    import numpy as np
    import optuna
    t, feats = load_table(data, config)
    out = Path(data) / "results"
    out.mkdir(exist_ok=True)
    check_reshuffled(t, seeds)
    fl0 = folds(t, 0)
    log = open(out / f"{config}_tuning.log", "a")

    def objective(trial):
        params = {"n_estimators": trial.suggest_int("n_estimators", 300, 800),
                  "num_leaves": trial.suggest_int("num_leaves", 20, 200),
                  "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                  "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                  "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                  "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                  "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 5.0, log=True)}
        rmse = metrics(t, oof_predict(t, feats, params, fl0))["rmse"]
        print(f"{dt.datetime.now():%H:%M} trial {trial.number} rmse {rmse:.4f} {params}",
              file=log, flush=True)
        return rmse

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # Trials persist in SQLite so a crash after an hour of tuning resumes instead of restarting.
    # A fresh study uses TPE seed 0. A resumed one is seeded with its completed-trial count, so it
    # does not replay the same random start; its later trials differ from an uninterrupted run.
    # Keep --data on local disk: SQLite locking is unreliable on network shares.
    storage = f"sqlite:///{(out / f'{config}_study.db').resolve()}"
    try:
        prior = optuna.load_study(study_name=config, storage=storage)
        done = sum(tr.state == optuna.trial.TrialState.COMPLETE for tr in prior.trials)
    except KeyError:
        done = 0
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=done),
                                study_name=config, load_if_exists=True, storage=storage)
    if done < trials:
        study.optimize(objective, n_trials=trials - done)
    params = study.best_params
    (out / f"{config}_params.json").write_text(
        json.dumps({"best_rmse_seed0": study.best_value, "params": params}, indent=1))
    res = {"config": config, "features": len(feats), "rows": len(t), "sites": int(t["site"].nunique()),
           "trials": trials, "tuned_rmse_seed0": study.best_value, "params": params, "seeds": {}}
    for sd in seeds:
        pred = oof_predict(t, feats, params, folds(t, sd))
        res["seeds"][str(sd)] = metrics(t, pred)
        t.assign(pred=pred)[["site", "date", "y", "pred"]].to_csv(
            out / f"{config}_oof_seed{sd}.csv", index=False)
        print(f"{config} seed {sd}: {res['seeds'][str(sd)]}", flush=True)
    res["rmse_mean"] = float(np.mean([v["rmse"] for v in res["seeds"].values()]))
    # Reported, not gated: train before 2025, test on 2025.
    tr, te = t["date"] < "2025-01-01", t["date"] >= "2025-01-01"
    m = lgb_model(params).fit(t.loc[tr, feats], t.loc[tr, "y"])
    res["test_2025"] = metrics(t[te].reset_index(drop=True), m.predict(t.loc[te, feats]))
    if config == "S":
        # Near-road sites, scored by a model that never saw them (S trains without them).
        tp, _ = load_table(data, "P")
        nr = tp[tp["near_road"] == 1].reset_index(drop=True)
        if len(nr):
            mm = lgb_model(params).fit(t[feats], t["y"])
            res["near_road"] = metrics(nr, mm.predict(nr[feats]))
        fl1 = folds(t, seeds[0])
        lo = oof_predict(t, feats, params, fl1, objective="quantile", alpha=0.05)
        hi = oof_predict(t, feats, params, fl1, objective="quantile", alpha=0.95)
        y = t["y"].values
        res["interval90_coverage"] = float(np.mean((y >= lo) & (y <= hi)))
        res["interval90_median_width"] = float(np.median(hi - lo))
    res["no_tempo_share"] = float(t["no2_mean"].isna().mean())
    (out / f"{config}.json").write_text(json.dumps(res, indent=2))
    print(f"{config}: mean RMSE over seeds {seeds} = {res['rmse_mean']:.3f}")


def report(data):
    out = Path(data) / "results"
    r = {c: json.loads((out / f"{c}.json").read_text()) for c in ("P", "S", "S-noTEMPO")
         if (out / f"{c}.json").exists()}
    if len(r) < 3:
        die(f"missing results: have {sorted(r)}; run train for P, S and S-noTEMPO")
    P, Sx, B = r["P"], r["S"], r["S-noTEMPO"]
    c1 = P["rmse_mean"] <= RMSE_MAX
    ratio = Sx["rmse_mean"] / B["rmse_mean"]
    per = [Sx["seeds"][k]["rmse"] <= (1 - SAT_MARGIN) * B["seeds"][k]["rmse"] for k in Sx["seeds"]]
    c2 = ratio <= 1 - SAT_MARGIN and sum(per) >= 4
    c3 = Sx["rmse_mean"] <= RMSE_MAX
    ok = c1 and c2 and c3
    cov = Sx.get("interval90_coverage", float("nan"))
    res = {"date": dt.date.today().isoformat(), "pass": ok,
           "1_reproduction": {"pass": c1, "P_rmse_mean": P["rmse_mean"], "limit": RMSE_MAX},
           "2_satellite_value": {"pass": c2, "S_over_baseline": ratio,
                                 "seeds_with_3pct": sum(per), "S_rmse": Sx["rmse_mean"],
                                 "baseline_rmse": B["rmse_mean"]},
           "3_shipped_accuracy": {"pass": c3, "S_rmse_mean": Sx["rmse_mean"], "limit": RMSE_MAX},
           "reported": {"rows_P": P["rows"], "rows_paper": 34495, "sites_P": P["sites"],
                        "no_tempo_share_P": P["no_tempo_share"], "no_tempo_share_S": Sx["no_tempo_share"],
                        "near_road_S": Sx.get("near_road"), "test_2025_P": P["test_2025"],
                        "test_2025_S": Sx["test_2025"], "interval90_coverage_S": cov,
                        "intervals_validated": 0.85 <= cov <= 0.95,
                        "spatial_temporal_r2_P_seed1": {k: P["seeds"]["1"][k] for k in ("spatial_r2", "temporal_r2")}}}
    (out / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print("PASS" if ok else "FAIL: surface is exploratory; outputs print UNVALIDATED")


def health():
    import importlib
    bad = [m for m in ("numpy", "scipy", "netCDF4", "cv2", "rasterio", "pyproj", "requests",
                       "lightgbm", "optuna", "sklearn", "pandas", "duckdb", "shapely", "h5py")
           if importlib.util.find_spec(m) is None]
    print("missing modules: " + (", ".join(bad) if bad else "none"))


# ---------------------------------------------------------------- area of applicability

LOCATION_COLS = STATIC_COLS + AEF_FEATS


def aoa_fit(t, model, fl):
    """Area of applicability (Meyer & Pebesma 2021) on the location predictors only.

    Deviation from the method's default (all predictors): the time-varying predictors span the
    same range across the region on every day, so the question a map cell raises is spatial
    extrapolation, which the predictors fixed per site carry. One row per training site."""
    import numpy as np
    from scipy.spatial.distance import cdist, pdist
    gain = np.asarray(model.booster_.feature_importance("gain"), dtype=float)
    if len(gain) != len(FEATURES):
        die(f"model has {len(gain)} features, expected {len(FEATURES)}")
    w = gain[[FEATURES.index(c) for c in LOCATION_COLS]]
    w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))
    site_fold = {}
    for k, (_, te) in enumerate(fl):
        for s in t["site"].iloc[te].unique():
            site_fold[s] = k
    sites = t.groupby("site", sort=True)[LOCATION_COLS].first()
    sites = sites[np.isfinite(sites.to_numpy()).all(axis=1)]
    X = sites.to_numpy(dtype=float)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd * w
    dbar = float(pdist(Z).mean())
    fold = np.array([site_fold[s] for s in sites.index])
    D = cdist(Z, Z)
    D[fold[:, None] == fold[None, :]] = np.inf
    train_di = D.min(axis=1) / dbar
    q25, q75 = np.percentile(train_di, [25, 75])
    thr = min(q75 + 1.5 * (q75 - q25), float(train_di.max()))
    return {"mu": mu, "sd": sd, "w": w, "Z": Z, "dbar": dbar, "train_di": train_di,
            "threshold": float(thr), "sites": list(sites.index)}


def aoa_apply(fit, X):
    """Dissimilarity index and inside flag (int8) for rows of LOCATION_COLS values."""
    import numpy as np
    from scipy.spatial.distance import cdist
    X = np.asarray(X, dtype=float)
    ok = np.isfinite(X).all(axis=1)
    di = np.full(len(X), np.nan)
    if ok.any():
        Z = (X[ok] - fit["mu"]) / fit["sd"] * fit["w"]
        di[ok] = cdist(Z, fit["Z"]).min(axis=1) / fit["dbar"]
    inside = (ok & (np.nan_to_num(di, nan=np.inf) <= fit["threshold"])).astype("int8")
    return di, inside


# ---------------------------------------------------------------- parity and predict

PARITY_RTOL = 1e-6
TIER = "published method"
PASS_RULE_DATE = {"v1": "2026-12-10", "v2": "2026-12-24"}     # declared, by GEOS-CF version
GCF2_TESTED_END = dt.date(2025, 8, 3)     # last local day wholly from the v2 hindcast
CAVEAT = ("Modeled estimate, not a measurement: the daily maximum of hourly NO2 over a 0.01 degree "
          "(about 1 km) cell from the surface-no2 config-S model (Murray et al. 2026 method). It "
          "cannot show NAAQS attainment, underpredicts the highest days, and averages away "
          "fenceline, roadside and plume peaks. Cells far from monitors or outside the area of "
          "applicability (aoa = 0) are extrapolation. Per-cell 90% intervals failed validation "
          "and are not provided.")
CAMRA = ("Outputs are leads, not violation evidence. Louisiana's CAMRA (La. R.S. 30:2383.1 et "
         "seq.) limits how non-reference monitoring data may be used.")
ATTRIBUTION = ("TEMPO, GEOS-CF, gridMET, AQS, NLCD, MODIS: US government data. The AlphaEarth "
               "Foundations Satellite Embedding dataset is produced by Google and Google DeepMind "
               "(CC BY 4.0). WorldPop (CC BY 4.0). GRIP4 (Meijer et al. 2018). Copernicus GLO-90 "
               "(c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided "
               "under COPERNICUS by the European Union and ESA.")
SEASONS = ["DJF", "MAM", "JJA", "SON"]


def code_sha256():
    import hashlib
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def compare_features(a, b, cols):
    """Row-aligned comparison: equal if both NaN, else |a-b| <= PARITY_RTOL * max(1, |b|)."""
    import numpy as np
    if len(a) != len(b):
        return {"max_rel_diff": float("inf"), "worst_feature": "(row count)", "pass": False}
    worst, worst_col = 0.0, None
    for c in cols:
        x, y = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
        nx, ny = np.isnan(x), np.isnan(y)
        d = np.where(nx & ny, 0.0, np.abs(x - y) / np.maximum(1.0, np.abs(y)))
        d = np.where(nx ^ ny, np.inf, d)
        m = float(d.max()) if len(d) else 0.0
        if worst_col is None or m > worst:
            worst, worst_col = m, c
    return {"max_rel_diff": worst, "worst_feature": worst_col, "pass": worst <= PARITY_RTOL}


def _tempo_days(days):
    """The days whose TEMPO features a run needs: each day and the one before (for
    no2_max_lag1), never before START, since training computed none earlier."""
    want = set()
    for d in days:
        want.add(d)
        if d - dt.timedelta(days=1) >= START:
            want.add(d - dt.timedelta(days=1))
    return sorted(want)


def parity(data, tempo_dir, site, wdir, win=None, start=START, end=END, yes=False, workers=None):
    """Rebuild one training monitor's config-S rows through the prediction path and compare
    every feature with features/table_S.csv. Run inside the prediction window when the
    monitor's cell lies in it, so window-wide inputs (off-centre VCF pixels, the gridMET bbox)
    are what gets checked."""
    sites = {s["site"]: s for s in read_sites(data)}
    if site not in sites:
        die(f"site {site} is not in {data}/aqs/sites.csv")
    s = sites[site]
    if s["near_road"]:
        die(f"site {site} is near-road, so it is not in the config-S training rows")
    cell = (s["cell_i"], s["cell_j"])
    wdir = Path(wdir)
    in_window = win is not None and cell in set(win["cells"])
    if in_window:
        fwin, fdir = win, wdir
    else:
        la, lo = cell_centre(*cell)
        fwin, fdir = bbox_window(la, lo, la, lo), wdir / f"parity_{site}"
    fetch_window(data, fwin, fdir, yes, start, end)
    ref, _ = load_table(data, "S")
    ref = ref[(ref["site"] == site) & (ref["date"] >= start.isoformat())
              & (ref["date"] <= end.isoformat())].sort_values("date").reset_index(drop=True)
    if not len(ref):
        die(f"site {site} has no config-S training rows between {start} and {end}")
    days = [dt.date.fromisoformat(d) for d in ref["date"]]
    sub = dict(fwin, cells=[cell])
    tempo = window_tempo(tempo_dir, sub, _tempo_days(days), workers)
    t = window_table(data, fdir, sub, days, tempo)
    r = compare_features(t, ref, FEATURES)
    res = {"site": site, "rows": int(len(ref)), "max_rel_diff": r["max_rel_diff"],
           "worst_feature": r["worst_feature"], "pass": bool(r["pass"]),
           "code_sha256": code_sha256(), "in_window": in_window, "window": fwin["name"],
           "period": f"{start}/{end}", "date": dt.date.today().isoformat()}
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "parity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("parity PASS" if res["pass"] else
          f"parity FAIL: {res['worst_feature']} differs by {res['max_rel_diff']:.3g} (relative)")
    return res


def require_parity(wdir):
    p = Path(wdir) / "parity.json"
    if not p.exists():
        die(f"no parity.json in {wdir}: run `parity` with the same window and --work first; "
            "predict writes nothing until the prediction path reproduces a training monitor")
    r = json.loads(p.read_text())
    if not r.get("pass"):
        die(f"parity failed ({r.get('worst_feature')}, {r.get('max_rel_diff')}); predict refuses "
            "until it passes")
    if r.get("code_sha256") != code_sha256():
        die("parity.json was made with a different sno2.py; rerun parity")
    return r


def season_of(d):
    return {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2}.get(d.month, 3)


def grid_tier(passed, source, end):
    """(tier, message or None) for a grid ending on `end`. A v2 grid that runs into the running
    analysis is exploratory even after a pass: the rule tested hindcast inputs only."""
    if not passed:
        return "exploratory", ("UNVALIDATED: the surface-no2 pass rule has not passed for this "
                               "data folder; this is not a finding.")
    if source == "v2" and end > GCF2_TESTED_END:
        return "exploratory", (f"UNVALIDATED: days after {GCF2_TESTED_END} use the running GEOS-CF v2 "
                               "analysis, whose values jump from the hindcast the model was trained "
                               "and tested on; this is not a finding.")
    return TIER, None


def summarize(arr, dates):
    """Period summaries of a (time, lat, lon) daily-max array."""
    import warnings
    import numpy as np
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = {"mean": np.nanmean(arr, axis=0), "median": np.nanmedian(arr, axis=0),
               "p90": np.nanpercentile(arr, 90, axis=0),
               "n_days": np.isfinite(arr).sum(axis=0).astype("int32"), "seasons": SEASONS}
        sea = np.array([season_of(d) for d in dates])
        out["season_mean"] = np.stack([np.nanmean(arr[sea == k], axis=0) if (sea == k).any()
                                       else np.full(arr.shape[1:], np.nan) for k in range(4)])
    return out


def final_model(data, results=None):
    """Config S refit on every S training row with the tuned parameters (no model was saved)."""
    import hashlib
    p = Path(results or Path(data) / "results") / "S_params.json"
    if not p.exists():
        die(f"{p} is missing; train config S first")
    params = json.loads(p.read_text())["params"]
    sha = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
    t, _ = load_table(data, "S")
    return lgb_model(params).fit(t[FEATURES], t["y"]), sha


def haversine_km(la1, lo1, la2, lo2):
    import numpy as np
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def s_monitors(data):
    """Config-S training monitors (not near-road)."""
    return [s for s in read_sites(data) if not s["near_road"]]


def nearest_s_monitor(data, win):
    s, w, n, e = window_bounds(win)
    la, lo = 0.5 * (s + n), 0.5 * (w + e)
    return min(s_monitors(data), key=lambda m: float(haversine_km(la, lo, m["lat"], m["lon"])))["site"]


def local_check(data, win, km=25.0, results=None):
    """Out-of-fold RMSE and bias (prediction minus observation) of each config-S training
    monitor within km of the window, per seed and averaged. Reported, not gated."""
    import numpy as np
    import pandas as pd
    lat = np.array([cell_centre(i, j)[0] for i, j in win["cells"]])
    lon = np.array([cell_centre(i, j)[1] for i, j in win["cells"]])
    oof = {}
    for k in range(1, 6):
        p = Path(results or Path(data) / "results") / f"S_oof_seed{k}.csv"
        if p.exists():
            oof[k] = pd.read_csv(p)
    out = []
    for s in s_monitors(data):
        d = float(haversine_km(s["lat"], s["lon"], lat, lon).min())
        if d > km:
            continue
        r = {"site": s["site"], "km_from_window": round(d, 2), "seeds": {}}
        for k, df in oof.items():
            x = df[df["site"] == s["site"]]
            if len(x):
                e = x["pred"] - x["y"]
                r["seeds"][k] = {"n": int(len(x)), "rmse": float(np.sqrt((e ** 2).mean())),
                                 "bias": float(e.mean())}
        if r["seeds"]:
            r["rmse"] = float(np.mean([v["rmse"] for v in r["seeds"].values()]))
            r["bias"] = float(np.mean([v["bias"] for v in r["seeds"].values()]))
        out.append(r)
    return out


def write_grid(out_dir, win, dates, daily, has_tempo, summ, dist_km, di, aoa, in_poly, attrs):
    """CF NetCDF of the daily grid and its summaries, plus a GeoTIFF of the period mean."""
    import netCDF4
    import numpy as np
    import rasterio
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"no2_{win['name']}_{dates[0]}_{dates[-1]}.nc"
    tmp = p.with_name(p.name + ".tmp")
    lat = np.array([cell_centre(i, 0)[0] for i in range(win["i0"], win["i1"] + 1)])
    lon = np.array([cell_centre(0, j)[1] for j in range(win["j0"], win["j1"] + 1)])
    a = {"Conventions": "CF-1.8", "title": "surface-no2 config-S daily maximum NO2",
         "config": "S", "tier": TIER, "pass_rule_date": PASS_RULE_DATE["v1"],
         "period": f"{dates[0]}/{dates[-1]}", "caveat": CAVEAT, "camra": CAMRA,
         "attribution": ATTRIBUTION, "window": win["name"], "grid_resolution_deg": RES}
    a.update(attrs)
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as ds:
        ds.createDimension("time", len(dates))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        ds.createDimension("season", 4)
        v = ds.createVariable("time", "i4", ("time",))
        v[:] = [(d - dt.date(1970, 1, 1)).days for d in dates]
        v.units, v.calendar, v.standard_name = "days since 1970-01-01", "standard", "time"
        v = ds.createVariable("lat", "f8", ("lat",))
        v[:], v.units, v.standard_name = lat, "degrees_north", "latitude"
        v = ds.createVariable("lon", "f8", ("lon",))
        v[:], v.units, v.standard_name = lon, "degrees_east", "longitude"
        v = ds.createVariable("season", str, ("season",))
        for k, sname in enumerate(SEASONS):
            v[k] = sname

        def var(name, dtype, dims, data, units=None, long=None, fill=None):
            x = ds.createVariable(name, dtype, dims, zlib=True, fill_value=fill)
            x[:] = data
            if units:
                x.units = units
            if long:
                x.long_name = long

        var("no2_dmax", "f4", ("time", "lat", "lon"), daily, "ppb",
            "daily maximum of hourly NO2, config-S model estimate", np.float32(np.nan))
        var("has_tempo", "i1", ("time", "lat", "lon"), has_tempo, None,
            "1 if the cell-day kept TEMPO data after cloud screening")
        for k, long in (("mean", "period mean of daily max"), ("median", "period median of daily max"),
                        ("p90", "90th percentile of daily max over the period")):
            var(k, "f4", ("lat", "lon"), summ[k], "ppb", long, np.float32(np.nan))
        var("season_mean", "f4", ("season", "lat", "lon"), summ["season_mean"], "ppb",
            "seasonal mean of daily max (DJF, MAM, JJA, SON)", np.float32(np.nan))
        var("n_days", "i4", ("lat", "lon"), summ["n_days"], None, "days predicted")
        var("dist_monitor_km", "f4", ("lat", "lon"), dist_km, "km",
            "distance to the nearest config-S training monitor")
        var("di", "f4", ("lat", "lon"), di, None,
            "dissimilarity index, location predictors (Meyer & Pebesma 2021)", np.float32(np.nan))
        var("aoa", "i1", ("lat", "lon"), aoa, None, "1 inside the area of applicability")
        var("in_polygon", "i1", ("lat", "lon"), in_poly, None,
            "1 inside the parish or county polygon, 0 in the margin")
        for k, val in a.items():
            ds.setncattr(k, val)
    tmp.replace(p)
    tif = p.with_name(p.name.replace(".nc", "_mean.tif"))
    ttmp = tif.with_name(tif.name + ".tmp")
    with rasterio.open(ttmp, "w", driver="GTiff", height=len(lat), width=len(lon), count=1,
                       dtype="float32", crs="EPSG:4326", nodata=float("nan"),
                       transform=rasterio.Affine(RES, 0, lon[0] - RES / 2, 0, -RES, lat[-1] + RES / 2)) as ds:
        ds.write(np.asarray(summ["mean"], dtype="float32")[::-1], 1)
        ds.update_tags(tier=a["tier"], caveat=CAVEAT, camra=CAMRA, attribution=ATTRIBUTION)
    ttmp.replace(tif)
    return p


def _window_from_args(a):
    if a.bbox:
        try:
            s, w, n, e = (float(x) for x in a.bbox.split(","))
        except ValueError:
            die(f"--bbox needs S,W,N,E, got {a.bbox}")
        return bbox_window(s, w, n, e)
    if not (a.parish and a.state):
        die("give --parish NAME --state XX, or --bbox S,W,N,E")
    return parish_window(a.state, a.parish, a.margin_km)


def _period(a):
    start = dt.date.fromisoformat(a.start) if a.start else START
    end = dt.date.fromisoformat(a.end) if a.end else END
    if start < START:
        die(f"--start {start} is before the inputs begin ({START})")
    if end > dt.date(2025, 12, 31) and geoscf_source(a.data) == "v1":
        die(f"--end {end} is past 2025-12-31 (GEOS-CF v1 ends 2026-01-02); use a data folder "
            "fetched and trained with --geoscf v2")
    if start > end:
        die("--start is after --end")
    return start, end


def _work_dir(a, win, start, end):
    return Path(a.work) if a.work else Path(a.out) / f"work_{win['name']}_{start}_{end}"


def _check_inputs(data, tempo_dir, end):
    data = Path(data)
    if not (data / "aqs" / "sites.csv").is_file():
        die(f"--data {data} is not readable or not a surface-no2 data folder")
    import numpy as np
    last = max(str(x) for x in np.load(data / "geoscf" / "daily.npz")["dates"])
    if last < end.isoformat():
        die(f"GEOS-CF in {data}/geoscf/daily.npz ends {last}, before --end {end}; fetch it first")
    by = tempo_files_by_day(tempo_dir)
    if not by:
        die(f"no TEMPO_NO2_L3_V04 granules in {tempo_dir}")
    if max(by) < end:
        die(f"TEMPO granules in {tempo_dir} end {max(by)}, before --end {end}; fetch them first")


def predict(a):
    import numpy as np
    win = _window_from_args(a)
    start, end = _period(a)
    wdir = _work_dir(a, win, start, end)
    require_parity(wdir)
    _check_inputs(a.data, a.tempo, end)
    rdir = Path(a.results or Path(a.data) / "results")
    res = rdir / "result.json"
    if not res.exists():
        die(f"{res} is missing: run train and report first; the grid's tier comes from it")
    passed = json.loads(res.read_text()).get("pass") is True
    source = geoscf_source(a.data)
    tier, warning = grid_tier(passed, source, end)
    if warning:
        print(warning)
    fetch_window(a.data, win, wdir, a.yes, start, end)
    model, sha = final_model(a.data, rdir)
    tS, _ = load_table(a.data, "S")
    fit = aoa_fit(tS, model, folds(tS, 1))
    days = list(daterange(start, end))
    dix = {d.isoformat(): k for k, d in enumerate(days)}
    ny, nx = win["i1"] - win["i0"] + 1, win["j1"] - win["j0"] + 1
    daily = np.full((len(days), ny, nx), np.nan, dtype="float32")
    ht = np.zeros((len(days), ny, nx), dtype="int8")
    cells = win["cells"]
    for k in range(0, len(cells), a.chunk):
        sub = dict(win, cells=cells[k:k + a.chunk])
        tempo = window_tempo(a.tempo, sub, _tempo_days(days), a.workers)
        t = window_table(a.data, wdir, sub, days, tempo)
        del tempo
        ii = t["cell_i"].to_numpy() - win["i0"]
        jj = t["cell_j"].to_numpy() - win["j0"]
        tt = t["date"].map(dix).to_numpy()
        daily[tt, ii, jj] = model.predict(t[FEATURES]).astype("float32")
        ht[tt, ii, jj] = t["has_tempo"].to_numpy()
        print(f"  predict: {min(k + a.chunk, len(cells))}/{len(cells)} cells", flush=True)
    summ = summarize(daily, days)
    loc = {}
    for name in ("static.csv", "aef.csv"):
        for r in csv.DictReader(open(wdir / name)):
            loc.setdefault(r["cell"], {}).update(r)
    X = np.array([[float(loc[cell_name(i, j)][c]) if loc[cell_name(i, j)][c] not in ("", None)
                   else np.nan for c in LOCATION_COLS] for i, j in cells])
    di_v, aoa_v = aoa_apply(fit, X)
    mons = s_monitors(a.data)
    mla, mlo = np.array([m["lat"] for m in mons]), np.array([m["lon"] for m in mons])
    dist, di, aoa, inpoly = (np.zeros((ny, nx), "float32"), np.full((ny, nx), np.nan, "float32"),
                             np.zeros((ny, nx), "int8"), np.ones((ny, nx), "int8"))
    poly = None
    if win["polygon"]:
        from shapely.geometry import Point, shape
        from shapely.prepared import prep
        poly = prep(shape(win["polygon"]))
    for n, (i, j) in enumerate(cells):
        la, lo = cell_centre(i, j)
        y, x = i - win["i0"], j - win["j0"]
        dist[y, x] = haversine_km(la, lo, mla, mlo).min()
        di[y, x], aoa[y, x] = di_v[n], aoa_v[n]
        if poly is not None:
            inpoly[y, x] = int(poly.contains(Point(lo, la)))
    lc = local_check(a.data, win, results=rdir)
    print("local check (out-of-fold, config S, monitors within 25 km; reported, not gated):")
    for r in lc:
        print(f"  {r['site']}: {r['km_from_window']} km from window, RMSE {r.get('rmse', float('nan')):.2f} "
              f"ppb, bias {r.get('bias', float('nan')):+.2f} ppb over {len(r['seeds'])} seeds")
    if not lc:
        print("  none: no config-S training monitor within 25 km of the window")
    attrs = {"params_sha256": sha, "tier": tier, "pass_rule_date": PASS_RULE_DATE[source],
             "geoscf": source, "local_check": json.dumps(lc),
             "parity": (wdir / "parity.json").read_text(), "code_sha256": code_sha256()}
    p = write_grid(a.out, win, days, daily, ht, summ, dist, di, aoa, inpoly, attrs)
    pop_cells = int(inpoly.sum())
    print(f"tier: {tier}. {CAVEAT}")
    print(f"grid -> {p}; cells {len(cells)} ({pop_cells} in polygon), outside AOA "
          f"{int((aoa[inpoly == 1] == 0).sum())} of those")
    return p


# ---------------------------------------------------------------- CLI

def main(argv=None):
    p = argparse.ArgumentParser(prog="sno2.py", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    f = sub.add_parser("fetch", help="download one input into --data")
    f.add_argument("input", choices=["aqs", "geoscf", "gridmet", "aef", "static", "tempo"])
    f.add_argument("--data", help="data folder (every input but tempo)")
    f.add_argument("--tempo", help="fetch tempo: folder for the granules")
    f.add_argument("--geoscf", choices=["v1", "v2"], default="v1",
                   help="fetch geoscf: v1 OPeNDAP, or the v2 hindcast")
    f.add_argument("--start", help="tempo and geoscf v2: first local day")
    f.add_argument("--end", help="tempo and geoscf v2: last local day")
    f.add_argument("--workers", type=int, default=4, help="tempo and geoscf v2: connections")
    f.add_argument("--yes", action="store_true", help="agree to a download over 50 MB")
    s = sub.add_parser("sites", help="daily-max target and site list from the AQS files")
    s.add_argument("--data", required=True)
    t = sub.add_parser("tempo", help="TEMPO daily features at every site, configs P and S")
    t.add_argument("--data", required=True)
    t.add_argument("--tempo", required=True, help="folder of TEMPO_NO2_L3_V04 granules")
    t.add_argument("--workers", type=int)
    b = sub.add_parser("table", help="join every input into the training table")
    b.add_argument("--data", required=True)
    r = sub.add_parser("train", help="tune and cross-validate per the pass rule")
    r.add_argument("--data", required=True)
    r.add_argument("--config", choices=["P", "S", "S-noTEMPO"], required=True)
    r.add_argument("--trials", type=int, default=100)
    r.add_argument("--seeds", default="1,2,3,4,5")
    v = sub.add_parser("report", help="apply the pass rule to the train results")
    v.add_argument("--data", required=True)
    for name, hlp in (("parity", "rebuild a training monitor's rows through the prediction path"),
                      ("predict", "daily config-S grid for a parish or box (needs a passing parity)")):
        x = sub.add_parser(name, help=hlp)
        x.add_argument("--data", required=True)
        x.add_argument("--tempo", required=True, help="folder of TEMPO_NO2_L3_V04 granules")
        x.add_argument("--out", required=True, help="output folder")
        x.add_argument("--work", help="window work folder (default OUT/work_<window>_<start>_<end>)")
        x.add_argument("--parish")
        x.add_argument("--state")
        x.add_argument("--bbox", help="S,W,N,E in degrees")
        x.add_argument("--margin-km", type=float, default=5.0)
        x.add_argument("--start")
        x.add_argument("--end")
        x.add_argument("--yes", action="store_true", help="agree to downloads over 50 MB")
        x.add_argument("--workers", type=int)
        if name == "parity":
            x.add_argument("--site", help="config-S monitor id (default: nearest to the window)")
        else:
            x.add_argument("--chunk", type=int, default=300, help="cells per TEMPO pass")
            x.add_argument("--results", help="train/report output folder (default DATA/results)")
    a = p.parse_args(argv)
    if a.cmd == "health":
        return health()
    if a.cmd == "fetch":
        start = dt.date.fromisoformat(a.start) if a.start else START
        end = dt.date.fromisoformat(a.end) if a.end else END
        if a.input == "tempo":
            return fetch_tempo(a.tempo or die("fetch tempo needs --tempo DIR"), start, end,
                               a.workers, a.yes)
        if not a.data:
            die(f"fetch {a.input} needs --data DIR")
        if a.input == "geoscf" and a.geoscf == "v2":
            return fetch_geoscf_v2(a.data, start, end, a.workers, a.yes)
        return {"aqs": fetch_aqs, "geoscf": fetch_geoscf, "gridmet": fetch_gridmet,
                "aef": fetch_aef, "static": fetch_static}[a.input](a.data)
    if a.cmd == "sites":
        return build_sites(a.data)
    if a.cmd == "tempo":
        return build_tempo(a.tempo, a.data, a.workers)
    if a.cmd == "table":
        return build_table(a.data)
    if a.cmd == "train":
        return train(a.data, a.config, a.trials, [int(x) for x in a.seeds.split(",")])
    if a.cmd == "report":
        return report(a.data)
    if a.cmd == "predict":
        return predict(a)
    if a.cmd == "parity":
        win = _window_from_args(a)
        start, end = _period(a)
        _check_inputs(a.data, a.tempo, end)
        site = a.site or nearest_s_monitor(a.data, win)
        r = parity(a.data, a.tempo, site, _work_dir(a, win, start, end), win, start, end,
                   a.yes, a.workers)
        if not r["pass"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
