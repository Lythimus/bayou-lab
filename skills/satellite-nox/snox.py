#!/usr/bin/env python3
"""Satellite NOx point-source estimates from TROPOMI NO2 with Empa's ddeq (CSF method, settings of
Kuhlmann et al., ACP 26:4405, 2026), compared with CAMPD CEMS and LDEQ ERIC reported NOx.

Run with (see SKILL.md):
  uv run -q --no-project --python 3.12 --with ddeq==1.1 --with "numpy<2.4" --with "xarray<2025.11" \
      --with "pandas<3" --with h5py --with h5netcdf --with fsspec --with aiohttp --with requests \
      python -I snox.py <command> ...

  snox.py health
  snox.py licences [--accept]                                          ERA5 licences on the CDS account
  snox.py find --lat L --lon L --start D --end D [--every N]          orbits over a point, cloud screen
  snox.py estimate --name N --lat L --lon L (--start D --end D [--every N] | --times T,T,...)
  snox.py compare <estimates.json> [--eric]                            CAMPD (and ERIC) within 30 km
  snox.py validate reproduce|cems|isolated                             the pre-declared tests in SKILL.md

Every network-reading command takes --max-mb (default 50). A run that would exceed it stops with
exit 4 before reading; pass a larger --max-mb only after the user agreed to that size.
Exit codes: 1 test failed, 2 usage, 3 no data, 4 gate refused, 5 source down or test INCOMPLETE,
6 credentials or licence missing.
Cache: ~/.cache/bayou-lab/satellite-nox/.
"""
import argparse
import datetime as dt
import functools
import http.client
import json
import math
import netrc
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

# Flipped to True only by a recorded PASS of `validate reproduce` (SKILL.md, Validation status).
VALIDATED = False

CACHE = os.path.expanduser("~/.cache/bayou-lab/satellite-nox")
AWS = "https://meeo-s5p.s3.amazonaws.com"
CDSE_TOKEN = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_CATALOG = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE_DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products(%s)/$value"
CAMPD = "https://api.epa.gov/easey"
SUPPLEMENT = "https://acp.copernicus.org/articles/26/4405/2026/acp-26-4405-2026-supplement.zip"
UA = "bayou-lab-satellite-nox"

# Measured 2026-12-01 on RPRO 020400 at Labadie with 64 KB read blocks: locating the plant and
# reading qa_value ~8 MB, every CSF input 36-77 MB more (more pixels fall in the window near nadir,
# where they are smallest); MB_FULL takes the high end so prechecks do not undercount. 1 MB blocks gave the same bytes out for
# 15 + 80 MB, because each small compressed chunk pulled a whole block.
MB_SCREEN = 8
MB_FULL = 80
MB_AUX = 10  # AUX_CTMANA box at two time steps; ranged reads of contiguous fields

QA_MIN = 0.75
DMAX = 30e3          # plume length used by the paper (m)
PLUME_WIDTH = 80e3   # +/- 40 km across wind
WIND_MIN = 2.0       # m/s; the paper drops slower winds
SHIFT_MAX = 10e3     # m; Gaussian shift or width above this is dropped
SIZE_FLOOR_KT = 3.0  # kt NOx (as NO2) per year; the paper's plant selection threshold
KG_PER_LB = 0.45359237
KG_PER_SHORT_TON = 907.18474

# Part 75 hours are local standard time all year. Offsets by state for the states this plugin
# compares most; others fall back to a longitude estimate, which is flagged.
STD_OFFSET = {"LA": -6, "TX": -6, "MS": -6, "AR": -6, "AL": -6, "MO": -6, "IL": -6, "OK": -6,
              "KS": -6, "IA": -6, "MN": -6, "WI": -6, "ND": -6, "NE": -6, "SD": -6,
              "OH": -5, "IN": -5, "KY": -5, "TN": -6, "GA": -5, "FL": -5, "PA": -5, "WV": -5,
              "VA": -5, "NC": -5, "SC": -5, "MI": -5, "NY": -5,
              "UT": -7, "MT": -7, "CO": -7, "WY": -7, "NM": -7, "AZ": -7, "ID": -7,
              "CA": -8, "NV": -8, "OR": -8, "WA": -8}
NEIGHBOR_STATES = {"LA": ["LA", "TX", "MS", "AR"], "TX": ["TX", "LA", "NM", "OK", "AR"],
                   "MO": ["MO", "IL", "KY", "TN", "AR", "KS", "IA", "NE", "OK"]}


class Gate(Exception):
    pass


class SourceDown(Exception):
    pass


class Transient(SourceDown):
    """A dropped connection or timeout: worth another try, unlike an HTTP refusal."""


class NoCreds(Exception):
    pass


def die(msg, code=2):
    print("error: " + msg, file=sys.stderr)
    sys.exit(code)


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def cpath(*parts):
    p = os.path.join(CACHE, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# ---------------------------------------------------------------- byte budget

# The user approved 5 GB in total for both validation tests (2026-12-01), raised to 6 GB the same
# day and 7 then 8 GB the next, not per command, so the tests share a ledger that also holds the
# build probes.
TEST_BUDGET_MB = 8000
LEDGER = os.path.join(CACHE, "validation", "ledger.json")


class Budget:
    """Counts network bytes across ranged reads and whole downloads; stops at the agreed cap.
    With a ledger, bytes already spent by earlier runs count against the cap too."""

    def __init__(self, max_mb, ledger=None):
        self.cap = max_mb * 1e6
        self.used = 0.0
        self.ledger = ledger
        if ledger:
            spent = json.load(open(ledger))["mb_used"] * 1e6 if os.path.exists(ledger) else 0.0
            self.cap = min(self.cap, TEST_BUDGET_MB * 1e6 - spent)
            if self.cap <= 0:
                raise Gate("the %d MB test budget is spent (%s)" % (TEST_BUDGET_MB, ledger))

    def add(self, nbytes, what=""):
        self.used += nbytes
        if self.ledger:
            os.makedirs(os.path.dirname(self.ledger), exist_ok=True)
            prev = json.load(open(self.ledger)) if os.path.exists(self.ledger) else {"mb_used": 0.0, "log": []}
            prev["mb_used"] = round(prev["mb_used"] + nbytes / 1e6, 2)
            prev["log"].append([dt.datetime.now().isoformat(timespec="seconds"), what, round(nbytes / 1e6, 2)])
            json.dump(prev, open(self.ledger, "w"), indent=0)
        if self.used > self.cap:
            raise Gate("byte budget of %.0f MB exceeded after %.0f MB (%s); rerun with a larger "
                       "--max-mb only after the user agrees" % (self.cap / 1e6, self.used / 1e6, what))

    def precheck(self, est_mb, what):
        if est_mb * 1e6 > self.cap:
            raise Gate("%s needs about %.0f MB, over --max-mb %.0f; state the size and get the "
                       "user's agreement" % (what, est_mb, self.cap / 1e6))


def http_get(url, headers=None, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            raise SourceDown("%s -> HTTP %s" % (url.split("?")[0], e.code))
        except (OSError, http.client.HTTPException) as e:
            if attempt == 2:
                raise SourceDown("%s -> %s: %s" % (url.split("?")[0], type(e).__name__, e))
            time.sleep(5 * 2 ** attempt)


# ---------------------------------------------------------------- TROPOMI on AWS

def processor_for(day, want=None):
    """RPRO (v2.4 reprocessing) where it exists, else OFFL. Comparisons never mix versions.
    The bucket's RPRO 020400 ends on 2022-07-25 (listing checked 2026-12-02). OFFL carries on as
    020400, then 0205xx, 0206xx and 0208xx, so later years mix versions."""
    if want:
        return want
    return "RPRO" if day < dt.date(2022, 7, 26) else "OFFL"


def list_orbits(day, processor):
    key = cpath("listing", processor, day.isoformat() + ".json")
    if os.path.exists(key):
        return json.load(open(key))
    prefix = "%s/L2__NO2___/%s/" % (processor, day.strftime("%Y/%m/%d"))
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        body = http_get(AWS + "/?" + urllib.parse.urlencode(q)).decode()
        for k, s in re.findall(r"<Key>([^<]+\.nc)</Key>.*?<Size>(\d+)</Size>", body, re.S):
            m = re.search(r"NO2____(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{5})_(\d{2})_(\d{6})_", k)
            # The first months of RPRO also hold an older 010202 copy of each orbit.
            if m and (processor != "RPRO" or m.group(5) == "020400"):
                out.append({"key": k, "size": int(s), "start": m.group(1), "end": m.group(2),
                            "orbit": int(m.group(3)), "version": m.group(5)})
        t = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", body)
        if not t:
            break
        token = t.group(1)
    if day < dt.date.today() - dt.timedelta(days=7):
        json.dump(out, open(key, "w"))
    return out


def ts(s):
    return dt.datetime.strptime(s, "%Y%m%dT%H%M%S")


def candidate_orbits(day, lon, processor):
    """Orbits whose time span overlaps the expected local early-afternoon overpass."""
    pred = dt.datetime.combine(day, dt.time(0)) + dt.timedelta(hours=13.5 - lon / 15.0)
    lo, hi = pred - dt.timedelta(hours=1.7), pred + dt.timedelta(hours=1.7)
    return [o for o in list_orbits(day, processor)
            if ts(o["start"]) < hi and ts(o["end"]) > lo and _swath_can_reach(o, lon)]


def _swath_can_reach(orbit, lon):
    """False when the orbit's ground track runs too far east or west for the swath to hold `lon`,
    so an orbit that cannot contain the source costs no screening read. The local solar hour at
    orbit start fixes the track. In the 54 orbits screened for the 2021 tests (30-39 N), every one
    whose swath held the source started between 11.06 and 12.99 h. The limits leave about 0.3 h
    (4 degrees) of margin on each side, and screening still decides every orbit that passes."""
    t = ts(orbit["start"])
    h = (t.hour + t.minute / 60 + t.second / 3600 + lon / 15.0) % 24
    return 10.8 <= h <= 13.4


def _retry(fn, what, tries=3):
    """Run a network read again after a dropped connection (the machine slept, a server hung up).
    Each try reopens the file, so an expired CDSE token is replaced. A read that keeps failing is
    SourceDown: exit 1 is kept for a test that ran and failed."""
    import aiohttp
    for attempt in range(tries):
        try:
            return fn()
        except (OSError, aiohttp.ClientError, Transient) as e:
            if attempt == tries - 1:
                raise SourceDown("%s failed %d times: %s: %s" % (what, tries, type(e).__name__, e))
            log("  %s: %s: %s; retrying" % (what, type(e).__name__, e))
            time.sleep(20 * 2 ** attempt)


def open_remote(url, headers=None, budget=None, block_size=2 ** 16):
    """Ranged HTTP file. With a budget, a fetch that would pass the cap raises Gate before the
    bytes are requested: a read pattern that touches far more of the file than expected (an
    unchunked variable, an unexpected layout) must not pull it all and only then be counted."""
    import fsspec
    fs = fsspec.filesystem("https", client_kwargs={"headers": headers or {}} if headers else {})
    f = fs.open(url, block_size=block_size, cache_type="blockcache")
    if budget is not None:
        fetch, room, got = f.cache.fetcher, budget.cap - budget.used, [0]

        def guarded(start, end):
            if got[0] + (end - start) > room:
                raise Gate("a read of %s would pass the %.0f MB cap after %.0f MB; stopped before "
                           "fetching" % (url.split("?")[0].rsplit("/", 1)[-1][:60], budget.cap / 1e6,
                                         (budget.used + got[0]) / 1e6))
            got[0] += end - start
            return fetch(start, end)
        f.cache.fetcher = guarded
    return f


def _window(lat, lon, slat, slon, dlat, dlon):
    import numpy as np
    m = (np.abs(lat - slat) <= dlat) & (np.abs(lon - slon) <= dlon)
    if not m.any():
        return None
    r, c = np.where(m.any(1))[0], np.where(m.any(0))[0]
    return slice(int(r.min()), int(r.max()) + 1), slice(int(c.min()), int(c.max()) + 1)


def subset_orbit(orbit, src, budget, screen_only=False, min_valid=None):
    """Read only the window around the source. Returns (path or None, screen dict)."""
    import h5py
    import numpy as np
    import xarray as xr

    name = os.path.basename(orbit["key"])
    out = cpath("l2", src["tag"], name)
    # The screen result depends on the threshold, so it is part of the cache key.
    scr = cpath("l2", src["tag"], "%s.screen-%s.json" % (name, "auto" if min_valid is None else min_valid))
    if os.path.exists(scr):
        info = json.load(open(scr))
        if screen_only or not info.get("usable") or os.path.exists(out):
            return (out if os.path.exists(out) else None), info

    budget.precheck(budget.used / 1e6 + MB_SCREEN, "screening orbit %d" % orbit["orbit"])
    f, counted = open_remote(AWS + "/" + orbit["key"], budget=budget), 0
    try:
        h = h5py.File(f, "r")
        lat = h["PRODUCT/latitude"][0]
        lon = h["PRODUCT/longitude"][0]
        win = _window(lat, lon, src["lat"], src["lon"], 1.5, 2.0)
        info = {"orbit": orbit["orbit"], "version": orbit["version"], "file": name, "usable": False}
        if win is None:
            info["reason"] = "source outside swath"
        else:
            qa = h["PRODUCT/qa_value"][0][win] * 0.01
            la, lo = lat[win], lon[win]
            km = np.hypot((la - src["lat"]) * 111.2, (lo - src["lon"]) * 111.2 * math.cos(math.radians(src["lat"])))
            near = km <= 30
            info["pixels_30km"] = int(near.sum())
            info["valid_30km"] = int(((qa > QA_MIN) & near).sum())
            info["min_km_to_pixel"] = float(km.min())
            edge = (win[1].start == 0) or (win[1].stop == lat.shape[1])
            info["swath_edge"] = bool(edge)
            need = min_valid if min_valid is not None else max(10, int(0.5 * info["pixels_30km"]))
            # Swath-edge pixels are up to ~15 km wide along the scan, and the paper used
            # edge overpasses, so only a source well beyond the outermost pixel is rejected.
            if info["min_km_to_pixel"] > 15:
                info["reason"] = "source outside swath"
            elif info["valid_30km"] < need:
                info["reason"] = "cloud or low quality: %d of %d pixels within 30 km pass qa > %.2f" % (
                    info["valid_30km"], info["pixels_30km"], QA_MIN)
            else:
                info["usable"] = True
        screened = f.cache.total_requested_bytes
        budget.add(screened, "screen")
        counted = screened
        if not info["usable"] or screen_only:
            json.dump(info, open(scr, "w"))
            return None, info

        budget.precheck(budget.used / 1e6 + MB_FULL - MB_SCREEN, "reading orbit %d" % orbit["orbit"])
        rows, cols = win
        groups = {"PRODUCT": ["latitude", "longitude", "delta_time", "time_utc", "qa_value",
                              "nitrogendioxide_tropospheric_column",
                              "nitrogendioxide_tropospheric_column_precision", "averaging_kernel",
                              "air_mass_factor_total", "air_mass_factor_troposphere",
                              "tm5_constant_a", "tm5_constant_b", "tm5_tropopause_layer_index"],
                  "PRODUCT/SUPPORT_DATA/GEOLOCATIONS": ["latitude_bounds", "longitude_bounds",
                                                        "solar_zenith_angle"],
                  "PRODUCT/SUPPORT_DATA/INPUT_DATA": ["surface_pressure", "surface_altitude",
                                                      "cloud_fraction_crb"],
                  "PRODUCT/SUPPORT_DATA/DETAILED_RESULTS": ["cloud_fraction_crb"]}
        tmp = out + ".part"
        mode, written = "w", set()
        for g, names in groups.items():
            ds = xr.open_dataset(f, group=g, engine="h5netcdf", decode_timedelta=False)
            # cloud_fraction_crb sits in a different group across processor versions; keep the first.
            keep = [n for n in names if n in ds.variables and n not in written]
            written.update(keep)
            sub = ds[keep]
            sel = {}
            if "scanline" in sub.dims:
                sel["scanline"] = rows
            if "ground_pixel" in sub.dims:
                sel["ground_pixel"] = cols
            sub = sub.isel(sel).load()
            for v in sub.variables.values():
                v.encoding = {k: v.encoding[k] for k in ("dtype", "_FillValue", "units", "calendar")
                              if k in v.encoding}
            sub.to_netcdf(tmp, mode=mode, group=g, engine="h5netcdf")
            mode = "a"
            ds.close()
        budget.add(f.cache.total_requested_bytes - screened, "orbit read")
        counted = f.cache.total_requested_bytes
        os.replace(tmp, out)
        json.dump(info, open(scr, "w"))
        return out, info
    finally:
        if f.cache.total_requested_bytes > counted:  # a read that failed still used the network
            budget.add(f.cache.total_requested_bytes - counted, "orbit read (failed)")
        f.close()


# ---------------------------------------------------------------- credentials

CREDENTIALS = os.environ.get("BAYOU_CREDENTIALS", os.path.expanduser("~/.claude/bayou-credentials.md"))


def cred(*names):
    """First of `names` set in the environment or as a `NAME: value` line in the bayou credentials
    file (the convention bayou's skills share). Values are never printed."""
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    try:
        text = open(CREDENTIALS, encoding="utf-8").read()
    except FileNotFoundError:
        return None
    for n in names:
        m = re.search(r"^%s:[ \t]*(\S+)[ \t]*$" % re.escape(n), text, re.M)
        if m and not m.group(1).startswith("<"):
            return m.group(1)
    return None


def cdse_creds():
    """("password", user, pw) for the account login, which the OData download service requires;
    an OAuth (Sentinel Hub) client's token is refused there with DAT-ZIP-609 "Token audience not
    allowed", so the client is only a last resort and will fail on AUX downloads."""
    u, pw = cred("CDSE_USERNAME"), cred("CDSE_PASSWORD")
    if u and pw:
        return "password", u, pw
    try:
        a = netrc.netrc().authenticators("identity.dataspace.copernicus.eu")
    except (FileNotFoundError, netrc.NetrcParseError):
        a = None
    if a:
        return "password", a[0], a[2]
    cid, sec = cred("CDSE_CLIENT_ID"), cred("CDSE_CLIENT_SECRET")
    if cid and sec:
        return "client", cid, sec
    raise NoCreds("Copernicus Data Space login missing: CDSE_USERNAME and CDSE_PASSWORD in "
                  "~/.claude/bayou-credentials.md (or a ~/.netrc entry for identity.dataspace.copernicus.eu)")


_token = {"value": None, "at": 0}


def cdse_token():
    if _token["value"] and time.time() - _token["at"] < 500:
        return _token["value"]
    kind, u, p = cdse_creds()
    if kind == "client":
        data = urllib.parse.urlencode({"client_id": u, "client_secret": p,
                                       "grant_type": "client_credentials"}).encode()
    else:
        data = urllib.parse.urlencode({"client_id": "cdse-public", "username": u, "password": p,
                                       "grant_type": "password"}).encode()
    req = urllib.request.Request(CDSE_TOKEN, data=data, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            tok = json.load(r)["access_token"]
    except urllib.error.HTTPError as e:
        raise SourceDown("CDSE token request failed: HTTP %s (check the login)" % e.code)
    _token.update(value=tok, at=time.time())
    return tok


def cds_ready():
    """cdsapi reads CDSAPI_URL/CDSAPI_KEY from the environment before ~/.cdsapirc, so a token kept
    in the bayou credentials file is handed over that way."""
    key = cred("CDSAPI_KEY", "ECMWF_CDS_API_KEY")
    if key:
        os.environ["CDSAPI_KEY"] = key
        os.environ.setdefault("CDSAPI_URL", cred("CDSAPI_URL", "ECMWF_CDS_URL") or "https://cds.climate.copernicus.eu/api")
        return True
    return os.path.exists(os.path.expanduser("~/.cdsapirc"))


ERA5_DATASETS = ("reanalysis-era5-single-levels", "reanalysis-era5-pressure-levels")


def _cds_key():
    key = cred("CDSAPI_KEY", "ECMWF_CDS_API_KEY")
    if not key and os.path.exists(os.path.expanduser("~/.cdsapirc")):
        m = re.search(r"^key:\s*(\S+)", open(os.path.expanduser("~/.cdsapirc")).read(), re.M)
        key = m.group(1) if m else None
    return key


def cds_licences():
    """(required, accepted) as {licence id: revision}. Required comes from each ERA5 dataset's
    public download form; accepted from the account profile. A request for a dataset whose
    licence is not accepted is refused with 403, after it has waited in the CDS queue."""
    base = cred("CDSAPI_URL", "ECMWF_CDS_URL") or "https://cds.climate.copernicus.eu/api"
    key = _cds_key()
    if not key:
        raise NoCreds("ECMWF CDS key missing (ECMWF_CDS_API_KEY in ~/.claude/bayou-credentials.md)")
    need = {}
    for ds in ERA5_DATASETS:
        col = json.loads(http_get(base + "/catalogue/v1/collections/" + ds))
        form = [ln["href"] for ln in col.get("links", []) if ln.get("rel") == "form"]
        if not form:
            raise SourceDown("CDS catalogue entry for %s has no form link (API changed?)" % ds)
        for w in json.loads(http_get(form[0])):
            if "icence" in w.get("type", ""):
                for lic in w.get("details", {}).get("licences", []):
                    need[lic["id"]] = max(need.get(lic["id"], 0), int(lic["revision"]))
    got = json.loads(http_get(base + "/profiles/v1/account/licences", headers={"PRIVATE-TOKEN": key}))
    return need, {x["id"]: int(x["revision"]) for x in got.get("licences", [])}


def cmd_licences(a):
    need, got = cds_licences()
    missing = {k: r for k, r in need.items() if got.get(k, -1) < r}
    for k, r in sorted(need.items()):
        print("ERA5 licence %s revision %d: %s" % (k, r, "accepted" if k not in missing else "NOT accepted"))
    if not missing:
        return 0
    if not a.accept:
        print("Accepting is the user's decision. After they say they accept the licence(s) above "
              "(text on the dataset's Download tab), rerun with --accept.")
        return 6
    base = cred("CDSAPI_URL", "ECMWF_CDS_URL") or "https://cds.climate.copernicus.eu/api"
    for k, r in missing.items():
        req = urllib.request.Request(base + "/profiles/v1/account/licences/" + k, method="PUT",
                                     data=json.dumps({"revision": r}).encode(),
                                     headers={"PRIVATE-TOKEN": _cds_key(), "User-Agent": UA,
                                              "Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=60).read()
        except urllib.error.HTTPError as e:
            raise SourceDown("accepting %s failed: HTTP %s" % (k, e.code))
        print("accepted %s revision %d" % (k, r))
    return 0


# ---------------------------------------------------------------- AUX_CTMANA (TM5 profiles)

def range_probe(url, expect_bytes):
    """Ask for the first KB and require a 206 with the full size in Content-Range, following
    redirects by hand so the bearer token reaches the final host. Returns the final URL. Without
    range support a subset read would download the whole 1.7 GB daily file."""
    tok = cdse_token()
    for _ in range(5):
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-1023",
                                                   "Authorization": "Bearer " + tok})

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kw):
                return None

        opener = urllib.request.build_opener(NoRedirect)
        try:
            r = opener.open(req, timeout=60)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                url = urllib.parse.urljoin(url, e.headers["Location"])
                continue
            raise SourceDown("AUX_CTMANA range probe: HTTP %s" % e.code)
        cr = r.headers.get("Content-Range", "")
        r.read(2048)
        r.close()
        m = re.search(r"/(\d+)$", cr)
        if r.status != 206 or not m:
            raise SourceDown("AUX_CTMANA host %s does not honour byte ranges (status %s); use CDSE S3 "
                             "keys instead" % (urllib.parse.urlparse(url).netloc, r.status))
        if expect_bytes and abs(int(m.group(1)) - int(expect_bytes)) > 1e6:
            raise SourceDown("AUX_CTMANA size mismatch: %s vs catalogue %s" % (m.group(1), expect_bytes))
        return url
    raise SourceDown("AUX_CTMANA range probe: too many redirects")


def _bracket(times, when):
    """Indices of the two AUX time steps around `when`, which is all linear interpolation uses."""
    import numpy as np
    k = int(np.searchsorted(times.values, np.datetime64(when), side="right"))
    return {max(k - 1, 0), min(k, len(times) - 1)}


def _cdse_ranges(fs, url, starts, length, fetched, tries=6):
    """Fetch equal-length byte runs, four at a time. CDSE allows a user only a few concurrent
    connections and answers 429 beyond that; throttled runs are retried with backoff."""
    import time
    blobs, todo = [None] * len(starts), list(range(len(starts)))
    for attempt in range(tries):
        res = fs.cat_ranges([url] * len(todo), [starts[i] for i in todo],
                            [starts[i] + length for i in todo], batch_size=4, on_error="return")
        failed = []
        for i, r in zip(todo, res):
            if isinstance(r, Exception):
                failed.append((i, r))
            else:
                blobs[i] = r
                fetched[0] += len(r)
        if not failed:
            return blobs
        if not all("429" in str(e) for _, e in failed):
            raise Transient("AUX_CTMANA ranged read failed: %r" % failed[0][1])
        todo = [i for i, _ in failed]
        time.sleep(2 ** attempt)
    raise SourceDown("CDSE kept answering 429 (too many requests) for AUX_CTMANA; try later")


def aux_subset(day, src, budget, when):
    """Write a small AUX_CTMANA file (box around the source, the time steps around the overpass)
    under the exact name ddeq's glob expects.

    The daily file is 1.7 GB of contiguous, uncompressed fields (48 half-hours x 34 levels x
    180 x 360 for no2, so2, ch2o and t). Loading a box through xarray reads every species at every
    half-hour, which is the whole file. Instead the byte offset of each field comes from h5py and
    only the box's latitude rows at the bracketing time steps are fetched: a few MB, known exactly
    before any of it is requested."""
    import h5py
    import numpy as np
    import pandas as pd
    import xarray as xr

    d = os.path.dirname(cpath("aux", src["tag"], "x"))
    when = pd.Timestamp(when)
    when = when.tz_convert(None) if when.tzinfo else when
    pat = re.compile(r"S5P_OPER_AUX_CTMANA_%sT000000_" % day.strftime("%Y%m%d"))
    have = sorted(n for n in os.listdir(d) if pat.match(n) and n.endswith(".nc"))
    old_times = []
    if have:
        with xr.open_dataset(os.path.join(d, have[-1])) as old:
            tt = pd.to_datetime(old.time.values)
        if tt.min() <= when <= tt.max():
            return d
        old_times = list(tt)  # a second overpass that day: rewrite with both time ranges

    q = ("Collection/Name eq 'SENTINEL-5P' and contains(Name,'AUX_CTMANA_%sT000000')"
         % day.strftime("%Y%m%d"))
    body = json.loads(http_get(CDSE_CATALOG + "?" + urllib.parse.urlencode({"$filter": q, "$top": 10})))
    prods = sorted(body.get("value", []), key=lambda p: p["Name"])
    if not prods:
        raise SourceDown("no AUX_CTMANA product for %s on CDSE" % day)
    prod = prods[-1]  # latest processing, as ddeq's glob takes the last sorted name
    budget.precheck(budget.used / 1e6 + MB_AUX, "AUX_CTMANA subset for %s" % day)
    url = range_probe(CDSE_DOWNLOAD % prod["Id"], prod["ContentLength"])
    hdr = {"Authorization": "Bearer " + cdse_token()}
    f = open_remote(url, headers=hdr, budget=budget, block_size=2 ** 18)
    fetched = [0]
    try:
        if not getattr(f, "size", None):
            raise SourceDown("AUX_CTMANA server gave no file size; refusing a read that could pull 1.7 GB")
        raw = xr.open_dataset(f, engine="h5netcdf", decode_cf=False, mask_and_scale=False,
                              decode_times=False)
        h = h5py.File(f, "r")
        times = pd.to_datetime(xr.decode_cf(raw[["time"]]).time.values)
        need = sorted(set().union(*(_bracket(times, w) for w in [when, *old_times])))
        lat, lon = raw["lat"].values, raw["lon"].values
        slon = src["lon"] % 360 if lon.max() > 180 else src["lon"]
        li = np.where(np.abs(lat - src["lat"]) <= 3)[0]
        lo = np.where(np.abs(lon - slon) <= 3)[0]
        if not len(li) or not len(lo) or np.any(np.diff(li) != 1) or np.any(np.diff(lo) != 1):
            raise SourceDown("AUX_CTMANA box is empty or wraps the grid edge (grid convention changed?)")
        nlat, nlon, lat0 = len(lat), len(lon), int(li[0])

        plan, small = [], {}
        for name, v in raw.variables.items():
            if v.dims[-2:] == ("lat", "lon"):
                ds5 = h[name]
                off = ds5.id.get_offset()
                if ds5.chunks is not None or ds5.compression is not None or off is None:
                    raise SourceDown("AUX_CTMANA %s is chunked or compressed now; the ranged reader "
                                     "assumes contiguous fields and will not guess" % name)
                lead = v.dims[:-2]
                tsel = need if lead[:1] == ("time",) else [None]
                mid = int(np.prod(v.shape[1:-2] if tsel[0] is not None else v.shape[:-2]))
                row = nlon * ds5.dtype.itemsize
                starts = []
                for ti in tsel:
                    for m in range(mid):
                        k = (ti * mid + m) if ti is not None else m
                        starts.append(off + (k * nlat + lat0) * row)
                plan.append((name, v, ds5.dtype, tsel, starts, len(li) * row))
            else:
                if h[name].id.get_storage_size() > 5e6:
                    raise SourceDown("AUX_CTMANA %s is unexpectedly large; refusing to read it" % name)
                small[name] = v
        nbytes = sum(len(p[4]) * p[5] for p in plan)
        budget.precheck((budget.used + f.cache.total_requested_bytes + nbytes) / 1e6,
                        "AUX_CTMANA box for %s" % day)

        out = {}
        for name, v, dtype, tsel, starts, length in plan:
            blobs = _cdse_ranges(f.fs, url, starts, length, fetched)
            arr = np.frombuffer(b"".join(blobs), dtype=dtype)
            shape = ((len(tsel),) if tsel[0] is not None else ()) + v.shape[1 if tsel[0] is not None else 0:-2]
            arr = arr.reshape(shape + (len(li), nlon))[..., lo]
            out[name] = xr.Variable(v.dims, arr, attrs=v.attrs)
        for name, v in small.items():
            v = v.load()
            if "time" in v.dims:
                v = v.isel(time=need)
            if "lat" in v.dims:
                v = v.isel(lat=li)
            if "lon" in v.dims:
                v = v.isel(lon=lo)
            out[name] = xr.Variable(v.dims, v.values, attrs=v.attrs)
        sub = xr.Dataset({k: x for k, x in out.items() if k not in raw.coords},
                         coords={k: x for k, x in out.items() if k in raw.coords}, attrs=raw.attrs)
        tmp = os.path.join(d, prod["Name"] + ".part")
        sub.to_netcdf(tmp, engine="h5netcdf")
        for n in have:
            os.remove(os.path.join(d, n))
        os.replace(tmp, os.path.join(d, prod["Name"]))
        raw.close()
    finally:
        total = f.cache.total_requested_bytes + fetched[0]
        f.close()
        budget.add(total, "AUX_CTMANA %s" % day)
        log("  AUX_CTMANA %s: %.1f MB read" % (day, total / 1e6))
    return d


# ---------------------------------------------------------------- ERA5 (CDS)

def era5_files(day, src, domain, budget=None):
    import ddeq.era5dl
    import pandas as pd
    if not cds_ready():
        raise NoCreds("ECMWF CDS key missing: create ~/.cdsapirc (url and key) after accepting the "
                      "ERA5 single- and pressure-level licences on cds.climate.copernicus.eu")
    d = os.path.dirname(cpath("era5", src["tag"], "x"))
    t = pd.Timestamp(day)
    area = {"north": domain.stoplat + 0.5, "south": domain.startlat - 0.5,
            "west": domain.startlon - 0.5, "east": domain.stoplon + 0.5}
    before = {n for n in os.listdir(d)}
    failed = True
    try:
        sng = ddeq.era5dl.download_single_lvl(time=t, area=area, data_path=d, prefix=src["tag"],
                                              timesteps=24)
        lvl = ddeq.era5dl.download_pressure_lvl(time=t, area=area, data_path=d, prefix=src["tag"],
                                                timesteps=24)
        failed = False
    except Exception as e:  # noqa: BLE001 - cdsapi raises requests errors with the reason in text
        if "licence" in str(e).lower():
            raise NoCreds("ERA5 licence not accepted on this CDS account; run `licences`")
        raise
    finally:
        # Count whatever arrived. After a failure, remove the new files too: ddeq skips the
        # download when the file exists, so an empty or partial file would be read as cached.
        for n in sorted(set(os.listdir(d)) - before):
            p = os.path.join(d, n)
            if budget is not None:
                budget.add(os.path.getsize(p), "ERA5 %s" % n)
            if failed:
                os.remove(p)
    return sng, lvl


# ---------------------------------------------------------------- one overpass

def make_source(src):
    import xarray as xr
    return xr.Dataset({
        "source": xr.DataArray([src["tag"]], dims="source"),
        "label": xr.DataArray([src["name"]], dims="source"),
        "lon": xr.DataArray([src["lon"]], dims="source"),
        "lat": xr.DataArray([src["lat"]], dims="source"),
        "diameter": xr.DataArray([1000.0], dims="source"),
        "NOx_emissions": xr.DataArray([src.get("prior_kg_s", 0.3)], dims="source"),
    })


def run_overpass(l2_path, day, src, budget, seed):
    """The supplement's example notebook, step for step, plus the paper's automatic filters."""
    import numpy as np
    import pandas as pd
    import scipy.stats
    import xarray as xr
    import ddeq
    import ddeq.amf

    _prep_ddeq()
    row = {"file": os.path.basename(l2_path)}
    SOURCE = make_source(src)
    NAME = src["tag"]
    DOMAIN = ddeq.misc.Domain.around_source(SOURCE)
    CRS = ddeq.misc.get_opt_crs(DOMAIN)

    data = ddeq.sats.read_S5P(l2_path, gas="NO2", qa_value=QA_MIN)
    t = pd.Timestamp(data.attrs["time"])
    row["time"] = t.isoformat()
    sng, lvl = era5_files(day, src, DOMAIN, budget)
    winds = ddeq.era5.read(sng, lvl, method="gnfra", times=t, extent=DOMAIN.extent, sources=SOURCE)
    data = ddeq.dplume.detect_from_wind(data, SOURCE, winds, dmax=DMAX, crs=CRS)
    if "x_nodes" not in data:
        row["reason"] = "plume centre line not found"
        return row
    data = ddeq.curves.compute_natural_coords(data)
    data = ddeq.curves.compute_plume_areas(data, plume_width=PLUME_WIDTH)
    ddeq.emissions.convert_units(data, "NO2", "NO2")

    common = dict(xmin=1e3, f_model=1.32, decay_time=4.0 * 60 ** 2, crs=CRS, background="linear")
    emissions = ddeq.csf.estimate_emissions(data, winds, SOURCE, "NO2", variable="NO2_mass", **common)

    aux_dir = _retry(lambda: aux_subset(day, src, budget, t), "reading AUX_CTMANA %s" % day)
    ddeq.amf.read_aux_on_swath = functools.partial(_orig_read_aux, path=aux_dir)
    try:
        data = ddeq.amf.correct_amf_from_csf_method(data, emissions, source_name=NAME)
    except Exception as e:  # noqa: BLE001 - ddeq raises bare errors on degenerate fits
        # Also catches library breakage (an xarray release once broke this step), so the row is
        # tagged and `validate` treats it as incomplete until the cause is read.
        row["reason"] = "AMF correction failed: %s: %s" % (type(e).__name__, e)
        row["error"] = True
        return row
    emissions = ddeq.csf.estimate_emissions(data, winds, SOURCE, "NO2", variable="NO2_amf_mass", **common)

    emissions = xr.concat([emissions.copy()], dim="time")
    rng = np.random.default_rng(seed)
    N, S = emissions.time.size, 10000
    q = float(np.squeeze(emissions.NO2_line_density.values))
    q_std = float(np.squeeze(emissions.NO2_line_density_precision.values))
    u = emissions.wind_speed.values.flatten()
    row.update(wind_speed=float(u[0]), line_density=q, line_density_std=q_std,
               shift_m=float(np.squeeze(emissions.NO2_shift)),
               width_m=float(np.squeeze(emissions.NO2_standard_width)))
    if not np.isfinite(q) or not np.isfinite(u[0]):
        row["reason"] = "fit did not converge"
        return row

    q_sample = q + q_std * rng.standard_normal(S)
    u_std = 1.0
    mu = np.log(u ** 2 / np.sqrt(u ** 2 + u_std ** 2))
    sigma = np.sqrt(np.log(1 + u_std ** 2 / u ** 2))
    u_sample = np.exp(mu + sigma * rng.standard_normal((S, N)))
    along = np.linspace(1, 30, 200) * 1e3
    model = ddeq.functions.NO2toNOxConversion(name="Janschwalde")
    f_local, f_local_std = model(along[None, :] / u[:, None])
    f_sample, _ = model(along[None, :, None] / u_sample[:, None, :])
    f_sample = f_sample.mean(1) + f_local_std.mean(1)[None, :] * rng.standard_normal((S, N))
    # Lifetime: 2.5 h median; the supplement code uses sd 0.8 h (the paper's text says 0.6 h).
    tau, tau_std = 2.5 * 3600, 0.8 * 3600
    mu = np.log(tau ** 2 / np.sqrt(tau ** 2 + tau_std ** 2))
    sigma = np.sqrt(np.log(1 + tau_std ** 2 / tau ** 2))
    tau_sample = np.exp(mu + sigma * rng.standard_normal((S, N)))
    D = np.exp(-along[None, :, None] / (tau_sample[:, None, :] * u_sample[:, None, :])).mean(1)
    Q = (f_sample / D)[:, 0] * q_sample * u_sample[:, 0]
    lo, mid, hi = scipy.stats.scoreatpercentile(Q, [16, 50, 84])
    row.update(Q_p16=float(lo), Q_p50=float(mid), Q_p84=float(hi), units="kg NO2 s-1")

    if row["shift_m"] > SHIFT_MAX or row["width_m"] > SHIFT_MAX:
        row["reason"] = "Gaussian shift or width over 10 km"
    elif row["wind_speed"] < WIND_MIN:
        row["reason"] = "wind under 2 m/s"
    else:
        row["valid"] = True
        wd = winds.get("direction")
        if wd is not None:
            row["wind_from_deg"] = float(np.squeeze(wd.values))
    return row


_orig_read_aux = None


def _prep_ddeq():
    global _orig_read_aux
    import ddeq.amf
    if _orig_read_aux is None:
        _orig_read_aux = ddeq.amf.read_aux_on_swath


# ---------------------------------------------------------------- commands

def parse_day(s):
    return dt.date.fromisoformat(s)


def days(start, end, every):
    d = start
    while d <= end:
        yield d
        d += dt.timedelta(days=every)


def source_from_args(a):
    tag = re.sub(r"[^A-Za-z0-9]+", "_", a.name).strip("_")
    return {"name": a.name, "tag": tag, "lat": a.lat, "lon": a.lon}


def cmd_health(a):
    ok = True
    try:
        list_orbits(dt.date(2021, 7, 1), "RPRO")
        print("TROPOMI on AWS (s3://meeo-s5p): ok")
    except SourceDown as e:
        ok = False
        print("TROPOMI on AWS: DOWN (%s)" % e)
    print("ECMWF CDS key: %s" % ("present" if cds_ready() else
                                 "MISSING (ECMWF_CDS_API_KEY in ~/.claude/bayou-credentials.md)"))
    try:
        need, got = cds_licences()
        miss = sorted(k for k, r in need.items() if got.get(k, -1) < r)
        print("ERA5 licences: %s" % ("accepted (%s)" % ", ".join(sorted(need)) if not miss else
                                     "NOT accepted: %s (see `licences`)" % ", ".join(miss)))
        ok = ok and not miss
    except (NoCreds, SourceDown) as e:
        print("ERA5 licences: not checked (%s)" % e)
    try:
        print("Copernicus Data Space credentials: present (%s)" % cdse_creds()[0])
        try:
            cdse_token()
            print("Copernicus Data Space token: ok")
        except SourceDown as e:
            ok = False
            print("Copernicus Data Space token: FAILED (%s)" % e)
    except NoCreds:
        print("Copernicus Data Space credentials: MISSING (CDSE_CLIENT_ID/SECRET)")
    print("CAMPD key: %s" % ("present" if cred("CAMPD_KEY", "CAMPD_API_KEY") else
                             "MISSING (CAMPD_API_KEY; DEMO_KEY is rate-limited)"))
    try:
        import ddeq
        print("ddeq: %s" % getattr(ddeq, "__version__", "imported"))
    except ImportError:
        ok = False
        print("ddeq: not importable (run through uv as SKILL.md shows)")
    print("validated: %s" % VALIDATED)
    return 0 if ok else 5


def screen_days(src, start, end, every, budget, processor=None):
    out = []
    for d in days(start, end, every):
        proc = processor_for(d, processor)
        for o in candidate_orbits(d, src["lon"], proc):
            path, info = _retry(lambda: subset_orbit(o, src, budget, screen_only=True),
                                "screening orbit %d" % o["orbit"])
            info["date"] = d.isoformat()
            out.append(info)
            if info.get("usable"):
                break
    return out


def cmd_find(a):
    src = {"name": "point", "tag": "pt_%.3f_%.3f" % (a.lat, a.lon), "lat": a.lat, "lon": a.lon}
    budget = Budget(a.max_mb)
    n_days = (a.end - a.start).days // a.every + 1
    budget.precheck(n_days * MB_SCREEN * 1.3, "screening %d days" % n_days)
    rows = screen_days(src, a.start, a.end, a.every, budget, a.processor)
    if a.json:
        print(json.dumps({"rows": rows, "mb_read": round(budget.used / 1e6, 1)}, indent=1))
    else:
        for r in rows:
            print("%s orbit %s %s %s" % (r["date"], r.get("orbit"), "USABLE" if r.get("usable") else "-",
                                         r.get("reason", "%d valid px" % r.get("valid_30km", 0))))
        print("read %.1f MB" % (budget.used / 1e6))
    return 0


def orbit_for_time(t, lon, processor=None):
    proc = processor_for(t.date(), processor)
    for o in list_orbits(t.date(), proc):
        if ts(o["start"]) <= t.replace(tzinfo=None) <= ts(o["end"]):
            return o
    return None


def estimate(src, overpasses, budget, seed=1, min_valid=None):
    """overpasses: list of (date, orbit dict). min_valid=0 skips the cloud screen, for overpasses
    the paper already judged valid (test A measures the pipeline, not an extra filter)."""
    _prep_ddeq()
    rows = []
    for i, (d, o) in enumerate(overpasses):
        log("[%d/%d] %s orbit %d" % (i + 1, len(overpasses), d, o["orbit"]))
        path, info = _retry(lambda: subset_orbit(o, src, budget, min_valid=min_valid),
                            "reading orbit %d" % o["orbit"])
        row = {"date": d.isoformat(), "orbit": o["orbit"], "version": o["version"], "screen": info}
        if path is None:
            row["reason"] = info.get("reason", "unusable")
        else:
            try:
                row.update(run_overpass(path, d, src, budget, seed + i))
            except (NoCreds, Gate, SourceDown):
                raise
            except Exception as e:  # noqa: BLE001 - one bad overpass must not end a season
                # Tagged, not scored: a network, TLS or library failure says nothing about the
                # method, and `validate` refuses to give a verdict while any row carries one.
                row["reason"] = "error: %s: %s" % (type(e).__name__, e)
                row["error"] = True
        rows.append(row)
    return rows


def summarize(rows):
    import numpy as np
    v = [r for r in rows if r.get("valid")]
    out = {"overpasses_tried": len(rows), "valid": len(v)}
    if not v:
        return out
    by_month = {}
    for r in v:
        by_month.setdefault(r["date"][:7], []).append(r["Q_p50"])
    monthly = {m: float(np.mean(x)) for m, x in sorted(by_month.items())}
    out["monthly_mean_kg_s"] = monthly
    out["median_overpass_kg_s"] = float(np.median([r["Q_p50"] for r in v]))
    out["kt_per_year_equiv"] = out["median_overpass_kg_s"] * 3.15576e7 / 1e6
    if len(monthly) >= 6:
        out["annual_median_of_monthly_kg_s"] = float(np.median(list(monthly.values())))
    out["versions"] = sorted({r["version"] for r in v})
    flags = []
    if len(v) < 10:
        flags.append("few-overpasses")
    if out["kt_per_year_equiv"] < SIZE_FLOOR_KT:
        flags.append("below-size-floor")
    if len(out["versions"]) > 1:
        flags.append("mixed-processor-versions")
    out["flags"] = flags
    return out


def banner():
    if not VALIDATED:
        print("UNVALIDATED: estimates reproduce the published ones (test A), but the comparison with "
              "stack monitors failed (tests B and B2, 2026-12-02; see SKILL.md). Nothing below is a finding.",
              file=sys.stderr)


def cmd_estimate(a):
    src = source_from_args(a)
    budget = Budget(a.max_mb)
    if a.times:
        ops = []
        for s in a.times.split(","):
            t = dt.datetime.fromisoformat(s.replace("Z", ""))
            o = orbit_for_time(t, src["lon"], a.processor)
            if o:
                ops.append((t.date(), o))
        budget.precheck(len(ops) * (MB_FULL + MB_AUX), "%d overpasses" % len(ops))
    else:
        n_days = (a.end - a.start).days // a.every + 1
        budget.precheck(n_days * MB_SCREEN * 1.3, "screening %d days" % n_days)
        scr = screen_days(src, a.start, a.end, a.every, budget, a.processor)
        ops = []
        for r in scr:
            if r.get("usable"):
                d = parse_day(r["date"])
                o = next(x for x in list_orbits(d, processor_for(d, a.processor)) if x["orbit"] == r["orbit"])
                ops.append((d, o))
        log("%d usable overpasses of %d days screened" % (len(ops), n_days))
    rows = estimate(src, ops, budget)
    res = {"source": src, "rows": rows, "summary": summarize(rows), "validated": VALIDATED,
           "mb_read": round(budget.used / 1e6, 1), "method": "ddeq 1.1 CSF, Kuhlmann et al. 2026 settings"}
    banner()
    text = json.dumps(res, indent=1, default=str)
    if a.out:
        open(a.out, "w").write(text)
        log("wrote %s" % a.out)
    print(text if a.json or not a.out else json.dumps(res["summary"], indent=1))
    return 0


# ---------------------------------------------------------------- reported side

def campd_get(path, params):
    key = cred("CAMPD_KEY", "CAMPD_API_KEY") or "DEMO_KEY"
    rows, page = [], 1
    while True:
        q = dict(params, page=page, perPage=500, api_key=key)
        body = json.loads(http_get(CAMPD + path + "?" + urllib.parse.urlencode(q), timeout=180))
        batch = body["items"] if isinstance(body, dict) else body
        rows += batch
        if len(batch) < 500:
            return rows
        page += 1


def campd_facilities(year, states):
    out = {}
    for st in states:
        p = cpath("campd", "attr_%d_%s.json" % (year, st))
        if os.path.exists(p):
            rows = json.load(open(p))
        else:
            rows = campd_get("/facilities-mgmt/facilities/attributes", {"year": year, "stateCode": st})
            json.dump(rows, open(p, "w"))
        for r in rows:
            if r.get("latitude") is None:
                continue
            f = out.setdefault(r["facilityId"], {"orispl": r["facilityId"], "name": r["facilityName"],
                                                 "state": r["stateCode"], "lat": r["latitude"],
                                                 "lon": r["longitude"], "units": []})
            f["units"].append(r["unitId"])
    return out


def campd_annual_nox(year, states):
    out = {}
    for st in states:
        p = cpath("campd", "annual_%d_%s.json" % (year, st))
        if os.path.exists(p):
            rows = json.load(open(p))
        else:
            rows = campd_get("/emissions-mgmt/emissions/apportioned/annual/by-facility",
                             {"year": year, "stateCode": st})
            json.dump(rows, open(p, "w"))
        for r in rows:
            out[r["facilityId"]] = (r.get("noxMass") or 0.0) * KG_PER_SHORT_TON / 1e6  # kt
    return out


def campd_hour_kg_s(orispl, t_utc, state):
    off = STD_OFFSET.get(state)
    lst = t_utc + dt.timedelta(hours=off if off is not None else -6)
    d = lst.date().isoformat()
    p = cpath("campd", "hourly_%s_%s.json" % (orispl, d))
    if os.path.exists(p):
        rows = json.load(open(p))
    else:
        rows = campd_get("/emissions-mgmt/emissions/apportioned/hourly",
                         {"facilityId": orispl, "beginDate": d, "endDate": d})
        json.dump(rows, open(p, "w"))
    lbs = sum((r.get("noxMass") or 0.0) for r in rows if int(r["hour"]) == lst.hour)
    return lbs * KG_PER_LB / 3600.0, len(rows)


def km_between(a_lat, a_lon, b_lat, b_lon):
    return math.hypot((a_lat - b_lat) * 111.2, (a_lon - b_lon) * 111.2 * math.cos(math.radians(a_lat)))


def bearing_deg(a_lat, a_lon, b_lat, b_lon):
    x = (b_lon - a_lon) * math.cos(math.radians(a_lat))
    return (math.degrees(math.atan2(x, b_lat - a_lat)) + 360) % 360


def compare(res, year=None, states=None, eric=False):
    import numpy as np
    src = res["source"]
    rows = [r for r in res["rows"] if r.get("valid")]
    if not rows:
        return {"error": "no valid overpasses"}
    year = year or int(rows[0]["date"][:4])
    states = states or src.get("states") or ["LA", "TX", "MS", "AR"]
    facs = campd_facilities(year, states)
    annual = campd_annual_nox(year, states)
    inside, ring = [], []
    for f in facs.values():
        k = km_between(src["lat"], src["lon"], f["lat"], f["lon"])
        f = dict(f, km=round(k, 1), nox_kt=round(annual.get(f["orispl"], 0.0), 3),
                 bearing=round(bearing_deg(src["lat"], src["lon"], f["lat"], f["lon"])))
        if k <= 30:
            inside.append(f)
        elif k <= 60 and f["nox_kt"] >= 0.5:
            ring.append(f)
    per = []
    for r in rows:
        t = dt.datetime.fromisoformat(r["time"]).replace(tzinfo=None)
        rep = 0.0
        for f in inside:
            kg, n = campd_hour_kg_s(f["orispl"], t, f["state"])
            rep += kg
        flags = []
        wd = r.get("wind_from_deg")
        for f in ring:
            # The plume runs downwind (wind_from + 180). A ring source within 45 degrees of that
            # direction can add NO2 inside the 30 km plume area.
            if wd is not None and abs(((f["bearing"] - (wd + 180)) + 180) % 360 - 180) <= 45:
                flags.append("neighbour-downwind:%s" % f["name"])
        if wd is None and ring:
            flags.append("neighbour-ring-unchecked")
        per.append({"time": r["time"], "satellite_kg_s": r["Q_p50"], "sat_p16": r["Q_p16"],
                    "sat_p84": r["Q_p84"], "cems_kg_s": rep,
                    "ratio": (r["Q_p50"] / rep) if rep > 0 else None, "flags": flags})
    ratios = np.array([p["ratio"] for p in per if p["ratio"]])
    out = {"source": src, "campd_within_30km": inside, "campd_30_60km_over_0.5kt": ring,
           "overpasses": per, "n_with_cems": int(ratios.size)}
    if ratios.size:
        rng = np.random.default_rng(0)
        boot = [np.median(rng.choice(ratios, ratios.size)) for _ in range(2000)]
        out["median_ratio"] = float(np.median(ratios))
        out["median_ratio_p16_p84"] = [float(np.percentile(boot, 16)), float(np.percentile(boot, 84))]
        out["cems_annual_within_30km_kt"] = round(sum(f["nox_kt"] for f in inside), 3)
    if eric:
        out["eric"] = eric_context(src, year)
    return out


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


def eric_context(src, year):
    """LDEQ ERIC annual NOx within 30 km: catches non-CEMS sources (refineries, chemical plants)."""
    import subprocess
    root = bayou_root()
    if not root:
        return {"error": "bayou not found; set BAYOU_ROOT"}
    cmd = ["uv", "run", "-q", "--no-project", "--with", "openpyxl", "--with", "xlrd", "python", "-I",
           os.path.join(root, "skills", "ldeq-eric-emissions", "eric.py"), "radius",
           "%.5f" % src["lat"], "%.5f" % src["lon"], "--radius-m", "30000", "--pollutant", "Nitrogen Oxides",
           "--year", str(year), "--json"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        return {"error": "eric.py exit %d: %s" % (p.returncode, p.stderr.strip()[-300:])}
    try:
        rep = json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"error": "eric.py output not JSON"}
    tons = sum(f.get("total") or 0 for f in rep.get("facilities", []))
    rep["total_short_tons"] = round(tons, 1)
    rep["total_kt_no2"] = round(tons * KG_PER_SHORT_TON / 1e6, 3)
    rep["mean_kg_s"] = round(tons * KG_PER_SHORT_TON / 3.15576e7, 4)
    return rep


def cmd_compare(a):
    res = json.load(open(a.estimates))
    out = compare(res, states=a.states.split(",") if a.states else None, eric=a.eric)
    banner()
    print(json.dumps(out, indent=1, default=str))
    return 0 if "error" not in out else 3


# ---------------------------------------------------------------- validation

PAPER_PLANTS = {
    "Labadie": {"lat": 38.562, "lon": -90.838, "states": ["MO", "IL"]},
    "Martin_Lake": {"lat": 32.261, "lon": -94.571, "states": ["TX", "LA"]},
}


def supplement_dir(budget):
    d = os.path.dirname(cpath("supplement", "x"))
    z = os.path.join(d, "supplement.zip")
    if not os.path.exists(z):
        body = http_get(SUPPLEMENT, timeout=300)
        budget.add(len(body), "supplement")
        open(z + ".part", "wb").write(body)
        os.replace(z + ".part", z)
    x = os.path.join(d, "x")
    if not os.path.isdir(x):
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                if m.endswith(".nc") and "/data/" in m:
                    zf.extract(m, x)
    return os.path.join(x, "supplement", "data")


def paper_overpasses(data_dir, plant, k=15):
    import numpy as np
    import xarray as xr
    ds = xr.open_dataset(os.path.join(data_dir, "Top-down_%s.nc" % plant))
    models = [str(m) for m in ds.model.values]
    loc = ds.isel(model=models.index("local"))
    pct = list(int(p) for p in ds.percentile.values)
    p16, p50, p84 = (loc.overpass.isel(percentile=pct.index(p)).values for p in (16, 50, 84))
    times = ds.overpass_time.values
    ok = np.where(np.isfinite(p50))[0]
    pick = ok[np.round(np.linspace(0, ok.size - 1, min(k, ok.size))).astype(int)]
    return [{"time": str(np.datetime_as_string(times[i], unit="s")), "p16": float(p16[i]),
             "p50": float(p50[i]), "p84": float(p84[i])} for i in pick], int(ok.size)


NEI_ZIP = "https://gaftp.epa.gov/air/nei/2020/data_summaries/Facility%20Level%20by%20Pollutant.zip"
UA_ZIP = ("https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/"
          "2020_Gaz_ua_national.zip")
# US plants in the paper's Table 1, which an out-of-sample test may not use.
PAPER_US = ["labadie", "new madrid", "hunter", "miami fort", "alcoa", "james h miller", "intermountain",
            "colstrip", "milton r young", "martin lake", "thomas hill", "gavin"]


def _cached_download(url, name, budget, est_mb):
    p = cpath("nei", name)
    if not os.path.exists(p):
        budget.precheck(budget.used / 1e6 + est_mb, name)
        body = http_get(url, timeout=600)
        budget.add(len(body), name)
        open(p + ".part", "wb").write(body)
        os.replace(p + ".part", p)
    return p


def nei_nox(budget):
    """NEI 2020 NOx by facility: [name, lat, lon, kt], every point source and airport."""
    import csv
    import io
    js = cpath("nei", "nox2020.json")
    if os.path.exists(js):
        return json.load(open(js))
    z = zipfile.ZipFile(_cached_download(NEI_ZIP, "nei2020_facility.zip", budget, 27))
    member = next(n for n in z.namelist() if n.endswith(".csv"))
    fac = {}
    for r in csv.DictReader(io.TextIOWrapper(z.open(member), encoding="utf-8", errors="replace")):
        if r["pollutant desc"] != "Nitrogen Oxides" or not r["site latitude"]:
            continue
        tons = float(r["total emissions"]) * {"TON": 1.0, "LB": 1 / 2000.0}[r["emissions uom"]]
        f = fac.setdefault(r["eis facility id"],
                           [r["site name"], float(r["site latitude"]), float(r["site longitude"]), 0.0])
        f[3] += tons * KG_PER_SHORT_TON / 1e6
    out = list(fac.values())
    json.dump(out, open(js, "w"))
    return out


def urban_areas(budget):
    """Census 2020 urban areas of 100 km2 or more: [name, lat, lon, km2]."""
    z = zipfile.ZipFile(_cached_download(UA_ZIP, "ua2020.zip", budget, 1))
    rows = [[c.strip() for c in ln.split("\t")]
            for ln in z.read(z.namelist()[0]).decode("utf-8").splitlines() if ln.strip()]
    head, out = rows[0], []
    for c in rows[1:]:
        d = dict(zip(head, c))
        if float(d["ALAND"]) >= 100e6:
            out.append([d["NAME"], float(d["INTPTLAT"]), float(d["INTPTLONG"]), float(d["ALAND"]) / 1e6])
    return out


def pick_isolated(budget, states):
    """Test (B2)'s plant rule, as declared in SKILL.md."""
    nei, ua = nei_nox(budget), urban_areas(budget)
    facs, annual = campd_facilities(2021, states), campd_annual_nox(2021, states)
    for f in sorted(facs.values(), key=lambda f: -annual.get(f["orispl"], 0)):
        kt = annual.get(f["orispl"], 0)
        if kt < SIZE_FLOOR_KT:
            return None
        if f["state"] not in states or any(n in f["name"].lower() for n in PAPER_US):
            continue
        others = sum(x[3] for x in nei if 2 < km_between(f["lat"], f["lon"], x[1], x[2]) <= 30)
        near = [u[0] for u in ua if km_between(f["lat"], f["lon"], u[1], u[2]) <= 50]
        log("  %s (%s) %.2f kt; other NEI NOx within 30 km %.2f kt (%.0f%%); large urban areas within "
            "50 km: %s" % (f["name"], f["state"], kt, others, 100 * others / kt, "; ".join(near) or "none"))
        if others <= 0.10 * kt and not near:
            return f
    return None


def cmd_validate(a):
    budget = Budget(a.max_mb, ledger=LEDGER)
    if a.which == "reproduce":
        data_dir = supplement_dir(budget)
        report, all_pass = {}, True
        for plant, info in PAPER_PLANTS.items():
            sel, n = paper_overpasses(data_dir, plant)
            src = {"name": plant.replace("_", " "), "tag": plant, "lat": info["lat"], "lon": info["lon"]}
            ops = []
            for s in sel:
                t = dt.datetime.fromisoformat(s["time"])
                o = orbit_for_time(t, src["lon"], "RPRO")
                ops.append((t.date(), o))
            missing = [s["time"] for s, (d, o) in zip(sel, ops) if o is None]
            pairs = [(s, op) for s, op in zip(sel, ops) if op[1] is not None]
            budget.precheck(budget.used / 1e6 + len(pairs) * (MB_SCREEN + MB_FULL + MB_AUX),
                            "%s: %d overpasses" % (plant, len(pairs)))
            rows = estimate(src, [op for _, op in pairs], budget, min_valid=0)
            got, inside, ratios = 0, 0, []
            detail = []
            for (s, _), r in zip(pairs, rows):
                d = {"paper_time": s["time"], "paper_p50": s["p50"], "paper_p16": s["p16"],
                     "paper_p84": s["p84"], "skill_p50": r.get("Q_p50"), "valid": bool(r.get("valid")),
                     "reason": r.get("reason"), "error": bool(r.get("error"))}
                if r.get("valid"):
                    got += 1
                    ratios.append(r["Q_p50"] / s["p50"])
                    inside += int(s["p16"] <= r["Q_p50"] <= s["p84"])
                detail.append(d)
            import numpy as np
            med = float(np.median(ratios)) if ratios else None
            c1 = got >= 12
            c2 = med is not None and 0.85 <= med <= 1.15
            c3 = got > 0 and inside / got >= 0.70
            ok = c1 and c2 and c3
            all_pass &= ok
            report[plant] = {"paper_valid_overpasses": n, "selected": len(sel), "orbit_missing": missing,
                             "estimates": got, "median_ratio": med, "inside_p16_p84": inside,
                             "c1_at_least_12": c1, "c2_median_ratio_0.85_1.15": c2,
                             "c3_70pct_inside": c3, "PASS": ok, "detail": detail}
        errs = [d for v in report.values() if isinstance(v, dict) for d in v.get("detail", []) if d.get("error")]
        report["RESULT"] = "INCOMPLETE" if errs else ("PASS" if all_pass else "FAIL")
        report["mb_read"] = round(budget.used / 1e6, 1)
        report["date"] = dt.date.today().isoformat()
        p = cpath("validation", "reproduce_%s.json" % report["date"])
        json.dump(report, open(p, "w"), indent=1, default=str)
        print(json.dumps(report, indent=1, default=str))
        log("saved %s" % p)
        if errs:
            log("INCOMPLETE: %d overpass(es) hit an error (see detail); no verdict. Read each cause, "
                "fix infrastructure or library failures and rerun (caches make it cheap)." % len(errs))
            return 5
        return 0 if all_pass else 1

    # validate cems and isolated: plants chosen by the rules written in SKILL.md before each run.
    year = 2021
    states = ["LA", "TX", "MS", "AR"]
    facs = campd_facilities(year, states)
    annual = campd_annual_nox(year, states)
    pick = None
    if a.which == "isolated":
        pick = pick_isolated(budget, states)
    else:
        def isolated(f):
            for g in facs.values():
                if g["orispl"] != f["orispl"] and annual.get(g["orispl"], 0) > 0.5 and \
                        km_between(f["lat"], f["lon"], g["lat"], g["lon"]) <= 30:
                    return False
            return True

        table1_tx = {"Martin Lake"}
        for st in ("LA", "TX"):
            cands = sorted((f for f in facs.values() if f["state"] == st and isolated(f)
                            and not any(n.lower() in f["name"].lower() for n in table1_tx)),
                           key=lambda f: -annual.get(f["orispl"], 0))
            if cands and (st == "TX" or annual.get(cands[0]["orispl"], 0) >= SIZE_FLOOR_KT):
                pick = cands[0]
                break
    if pick is None:
        die("no facility meets the selection rule", 3)
    log("selected %s (ORISPL %s, %s), 2021 NOx %.2f kt" % (pick["name"], pick["orispl"], pick["state"],
                                                          annual.get(pick["orispl"], 0)))
    src = {"name": pick["name"], "tag": "orispl_%s" % pick["orispl"], "lat": pick["lat"],
           "lon": pick["lon"], "states": NEIGHBOR_STATES.get(pick["state"], [pick["state"]])}
    rows = []
    d = dt.date(2021, 1, 2)
    while d <= dt.date(2021, 12, 31) and sum(1 for r in rows if r.get("valid")) < 15:
        for o in candidate_orbits(d, src["lon"], "RPRO"):
            got = estimate(src, [(d, o)], budget)
            rows += got
            if got[0].get("screen", {}).get("usable"):
                break
        d += dt.timedelta(days=3)
    res = {"source": src, "rows": rows}
    cmp_ = compare(res, year=year, states=src["states"])
    n = cmp_.get("n_with_cems", 0)
    med = cmp_.get("median_ratio")
    ci = cmp_.get("median_ratio_p16_p84", [None, None])
    c1 = n >= 10
    c2 = med is not None and 0.70 <= med <= 1.50 and ci[0] <= 1.0 <= ci[1]
    errs = [r for r in rows if r.get("error")]
    report = {"plant": pick, "annual_nox_kt": annual.get(pick["orispl"]), "compare": cmp_,
              "c1_at_least_10": c1, "c2_ratio_and_interval": c2,
              "RESULT": "INCOMPLETE" if errs else ("PASS" if c1 and c2 else "FAIL"),
              "mb_read": round(budget.used / 1e6, 1), "date": dt.date.today().isoformat(), "rows": rows}
    p = cpath("validation", "%s_%s.json" % (a.which, report["date"]))
    json.dump(report, open(p, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1, default=str))
    log("saved %s" % p)
    if errs:
        log("INCOMPLETE: %d overpass(es) hit an error; no verdict." % len(errs))
        return 5
    return 0 if c1 and c2 else 1


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--max-mb", type=float, default=50.0)
        p.add_argument("--json", action="store_true")
        p.add_argument("--processor", choices=["RPRO", "OFFL"])

    sub.add_parser("health")
    p = sub.add_parser("licences")
    p.add_argument("--accept", action="store_true",
                   help="accept missing ERA5 licences; only after the user says they accept them")
    p = sub.add_parser("find")
    common(p)
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--start", type=parse_day, required=True)
    p.add_argument("--end", type=parse_day, required=True)
    p.add_argument("--every", type=int, default=1)
    p = sub.add_parser("estimate")
    common(p)
    p.add_argument("--name", required=True)
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--start", type=parse_day)
    p.add_argument("--end", type=parse_day)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--times", help="comma-separated UTC overpass times (ISO)")
    p.add_argument("--out")
    p = sub.add_parser("compare")
    p.add_argument("estimates")
    p.add_argument("--states", help="CAMPD states to search, e.g. LA,TX,MS,AR")
    p.add_argument("--eric", action="store_true")
    p = sub.add_parser("validate")
    common(p)
    p.add_argument("which", choices=["reproduce", "cems", "isolated"])
    a = ap.parse_args()
    if a.cmd == "estimate" and not a.times and not (a.start and a.end):
        die("estimate needs --times or --start and --end")
    try:
        return {"health": cmd_health, "licences": cmd_licences, "find": cmd_find, "estimate": cmd_estimate,
                "compare": cmd_compare, "validate": cmd_validate}[a.cmd](a)
    except Gate as e:
        die(str(e), 4)
    except NoCreds as e:
        die(str(e), 6)
    except SourceDown as e:
        die(str(e), 5)


if __name__ == "__main__":
    sys.exit(main())
