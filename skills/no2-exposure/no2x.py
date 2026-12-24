#!/usr/bin/env python3
"""no2-exposure: who lives where a modeled NO2 grid is highest.

Reads a daily-maximum NO2 grid in surface-no2 `predict`'s NetCDF format (any grid with the
same variables and attributes works) and joins it to 2020 Census block populations, ACS 5-year
block-group demographics and CDC SVI tract ranks.

  areas      population-weighted NO2 per block group and tract, by demographic group, and
             each block group's worst days and seasonal means
  fenceline  rings 0-1 mi and 1-3 mi around large NOx facilities against the rest of the parish
  siting     cells where a new monitor would best capture the modeled field (POD + QR pivoting)
  report     a Markdown summary of whatever the folder holds, tier first

The grid's tier and caveats pass through to every output; nothing here upgrades them.
"""
import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

# Stored keys come from scripts/bayou_creds.py: environment, then the OS keyring, then the file.
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
try:
    import bayou_creds
except ImportError:  # a copy of this skill folder alone carries no stored keys
    bayou_creds = None

UA = {"User-Agent": "bayou-lab-no2-exposure/1 (+research)"}
REQUIRED_ATTRS = ("tier", "pass_rule_date", "config")
TIGER = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb"
TIGER_COUNTIES = f"{TIGER}/State_County/MapServer/1/query"
TIGER_TRACTS = f"{TIGER}/Tracts_Blocks/MapServer/0/query"
TIGER_BLOCKS = f"{TIGER}/Tracts_Blocks/MapServer/2/query"      # 2020 Census blocks, POP100
CENSUS_API = "https://api.census.gov/data"
DATA_CENSUS = "https://data.census.gov/api/access/data/table"
STATE_FIPS = {"AL": "01", "AR": "05", "LA": "22", "MS": "28", "OK": "40", "TX": "48"}
ACS_TABLES = ("B03002", "C17002", "B01001")
RACE = {"white_nh": "B03002_003E", "black_nh": "B03002_004E", "asian_nh": "B03002_006E",
        "hispanic": "B03002_012E"}
GROUPS = ["total", "white_nh", "black_nh", "hispanic", "asian_nh", "other", "below_2x",
          "above_2x", "under5", "age65plus"]
SEASONS = ["DJF", "MAM", "JJA", "SON"]
GROUP_NOTE = ("Group means weight each block group's NO2 by its ACS count of that group, which "
              "assumes the group is spread evenly over the block group's populated blocks.")


def die(msg):
    sys.exit(f"no2x: {msg}")


# ---------------------------------------------------------------- grid

def read_grid(path, need_daily):
    """The grid as arrays plus its attributes. lat and lon are ascending cell centres."""
    import netCDF4
    import numpy as np
    if not Path(path).is_file():
        die(f"grid {path} not found")
    with netCDF4.Dataset(path) as ds:
        attrs = {k: ds.getncattr(k) for k in ds.ncattrs()}
        miss = [k for k in REQUIRED_ATTRS if k not in attrs]
        if miss:
            die(f"grid {path} lacks attribute(s) {', '.join(miss)}; it must carry the model's "
                "tier and pass-rule date so outputs can pass them on")
        for v in ("lat", "lon", "mean", "p90"):
            if v not in ds.variables:
                die(f"grid {path} lacks variable {v}")
        if need_daily and ("no2_dmax" not in ds.variables or ds["no2_dmax"].ndim != 3):
            die(f"grid {path} has no daily variable no2_dmax(time, lat, lon); siting needs it")
        g = {"path": str(path), "attrs": attrs,
             "lat": np.asarray(ds["lat"][:], dtype=float), "lon": np.asarray(ds["lon"][:], dtype=float)}
        f = lambda v: np.ma.filled(ds[v][:].astype("float64"), np.nan)
        g["mean"], g["p90"] = f("mean"), f("p90")
        shape = g["mean"].shape
        g["aoa"] = (np.ma.filled(ds["aoa"][:], 0).astype("int8") if "aoa" in ds.variables
                    else np.zeros(shape, "int8"))
        g["in_polygon"] = (np.ma.filled(ds["in_polygon"][:], 0).astype("int8")
                           if "in_polygon" in ds.variables else np.ones(shape, "int8"))
        g["dist_monitor_km"] = f("dist_monitor_km") if "dist_monitor_km" in ds.variables else np.full(shape, np.nan)
        g["daily"], g["dates"] = None, []
        if "no2_dmax" in ds.variables and "time" in ds.variables:
            units = getattr(ds["time"], "units", "")
            if not units.startswith("days since 1970-01-01"):
                die(f"grid time units {units!r}; expected 'days since 1970-01-01'")
            g["dates"] = [dt.date(1970, 1, 1) + dt.timedelta(days=int(x)) for x in ds["time"][:]]
            g["daily"] = f("no2_dmax")
    if (np.diff(g["lat"]) <= 0).any() or (np.diff(g["lon"]) <= 0).any():
        die("grid lat and lon must be ascending")
    g["res"] = float(attrs.get("grid_resolution_deg", np.median(np.diff(g["lat"]))))
    g["lat0"] = float(g["lat"][0] - g["res"] / 2)
    g["lon0"] = float(g["lon"][0] - g["res"] / 2)
    return g


def cell_of(g, lat, lon):
    """(i, j) of the cell containing a point; may be outside the grid."""
    return (int(math.floor((lat - g["lat0"]) / g["res"])),
            int(math.floor((lon - g["lon0"]) / g["res"])))


def provenance(g):
    a = g["attrs"]
    lines = [f"tier: {a['tier']} (surface-no2 pass rule {a['pass_rule_date']}, config {a['config']})",
             f"grid: {Path(g['path']).name}, period {a.get('period', 'n/a')}",
             str(a.get("caveat", "Modeled estimate, not a measurement.")),
             str(a.get("camra", "Outputs are leads, not violation evidence (Louisiana CAMRA).")),
             f"attribution: {a.get('attribution', 'see surface-no2 SKILL.md')}"]
    if a["tier"] in ("exploratory", "failed"):
        lines.insert(0, f"UNVALIDATED: surface-no2 pass rule failed ({a['pass_rule_date']}); "
                        "this is not a finding.")
    return lines


def write_csv(df, path, g, notes=()):
    """CSV with '# ' header lines carrying the grid's tier and caveats (read with comment='#')."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        for line in provenance(g) + list(notes):
            fh.write(f"# {line}\n")
        df.to_csv(fh, index=False)
    return path


# ---------------------------------------------------------------- Census

def http_json(url, params, timeout=120, retries=3):
    import time
    import requests
    for k in range(retries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(3 * (k + 1))


def arcgis_all(url, params):
    """Every feature's attributes, paging on exceededTransferLimit."""
    out, off = [], 0
    while True:
        body = http_json(url, dict(params, f="json", returnGeometry="false", resultOffset=off,
                                   orderByFields="OBJECTID"))
        if "error" in body:
            die(f"{url}: {body['error']}")
        feats = body.get("features", [])
        out += [f["attributes"] for f in feats]
        if not body.get("exceededTransferLimit") or not feats:
            return out
        off += len(feats)


def parish_info(state, parish, cache):
    """GEOID and boundary (EPSG:4326 GeoJSON) of a county or parish from TIGERweb."""
    fips = STATE_FIPS.get(state.upper())
    if not fips:
        die(f"state {state} not supported ({', '.join(STATE_FIPS)})")
    p = Path(cache) / f"parish_{fips}_{re.sub(r'[^a-z0-9]+', '_', parish.lower())}.json"
    if p.exists():
        return json.loads(p.read_text())
    where = f"STATE='{fips}' AND BASENAME='{parish.replace(chr(39), chr(39) * 2)}'"
    body = http_json(TIGER_COUNTIES, {"where": where, "outFields": "NAME,GEOID", "outSR": 4326,
                                      "f": "geojson"})
    feats = body.get("features", [])
    if len(feats) != 1:
        die(f"TIGERweb returned {len(feats)} counties for {parish}, {state}; use the Census "
            "BASENAME (e.g. 'St. Charles')")
    geoid = feats[0]["properties"]["GEOID"]
    info = {"geoid": geoid, "state": geoid[:2], "county": geoid[2:], "name":
            feats[0]["properties"]["NAME"], "polygon": feats[0]["geometry"]}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info))
    return info


def census_blocks(state, parish, cache):
    """2020 Census blocks of the parish: geoid, pop (P1 total, POP100), internal point. The
    row count and population sum are checked against TIGERweb's own statistics."""
    import pandas as pd
    info = parish_info(state, parish, cache)
    p = Path(cache) / f"blocks_{info['geoid']}.csv"
    where = f"STATE='{info['state']}' AND COUNTY='{info['county']}'"
    if not p.exists():
        rows = arcgis_all(TIGER_BLOCKS, {"where": where,
                                         "outFields": "GEOID,POP100,INTPTLAT,INTPTLON,OBJECTID"})
        stat = http_json(TIGER_BLOCKS, {"where": where, "f": "json", "outStatistics": json.dumps(
            [{"statisticType": "sum", "onStatisticField": "POP100", "outStatisticFieldName": "p"},
             {"statisticType": "count", "onStatisticField": "OBJECTID", "outStatisticFieldName": "n"}])})
        s = stat["features"][0]["attributes"]
        df = pd.DataFrame({"geoid": [r["GEOID"] for r in rows],
                           "pop": [int(r["POP100"] or 0) for r in rows],
                           "lat": [float(r["INTPTLAT"]) for r in rows],
                           "lon": [float(r["INTPTLON"]) for r in rows]})
        if len(df) != int(s["n"]) or int(df["pop"].sum()) != int(s["p"]):
            die(f"block download incomplete: {len(df)} blocks, population {df['pop'].sum()}; "
                f"TIGERweb reports {s['n']} and {s['p']}")
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        (p.with_suffix(".total")).write_text(str(int(s["p"])))
    df = pd.read_csv(p, dtype={"geoid": str})
    df.attrs["census_total"] = int(p.with_suffix(".total").read_text())
    return df


def census_key(path=None):
    """CENSUS_API_KEY from the environment, the OS keyring or the bayou credentials file; path reads
    that one file instead (tests). None means the keyless endpoint is used."""
    if os.environ.get("CENSUS_API_KEY", "").strip():
        return os.environ["CENSUS_API_KEY"].strip()
    if bayou_creds is None:
        return None
    return bayou_creds.file_values(path).get("CENSUS_API_KEY") if path else bayou_creds.get("CENSUS_API_KEY")


def acs_table(table, year, state, county, key):
    """One ACS 5-year table for every block group in a county, as dicts keyed by variable.
    api.census.gov needs a key (it answers 302 to missing_key.html without one); without a
    key, data.census.gov's table endpoint, which the site itself calls but is undocumented."""
    if key:
        try:
            body = http_json(f"{CENSUS_API}/{year}/acs/acs5",
                             [("get", f"group({table})"), ("for", "block group:*"),
                              ("in", f"state:{state}"), ("in", f"county:{county}"),
                              ("in", "tract:*"), ("key", key)])
            return [dict(zip(body[0], r)) for r in body[1:]]
        except Exception:
            pass
    body = http_json(DATA_CENSUS, {"id": f"ACSDT5Y{year}.{table}",
                                   "g": f"050XX00US{state}{county}$1500000"})
    data = (body.get("response") or {}).get("data")
    if not data:
        raise ValueError(f"no ACS {year} {table}")
    return [dict(zip(data[0], r)) for r in data[1:]]


def _num(v):
    """ACS value as float; blanks, text and negative sentinels (-666666666 etc.) are NaN."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x if x >= 0 else float("nan")


def acs_parse(rows, year):
    """Block-group counts from merged B03002, C17002 and B01001 rows."""
    import pandas as pd
    out = []
    for r in rows:
        n = lambda k: _num(r.get(k))
        d = {"geoid": str(r["GEO_ID"]).split("US", 1)[-1], "acs_year": year,
             "total": n("B03002_001E")}
        for k, v in RACE.items():
            d[k] = n(v)
        d["other"] = d["total"] - sum(d[k] for k in RACE)
        d["pov_universe"] = n("C17002_001E")
        d["below_2x"] = sum(n(f"C17002_00{k}E") for k in range(2, 8))
        d["above_2x"] = d["pov_universe"] - d["below_2x"]
        d["under5"] = n("B01001_003E") + n("B01001_027E")
        d["age65plus"] = (sum(n(f"B01001_0{k}E") for k in range(20, 26))
                          + sum(n(f"B01001_0{k}E") for k in range(44, 50)))
        out.append(d)
    return pd.DataFrame(out)


def acs_block_groups(state, parish, cache):
    """The newest ACS 5-year release that answers for all three tables."""
    import pandas as pd
    info = parish_info(state, parish, cache)
    p = Path(cache) / f"acs_{info['geoid']}.csv"
    if p.exists():
        return pd.read_csv(p, dtype={"geoid": str})
    key = census_key()
    for year in range(dt.date.today().year - 1, dt.date.today().year - 5, -1):
        try:
            merged = {}
            for t in ACS_TABLES:
                for r in acs_table(t, year, info["state"], info["county"], key):
                    merged.setdefault(r["GEO_ID"], {}).update(r)
        except Exception:
            continue
        df = acs_parse(list(merged.values()), year)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        return df
    die("no ACS 5-year release answered for the last four years")


def bayou_root():
    """bayou's checkout: BAYOU_ROOT, a sibling checkout, or the newest plugin-cache copy."""
    r = os.environ.get("BAYOU_ROOT")
    if r:
        return r
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sib = os.path.join(os.path.dirname(here), "bayou")
    if os.path.isdir(os.path.join(sib, "skills")):
        return sib
    cache = os.path.join(os.path.dirname(os.path.dirname(here)), "bayou")
    if os.path.isdir(cache):
        vs = sorted(os.listdir(cache), key=lambda s: [int(x) if x.isdigit() else x
                                                      for x in re.split(r"(\d+)", s)])
        if vs:
            return os.path.join(cache, vs[-1])
    return None


SVI_COLS = ["RPL_THEMES", "RPL_THEME1", "RPL_THEME2", "RPL_THEME3", "RPL_THEME4"]


def tract_svi(state, parish, cache):
    """CDC/ATSDR SVI ranks per tract, through bayou ejscreen-report's svi.py at each tract's
    internal point."""
    import pandas as pd
    info = parish_info(state, parish, cache)
    p = Path(cache) / f"svi_{info['geoid']}.csv"
    if p.exists():
        return pd.read_csv(p, dtype={"tract": str})
    root = bayou_root()
    if not root:
        die("bayou not found; set BAYOU_ROOT")
    svi = os.path.join(root, "skills", "ejscreen-report", "svi.py")
    tracts = arcgis_all(TIGER_TRACTS, {"where": f"STATE='{info['state']}' AND COUNTY='{info['county']}'",
                                       "outFields": "GEOID,INTPTLAT,INTPTLON,OBJECTID"})
    rows = []
    for t in tracts:
        r = subprocess.run([sys.executable, "-I", svi, "--lat", str(float(t["INTPTLAT"])),
                            "--lon", str(float(t["INTPTLON"])), "--json"],
                           capture_output=True, text=True, timeout=300)
        body = json.loads(r.stdout) if r.stdout.strip() else {}
        if body.get("status") != "found":
            die(f"SVI lookup for tract {t['GEOID']} returned {body.get('status') or 'nothing'}"
                f" ({body.get('error') or r.stderr.strip()[-200:]}); rerun later")
        tr = body.get("tract") or {}
        row = {"tract": t["GEOID"], "svi_tract": tr.get("FIPS"), "svi_vintage": body.get("vintage")}
        row.update({k: tr.get(k) for k in SVI_COLS})
        rows.append(row)
    df = pd.DataFrame(rows)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return df


# ---------------------------------------------------------------- areas

def _season_idx(dates):
    return [{12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2}.get(d.month, 3) for d in dates]


def block_cells(g, blocks):
    """Populated blocks with their cell and that cell's values; aborts on any populated block
    outside the grid or in a cell with no prediction."""
    import numpy as np
    b = blocks[blocks["pop"] > 0].copy()
    ij = [cell_of(g, la, lo) for la, lo in zip(b["lat"], b["lon"])]
    b["ci"], b["cj"] = [x[0] for x in ij], [x[1] for x in ij]
    ny, nx = g["mean"].shape
    out = b[(b["ci"] < 0) | (b["ci"] >= ny) | (b["cj"] < 0) | (b["cj"] >= nx)]
    if len(out):
        die(f"{len(out)} populated block(s) fall outside the grid: "
            f"{', '.join(out['geoid'].head(20))}; predict a larger window (--margin-km)")
    b["no2_mean"] = g["mean"][b["ci"], b["cj"]]
    b["no2_p90"] = g["p90"][b["ci"], b["cj"]]
    b["aoa"] = g["aoa"][b["ci"], b["cj"]]
    b["dist_monitor_km"] = g["dist_monitor_km"][b["ci"], b["cj"]]
    bad = b[~np.isfinite(b["no2_mean"])]
    if len(bad):
        die(f"{len(bad)} populated block(s) sit in cells with no prediction: "
            f"{', '.join(bad['geoid'].head(20))}")
    b["bg"], b["tract"] = b["geoid"].str[:12], b["geoid"].str[:11]
    return b


def _wmean(df, key, cols, w="pop"):
    import pandas as pd
    x = df.assign(**{f"_{c}": df[c] * df[w] for c in cols},
                  _out=(df["aoa"] == 0) * df[w])
    s = x.groupby(key)[[w] + [f"_{c}" for c in cols] + ["_out"]].sum()
    r = pd.DataFrame({w: s[w]})
    for c in cols:
        r[c] = s[f"_{c}"] / s[w]
    r["pop_outside_aoa_share"] = s["_out"] / s[w]
    return r.reset_index()


def areas(grid, blocks, acs, svi):
    """(block groups, tracts, parish dict, demographic groups); see the module docstring."""
    import numpy as np
    import pandas as pd
    b = block_cells(grid, blocks)
    vals = ["no2_mean", "no2_p90", "dist_monitor_km"]
    bg = _wmean(b, "bg", vals).rename(columns={"bg": "geoid"})
    bg["tract"] = bg["geoid"].str[:11]
    tract = _wmean(b, "tract", vals).merge(svi, on="tract", how="left")
    total = int(blocks["pop"].sum())
    want = blocks.attrs.get("census_total")
    if want is not None and total != want:
        die(f"block populations sum to {total}; the Census parish total is {want}")
    parish = {"pop": total}
    for c in vals:
        parish[c] = float((b[c] * b["pop"]).sum() / b["pop"].sum())
    parish["pop_outside_aoa_share"] = float(b.loc[b["aoa"] == 0, "pop"].sum() / b["pop"].sum())
    check = float((bg["no2_mean"] * bg["pop"]).sum() / bg["pop"].sum())
    if abs(check - parish["no2_mean"]) > 1e-9:
        die(f"aggregation check failed: parish mean {parish['no2_mean']} from blocks, {check} "
            "from block groups")
    a = acs.copy()
    a["geoid"] = a["geoid"].astype(str)
    bg = bg.merge(a, on="geoid", how="left")
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in ["white_nh", "black_nh", "hispanic", "asian_nh", "other", "under5", "age65plus"]:
            bg[f"share_{k}"] = np.where(bg["total"] > 0, bg[k] / bg["total"], np.nan)
        bg["share_below_2x"] = np.where(bg["pov_universe"] > 0, bg["below_2x"] / bg["pov_universe"], np.nan)
    rows = []
    for k in GROUPS:
        ok = bg[k].notna() & (bg[k] > 0)
        n = float(bg.loc[ok, k].sum())
        rows.append({"group": k, "population_acs": n,
                     "no2_mean": float((bg.loc[ok, k] * bg.loc[ok, "no2_mean"]).sum() / n) if n else np.nan,
                     "no2_p90": float((bg.loc[ok, k] * bg.loc[ok, "no2_p90"]).sum() / n) if n else np.nan,
                     "block_groups": int(ok.sum())})
    groups = pd.DataFrame(rows)
    parish["when"] = None
    if grid["daily"] is not None:
        bgs = list(bg["geoid"])
        idx = {x: k for k, x in enumerate(bgs)}
        daily = grid["daily"]
        series = np.zeros((len(bgs), daily.shape[0]))
        for r in b.itertuples():
            series[idx[r.bg]] += r.pop * daily[:, r.ci, r.cj]
        series /= bg["pop"].to_numpy()[:, None]
        sea = np.array(_season_idx(grid["dates"]))
        for k, name in enumerate(SEASONS):
            bg[f"no2_{name}"] = series[:, sea == k].mean(axis=1) if (sea == k).any() else np.nan
        top = []
        for n, gid in enumerate(bgs):
            order = np.argsort(-np.nan_to_num(series[n], nan=-np.inf))[:10]
            top += [{"geoid": gid, "rank": r + 1, "date": grid["dates"][t].isoformat(),
                     "no2": float(series[n, t])} for r, t in enumerate(order)]
        parish["when"] = pd.DataFrame(top)
    return bg, tract, parish, groups


def cmd_areas(a):
    g = read_grid(a.grid, need_daily=False)
    blocks = census_blocks(a.state, a.parish, a.cache)
    acs = acs_block_groups(a.state, a.parish, a.cache)
    svi = tract_svi(a.state, a.parish, a.cache)
    bg, tract, parish, groups = areas(g, blocks, acs, svi)
    out = Path(a.out)
    yr = int(acs["acs_year"].iloc[0]) if len(acs) else "n/a"
    src = [f"Population: 2020 Census blocks (POP100, TIGERweb). Demographics: ACS 5-year "
           f"{yr} block groups. SVI: CDC/ATSDR SVI 2022 tracts.", GROUP_NOTE]
    write_csv(bg.sort_values("no2_mean", ascending=False), out / "areas_block_groups.csv", g, src)
    write_csv(tract.sort_values("no2_mean", ascending=False), out / "areas_tracts.csv", g, src)
    write_csv(groups, out / "areas_groups.csv", g, src)
    if parish["when"] is not None:
        write_csv(parish["when"], out / "areas_when.csv", g,
                  ["Each block group's 10 highest population-weighted daily maxima."])
    summary = {k: v for k, v in parish.items() if k != "when"}
    summary.update(tier=g["attrs"]["tier"], pass_rule_date=g["attrs"]["pass_rule_date"],
                   local_check=json.loads(g["attrs"].get("local_check", "null") or "null"),
                   acs_year=yr, provenance=provenance(g), grid=Path(a.grid).name,
                   parish=a.parish, state=a.state)
    (out / "areas_parish.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(provenance(g)))
    print(f"parish population {parish['pop']:,}; population-weighted mean daily-max NO2 "
          f"{parish['no2_mean']:.2f} ppb; {100 * parish['pop_outside_aoa_share']:.1f}% of people "
          f"live in cells outside the model's area of applicability -> {out}")


# ---------------------------------------------------------------- fenceline

LARGE_TPY = 100.0                  # "large NOx source" (Murray et al. 2026), user 2026-12-10
RING1_M, RING3_M = 1609.344, 4828.032
RINGS = ["0-1 mi", "1-3 mi", "rest of parish"]
FAC_COLS = ["name", "id", "lat", "lon", "nox_tpy", "year", "units"]
FENCE_NOTE = ("A 0.01 degree (about 1 km) grid cannot resolve the first few hundred metres from "
              "a fenceline; ring means are cell averages, not fenceline concentrations.")


def read_facilities(path):
    """Facility CSV (name, id, lat, lon, nox_tpy, year, units). A row with a blank coordinate
    or NOx, or NOx not in tons, stops the run: a silent drop or a pounds value read as tons
    would change who is in a ring."""
    import pandas as pd
    df = pd.read_csv(path, dtype=str, keep_default_na=False, comment="#")
    miss = [c for c in FAC_COLS if c not in df.columns]
    if miss:
        die(f"{path} lacks column(s) {', '.join(miss)}; need {', '.join(FAC_COLS)}")
    for n, r in df.iterrows():
        where = f"{path} row {n + 2} ({r['name'] or r['id'] or 'unnamed'})"
        if r["units"].strip().lower() not in ("tons", "ton", "tpy", "tons/yr"):
            die(f"{where}: units {r['units']!r}; NOx must be in tons per year")
        for c in ("lat", "lon", "nox_tpy"):
            try:
                float(r[c])
            except ValueError:
                die(f"{where}: {c} is blank or not a number ({r[c]!r})")
    for c in ("lat", "lon", "nox_tpy"):
        df[c] = df[c].astype(float)
    return df


def _utm(lon):
    from pyproj import CRS, Transformer
    crs = CRS.from_dict({"proj": "utm", "zone": int((lon + 180) // 6) + 1, "datum": "WGS84"})
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform


def qualifying(fac, polygon):
    """Facilities >= LARGE_TPY with distance to the parish polygon <= RING3_M (0 inside),
    measured in the parish's UTM zone."""
    from shapely.geometry import Point, shape
    from shapely.ops import transform
    poly = shape(polygon)
    fwd = _utm(poly.centroid.x)
    pm = transform(fwd, poly)
    d = [pm.distance(Point(fwd(lo, la))) for la, lo in zip(fac["lat"], fac["lon"])]
    out = fac.assign(dist_to_parish_m=d)
    return out[(out["nox_tpy"] >= LARGE_TPY) & (out["dist_to_parish_m"] <= RING3_M)].reset_index(drop=True)


def haversine_m(la1, lo1, la2, lo2):
    import numpy as np
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371008.8 * 2 * np.arcsin(np.sqrt(a))


def fenceline(grid, blocks, acs, fac, parish_polygon):
    """One row per ring: population, population-weighted NO2, demographic shares (each block
    takes its block group's ACS shares), share of people outside the AOA."""
    import numpy as np
    import pandas as pd
    q = qualifying(fac, parish_polygon)
    b = block_cells(grid, blocks)
    if len(q):
        d = np.array([haversine_m(la, lo, q["lat"].to_numpy(), q["lon"].to_numpy()).min()
                      for la, lo in zip(b["lat"], b["lon"])])
    else:
        d = np.full(len(b), np.inf)
    b["dist_facility_m"] = d
    b["ring"] = np.where(d <= RING1_M, RINGS[0], np.where(d <= RING3_M, RINGS[1], RINGS[2]))
    a = acs.copy()
    a["geoid"] = a["geoid"].astype(str)
    b = b.merge(a, left_on="bg", right_on="geoid", how="left", suffixes=("", "_bg"))
    shares = ["white_nh", "black_nh", "hispanic", "asian_nh", "other", "under5", "age65plus"]
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in shares:
            b[f"n_{k}"] = b["pop"] * np.where(b["total"] > 0, b[k] / b["total"], np.nan)
        b["n_below_2x"] = b["pop"] * np.where(b["pov_universe"] > 0,
                                              b["below_2x"] / b["pov_universe"], np.nan)
    rows = []
    for ring in RINGS:
        x = b[b["ring"] == ring]
        pop = float(x["pop"].sum())
        r = {"ring": ring, "pop": int(pop), "blocks": int(len(x)),
             "facilities": int(len(q)) if ring != RINGS[2] else 0}
        for c in ("no2_mean", "no2_p90", "dist_monitor_km"):
            r[c] = float((x[c] * x["pop"]).sum() / pop) if pop else np.nan
        r["pop_outside_aoa_share"] = float(x.loc[x["aoa"] == 0, "pop"].sum() / pop) if pop else np.nan
        for k in shares + ["below_2x"]:
            ok = x[f"n_{k}"].notna()
            r[f"share_{k}"] = float(x.loc[ok, f"n_{k}"].sum() / x.loc[ok, "pop"].sum()) if ok.any() else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    out.attrs["qualifying"] = q
    return out


def cmd_fenceline(a):
    g = read_grid(a.grid, need_daily=False)
    fac = read_facilities(a.facilities)
    info = parish_info(a.state, a.parish, a.cache)
    blocks = census_blocks(a.state, a.parish, a.cache)
    acs = acs_block_groups(a.state, a.parish, a.cache)
    r = fenceline(g, blocks, acs, fac, info["polygon"])
    q = r.attrs["qualifying"]
    out = Path(a.out)
    notes = [f"Rings: distance from each 2020 block's internal point to the nearest facility with "
             f">= {LARGE_TPY:g} tons/yr NOx ({len(q)} qualify, including any outside the parish "
             f"within 3 miles of it); facility list {Path(a.facilities).name}.", FENCE_NOTE]
    write_csv(r, out / "fenceline_rings.csv", g, notes)
    write_csv(q, out / "fenceline_facilities.csv", g, notes)
    print("\n".join(provenance(g)))
    print(r[["ring", "pop", "no2_mean", "share_black_nh", "share_below_2x",
             "pop_outside_aoa_share"]].to_string(index=False))
    print(f"{FENCE_NOTE} -> {out}")


# ---------------------------------------------------------------- siting

SPLIT = dt.date(2025, 1, 1)
RATIO_MAX, BEAT_MIN, N_RANDOM = 0.8, 95, 100
SITING_RULE_DATE = "2026-12-10"
SITING_NOTE = ("A rank says where a monitor would add the most information about the modeled "
               "field. It is not a statement of where NO2 is highest, and the pass rule tests "
               "only that the picks capture the modeled field, not real NO2.")


def pod(X_train, r):
    """Temporal mean and the first r spatial POD modes (cells x r) of a days x cells field."""
    import numpy as np
    mean = X_train.mean(axis=0)
    _, _, vt = np.linalg.svd(X_train - mean, full_matrices=False)
    return mean, vt[:r].T


def qr_sites(X_train, n, fixed, candidates):
    """n new sensor cells by QR column pivoting on the POD basis (Manohar et al. 2018), with
    fixed cells already sensed: each fixed cell's direction is projected out first, so the
    pivots go to what the fixed sensors miss."""
    import numpy as np
    from scipy.linalg import qr
    fixed = list(fixed)
    _, Psi = pod(X_train, n + len(fixed))
    A = Psi.T.copy()
    for f in fixed:
        a = A[:, f].copy()
        nrm = np.linalg.norm(a)
        if nrm > 0:
            a /= nrm
            A -= np.outer(a, a @ A)
        A[:, f] = 0.0
    A[:, ~np.asarray(candidates, bool)] = 0.0
    _, _, piv = qr(A, pivoting=True, mode="economic")
    ok = np.asarray(candidates, bool)
    picks = [int(p) for p in piv if p not in fixed and ok[p]][:n]
    return picks


def reconstruct(Psi, mean, sites, Y):
    """Full field from the values at sites: x = mean + Psi a, a fit by least squares."""
    import numpy as np
    sites = list(sites)
    coef, *_ = np.linalg.lstsq(Psi[sites], (Y[:, sites] - mean[sites]).T, rcond=None)
    return mean + (Psi @ coef).T


def pass_rule(picks_rmse, random_rmse):
    """Declared 2026-12-10: PASS if picks' RMSE <= 0.8 x the random median and below at least
    95 of the 100 random placements."""
    import numpy as np
    med = float(np.median(random_rmse))
    beaten = int(sum(1 for x in random_rmse if picks_rmse < x))
    ratio = picks_rmse / med if med > 0 else float("inf")
    return {"ratio": ratio, "random_median": med, "n_beaten": beaten,
            "pass": bool(ratio <= RATIO_MAX and beaten >= BEAT_MIN)}


def siting_test(daily, dates, candidates, fixed, n):
    """POD and picks from days before 2025; on 2025 days, reconstruction RMSE of the picks
    (plus fixed) against 100 random placements of n populated cells (plus fixed), seed 0."""
    import numpy as np
    tr = np.array([d < SPLIT for d in dates])
    if tr.all() or not tr.any():
        die("the siting pass rule needs days both before and on or after 2025-01-01; "
            f"the grid covers {dates[0]} to {dates[-1]}")
    Xtr, Xte = daily[tr], daily[~tr]
    fixed = list(fixed)
    picks = qr_sites(Xtr, n, fixed, candidates)
    mean, Psi = pod(Xtr, n + len(fixed))
    rmse = lambda s: float(np.sqrt(np.mean((reconstruct(Psi, mean, s, Xte) - Xte) ** 2)))
    rng = np.random.default_rng(0)
    pool = np.flatnonzero(np.asarray(candidates, bool) & ~np.isin(np.arange(daily.shape[1]), fixed))
    rnd = [rmse(fixed + list(rng.choice(pool, size=n, replace=False))) for _ in range(N_RANDOM)]
    r = {"picks": picks, "picks_rmse": rmse(fixed + picks), "random_rmse": rnd,
         "train_days": int(tr.sum()), "test_days": int((~tr).sum()), "n": n, "fixed": fixed,
         "rule_date": SITING_RULE_DATE}
    r.update(pass_rule(r["picks_rmse"], rnd))
    return r


def cell_population(g, blocks):
    import numpy as np
    pop = np.zeros(g["mean"].shape)
    b = block_cells(g, blocks)
    np.add.at(pop, (b["ci"].to_numpy(), b["cj"].to_numpy()), b["pop"].to_numpy())
    return pop


def cmd_siting(a):
    import numpy as np
    import pandas as pd
    g = read_grid(a.grid, need_daily=True)
    blocks = census_blocks(a.state, a.parish, a.cache)
    pop = cell_population(g, blocks)
    field = np.argwhere(g["in_polygon"] == 1)                       # (k, 2) cell indices
    if not len(field):
        die("no cells with in_polygon == 1 in the grid")
    X = g["daily"][:, field[:, 0], field[:, 1]]
    keep = np.isfinite(X).all(axis=1)
    if not keep.all():
        print(f"siting: dropping {int((~keep).sum())} day(s) with missing cells")
    X, dates = X[keep], [d for d, k in zip(g["dates"], keep) if k]
    cand = pop[field[:, 0], field[:, 1]] > 0
    ex = pd.read_csv(a.existing, comment="#")
    for c in ("lat", "lon"):
        if c not in ex.columns:
            die(f"{a.existing} needs lat and lon columns")
    pos = {tuple(ij): k for k, ij in enumerate(field.tolist())}
    fixed = sorted({pos[cell_of(g, la, lo)] for la, lo in zip(ex["lat"], ex["lon"])
                    if cell_of(g, la, lo) in pos})
    r = siting_test(X, dates, cand, fixed, a.n)
    unval = None if r["pass"] else (f"UNVALIDATED: siting pass rule failed ({SITING_RULE_DATE}); "
                                    "the ranks are not a finding.")
    rows = []
    for rank, k in enumerate(r["picks"], 1):
        i, j = field[k]
        la, lo = float(g["lat"][i]), float(g["lon"][j])
        d = (haversine_m(la, lo, ex["lat"].to_numpy(), ex["lon"].to_numpy()).min() / 1000
             if len(ex) else float("nan"))
        rows.append({"rank": rank, "lat": round(la, 4), "lon": round(lo, 4),
                     "population": int(pop[i, j]), "no2_mean": float(g["mean"][i, j]),
                     "aoa": int(g["aoa"][i, j]), "km_to_existing_monitor": round(float(d), 2)})
    out = Path(a.out)
    rule = (f"Siting pass rule (declared {SITING_RULE_DATE}): POD on days before 2025-01-01; "
            f"2025 days reconstructed from picks plus existing monitors vs {N_RANDOM} random "
            f"placements of populated cells (seed 0); PASS if RMSE <= {RATIO_MAX} x random median "
            f"and below at least {BEAT_MIN} of {N_RANDOM}. Result: "
            f"{'PASS' if r['pass'] else 'FAIL'} (ratio {r['ratio']:.3f}, beat {r['n_beaten']}).")
    notes = ([unval] if unval else []) + [rule, SITING_NOTE,
                                          f"{len(fixed)} existing monitor cell(s) inside the field held fixed."]
    write_csv(pd.DataFrame(rows), out / "siting.csv", g, notes)
    res = dict(r, provenance=provenance(g), note=SITING_NOTE, unvalidated=unval,
               grid=Path(a.grid).name, run_date=dt.date.today().isoformat())
    (out / "siting_test.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / "field_for_mrdmdcc.npz", X=X, lat=g["lat"][field[:, 0]],
                        lon=g["lon"][field[:, 1]], dates=np.array([d.isoformat() for d in dates]),
                        note=np.array("\n".join(([unval] if unval else []) + provenance(g))))
    if unval:
        print(unval)
    print("\n".join(provenance(g)))
    print(rule)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"{SITING_NOTE} -> {out}")


# ---------------------------------------------------------------- report

LIMITS = [
    "A modeled daily maximum over a 0.01 degree (about 1 km) cell, not a point concentration: "
    "fenceline, roadside and plume peaks are averaged away, and the model underpredicts the "
    "highest days (the paper: top decile by 9.1 ppb).",
    "It cannot show NAAQS attainment or non-attainment.",
    "Where no monitor is near, the values are extrapolation; check the local check, the "
    "distance to the nearest training monitor and the area-of-applicability share above.",
    "Block-group and group means weight by 2020 Census block population and ACS 5-year counts; "
    "ACS block-group estimates carry wide margins of error.",
    "Outputs are leads, not violation evidence (Louisiana CAMRA, La. R.S. 30:2383.1 et seq.).",
]
SOURCES = ("Where the NO2 comes from is outside this skill: use `satellite-nox` (point-source NOx "
           "from TEMPO and TROPOMI) and `source-apportionment` (monitor-based factor analysis).")


def _md_table(df, cols, fmt=None):
    fmt = fmt or {}
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    body = ""
    for r in df[cols].itertuples(index=False):
        cells = []
        for c, v in zip(cols, r):
            f = fmt.get(c)
            cells.append(f.format(v) if f and v == v else ("n/a" if v != v else str(v)))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body


def report(d):
    import pandas as pd
    d = Path(d)
    rd = lambda n: pd.read_csv(d / n, comment="#", dtype={"geoid": str, "tract": str})
    par = json.loads((d / "areas_parish.json").read_text()) if (d / "areas_parish.json").exists() else None
    sit = json.loads((d / "siting_test.json").read_text()) if (d / "siting_test.json").exists() else None
    if not par and not sit:
        die(f"nothing to report in {d}: run areas, fenceline or siting first")
    prov = (par or sit)["provenance"]
    tier_line = next(x for x in prov if x.startswith("tier:"))
    L = [f"# NO2 exposure report: {par['parish'] + ', ' + par['state'] if par else d.name}", ""]
    L.append(f"**Evidence {tier_line}.** Modeled estimate, not a measurement; a lead under "
             "Louisiana's CAMRA, not evidence of a violation.")
    L += [""] + [f"**{x}**" for x in prov if x.startswith("UNVALIDATED")]
    if sit and sit.get("unvalidated"):
        L.append(f"**{sit['unvalidated']}**")
    L += ["", "## Model support", ""]
    lc = (par or {}).get("local_check") or []
    if lc:
        L.append("Out-of-fold check at config-S training monitors within 25 km of the window "
                 "(reported, not gated; one monitor is not proof):")
        L.append("")
        for r in lc:
            L.append(f"- {r['site']}: {r['km_from_window']} km from the window; RMSE "
                     f"{r.get('rmse', float('nan')):.2f} ppb, bias {r.get('bias', float('nan')):+.2f} ppb.")
    else:
        L.append("No config-S training monitor within 25 km of the window: every value here is "
                 "extrapolation.")
    if par:
        L += ["", f"Population-weighted distance to the nearest training monitor: "
                  f"{par['dist_monitor_km']:.1f} km. Share of residents in cells outside the "
                  f"model's area of applicability: {100 * par['pop_outside_aoa_share']:.1f}%."]
        bg = rd("areas_block_groups.csv").sort_values("no2_mean", ascending=False)
        L += ["", "## Where NO2 is highest", "",
              f"Parish population {par['pop']:,}; population-weighted mean daily-maximum NO2 "
              f"{par['no2_mean']:.2f} ppb (90th percentile of daily max {par['no2_p90']:.2f} ppb). "
              "Five highest block groups:", ""]
        cols = [c for c in ["geoid", "pop", "no2_mean", "no2_p90", "share_black_nh",
                            "share_below_2x", "pop_outside_aoa_share", "dist_monitor_km"] if c in bg]
        L.append(_md_table(bg.head(5), cols, {"no2_mean": "{:.2f}", "no2_p90": "{:.2f}",
                                               "share_black_nh": "{:.2f}", "share_below_2x": "{:.2f}",
                                               "pop_outside_aoa_share": "{:.2f}",
                                               "dist_monitor_km": "{:.1f}"}))
        gr = rd("areas_groups.csv")
        L += ["## Who lives there", "", GROUP_NOTE, "",
              _md_table(gr, ["group", "population_acs", "no2_mean", "no2_p90"],
                        {"population_acs": "{:,.0f}", "no2_mean": "{:.2f}", "no2_p90": "{:.2f}"})]
    if (d / "fenceline_rings.csv").exists():
        fr = rd("fenceline_rings.csv")
        L += ["## Fenceline rings", "", FENCE_NOTE, "",
              _md_table(fr, ["ring", "pop", "no2_mean", "share_black_nh", "share_below_2x",
                             "pop_outside_aoa_share"],
                        {"no2_mean": "{:.2f}", "share_black_nh": "{:.2f}", "share_below_2x": "{:.2f}",
                         "pop_outside_aoa_share": "{:.2f}"})]
    if sit:
        L += ["## Monitor siting", ""]
        if sit.get("unvalidated"):
            L += [f"**{sit['unvalidated']}**", ""]
        L += [SITING_NOTE, "",
              f"Pass rule (declared {sit['rule_date']}): picks' 2025 reconstruction RMSE "
              f"{sit['picks_rmse']:.3f} ppb vs random median {sit['random_median']:.3f} "
              f"(ratio {sit['ratio']:.3f}, needs <= {RATIO_MAX}); beat {sit['n_beaten']} of "
              f"{N_RANDOM} (needs {BEAT_MIN}). {'PASS' if sit['pass'] else 'FAIL'}.", ""]
        if (d / "siting.csv").exists():
            st = rd("siting.csv")
            L.append(_md_table(st, list(st.columns), {"no2_mean": "{:.2f}"}))
    L += ["## Limits", ""] + [f"- {x}" for x in LIMITS]
    L += ["", "## Where it comes from", "", SOURCES, "", "## Attribution", "",
          next((x for x in prov if x.startswith("attribution:")), "")]
    p = d / "report.md"
    p.write_text("\n".join(L) + "\n")
    print(f"report -> {p}")
    return p


# ---------------------------------------------------------------- CLI

def main(argv=None):
    p = argparse.ArgumentParser(prog="no2x.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("areas", help="population-weighted NO2 by block group, tract and group")
    x.add_argument("--grid", required=True)
    x.add_argument("--parish", required=True, help="Census BASENAME, e.g. 'St. Charles'")
    x.add_argument("--state", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--cache", required=True, help="folder for Census downloads")
    x = sub.add_parser("fenceline", help="rings around large NOx facilities vs the rest of the parish")
    x.add_argument("--grid", required=True)
    x.add_argument("--facilities", required=True, help="CSV: name,id,lat,lon,nox_tpy,year,units")
    x.add_argument("--parish", required=True)
    x.add_argument("--state", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--cache", required=True)
    x = sub.add_parser("siting", help="rank cells for new monitors (POD + QR) and test the picks")
    x.add_argument("--grid", required=True)
    x.add_argument("--parish", required=True)
    x.add_argument("--state", required=True)
    x.add_argument("--existing", required=True, help="CSV of existing monitors with lat, lon")
    x.add_argument("--n", type=int, default=10)
    x.add_argument("--out", required=True)
    x.add_argument("--cache", required=True)
    x = sub.add_parser("report", help="Markdown summary of a folder of outputs, tier first")
    x.add_argument("--dir", required=True)
    a = p.parse_args(argv)
    if a.cmd == "report":
        return report(a.dir)
    if a.cmd == "siting":
        return cmd_siting(a)
    if a.cmd == "areas":
        return cmd_areas(a)
    if a.cmd == "fenceline":
        return cmd_fenceline(a)


if __name__ == "__main__":
    main()
