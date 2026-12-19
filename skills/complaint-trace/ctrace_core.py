"""Pure functions for complaint-trace: local-time handling, the two-hour wind sample and the cone.

Every join is on the UTC hour. Directions are meteorological (the direction the wind blows FROM),
so the cone axis points from the complaint location toward the upwind source. Nothing here
touches the network or disk.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "monitor-wind"))
import mwind_core as mw  # noqa: E402

CALM_MS = mw.CALM_MS
SHIFT_DEG = 60.0
HALF_WIDTH = 30.0
NEAR_WIDTH = 45.0
# Reach is the distance an air parcel covers in two hours (3600 s x 2 / 1000 = 7.2 km per m/s).
KM_PER_MS = 7.2
REACH_MIN_KM, REACH_MAX_KM = 3.0, 25.0
RADIUS_KM = 25.0
AT_POINT_KM = 0.3
NEAR_REACH_FACTOR = 1.25
FAR_KM = 10.0
CLUSTER_H = 3

_RANK = {"at point": 0, "inside": 1, "near": 2, "outside": 3, "no answer": 4}


def to_utc(text: str, tz: str = "America/Chicago") -> dict:
    """Parse a timestamp into UTC. Text without an offset is local time in `tz`.

    The repeated hour when daylight saving ends is flagged ambiguous and resolved to the earlier
    (daylight) reading, with the later one in `alt_utc`. A local time skipped by the spring
    transition does not exist and raises ValueError.
    """
    ts = pd.Timestamp(text)
    if ts.tzinfo is not None:
        return {"utc": ts.tz_convert("UTC"), "local": ts.tz_convert(tz).isoformat(), "ambiguous": False, "alt_utc": None}
    try:
        first = ts.tz_localize(tz, ambiguous=True, nonexistent="raise")
        second = ts.tz_localize(tz, ambiguous=False, nonexistent="raise")
    except Exception as e:  # pytz and zoneinfo raise unrelated Exception subclasses
        raise ValueError(f"{text!r} does not exist in {tz} (skipped by the daylight saving change)") from e
    amb = first != second
    return {
        "utc": first.tz_convert("UTC"),
        "local": first.isoformat(),
        "ambiguous": bool(amb),
        "alt_utc": second.tz_convert("UTC") if amb else None,
    }


def wind_hours(t_utc) -> list[pd.Timestamp]:
    """The complaint hour and the hour before it."""
    h = pd.Timestamp(t_utc).floor("h")
    return [h - pd.Timedelta(hours=1), h]


def angle_diff(a, b):
    """Signed a - b wrapped into (-180, 180]."""
    d = (np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) % 360.0
    d = np.where(d > 180.0, d - 360.0, d)
    return float(d) if d.ndim == 0 else d


def _hour_row(hourly: pd.DataFrame, hour: pd.Timestamp) -> dict:
    row = {"hour": hour, "ws": np.nan, "wd": np.nan, "n_obs": 0, "calm": False, "variable": False, "present": False}
    m = hourly[hourly["hour_utc"] == hour]
    if len(m) and pd.notna(m.iloc[0]["ws"]):
        r = m.iloc[0]
        row.update(ws=float(r["ws"]), wd=float(r["wd"]) if pd.notna(r["wd"]) else np.nan,
                   n_obs=int(r["n_obs"]), calm=bool(r["calm"]), variable=bool(r["variable"]), present=True)
    return row


def _obs_mostly_calm(obs: pd.DataFrame | None, hours: list[pd.Timestamp]) -> bool:
    # Hourly means can hide an hour of mostly 0 kt or VRB reports behind one gust, so the raw
    # observations get a say.
    if obs is None or obs.empty:
        return False
    o = obs[obs["time_utc"].dt.floor("h").isin(hours)]
    if o.empty:
        return False
    bad = (o["ws_ms"].astype(float) == 0) | o["variable"].astype(bool)
    return bool(bad.sum() > len(o) / 2)


def wind_sample(hourly: pd.DataFrame, t_utc, obs: pd.DataFrame | None = None) -> dict:
    """The two-hour wind behind a complaint, or the reason there is no answer."""
    hours = wind_hours(t_utc)
    rows = [_hour_row(hourly, h) for h in hours]
    out = {"hours": hours, "per_hour": [{k: r[k] for k in ("hour", "ws", "wd", "n_obs", "calm", "variable")} for r in rows],
           "ws": np.nan, "wd": np.nan, "answer": False, "reason": None}
    if not all(r["present"] for r in rows):
        out["reason"] = "missing wind"
        return out
    if any(r["calm"] for r in rows) or _obs_mostly_calm(obs, hours):
        out["reason"] = "calm"
        return out
    if any(r["variable"] or np.isnan(r["wd"]) for r in rows):
        out["reason"] = "variable"
        return out
    wd = [r["wd"] for r in rows]
    ws = [r["ws"] for r in rows]
    if abs(angle_diff(wd[0], wd[1])) > SHIFT_DEG:
        out["reason"] = "shifting"
        return out
    out.update(ws=float(np.mean(ws)), wd=float(mw.vector_mean_dir(np.array(wd), np.array(ws))), answer=True)
    return out


def cone_reach_km(ws_ms: float) -> float:
    return float(np.clip(ws_ms * KM_PER_MS, REACH_MIN_KM, REACH_MAX_KM))


def classify_points(points: pd.DataFrame, lat: float, lon: float, axis_deg: float | None,
                    reach_km: float | None, radius_km: float = RADIUS_KM) -> pd.DataFrame:
    """Place each release point against the cone upwind of (lat, lon)."""
    if axis_deg is not None and reach_km is None:
        raise ValueError("reach_km is required when axis_deg is given")
    d = points.copy()
    d["km"] = mw.haversine_km(lat, lon, d["lat"].to_numpy(float), d["lon"].to_numpy(float))
    d["bearing"] = mw.bearing_deg(lat, lon, d["lat"].to_numpy(float), d["lon"].to_numpy(float))
    d = d[d["km"] <= radius_km].copy()
    if axis_deg is None:
        d["offset"] = np.nan
        status = np.full(len(d), "no answer", dtype=object)
    else:
        d["offset"] = angle_diff(d["bearing"].to_numpy(), axis_deg)
        a = d["offset"].abs().to_numpy()
        km = d["km"].to_numpy()
        inside = (a <= HALF_WIDTH) & (km <= reach_km)
        near = ((a > HALF_WIDTH) & (a <= NEAR_WIDTH) & (km <= reach_km)) | (
            (a <= HALF_WIDTH) & (km > reach_km) & (km <= NEAR_REACH_FACTOR * reach_km))
        status = np.where(inside, "inside", np.where(near, "near", "outside")).astype(object)
    # A source at the complaint location has no meaningful bearing, so the cone cannot judge it.
    status[d["km"].to_numpy() < AT_POINT_KM] = "at point"
    d["status"] = status
    return d


def facility_table(classified: pd.DataFrame) -> pd.DataFrame:
    """One row per facility, taking the best status among its release points."""
    d = classified.assign(_rank=classified["status"].map(_RANK))
    d = d.sort_values(["ai", "_rank", "km"], kind="stable")
    n_rp = d.groupby("ai", sort=False)["rp_id"].size().rename("n_rp")
    best = d.drop_duplicates("ai", keep="first").set_index("ai").join(n_rp).reset_index()
    best["far"] = best["km"] > FAR_KM
    return best[["ai", "ai_name", "status", "km", "bearing", "offset", "rp_id", "n_rp", "far"]].reset_index(drop=True)


def cluster(df: pd.DataFrame) -> pd.Series:
    """Keep the earliest complaint of each run about one facility.

    A complaint within CLUSTER_H hours of the kept one is a repeat; the next one past that window
    starts a new run. Rows with no named facility are all kept.
    """
    keep = pd.Series(True, index=df.index)
    named = df[df["named_ai"].notna()]
    for _, g in named.groupby("named_ai"):
        last = None
        for idx, h in g["hour_utc"].sort_values().items():
            if last is not None and (h - last) <= pd.Timedelta(hours=CLUSTER_H):
                keep.loc[idx] = False
            else:
                last = h
    return keep


# --- Test C: verdict, shifted-day baseline, named position ------------------------------------

MIN_SCORED = 15
PASS_RATE = 0.70
ALPHA = 0.05
SAME_SITE_KM = 0.5
SHIFT_DAYS = range(7, 61)
BASELINE_SEED = 20261217
REDRAW = 20


def verdict(n_scored: int, hits: int, p: float) -> str:
    """PASS, FAIL or INCOMPLETE by the Test C rule in SKILL.md."""
    if n_scored < MIN_SCORED:
        return "INCOMPLETE"
    # Compared as hits*100 >= 70*n so a rate of exactly 70% (14 of 20) is never lost to float division.
    if hits * 100 >= round(PASS_RATE * 100) * n_scored and p < ALPHA:
        return "PASS"
    return "FAIL"


def _in_cone(lat: float, lon: float, named_pos, wind: dict) -> bool:
    pt = pd.DataFrame([{"lat": named_pos[0], "lon": named_pos[1], "ai": "named", "rp_id": "named"}])
    c = classify_points(pt, lat, lon, wind["wd"], cone_reach_km(wind["ws"]), radius_km=1e9)
    return bool(c["status"].iloc[0] == "inside")


def shift_table(hourly: pd.DataFrame, obs, t_utc, apex, named_pos, shifts=SHIFT_DAYS) -> dict:
    """The cone's hit for the same hours on days shifted by +-`shifts`, keyed by signed day offset.

    None marks a shifted sample with no answer (calm, shifting, variable or missing wind), which
    the baseline redraws.
    """
    t = pd.Timestamp(t_utc)
    out: dict = {}
    for s in shifts:
        for k in (-s, s):
            w = wind_sample(hourly, t + pd.Timedelta(days=k), obs)
            out[k] = _in_cone(apex[0], apex[1], named_pos, w) if w["answer"] else None
    return out


def shift_baseline(tables: list[dict], observed: float | None = None, n: int = 999,
                   seed: int = BASELINE_SEED, redraw: int = REDRAW) -> tuple[float, np.ndarray]:
    """Hit rate of `n` replicates in which every complaint gets its own shifted day.

    A complaint draws shifts uniformly from its table and redraws on None up to `redraw` times;
    one with no answer in all draws is left out of that replicate. p is the share of replicates
    with a rate at least `observed` (default: the share of tables hitting at shift 0). A
    replicate with no complaint left has no rate and counts against the complaint, so an empty
    baseline can never look significant.
    """
    if observed is None:
        observed = float(np.mean([bool(t.get(0)) for t in tables])) if tables else 0.0
    rng = np.random.default_rng(seed)
    hits = np.zeros(n)
    used = np.zeros(n)
    for tab in tables:
        vals = np.array([-1 if v is None else int(bool(v)) for v in tab.values()])
        if len(vals) == 0:
            continue
        v = vals[rng.integers(0, len(vals), size=(n, redraw))]
        ok = v >= 0
        first = ok.argmax(axis=1)
        got = ok.any(axis=1)
        pick = v[np.arange(n), first]
        hits += np.where(got, pick, 0)
        used += got
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = np.where(used > 0, hits / np.where(used > 0, used, 1), np.nan)
    p = float(np.mean(~(rates < observed)))
    return p, rates


def _ai_key(v) -> str:
    return str(v).strip().split(".")[0]


def named_position(row, points: pd.DataFrame) -> tuple[float, float, str]:
    """(lat, lon, source) of the facility a complaint names.

    The nearest ERIC release point of its AI wins, then a release point of another AI within
    500 m of the sheet's coordinates (the same site under a different AI), then the sheet's own
    EDMS or FRS coordinates. ValueError when none exists.
    """
    lat, lon = float(row["lat"]), float(row["lon"])
    ai = _ai_key(row["named_ai"]) if str(row.get("named_ai", "")).strip() else None
    pts = points[["ai", "lat", "lon"]].dropna(subset=["lat", "lon"]) if len(points) else points
    if ai and len(pts):
        mine = pts[pts["ai"].map(_ai_key) == ai]
        if len(mine):
            d = mw.haversine_km(lat, lon, mine["lat"].to_numpy(float), mine["lon"].to_numpy(float))
            r = mine.iloc[int(np.argmin(d))]
            return float(r["lat"]), float(r["lon"]), "eric-rp"
    try:
        nlat, nlon = float(row["named_lat"]), float(row["named_lon"])
    except (TypeError, ValueError, KeyError):
        raise ValueError("no release point of the named AI and no coordinates for it") from None
    if len(pts):
        other = pts[pts["ai"].map(_ai_key) != ai] if ai else pts
        if len(other):
            d = mw.haversine_km(nlat, nlon, other["lat"].to_numpy(float), other["lon"].to_numpy(float))
            i = int(np.argmin(d))
            if d[i] <= SAME_SITE_KM:
                r = other.iloc[i]
                return float(r["lat"]), float(r["lon"]), "eric-same-site"
    return nlat, nlon, str(row.get("named_coord_source", "")).strip().lower()


# --- ARL weather files ----------------------------------------------------------------------

ARL_LABEL = 50
PERIOD_H = 3
PERIODS_PER_DAY = 24 // PERIOD_H


def arl_layout(head: bytes) -> dict:
    """Record geometry of an ARL file, read from the index record that follows the 50-byte label.

    A period's size comes from its own index record because grids and level lists differ between
    archives. Offsets count from the end of the label.
    """
    if len(head) < ARL_LABEL + 108 or head[14:18] != b"INDX":
        raise ValueError("not an ARL index record")
    r = head[ARL_LABEL:].decode("latin-1")
    try:
        nx, ny, nz = int(r[93:96]), int(r[96:99]), int(r[99:102])
        lenh = int(r[104:108])
        nvar_total, p = 0, 108
        for _ in range(nz):
            nvar = int(r[p + 6:p + 8])
            nvar_total += nvar
            p += 8 + 8 * nvar
    except ValueError as e:
        raise ValueError(f"unreadable ARL index record: {e}") from e
    if p > len(r):
        raise ValueError("ARL index record runs past the bytes supplied")
    if lenh > nx * ny:
        raise ValueError("ARL index record longer than one grid record; layout not supported")
    reclen = nx * ny + ARL_LABEL
    nrec = 1 + nvar_total
    return {"nx": nx, "ny": ny, "nz": nz, "reclen": reclen, "nrec": nrec, "period_bytes": nrec * reclen}


def met_periods(start_utc, hours_back: float, step_h: int = PERIOD_H) -> list[tuple]:
    """(date, period index) pairs from floor(start - hours_back) to ceil(start), in time order."""
    start = pd.Timestamp(start_utc)
    first = (start - pd.Timedelta(hours=hours_back)).floor(f"{step_h}h")
    last = start.ceil(f"{step_h}h")
    return [(t.date(), t.hour // step_h) for t in pd.date_range(first, last, freq=f"{step_h}h")]


# --- HYSPLIT trajectories --------------------------------------------------------------------

PASS_KM = 2.0
FIRST_H = 3.0
_KM_PER_DEG = 6371.0 * np.pi / 180.0


def control_text(start_utc, lat: float, lon: float, height_m: float, hours_back: float,
                 met: list[tuple[str, str]], out_dir: str, out_name: str) -> str:
    """A HYSPLIT CONTROL file for one backward trajectory start.

    Directory lines must end in "/" or HYSPLIT concatenates them onto the file name.
    """
    t = pd.Timestamp(start_utc)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")

    def slash(d: str) -> str:
        return d if d.endswith("/") else d + "/"

    lines = [f"{t:%y %m %d %H}", "1", f"{float(lat)!r} {float(lon)!r} {float(height_m):.1f}",
             f"-{float(hours_back):g}", "0", "10000.0", str(len(met))]
    for d, name in met:
        lines += [slash(d), name]
    lines += [slash(out_dir), out_name]
    return "\n".join(lines) + "\n"


def read_tdump(text: str) -> pd.DataFrame:
    """Endpoints of every member in a HYSPLIT tdump file, one row per member and output time.

    The header is skipped by its own counts (met grids, then start points) because the grid and
    start-point blocks vary in length with the run. Two-digit years pivot at 70.
    """
    lines = text.splitlines()
    ngrids = int(lines[0].split()[0])
    i = 1 + ngrids
    nstart = int(lines[i].split()[0])
    i += 1 + nstart
    i += 1  # the diagnostic-variable line; its values trail the columns used here
    rows = []
    for ln in lines[i:]:
        f = ln.split()
        if len(f) < 12:
            continue
        yy = int(f[2])
        t = pd.Timestamp(year=(2000 + yy) if yy < 70 else (1900 + yy), month=int(f[3]), day=int(f[4]),
                         hour=int(f[5]), minute=int(f[6]), tz="UTC")
        rows.append((int(f[0]), float(f[8]), t, float(f[9]), float(f[10]), float(f[11])))
    df = pd.DataFrame(rows, columns=["member", "age_h", "time_utc", "lat", "lon", "height"])
    if df.empty:
        df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    return df


def _clip_to_window(a0: float, a1: float, lim: float) -> tuple[float, float] | None:
    """Fractions along a leg from age a0 to a1 (a0 > a1) that lie in ages [-lim, 0]."""
    if a0 == a1:
        return (0.0, 1.0) if -lim <= a0 <= 0 else None
    lo, hi = sorted(((0.0 - a0) / (a1 - a0), (-lim - a0) / (a1 - a0)))
    lo, hi = max(lo, 0.0), min(hi, 1.0)
    return (lo, hi) if lo <= hi else None


def _seg_dist_km(px, py, ax, ay, bx, by) -> np.ndarray:
    dx, dy = bx - ax, by - ay
    len2 = dx * dx + dy * dy
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.where(len2 > 0, ((px - ax) * dx + (py - ay) * dy) / len2, 0.0)
    u = np.clip(u, 0.0, 1.0)
    return np.hypot(px - (ax + u * dx), py - (ay + u * dy))


def passed_near(traj: pd.DataFrame, points: pd.DataFrame, km: float = PASS_KM,
                first_h: float = FIRST_H) -> pd.DataFrame:
    """Each point's minimum distance to any member's path between ages 0 and -first_h.

    The path is the straight legs between a member's consecutive endpoints, clipped to the age
    window, so a point beside a leg is found even when no endpoint is near it. A `run_h` column in
    `traj` (the start height of the run) is carried into `heights`, the runs that hit. Distances use
    an equirectangular projection centred on each point, which is accurate to metres at these ranges.
    """
    out = points.copy()
    n = len(out)
    out["min_km"] = np.full(n, np.inf)
    out["heights"] = [""] * n
    if n == 0:
        out["hit"] = pd.Series(dtype=bool)
        return out
    plat, plon = out["lat"].to_numpy(float), out["lon"].to_numpy(float)
    coslat = np.cos(np.radians(plat))
    by_run: dict = {}
    keys = ["run_h", "member"] if "run_h" in traj.columns else ["member"]
    for key, g in traj.groupby(keys, sort=True):
        h = key[0] if "run_h" in traj.columns else None
        g = g.sort_values("age_h", ascending=False)
        age, la, lo = g["age_h"].to_numpy(float), g["lat"].to_numpy(float), g["lon"].to_numpy(float)
        legs = [(age[k], age[k + 1], k) for k in range(len(g) - 1)] or [(age[0], age[0], 0)]
        best = np.full(n, np.inf)
        for a0, a1, k in legs:
            k1 = min(k + 1, len(g) - 1)
            span = _clip_to_window(a0, a1, first_h)
            if span is None:
                continue
            f0, f1 = span
            la0, lo0 = la[k] + f0 * (la[k1] - la[k]), lo[k] + f0 * (lo[k1] - lo[k])
            la1, lo1 = la[k] + f1 * (la[k1] - la[k]), lo[k] + f1 * (lo[k1] - lo[k])
            ax, ay = (lo0 - plon) * coslat * _KM_PER_DEG, (la0 - plat) * _KM_PER_DEG
            bx, by = (lo1 - plon) * coslat * _KM_PER_DEG, (la1 - plat) * _KM_PER_DEG
            best = np.minimum(best, _seg_dist_km(0.0, 0.0, ax, ay, bx, by))
        by_run.setdefault(h, []).append(best)
    hit_by_h: dict = {}
    for h, arrs in by_run.items():
        d = np.min(arrs, axis=0)
        out["min_km"] = np.minimum(out["min_km"].to_numpy(), d)
        hit_by_h[h] = d <= km
    out["hit"] = out["min_km"].to_numpy() <= km
    hs = sorted((h for h in hit_by_h if h is not None))
    if hs:
        out["heights"] = [",".join(f"{h:g}" for h in hs if hit_by_h[h][i]) for i in range(n)]
    out.loc[~np.isfinite(out["min_km"]), "min_km"] = np.nan
    return out


# --- Test H: decoy baseline and cone comparison -----------------------------------------------

DECOY_BAND = 0.25


def decoy_pools(complaints: list[dict], facilities_by_complaint: list[pd.DataFrame],
                band: float = DECOY_BAND) -> tuple[list[tuple[dict, np.ndarray]], int]:
    """Per complaint, the hit flags of the other facilities at a similar distance, and how many
    complaints had none.

    A decoy is any facility other than the named one whose distance from the complaint is within
    `band` of the named facility's. A complaint with no decoy is dropped rather than given a
    wider band, so the baseline never compares facilities at unlike distances.
    """
    pools, left_out = [], 0
    for c, f in zip(complaints, facilities_by_complaint):
        lo, hi = c["named_km"] * (1 - band), c["named_km"] * (1 + band)
        # The small tolerance keeps a decoy exactly on the band's edge in, whatever float error did.
        ok = (f["km"].to_numpy(float) >= lo - 1e-9) & (f["km"].to_numpy(float) <= hi + 1e-9)
        ok &= (f["ai"].map(_ai_key) != _ai_key(c["named_ai"])).to_numpy()
        hits = f["hit"].to_numpy(bool)[ok]
        if len(hits) == 0:
            left_out += 1
        else:
            pools.append((c, hits))
    return pools, left_out


def decoy_baseline(complaints: list[dict], facilities_by_complaint: list[pd.DataFrame], n: int = 999,
                   seed: int = BASELINE_SEED) -> tuple[float, np.ndarray]:
    """(p, replicate hit rates): the named facility swapped for a random decoy, n times.

    p is the fraction of replicates with at least as many hits as the real runs had. Complaints
    with no decoy are out of the observed count as well, so both sides cover the same complaints.
    """
    pools, _ = decoy_pools(complaints, facilities_by_complaint)
    if not pools:
        return 1.0, np.zeros(n)
    rng = np.random.default_rng(seed)
    reps = np.zeros(n, dtype=int)
    for _, hits in pools:
        reps += hits[rng.integers(0, len(hits), size=n)].astype(int)
    observed = sum(bool(c["hit"]) for c, _ in pools)
    return float(np.mean(reps >= observed)), reps / len(pools)


def changed_answer(cone_tab: pd.DataFrame, hys_tab: pd.DataFrame, named_ai) -> dict:
    """Whether HYSPLIT's verdict on the named facility differs from the cone's.

    Jaccard compares the AIs inside the cone with the AIs passed near; two empty lists agree.
    """
    inside = {_ai_key(a) for a in cone_tab.loc[cone_tab["status"] == "inside", "ai"]}
    passed = {_ai_key(a) for a in hys_tab.loc[hys_tab["status"] == "passed near", "ai"]}
    key = _ai_key(named_ai)
    cone_hit, hys_hit = key in inside, key in passed
    union = inside | passed
    return {"changed": cone_hit != hys_hit, "cone_hit": cone_hit, "hys_hit": hys_hit,
            "jaccard": len(inside & passed) / len(union) if union else 1.0}
