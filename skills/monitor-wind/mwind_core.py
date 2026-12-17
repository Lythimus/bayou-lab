"""Pure functions for monitor-wind: wind averaging, sectors, bearings and the statistics.

Every frame here is keyed on UTC hours. Directions are meteorological: the direction the wind
blows FROM, degrees clockwise from north. Nothing in this module touches the network or disk.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Below this scalar-mean speed an hour is calm and carries no usable direction.
CALM_MS = 0.5
EARTH_KM = 6371.0088


def _uv(wd_deg, ws):
    r = np.deg2rad(np.asarray(wd_deg, dtype=float))
    ws = np.asarray(ws, dtype=float)
    return ws * np.sin(r), ws * np.cos(r)


def _dir_from_uv(u, v):
    return np.rad2deg(np.arctan2(u, v)) % 360.0


def vector_mean_dir(wd_deg: np.ndarray, ws: np.ndarray | None = None) -> float:
    """Mean direction from the summed u and v components; unit vectors when `ws` is None."""
    wd = np.asarray(wd_deg, dtype=float)
    w = np.ones_like(wd) if ws is None else np.asarray(ws, dtype=float)
    ok = ~(np.isnan(wd) | np.isnan(w))
    if not ok.any():
        return float("nan")
    u, v = _uv(wd[ok], w[ok])
    su, sv = u.sum(), v.sum()
    if su == 0 and sv == 0:
        return float("nan")
    return float(_dir_from_uv(su, sv))


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dp = p2 - p1
    dl = np.deg2rad(np.asarray(lon2, dtype=float) - np.asarray(lon1, dtype=float))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial great-circle bearing from point 1 (the monitor) to point 2 (a source)."""
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dl = np.deg2rad(np.asarray(lon2, dtype=float) - np.asarray(lon1, dtype=float))
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.rad2deg(np.arctan2(x, y)) % 360.0


def sector_of(wd_deg: np.ndarray, width: float = 30.0, rule: str = "centred") -> np.ndarray:
    """Sector centre (degrees, 0 <= c < 360) for each direction; NaN stays NaN.

    "centred": sector c holds [c - w/2, c + w/2), so 0 and 360 share the north sector.
    "openair": openair's own boundary rule (see _openair_sector).
    """
    wd = np.asarray(wd_deg, dtype=float)
    if rule == "centred":
        c = (np.floor((wd + width / 2.0) / width) * width) % 360.0
    elif rule == "openair":
        c = _openair_sector(wd, width)
    else:
        raise ValueError(f"unknown sector rule {rule!r}")
    return c


def _openair_sector(wd: np.ndarray, width: float) -> np.ndarray:
    # openair rounds each direction to the nearest multiple of the width with an exact half going
    # down (15 at width 30 is north), and labels north 360; here north is 0 so that every rule
    # shares the same sector index.
    return (width * np.ceil(wd / width - 0.5)) % 360.0


def hourly_from_obs(obs: pd.DataFrame) -> pd.DataFrame:
    """Average sub-hourly observations (ASOS) into UTC hours [h, h+1).

    Speed is the scalar mean of every observation. Direction comes from the mean u and v of the
    observations that carry a direction, so it is speed-weighted. An hour is calm when its scalar
    mean speed is below CALM_MS, and variable when no non-calm observation in it has a usable
    direction (all VRB or missing).
    """
    o = obs.copy()
    o["hour_utc"] = o["time_utc"].dt.floor("h")
    o["ws_ms"] = o["ws_ms"].astype(float)
    o["wd_deg"] = o["wd_deg"].astype(float)
    has_dir = ~o["variable"].astype(bool) & o["wd_deg"].notna()
    u, v = _uv(o["wd_deg"].where(has_dir), o["ws_ms"].where(has_dir))
    o["u"], o["v"] = u, v
    o["dir_ok"] = has_dir & (o["ws_ms"] >= CALM_MS)
    g = o.groupby("hour_utc", sort=True)
    out = pd.DataFrame(
        {
            "ws": g["ws_ms"].mean(),
            "u": g["u"].sum(min_count=1),
            "v": g["v"].sum(min_count=1),
            "n_obs": g.size(),
            "n_dir": g["dir_ok"].sum(),
        }
    ).reset_index()
    out["calm"] = out["ws"] < CALM_MS
    out["variable"] = ~out["calm"] & (out["n_dir"] == 0)
    wd = _dir_from_uv(out["u"].to_numpy(), out["v"].to_numpy())
    zero = (out["u"].fillna(0) == 0) & (out["v"].fillna(0) == 0)
    out["wd"] = np.where(out["variable"] | zero | out["u"].isna(), np.nan, wd)
    return out[["hour_utc", "ws", "wd", "n_obs", "calm", "variable"]]


# --- roses, polar frequency, CPF ---------------------------------------------------------------

WS_BREAKS = (0, 2, 4, 6, 8, np.inf)


class NoData(ValueError):
    """Too few usable hours for the statistic asked for."""


def centres(width: float) -> np.ndarray:
    return np.arange(0, 360, width)


def directional(df: pd.DataFrame) -> pd.DataFrame:
    """Hours that carry a direction: not calm, not variable, direction present."""
    return df[~df["calm"].astype(bool) & ~df["variable"].astype(bool) & df["wd"].notna()]


def _band_table(sec, bands, width) -> pd.DataFrame:
    tab = pd.crosstab(sec, bands, dropna=False)
    tab = tab.reindex(index=centres(width), columns=bands.cat.categories, fill_value=0)
    tab.columns = [str(c) for c in tab.columns]
    tab.index.name = "center_deg"
    return tab


def _with_counts(tab: pd.DataFrame, df: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    tab.attrs.update(hours=int(len(df)), directional=int(len(d)),
                     calm=int(df["calm"].astype(bool).sum()),
                     variable=int((~df["calm"].astype(bool) & df["variable"].astype(bool)).sum()))
    return tab


# rule="openair" reproduces openair 3.2.0's own row handling so that test A can compare like with
# like. Read from its source, in my own words:
# - windRose / pollutionRose drop rows with no speed. Calm is a speed of exactly 0. Calm rows and
#   rows with no direction stay out of the sectors but stay in the denominator, so the cells are
#   percentages of every row with a speed. Bands are right-closed with the lowest edge excluded,
#   and the data maximum is appended as a last edge when it exceeds the last break. windRose's
#   default breaks are 0, 2, 4, 6; pollutionRose's are R's pretty(c(min, 90th percentile), 6) over
#   all rows. (openair rescales sectors when directions are whole tens and the width is not a
#   multiple of 10's rounding pattern; at widths of 10, 30, 60 ... the factor is 1, so it is not
#   reproduced.)
# - percentileRose (default width 10) drops only rows whose speed and direction are both 0, and
#   rows with no direction; speed is otherwise ignored, and missing values are skipped per sector.
# - polarFreq moves a speed of 0 to 0.0001, drops rows missing speed or direction (and the value,
#   for a statistic of it), puts speed s in bin ceiling(s / ws_int) labelled by its upper edge,
#   and directions in 10-degree sectors labelled 0..350.

def _openair_rows(df):
    f = df[df["ws"].notna()]
    calm = (f["ws"] == 0).to_numpy()
    dir_ok = ~calm & f["wd"].notna().to_numpy()
    return f, calm, dir_ok


def _openair_counts(tab, f, calm, dir_ok, sec):
    tab.attrs.update(hours=int(len(f)), directional=int(dir_ok.sum()), calm=int(calm.sum()),
                     variable=int((~calm & ~dir_ok).sum()),
                     sector_n={float(c): int((sec == c).sum()) for c in tab.index})
    return tab


def _openair_rose(df, width, column, edges) -> pd.DataFrame:
    f, calm, dir_ok = _openair_rows(df)
    if not dir_ok.any():
        raise NoData("no hour with a usable wind direction")
    x = f[column].to_numpy(float)
    edges = [float(e) for e in edges]
    mx = np.nanmax(x)
    if edges[-1] < mx:
        edges.append(float(mx))
    sec = sector_of(f["wd"].to_numpy(float)[dir_ok], width, "openair")
    bands = pd.cut(pd.Series(x[dir_ok]), edges, right=True, include_lowest=False)
    tab = _band_table(pd.Series(sec), bands, width) / len(f) * 100.0
    tab = _openair_counts(tab, f, calm, dir_ok, sec)
    tab.attrs["breaks"] = edges
    return tab


def r_pretty(lo: float, hi: float, n: int = 6) -> np.ndarray:
    """Round break points covering [lo, hi], as R's pretty() chooses them with its defaults
    (about n intervals, steps of 1, 2, 5 or 10 times a power of ten). Re-derived from R's
    documented algorithm: an interval of 1, 2 or 5 units is preferred when the raw cell size is
    within a bias of it (1.5 for 2 and 10, 2.75 for 5)."""
    h, h5 = 1.5, 0.5 + 1.5 * 1.5
    min_n = n // 3
    dx = hi - lo
    if dx == 0 and hi == 0:
        cell, small = 1.0, True
    else:
        cell = max(abs(lo), abs(hi))
        u = 1 + (1 / (1 + h) if h5 >= 1.5 * h + 0.5 else 1.5 / (1 + h5))
        small = dx < cell * u * max(1, n) * np.finfo(float).eps * 3
    if small:
        if cell > 10:
            cell = 9 + cell / 10
        cell *= 0.75
        if min_n > 1:
            cell /= min_n
    else:
        cell = dx / n if n > 1 else dx
    base = 10.0 ** np.floor(np.log10(cell))
    unit = base
    if 2 * base - cell < h * (cell - unit):
        unit = 2 * base
        if 5 * base - cell < h5 * (cell - unit):
            unit = 5 * base
            if 10 * base - cell < h * (cell - unit):
                unit = 10 * base
    eps = 1e-10
    ns, nu = np.floor(lo / unit + eps), np.ceil(hi / unit - eps)
    while ns * unit > lo + eps * unit:
        ns -= 1
    while nu * unit < hi - eps * unit:
        nu += 1
    k = int(0.5 + nu - ns)
    if k < min_n:
        k = min_n - k
        if ns >= 0:
            nu += k // 2
            ns -= k // 2 + k % 2
        else:
            ns -= k // 2
            nu += k // 2 + k % 2
    steps = np.arange(int(ns), int(nu) + 1)
    return np.round(steps * unit, 12)


def wind_rose(df, width=30, ws_breaks=None, rule="centred") -> pd.DataFrame:
    """Percent of directional hours in each sector x speed band (calm and variable hours are
    counted in attrs, not in the table, so the table sums to 100). rule="openair": see above."""
    if rule == "openair":
        return _openair_rose(df, width, "ws", ws_breaks if ws_breaks is not None else (0, 2, 4, 6))
    d = directional(df)
    if d.empty:
        raise NoData("no hour with a usable wind direction")
    bands = pd.cut(d["ws"], list(ws_breaks if ws_breaks is not None else WS_BREAKS), right=False)
    tab = _band_table(sector_of(d["wd"], width, rule), bands, width) / len(d) * 100.0
    return _with_counts(tab, df, d)


def pollution_rose(df, width=30, breaks=None, rule="centred") -> pd.DataFrame:
    """Percent of directional hours in each sector x concentration band. Values above the last
    break go in an open top band; values below the first go in the first band.
    rule="openair": see above."""
    if rule == "openair":
        if breaks is None:
            v = df["value"].to_numpy(float)
            breaks = np.unique(r_pretty(np.nanmin(v), np.nanpercentile(v, 90), 6))
        return _openair_rose(df, width, "value", breaks)
    d = directional(df)
    if d.empty:
        raise NoData("no hour with a usable wind direction")
    edges = [float(b) for b in breaks]
    if edges[-1] != np.inf:
        edges.append(np.inf)
    v = d["value"].clip(lower=edges[0])
    bands = pd.cut(v, edges, right=False)
    tab = _band_table(sector_of(d["wd"], width, rule), bands, width) / len(d) * 100.0
    return _with_counts(tab, df, d)


def percentile_rose(df, width=30, pcts=(25, 50, 75, 90, 95), rule="centred") -> pd.DataFrame:
    """Type-7 percentiles and the mean of the value per sector; n counts values present."""
    if rule == "openair":
        d = df[~((df["ws"] == 0) & (df["wd"] == 0)) & df["wd"].notna()]
    else:
        d = directional(df)
    sec = sector_of(d["wd"], width, rule)
    vals = d["value"].to_numpy(float)
    rows = {}
    for c in centres(width):
        v = vals[(sec == c) & ~np.isnan(vals)]
        rows[c] = [np.percentile(v, p) if len(v) else np.nan for p in pcts] + \
                  [v.mean() if len(v) else np.nan, len(v)]
    tab = pd.DataFrame.from_dict(rows, orient="index", columns=list(pcts) + ["mean", "n"])
    tab.index.name = "center_deg"
    tab["n"] = tab["n"].astype(int)
    if rule == "openair":
        tab.attrs.update(hours=int(len(d)))
        return tab
    return _with_counts(tab, df, d)


def polar_freq(df, ws_int=1.0, wd_width=10, stat="mean", rule="centred") -> pd.DataFrame:
    """A statistic of the value in each wind-speed x direction bin (bins that hold data only).
    Centred rule: directional hours, speed bins [k, k+1) x ws_int labelled by the lower edge.
    rule="openair": see above."""
    if rule == "openair":
        d = df.assign(ws=df["ws"].where(df["ws"] != 0, 0.0001))
        d = d.dropna(subset=["ws", "wd"] if stat == "count" else ["ws", "wd", "value"])
        ws_bin = ws_int * np.ceil(d["ws"].to_numpy(float) / ws_int)
    else:
        d = directional(df)
        ws_bin = np.floor(d["ws"].to_numpy(float) / ws_int) * ws_int
    g = pd.DataFrame({"ws_bin": ws_bin,
                      "wd_bin": sector_of(d["wd"], wd_width, rule),
                      "value": d["value"].to_numpy()}).groupby(["ws_bin", "wd_bin"])["value"]
    if stat == "count":
        out = g.size()
    elif stat in ("mean", "median", "max"):
        out = getattr(g, stat)()
    else:
        raise ValueError(f"unknown statistic {stat!r}")
    return out.rename("value").reset_index()


def cpf(df, pct=90, width=30, min_n=30, rule="centred") -> tuple[pd.DataFrame, float]:
    """Conditional probability function by sector (Ashbaugh et al. 1985).

    The threshold is the pct-th percentile of the value over all non-calm hours. n counts the
    directional hours in a sector, m those at or above the threshold, CPF = m/n. A sector with
    n < min_n is reported but never eligible to be the peak.
    """
    nc = df[~df["calm"].astype(bool)]
    if nc.empty:
        raise NoData("no non-calm hours")
    thr = float(np.percentile(nc["value"].to_numpy(), pct))
    d = directional(df)
    sec = pd.Series(sector_of(d["wd"], width, rule), index=d.index)
    hi = d["value"] >= thr
    n = sec.value_counts().reindex(centres(width), fill_value=0)
    m = sec[hi].value_counts().reindex(centres(width), fill_value=0)
    table = pd.DataFrame({"center_deg": centres(width).astype(int), "n": n.to_numpy(),
                          "m": m.to_numpy()})
    with np.errstate(invalid="ignore", divide="ignore"):
        table["cpf"] = np.where(table["n"] > 0, table["m"] / table["n"], np.nan)
    table["eligible"] = table["n"] >= min_n
    table.attrs.update(threshold=thr, pct=pct, width=width, min_n=min_n,
                       hours=int(len(df)), noncalm=int(len(nc)), directional=int(len(d)),
                       calm=int(df["calm"].astype(bool).sum()),
                       variable=int((~df["calm"].astype(bool) & df["variable"].astype(bool)).sum()))
    return table, thr


def cpf_peak(table: pd.DataFrame) -> int | None:
    e = table[table["eligible"]]
    if e.empty:
        return None
    best = e.sort_values(["cpf", "n"], ascending=[False, False]).iloc[0]
    return int(best["center_deg"])


def sector_relation(bearing: float, peak: int, width: float = 30) -> str:
    """Where a bearing falls relative to the peak sector, in the words reports use."""
    c = float(sector_of(np.array([bearing]), width)[0])
    diff = abs((c - peak + 180) % 360 - 180)
    if diff < 1e-9:
        return "lies in the peak sector"
    if abs(diff - width) < 1e-9:
        return "is adjacent to the peak sector"
    return "is outside the peak sector"


def _max_cpf_shifted(value, sec, calm, wind_ok, k, pct, n_sec, min_n):
    s = np.roll(sec, k)
    c = np.roll(calm, k)
    w = np.roll(wind_ok, k)
    valid = ~np.isnan(value) & w
    nc = valid & ~c
    if not nc.any():
        return -np.inf
    thr = np.percentile(value[nc], pct)
    dmask = nc & (s >= 0)
    n = np.bincount(s[dmask], minlength=n_sec)
    m = np.bincount(s[dmask & (value >= thr)], minlength=n_sec)
    ok = n >= min_n
    if not ok.any():
        return -np.inf
    return float((m[ok] / n[ok]).max())


def cpf_permutation(df, pct=90, width=30, min_n=30, n_perm=999, min_shift_h=168,
                    seed=20261216, rule="centred", step_h: float = 1,
                    info: dict | None = None) -> float:
    """p for the observed maximum eligible CPF against circular shifts of the wind.

    The joined hours are laid on a complete hourly index (gaps stay empty), then the wind columns
    are rolled against the value by at least min_shift_h hours so that each shift breaks the
    pairing while keeping both series' own persistence and seasonality.

    A shift after which no sector has min_n hours gives no statistic (on a 1-in-3-day schedule,
    most shifts put every value on a day without wind). Such shifts are left out of p entirely,
    and shifts are drawn until n_perm usable ones are found or 20 x n_perm have been tried.
    `info`, if given, receives n_used and n_drawn.
    """
    f = df.set_index("hour_utc").sort_index()
    idx = pd.date_range(f.index.min(), f.index.max(), freq=pd.Timedelta(hours=step_h))
    f = f.reindex(idx)
    N = len(f)
    # Multi-hour samples shift by whole samples, never less than min_shift_h.
    min_shift = int(np.ceil(min_shift_h / step_h))
    if N < 2 * min_shift + 1:
        raise NoData(f"{N} steps span too short for shifts of at least {min_shift_h} h")
    value = f["value"].to_numpy(dtype=float)
    wind_ok = f["ws"].notna().to_numpy()
    calm = f["calm"].eq(True).to_numpy()
    var = f["variable"].eq(True).to_numpy()
    secdeg = sector_of(f["wd"].to_numpy(dtype=float), width, rule)
    n_sec = len(centres(width))
    sec = np.where(np.isnan(secdeg) | var | calm, -1, np.nan_to_num(secdeg) / width).astype(int)
    obs = _max_cpf_shifted(value, sec, calm, wind_ok, 0, pct, n_sec, min_n)
    if obs == -np.inf:
        raise NoData("no sector has enough hours for CPF")
    rng = np.random.default_rng(seed)
    ge = used = drawn = 0
    while used < n_perm and drawn < 20 * n_perm:
        ks = rng.integers(min_shift, N - min_shift + 1, n_perm)
        for k in ks:
            drawn += 1
            v = _max_cpf_shifted(value, sec, calm, wind_ok, int(k), pct, n_sec, min_n)
            if v == -np.inf:
                continue
            used += 1
            ge += v >= obs
            if used == n_perm:
                break
    if info is not None:
        info.update(n_used=used, n_drawn=drawn)
    if used == 0:
        raise NoData("no shift of the wind leaves a sector with enough hours; no permutation p")
    return (1 + ge) / (1 + used)


def sample_sectors(wind_hourly: pd.DataFrame, samples: pd.DataFrame, width=30, min_frac=0.5,
                   min_cover=0.75, rule="centred") -> pd.DataFrame:
    """Fraction of each sample's directional wind hours in each sector, and its dominant sector.

    A sample [start_utc, end_utc) is labelled with a sector when that sector alone holds at
    least min_frac of the directional hours and directional hours cover at least min_cover of
    the period. Calm and variable hours carry no direction, so they count against coverage; a
    tie for the top sector is `mixed`.
    """
    w = wind_hourly.sort_values("hour_utc").drop_duplicates("hour_utc")
    # nanoseconds on both sides: pandas 3 keeps whatever unit the data came in (often us),
    # while Timestamp.value is always ns
    t = pd.DatetimeIndex(w["hour_utc"]).as_unit("ns").asi8
    calm = w["calm"].astype(bool).to_numpy()
    var = (~calm) & w["variable"].astype(bool).to_numpy()
    secdeg = sector_of(w["wd"].to_numpy(dtype=float), width, rule)
    dirok = ~calm & ~var & ~np.isnan(secdeg)
    cs = centres(width)
    rows = []
    for st, en in zip(samples["start_utc"], samples["end_utc"]):
        n_hours = int(round((en - st) / pd.Timedelta(hours=1)))
        i0 = np.searchsorted(t, pd.Timestamp(st).as_unit("ns").value, "left")
        i1 = np.searchsorted(t, pd.Timestamp(en).as_unit("ns").value, "left")
        d = dirok[i0:i1]
        sec = secdeg[i0:i1][d]
        valid = int(d.sum())
        r = {"n_hours": n_hours, "valid_hours": valid, "calm_hours": int(calm[i0:i1].sum()),
             "variable_hours": int(var[i0:i1].sum())}
        fr = np.array([(sec == c).sum() / valid if valid else 0.0 for c in cs])
        for c, x in zip(cs, fr):
            r[f"frac_{int(c)}"] = round(float(x), 6)
        top = fr.max() if valid else 0.0
        unique_top = (fr == top).sum() == 1
        ok = valid and n_hours and valid / n_hours >= min_cover and top >= min_frac and unique_top
        r["dominant"] = str(int(cs[fr.argmax()])) if ok else "mixed"
        rows.append(r)
    return pd.DataFrame(rows, index=samples.index)


# --- smoothed polar surface (bivariate polar plot, CBPF) ----------------------------------------
#
# How openair 3.2.0's polarPlot builds its surface, described from reading its source (none of
# its code is used here):
# - Rows missing direction, speed or the pollutant are dropped; calm hours are kept.
# - Direction bin width is 10 degrees when every direction is a multiple of 10, otherwise 5.
#   Each direction is first rounded to the nearest multiple of the width (an exact half rounds
#   down), then placed in right-closed bins (0,w], (w,2w], ... with the first bin also taking 0.
#   So a rounded 0 shares the first bin with w, and the bins are labelled w, 2w, ..., 360.
# - Speed is cut into 30 right-closed bins over [0, max speed], but bin i is placed at the i-th
#   of 30 evenly spaced speeds from the minimum to the maximum speed, not at its midpoint.
# - The statistic is taken per bin (mean; for CPF, the share of the bin's values strictly above
#   the percentile of all kept values, type-7 quantile). Bins holding 1, 2 or 3 values get
#   weights 0.25, 0.5, 0.75; others 1. Bins with fewer than min.bin (default 1) values are empty.
# - The fit is mgcv's gam of sqrt(statistic) on a thin-plate smooth s(u, v, k = 100) with those
#   weights (smoothing chosen by mgcv's default GCV), at u = ws sin(wd), v = ws cos(wd). The
#   prediction is squared back.
# - It is predicted on a 51 x 51 grid over [-upper, upper] in u and v (upper = max speed),
#   bilinearly interpolated to 201 x 201, and a 201-grid cell is blanked when it lies more than
#   0.05 from the nearest non-empty bin centre after scaling the grid to the unit square
#   (mgcv::exclude.too.far).
#
# Here the gam is replaced by a full-rank thin-plate spline (scipy RBFInterpolator,
# thin_plate_spline, degree 1) whose smoothing is chosen by weighted GCV over
# np.logspace(-3, 3, 25). That choice was fixed before test A was run, not tuned to it.

POLAR_WS_BINS = 30
POLAR_GRID = 51
POLAR_FINE = 201
POLAR_EXCLUDE = 0.05
POLAR_LAMS = np.logspace(-3, 3, 25)


def polar_wd_width(wd) -> int:
    w = np.asarray(wd, dtype=float)
    w = w[~np.isnan(w)]
    return 10 if len(w) and np.all(w % 10 == 0) else 5


def polar_bins(df, stat="mean", pct=90, wd_width=None, keep_calm=False, min_bin=1) -> pd.DataFrame:
    """Per-bin statistic on openair's speed x direction bins: u, v, ws, wd, value, n, weight."""
    d = df.dropna(subset=["wd", "ws", "value"])
    if not keep_calm:
        d = d[~d["calm"].astype(bool) & ~d["variable"].astype(bool)]
    if d.empty:
        raise NoData("no hours with wind speed, direction and a value")
    w = wd_width or polar_wd_width(d["wd"])
    wdv, wsv, val = d["wd"].to_numpy(float), d["ws"].to_numpy(float), d["value"].to_numpy(float)
    r = w * np.ceil(wdv / w - 0.5)
    wd_i = np.clip(np.ceil(r / w).astype(int) - 1, 0, int(360 / w) - 1)  # (0,w] -> 0, 0 -> 0
    mx, mn = wsv.max(), wsv.min()
    edges = np.linspace(0, mx, POLAR_WS_BINS + 1)
    ws_i = np.clip(np.searchsorted(edges, wsv, side="left") - 1, 0, POLAR_WS_BINS - 1)
    thr = float(np.percentile(val, pct)) if stat == "cpf" else None
    g = pd.DataFrame({"wi": ws_i, "di": wd_i, "v": val}).groupby(["wi", "di"])["v"]
    if stat == "mean":
        s = g.mean()
    elif stat == "cpf":
        s = g.apply(lambda x: float((x > thr).sum()) / len(x))
    elif stat == "count":
        s = g.size().astype(float)
    elif stat in ("median", "max"):
        s = getattr(g, stat)()
    else:
        raise ValueError(f"unknown statistic {stat!r}")
    n = g.size()
    out = pd.DataFrame({"value": s, "n": n}).reset_index()
    out = out[out["n"] >= min_bin]
    ws_seq = np.linspace(mn, mx, POLAR_WS_BINS)
    out["ws"] = ws_seq[out["wi"]]
    out["wd"] = (out["di"] + 1) * w
    rad = np.deg2rad(out["wd"].to_numpy(float))
    out["u"] = out["ws"] * np.sin(rad)
    out["v"] = out["ws"] * np.cos(rad)
    out["weight"] = np.select([out["n"] == 1, out["n"] == 2, out["n"] == 3], [0.25, 0.5, 0.75], 1.0)
    out.attrs.update(upper=float(mx), threshold=thr, wd_width=w, hours=int(len(d)))
    return out[["u", "v", "ws", "wd", "value", "n", "weight"]].reset_index(drop=True)


def _tps_gcv(xy: np.ndarray, y: np.ndarray, w: np.ndarray, lams=POLAR_LAMS):
    """Weighted GCV score of a thin-plate spline (degree-1 polynomial) for each smoothing value.

    With K the r^2 log r kernel, P = [1, x, y] and Q2 an orthonormal basis of P's complement,
    the generalised eigenproblem (Q2' K Q2) V = (Q2' W^-1 Q2) V diag(e) gives, for smoothing L,
    n - trace(hat) = L * sum 1/(e + L) and weighted RSS = L^2 * sum (z / (e + L))^2 with
    z = V' Q2' y. One decomposition serves every L.
    """
    from scipy.linalg import eigh, qr
    from scipy.spatial.distance import cdist

    n = len(y)
    r = cdist(xy, xy)
    with np.errstate(divide="ignore", invalid="ignore"):
        K = np.where(r > 0, r ** 2 * np.log(r), 0.0)
    P = np.column_stack([np.ones(n), xy])
    Q, _ = qr(P, mode="full")
    Q2 = Q[:, P.shape[1]:]
    M = Q2.T @ K @ Q2
    B = Q2.T @ (Q2 / w[:, None])
    e, V = eigh((M + M.T) / 2, (B + B.T) / 2)
    z = V.T @ (Q2.T @ y)
    scores = []
    for lam in lams:
        resid_df = lam * np.sum(1.0 / (e + lam))
        wrss = lam ** 2 * np.sum((z / (e + lam)) ** 2)
        scores.append(n * wrss / resid_df ** 2)
    return np.asarray(scores)


def _too_far(gu, gv, du, dv, dist):
    """Grid cells farther than `dist` from every data point, on the grid scaled to a unit square."""
    from scipy.spatial import cKDTree

    def scale(g, d):
        lo, span = g.min(), g.max() - g.min()
        return (g - lo) / span, (d - lo) / span

    g1, d1 = scale(gu, du)
    g2, d2 = scale(gv, dv)
    dd, _ = cKDTree(np.column_stack([d1, d2])).query(np.column_stack([g1, g2]))
    return dd > dist


def polar_surface(df, stat="mean", pct=90, wd_width=None, keep_calm=False, lams=POLAR_LAMS) -> dict:
    """Smoothed surface of a statistic over wind speed and direction (openair-style polarPlot).

    Returns grid_u, grid_v, z (201 x 201, NaN where too far from data), bins, lam, gcv.
    """
    from scipy.interpolate import RBFInterpolator, RegularGridInterpolator

    b = polar_bins(df, stat, pct, wd_width, keep_calm)
    if len(b) < 10:
        raise NoData(f"only {len(b)} speed x direction bins hold data; too few to smooth")
    upper = b.attrs["upper"]
    xy = b[["u", "v"]].to_numpy(float)
    positive = bool((b["value"] >= 0).all())
    y = np.sqrt(b["value"].to_numpy(float)) if positive else b["value"].to_numpy(float)
    w = b["weight"].to_numpy(float)
    gcv = _tps_gcv(xy, y, w, lams)
    lam = float(lams[int(np.argmin(gcv))])
    f = RBFInterpolator(xy, y, kernel="thin_plate_spline", degree=1, smoothing=lam / w)
    g = np.linspace(-upper, upper, POLAR_GRID)
    gu, gv = np.meshgrid(g, g, indexing="ij")
    pred = f(np.column_stack([gu.ravel(), gv.ravel()])).reshape(gu.shape)
    fine = np.linspace(-upper, upper, POLAR_FINE)
    fu, fv = np.meshgrid(fine, fine, indexing="ij")
    z = RegularGridInterpolator((g, g), pred)(np.column_stack([fu.ravel(), fv.ravel()]))
    if positive:
        z = z ** 2
    if stat == "cpf":
        z = np.clip(z, 0.0, 1.0)
    far = _too_far(fu.ravel(), fv.ravel(), xy[:, 0], xy[:, 1], POLAR_EXCLUDE)
    z[far] = np.nan
    return {"grid_u": fu, "grid_v": fv, "z": z.reshape(fu.shape), "bins": b, "lam": lam,
            "gcv": dict(zip(map(float, lams), map(float, gcv))),
            "lam_at_edge": lam in (float(lams[0]), float(lams[-1])),
            "threshold": b.attrs["threshold"], "upper": upper}
