"""Change at a monitor across a date, against control monitors, with limits from placebo errors.

Arrays in, numbers out: no file or network access. Changes are natural logs of after/before.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_SLOTS = 9
# Hours a month needs on each side, from all winds and from one wind sector.
ALL_HOURS, SECTOR_HOURS = 500, 20
# Sector hours needed on each side in all. Controls are read at the target's hours and miss some.
SECTOR_TARGET, SECTOR_CONTROL = 500, 375


class Refused(Exception):
    """The data cannot support an estimate."""


def slots(local: pd.Series, date) -> tuple[np.ndarray, np.ndarray]:
    """Month slot 0-11 on its own side of the date (-1 outside the window), and whether it is after.

    Each edge is counted from the date itself: stepping from one edge to the next would drift off
    the 29th-31st after a short month.
    """
    d = pd.Timestamp(date)
    edges = np.array([d + pd.DateOffset(months=k) for k in range(-12, 13)], dtype="datetime64[ns]")
    i = np.searchsorted(edges, np.asarray(local, dtype="datetime64[ns]"), side="right") - 1
    inside = (i >= 0) & (i < 24)
    return np.where(inside, i % 12, -1), inside & (i >= 12)


def matched(slot, after, min_hours: int) -> np.ndarray:
    """Rows in a slot that has enough hours on both sides, so a missing month is not a change."""
    slot, after = np.asarray(slot), np.asarray(after, bool)
    n = [np.bincount(slot[(slot >= 0) & (after == side)], minlength=12) for side in (False, True)]
    good = (n[0] >= min_hours) & (n[1] >= min_hours)
    return (slot >= 0) & good[slot]


def quasi_fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Log-link coefficients with variance proportional to the mean.

    Quasi-likelihood, because monitors report hours at or below zero, which a Poisson likelihood does not
    allow. This variance also makes fitted and observed totals agree on each side of the date, so an uneven
    cut is read as the change in the total.
    """
    mean = y.mean() if len(y) else np.nan
    if not mean > 0:
        raise Refused("the mean is not positive")
    beta = np.linalg.lstsq(X, np.full(len(y), np.log(mean)), rcond=None)[0]
    for _ in range(100):
        eta = X @ beta
        mu = np.exp(eta)
        Xw = X * mu[:, None]
        new = np.linalg.lstsq(Xw.T @ X, Xw.T @ (eta + (y - mu) / mu), rcond=None)[0]
        move = np.abs(X @ new - eta).max()
        beta = beta + (new - beta) / max(move, 1.0)
        if move < 1e-8:
            return beta
    raise Refused("the fit did not converge")


def _harmonics(angle: np.ndarray, n: int) -> list[np.ndarray]:
    return [f(k * angle) for k in range(1, n + 1) for f in (np.sin, np.cos)]


def _time_terms(local: pd.Series) -> list[np.ndarray]:
    t = local.dt
    wk = t.dayofweek.to_numpy()
    return [np.ones(len(local)), *_harmonics(2 * np.pi * t.hour.to_numpy() / 24, 4),
            *[(wk == k).astype(float) for k in range(1, 7)],
            *_harmonics(2 * np.pi * t.dayofyear.to_numpy() / 365.25, 2)]


def log_change(df: pd.DataFrame, date, min_hours: int, min_side: int = 0) -> float:
    """Log of after/before for one monitor, 12 months each side, season and time of day removed."""
    df = df.dropna(subset=["value"])
    slot, after = slots(df["local"], date)
    keep = matched(slot, after, min_hours)
    n = len(np.unique(slot[keep]))
    if n < MIN_SLOTS:
        raise Refused(f"{n} of 12 months have {min_hours} hours on both sides; {MIN_SLOTS} are needed")
    df, after = df[keep], after[keep]
    if min(after.sum(), (~after).sum()) < min_side:
        raise Refused(f"{(~after).sum()} hours before and {after.sum()} after; {min_side} are needed on each side")
    y = df["value"].to_numpy(float)
    if not (y[after].sum() > 0 and y[~after].sum() > 0):
        raise Refused("one side's total is not positive")
    return float(quasi_fit(np.column_stack([*_time_terms(df["local"]), after]), y)[-1])


def method_codes(df: pd.DataFrame, date) -> list[str]:
    """Instrument codes used in the window; empty if the data carry none."""
    if "mc" not in df:
        return []
    return sorted(df.loc[slots(df["local"], date)[0] >= 0, "mc"].dropna().unique())


def eligible(df: pd.DataFrame, date, min_hours: int) -> bool:
    """Enough matching months, and no change of instrument, which makes a step of its own."""
    slot, after = slots(df["local"], date)
    keep = matched(slot, after, min_hours)
    return len(np.unique(slot[keep])) >= MIN_SLOTS and len(method_codes(df, date)) <= 1


def one_poc(ids) -> list[str]:
    """The lowest-numbered monitor at each site, so that a site counts once among the controls."""
    best = {}
    for i in sorted(ids, key=lambda i: (i.rsplit("-", 1)[0], int(i.rsplit("-", 1)[1]))):
        best.setdefault(i.rsplit("-", 1)[0], i)
    return list(best.values())


def km(lat, lon, lats, lons) -> np.ndarray:
    a, b, c, d = (np.radians(np.asarray(v, float)) for v in (lat, lon, lats, lons))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(h))


def adjust(target: float, controls: list[float], min_controls: int) -> float:
    """The target's change beyond the median change at its controls."""
    if len(controls) < min_controls:
        raise Refused(f"{len(controls)} usable control monitors; {min_controls} are needed")
    return float(target - np.median(controls))


def wquantile(x, w, q: float) -> float:
    """First of the sorted x at which the cumulative share of weight reaches q."""
    share = np.cumsum(w) / np.sum(w)
    # The last share can fall just short of 1 in floating point.
    return float(np.asarray(x)[min(np.searchsorted(share, q - 1e-12), len(share) - 1)])


def limits(err: pd.DataFrame) -> tuple[float, float]:
    """5th and 95th percentiles of placebo errors, each monitor counting once however many dates."""
    e = err.sort_values("err")
    w = 1.0 / e.groupby("monitor")["err"].transform("size").to_numpy()
    x = e["err"].to_numpy(float)
    return wquantile(x, w, 0.05), wquantile(x, w, 0.95)


def interval(est: float, lim: tuple[float, float]) -> tuple[float, float, float]:
    """Ratio and its 90% interval: an error at the high limit means the truth is lower, so they swap."""
    return float(np.exp(est)), float(np.exp(est - lim[1])), float(np.exp(est - lim[0]))


def plume_cut(value, hit, ctl_median) -> np.ndarray:
    """Halve only the part above the controls' median; hours without a control median stay as they are."""
    value, med = np.asarray(value, float), np.asarray(ctl_median, float)
    extra = np.clip(np.where(np.isnan(med), 0.0, value - med), 0, None)
    return np.where(np.asarray(hit, bool), value - 0.5 * extra, value)
