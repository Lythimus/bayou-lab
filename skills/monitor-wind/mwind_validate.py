"""Test A for monitor-wind: score the skill's statistics against openair run in R (oracle.R).

The pass rule is SKILL.md's Validation status, test A. Nothing here changes a statistic; it only
reads openair's output frames into the skill's layout and compares.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess

import numpy as np
import pandas as pd

import mwind_core as core

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-6
SURFACE_R = 0.95
SURFACE_PEAK_DEG = 10.0
SURFACE_BLANK = 0.05
PCTS = (0, 25, 50, 75, 90, 95)


def rel_ok(py, oa, tol=TOL) -> np.ndarray:
    """|py - oa| <= tol * max(1, |oa|); two missing values agree, one missing value does not."""
    py, oa = np.asarray(py, float), np.asarray(oa, float)
    both = np.isnan(py) & np.isnan(oa)
    with np.errstate(invalid="ignore"):
        close = np.abs(py - oa) <= tol * np.maximum(1.0, np.abs(oa))
    return both | close


def angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _north0(wd) -> np.ndarray:
    return np.asarray(wd, float) % 360.0


def oa_rose_cells(frame: dict) -> pd.DataFrame:
    """openair windRose $data (cumulative Interval columns, sectors labelled 30..360) as a
    sector x band table of cell percentages, sectors labelled 0..330; freqs in attrs."""
    cols = sorted((k for k in frame if k.startswith("Interval")), key=lambda k: int(k[8:]))
    cum = np.column_stack([np.asarray(frame[k], float) for k in cols])
    cells = np.diff(np.column_stack([np.zeros(len(cum)), cum]), axis=1)
    centres = _north0(frame["wd"])
    tab = pd.DataFrame(cells, index=pd.Index(centres, name="center_deg"),
                       columns=[str(i) for i in range(len(cols))]).sort_index()
    tab.attrs["freqs"] = {float(c): int(n) for c, n in zip(centres, frame["freqs"])}
    return tab


def oa_percentile_table(frame: dict, pollutant: str) -> pd.DataFrame:
    """openair percentileRose $data (each sector drawn at c-5 and c+5, plus a 0 copy of the 360
    sector) as sector x percentile, sectors 0..350; percentile 999 is the mean."""
    f = pd.DataFrame({"wd": frame["wd"], "v": frame[pollutant], "p": frame["percentile"],
                      "id": frame["id"]})
    f = f[(f["id"] % 2 == 1) & (f["wd"] != 0)]
    f["c"] = _north0(f["wd"].astype(float) + 5)
    tab = f.pivot_table(index="c", columns="p", values="v", aggfunc="first", dropna=False)
    tab = tab.rename(columns={999: "mean"})
    tab.index.name = "center_deg"
    return tab


def input_frame(inp: dict, pollutant: str) -> pd.DataFrame:
    """The oracle's input rows in the skill's layout; calm and variable are left to the rule."""
    n = len(inp["date"])
    return pd.DataFrame({
        "hour_utc": pd.to_datetime(inp["date"], utc=True),
        "ws": np.asarray(inp["ws"], float), "wd": np.asarray(inp["wd"], float),
        "value": np.asarray(inp[pollutant], float),
        "calm": np.zeros(n, bool), "variable": np.zeros(n, bool),
    })


def _item(name, kind, ok, n, diff, detail=""):
    return {"item": name, "kind": kind, "ok": bool(ok), "n": int(n),
            "max_abs_diff": None if diff is None or np.isnan(diff) else float(diff),
            "detail": detail}


def _score_rose(name, oa_frame, py: pd.DataFrame) -> list[dict]:
    oa = oa_rose_cells(oa_frame)
    out = []
    if oa.shape[1] != py.shape[1]:
        return [_item(name + " cells", "count", False, 0, None,
                      f"openair has {oa.shape[1]} bands, python {py.shape[1]}")]
    pyv = py.loc[oa.index].to_numpy(float)
    ok = rel_ok(pyv, oa.to_numpy(float))
    rest = py.drop(index=oa.index).to_numpy(float)   # sectors openair leaves out hold no hours
    diff = np.nanmax(np.abs(pyv - oa.to_numpy(float))) if pyv.size else np.nan
    out.append(_item(name + " cells", "count", ok.all() and not rest.any(), ok.size, diff,
                     f"{int((~ok).sum())} cells differ; {int((rest != 0).sum())} extra"))
    pn = py.attrs["sector_n"]
    bad = [c for c, n in oa.attrs["freqs"].items() if pn.get(c) != n]
    out.append(_item(name + " freqs", "count", not bad, len(oa.attrs["freqs"]), None,
                     f"sectors differing: {bad}" if bad else ""))
    return out


def _score_polar_freq(name, oa_frame, py: pd.DataFrame, exact: bool) -> dict:
    oa = pd.Series(np.asarray(oa_frame["weights"], float),
                   index=pd.MultiIndex.from_arrays([np.asarray(oa_frame["ws"], float),
                                                    np.asarray(oa_frame["wd"], float)]))
    p = py.set_index(["ws_bin", "wd_bin"])["value"].astype(float)
    missing, extra = oa.index.difference(p.index), p.index.difference(oa.index)
    common = oa.index.intersection(p.index)
    a, b = p.loc[common].to_numpy(), oa.loc[common].to_numpy()
    ok = (a == b) if exact else rel_ok(a, b)
    diff = float(np.max(np.abs(a - b))) if len(a) else np.nan
    return _item(name, "count", ok.all() and not len(missing) and not len(extra), len(oa), diff,
                 f"{int((~ok).sum())} bins differ; {len(missing)} missing; {len(extra)} extra")


def score_surface(oa_frame: dict, py: dict, name="surface") -> dict:
    """Pearson r over the cells openair fills, matched by index on the 201 x 201 grid, and the
    direction of the highest of those cells in each."""
    upper = float(py["upper"])
    step = 2 * upper / (core.POLAR_FINE - 1)
    u, v = np.asarray(oa_frame["u"], float), np.asarray(oa_frame["v"], float)
    z_oa = np.asarray(oa_frame["z"], float)
    keep = ~np.isnan(z_oa)
    u, v, z_oa = u[keep], v[keep], z_oa[keep]
    fi, fj = (u + upper) / step, (v + upper) / step
    i, j = np.rint(fi).astype(int), np.rint(fj).astype(int)
    resid = max(np.max(np.abs(fi - i)), np.max(np.abs(fj - j))) if len(u) else 0.0
    if resid > 1e-3 or i.min() < 0 or j.min() < 0 or max(i.max(), j.max()) >= core.POLAR_FINE:
        return {"item": name, "kind": "surface", "ok": False, "n": int(len(u)), "r": None,
                "blank_frac": None, "peak_oa_deg": None, "peak_py_deg": None,
                "peak_diff_deg": None,
                "detail": f"grids do not line up (index residual {resid:.3g}, upper {upper})"}
    z_py = np.asarray(py["z"], float)[i, j]
    blank = np.isnan(z_py)
    both = ~blank
    r = float(np.corrcoef(z_py[both], z_oa[both])[0, 1]) if both.sum() > 2 else float("nan")

    def peak(z, m):
        k = np.flatnonzero(m)[np.nanargmax(z[m])]
        return float(np.degrees(np.arctan2(u[k], v[k])) % 360.0)

    p_oa, p_py = peak(z_oa, both), peak(z_py, both)
    dpeak = angle_diff(p_oa, p_py)
    bf = float(blank.mean())
    ok = bool(r >= SURFACE_R and dpeak <= SURFACE_PEAK_DEG and bf <= SURFACE_BLANK)
    return {"item": name, "kind": "surface", "ok": ok, "n": int(len(u)), "r": r,
            "blank_frac": bf, "peak_oa_deg": p_oa, "peak_py_deg": p_py, "peak_diff_deg": dpeak,
            "detail": ""}


def score_openair(oa: dict) -> list[dict]:
    """Every test A item for one oracle run."""
    width, ws_int = float(oa["width"]), float(oa["ws_int"])
    inp = oa["input"]
    items = []
    df = input_frame(inp, "nox")
    wr = core.wind_rose(df, width, ws_breaks=tuple(np.arange(4) * ws_int), rule="openair")
    items += _score_rose("wind rose", oa["wind_rose"], wr)
    for p in ("nox", "so2"):
        dp = input_frame(inp, p)
        pr = core.pollution_rose(dp, width, rule="openair")
        ob = np.asarray(oa["pollution_breaks"][p], float)
        pb = np.asarray(pr.attrs["breaks"], float)
        bok = len(pb) - len(ob) in (0, 1) and np.allclose(pb[:len(ob)], ob, rtol=0, atol=1e-9)
        items.append(_item(f"pollution rose {p} breaks", "count", bok, len(ob), None,
                           f"openair {ob.tolist()}, python {pb.tolist()}"))
        items += _score_rose(f"pollution rose {p}", oa["pollution_rose"][p], pr)
        pc = core.percentile_rose(dp, 10, pcts=PCTS, rule="openair")
        ot = oa_percentile_table(oa["percentile_rose"][p], p)
        cols = [c for c in ot.columns]
        pv = pc.loc[ot.index, cols].to_numpy(float)
        ok = rel_ok(pv, ot.to_numpy(float))
        items.append(_item(f"percentile rose {p}", "count", ok.all() and len(ot) == 36, ok.size,
                           float(np.nanmax(np.abs(pv - ot.to_numpy(float)))),
                           f"{int((~ok).sum())} values differ; {len(ot)} sectors"))
        pf = core.polar_freq(dp, 1.0, 10, stat="mean", rule="openair")
        items.append(_score_polar_freq(f"polar freq mean {p}", oa["polar_freq"][p], pf, False))
    pf = core.polar_freq(df, 1.0, 10, stat="count", rule="openair")
    items.append(_score_polar_freq("polar freq frequency", oa["polar_freq"]["frequency"], pf,
                                   True))
    for stat in ("mean", "cpf"):
        s = core.polar_surface(df, stat=stat, pct=90, keep_calm=True)
        items.append(score_surface(oa["polar_plot"][stat], s, f"polar surface {stat} nox"))
    return items


def summary(items: list[dict]) -> dict:
    counts = [x for x in items if x["kind"] == "count"]
    surf = [x for x in items if x["kind"] == "surface"]
    return {"counts_pass": all(x["ok"] for x in counts),
            "surface_pass": all(x["ok"] for x in surf)}


# --- running R ----------------------------------------------------------------------------------

def openair_lib(r_cache: str) -> str | None:
    libs = sorted(glob.glob(os.path.join(r_cache, "openair-*")))
    return libs[-1] if libs else None


INSTALL_R = r"""
args <- commandArgs(trailingOnly = TRUE)
repos <- "https://cloud.r-project.org"
v <- available.packages(repos = repos)["openair", "Version"]
d <- file.path(args[[1]], paste0("openair-", v))
if (!dir.exists(file.path(d, "openair"))) {
  dir.create(d, recursive = TRUE, showWarnings = FALSE)
  install.packages("openair", lib = d, repos = repos, quiet = TRUE)
}
cat(d, "\n")
"""


def install_openair(r_cache: str) -> str:
    os.makedirs(r_cache, exist_ok=True)
    r = subprocess.run(["Rscript", "-e", INSTALL_R, r_cache], capture_output=True, text=True,
                       timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    return r.stdout.strip().splitlines()[-1].strip()


def run_oracle(lib: str, out_json: str, width: float, ws_int: float, seed: int | None) -> dict:
    cmd = ["Rscript", os.path.join(HERE, "oracle.R"), out_json, str(width), str(ws_int)]
    if seed is not None:
        cmd.append(str(seed))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800,
                       env={**os.environ, "R_LIBS_USER": lib})
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    with open(out_json) as fh:
        return json.load(fh)


# --- test B: Louisiana source-oriented SO2 monitors ---------------------------------------------

B_START = pd.Timestamp("2023-01-01", tz="UTC")
B_END = pd.Timestamp("2025-01-01", tz="UTC")          # exclusive: 2023-2024 is 17,544 hours
B_KM = (0.5, 20.0)
B_COVER = 0.75
B_WIND_KM = 10.0
B_PCT, B_WIDTH, B_MIN_N = 90, 30, 30


def inclusion(km: float, so2_frac: float, wind_km: float | None) -> list[str]:
    """Reasons a site fails the inclusion rule; empty when it is scored. wind_km is 0 for the
    site's own wind and None when no wind source qualifies."""
    why = []
    if not B_KM[0] <= km <= B_KM[1]:
        why.append(f"source {km:.2f} km from the monitor (rule: {B_KM[0]}-{B_KM[1]:g} km)")
    if so2_frac < B_COVER:
        why.append(f"{100 * so2_frac:.1f}% of 2023-2024 hours hold SO2 (rule: at least "
                   f"{100 * B_COVER:.0f}%)")
    if wind_km is None or wind_km > B_WIND_KM:
        why.append("no wind at the site and no ASOS station within 10 km" if wind_km is None
                   else f"nearest ASOS {wind_km:.1f} km away (rule: site wind or ASOS within "
                        f"10 km)")
    return why


def score_site(joined: pd.DataFrame, mon_lat, mon_lon, fac_lat, fac_lon,
               n_perm: int = 999) -> dict:
    """Test B's statistic for one site: CPF peak, the source's relation to it, permutation p."""
    table, thr = core.cpf(joined, B_PCT, B_WIDTH, B_MIN_N)
    peak = core.cpf_peak(table)
    brg = float(core.bearing_deg(mon_lat, mon_lon, fac_lat, fac_lon))
    if peak is None:
        return {"peak_deg": None, "bearing_deg": brg, "relation": None, "p": None,
                "threshold": thr, "pass": False, "table": table}
    rel = core.sector_relation(brg, peak, B_WIDTH)
    p = core.cpf_permutation(joined, B_PCT, B_WIDTH, B_MIN_N, n_perm=n_perm)
    ok = rel in ("lies in the peak sector", "is adjacent to the peak sector") and p < 0.05
    return {"peak_deg": int(peak), "bearing_deg": brg, "relation": rel, "p": float(p),
            "threshold": thr, "pass": bool(ok), "table": table}


def overall(passes: list[bool]) -> str:
    if len(passes) < 3:
        return "INCOMPLETE"
    return "PASS" if sum(passes) / len(passes) >= 0.8 else "FAIL"
