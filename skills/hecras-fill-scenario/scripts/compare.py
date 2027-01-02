"""Fill against control, cell by cell. Writes compare.json and PNG maps to output_dir.

Usage: python compare.py config.json
Stops without results if either run fails the quality checks or the fill is not in place.
"""
import json
import sys

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.path import Path as MplPath
from rasterio.warp import transform
from scipy.spatial import cKDTree
from shapely.geometry import Point

import common as c
from build_case import footprint

THRESHOLDS = (0.05, 0.1, 0.25, 0.5, 1.0)
WET = 0.1  # ft of depth at a cell's lowest point; this overstates the wet part of a cell
COVERED = 0.1  # ft the lowest point of a cell outside the outline must move to count as filled over
LEFT_OUT = "#e3b505"
DIRECTIONS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def check_runs(cfg):
    for case in c.CASES:
        solution, error, _ = c.quality(cfg.results(case))
        print(f"{case}: {solution}; volume error {error} %")
        if solution != "Unsteady Finished Successfully" or error is None or abs(error) > 1:
            raise SystemExit(f"{case} run is not usable. Do not report numbers; run diagnose.py.")


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    cfg = c.Config(sys.argv[1])
    check_runs(cfg)
    outline = cfg.outline()
    base = c.cells(cfg.geometry("control"), cfg.results("control"))
    fill = c.cells(cfg.geometry("fill"), cfg.results("fill"))

    keys = ("name", "xy", "acres", "low0", "low1", "wse0", "wse1")
    columns = {k: [] for k in keys}
    for name, b in base.items():
        f = fill[name]
        if not np.array_equal(b["xy"], f["xy"]):
            raise SystemExit(f"cell centers differ in {name}; the cases do not share a mesh")
        for key, value in zip(keys, (np.full(len(b["wse"]), name), b["xy"], b["acres"], b["low"],
                                     f["low"], b["wse"], f["wse"])):
            columns[key].append(value)
    d = {k: np.concatenate(v) for k, v in columns.items()}

    inside = MplPath(np.array(outline.exterior.coords)).contains_points(d["xy"])
    # Guard: a run can pass the volume check while large cells still sit on the old ground.
    core_area = footprint(cfg, outline).buffer(-300)
    core = np.array([bool(i) and core_area.contains(Point(p)) for i, p in zip(inside, d["xy"])])
    unfilled = int((d["low1"][core] < cfg.pad - 0.1).sum())
    print(f"cells 300 ft inside the fill: {int(core.sum())}; not at pad height: {unfilled}")
    if unfilled:
        raise SystemExit("the fill is not in place in the model's cells. Do not report numbers.")
    if not core.any():
        print("WARNING: no cells 300 ft inside the fill; check cell elevations by hand")

    valid = np.all([np.isfinite(d[k]) for k in ("wse0", "wse1", "low0", "low1")], axis=0)
    # A cell that loses its low ground to the edge of the fill holds rain on the pad, not the flood
    # beside it. HEC-RAS interpolates low points, so a tiny shift does not mean that.
    covered = valid & ~inside & (np.abs(d["low1"] - d["low0"]) > COVERED)
    depth0, depth1 = d["wse0"] - d["low0"], d["wse1"] - d["low1"]
    outside = valid & ~inside & ~covered
    wet = outside & ((depth0 > WET) | (depth1 > WET))
    rise = d["wse1"] - d["wse0"]
    distance = np.array([outline.distance(Point(p)) if w else np.nan for p, w in zip(d["xy"], wet)])
    already = depth0 > 0.5

    def acres(mask):
        return round(float(d["acres"][mask].sum()), 1)

    def table(mask):
        row = {"acres_wet": acres(mask)}
        for t in THRESHOLDS:
            row[f"rise_over_{t}"] = acres(mask & (rise > t))
            row[f"rise_over_{t}_already_over_0.5ft_deep"] = acres(mask & (rise > t) & already)
            row[f"fall_over_{t}"] = acres(mask & (rise < -t))
        if mask.any():
            row["max_rise_ft"] = round(float(rise[mask].max()), 3)
            row["max_fall_ft"] = round(float(-rise[mask].min()), 3)
            row["mean_change_ft"] = round(float(np.average(rise[mask], weights=d["acres"][mask])), 4)
        return row

    center = np.array(outline.centroid.coords[0])
    delta = d["xy"] - center
    sector = ((np.degrees(np.arctan2(delta[:, 0], delta[:, 1])) % 360 + 22.5) // 45).astype(int) % 8

    report = {
        "surroundings": table(wet),
        "by_2d_area": {n: table(wet & (d["name"] == n)) for n in base},
        "by_distance_ft": {f"{a}-{b}": table(wet & (distance >= a) & (distance < b)) for a, b in
                           ((0, 200), (200, 1000), (1000, 2500), (2500, 5000), (5000, 1e9))},
        "by_direction_within_2500ft": {
            n: table(wet & (sector == i) & (distance < 2500)) for i, n in enumerate(DIRECTIONS)},
        "left_out_beside_fill": {
            "cells": int(covered.sum()), "acres": acres(covered),
            "note": f"outside the outline, but the lowest point moved over {COVERED} ft; not in any figure here"},
        "newly_deeper_than_0.5ft_acres": acres(outside & ~already & (depth1 > 0.5)),
        "no_longer_deeper_than_0.5ft_acres": acres(outside & already & (depth1 <= 0.5)),
    }
    if wet.any():
        with rasterio.open((cfg.case_dir("control") / cfg.terrain_hdf).parent / cfg.terrain_tif) as r:
            crs = r.crs
        i = int(np.flatnonzero(wet)[np.argmax(rise[wet])])
        lon, lat = transform(crs, "OGC:CRS84", [d["xy"][i, 0]], [d["xy"][i, 1]])
        report["largest_rise"] = {
            "ft": round(float(rise[i]), 3), "area": str(d["name"][i]),
            "lat_lon": [round(lat[0], 5), round(lon[0], 5)],
            "ft_from_outline": round(float(distance[i])),
            "note": "check diagnose.py: an isolated rise at a struggling solver cell is noise"}
    (cfg.out / "compare.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    draw(cfg, d, outline, np.where(wet, rise, 0.0), covered)


def draw(cfg, d, outline, value, covered):
    """Change in max WSE, each pixel taking its nearest cell."""
    with h5py.File(cfg.geometry("control"), "r") as f:
        rings = [f[f"{c.AREAS}/{c.text(r['Name'])}/Perimeter"][:] for r in f[f"{c.AREAS}/Attributes"][:]]
    tree = cKDTree(d["xy"])
    edges = [-100, -0.5, -0.25, -0.1, -0.05, 0.05, 0.1, 0.25, 0.5, 100]
    colors = ["#0d366b", "#256abf", "#5598e7", "#b7d3f6", "#eeede9", "#f6c5b7", "#e88a6f", "#d03b3b", "#7a1515"]
    labels = ["over 0.5 ft lower", "0.25 to 0.5 lower", "0.1 to 0.25 lower", "0.05 to 0.1 lower",
              "within 0.05 ft, or dry", "0.05 to 0.1 higher", "0.1 to 0.25 higher", "0.25 to 0.5 higher",
              "over 0.5 ft higher"]
    ring = np.array(outline.exterior.coords)
    everything = np.vstack(rings)
    x0, y0, x1, y1 = outline.bounds
    views = {"near": (x0 - 4000, y0 - 4000, x1 + 4000, y1 + 4000),
             "whole": (*everything.min(0), *everything.max(0))}
    for label, (left, bottom, right, top) in views.items():
        step = max(right - left, top - bottom) / 1800
        gx, gy = np.meshgrid(np.arange(left, right, step), np.arange(top, bottom, -step))
        points = np.c_[gx.ravel(), gy.ravel()]
        modeled = np.zeros(len(points), bool)
        for r in rings:
            modeled |= MplPath(r).contains_points(points)
        _, nearest = tree.query(points)
        image = np.ma.masked_where(~modeled, value[nearest]).reshape(gx.shape)
        figure, ax = plt.subplots(figsize=(13, 10))
        cmap = ListedColormap(colors)
        ax.imshow(image, extent=(left, right, bottom, top), cmap=cmap,
                  norm=BoundaryNorm(edges, cmap.N), interpolation="nearest")
        if covered.any():
            left_out = np.ma.masked_where(~(modeled & covered[nearest]), np.ones(len(points))).reshape(gx.shape)
            ax.imshow(left_out, extent=(left, right, bottom, top), cmap=ListedColormap([LEFT_OUT]),
                      interpolation="nearest")
        ax.fill(ring[:, 0], ring[:, 1], facecolor="#8a8984", edgecolor="black", lw=1.2)
        ax.set_xlim(left, right)
        ax.set_ylim(bottom, top)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        length = 2000 if label == "near" else 5000
        sx, sy = left + 0.03 * (right - left), bottom + 0.03 * (top - bottom)
        ax.plot([sx, sx + length], [sy, sy], color="black", lw=3)
        ax.text(sx, sy + 0.012 * (top - bottom), f"{length:,} ft", fontsize=9)
        handles = [Patch(color=col, label=lab) for col, lab in zip(colors, labels)][::-1]
        if covered.any():
            handles.append(Patch(color=LEFT_OUT, label="partly filled, left out"))
        handles.append(Patch(facecolor="#8a8984", edgecolor="black", label=f"fill to {cfg.pad:g} ft"))
        ax.legend(handles=handles, title="Peak water level, fill vs control",
                  loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        ax.set_title(f"Plan {cfg.plan}: change in peak water level", loc="left", fontsize=14)
        figure.text(0.01, 0.01, cfg.note, fontsize=8)
        figure.savefig(cfg.out / f"change_{label}.png", dpi=170, bbox_inches="tight")
        plt.close(figure)


if __name__ == "__main__":
    main()
