"""Inspect an outline, or build the control or fill copy of a project.

Usage: python build_case.py config.json inspect|control|fill

The source project is only read. Each case is a new folder under output_dir.
"""
import json
import re
import shutil
import sys

import h5py
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window
from ras_commander.terrain import RasTerrain
from shapely.geometry import mapping
from shapely.ops import unary_union

import common as c


def footprint(cfg, outline):
    """The outline less a setback around structures whose openings must stay clear."""
    if not cfg.setback_from:
        return outline
    lines = c.connections(cfg.geometry_hdf)
    return outline.difference(unary_union([lines[n].buffer(cfg.setback) for n in cfg.setback_from]))


def nearby_structures(cfg, outline):
    rows = []
    for name, line in c.connections(cfg.geometry_hdf).items():
        distance = line.distance(outline)
        if distance <= cfg.setback:
            inside = line.intersection(outline).length / line.length if line.length else 0
            rows.append((name, round(inside, 2), round(distance)))
    return rows


def check_inputs(cfg, outline, source_tif):
    for path in (cfg.ras_exe, cfg.geometry_hdf, source_tif, cfg.source / cfg.terrain_hdf):
        if not path.is_file():
            raise SystemExit(f"missing: {path}")
    unknown = set(cfg.remove + cfg.keep_whole + cfg.setback_from) - set(c.connections(cfg.geometry_hdf))
    if unknown:
        raise SystemExit(f"no such connection in the geometry: {sorted(unknown)}")
    rasters = list(source_tif.parent.glob(f"{(cfg.source / cfg.terrain_hdf).stem}.*.tif"))
    if len(rasters) != 1:
        raise SystemExit(f"only single-raster terrains are supported; found {[p.name for p in rasters]}")
    with h5py.File(cfg.source / cfg.terrain_hdf, "r") as f:
        if "Modifications" in f or "Modifications" in f.get("Terrain", {}):
            raise SystemExit("the terrain has modifications that a rebuild would drop; stop")
    with rasterio.open(source_tif) as r:
        if r.crs is None or "foot" not in r.crs.linear_units.lower() and "ft" not in r.crs.linear_units.lower():
            raise SystemExit(f"these scripts assume feet; terrain units are {r.crs and r.crs.linear_units}")
        left, bottom, right, top = r.bounds
    x0, y0, x1, y1 = outline.bounds
    if x0 < left or y0 < bottom or x1 > right or y1 > top:
        raise SystemExit("outline is outside the terrain; is it in the model's coordinate system?")


def inspect(cfg, outline, source_tif):
    with rasterio.open(source_tif) as r:
        data = r.read(1)
        inside = geometry_mask([mapping(outline)], data.shape, r.transform, invert=True)
        acre = abs(r.res[0] * r.res[1]) / 43560
        ground = data[inside & (data != r.nodata)]
    low = ground[ground < cfg.pad]
    print(f"outline: {outline.area / 43560:.1f} acres")
    print("ground inside, ft (min / 5% / median / 95% / max):",
          np.percentile(ground, [0, 5, 50, 95, 100]).round(2).tolist())
    print(f"to raise: {low.size * acre:.1f} acres, {(cfg.pad - low).sum(dtype=np.float64) * acre:,.0f} acre-ft")
    print(f"structures within {cfg.setback:.0f} ft (name, share of centerline inside, distance ft):")
    for row in nearby_structures(cfg, outline):
        print("  ", row)
    with h5py.File(cfg.geometry_hdf, "r") as f:
        tables = any("Cells Volume Elevation Values" in f[f"{c.AREAS}/{n}"]
                     for n in f[c.AREAS] if isinstance(f[f"{c.AREAS}/{n}"], h5py.Group))
    print("geometry HDF already holds property tables:", tables)


def remove_connections(path, names):
    data = path.read_bytes()
    for name in names:
        starts = [m.start() for m in re.finditer(rb"(?m)^Connection=", data)]
        mine = [s for s in starts
                if data[s:data.index(b",", s)].split(b"=", 1)[1].strip() == name.encode()]
        if len(mine) != 1 or mine[0] == starts[-1]:
            raise SystemExit(f"cannot isolate connection {name!r} (the last block is not handled)")
        start, end = mine[0], starts[starts.index(mine[0]) + 1]
        foreign = [ln for ln in data[start:end].split(b"\n") if b"=" in ln and not ln.startswith(b"Conn")]
        if foreign:
            raise SystemExit(f"{name} block holds non-connection keys: {foreign[:3]}")
        data = data[:start] + data[end:]
    path.write_bytes(data)


def build(cfg, case, outline, source_tif):
    dest, stage = cfg.case_dir(case), cfg.out / f"stage-{case}"
    for folder in (dest, stage):
        if folder.exists():
            raise SystemExit(f"{folder} already exists; move it aside first")
    with h5py.File(cfg.geometry_hdf, "r") as f:
        stale = [n for n in f[c.AREAS] if isinstance(f[f"{c.AREAS}/{n}"], h5py.Group)
                 and "Cells Volume Elevation Values" in f[f"{c.AREAS}/{n}"]]
    if stale:
        raise SystemExit("geometry HDF holds property tables built from the old terrain. Set "
                         "geometry_hdf to a copy without them (see SKILL.md).")

    pad_area = footprint(cfg, outline)
    if case == "fill":
        undecided = [n for n, share, _ in nearby_structures(cfg, outline)
                     if n not in cfg.remove + cfg.keep_whole + cfg.setback_from]
        if undecided:
            raise SystemExit(f"decide what happens to these structures first: {undecided}")

    stage.mkdir(parents=True)
    # The flow HDF is kept: wind or rain grids imported from raster files exist only there, and a
    # run without them finishes normally on the wrong weather.
    shutil.copytree(cfg.source, dest, ignore=shutil.ignore_patterns(
        "*.p[0-9][0-9].hdf", "*.g[0-9][0-9].hdf", "*.computeMsgs*",
        "*.data_errors.txt", "*.bco[0-9][0-9]", "*.b[0-9][0-9]", "*.x[0-9][0-9]", "_compute_*"))
    shutil.copy2(cfg.geometry_hdf, cfg.geometry(case))
    if case == "fill":
        remove_connections(dest / f"{cfg.name}.g{cfg.geom}", cfg.remove)

    # Write a new raster. Editing a copy in place leaves its built-in overviews at the old
    # ground; HEC-RAS carries them over and large cells then ignore the fill.
    terrain_name = (cfg.source / cfg.terrain_hdf).stem
    layer = cfg.terrain_tif[len(terrain_name) + 1:-len(".tif")]
    staged = stage / f"{layer}.tif"
    with rasterio.open(source_tif) as r:
        profile, data = r.profile, r.read(1)
        inside = geometry_mask([mapping(pad_area)], data.shape, r.transform, invert=True)
        nodata, acre = r.nodata, abs(r.res[0] * r.res[1]) / 43560
    raise_here = inside & (data != nodata) & (data < cfg.pad) if case == "fill" else np.zeros_like(inside)
    stats = {"case": case, "pad_ft": cfg.pad,
             "raised_acres": float(raise_here.sum() * acre),
             "fill_acre_ft": float((cfg.pad - data[raise_here]).sum(dtype=np.float64) * acre),
             "connections_removed": cfg.remove if case == "fill" else [],
             "setback_connections": cfg.setback_from, "setback_ft": cfg.setback}
    if case == "fill" and not raise_here.any():
        raise SystemExit("nothing to raise: check the outline and pad elevation")
    data[raise_here] = cfg.pad
    with rasterio.open(staged, "w", **profile) as out:
        out.write(data, 1)

    # The control goes through the same rebuild, so both cases get overviews made the same way.
    terrain = (dest / cfg.terrain_hdf).parent
    # Reused word for word: text generated from the raster names its units and projection in a
    # different dialect from the one HEC-RAS stores.
    with h5py.File(cfg.source / cfg.terrain_hdf, "r") as f:
        projection = c.text(f.attrs["Projection"])
    shutil.rmtree(terrain)
    hecras = cfg.ras_exe.parent
    # ras-commander looks only in the older "HEC\HEC-RAS\<version>" layout.
    RasTerrain._get_hecras_path = staticmethod(lambda version: hecras)
    # Called in two steps because create_terrain_from_rasters stops the build after 10 minutes and
    # has no setting for it; a terrain of a billion cells or more can need longer.
    terrain.mkdir(parents=True)
    (terrain / "Projection.prj").write_text(projection, encoding="utf-8")
    RasTerrain.create_terrain_hdf(
        [staged], terrain / f"{terrain_name}.hdf", terrain / "Projection.prj", units="Feet",
        hecras_version="7.0", timeout_seconds=c.MAX_SECONDS)

    built = terrain / cfg.terrain_tif
    with rasterio.open(built) as r:
        if (r.shape, r.transform) != (profile_shape(source_tif)):
            raise SystemExit("rebuilt terrain is on a different grid")
        # In bands: whole-raster differences need about four copies of the terrain in memory.
        worst = 0.0
        for top in range(0, r.height, 2048):
            rows = min(2048, r.height - top)
            band = r.read(1, window=Window(0, top, r.width, rows))
            worst = max(worst, float(np.abs(band - data[top:top + rows]).max()))
        factors = r.overviews(1)
    stats["max_difference_from_expected_ft"] = worst
    if stats["max_difference_from_expected_ft"] > 0.001:
        raise SystemExit(f"rebuilt terrain differs from the intended one: {stats}")

    if case == "fill":
        shares, too_coarse = {}, []
        for level, factor in enumerate(factors):
            with rasterio.open(built, overview_level=level) as r:
                # An overview pixel blends ground up to three quarters of a pixel beyond its own
                # edge, so nearer the outline than this a correct pad still shows lower values.
                core_area = pad_area.buffer(-max(300, 1.5 * max(r.res)))
                if core_area.is_empty:
                    too_coarse.append(factor)
                    continue
                core = geometry_mask([mapping(core_area)], r.shape, r.transform, invert=True)
                values = r.read(1)[core]
            values = values[values != nodata]
            if values.size:
                shares[factor] = round(float((values >= cfg.pad - 0.1).mean()), 4)
            else:
                too_coarse.append(factor)
        stats["share_at_pad_by_overview"] = shares
        stats["overviews_too_coarse_to_check"] = too_coarse
        if any(v < 0.999 for v in shares.values()):
            raise SystemExit(f"an overview still holds old ground: {shares}")
        if not shares:
            print("WARNING: outline too narrow to check overviews 300 ft inside; check by hand")

    shutil.rmtree(stage)
    (cfg.out / f"terrain-{case}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


def profile_shape(path):
    with rasterio.open(path) as r:
        return r.shape, r.transform


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in ("inspect",) + c.CASES:
        raise SystemExit(__doc__)
    cfg, mode = c.Config(sys.argv[1]), sys.argv[2]
    outline = cfg.outline()
    source_tif = (cfg.source / cfg.terrain_hdf).parent / cfg.terrain_tif
    check_inputs(cfg, outline, source_tif)
    if mode == "inspect":
        inspect(cfg, outline, source_tif)
    else:
        build(cfg, mode, outline, source_tif)


if __name__ == "__main__":
    main()
