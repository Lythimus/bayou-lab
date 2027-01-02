"""Settings and HEC-RAS HDF helpers shared by the fill-scenario scripts. Local files only."""
import json
import re
from pathlib import Path

import h5py
import numpy as np
from shapely.geometry import LineString, shape

AREAS = "Geometry/2D Flow Areas"
SUMMARY = "Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/2D Flow Areas"
CASES = ("control", "fill")
# Without an explicit limit ras-commander gives up on HEC-RAS 7 after two hours and reports a
# healthy long run as failed.
MAX_SECONDS = 6 * 3600


class Config:
    """Settings read from the JSON file given as the first argument of every script."""

    def __init__(self, path):
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        base = Path(path).resolve().parent

        def full(value):
            p = Path(value)
            return p if p.is_absolute() else base / p

        self.ras_exe = full(raw["hecras_dir"]) / "Ras.exe"
        self.source = full(raw["source_project"])
        self.out = full(raw["output_dir"])
        self.plan = str(raw["plan"]).zfill(2)
        self.outline_path = full(raw["outline_geojson"])
        self.pad = float(raw["pad_elevation_ft"])
        self.terrain_hdf = raw["terrain_hdf"]  # relative to the project folder
        self.terrain_tif = raw["terrain_raster"]  # file name beside terrain_hdf
        self.remove = list(raw.get("remove_connections", []))
        self.keep_whole = list(raw.get("keep_inside_connections", []))
        self.setback_from = list(raw.get("setback_connections", []))
        self.setback = float(raw.get("setback_ft", 100))
        self.note = raw.get("map_note", "PRELIMINARY. Not checked by a hydraulic engineer.")

        projects = [p for p in self.source.glob("*.prj") if p.read_bytes().startswith(b"Proj Title=")]
        if len(projects) != 1:
            raise SystemExit(f"expected one HEC-RAS project file in {self.source}, found {len(projects)}")
        self.name = projects[0].stem
        plan_file = self.source / f"{self.name}.p{self.plan}"
        match = re.search(rb"(?m)^Geom File=g(\d\d)", plan_file.read_bytes())
        if not match:
            raise SystemExit(f"no 'Geom File=' line in {plan_file}")
        self.geom = match.group(1).decode()
        hdf = raw.get("geometry_hdf")
        self.geometry_hdf = full(hdf) if hdf else self.source / f"{self.name}.g{self.geom}.hdf"

    def case_dir(self, case):
        return self.out / case

    def results(self, case):
        return self.case_dir(case) / f"{self.name}.p{self.plan}.hdf"

    def geometry(self, case):
        return self.case_dir(case) / f"{self.name}.g{self.geom}.hdf"

    def outline(self):
        data = json.loads(self.outline_path.read_text(encoding="utf-8-sig"))
        features = data.get("features", [data])
        if len(features) != 1:
            raise SystemExit("the outline file must hold exactly one polygon feature")
        return shape(features[0].get("geometry", features[0]))


def text(value):
    return value.decode("latin1").strip() if isinstance(value, bytes) else str(value)


def connections(geometry_hdf):
    """{name: centerline} for the structures stored in a geometry HDF."""
    with h5py.File(geometry_hdf, "r") as f:
        if "Geometry/Structures/Attributes" not in f:
            return {}
        s = f["Geometry/Structures"]
        return {text(r["Connection"]): LineString(s["Centerline Points"][a:a + n])
                for r, (a, n, *_) in zip(s["Attributes"][:], s["Centerline Info"][:])
                if text(r["Connection"])}


def cells(geometry_hdf, results_hdf):
    """{area: cell centers, max WSE, lowest elevation, acres} for real cells only."""
    out = {}
    with h5py.File(geometry_hdf, "r") as g, h5py.File(results_hdf, "r") as r:
        for row in r[f"{AREAS}/Attributes"][:]:
            name, n = text(row["Name"]), int(row["Cell Count"])
            area = g[f"{AREAS}/{name}"]
            out[name] = dict(
                xy=area["Cells Center Coordinate"][:n],
                wse=np.asarray(r[f"{SUMMARY}/{name}/Maximum Water Surface"][0, :n], dtype=float),
                low=area["Cells Minimum Elevation"][:n],
                acres=area["Cells Surface Area"][:n] / 43560,
            )
    return out


def quality(results_hdf):
    """(solution text, volume accounting error %, compute messages)."""
    with h5py.File(results_hdf, "r") as f:
        summary = f["Results/Unsteady/Summary"]
        info = {k: text(v) for k, v in summary.attrs.items()}
        if "Volume Accounting" in summary:
            info.update({k: text(v) for k, v in summary["Volume Accounting"].attrs.items()})
        messages = f["Results/Summary/Compute Messages (text)"][0].decode("latin1")
    error = next((float(info[k]) for k in ("Error Percent", "Vol Accounting Error Percentage")
                  if k in info), None)
    return info.get("Solution"), error, messages.replace("\r\n", "\n").replace("\r", "\n")
