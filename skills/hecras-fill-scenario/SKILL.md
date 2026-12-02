---
name: hecras-fill-scenario
description: Test how raising land (fill, a building pad, a development, a levee-like footprint) in an existing HEC-RAS 2D model changes flooding on the surrounding area, by running matched with-fill and without-fill cases headlessly and comparing them. Use this whenever someone with a HEC-RAS model asks what happens if a parcel is filled or developed, whether development would push water onto neighbors, to add a terrain modification or raise ground to an elevation, or to compare flood results before and after fill, even if they do not say "HEC-RAS terrain". Requires Windows, or a virtual machine running Windows.
compatibility: Requires Windows or a VM running Windows (HEC-RAS does the terrain build, simulation and map export), an installed HEC-RAS, uv with Python 3.11 (pins in requirements.txt), and the user's own HEC-RAS 2D project files.
argument-hint: config.json inspect | control | fill  (build_case.py); run_case.py, compare.py, diagnose.py, export_maps.py take the same config
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "semiannual"
  freshness-watch: "HEC-RAS 7.x releases and its project/HDF layout (the group paths in scripts/common.py, Results/Unsteady/Summary attributes, compute-message text matched by diagnose.py); ras-commander API (RasTerrain.create_terrain_from_rasters, the private RasTerrain._get_hecras_path patched in build_case.py, RasCmdr.compute_plan, RasProcess.store_maps, RasTcu.status)"
---

# HEC-RAS fill scenario

Answer "if this land is raised, where does the water go?" for an existing HEC-RAS 2D model, without clicking through RAS Mapper.

The method is two runs of the same plan: a **control** (existing ground) and a **fill** (ground inside an outline raised to a pad elevation where it is lower), built by identical steps so the fill is the only intended difference.

## Validation status

Evidence tier (bayou-lab README): **exploratory**. HEC-RAS itself is accepted for regulatory and
FEMA work, but this workflow is a screening run on whatever model the user supplies, with a
terrain-only change and no review by a hydraulic engineer. Its output is a lead to put to the
parish, the applicant's engineer or the permitting agency, not a drainage study.

- **Pass rule (declared 2026-12-01, before any test recorded here):** with the model author's own
  plan and HEC-RAS version, the scripted control case reproduces the author's published or
  delivered maximum water surface within 0.1 ft at 95% of wet cells, and its volume accounting
  error is within 0.1 percentage point of the author's run. A fill case is only as trustworthy as
  the control that passes this.
- **Last result:** none. The scripts ran end to end on one model on a Windows 11 laptop with
  HEC-RAS 7.0.2 and ras-commander 0.124.0, but the control was not compared with the model
  author's results, so the pass rule has not been tested.
- **Per-run gates, not validation:** `compare.py` refuses to report unless both runs finish with
  a volume accounting error of 1 % or less and every model cell more than 300 ft inside the fill
  sits at pad height; `build_case.py` refuses unless the rebuilt terrain and its overviews hold
  the intended ground. Passing these says a run is usable, not that the model is right.
- **Not claimed:** effects of drainage design, detention, grading, land cover or infiltration
  change, or any storm other than the plan run.

## Requirements

- **Windows, or a VM running Windows.** This is a hard requirement: terrain building, computing and map export all call HEC-RAS programs. On macOS or Linux, stop and say a Windows machine or VM is needed. (Tested on Windows 11 only.)
- **HEC-RAS installed** by the user, with its terms accepted by the user (open it once). Do not accept terms on their behalf.
- **The model files.** This skill holds a method, not a model. It needs the project folder: `.prj`, plan, geometry, flow, geometry HDF, terrain and land cover.
- **[uv](https://docs.astral.sh/uv/)**, which fetches Python 3.11 and the pinned packages in `requirements.txt` per call (see Workflow). Nothing is installed globally.
- An outline polygon (GeoJSON, one feature, in the model's coordinate system, feet) and a pad elevation in the model's vertical datum. `bayou:parish-assessor-gis` can supply a parcel footprint as GeoJSON; it comes in WGS84, so reproject it to the model's coordinate system before use.
- Disk space of roughly 1 GB or more per case, and run time that depends on the model (a 125,000-cell, 24-hour plan took about 21 minutes per case on a recent 8-core laptop).

Tested with HEC-RAS 7.0.2 and ras-commander 0.124.0. Other versions are untested.

## Before starting

- **Data handling.** Models obtained by records request or from a consultant are often restricted. Ask what rules apply. Keep model files and results on the machine unless the user says otherwise, which includes not publishing pages from them or opening result images if AI upload is not allowed.
- **Version.** A newer HEC-RAS converts project files, and its results may not match the model author's. Work only on copies, use the model's own version when it is available, and say plainly when it was not.
- **Working folder.** Use a short local path outside cloud-synced folders.
- **Confirm the assumptions** with the user and carry them into the report: pad elevation and its datum, which plan (storm), and that this is a terrain change with no drainage design.
- If a prior run of the same plan exists from the model's author, reproducing it first is the best evidence that the setup is sound. If it cannot be reproduced, say so with the numbers.

## Settings

Copy `${CLAUDE_PLUGIN_ROOT}/skills/hecras-fill-scenario/assets/config.example.json` into the user's working folder (never into the plugin) and fill it in. Every script takes it as its first argument; relative paths in it resolve against the config's folder.

- `source_project`: a working copy of the project. It is only read.
- `geometry_hdf`: a geometry HDF **without** cell and face property tables. HEC-RAS builds the tables from the terrain at compute time when they are missing; existing ones describe the old ground. `inspect` reports whether tables exist, and the build refuses if they do. If they do, make a copy of the project and clear the hydraulic tables in HEC-RAS (RAS Mapper or the geometry preprocessor) to get a table-free HDF. That step has not been scripted or tested here, so verify it with `compare.py`'s fill-in-place guard.
- `terrain_hdf` and `terrain_raster`: the terrain layer the geometry uses. Only a single-raster terrain without existing modifications is supported, with the raster named `<terrain HDF name>.<layer>.tif` as HEC-RAS names it.

## Workflow

Run from the user's working folder (the one holding `config.json`), calling each script by its path in the plugin:

```bash
S="${CLAUDE_PLUGIN_ROOT}/skills/hecras-fill-scenario"
H() { uv run -q --no-project --python 3.11 --with-requirements "$S/requirements.txt" python "$S/scripts/$1" "${@:2}"; }
```

Do not add `-I` or `-P`: the scripts import each other (`common`, `build_case`), and both flags drop the script's own folder from the import path. Calling by path without them keeps the working folder off the import path. The tested setup was a pip virtual environment with the same pins; the uv call has not itself been run on Windows yet.

1. **Inspect.** `H build_case.py config.json inspect`. Report the ground elevations, acres and fill volume. A large depth of fill or an outline off the expected spot usually means a wrong datum or coordinate system.
2. **Decide on structures** (see below) and record each decision in the config.
3. **Build both.** `H build_case.py config.json control`, then `H build_case.py config.json fill`.
4. **Run both**, one at a time, in the background: `H run_case.py config.json fill`, then `H run_case.py config.json control`.
5. **Compare.** `H compare.py config.json` writes `compare.json`, `change_near.png` and `change_whole.png`.
6. **Optional:** `H export_maps.py config.json` for depth and water-level GeoTIFFs.
7. **Report** (see below).

## Structures near the fill

`inspect` lists SA/2D connections (culverts, weirs, outlets) near the outline. It does not check other features such as bridges, pump stations, breaklines or boundary condition lines, so look for those yourself. A terrain change that buries or crowds one can make the solver unstable or quietly wrong. The fill build stops until each is listed in one of these:

- `keep_inside_connections`: leave as is. Right when it is clear of the fill or the fill cannot affect its openings.
- `remove_connections`: for on-site drainage wholly inside the outline that a real pad would bury or replace. Only the fill case loses it.
- `setback_connections`: keep existing ground within `setback_ft` of it. Right for a road or highway crossing that drains the area, which a development would not be allowed to bury. An outline traced a few feet over a culvert inlet leaves a sliver cell with almost no storage.

These are judgments about the real world, so ask the user when it is not obvious, and report every one. Each is a departure from "terrain only".

## Checks that decide whether results mean anything

HEC-RAS can report success on a run that is useless. Check all of these before quoting a number:

| Check | Why | Where |
|---|---|---|
| Solution finished, volume accounting error 1 % or less, in both runs | A run has finished "successfully" with a double-digit error | `compare.py` stops otherwise |
| Cells well inside the fill are at pad height | A run has passed the volume check with a large part of the fill missing | `compare.py` stops otherwise |
| Solver trouble spots in fill resemble the control | New large errors near the fill mean the change broke something | `diagnose.py` on both |
| No new culvert or weir warnings | HEC-RAS may raise a weir and carry on | `diagnose.py` |

**If a run fails**, run `diagnose.py`. The worst cells, when they first appear, and the nearest structure usually point at the cause: a buried culvert, a filled inlet, a sliver cell at the fill edge. Change one thing, keep the failed folder under a new name, and note it. Do not tune solver settings or roughness to get a pass. After a few failed attempts, stop and tell the user what is failing.

**If you write your own terrain edit**, write a new raster. Editing a copy in place leaves the old ground in its overviews, which HEC-RAS carries into the terrain and uses for larger cells.

**Build the control the same way.** HEC-RAS makes overviews differently from other software, also outside the outline, so comparing a rebuilt fill terrain against the original terrain mixes two changes.

## Reporting

Lead with the answer: whether water levels rise outside the outline, by how much, over what area, and in which direction. Then how far to trust it.

- Use cell values (`compare.json`) for acreage. Sloping GeoTIFFs blend neighbouring cells and can show a false rise next to a tall pad.
- Acres are whole model cells that are wet at their lowest point, so actual wet ground is less. Say so.
- Separate land that already floods from newly flooded land.
- Treat an isolated rise at a cell where the solver also struggles in the control as noise.
- State: HEC-RAS version and whether it is the model's; pad elevation and datum as assumptions; structures removed or set back; terrain only, with land cover and infiltration unchanged and no ponds, pumps or grading; which storm; failed attempts; missing inputs or warnings.
- Say that it has not been reviewed by a hydraulic engineer, unless it has. It is a screening estimate, not a drainage study.
- If you have not looked at the maps, say so.
