---
name: satellite-sharpen
description: "Use to sharpen Sentinel-2 crops from 10 m to 2.5 m for a before and after panel. Model output, not photographs. Its list of new narrow lines (roads, ditches) failed its test and writes nothing."
argument-hint: pair --zones Z.geojson --before ITEM --after ITEM --out P.png [--model lite|full] [--pad 200] [--yes] | narrow (failed its test, writes nothing) | validate --truth T.geojson --save-crops C.npz | validate --truth T.geojson --model lite|full|bicubic --crops C.npz --out R.json
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "semiannual"
  freshness-watch: "Microsoft Planetary Computer STAC and SAS token endpoint (sentinel-2-l2a; the naip collection, used to check a panel); Sentinel-2 L2A processing baselines (BOA_ADD_OFFSET -1000 since 04.00; 05.13 seen 2026-12-23); SEN2SR repository (ESAOpenSR/SEN2SR) and the tacofoundation/SEN2SR weights on Hugging Face (revision pinned in sharpen.py); sen2sr on PyPI (pinned 0.8.5); torch (pinned 2.15.0; 2.16.0 is out and untried); mamba-ssm releases (2.3.2.post1 needs the C++20 patch below; drop the patch once setup.py no longer passes -std=c++17)"
  freshness-verified: "2026-12-23"
---

# Sharpened Sentinel-2 (SEN2SR)

Makes a before and after panel of a place from two free Sentinel-2 scenes. Each date is shown twice:
the real 10 m pixels, and a 2.5 m version drawn by SEN2SR, a published neural network (CC0). The
sharpened version is the network's guess at what lies inside each 10 m pixel. It is easier to look
at, but it holds no new measurement.

## Validation status

**Both models failed S1 on 2026-12-23.** S1 asks whether a line detector finds more real lines (roads,
canal banks) in a sharpened image than in one enlarged by plain bicubic interpolation, with a hit rate
of at least 0.8 and few false lines. Of 43 real lines, lite found 31, full 33 and bicubic 33 (0.77).

| command | evidence tier (bayou-lab README) | what that means |
|---|---|---|
| `pair` | **exploratory** | makes panels; nothing seen only in a sharpened panel is a finding |
| `narrow` | **failed** | prints `UNVALIDATED` with either model and writes no file |

The pass rule and the full record are under [S1](#s1-the-test-on-known-lines).

## Make a panel

```bash
S="${CLAUDE_PLUGIN_ROOT}/skills/satellite-sharpen"
F() { uv run -q --no-project --python 3.12 --with numpy --with scipy --with rasterio --with pillow \
        --with sen2sr==0.8.5 --with torch==2.15.0 --with safetensors python -I -W ignore "$S/sharpen.py" "$@"; }

F pair --zones zones.geojson --before ITEM --after ITEM --out panel.png
```

The first run downloads the packages: about 220 MB on an Apple silicon Mac, and about 3.1 GB on Linux,
where torch brings its CUDA libraries. Tell the user the size and get their agreement first. The lite
weights add 3.4 MB. No account or key is needed.

- `--zones`: GeoJSON polygons in longitude and latitude. `--pad` is the margin shown around them, 200 m
  by default. Keep it at 100 or more, or the label in the picture's corner can cover part of the zone.
- `--before`, `--after`: Sentinel-2 L2A item IDs on Microsoft Planetary Computer; the search below
  lists them. Pick two scenes from the **same season**, with the same tile (`T15RYP` in the ID) and, if
  possible, the same orbit (`R083`). Otherwise leaves, crops, sun angle and water level pass for change.
  On the coast compare the water levels too.
- `--out`: the panel. A `.json` beside it records the scenes, dates, model, weight hashes and colour
  stretch.

The clear scenes over a box (west, south, east, north):

```bash
curl -sS https://planetarycomputer.microsoft.com/api/stac/v1/search -H 'Content-Type: application/json' \
  -d '{"collections":["sentinel-2-l2a"],"bbox":[-90.098,29.984,-90.090,29.991],
       "datetime":"2026-10-01/2026-12-22","query":{"eo:cloud_cover":{"lt":10}},"limit":100}' |
  python3 -I -c 'import json,sys
for f in json.load(sys.stdin)["features"]: print(f["id"], round(f["properties"]["eo:cloud_cover"], 1))'
```

Every sharpened picture has "SHARPENED: model output, not a photograph", the scene and the date drawn
into it. No option removes them; do not crop them off. Magenta is ground that Sentinel-2's own scene
classification calls cloud, shadow or no data. It also catches some bright roofs and dark water.

**No magenta does not mean no cloud.** Thin or small cloud and its shadow can be missed. Look at the
10 m picture for white haze or dark patches, and choose another date if there are any.

**Exit codes:** 0 done (also `narrow`'s `UNVALIDATED`), 2 a missing, unknown or malformed option, or a
read or weight download over 50 MB (`--yes` agrees to it), 3 a problem it recognises, with the reason
(also `validate` without `--model`). An unexpected fault, such as some malformed catalogue replies or
a GPU out of memory, ends in a Python traceback and exit 1.

## Choose a model

Use **lite**, the default. **full** gains nothing measurable on S1: the three scores are too close to
tell apart. On the authors' one example image its error is 0.0137, the same as lite's.

| | lite | full |
|---|---|---|
| runs on | any CPU | a CUDA machine only; elsewhere it exits 3 and names lite |
| weights | 3.4 MB | 56 MB, so it asks for `--yes` |
| time per tile of 128 x 128 pixels | 0.18 s on an Apple laptop CPU | 0.12 s on a CUDA GPU |
| GPU memory | none | 2.4 GB held by torch, 3.0 GB for the process |

A 5 x 5 km crop is 36 tiles, 4.2 s with full.

### Install full on a CUDA machine

`uv run --with` cannot provide full. It needs `mamba-ssm`, which has to be compiled, and version
2.3.2.post1 does not compile against torch 2.15.0 until its C++ standard is changed from 17 to 20. So
build one lasting environment, about 11 GB. The steps come from a build that worked on 2026-12-23 with
Python 3.12, gcc 13.3 and [micromamba](https://mamba.readthedocs.io/) for the compiler. The block as
printed here has not been run end to end:

```bash
mkdir sharpen-full && cd sharpen-full
python3.12 -m venv venv && . venv/bin/activate && python -m pip install uv
uv pip install torch==2.15.0 sen2sr==0.8.5 safetensors numpy scipy rasterio pillow setuptools wheel ninja packaging
python -c 'import torch; print(torch.version.cuda)'     # 13.2 here; nvcc needs the same major version

micromamba create -y -p "$PWD/cuda" -c conda-forge --override-channels \
  cuda-version=13.2 cuda-nvcc cuda-cudart-dev cuda-libraries-dev
export CUDA_HOME="$PWD/cuda" PATH="$PWD/cuda/bin:$PATH"     # mamba-ssm's setup.py fails without it, even to download

python -m pip download --no-deps --no-binary :all: --no-build-isolation mamba-ssm==2.3.2.post1
tar -xzf mamba_ssm-2.3.2.post1.tar.gz
sed -i 's/-std=c++17/-std=c++20/g' mamba_ssm-2.3.2.post1/setup.py
uv pip install --no-build-isolation torch==2.15.0 ./mamba_ssm-2.3.2.post1/
```

Then, in that environment, run `python "$S/sharpen.py" pair --model full --yes ...`. The `cuda` folder
is needed only to build.

## Read and present a panel

- **Detail in the sharpened picture may be invented.** Say what the 10 m picture shows. Anything seen
  only in the sharpened one is a reason to look at an aerial photo (NAIP) or a ground photo.
- **Dark rims are the model's.** It draws them around small bright objects, seen on vessels. They are not
  shadows, ditches or water.
- **It is not a survey.** Do not measure widths, areas or distances from it.
- **It is not an exhibit for a filing.** File the 10 m scenes, NAIP or photographs instead.
- **It does not help with leafless forest.** Bare trees and cleared ground have similar colours in
  winter, and smaller pixels do not change that.
- To date clearing or fill, use `bayou:premature-construction`, which works on the 10 m series.

## For work on the line detector

`narrow` compares the lines found on two dates and would list the new ones. S1 tests only the first
half, finding lines in one image. To ship, `narrow` needs a new test, declared before it is run.
Known faults, from the tune ground and lines painted into real scenes:

- *Misses:* a canal dug in standing water; a dark road on fill in former water; a road along a narrow
  strip that already lay between water; a new road on wet marsh with water on both sides; a
  road or levee with water close on one side only, which is taken for a shoreline; a road in heavy
  texture; often a shell road beside a pale concrete pad (2 of 27 found).
- *False new lines:* a sandbar exposed in open water, a mud bar that narrowed, and moved edges of silty
  or glinting water. Across six months, 8.3 km² of marsh gave 6 new lines in one direction and 13 in
  the other (lite, threshold 0.15; not checked against photos).
- Raising the threshold can add leads, because an old line can then drop out of the earlier image.

## S1: the test on known lines

**Pass rule, declared 2026-12-23, before any test item was sharpened or scored:**

> S1 passes for a model if, on at least 30 features and 30 empty patches, its hit rate is at least 0.8 and above
> bicubic's, and its false-feature rate is at most 0.1 and no higher than bicubic's. Under 30 of either is INCOMPLETE.

`s1_verdict` in `sharpen.py` applies it to the `validate` results of a model and of bicubic, which
must be of the whole test split and at the thresholds below. It refuses anything else. Each model
gets its own verdict.

### Result of S1, 2026-12-23

The test split was scored once for each image type. Intervals are exact 95 % binomial intervals.

| image | ground | hits | false features |
|---|---|---|---|
| bicubic | all | 33 of 43 = 0.767 (0.614 to 0.882) | 3 of 37 = 0.081 (0.017 to 0.219) |
| | forest and fields | 18 of 22 = 0.818 (0.597 to 0.948) | 1 of 19 = 0.053 (0.001 to 0.260) |
| | marsh | 15 of 21 = 0.714 (0.478 to 0.887) | 2 of 18 = 0.111 (0.014 to 0.347) |
| lite | all | 31 of 43 = 0.721 (0.563 to 0.847) | 2 of 37 = 0.054 (0.007 to 0.182) |
| | forest and fields | 18 of 22 = 0.818 (0.597 to 0.948) | 0 of 19 = 0.000 (0.000 to 0.176) |
| | marsh | 13 of 21 = 0.619 (0.384 to 0.819) | 2 of 18 = 0.111 (0.014 to 0.347) |
| full | all | 33 of 43 = 0.767 (0.614 to 0.882) | 2 of 37 = 0.054 (0.007 to 0.182) |
| | forest and fields | 17 of 22 = 0.773 (0.546 to 0.922) | 0 of 19 = 0.000 (0.000 to 0.176) |
| | marsh | 16 of 21 = 0.762 (0.528 to 0.918) | 2 of 18 = 0.111 (0.014 to 0.347) |

| model | hit rate at least 0.8 | hit rate above bicubic's | false rate at most 0.1 | false rate no higher than bicubic's | verdict |
|---|---|---|---|---|---|
| lite | no (0.721) | no (31 against 33) | yes | yes | **FAIL** |
| full | no (0.767) | no (33 against 33) | yes | yes | **FAIL** |

No item was masked or unreadable.

Sensitivity score, without `tf28` and `pf36`. It does not change the verdicts:

| image | hits | false features |
|---|---|---|
| bicubic | 32 of 42 = 0.762 (0.605 to 0.879) | 3 of 36 = 0.083 (0.018 to 0.225) |
| lite | 30 of 42 = 0.714 (0.554 to 0.843) | 2 of 36 = 0.056 (0.007 to 0.187) |
| full | 33 of 42 = 0.786 (0.632 to 0.897) | 2 of 36 = 0.056 (0.007 to 0.187) |

sha256 of what was scored and what scored it:

- crop file, the same for all three: `79399b5e7203a7517aa0a92ea93c5f901a5175c017793f29c6d3858351567dff`
- `sharpen.py`, frozen before the test: `806132e6a12622a185735b2eaf446de8edd70d40742edfcda159270b54ae9e08`

The verdicts were applied with that same file. Recording them in `VALIDATION` and in the help text
afterwards changed the file's hash, but not the scoring, the detector or the thresholds.

Post hoc, from the recorded results only:

- Both models called empty patch `pm21` a line where bicubic did not. Bicubic did so on `pf10` and
  `pm13`, where the models did not. All three did so on `pm25`.
- Lite missed two lines that bicubic found and found none that bicubic missed. Full found two that
  bicubic missed and missed two that it found.
- In the sensitivity score full finds one line more than bicubic, and is still under 0.8.
- The intervals overlap widely, so S1 does not show that any of the three is better than another. It
  shows that neither model met the rule.

### How S1 was set up

**Truth.** Lines (roads, levee crowns, canal banks, rights of way; 5 to 18 m wide) and empty
300 m patches, picked by eye from NAIP in a brackish marsh area and a forest and farmland area in
Louisiana. No sharpened image was opened while they were picked. The tune split sets the
thresholds, the test split is for S1, and no ground is in both.

A truth file for `validate` is GeoJSON in longitude and latitude, holding one split. Every feature
needs the text properties `id` (unique), `kind` (`line`, a LineString, or `empty`, a Polygon with four
corners), `area`, `split` (`tune` or `test`) and `s2_item` (the Sentinel-2 item to read).

| split | lines | empty patches | sha256 of the truth file |
|---|---|---|---|
| tune | 23 | 24 | `7cf6c118ea8aab83d96dcc627c64795bd1b8ace7372f5e80acc4d188cf23440f` |
| test | 43 | 37 | `06d562db2e7c2facc33567110d80626c68059bd896ebc2f172ffce990c16a480` |

**How an item is scored.** `find_lines` runs on the 2.5 m image of the item and at least 100 m
around it, the same way for lite, full and bicubic.

- *Hit*: one detected line lies within 7.5 m of the true line and within 15 degrees of its local
  direction over at least half the true line's length. Pieces that reach half only together are a
  miss.
- *False feature*: an empty patch in which a detected line has an unbroken stretch of 30 m or more
  inside the patch less a 10 m rim. The rim is left out because real lines run just outside some
  patches, and a blurred detection of one reaches in. 30 m is half the shortest line the detector
  returns; less than that is the overshoot of a line outside.
- *Masked*: under half of the item can be searched because of cloud, shadow or no data. It is named
  as missing and counts neither as found nor as clean. Nothing else may be missing.
- *Unreadable*: the scene could not be read. Then nothing is scored: `validate` names the items and
  exits 3, and the read is repeated until every item is read.

Four of these are additions to the pass rule, which does not settle them: the 30 m minimum, the 10 m
rim, the single detected line that a hit needs, and masking an item of which under half can be
searched. They were set before the test run.

**One set of pixels.** `validate --save-crops C.npz` reads every item once and writes one file, or none
if any read fails. All three image types are scored from it with `--crops C.npz`, and `s1_verdict`
refuses results that do not carry the same crop file's sha256.

**Thresholds, set 2026-12-23 on the tune split only.** One rule for all three image types: on a grid
of 0.01 steps from 0.02 to 0.60, the lowest threshold from which the false-feature rate is at most
0.05 there and at every higher step. With 24 patches that allows one false feature. `validate
--tune` repeats the choice, prints the whole curve and refuses any split but tune.

| image | threshold | tune hits (exact 95 % interval) | tune false features (exact 95 % interval) |
|---|---|---|---|
| lite | 0.12 | 17 of 23 = 0.74 (0.52 to 0.90) | 1 of 24 = 0.04 (0.00 to 0.21) |
| full | 0.06 | 17 of 23 = 0.74 (0.52 to 0.90) | 0 of 24 = 0.00 (0.00 to 0.14) |
| bicubic | 0.08 | 17 of 23 = 0.74 (0.52 to 0.90) | 0 of 24 = 0.00 (0.00 to 0.14) |

On the tune split neither model finds more lines than plain interpolation does, and none of the
three reaches 0.8.

**Sensitivity score.** S1 is also scored without the test items `tf28` and `pf36`
(`--without tf28,pf36`), which leaves 42 lines and 36 patches. It is reported beside the verdict
and does not change it.

**Limits of S1**

- Lines that were faint or ragged in NAIP were left out of the truth set, so hit rates read high.
- Two empty test patches were dropped after an independent check of the aerial photos, before any
  test item was sharpened. One held a real line, and the other had a cleared strip 12 m outside its
  edge. Dropping them can only favour the model.
- After the same check, test line `tf05` was moved 2 m and widened from 11 to 13.5 m, because it was
  off centre and too narrow, and tune patch `qm15` was dropped, because a straight ditch touches its
  corner. These reasons too came from NAIP only, before any test item was sharpened.
  The tune split had already been sharpened, while the detector was being designed, when `qm15` was
  dropped; the final thresholds were set after the drop.
- S1 does not test for false lines on farmland or built-up ground: the empty patches are forest,
  swamp, marsh and open water. How many of the true lines cross such ground was not recorded.
- `tf28` and `pf36` lie inside footprints of SEN2NAIPv2, the NAIP-derived set the models were
  trained on. That is overlap of ground, not of images. NAIP being both the training target and the
  truth here may also favour the models.
- The detector was designed while looking at the tune split, so the tune scores are optimistic.
- S1 scores lines in one image. It does not measure how often `narrow` calls an old line new.
