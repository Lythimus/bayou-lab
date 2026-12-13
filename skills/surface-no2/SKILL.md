---
name: surface-no2
description: "Daily-maximum surface NO2 for the American Gulf South (Texas and Louisiana box, lon -98.9 to -88.83, lat 28.6 to 33.4) on a 0.01 degree (about 1 km) grid, reproducing the machine-learning method of Murray, Kolker, Kirshenbaum & Hughes (ACS ES&T Air 2026): TEMPO hourly NO2 columns made into daily statistics, gridMET weather, GEOS-CF chemistry, AlphaEarth Foundations embeddings and static land, road and population layers, fit to EPA AQS daily-maximum NO2 with LightGBM under location-grouped cross-validation. Fetches every input from public servers, builds the per-monitor training table, tunes and scores the model against the skill's pre-declared pass rule, and adds what the paper lacks: a no-satellite baseline, cloud screening, near-road monitors held out as 1 km targets, and per-cell 90% intervals checked on held-out monitors. Use to ask how NO2 varies between monitors, near fencelines or across communities with no monitor. Output is a modeled estimate, never a measurement: it cannot show NAAQS attainment, underpredicts the highest days, and is a lead under Louisiana's CAMRA, not evidence."
argument-hint: health | fetch aqs|geoscf|gridmet|aef|static --data DIR | sites --data DIR | tempo --data DIR --tempo DIR | table --data DIR | train --data DIR --config P|S|S-noTEMPO | report --data DIR | parity|predict --data DIR --tempo DIR --out DIR (--parish NAME --state XX | --bbox S,W,N,E) [--results DIR] [--start --end] [--yes]
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "semiannual"
  freshness-watch: "TEMPO NO2 L3 V04 (CMR collection C3685896708-LARC_CLOUD, OPeNDAP DAP4 subsetting at opendap.earthdata.nasa.gov; a V05 or reprocessing changes the inputs); GEOS-CF v1 OPeNDAP at opendap.nccs.nasa.gov/dods/gmao/geos-cf/assim (ends 2026-01-02; v2 at portal.nccs.nasa.gov/datashare/gmao/geos-cf has no subsetting server); gridMET THREDDS NCSS (thredds.northwestknowledge.net:8080, agg_met_*_1979_CurrentYear_CONUS); AQS AirData hourly_42602 zips and aqs_monitors.zip (Networks field NEAR ROAD); AlphaEarth Foundations copy at data.source.coop/tge-labs/aef (aef_index.parquet, bottom-up COGs, overviews); MRLC geoserver WCS coverage NLCD_2021_Impervious_L48; Copernicus GLO-90 on AWS; ORNL DAAC MODIS subset API (MOD44B); WorldPop 2020 1 km USA density; GRIP4 density zip at dataportaal.pbl.nl"
  freshness-sources: "TEMPO NO2 L3 | irregular | V04 | -; GEOS-CF | final | v1 assim | -; AlphaEarth annual embeddings | annual | 2024 (as in the paper) | 2027-06; NLCD impervious | irregular | 2021 | -; MODIS VCF MOD44B | annual | 2023 | 2027-03; WorldPop 1 km | final | 2020 | -; GRIP4 | final | 2018 | -"
---

# Gulf South daily-maximum surface NO2 (TEMPO + machine learning)

A satellite sees the NO2 column overhead, not the air at nose height. Murray et al. (2026) learned
the link between the two in the Gulf South: TEMPO's hourly columns, made into daily statistics and
neighbourhood features, plus weather, a chemistry model, land and population layers and Google's
AlphaEarth Foundations embeddings, fit to the daily maximum of hourly NO2 at about 60 EPA
monitors. The model then predicts every 0.01 degree cell, including the many with no monitor.

This skill rebuilds that pipeline from the article and its supplement, without the authors' code,
weights or grids (their code is public but unlicensed, so none of it is used here). It runs
LightGBM only, which the paper reports within 0.03 ppb of its ensemble (SI S6).

Paper: Murray, Kolker, Kirshenbaum & Hughes, "Advancing Regional NO2 Estimation Using Machine
Learning, TEMPO Satellite Data, and Geospatial Embeddings", ACS ES&T Air 3(11):3067-3081 (2026),
doi 10.1021/acsestair.6c00187 (CC BY-NC-ND 4.0).

## Validation status

Evidence tier: **published method** (citing the paper), since the pass rule below passed on
2026-12-10. It was **exploratory** until then. The 90% intervals stay UNVALIDATED, and near-road
performance is poor; see the last result at the end of this section.

**Pass rule, declared 2026-12-10, before any TEMPO value or model input was read against a
monitor.** The two thresholds (10% and 3%) were chosen by the user that day; the rest was written
then, from the article and SI only. Any later change is labelled post hoc.

*Inputs, both configurations.* Target: AQS 42602 hourly, "Date Local" (local standard time), daily
maximum of hourly values, days with any missing hour dropped; where a site has more than one
complete POC that day, the lowest POC. Sites: every 42602 site inside the box with a complete day
in 2023-08-02 to 2025-06-30. TEMPO V04 L3, `main_data_quality_flag == 0`; scans assigned to local
days at UTC-6; a scan with more than 5% of box cells missing after the QA filter is dropped, the
rest median-filled then Navier-Stokes inpainted (OpenCV), then bilinear to the 0.01 degree grid; a
cell-day with fewer than 4 kept scans gets no TEMPO features. No lagged-scan or lag-day fill: rows
with no TEMPO features stay in, as missing values (LightGBM's native handling). Morning
07:00-11:59, afternoon 12:00-18:00 local standard time. GEOS-CF v1, gridMET, AlphaEarth 2024 for
every year (mean of the de-quantized vectors in the cell, renormalized to unit length), DEM, NLCD
impervious, MODIS VCF, WorldPop, GRIP4. Features: the 138 in SI S4.
- **Config P (paper).** As above; effective cloud fraction enters only as a feature; all sites,
  near-road included.
- **Config S (shipped).** As P, plus: cells with effective cloud fraction >= 0.2 are removed from
  each kept scan after the 5% rule and are not inpainted, so per-cell statistics use cloud-free
  observations only (still >= 4, else missing), and the window, sector and gradient features use
  NaN-aware (normalized-convolution) operators. EPA near-road monitors (AQS Networks field "NEAR
  ROAD") are excluded from training and from S's score.

*Model and folds.* LightGBM on all 138 features. 10-fold group CV, all of a site in one fold, folds
stratified by state. Optuna (TPE, seed 0), 100 trials over the SI S5 LightGBM ranges, tuned on
fold seed 0; the tuned parameters are then scored on fold seeds 1-5 (re-randomized, as the paper's
Table 2). RMSE pooled over all out-of-fold predictions per seed, then averaged over seeds. Each
configuration and its baseline is tuned separately with the same budget.

*Pass requires all three:*
1. **Reproduction (P):** mean RMSE <= 7.67 ppb (Table 2 LightGBM 6.975 + 10%).
2. **Satellite value (S):** S beats S-noTEMPO (every feature whose SI S4 source names TEMPO
   dropped: `eff_cloud_fraction_mean`, advection, divergence, vorticity, stagnation, every
   `no2_*`) by >= 3% RMSE on the seed mean, and by >= 3% in at least 4 of the 5 seeds.
3. **Shipped accuracy (S):** mean RMSE <= 7.67 ppb on S's own (non-near-road) sites.

*Reported, not gated:* rows against the paper's 34,495; share of station-days with no TEMPO
features; near-road sites' RMSE under S; spatial and temporal R2; train-before-2025 / test-2025;
per-cell 90% interval (LightGBM quantile 0.05/0.95) coverage on held-out sites. Intervals print
as UNVALIDATED unless that coverage is within 0.85-0.95.

*On failure:* the surface stays `exploratory`, prints `UNVALIDATED`, and is not reported as a
finding. No loosening of the thresholds or the configurations after a run.

**Last result: PASS, 2026-12-10** (59 sites, 26,325 station-days against the paper's 34,495,
i.e. 76%; 8 near-road sites).
1. P: mean RMSE 6.758 ppb over fold seeds 1-5 (6.717-6.815), limit 7.67; the paper's LightGBM
   6.975. Not like-for-like: fewer rows and the inputs in the table below differ.
2. S 5.987 ppb against S-noTEMPO 6.217: 3.7% better on the mean (ratio 0.963). Per seed 4.4%,
   2.9%, 3.8%, 3.5%, 3.8%: seed 2 misses 3% by 0.1 point, so the "4 of 5" condition is met
   exactly, with no margin.
3. S: mean RMSE 5.987 ppb, limit 7.67.

Reported: station-days with no TEMPO features 5.8% (P), 40.2% (S, after cloud screening).
Spatial / temporal R2 (seed 1) P 0.67 / 0.59, S 0.78 / 0.60. Train before 2025, test 2025: P
5.83 ppb (R2 0.71), S 5.67 (R2 0.68); its spatial R2 of 0.96-0.97 is not a spatial holdout, since
the test sites are in training. **Near-road sites under S: RMSE 10.52 ppb, R2 0.19** (2,952
station-days): the shipped model does not carry to roadside monitors. **90% intervals:
UNVALIDATED** (held-out coverage 0.65, band 0.85-0.95); do not present them.

Implementation changes after the rule was declared, none touching it: folds fit in parallel
processes, and `train` keeps the Optuna study in SQLite so it can resume. A fresh study still
uses TPE seed 0; in a rerun after a crash, trials 0-84 came out identical to the first run.

Prediction path, 2026-12-11: `build_table` through the refactored row assembly reproduces the
P and S tables to 1e-12 relative; `parity` at 22-051-1001 PASS on the monitor's own cell (465
rows, maximum relative difference 2.2e-16) and inside a 2,850-cell parish window (1.4e-15,
largest on `pr`). In that window 26% of cells had no MODIS VCF value (the whole 5 × 5 pixel
block is water or fill) and so fall outside the area of applicability.

## Choices the article leaves open

Each was fixed before any model run and is part of what the pass rule tests.

| Point | Article | Here |
|---|---|---|
| TEMPO version | V3 | V04 (V3 ended 2025-09-16; V4 fixes V3's morning low bias) |
| Inpainting vs regridding order | not stated | inpaint on the native 0.02 degree grid, then bilinear |
| What "5% missing" counts | "pixels" | box cells failing the QA flag (clouds are not QA failures in V04: median 0.6% of cells fail QA, 58% have cloud fraction >= 0.2) |
| GEOS-CF | v1 through Earth Engine | v1 through NCCS OPeNDAP, daily mean over the local day, bilinear |
| gridMET | Earth Engine | THREDDS NCSS, bilinear (wind direction nearest) |
| Elevation | CGIAR SRTM | Copernicus GLO-90, cell mean |
| Impervious | NLCD, year not stated | NLCD 2021 percent impervious, cell mean, as a fraction |
| MODIS vegetation | "land cover products" | MOD44B VCF 2023, mean of the 5 x 5 250 m pixels at the cell |
| AlphaEarth regridding | "regridded" | mean of the 160 m overview pixels (themselves renormalized means of 10 m pixels) whose centres fall in the cell, renormalized |
| `no2_local_std` window | not stated | 3 x 3 |
| `pollution_grad_mag` | same wording as `no2_grad_mag` | Sobel magnitude of the daily maximum field (`no2_grad_mag` uses the daily mean) |
| Wind-aligned sector | "most closely aligned with wind direction" | the sector the wind comes from (gridMET `th`) |
| Gradient units | not stated | per 0.01 degree cell |
| Effective cloud fraction mean | TEMPO | over all kept scans at the cell, in both configurations |

## Accounts and data

- **Earthdata login** (free, personal) for TEMPO, kept in `~/.claude/bayou-credentials.md` as
  `EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD`. The password goes only to `urs.earthdata.nasa.gov`.
  The TEMPO granules are downloaded separately (one V04 L3 subset per scan for the box, about
  1.4 MB each, 9,564 for the paper's period, 11.6 GB); `tempo` reads a folder of them.
- Everything else needs no account.
- **Sizes for the paper's period**, to state before asking the user: AQS 95 MB; GEOS-CF about
  400 MB moved (box-wide hourly blocks; the server's cost is per time step), about 5 MB kept as
  daily means; gridMET 19 MB; AlphaEarth about 380 MB (23 tiles' 160 m overviews, cached for the
  surface); WorldPop 51 MB (its server refuses range reads); GRIP4 4 MB; NLCD, DEM and MODIS
  windows under 10 MB. The GEOS-CF fetch takes 3-4 hours.
- Every command takes `--data DIR`. Large data belongs wherever the user keeps it, never in the
  plugin.
- Licences and attribution: TEMPO, GEOS-CF, gridMET, AQS, NLCD, MODIS are US government data.
  "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google
  DeepMind" (CC BY 4.0). WorldPop CC BY 4.0. GRIP4 (Meijer et al. 2018) and Copernicus GLO-90
  (© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS
  by the European Union and ESA) per their terms. A published map must carry these.

## Script

```bash
SNO2="uv run -q --no-project --with numpy --with scipy --with netCDF4 --with opencv-python-headless \
  --with rasterio --with pyproj --with requests --with truststore --with duckdb --with pandas \
  --with lightgbm --with optuna --with scikit-learn --with shapely python -I ${CLAUDE_PLUGIN_ROOT}/skills/surface-no2/sno2.py"
$SNO2 health
$SNO2 fetch aqs --data DIR          # then: fetch gridmet | aef | static (need sites) | geoscf
$SNO2 sites --data DIR              # daily-max target, site list, near-road flags
$SNO2 tempo --data DIR --tempo TEMPO_DIR
$SNO2 table --data DIR              # features/table_P.csv and table_S.csv
$SNO2 train --data DIR --config P   # then S and S-noTEMPO; each is 100 Optuna trials x 10 folds
$SNO2 report --data DIR             # applies the pass rule -> results/result.json
```

Order: `fetch aqs`, `sites`, then the other fetches (they read the site list), `tempo`, `table`,
`train` three times, `report`. Fetches resume; a finished file is skipped. `train` takes about
an hour per configuration on a laptop and resumes after a crash from `results/<config>_study.db`.
Keep its `--data` on local disk, since SQLite locking is unreliable on network shares; copy the
results elsewhere afterwards.

### Predicting a grid

```bash
$SNO2 parity  --data DIR --tempo TEMPO_DIR --out OUT --parish "St. Charles" --state LA
$SNO2 predict --data DIR --tempo TEMPO_DIR --out OUT --parish "St. Charles" --state LA
```

The window is the parish polygon (Census
TIGERweb, `--parish` is the BASENAME) buffered by `--margin-km` (default 5) and snapped to the
grid, or `--bbox S,W,N,E`. The period defaults to the training period, 2023-08-02 to 2025-06-30;
`--end` may run to 2025-12-31 if GEOS-CF and TEMPO have been fetched that far (GEOS-CF v1 ends
2026-01-02). gridMET (one request per variable for the window), a MODIS VCF subset per band, NLCD
and AlphaEarth tiles are fetched for the window into `OUT/work_<window>_<start>_<end>`
(`--work` to override); the run states the download size first and stops over 50 MB unless
`--yes`.

Every map cell is a "pseudo-site" run through the same TEMPO, gridMET, GEOS-CF and row-assembly
functions as the training table, so its features are computed as a monitor's were. `parity`
proves it: it rebuilds the config-S training rows of the monitor nearest the window (Kenner,
22-051-1001, for St. Charles) through the prediction path, inside the window when the monitor's
cell is in it, and compares every feature with `features/table_S.csv` (equal if both missing,
else within 1e-6 relative). `predict` refuses to run unless `parity.json` in its work folder
passed and was made by the current `sno2.py`.

`predict` refits config S on all its training rows with `results/S_params.json` (no model was
saved; `--results DIR` reads `S_params.json`, `result.json` and `S_oof_seed1-5.csv` from another
train/report output folder, and a missing `result.json` stops the run rather than guessing the
tier) and writes `OUT/no2_<window>_<start>_<end>.nc`: `no2_dmax` (time, lat, lon, ppb),
`has_tempo` (cell-days with TEMPO data after cloud screening), period `mean`, `median`, `p90`,
`season_mean` (DJF, MAM, JJA, SON), `n_days`, `dist_monitor_km`, the area-of-applicability
dissimilarity `di` and flag `aoa`, and `in_polygon`; attributes carry the tier, pass-rule date,
caveat, CAMRA line, attribution, parameter hash and the local check. A GeoTIFF of the period mean
sits beside it. The local check prints, for each config-S monitor within 25 km of the window,
its out-of-fold RMSE and bias over seeds 1-5 (reported, not gated). No intervals are written.

**Area of applicability.** Meyer & Pebesma (2021, Methods Ecol. Evol. 12:1620): predictors
standardized and weighted by the final model's gain importance; the dissimilarity index is the
distance to the nearest training site over the mean pairwise distance; the threshold is the
upper whisker (Q75 + 1.5 IQR, capped at the maximum) of the training sites' cross-validated DI
(fold seed 1). Deviation from the method's default: only the location predictors (the static
layers and the AlphaEarth embedding) are used, one row per training site, because the
time-varying predictors span the same range across the region every day and the question for a
map cell is spatial extrapolation. A cell with any missing location predictor is outside.
`no2-exposure` turns the grid into block-group, fenceline and monitor-siting results.

## Presenting a result

- Lead with the tier and, unless the rule passed, `UNVALIDATED: pass rule failed (date); this is
  not a finding.`
- Give RMSE in ppb with the comparison: the paper's 6.975 ppb, the no-satellite baseline, and
  the near-road result separately.
- Never present a cell's value as what a person breathed, an exceedance, or an attainment status.
- Say which inputs differ from the paper's (the table above) whenever comparing with it.
- For a predicted grid, give the local check and the area-of-applicability share with any map
  or area value, and say the value is a modeled 1 km daily maximum.

## Limits to carry into every output

- A modeled daily maximum over a 1 km cell, not a point concentration. Peaks at a fenceline, a
  roadside or a stack plume are averaged away; the paper underpredicts the top decile by 9.1 ppb.
- The model cannot show NAAQS attainment or non-attainment (the authors say so too).
- Monitors are sparse and clustered (Houston, Dallas-Fort Worth, San Antonio, Baton Rouge); the
  river parishes between Baton Rouge and New Orleans (St. Charles, St. John, St. James) have no
  NO2 monitor, so predictions there are extrapolation. The paper's weakest group is rural sites
  within 5 km of a large NOx source.
- GEOS-CF v1 ends 2026-01-02, so this model cannot predict later days without retraining on v2.
- Outputs are leads, not violation evidence. Louisiana's CAMRA (La. R.S. 30:2383.1 et seq.)
  limits how non-reference monitoring data may be used; see bayou's
  `skills/public-air-monitors/references/louisiana-camra-guidelines.md`.
