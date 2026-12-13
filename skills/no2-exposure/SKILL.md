---
name: no2-exposure
description: "Who lives where modeled NO2 is highest, from a daily-maximum NO2 grid in surface-no2's NetCDF format (any parish or box in the Gulf South surface): population-weighted NO2 per 2020 Census block group and tract joined to ACS 5-year race and ethnicity, income below twice poverty and age, with CDC SVI tract ranks; each group's population-weighted mean (for example Black residents against white non-Hispanic residents); each block group's worst days and seasonal means; rings 0-1 mile and 1-3 miles around facilities emitting at least 100 tons a year of NOx compared with the rest of the parish; and ranked cells for new monitors by POD and QR column pivoting (Manohar et al. 2018), tested against random placements by a pre-declared rule, with the daily field exported for mrDMDcc. Use for environmental-justice exposure comparisons, fenceline-community questions and monitor-siting proposals. Carries the grid's tier and caveats: a modeled estimate, not a measurement, never an exceedance or attainment status, and a lead under Louisiana's CAMRA, not evidence. Where the NO2 comes from is left to satellite-nox and source-apportionment."
argument-hint: areas --grid G --parish NAME --state XX --out DIR --cache DIR | fenceline --grid G --facilities CSV --parish NAME --state XX --out DIR --cache DIR | siting --grid G --parish NAME --state XX --existing CSV [--n 10] --out DIR --cache DIR | report --dir DIR
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "annual"
  freshness-watch: "TIGERweb Tracts_Blocks MapServer layer 2 (2020 Census blocks, POP100, INTPTLAT/INTPTLON) and layer 0 (tracts), State_County layer 1 (counties); api.census.gov ACS 5-year (key required since 2026; keyless fallback data.census.gov/api/access/data/table, undocumented) tables B03002, C17002, B01001 at block group; CDC/ATSDR SVI service read by bayou ejscreen-report svi.py; surface-no2 predict NetCDF variables and attributes (no2_dmax, mean, p90, aoa, in_polygon, dist_monitor_km; tier, pass_rule_date, config)"
  freshness-sources: "2020 Census block populations | final | 2020 | -; ACS 5-year block groups | annual | 2020-2024 | 2026-12; CDC/ATSDR SVI | 2y | 2022 | 2027-06"
---

# NO2 exposure: where it is highest and who lives there

`surface-no2 predict` gives a daily-maximum NO2 estimate for every 0.01 degree cell of a parish.
This skill turns that grid into the questions people ask about it: which neighbourhoods carry the
highest modeled NO2, who lives in them, how the people closest to large NOx sources compare with
the rest of the parish, and where a new monitor would tell us most about the modeled field.

It reads only the grid file, Census and CDC public services, and a facility list you supply, so
it works on any grid with the same variables and attributes (the authors' own grids, if they are
ever released, included).

## Validation status

Evidence tier: **inherited from the grid**. `areas` and `fenceline` are arithmetic on the grid,
so they carry its tier unchanged (`published method` for surface-no2 config S, whose pass rule
passed 2026-12-10) and never upgrade it. A grid whose tier is `exploratory` or `failed` makes
every output print `UNVALIDATED`.

Checks that stop a run rather than report: any populated Census block whose internal point falls
outside the grid or in a cell with no prediction (listed by GEOID); the block download not
matching TIGERweb's own block count and population sum for the parish; the parish
population-weighted mean computed from blocks differing by more than 1e-9 from the same mean over
block groups.

**Siting pass rule, declared 2026-12-10 before any siting run** (the 0.8 was set by the user; any
later change is post hoc): fit the POD on days before 2025-01-01; on the 2025 days, reconstruct
the window's field from the picked cells (plus existing monitors) and compare with 100 random
placements of the same number of populated cells (seed 0). Pass if the picks' reconstruction
RMSE is ≤ 0.8 × the random median and below at least 95 of the 100. This tests only that the
picks capture the modeled field, not real NO2; outputs say so. On failure every siting output
prints `UNVALIDATED: siting pass rule failed (2026-12-10)` and the ranks are not reported as a
finding.

**Last result: PASS, 2026-12-11**, on one Louisiana parish window of a surface-no2 config-S grid
(2,850 cells, 10 picks, no existing monitor inside the window; POD fit on 518 days, tested on
181 days of 2025): picks' reconstruction RMSE 2.95 ppb against a random median of 16.19 (ratio
0.18, needs ≤ 0.8), below all 100 random placements (needs 95); the best random placement
scored 4.89. The random placements' RMSE is heavy-tailed (up to 585 ppb), so the median, not the
mean, is the fair comparison. Four of the ten picks were cells with 12 or fewer residents and two
were outside the grid's area of applicability: the ranks capture the modeled field, and whether a
pick is a usable site is a separate check.

## Inputs

- **Grid:** NetCDF with `lat`, `lon` (ascending cell centres), `mean` and `p90` (lat, lon) and,
  for `siting` and the worst-days table, `no2_dmax` (time, lat, lon) with time in days since
  1970-01-01; `aoa`, `in_polygon` and `dist_monitor_km` are used when present. Global attributes
  `tier`, `pass_rule_date` and `config` are required; `caveat`, `camra` and `attribution` are
  passed on. Missing ones stop the run by name.
- **Facilities (fenceline):** CSV `name,id,lat,lon,nox_tpy,year,units`, one row per facility,
  NOx in tons per year (`units` must say tons; a blank coordinate or NOx, or any other unit,
  stops the run naming the row). For Louisiana, build it with bayou's `ldeq-eric-emissions`:
  `eric.py radius <lat> <lon> --radius-m <parish half-width + 4,900> --pollutant "Nitrogen Oxides"
  --year <latest>` gives each facility's coordinates and tons, including those just outside the
  parish; `eric.py parish "<name>" --pollutant NOx --year Y` plus bayou `facility-coordinates`
  is the alternative. Keep the list in your project folder, not here.
- **Existing monitors (siting):** CSV with `lat`, `lon` (and any other columns). Monitors whose
  cell lies in the parish are held fixed; all are used for the distance column.
- **Census:** fetched and cached in `--cache`. ACS needs `CENSUS_API_KEY` (environment, or a
  `CENSUS_API_KEY: <key>` line in `~/.claude/bayou-credentials.md`); without one the script
  falls back to data.census.gov's table endpoint, which is what that site calls but is not a
  documented API.

## Method

- **Areas.** Each 2020 Census block is placed in the cell holding its internal point; block group
  and tract values are population-weighted means of their blocks' cells (period mean and 90th
  percentile of daily max), with the population-weighted distance to the nearest training
  monitor and the share of people in cells outside the area of applicability. ACS 5-year (newest
  release that answers): B03002 race and ethnicity, C17002 ratio of income to poverty (below 2.0
  = rows 002-007), B01001 under 5 and 65+; negative sentinel values are missing, and a missing
  denominator gives no percentage. Each group's mean weights block-group NO2 by the group's ACS
  count, which assumes the group is spread evenly within its block group. Worst days: each block
  group's population-weighted daily series, its 10 highest days and seasonal means.
- **Fenceline.** Facilities with at least 100 tons/yr NOx in the list, inside the parish or within
  4,828.032 m (3 miles) of its boundary. Each block goes to `0-1 mi` (≤ 1,609.344 m from the
  nearest such facility), `1-3 mi` (≤ 4,828.032 m) or `rest of parish`; per ring, population,
  population-weighted NO2, demographic shares (block population times its block group's shares)
  and the share outside the area of applicability.
- **Siting.** Field = the parish's cells (`in_polygon` = 1); candidates = those with block
  population. POD of the days-by-cells field (training days only); QR column pivoting on the
  first n + (fixed) modes after projecting out the fixed monitors' directions picks n cells
  (Manohar et al., IEEE Control Systems 38(3):63, 2018). Reconstruction is least squares on the
  POD basis. mrDMDcc (Kelp et al. 2023, code by request) extends this; `field_for_mrdmdcc.npz`
  carries the field (days × cells, coordinates, dates) for it.

## Script

```bash
NO2X="uv run -q --no-project --with numpy --with scipy --with pandas --with netCDF4 --with requests \
  --with shapely --with pyproj python -I ${CLAUDE_PLUGIN_ROOT}/skills/no2-exposure/no2x.py"
$NO2X areas --grid G.nc --parish "St. Charles" --state LA --out DIR --cache DIR/census
$NO2X fenceline --grid G.nc --facilities fac.csv --parish "St. Charles" --state LA --out DIR --cache DIR/census
$NO2X siting --grid G.nc --parish "St. Charles" --state LA --existing monitors.csv --n 10 --out DIR --cache DIR/census
$NO2X report --dir DIR
```

`--parish` is the Census BASENAME. Outputs in `--out`: `areas_block_groups.csv`,
`areas_tracts.csv`, `areas_groups.csv`, `areas_when.csv`, `areas_parish.json`,
`fenceline_rings.csv`, `fenceline_facilities.csv`, `siting.csv`, `siting_test.json`,
`field_for_mrdmdcc.npz`, `report.md`. Every CSV starts with `# ` lines carrying the tier, the
caveats and attribution (read with `comment="#"`).

## Presenting a result

- Lead with the tier, and any `UNVALIDATED` line, before any number.
- Give the local check and the share of residents outside the area of applicability next to
  every area or ring comparison; a value far from a monitor is extrapolation.
- Say "modeled daily-maximum NO2", never what someone breathed, an exceedance or attainment.
- A siting rank is about information on the modeled field, not where NO2 is highest.
- For where the NO2 comes from, point to `satellite-nox` and `source-apportionment`.

## Limits

- The grid's limits carry over (see `surface-no2`): a 1 km cell average that smooths fenceline,
  roadside and plume peaks, underpredicts the highest days, and cannot show attainment.
- The grid cannot resolve the first few hundred metres from a fenceline; the `0-1 mi` ring is a
  cell average.
- ACS block-group estimates carry wide margins of error; the even-spread assumption behind the
  group means hides within-block-group differences.
- Outputs are leads, not violation evidence. Louisiana's CAMRA (La. R.S. 30:2383.1 et seq.)
  limits how non-reference monitoring data may be used; see bayou's
  `skills/public-air-monitors/references/louisiana-camra-guidelines.md`.
