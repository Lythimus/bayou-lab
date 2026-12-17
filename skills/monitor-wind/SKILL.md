---
name: monitor-wind
description: "A monitor's hourly pollutant record set against the wind, with the statistics of openair (Carslaw & Ropkins 2012) ported to Python: wind, pollution and percentile roses, polar frequency, the conditional probability function (CPF, Ashbaugh et al. 1985) with a circular-shift permutation test, the smoothed bivariate polar surface and its CBPF, and bearings from the monitor to candidate sources. Inputs are bayou's reference-schema rows (bayou:public-air-monitors aqs.py) or a plain CSV, with wind from the monitor site's own AQS record or the nearest ASOS station through Iowa Environmental Mesonet, joined on UTC hours. Also labels multi-hour samples (canisters, sorbent tubes, receptor-model contributions) with their wind sector for bayou-lab:source-apportionment (experimental). The counting statistics and the polar surface reproduce openair 3.2.0 (test A); CPF's Louisiana ground-truth test (B) was INCOMPLETE, so CPF and the roses are exploratory and the polar surface is published method. It never names a source: a facility is reported only as lying on, beside or outside the peak bearing."
argument-hint: health | join --pollutant F|--plain F (--wind F|--asos ID|--asos-auto) --out F | roses --joined F --out DIR | cpf --joined F|--series F --out DIR | polar --joined F [--stat cpf] --out DIR | sectors --samples F --out DIR | validate openair [--install] | validate sources --data-dir D --sites F
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "annual"
  freshness-watch: "IEM ASOS request service (mesonet.agron.iastate.edu/cgi-bin/request/asos.py: station, data=sknt,drct, tz=Etc/UTC, day2 exclusive) and network GeoJSON (geojson/network.php?network=LA_ASOS); AirData hourly_WIND zips (parameter codes 61101-61104, units Knots/Degrees Compass) and file_list.csv; bayou reference-data-schema.md columns and aqs.py; CRAN openair (3.2.0 used in test A, 2026-12-16; windRose, pollutionRose, percentileRose, polarFreq, polarPlot conventions); scipy RBFInterpolator (thin_plate_spline, smoothing) API; CAMRA (La. R.S. 30:2383.1 et seq.) and its pending challenge"
---

# Monitor and wind (roses, CPF, polar surfaces)

When a monitor's high readings arrive mostly from one direction, that direction is worth a look.
This skill lines a monitor's hourly record up with the wind and computes the statistics that air
quality practice uses for it, following the R package openair, in Python. R is needed only to
re-run the validation.

The subcommands keep openair's statistics but not all of its row rules. Here a calm hour is one
below 0.5 m/s (openair: exactly 0), a direction on a sector boundary goes to the clockwise sector
(openair: the anticlockwise one), speed and concentration bands include their lower edge (openair:
their upper edge), and rose shares are of hours with a direction (openair: of all hours with a
speed). A rose made here can therefore differ from openair's by the hours those rules move.

What it computes:

- **Roses.** The wind rose (share of hours by direction and speed), the pollution rose (by
  direction and concentration), the percentile rose (concentration percentiles by direction) and
  polar frequency (a statistic per speed x direction bin).
- **CPF.** Per 30 degree sector, the share of the sector's hours at or above the 90th percentile
  of all non-calm hours (Ashbaugh et al. 1985). Sectors with fewer than 30 hours are shown but
  never chosen as the peak. A permutation test shifts the wind series against the concentration
  series by at least 7 days, 999 times, and reports how often the shifted peak CPF reaches the
  real one.
- **Polar surface.** A smoothed surface of the mean, or of CPF (CBPF), over wind speed and
  direction, like openair's `polarPlot`. openair fits it with mgcv; here a thin-plate spline with
  its smoothing chosen by GCV does the same job (test A compares the two).
- **Bearings.** For each candidate source (`--source NAME,lat,lon`, or the JSON from bayou's
  `ldeq-eric-emissions eric.py sources ... --json`), its bearing and distance from the monitor and
  whether that bearing lies in the peak sector, beside it, or outside it.
- **Sample sectors (experimental).** The dominant wind sector of each multi-hour sample, and CPF
  over a series of such samples, for `bayou-lab:source-apportionment` contributions.

## Script

```bash
MW="uv run -q --no-project --with numpy --with pandas --with scipy --with matplotlib \
    --with requests --with truststore python3 ${CLAUDE_PLUGIN_ROOT}/skills/monitor-wind/mwind.py"
AQS="python3 ${BAYOU_ROOT:-../bayou}/skills/public-air-monitors/aqs.py"

$MW health                                   # IEM and AirData reachable; R oracle present?

# 1. rows from bayou (SO2 at one site; wind from the same site if it has any)
$AQS airdata --file hourly_42401 --year 2024 --state LA --county 033 --site 0009 --out so2.csv
$AQS airdata --file hourly_WIND  --year 2024 --state LA --county 033 --site 0009 --out wind.csv

# 2. join on UTC hours (site wind, a named ASOS station, or the nearest one)
$MW join --pollutant so2.csv --wind wind.csv --out joined.csv
$MW join --pollutant so2.csv --asos-auto --out joined.csv
$MW join --plain sensor.csv --time-col time --value-col pm25 --tz America/Chicago \
    --lat 30.0 --lon -90.4 --asos MSY --low-cost --out joined.csv

# 3. statistics (each writes CSVs, PNGs and a report with its tier line)
$MW roses --joined joined.csv --out roses/
$MW cpf   --joined joined.csv --source "Plant A,30.01,-90.38" --out cpf/
$MW polar --joined joined.csv --stat cpf --out polar/

# 4. experimental: wind sector per multi-hour sample, CPF over samples
$MW sectors --samples canisters.csv --start-col start --duration 24h --tz Etc/GMT+6 \
    --wind-hourly joined.csv --out sectors/
$MW cpf --series contributions.csv --time-col Date --value-col "Factor 1" --duration 24h \
    --tz Etc/GMT+6 --wind-hourly joined.csv --out cpf-series/

# validation (SKILL.md, Validation status)
$MW validate openair [--install]             # test A; needs R
$MW validate sources --data-dir D --sites D/testB-sites.json   # test B
```

Exit codes: 1 a test failed, 2 usage, 3 no data, 4 a gate refused (station too far), 5 a source
is down or a test is INCOMPLETE.

Pass `--low-cost` to `join` whenever the pollutant data come from a low-cost sensor rather than an
FRM/FEM monitor. Every report from that joined file then carries the CAMRA block.

## Time, calm and distance rules

- Everything is joined on the **UTC hour**. AQS values are hour-beginning in local standard time
  (in Louisiana, `Etc/GMT+6`, never shifted for daylight time); bayou's `sample_start_utc` is
  used as is. ASOS observations within an hour are averaged: speed as a scalar mean, direction
  from the mean wind vector of the observations that carry one.
- An hour is **calm** when its mean speed is below 0.5 m/s, and **variable** when it is not calm
  but has no usable direction (ASOS `VRB` or missing). Both are left out of every directional
  statistic and counted in each report. CPF's threshold is taken over all non-calm hours.
- At the site, AQS's resultant (vector) speed and direction (61103/61104) are used when both are
  present, otherwise the scalar pair (61101/61102). Knots and mph are converted to m/s.
- **Station distance.** Wind from an ASOS station (or another site) more than 10 km from the
  monitor is reported with a warning. Past 25 km, `join` refuses (exit 4) unless
  `--max-station-km` is raised; the warning then stays in every report.
- Sectors are centred on 0, 30, ..., 330 degrees: north holds [345, 15).

## Presenting a result

Read the tier line at the top of each report first. Then report:

- the period, the hours used, and how many were calm or variable;
- the wind source and its distance;
- the peak sector, its CPF and the permutation p;
- each candidate's bearing, in the skill's own words ("lies in the peak sector", "is adjacent to
  the peak sector", "is outside the peak sector").

A peak sector is a direction, not a source. With several facilities on one bearing, or wind from
a distant station, say so.

## Validation status

Evidence tier per subcommand is set from these results. A subcommand without a passing test is
`exploratory`; a failed one prints `UNVALIDATED`.

### Test A: reproduction of openair (pass rule declared 2026-12-16, before the run)

Data: openair's bundled `mydata` (Marylebone Road, London, 1998-2005, hourly), exported by
`oracle.R` from the CRAN openair installed in `~/.cache/bayou-lab/R/openair-<version>`. The
version is recorded with the result. The Python side runs the skill's own functions with
`rule="openair"`, which swaps in openair's row rules listed above: which rows each statistic
keeps, the sector boundary, band closure, the denominator and the speed binning. So test A checks
the statistics and the shared code around them (sector assignment, banding, tabulation) under
openair's rules, not the default rules the subcommands run with. The polar surface has no rule
switch, but test A keeps calm hours in it, as openair does, while `polar` drops calm and variable
hours. Run the default way on the same data (calm below 0.5 m/s: 110 hours; no direction: 219),
the surfaces still correlate with openair's at r = 0.998 (mean and CPF), with the highest cell at
231 degrees in both (openair: 225 for the mean, 231 for CPF). That check is not part of test A.

Pass:

- **Counts:** wind rose, pollution rose (`nox`, `so2`), percentile rose (`nox`, `so2`) and
  polar-frequency (`frequency`; `mean` of `nox` and `so2`) bin values match openair to a relative
  1e-6, scored as |python - openair| <= 1e-6 x max(1, |openair|); integer counts must be equal.
  - Rose cells are compared after differencing openair's cumulative `Interval` columns; the
    per-sector `freqs` counts are compared exactly.
  - openair's `calm`, `mean.wd` and `panel.fun` columns are rounded or formatted for display and
    are not scored. (openair's calm percentage also counts non-calm hours with no direction.)
  - The pollution-rose break points are scored as their own item (equal to 1e-9), so a fault in
    the break rule is not reported as a counting fault.
- **Surfaces:** the polar surface of `nox` (mean) and its CBPF (`cpf` at the 90th percentile)
  correlate with openair's at Pearson r >= 0.95 over the cells openair fills, and the direction of
  the highest cell is within 10 degrees of openair's. Cells are matched by grid index on the
  201 x 201 grid. Cells openair fills and this skill leaves blank are counted; more than 5% of them
  fails the item.
- The surface smoother (full-rank thin-plate spline, smoothing chosen by weighted GCV over
  10^-3..10^3, 25 values) was fixed before this test was run and is not tuned to it.

Procedure: the R-to-Python plumbing is checked first on a synthetic frame (seeded, with calm,
missing-direction, missing-value, integer-speed and boundary-direction hours). The scored run on
`mydata` is made once and its result recorded here, whatever it is.

Outcome rules: if the counts pass and a surface fails, the roses and polar frequency are
`published method` and `polar` is `exploratory`. If the counts fail, the skill does not ship.

Result, 2026-12-16 (openair 3.2.0, R 4.5.2, cache library 14.6 MB; `validate openair`):
**PASS.**

- Counts: all 13 items pass. Largest difference 5.1e-13 (polar-frequency means); the frequency
  counts and per-sector counts are equal. Pollution-rose breaks equal openair's (`nox` 0-350 by
  50, `so2` 0-10 by 2, each with the data maximum appended).
- Surfaces, over the 18,969 cells openair fills (none left blank here):
  - `nox` mean: r = 0.998; highest cell at 225 degrees in both.
  - `nox` CPF at the 90th percentile: r = 0.999; highest cell at 231 degrees (openair) and 225
    degrees (here), 6.3 degrees apart.
- The plumbing check on the synthetic frame (seed 11) ran first, with the same items all passing.
  The first computation on `mydata` was the `-m oracle` unit test, which asserts only the counts
  and writes to a temporary file; the recorded run above followed it. Both are deterministic, so
  the two runs give the same numbers.

Test A alone does not make the roses `published method`. Per the rule below, that also needs test
B. `polar` is `published method` on test A's surface result.

### Test B: Louisiana source-oriented SO2 monitors (pass rule declared 2026-12-16, before any SO2 value is read)

Does CPF point toward the facility a monitor was sited to watch?

- **Sites**, chosen from documents before any concentration is read: every Louisiana SO2 monitor
  that LDEQ's 2026 Annual Monitoring Network Plan (EDMS 15148052) lists with a source-oriented
  objective naming one facility. If the plan gives no objectives, EPA's SO2 Data Requirements Rule
  and designation records for the source are used. Sites with several named sources are reported
  but not scored. The frozen site list and its SHA-256 are recorded with the result.
- **Inclusion:** the named source's coordinates (FRS or ERIC release points; the stack nearest the
  monitor if several) are 0.5-20 km away; 2023-2024 holds at least 75% complete hourly SO2; wind
  comes from the site or from an ASOS station within 10 km.
- **Statistic:** CPF over 30 degree sectors at the 90th percentile, calm hours excluded,
  2023-01-01 to 2024-12-31 UTC.
- **Site pass:** the source's bearing lies in the peak sector or an adjacent one, and the
  permutation p < 0.05.
- **Overall pass:** at least 3 sites scored and at least 80% of them pass. Fewer than 3 scored
  sites makes the test INCOMPLETE, and `cpf` stays `exploratory`.

After A and B: `cpf` and the roses are `published method` if both pass. `polar` follows test A's
surface result. `sectors` and `cpf --series` are `exploratory` (no test). Test B shows only that
CPF on Louisiana reference monitors points at the source they were sited for. It does not show
that a peak sector at any other monitor identifies a source.

Result, 2026-12-16 (`validate sources`, run once): **INCOMPLETE** (0 sites scored; the rule needs
3).

- LDEQ's 2026 plan (EDMS 15148052, dated 2026-03-24) gives each monitor an objective but names
  no facility. Two SO2 monitors are "Source Oriented": Norco 22-089-0006 (p. 13) and Chalmette
  Vista 22-087-0007 (p. 9). Meraux, Marrero, Port Allen, Shreveport Airport, Westlake and the
  Capitol trace-level monitor have background, population or high-concentration objectives and
  were not candidates.
- The spec's fallback to EPA's designation records was used only to name each of the two
  monitors' sources (a ruling made before any SO2 value was read, since the plan does give
  objectives).
  - Norco: EPA's Round 3 Louisiana designation document (December 2017, Table 2, p. 4) names one
    source, Rain CII Carbon's Norco calcining plant. Its nearest SO2 stack in ERIC 2025 (REQT6) is
    1.3 km from the monitor, and 96% of 2023-2024 hours hold SO2. But the site has no wind record,
    and the nearest Louisiana ASOS station (New Orleans, MSY) is 15.4 km away, past the 10 km
    rule. The site was not scored.
  - Chalmette Vista: EPA's 2013 St. Bernard designation document (Table 3) lists three facilities
    within 3.4 km and names no single source, so the site is reported and not scored.
- So the verdict follows from the documents, the SO2 coverage check and the wind-station
  distance. No CPF was computed for the test.
- The frozen site list (`testB-sites.json`, SHA-256
  80aa33c617647127c7ab5a2a1faa84760bca26435ce0ecd22357187c29df1296) and the result JSON are kept
  with the test data, outside this repository.

Consequence: `cpf` and the roses stay `exploratory`. Test A shows their statistics match
openair's under openair's row rules; nothing yet shows that a CPF peak at a Louisiana monitor points at its source. A
different site rule (for example, counting "High Concentration" SO2 monitors, or the 1-hour SO2
monitors of other states) would be a new test, written after this result.


## Limits to carry into every output

- This output is a lead, not evidence. A sector with high CPF says that when concentrations were
  high the wind tended to come from that direction. It does not identify a source.
- Wind measured away from the monitor, terrain, the river, sea breezes and recirculation, and
  several sources on one bearing all weaken the reading.
- Under La. R.S. 30:2383.10, monitoring data cannot by itself show that a stationary source is in
  violation. For low-cost sensor data, CAMRA (La. R.S. 30:2383.1 et seq.) adds the uncertainty
  block that `--low-cost` prints; bayou's
  `skills/public-air-monitors/references/louisiana-camra-guidelines.md` is the reference.
