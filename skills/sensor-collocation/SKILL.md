---
name: sensor-collocation
description: "Collocation audit for low-cost air sensors (PurpleAir and similar) against an FRM/FEM reference monitor, using EPA's sensortoolkit 1.1.0 (Kumar et al., Sensors 2025). Takes a group's own sensor CSVs and hourly reference data, either as bayou's reference-data schema from bayou:public-air-monitors aqs.py or as a plain CSV. Averages to 1-hour and 24-hour values with EPA's 75% completeness rule and computes EPA's performance-target metrics: slope, intercept, R², RMSE/NRMSE, SD/CV and uptime. Covers PM2.5, PM10, O3, NO2, SO2 and CO. Scores each metric against EPA's non-regulatory targets (EPA/600/R-20/280 and companion reports) and writes the uncertainty and limitations block that Louisiana's CAMRA (La. R.S. 30:2383.9) asks for with any public release of sensor data, including how many hours exceeded 75% relative humidity, which the published test could not speak to. Use before a community group publishes sensor numbers, to state how far those numbers can be trusted. It is not certification, and it does not make a sensor's data usable as violation evidence."
argument-hint: health | audit --sensor F [--sensor F ...] --reference F [--param PM25] [column/tz options] [--out DIR] | validate durango | validate aqs
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "annual"
  freshness-watch: "sensortoolkit (PyPI 1.1.0, 2024-12-10; github.com/USEPA/sensortoolkit archived, EPA says it will not maintain it) and the pins it needs (Python 3.8, pandas 1.3.5, numpy 1.24.4, statsmodels 0.13.5, seaborn 0.11.2, setuptools<81, lxml<5.4); EPA sensor performance-target reports (EPA/600/R-20/280 PM2.5, R-20/279 O3, NO2/SO2/CO and PM10 reports); the Durango case-study files at pasteur.epa.gov/uploads/10.23719/1531904/; bayou reference-data-schema.md columns; CAMRA (La. R.S. 30:2383.1 et seq.) and its pending First Amendment challenge"
---

# Low-cost sensor collocation audit (sensortoolkit)

A sensor is collocated when it sits beside a regulatory FRM/FEM monitor long enough to compare
the two. EPA's performance-target reports say which numbers to compute from such a comparison
and what values a sensor should reach. EPA's sensortoolkit computes them. This skill runs that
computation on a group's own data and turns the result into the uncertainty statement that has to
go out with any public release of the sensor's readings.

The skill does not write new statistics. It calls sensortoolkit's own averaging, regression,
RMSE, CV and uptime functions with the arguments its `SensorEvaluation` passes, and skips the
interactive setup (`AirSensor`/`ReferenceMonitor` prompt with `input()`). It adds three things:
reading bayou's reference schema, a humidity breakdown, and the CAMRA block.

## Validation status

Evidence tier (bayou-lab README), after the 2026-12-09 tests:
- `audit`'s metrics: **published method**. Test (A) reproduced all 48 values EPA published for
  its own sensortoolkit case study. That shows the skill computes EPA's metrics the way EPA does.
  It says nothing about any particular sensor: each audit's numbers are the finding.
- The bayou reference-schema reader: **not yet tested**. Test (A2) could not run, because AQS
  holds no T640x record for the case-study site (see below). Until a test passes, an audit read
  through that reader carries a note saying the reader is unchecked. It was exercised on synthetic
  rows in bayou's schema, including the stop when more than one monitor matches.
- The humidity breakdown and `--correction`: **exploratory**.

**Pass rule, declared 2026-12-08 before any run of this skill, and before any row of the
case-study data was read.** Only the files' data dictionaries had been read. The target values
had been read: a reproduction needs them.

**(A) Reproduction of EPA's published case study.** Can the skill reproduce the metrics EPA
published for its own sensortoolkit example?
- **Data.** EPA's case-study files, doi 10.23719/1531904
  (`pasteur.epa.gov/uploads/10.23719/1531904/`): `PA01_`, `PA03_` and `PA05_durango_pm25pm10.csv`
  (PurpleAir PA-II-SD, channel A, `PM25a_ATM`, about 80 s records) and `ref-met_durango_may.csv`
  (Teledyne T640x FEM, hourly `PM25`, `TEMP`, `RELHUM`), Durango Complex, Phoenix, AQS 04-013-9812,
  May 2019. The data dictionaries label the concentrations "ppm". They are µg/m³ (the report's
  unit), and nothing is converted.
- **Environment.** The report's own: Python 3.8, sensortoolkit 1.1.0, pandas 1.3.5, NumPy
  1.24.4, Matplotlib 3.7.5, statsmodels 0.13.5, seaborn 0.11.2. Two pins it does not list,
  `setuptools<81` (for `pkg_resources`) and `lxml<5.4` (wheels for 3.8), touch no computation.
- **Rows used.** Every row in the files. Nothing is trimmed and nothing is corrected (the report
  is "out-of-the-box performance").
- **Time zones, settled before any PM value is computed and from temperature only.**
  - For each file, find the hour of day (in the file's own clock) at which mean temperature
    peaks. A peak from 12:00 to 18:59 means the file is local standard time (MST, UTC−7). A
    peak from 19:00 to 02:59 means it is UTC. A peak anywhere else makes the run INCOMPLETE.
  - Check: with both files on UTC, the Pearson r between hourly mean sensor temperature
    (°F converted to °C) and reference `TEMP` must be highest at a lag of 0 among lags −3 to +3
    hours. Otherwise the run is INCOMPLETE.
  - sensortoolkit's index is UTC, so 24-hour means run over UTC days.
  - **Amended 2026-12-09, after an INCOMPLETE run and before any PM value was computed** (the
    run stopped at this check; see Last result). The lag check passes if the best lag is −1, 0
    or +1 hour and r at lag 0 is at least 0.95. It fails if the best lag is 2 hours or more.
    Whichever of −1, 0 and +1 scores highest, the files are used at lag 0, as given.
    sensortoolkit takes timestamps as they are, so lag 0 is what EPA's own run most likely used.
    A reproduction tests EPA's procedure, not the physically best alignment. Temperature cannot
    settle a single hour: a sensor's internal thermometer, in a housing that sunlight heats, can
    run ahead of air temperature, and a reference labelled at the end of the hour would look the
    same.
  - The user reviewed and accepted the amendment on 2026-12-09, after run 2. The acceptance
    came after the result, so the amendment stays labelled as made after run 1.
  - **The single diagnostic if (A) fails, declared with the amendment:** one rerun with the
    reference shifted one hour earlier, labelled post hoc. The verdict stands whatever it gives.
- **Published values to match** (Supplemental1_CaseStudy_PM25_Testing_Report.pdf, page 2, and
  page 1 for the reference range; paper Section 3 for per-sensor RMSE), 48 values in all:
  - per sensor (PA01, PA03, PA05), at 1 hour and 24 hours: R², slope, intercept, uptime and N
    (30 values);

    | | R² 1h | R² 24h | Slope 1h | Slope 24h | Intercept 1h | Intercept 24h | Uptime 1h | Uptime 24h | N 1h | N 24h |
    |---|---|---|---|---|---|---|---|---|---|---|
    | PA01 | 0.64 | 0.49 | 0.61 | 0.58 | −1.76 | −1.56 | 97 | 97 | 676 | 28 |
    | PA03 | 0.66 | 0.50 | 0.71 | 0.65 | −1.95 | −1.59 | 95 | 97 | 658 | 28 |
    | PA05 | 0.65 | 0.52 | 0.61 | 0.58 | −1.41 | −1.23 | 95 | 97 | 660 | 28 |

  - for the deployment, at 1 hour and 24 hours: RMSE 4.6 / 4.4 µg/m³, NRMSE 69.2 / 64.0%, CV
    12.0 / 9.1%, SD 0.3 / 0.2 µg/m³, concurrent pairs 608 / 28 (10 values);
  - the reference range: 1-hour 1.6–32.0, mean 6.7; 24-hour 4.2–11.4, mean 6.8 µg/m³ (6
    values);
  - the lowest and highest per-sensor 1-hour RMSE from `regression_stats`, 4.42 and 4.94 µg/m³
    (2 values). These are a different quantity from the deployment RMSE above, which is
    `rmse()`, pooled over the sensors.
- **Match.** A value matches when the skill's result, rounded to the number of decimals printed,
  equals the published value: within half a unit of the last printed digit. Counts (N, pairs)
  must be equal. There is no extra slack for rounding: the environment is the same one EPA used.
- **(A) passes only if all 48 values match.**

**(A2) The production path: the same case study with the reference taken from AQS through
bayou.** In real use the reference comes from `bayou:public-air-monitors` `aqs.py`, not a county
file. (A2) is meaningful only after (A) passes.
- Reference: `aqs.py airdata --file hourly_88101 --year 2019 --state AZ`, kept to site
  04-013-9812, `method_type` FEM and the POC whose `method_name` names the T640/T640X. It is read
  through the skill's bayou-schema reader (index on `sample_start_utc`). Sensor files and
  settings are as in (A).
- AQS records are revised after the fact, so the tolerances are looser, declared here:
  1. At least 95% of hours present in both the AQS rows and `ref-met_durango_may.csv` (on the
     UTC basis settled in (A)) differ by no more than 0.1 µg/m³.
  2. Every per-sensor R² and slope is within ±0.02 of the published value. Every intercept is
     within ±0.10 µg/m³.
  3. Deployment RMSE is within ±0.2 µg/m³ and NRMSE within ±3 percentage points.
- (A2) passes only if all three hold.
- The 2019 `hourly_88101` zip is over the 50 MB gate (bayou says the hourly 88101 zips run 60–90
  MB). It runs only after the user agrees to the size `aqs.py` prints. Without that it is
  recorded as not run.

**Incomplete runs.** A network, TLS, install or library error, or a time-zone check that fails as
defined above, is not a miss. Such a run gets no verdict. The cause is read and fixed, and the run
is repeated on the same data.

**What a result means.**
- If (A) passes, `audit`'s metric computation is **published method** (sensortoolkit as EPA
  published and used it). That says the skill computes EPA's metrics as EPA does. It says
  nothing about any sensor: each audit's numbers are the finding, scored against EPA's targets.
- If (A) fails, `audit` prints `UNVALIDATED` and its numbers are not reported as findings.
- If (A2) fails while (A) passes, the bayou-schema reader prints `UNVALIDATED`, while plain-CSV
  references keep the (A) tier.
- The humidity breakdown and `--correction` are **exploratory** whatever (A) gives. No published
  value exists to check them against.
- Any change to these selections or tolerances after a run is labelled post hoc.

**Last result:**

(A) run 1, 2026-12-09: **INCOMPLETE** at the time-zone check, before any PM value was computed.
- Temperature peaked at 16:00 on both files' own clocks, so both are MST (UTC−7).
- The r between hourly sensor and reference temperature, both on UTC, by lag: −3 h 0.848,
  −2 h 0.931, **−1 h 0.977**, 0 h 0.974, +1 h 0.917, +2 h 0.818, +3 h 0.688. Lag −1 means the
  reference series shifted one hour earlier, so the sensor's temperature runs about an hour
  ahead of the reference.
- File structure, recorded with the amendment: the reference runs from 2019-04-25 00:00 to
  2019-05-31 23:00 (hour-beginning labels; 888 hours). The sensor files run from 2019-05-01
  00:00 to 2019-05-29 23:00, at about 80 s.
- The declared check could not tell a one-hour lag from none. It was amended as above.

(A) run 2, 2026-12-09: **PASS, 48 of 48** (4.3 MB read once from pasteur.epa.gov, then cached).

| | R² 1h / 24h | Slope 1h / 24h | Intercept 1h / 24h | Uptime 1h / 24h | N 1h / 24h |
|---|---|---|---|---|---|
| PA01 | 0.6356 / 0.4890 | 0.6082 / 0.5767 | −1.7572 / −1.5595 | 97.27 / 96.55 | 676 / 28 |
| PA03 | 0.6573 / 0.4968 | 0.7131 / 0.6520 | −1.9477 / −1.5885 | 94.68 / 96.55 | 658 / 28 |
| PA05 | 0.6464 / 0.5156 | 0.6057 / 0.5810 | −1.4139 / −1.2303 | 94.96 / 96.55 | 660 / 28 |

- Deployment, 1h / 24h: RMSE 4.646 / 4.360 µg/m³, NRMSE 69.22 / 64.04%, CV 11.99 / 9.07%,
  SD 0.314 / 0.237 µg/m³, concurrent pairs 608 / 28.
- Reference: 1-hour 1.552–32.042, mean 6.712; 24-hour 4.219–11.371, mean 6.809 µg/m³.
- Per-sensor 1-hour RMSE 4.4248–4.9411 µg/m³.
- Every value rounds to the published one. The diagnostic declared for a failure was not needed.

(A) run 3, 2026-12-09: **PASS, 48 of 48**, rerun on the current code after the review fixes and
the fixes from the Louisiana demonstration (see below). Same values as run 2.

(A2), 2026-12-09: **could not run as declared.** The user agreed to the 51.1 MB download. The
declared reference does not exist in AQS:
- AirData's 2019 `hourly_88101` (as of 2026-06-25) has one PM2.5 monitor at 04-013-9812 for
  2019-04-30 to 2019-06-01: POC 3, FEM, Thermo TEOM 1405-DF FDMS, 678 hours. It has no T640/T640X.
- `hourly_88502` (non-FRM, 19.7 MB) has no rows at that site in that window.
- The AQS Data Mart (keyed; parameters 88101, 88500, 88501 and 88502, May 2019, checked
  2026-12-09) returns only the same TEOM, 744 hours. The T640x was not reported to AQS under any
  PM2.5 code.
- So the T640x data in EPA's case study came from the county's own logger, not from AQS. The
  reader returned "no 1-hour FRM/FEM rows" because of the declared `T640` filter, not because
  of a parsing error.
- The bayou reader stays untested. A future (A2) needs a public case where both the published
  metrics and the reference monitor's AQS record exist, declared before any run. The TEOM at
  Durango is a different instrument, so EPA's published values would not apply to it.

**Demonstration on Louisiana data, 2026-12-09 (no tier; not (A2)).** One public PurpleAir about
2 km from a Louisiana T640X FEM, calendar 2022, reference from the AQS Data Mart through
`aqs.py datamart`. This was the bayou reader's first run on real AQS rows. It parsed 8,760 hours,
stopped on the two T640X POCs as designed, and ran with `--ref-poc`. It checks nothing against a
published value, so the reader stays untested. Choices were written down before any reference
value was read. A sensor 2 km away is not collocated: the metrics mix sensor error with real
differences between the two places, and the release block's "run beside" wording would be wrong
for such a pair. The details stay with the user's project files, not here.

## Script

```bash
S="${CLAUDE_PLUGIN_ROOT}/skills/sensor-collocation"
C() { uv run -q --no-project --python 3.8 --with sensortoolkit==1.1.0 --with pandas==1.3.5 \
        --with numpy==1.24.4 --with matplotlib==3.7.5 --with statsmodels==0.13.5 \
        --with seaborn==0.11.2 --with "setuptools<81" --with "lxml<5.4" \
        python -I -W ignore "$S/colloc.py" "$@"; }

C health
C audit --sensor pa1.csv --sensor pa2.csv --sensor pa3.csv --reference pm25.csv --out audit/
C validate durango          # test (A), about 4.3 MB from pasteur.epa.gov
C validate aqs --yes        # test (A2): 51.1 MB zip; needs the user's agreement
```

- **Sensor CSV.** One file per unit. The time column is guessed (`datetime`, `time_stamp`, ...).
  A numeric time column is read as Unix seconds (UTC); otherwise the times are in `--sensor-tz`
  (default UTC; `UTC-6` is a fixed offset, an IANA name follows daylight saving). The value,
  RH and temperature columns are guessed or set with `--value-col/--rh-col/--temp-col`, and
  `--temp-unit F` converts. Records at any interval are averaged by sensortoolkit.
  - PurpleAir: get readings through `bayou:public-air-monitors` (API history, `pm2.5_atm` or
    `pm2.5_cf_1`, `humidity`, `temperature`) or from the SD card. EPA's case study used channel
    A `pm2.5_atm`, out of the box.
  - `--correction purpleair-us` (exploratory) applies sensortoolkit's `purpleair_us_corr`, EPA's
    US-wide equation (Barkjohn et al. 2021). That equation was fit on `pm2.5_cf_1` and needs
    sensor RH, so use `--value-col pm2.5_cf_1`. The script warns if the value column is not cf_1.
- **Reference.** One of these:
  - bayou's schema from `aqs.py airdata --file hourly_88101 --method-type FRM,FEM ...`, read on
    `sample_start_utc`. Only 1-hour FRM/FEM rows for the parameter's AQS code are kept. If more
    than one monitor matches, the script lists them and stops; choose one with `--ref-site`,
    `--ref-poc` or `--ref-method-match`.
  - a plain CSV with `--ref-method "<make model>"` (required), `--ref-tz`, and optionally
    `--ref-rh-col/--ref-temp-col`. Values must be hourly and stamped at the start of each hour;
    any other stamp stops the run rather than being dropped.
  - AQS often carries a Teledyne T640/T640X twice: as reported, and EPA-corrected under a POC 20
    higher (e.g. POC 3 and POC 23). The reader stops and lists both; name the one used.
  - AQS reports O3 in ppm. The reader converts it to ppb, the unit of EPA's targets, and records
    the conversion. Any other unit mismatch stops the run.
- **Sensors.** Each needs a distinct name. All must cover the same period to within a day:
  sensortoolkit would split them into separate groups, so the script stops and lists each span.
- **Time.** Everything runs on UTC, so 24-hour means are UTC days, as in sensortoolkit. The
  wrong time zone shifts every pair. Check where each file's daily temperature peaks:
  mid-afternoon on local time, evening on UTC.
- **Output.** `audit.md` and `audit.json` in `--out`. The tier is `exploratory` when
  `--correction` is set. If the sensor's own RH reads 99% or more in over 10% of hours, the
  output flags a saturated humidity element, which makes the split and the correction unreliable. They hold per-sensor and deployment
  metrics, a score against EPA's targets, the humidity split, gaps against EPA's base-test
  protocol, and the release block.
- **Exit codes:** 1 test failed, 2 usage, 3 no data, 4 gate refused, 5 source down or INCOMPLETE.
- `audit` reads no network. `validate` reads 4.3 MB once (cached under
  `~/.cache/bayou-lab/sensor-collocation/`).

## Presenting a result

- State that the metrics are EPA's, computed with sensortoolkit as EPA published it, and that
  they describe this deployment only. If the bayou reader note is present, say the reference
  values were not independently checked.
- Lead with the 24-hour results for PM2.5 (EPA's base test compares 24-hour averages), and give
  the number of sensors, days, valid 24-hour pairs and the reference range.
- Name every protocol gap the output lists. With fewer than three sensors, precision is not
  established; with a narrow reference range, a low R² may reflect the range rather than the
  sensor.
- Give the humidity share and the split, labelled exploratory.
- Copy the release block as written. It is the R.S. 30:2383.9 context, and it says the data are
  not violation evidence.

## Limits to carry into every output

- **Not certification.** EPA, verbatim: "Testing results do not constitute certification or
  endorsement by the U.S. EPA." The targets are for "non-regulatory supplemental and
  informational monitoring applications" (EPA/600/R-20/280, 2021).
- **CAMRA.** A sensor that meets every target is still not an FRM/FEM instrument. Under La. R.S.
  30:2383.10 its data "cannot be used by itself to demonstrate that a stationary source is in
  violation". The audit is the R.S. 30:2383.9 context ("data limitations, and relevant
  uncertainties") that goes out with the data. bayou's
  `skills/public-air-monitors/references/louisiana-camra-guidelines.md` is the shared reference.
- **Humidity.** EPA's own case study ran in Phoenix at RH under 50%. Kumar et al. 2025, Section 3:
  "additional testing may be needed if these sensors will be used in colder climates (T < 24 °C
  or ~70 °F) or more humid climates (RH > 75%). This test cannot provide insight as to the
  performance or robustness of the sensors under those conditions." Gulf Coast deployments spend
  much of the year above that line. Every audit reports the share of hours above 75% RH and the
  metrics on each side of it.
