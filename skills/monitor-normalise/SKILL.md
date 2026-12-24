---
name: monitor-normalise
description: "Weather-normalised before/after change at a monitor around a dated event (control, shutdown, start-up). The step estimate FAILED validation and prints UNVALIDATED; use only to study or re-test the method. Needs R."
argument-hint: health [--install] | weather --joined F --asos ID|--pollutant F --noaa F,F --out F | step --data F --date D [--sector LO,HI] [--exclude D1:D2] --out DIR | breaks --data F [--sector LO,HI] --out DIR | validate a0|a|london --data F --out DIR
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "annual"
  freshness-watch: "CRAN rmweather (0.2.63 pinned: rmw_train_model, rmw_normalise, data_london), ranger 0.18.0 and strucchange 1.6-0 in renv.lock; NOAA global-hourly bucket and ISD field codes; IEM ASOS request service (mesonet.agron.iastate.edu/cgi-bin/request/asos.py: data=tmpf,relh,alti, tz=Etc/UTC, day2 exclusive); monitor-wind joined-table columns; CAMRA (La. R.S. 30:2383.1 et seq.) and its pending challenge"
---

# Weather-normalised change at a monitor

Concentrations move with wind, temperature and season, so a drop after a new control can be
weather, and a real cut can be hidden by it. This skill fits a random forest to a monitor's hourly
record using time and weather, predicts every hour again under weather drawn at random from the
whole record, and compares the 12 months after a date with the 12 months before (after
Grange & Carslaw 2019, with the forest settings of the authors' R package rmweather; unlike the
package, only weather is resampled).

**The step estimate failed its test.** It understates real changes, its intervals miss them, and it
flags dates when nothing is known to have changed. `step` prints `UNVALIDATED`, and its ratio is
never reported as a finding. The skill is kept so that the failure is on record and a corrected
method can be tested against it.

## Script

```bash
MN="uv run -q --no-project --with numpy --with pandas --with requests --with truststore \
    python3 ${CLAUDE_PLUGIN_ROOT}/skills/monitor-normalise/mnorm.py"

$MN health --install      # restore the R packages in renv.lock to ~/.cache/bayou-lab/R (needs R)

# 1. Add weather: to a monitor-wind joined file (IEM), or to bayou rows with NOAA station files
$MN weather --joined joined.csv --asos BTR --out data.csv
$MN weather --pollutant so2.csv --noaa 72232013970_2011.csv,72232013970_2012.csv --out data.csv

# 2. The change around one date, or breakpoints over the whole record
$MN step   --data data.csv --date 2012-03-18 --sector 45,105 --out step/
$MN breaks --data data.csv --sector 45,105 --out breaks/

# Validation
$MN validate a0 --data data.csv --out a0/      # also: a, london
```

Exit codes: 1 a test failed, 2 usage, 3 no data, 4 a gate refused (station too far, or fewer than
9 months with data on one side), 5 a source is down or R is missing.

- NOAA files: `https://noaa-global-hourly-pds.s3.amazonaws.com/<year>/<station id>.csv`, 5-7 MB a
  year. Use them when IEM does not answer. A station's id can change partway through a record.
- The station-distance gate is `monitor-wind`'s: a warning past 10 km, refusal past 25 km.
- One `step` takes minutes and up to about 1 GB of memory. It uses half the cores; set
  `MNORM_THREADS` for fewer.
- If a package fails to build with `library 'emutls_w' not found`, R is pointing at an older
  compiler's folder. Put a corrected `FLIBS` line in a file and name it in `R_MAKEVARS_USER`.

## Validation status

| Subcommand | Tier |
|---|---|
| `step` | `failed` (A0 and A, 2026-12-24); prints `UNVALIDATED` |
| `breaks` | `exploratory` (no test scores it) |

### Pass rule (declared 2026-12-24)

**Estimate.** The ratio of the weather-normalised mean in the 12 months after a date to the mean
in the 12 months before it, with a 90% interval from 50 refits.

- **(A0) False alarms.** Hourly NO2 at Port Allen, Louisiana (AQS 22-121-0001), 2013-2018, with
  20 placebo dates drawn with a fixed seed, each at least 12 months from either end. Pass if the
  interval excludes "no change" (a ratio of 1) at 4 or fewer of the 20.
- **(A) Recovery.** On the same series, multiply the values from one wind sector by 0.8, 0.7 and
  0.5 after a chosen date, with 5 seeds for each size. Pass if, for each size, the estimate is
  within 10 percentage points of the true step and the interval covers the true step in at least
  4 of 5.
- **(B) Published shape.** On rmweather's London example (`data_london`), normalised NO2 rises
  over 2002-2003 and NOx does not, as the paper reports. Judged by eye; the paper gives no sizes.
- **(C) Demonstration, never scored.** SO2 at the same monitor, 2009-2013, wind from 45-105
  degrees, around two dated scrubber start-ups (2010-11-02 and 2012-03-18) at a sulfuric acid
  plant 2.6 km away. Report whether a breakpoint falls within 60 days of each date, and whether
  the drop is larger than in the other sectors. 2010-10-23 to 2010-11-16 and 2012-03-01 to
  2012-04-01 are left out.

**Outcome.** If A0 and A both pass, `step` is `published method`. If either fails, `step` prints
`UNVALIDATED`. `breaks` stays `exploratory` whatever happens, because no test scores it.

Weaknesses known in advance:

- The A0 series was picked because its annual means are flat (9.2, 9.3 and 9.8 ppb in 2014, 2016
  and 2018), which favours a pass.
- At a true false-alarm rate of 10%, 20 independent dates would pass A0 about 96% of the time.
  These dates share data, so A0 is a weaker check than 20 separate series would be.

### Choices the rule left open (fixed 2026-12-24, before any hourly pollutant value was read)

- **Forest.** ranger, called directly with the settings rmweather's `rmw_train_model` passes to it
  (300 trees, minimum node size 5, default variables per split), leaving out variable importance,
  which the estimate does not use. Test B also runs rmweather's own functions, for comparison. Predictors: Unix time, day of year, weekday, hour, temperature, relative humidity, wind
  direction, wind speed and pressure. Hours missing any of them are dropped, including calm and
  variable hours, which have no wind direction.
- **Refit.** Each of the 50 refits draws 7-day blocks of the record with replacement, so that the
  interval reflects runs of similar weather and not only the forest's own randomness. The estimate
  is the median of the 50 ratios; the interval runs from their 5th to their 95th percentile.
- **Normalising.** Every hour of the period compared, whether or not it was measured, is predicted
  under 10 weather rows drawn from the rows used (only the sector's rows when a sector is set), and
  the predictions are averaged. Using every hour keeps a sector that was sampled at different times
  of day before and after from looking like a change. Weather means temperature, humidity, wind and
  pressure; the time variables are never resampled.
- **A0** is scored on all wind directions. The same dates are also run on the 45-105 degree sector
  and reported, unscored.
- **A0 dates** are drawn without replacement from 2014-01-01 to 2017-12-31 with seed 20261224.
- **A** uses the 45-105 degree sector and the date 2016-01-01, the middle of the record. A seed
  sets the blocks, the forest and the weather draws. The estimate must be within 10 points at all
  5 seeds, and the interval must cover the true step in at least 4.
- **Weather** comes from the BTR airport station, 7.6 km from the monitor.
- The code is checked on made-up data first. Each scored test is run once on the real series and
  recorded here whatever it shows.

### Results (2026-12-24, each scored test run once): FAIL

Data: 49,277 joined hours of NO2, one instrument method (FRM 074) in all six years, of which
38,208 had full weather and 9,500 were in the 45-105 degree sector. Weather came from NOAA's copy of
the airport record because IEM was not answering.

- **(A0) FAIL.** The interval excluded no change at 6 of 20 dates (4 allowed). Four of the six
  ratios are between 1.012 and 1.018. The other two, 2017-08-15 and 2017-08-16, are one event as far
  as the data go, both 1.090 (1.064 to 1.126). A real change in NO2 is possible there and the test
  cannot tell. On the 45-105 degree sector, unscored, it was also 6 of 20.
- **(A) FAIL at every size.** No interval of the 15 covered the true step.

  | True ratio | Estimates, 5 seeds | Within 10 points | Covered |
  |---|---|---|---|
  | 0.8 | 0.893 to 0.905 | 4 of 5 | 0 of 5 |
  | 0.7 | 0.779 to 0.797 | 5 of 5 | 0 of 5 |
  | 0.5 | 0.541 to 0.556 | 5 of 5 | 0 of 5 |

- **(B) Shape kept.** Normalised NO2 rises from 87 to 106 ug/m3 between 2002 and 2003 and stays
  there to 2010, while NOx holds at 314. rmweather's own functions give 87 to 105 and 313 to 314.
  Annual means of the two pipelines agree within 1.5 for NO2 and 12 for NOx (3 after 1997); their
  daily series correlate at only 0.73 and 0.53, for the reason given below.

**Reading it (post hoc).** The estimate is pulled toward no change, by about half of a 20% cut and a
tenth of a 50% one. In the same sector without an injected step, placebo dates from 2015-10-08 to
2016-02-19 gave 1.000 to 1.002, so a real rise in NO2 does not explain it. A likely cause, not
tested, is that the forest shares a change in level between time and the season and weather
variables. The interval comes from the spread between refits, which all carry the same pull, so it
cannot show it. Keeping London's shape does not test the size of a step.

**A difference from the published package, noticed after the run (post hoc).** rmweather by default
resamples every variable except Unix time, so day of year and weekday are averaged out too. This
skill resamples weather only, as declared above. On London its weekly series therefore keeps a
seasonal cycle and year-end dips that rmweather's does not (weekly correlation 0.96 for NO2, 0.85
for NOx). Each 12-month window holds every season once, so this may matter little to the ratio, but
that was not tested. The failure belongs to this skill's version, not to rmweather itself.

A corrected method is a new test: its rule must be written first, and it needs a series other than
this one.

**(C) Demonstration, unscored and `UNVALIDATED`.** SO2, one method (FEM 100) throughout; ratios with
90% intervals.

| Wind sector | 2010-11-02 | 2012-03-18 |
|---|---|---|
| **45-105 (toward the plant)** | **0.66 (0.56 to 0.74)** | **0.82 (0.73 to 0.89)** |
| 105-165 | 0.89 (0.82 to 0.95) | 0.99 (0.89 to 1.06) |
| 165-225 | 0.87 (0.80 to 0.93) | 1.10 (1.02 to 1.18) |
| 225-285 | 0.95 (0.88 to 1.02) | 1.03 (0.95 to 1.11) |
| 285-345 | 0.99 (0.93 to 1.06) | 1.09 (0.99 to 1.20) |
| 345-45 | 0.87 (0.74 to 0.95) | 1.03 (0.84 to 1.13) |

- The drop is largest toward the plant at both dates.
- Four breakpoints were found in the 45-105 sector. The one at 2012-05-17 (2012-03-22 to 2012-06-21)
  is exactly 60 days after the second date, the edge of the window. The nearest to the first date,
  2011-02-24, is 114 days after it, so it misses. The others, 2009-07-02 and 2013-03-21, match no
  known event.
- The forest explains little of this series (R2 0.12 on left-out weeks, against 0.45 to 0.52 for
  NO2).

The direction agrees with the documented controls. The sizes and intervals come from the method
that failed above and must not be quoted as the plant's effect.
## How it can mislead

- The estimate understates change (test A). A ratio near 1 does not show that nothing changed.
- A change of instrument, method or siting also makes a step. Check the monitor's AQS method codes
  across the date first.
- A step on a date is not a cause. Anything else that changed at the same time, at any source in
  the same direction, gives the same step.
- "Weather removed" is a model's claim. Weather and emission signals cannot be fully separated.
- Under La. R.S. 30:2383.10, monitoring data cannot by itself show that a stationary source is in
  violation. The output is a lead, not evidence of a violation.
