---
name: monitor-normalise
description: "Use to ask whether a monitor's NO2 changed after a dated event (control, shutdown, start-up) by more than monitors usually drift: a 12-month after/before ratio against control monitors with a tested 90% interval. Exploratory; SO2 and NO2 under 5 ppb print UNVALIDATED. Also breakpoints (needs R)."
argument-hint: step --data F --controls F[,F] --date D [--sector LO,HI] [--exclude D1:D2] --out DIR | weather --joined F --asos ID [--pollutant F]|--pollutant F --noaa F,F --out F | breaks --data F [--sector LO,HI] --out DIR | health [--install] | validate london --out DIR
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "annual"
  freshness-watch: "CRAN rmweather (0.2.63 pinned: rmw_train_model, rmw_normalise, data_london), ranger 0.18.0 and strucchange 1.6-0 in renv.lock; NOAA global-hourly bucket and ISD field codes; IEM ASOS request service (mesonet.agron.iastate.edu/cgi-bin/request/asos.py: data=tmpf,relh,alti, tz=Etc/UTC, day2 exclusive); monitor-wind joined-table columns; CAMRA (La. R.S. 30:2383.1 et seq.) and its pending challenge"
---

# Change at a monitor around a dated event

A monitor's level moves every year with weather, traffic and the economy, so a drop after a new
control may have nothing to do with it. `step` compares the 12 months after a date with the 12
months before, subtracts the change that other monitors in the region saw, and gives an interval
taken from how far monitors drift when nothing is known to have happened.

- An interval that excludes 1 means the monitor changed by more than monitors usually drift. It
  does not say what caused the change.
- It sees large changes only. Over all winds the ratio must fall below about 0.81 or rise above
  about 1.18 before the interval excludes 1 (0.81 and 1.21 for one 60-degree wind sector). One
  plant rarely moves an all-wind average that far: in development, halving the extra NO2 from one
  60-degree sector changed it by 2% at the median and usually by under 7%. Use `--sector` toward
  the plant.
- An interval that holds 1 does not show that nothing changed.

`breaks` is a separate tool: it looks for breakpoints in a random-forest weather-normalised series
(after Grange & Carslaw 2019, with the forest settings of the authors' R package rmweather).

## Script

```bash
MN="uv run -q --no-project --with numpy --with pandas --with requests --with truststore \
    python3 ${CLAUDE_PLUGIN_ROOT}/skills/monitor-normalise/mnorm.py"

# Hourly rows, one file per calendar year: the target, then every monitor within 300 km of it
AQS="python3 -I ${BAYOU_ROOT:-../bayou}/skills/public-air-monitors/aqs.py airdata --file hourly_42602"
$AQS --year 2015 --state LA --county 121 --site 0001 --out t2015.csv      # and 2016, 2017
$AQS --year 2015 --near 30.50,-91.21 --radius-km 300 --out c2015.csv      # and 2016, 2017

# The change around one date, all winds
$MN step --data t2015.csv,t2016.csv,t2017.csv --controls c2015.csv,c2016.csv,c2017.csv \
    --date 2016-06-01 --out step/

# One wind sector: add wind to the target first, from NOAA station files or from IEM
$MN weather --pollutant t2015.csv,t2016.csv,t2017.csv \
    --noaa 72232013970_2015.csv,72232013970_2016.csv,72232013970_2017.csv --out data.csv
$MN weather --joined joined.csv --asos BTR --pollutant t2015.csv,t2016.csv,t2017.csv --out data.csv
$MN step --data data.csv --controls c2015.csv,c2016.csv,c2017.csv --date 2016-06-01 \
    --sector 45,105 --out step/

# Breakpoints over the whole record (needs R)
$MN health --install      # restore the R packages in renv.lock to ~/.cache/bayou-lab/R
$MN breaks --data data.csv --sector 45,105 --out breaks/
$MN validate london --out london/
```

Exit codes: 2 usage, 3 no data, 4 refused (see below), 5 a source is down or R is missing.

- **The yearly NO2 file is about 27 MB**, over `aqs.py`'s 25 MB stop, and a window needs two or three
  of them. Tell the user the total, and add `--yes` only after they agree. Each is downloaded once.
- **`--data`** holds one monitor: bayou reference rows, or a file written by `weather`. With
  `weather --joined`, give `--pollutant` too: a joined file has no method codes, and without them
  `step` can only warn about an instrument change, not refuse it.
- **`--controls`** holds the same pollutant at monitors 20-300 km away, in one or more files with
  any number of monitors each. Give every monitor in that range, not a selection. The run lists the
  ones it used and why it left others out.
- **`step` refuses** (exit 4) with fewer than 3 usable controls, fewer than 9 of 12 months with
  data on both sides, or more than one AQS method code in the window. One sector also needs 500
  hours in it on each side at the target and 375 at each control. A refusal lists the controls left
  out and why.
- **Outside the tested kind of series** (SO2, or NO2 under 5 ppb) `step` prints the ratio with no
  interval, because the limits come from NO2 and SO2 drifts far more.
- **`--exclude`** drops days, such as a start-up period, from the target and the controls.
- **`--tz`** is used only where the rows carry no local time. The default is Central standard time.
- NOAA files: `https://noaa-global-hourly-pds.s3.amazonaws.com/<year>/<station id>.csv`, 5-7 MB a
  year. Use them when IEM does not answer. A station's id can change partway through a record.
- The station-distance gate is `monitor-wind`'s: a warning past 10 km, refusal past 25 km.
- `breaks` takes minutes and up to about 1 GB of memory. It uses half the cores; set
  `MNORM_THREADS` for fewer.
- If an R package fails to build with `library 'emutls_w' not found`, R is pointing at an older
  compiler's folder. Put a corrected `FLIBS` line in a file and name it in `R_MAKEVARS_USER`.

## How `step` works

1. **Change at each monitor.** A regression with a log link and variance proportional to the mean:
   hour of day, weekday, day of year, and a term for "after the date". Months are 12 slots counted
   from the date, and a slot counts only if both sides have 500 hours (20 for one sector).
2. **Controls.** The median log change at the control monitors is subtracted, one monitor per site.
   For a sector, controls are read at the hours when the target's wind was in it.
3. **Interval.** The estimate minus the 95th and 5th percentiles of the errors this method made at
   development monitors on dates with no known event (`step_limits.json`).

There are no weather terms: in development they made the errors 13% wider. The controls carry the
region's weather instead. For the same reason `step` does not need R.

## Validation status

| Use | Tier |
|---|---|
| `step`, hourly NO2 averaging 5 ppb or more, all winds | `exploratory` (passed a held-out test, 2027-01-01) |
| `step`, the same, one 60-degree wind sector | `exploratory` (passed a held-out test, 2027-01-01) |
| `step`, SO2, other pollutants, or NO2 under 5 ppb | never scored; prints `UNVALIDATED` |
| `breaks` | `exploratory` (no test scores it) |

`step` stays `exploratory` after passing because this combination of parts is ours and not a
published method. Version 1 of `step`, a random forest, failed on 2026-12-24; its record is below.

### Version 2 of `step`: pass rule (frozen 2027-01-01, before any held-out value was read)

**Held-out set.** NO2 monitors, 2013-2018, outside the 24 states used to build the method. One date
per monitor, drawn with a fixed seed from its eligible month starts. Kept if the mean in the 12
months before is 5 ppb or more, with one method code, 3 or more controls and an airport station that
reports wind within 25 km. Port Allen is left out because version 1 used it. Fewer than 60 monitors:
INCOMPLETE.

- **(H1) Coverage.** With no step added, the 90% interval holds 1 at 85% or more of monitors, and at
  80% or more of those outside California.
- **(H2) Usefulness.** With every "after" hour multiplied by 0.7, the interval lies wholly below 1
  at 80% or more of monitors.
- **(H3) Plume-only cut.** In one random 60-degree sector per monitor, cut by half only the part
  above the controls' median for that hour. Pass if the median error is 3 points or less and the
  interval holds the true ratio at 85% or more.
- **One sector** is scored separately, with its own limits, on H1 and H2.
- A refusal or failed fit on a drawn monitor counts as a miss.

### Version 2: results (2027-01-01, scored once): PASS

| | Needed | All winds, 177 monitors | One 60-degree sector, 124 monitors |
|---|---|---|---|
| H1 interval holds 1 | 85% | 168 (94.9%; 91.0 to 97.1) | 115 (92.7%; 86.0 to 97.0) |
| H1 outside California | 80% | 89 of 95 (93.7%) | 76 of 84 (90.5%) |
| H2 30% cut flagged | 80% | 172 (97.2%; 93.6 to 98.8) | 121 (97.6%; 93.6 to 100) |
| H3 interval holds the truth | 85% | 168 (94.9%; 91.0 to 97.1) | not scored |
| H3 median error | 3 points | 0.005 points | not scored |

The second pair of figures is a 90% range from resampling states, since neighbours share controls.
It was not part of the rule. The 177 monitors are in 23 states, 82 of them in California and 5 in
Louisiana. In the sector test, 53 were left out for too few hours or months in the sector.

**Reading it.**

- **H1 is the only independent evidence.** This regression makes fitted and observed totals agree on
  each side of the date, so H3's small error follows almost from algebra and its coverage repeats
  H1. H2 follows from the width of the interval.
- **Remote monitors were not tested.** Every scored monitor had an airport weather station within
  25 km. In development the interval held 1 at 91.5% for 115 monitors with one and at 57.6% for 10
  without. The second figure is weak, mostly three monitors in one Utah oil and gas basin.
- **The all-wind intervals were on the wide side** at these monitors: they held 1 more often than
  the 90% they aim for.
- **Known in advance:** some dates with "no event" had real local changes, which count as misses;
  monitors and dates are not independent; and nothing here covers 2020. `step` warns when a window
  falls outside 2013-2018.
- **No real case is shown.** An example was to be a monitor within 10 km of a plant whose
  stack-monitored NOx fell by 500 tons or more at a dated closure or control, not already scored.
  None of 38 candidates qualified; the largest fall was 222 tons.

## Version 1 of `step`: failed 2026-12-24, no longer in the script

Version 1 fitted a random forest to time and weather, predicted every hour again under weather drawn
from the whole record, and compared the two years. `breaks` still uses that forest. The rule and
results are kept as they were written; `validate a0` and `validate a` went with the method.

### Version 1: pass rule (declared 2026-12-24)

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

### Version 1: choices the rule left open (fixed 2026-12-24, before any hourly pollutant value was read)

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

### Version 1: results (2026-12-24, each scored test run once): FAIL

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

- A ratio near 1 does not show that nothing changed. Cuts smaller than about 20% usually cannot be
  told from ordinary drift.
- A change of instrument or siting also makes a step. `step` refuses a changed method code and warns
  when the rows carry none, but it cannot see a moved inlet or a new road.
- A step on a date is not a cause. Anything else that changed at the same time, at any source in
  the same direction, gives the same step.
- Controls near the same event, or hit by one of their own, hide or invent a change. Read the list
  of controls and their ratios in the output.
- Picking the date, sector or controls after seeing the series makes a false alarm likely. The
  tested rate holds for one date and one sector chosen beforehand.
- `breaks` rests on the forest that understated change in version 1's test A, and a smooth series
  still wanders. Read a break only against a date known beforehand.
- Under La. R.S. 30:2383.10, monitoring data cannot by itself show that a stationary source is in
  violation. The output is a lead, not evidence of a violation.
