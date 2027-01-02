---
name: complaint-trace
description: "Use to trace an air complaint back to candidate sources: the wind cone behind the complainant's place and hour, ERIC release points inside it, and a HYSPLIT backward ensemble. Leads, not violation evidence."
argument-hint: health | cone (--time T --lat LAT --lon LON|--incident F) [--station ID|--wind-file F] --out DIR | hysplit (--time T --lat LAT --lon LON|--incident F) [--yes-download] --out DIR | testset CMD --data-dir D | validate cone|hysplit --data-dir D
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "annual"
  freshness-watch: "IEM ASOS request service and LA_ASOS network GeoJSON; ERIC radius report columns (eric.py radius_report); NOAA ARL nam12 archive path (ready.noaa.gov/data/archives/nam12); LDEQ EDMS documentSearch/filter API; Census onelineaddress geocoder; AirData hourly_WIND zips"
---

# Complaint trace

Given when and where someone noticed an odor, smoke or dust, this skill lists the facilities the
air could have passed over on its way to them. It covers Louisiana: release points come from LDEQ's
ERIC inventory and wind stations from the state's ASOS network.

**How far to trust it.** The method is untested in practice. Its Louisiana test scored 5 complaints
and the cone held the confirmed source in 1 of them, too few to show whether it works or not. Use
the list to decide what to ask or check next, never to say who caused a complaint.

- **`cone`** is the first step. It draws a wedge upwind of the complaint from measured wind in the
  complaint hour and the hour before: 30 degrees either side, as far as the wind travels in 2 hours
  (3-25 km). It gives no answer when the air was calm, variable or shifting.
- **`hysplit`** is for when the cone gives no answer, or the likely source is more than 10 km away.
  It runs NOAA's HYSPLIT backward from the complaint (27 members at each of two start heights) and
  lists the facilities any member passed within 2 km of in the first 3 hours.

## Script

```bash
CT="uv run -q --no-project --with numpy --with pandas --with scipy --with matplotlib \
    --with requests --with truststore --with xlrd \
    python3 ${CLAUDE_PLUGIN_ROOT}/skills/complaint-trace/ctrace.py"

$CT health                                   # wind, ERIC, HYSPLIT and weather archive reachable?

# 1. the wind cone (time is Louisiana local time unless it carries an offset)
$CT cone --time "2024-10-01 14:30" --lat 30.2266 --lon -93.2174 --out trace/
$CT cone --incident LOG/incidents/ID.json --out trace/     # a bayou:incident-log record

# 2. HYSPLIT, when the cone has no answer
$CT hysplit --time "2024-10-01 14:30" --lat 30.2266 --lon -93.2174 --out trace/
```

These lines split `$CT` into words as bash does; in zsh, run them through `bash -c` or a script.

- **Time** must be the complainant's own observation time, known to the hour. Ask for it if the
  record gives only a date, "morning" or the time the report was filed.
- **Place** is where the complainant was, as coordinates. Do not use the investigator's position or
  the facility's address, which put the facility at the point by construction.
- **Wind** comes from a cached AQS wind monitor within 10 km, else the nearest ASOS station.
  `--station ID` or `--wind-file F` (a `bayou-lab:monitor-wind` joined file) overrides it. A station
  more than 10 km away adds a warning. Past 25 km `cone` refuses unless `--max-station-km` is
  raised; say so if you raise it.
- **Run traces one at a time.** IEM, which serves the ASOS wind, answers HTTP 429 to parallel
  requests, and the script's 10-second spacing works only within one run.
- **`--sensor-input`** adds the CAMRA block. Pass it when the complaint rests on a low-cost sensor.
- **HYSPLIT** is installed by the user (NOAA ARL; the unregistered version is enough). Set
  `HYSPLIT_DIR` to its folder. Each trace needs about 250 MB of NAM 12 km weather. Without
  `--yes-download` the command prints the exact size and stops: tell the user the size and pass the
  flag only once they agree. Files are kept in `--met-dir` and reused.

Exit codes: 1 a test failed, 2 usage, 3 no data or no HYSPLIT, 4 a gate refused (station too far,
download too large, frozen test sheet), 5 a source is down or a test is INCOMPLETE.

`testset` and `validate` rebuild and score the test described under Validation status. Tracing a
complaint does not need them.

## Reading the output

Each command writes a report (`cone.md`, `hysplit.md`) with the same table as CSV and JSON;
`hysplit` adds a map, `hysplit-members.png`.

| Status | Meaning |
|---|---|
| `inside` | a release point lies in the cone |
| `near` | just outside it: up to 45 degrees off the axis, or up to 25% past the reach |
| `outside` | in the search radius (25 km) but not upwind by this wind |
| `at point` | within 0.3 km of the complaint, where a bearing means nothing |
| `no answer` | no cone could be drawn; facilities are listed by distance only |
| `passed near`, `not passed near` | the HYSPLIT equivalents; "any member" is a generous rule |

Report these together:

- the complaint time in local time and UTC, the wind in each hour, and the station and its distance;
- every facility inside, not only the expected one, and how many there are;
- the facility the complainant suspects, whatever its status;
- any `far` flag (over 10 km) and any warning at the top of the report;
- the tier line.

Word it as the tool does: "a release point of X lies inside the upwind cone for that hour". A
facility outside the cone is not cleared, and one that is missing from ERIC cannot appear at all.

**Privacy.** Distances and bearings to known facilities are enough to work out where the
complainant was, and the HYSPLIT map marks the spot. Before sharing a report, get the complainant's
agreement or share only the facility names and statuses. Both commands also send the coordinates
to LDEQ's ERIC server, which returns the release points near them. If the complainant does not want
LDEQ to receive their location, use a nearby cross street and say so in the report.

## Validation status

Evidence tier per subcommand is set from these results. A subcommand without a passing test is
`exploratory`; a failed one prints `UNVALIDATED`. Outputs are leads, not violation evidence.

Both tests below were declared on 2026-12-17, before any complaint PDF was read and before any
wind speed or direction was read. The rules are copied from the design spec
(`roadmap/specs/2026-12-17-complaint-trace-design.md`, Definitions and Validation). Later
changes are labelled post hoc.

Two changes were made to the spec while planning (2026-12-17), before any test data was read:

- Release points come from `eric.py`'s `radius_report`, not `eric.py sources`, because `sources`
  keeps only noise-type release points and drops tanks and fugitives.
- `--met` ships with `nam12` only. NAMS and HRRR wait until a use needs them.

### Test set: LDEQ air complaints with a traced source

- **Pool.** LDEQ EDMS documents dated 2024-01-01 to 2025-12-31 with media `Air Quality` and an
  incident function (Single Point of Contact, Incidents - Emergency, Incidents - Non-Emergency),
  filed under a facility AI. That excludes the parish catch-alls 83545-83608 and AI 206086. The
  description must match the bayou recipe's complaint words. On 2026-12-17 this pool held about
  240 incidents: 117 odor, 78 dust, 12 smoke or burning, 4 flaring and 27 other.
  Observed 2026-12-17: the pool held 427 T-numbers (odor 104, dust 87, smoke 12, flaring 37,
  other 187). This is the observed size under the recipe's complaint words, not a rule change.
- **Order.** The pool's T-numbers are shuffled with seed 20261217. Their documents are
  downloaded in that order, in batches of 20, until 30 complaints qualify or the pool runs out.
- **Annotation.** The OCR text is read and the sheet filled. Each field quotes the passage it
  came from, so any row can be checked against the PDF. While annotating, the only wind check
  allowed is availability: which station is nearest, its distance, and whether it has
  observations in the complaint hour. No speed or direction is read before the freeze. For each
  PDF, before any wind is read, the sheet records the observation time, the complainant's or
  investigator's location, the complaint type, and what the investigator found and whether that
  finding names the facility as the source. Naming means the investigator confirmed the odor or
  emission at the facility, traced it there, or the facility acknowledged an event at that time.
  The complainant naming the facility does not count. The sheet is frozen and its SHA-256
  recorded before scoring.
- **Qualifies** when the complainant's time is known to the hour; the complainant's location
  geocodes to within about 500 m (a street address or cross streets); the investigator named the
  facility; and the named facility's position is 0.3-20 km from the location.
- **Scored for the cone** means it qualifies, station wind is available (25 km or nearer), and
  the cone gives an answer (not calm, not shifting).
- **Definitions that bind the scoring.** The complaint time and place are the complainant's own;
  the investigator's are recorded separately and never used as the apex. The complaint hour is
  the UTC hour containing the complaint time (a range gives its start; a date or "morning"
  alone is not scored). Wind hours are the complaint hour and the hour before. Calm: mean speed
  below 0.5 m/s in either hour. Shifting: the two hourly directions differ by more than 60
  degrees. Cone: half-width 30 degrees, reach the 2-hour travel distance clipped to 3-25 km.
  The named facility's position is the nearest ERIC release point of its AI, else the ERIC AI at
  the same site (within 500 m), else its EDMS or FRS coordinates; ERIC and non-ERIC hits are
  reported separately. Complaints about one facility within 3 hours of each other count once, as
  the earliest. Wind comes from AirData `hourly_WIND` files on the share (2023, 2024) or ASOS;
  stations 10-25 km away are accepted, and results are reported separately for stations within
  10 km and 10-25 km.

`testset geocode` sends each complainant location text to the US Census geocoder (a federal
service). Its cache stays in the data dir on the share, with the sheet and the PDFs.

### Test C: the wind cone (`cone`)

- **Hit:** the named facility is inside the cone.
- **Baseline:** the same complaints with the wind replaced by the same hours on another day, 999
  times. Each complaint gets its own shift in each replicate, 7-60 days earlier or later. A
  shifted day that is calm, shifting or without data is redrawn, up to 20 times; if all 20 fail,
  the complaint is left out of that replicate. p is the fraction of replicates whose hit rate is
  at least the observed hit rate.
- **Pass:** at least 15 scored complaints, a hit rate of at least 70%, and p < 0.05.
- Fewer than 15 scored complaints makes the test INCOMPLETE, and `cone` stays `exploratory`.
- Reported with no pass rule: the median number of other ERIC facilities inside each cone.

### Test H: the HYSPLIT ensemble (`hysplit`)

- **Scored on** the qualifying complaints where the cone could not be scored: no station within
  25 km, calm, shifting, or the named facility more than 10 km away. Hit: the named facility was
  passed near (any member at either height, 10 m and 100 m, within 2 km in the first 3 hours of
  a 6-hour backward run from the end of the complaint hour).
- **Baseline:** decoy facilities, not shifted days. Each complaint's named facility is replaced
  by a random ERIC facility whose distance from the complaint point is within 25% of the named
  one's, 999 times, using the real runs only. p is the fraction of replicates with at least as
  many hits.
- With at least 15 such complaints, the same 70% rule applies (hit rate at least 70%, p < 0.05).
- With fewer than 15, the result is reported as counts only and `hysplit` stays `exploratory`.
- On complaints the cone did answer, HYSPLIT also runs on up to 15 of them (the first in the
  seeded order), and the report says whether its list agreed: "changed the answer" or "did not".
- Weather data for the real runs is about 250 MB a complaint, on the share. The total is stated
  and agreed before `validate hysplit` downloads anything.
- Meteorology is NAM12 only (the plan change above).

### Tiers after testing

A pass leaves the command `exploratory` with the local result recorded. No published method
validates this use: HYSPLIT's trajectory physics is published (Stein et al. 2015, BAMS) but its
use to pick a facility is not. A fail makes the command `failed`, and its output prints
`UNVALIDATED`.

### Limits

LDEQ investigators trace odors partly by moving upwind, so an investigator-named source is not
independent of the wind, and the test likely overstates the hit rate. The test also covers only
complaints LDEQ investigated and resolved, not the many it filed under a parish catch-all.

### Result

Run 2026-12-18 on the sheet frozen the same day (427 rows, SHA-256
`733b874bf691897cfb61bc212e097eed187b31a759a227d6677d114e023fba32`). Both tests are
**INCOMPLETE**, so `cone` and `hysplit` stay `exploratory` and neither result supports a claim
that the method finds sources.

**Test set.** 418 of the pool's 427 T-numbers were annotated; 9 had no document on disk and
batches 17-18 were not downloaded. 72 rows had an investigator or facility confirmation. 7
qualify. The rest fail the rules in this order: time 266, location 99, named distance 20, not
named 34, named position 1. The pre-declared target was 30 qualifying rows.

**Test C (cone).** 5 of the 7 qualifying rows were scored (1 calm, 1 with no station within 25 km);
1 hit, 20%, p = 0.487. By station distance: within 10 km 1 of 3, 10-25 km 0 of 2. By release-point
source: ERIC 0 of 4, non-ERIC 1 of 1. Median number of other ERIC facilities in a cone: 1. The
pass rule needs 15 scored rows.

**Test H (HYSPLIT).** 2 rows were H-scored (the cone could not answer them): 1 hit, p = 1.000.
Of 5 rows the cone did answer, HYSPLIT changed the answer on 2. No pass rule applies below 15.

**Why the set is small.** The 40 location failures that otherwise qualified were single
street addresses on rural state highways and industrial roads that the Census geocoder has no
address range for, not cross-street text, so an intersection geocoder would not have recovered
them. Ten of the 12 distinct addresses are street addresses of industrial facilities in FRS, so where
the named facility is the one at that address the complainant-to-facility distance is near zero
and the 0.3 km named-distance rule would remove the row anyway; this was not checked row by row. Five more rows with FRS coordinates failed that rule for the same reason.
Complaint text mostly places the observer at the facility's own site, where a wind cone cannot
discriminate between sources, so a 30-row set under these rules is probably out of reach from
this pool.

**Changes after the test set was drawn (post hoc).** The coordinate and AI fills were made before
the freeze; the pacing and weather-cut changes after it, and they change no row of the sheet and no rule.

- Facility coordinates for 7 rows came from EPA's FRS Louisiana bulk file, the "EDMS or FRS
  coordinates" fallback the rule already names, after EPA ECHO throttled lookups. One row's AI
  was set from the only matching ERIC AI.
- The IEM ASOS client waits 10 s between uncached requests (IEM answered HTTP 429 otherwise).
- Weather cuts always carry at least two 3-hour periods, because `hyts_ens` aborts on a file
  holding one. This adds one unused period and changes no trajectory.
