---
name: complaint-trace
description: "Trace an air complaint back to candidate sources: the wind cone behind a complaint (apex at the complainant's place and hour) and the ERIC release points inside it, plus a HYSPLIT backward ensemble where the cone cannot answer. Outputs are leads, not violation evidence. This file currently holds only the Validation status section; the full skill text follows."
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "annual"
  freshness-watch: "IEM ASOS request service and LA_ASOS network GeoJSON; ERIC radius report columns (eric.py radius_report); NOAA ARL nam12 archive path (ready.noaa.gov/data/archives/nam12); LDEQ EDMS documentSearch/filter API; Census onelineaddress geocoder; AirData hourly_WIND zips"
---

# Complaint trace

(Full skill text to be written; see the Validation status below for what is declared.)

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
