---
name: satellite-co2
description: "Use to ask whether Carbon Mapper's CO2 plume rates fit what a large plant reports: hourly stack data for power plants (CAMPD), annual GHGRP totals for refineries and chemical plants. A lead, never an emission rate."
argument-hint: health | validate [--out F] | facility --lat L --lon L [--radius-km R] [--ghgrp-id N] [--out F]
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "semiannual"
  freshness-watch: "Carbon Mapper API (api.carbonmapper.org/api/v1/catalog plumes/annotated and scenes/annotated: field names, hide_emission, keyless access) and terms (carbonmapper.org/terms), CAMPD facilities/attributes and apportioned/hourly endpoints, Envirofacts GHGRP tables and newest reporting year"
---

# Satellite CO2 against reported CO2 (Carbon Mapper)

Carbon Mapper publishes CO2 plumes seen by aircraft (AVIRIS-NG, AVIRIS-3, GAO) and from orbit (EMIT,
Tanager), many with an emission rate for that moment. Power plants measure CO2 at the stack every
hour, so the published rates can be tested there. Refineries and chemical plants report only a yearly
total. This skill runs the power-plant test, then sets other plants' plumes beside their yearly total.

It does not estimate a rate from imagery. It uses the rates Carbon Mapper publishes.

## Validation status

Evidence tier (bayou-lab README), after the 2026-12-25 test: `facility` is **failed** and prints `UNVALIDATED`. Both
tests missed, mainly because the aircraft rates ran at about half the stack values.

**Pass rule, approved by the user 2026-12-25 before any satellite rate was read.** Counts of plumes,
their places and times, and the stack CO2 for those hours had been seen; the thresholds and sample
were set from those. A summary of local plume counts had been seen earlier the same day.

**Sample, both tests**
- US CO2 plumes published with a rate, sector 1A1 (electricity), 2021-01-01 to 2026-09-30, the end of
  CAMPD's published data on the day of the rule.
- The nearest CAMPD plant lies within 1 km, and no second CAMPD plant within 5 km of the plume.
- Satellite side: plumes at the plant are added within a scene; the plant-day value is the median over
  that local day's scenes.
- Stack side: CAMPD CO2 mass over all the plant's units, for the local-standard-time hour holding each
  scene, averaged over those hours. Short tons are converted to metric.
- Only plant-days with stack CO2 of at least 100 t/h. The floor uses the stack value, not the satellite's, so it
  does not select on the thing being tested.

**(A) National, without Louisiana.** Plants with another large CO2 source within 2 km are dropped: a GHGRP
facility with no subpart D (electricity generation) and at least 100,000 t CO2e in 2023. A total
that EPA's server will not return counts as large. Passes if all hold:
1. At least 100 plant-days at 40 plants.
2. Median satellite-to-stack ratio in [0.80, 1.25].
3. Its 95% interval (10,000 resamples of whole plants) lies inside [0.70, 1.43].
4. Spearman rank correlation of at least 0.6 across plant-days.
5. At least two-thirds of ratios within a factor of 2.

Aircraft and satellites are also taken separately. Each group's median must lie in [0.70, 1.43];
if one does not, only the other passes.

**(B) Louisiana.** The 2 km filter is not applied. Passes if there are at least 15 plant-days at 4 plants and
the median ratio lies in [0.67, 1.50]. The rest is reported only.
- As first approved, (B) used the filter. That left 13 plant-days at 2 plants, so the user dropped it for
  (B) the same day, still with no rate read. It makes (B) a test of crowded sites, where the method would be used.

**What a result means**
- If (A) or (B) fails, `facility` is `failed` and prints `UNVALIDATED`.
- If both pass, `facility` is `exploratory`, not higher. Refineries have many spread-out stacks, and a
  few plume snapshots are not a yearly average.
- A run with a network or source error left after retries is INCOMPLETE and gets no verdict.
- Nothing is claimed for sources under 100 t CO2/h.

**Reported with the result, never part of the verdict:** each instrument alone; the lower and upper half
of stack CO2; and (A) without plant-days where a plume at the plant had its rate hidden, since a
hidden plume makes the sum too low.

**Last result: (A) FAIL, (B) FAIL, 2026-12-25.** Three earlier attempts the same day stopped INCOMPLETE at
CAMPD's hourly call limit, before any ratio was computed or shown.

| | (A) National | (B) Louisiana |
|---|---|---|
| Sample | 261 plant-days, 73 plants (met) | 34 plant-days, 6 plants (met) |
| Median satellite-to-stack ratio | 0.75 (missed) | 0.53 (missed) |
| 95% interval | 0.69-0.89 (missed) | 0.48-0.71 |
| Rank correlation | 0.81 (met) | 0.63 |
| Within a factor of 2 | 73% (met) | 50% |

Single plant-day ratios in (A) run from 0.07 to 9.89. By group, in (A):

| | Plant-days | Plants | Median ratio | 95% interval | Rank correlation | Within a factor of 2 |
|---|---|---|---|---|---|---|
| Aircraft (missed) | 58 | 17 | 0.50 | 0.41-0.62 | 0.64 | 50% |
| Satellites (met) | 204 | 66 | 0.86 | 0.73-0.91 | 0.81 | 79% |

Reported only: GAO 0.43 (46 plant-days), AVIRIS-NG 0.69 (7), AVIRIS-3 1.15 (5), EMIT 0.88 (120), Tanager 0.84 (84).
Without plant-days that had a hidden plume, (A) is 0.80. The lower and upper halves of stack CO2 give 0.73 and 0.77.

**Post hoc checks (2026-12-25, after the result; none changes the verdict).**
- *Hour matching is not the cause.* Moving the stack hour one earlier or later gives 0.77 and 0.74 in (A).
- *Louisiana's miss is an aircraft result.* 27 of its 34 plant-days are aircraft (median 0.47). The
  7 satellite plant-days, at 3 plants, have a median of 1.06, too few to conclude from.
- *Satellites alone meet every (A) number.* That is a reason for a new test, not a pass: the
  group was picked out after the result. A new test needs its own rule and plumes not used here.
- *Why aircraft run low is not known.* A plume image that misses part of a plume, several stacks with only one plume
  published, and the wind used are all possible. This data does not separate them.

## Script

Standard library only, so no `uv` is needed.

```bash
S="${CLAUDE_PLUGIN_ROOT}/skills/satellite-co2"
python3 -I "$S/sco2.py" health
python3 -I "$S/sco2.py" facility --lat 30.0 --lon -90.5 --radius-km 1.5 --ghgrp-id 1000000 --out plant.json
python3 -I "$S/sco2.py" validate --out result.json     # tests (A) and (B)
python3 -I "$S/test_sco2.py"                           # offline tests on made-up plumes
```

- **`facility`** lists nothing by itself about who emitted a plume. It adds rated plumes within the radius per
  scene, takes each day's median, and divides by the plant's GHGRP CO2 for 2023 spread over 8,760 hours.
  Find the point with `bayou:facility-coordinates` and the GHGRP number with `bayou:epa-ghgrp-search`.
  Only scenes with at most 25% cloud count as clear.
- **`validate`** reads about 10 MB from Carbon Mapper and small CAMPD and GHGRP queries. CAMPD allows 1,000
  calls an hour per key; after HTTP 429 the run is INCOMPLETE, and a rerun continues from the cache.
- **Key:** only `validate` needs one, `CAMPD_API_KEY` (free, https://api.data.gov/signup/). The script reads it itself.
- **Exit codes:** 0 done or passed, 1 test failed, 2 usage, 3 no rated plumes, 5 source down or
  INCOMPLETE, 6 no key.

## Carbon Mapper's terms

Version of 2026-01-13, https://carbonmapper.org/terms, read 2026-12-25.
- Non-commercial use only, to further greenhouse-gas reduction, awareness or policy.
- Credit "Data by Carbon Mapper" on anything published, and share it under the same terms.
- The licence can be withdrawn. The script fetches live and caches none of it, and no Carbon Mapper data ships with
  the plugin. Keep `--out` files in the user's own project folder.

## Presenting a result

- Lead with the tier line the script prints. While it says `UNVALIDATED`, give no ratio as a finding.
- Give the number of days, the median and the range together, never one plume. Under 5 days, give no ratio.
- Say how many clear days had no published plume. That is not proof of no emission.
- Put it as a question for the plant or LDEQ: "on N days the plumes ran X times the yearly average; why?"

## Limits to carry into every output

- **Detected plumes only.** Days with weak plumes drop out, so the median leans high against a yearly average.
- **Merged plumes.** Neighbouring plants' plumes can overlap, and distance does not show the source.
- **Snapshots.** Passes are in daylight and mostly clear weather, and do not sample a year evenly.
- **Different kind of source.** The test used tall power-plant stacks; refineries have many, spread out.
- **Year mismatch.** GHGRP's newest year in the script is 2023; plumes run later.
- **CAMRA.** These are satellite and aircraft estimates, not monitoring data under La. R.S. 30:2383.1 et
  seq., but use the same caution: a gap is a lead, never a violation.
