---
name: satellite-ammonia
description: "Use to ask how much ammonia leaves the area around a fertilizer complex on a multi-year average, from IASI satellite maps, set beside reported tons; and whether a cracker area is a published satellite ethylene source."
argument-hint: health | ammonia --lat L --lon L [--first Y] [--last Y] [--reported-tons T] [--out F] | ethylene --lat L --lon L [--radius-km R] | tune | validate [--out F]
allowed-tools: Bash, Read
metadata:
  freshness-verified: "2026-12-25"
  freshness-cadence: "semiannual"
  freshness-watch: "CEDA IASI NH3 L3 v4R merged monthly files (OPeNDAP path, variable names, newest month, keyless access, terms), Dammers et al. 2019 supplement zip, Zenodo record 7085725 (Franco et al. 2022 ethylene catalogue), any open numeric ethylene map covering the US"
---

# Ammonia and ethylene from satellite (IASI)

IASI is an infrared sounder that sees ammonia and, faintly, ethylene. Averaged over years, large sources
stand out. This skill estimates the ammonia plume centred on a point, and looks up whether a place is in
the published catalogue of ethylene sources.

It cannot separate plants within about 20 km of each other, and it says nothing about a single day.

## Validation status

Evidence tier (bayou-lab README): `ammonia` is **exploratory**. It passed two tests on 2026-12-25, the second at
unseen industrial sites, but both compare it with other satellite estimates (Dammers et al. 2019), which is not ground
truth. It has never been checked against a stack or aircraft measurement, and it simplifies the published method. `ethylene` is a lookup of published detections (Franco et al. 2022) and estimates nothing.

**Test 1. Pass rule, approved by the user 2026-12-25 before any North American estimate was computed.** The
published values, and the European tuning below, had been seen.

- **Compared with:** Dammers et al. 2019 (ACP 19:12261), the supplement's 10-year IASI-A table at a fixed
  2.5 h lifetime. This is another satellite estimate from the same family of instruments, not a stack measurement.
- **Sites:** North American sites in that table with no other listed site within 50 km (39 before any are
  dropped for too few observations).
- **Estimate:** April-September 2008-2017, 50 km circle, median of the ring 60-100 km out as background,
  2.5 h lifetime.

Passes if all hold:
1. At least 30 sites.
2. Median ratio of this estimate to the published one in [0.67, 1.5].
3. Spearman rank correlation of at least 0.6.
4. At least two-thirds within a factor of 2. Zero and negative estimates count as misses.
5. Donaldsonville's ratio in [0.5, 2].

If any is missed, `ammonia` is `failed` and prints `UNVALIDATED`. If all hold it is `exploratory`, not
higher. A run with a source error is INCOMPLETE and gets no verdict.

**Tuning, Europe only** (43 sites; 42 at 70 km). It chose the circle and background:

| Circle, background | Median ratio | Rank correlation | Within a factor of 2 |
|---|---|---|---|
| 30 km, median | 0.39 | 0.54 | 37% |
| 30 km, 25th percentile | 0.68 | 0.41 | 58% |
| **50 km, median** | 0.86 | 0.43 | 74% |
| 50 km, 25th percentile | 1.46 | 0.30 | 60% |
| 70 km, median | 1.21 | 0.33 | 60% |
| 70 km, 25th percentile | 3.10 | 0.16 | 36% |

No setting reached a rank correlation of 0.6 in Europe. The user was told so and kept the threshold.

**Test 1 result: PASS, 2026-12-25.**

| Criterion | Result |
|---|---|
| Sites | 39, none dropped (met) |
| Median ratio | 1.03 (met) |
| Rank correlation | 0.73 (met) |
| Within a factor of 2 | 74% (met) |
| Donaldsonville | 0.57: 8.8 here, 15.4 kt/yr published (met, near the lower limit) |

Single-site ratios run from 0.15 to 4.27.

Test 1 used a simpler method, since replaced: ammonia summed in a 50 km circle, less the level of a ring around it.

**Post hoc check that led to test 2 (2026-12-25).** Most test 1 sites are farm and feedlot regions. At sites named
after a plant, in Europe and North America together (35), the circle method had a median ratio of 0.74 and a
rank correlation of 0.38. A plume reaches past the circle into the ring, so part of it was lost and part
subtracted. The method was changed to a least-squares fit of one plume on a sloping background.

**Test 2: unseen industrial sites, with the plume fit.** The user approved the plan 2026-12-25 (industrial sites only, the
same limits as test 1, at least 25 sites). The rule below was written before any of these sites was estimated.

- **Sites:** every isolated site in the same table whose name marks it as industrial (`INDUSTRIAL` in `snh3.py`), outside
  North America, and outside the part of Europe already used. 47 sites: 36 in Asia, Africa, South America
  and New Zealand, and 11 in the table's Europe region that the earlier map window did not reach.
- **Estimate:** April-September 2008-2017, 2.5 h lifetime, 30 km decay length, 15 km spread, fitted within 60 km.
- **Passes if all hold:** at least 25 sites; median ratio in [0.67, 1.5]; Spearman of at least 0.6; at least two-thirds
  within a factor of 2, zero and negative estimates counting as misses.
- **If it fails,** `ammonia` is `failed` and prints `UNVALIDATED`, whatever test 1 found, because plants are what
  the skill is for. If it passes, `ammonia` is `exploratory`, not higher.
- **Reported only:** the China region and the rest apart; and the same sites against the paper's estimates from CrIS, a
  different instrument. The paper's own IASI and CrIS values were compared first: rank correlation 0.66 at these
  sites, so 0.6 is close to the most that can be expected.

**Tier changed after the result, then changed back (post hoc).** Both rules said a pass would leave `ammonia`
`exploratory`, without saying why. On 2026-12-25 the user moved it to `published method` because it had passed. On 2026-12-26
the user moved it back, for two reasons. The README's `exploratory` tier is for a skill with no passing *ground-truth* test,
and both tests compare one satellite estimate with another at the same assumed 2.5 h lifetime, so an error in the lifetime
would not show. And this is a simplified variant (monthly maps, one plume shape, winds from all sides), not a reproduction
of the paper's method. No limit, site or result changed either time.

**Settings chosen at sites already seen** (Europe and North America), by `tune`. An extract:

| Decay length, fitted within | Industrial (35): median, rank, factor of 2 | Other (47-48): median, rank, factor of 2 |
|---|---|---|
| 20 km, 60 km | 0.72, 0.62, 80% | 0.95, 0.76, 90% |
| **30 km, 60 km** | 0.93, 0.62, 83% | 1.23, 0.76, 81% |
| 30 km, 100 km | 1.13, 0.44, 74% | 1.30, 0.81, 83% |
| 40 km, 60 km | 1.17, 0.62, 77% | 1.53, 0.76, 73% |

**Test 2 result: PASS, 2026-12-25** (first and only run).

| | Sites | Median ratio | Rank correlation | Within a factor of 2 |
|---|---|---|---|---|
| **All (the test)** | 47 | 1.11 (met) | 0.65 (met) | 77% (met) |
| China region | 22 | 1.12 | 0.80 | 86% |
| Elsewhere | 25 | 1.11 | 0.52 | 68% |
| Against CrIS instead | 31 | 1.03 | 0.50 | 65% |
| The paper's IASI against its CrIS | 31 | 0.81 | 0.67 | 87% |

- Single-site ratios run from 0.16 to 3.24, so one plant's estimate can be off by a factor of 3 or more.
- The rank correlation passed narrowly: resampling sites gives 0.43-0.82 (post hoc).
- Against the other instrument it does worse than the paper's own method, and would miss both 0.6 and two-thirds.
- Rerun on the 39 test 1 sites (already seen, so not a test), the new method gives 1.29, 0.83 and 82%, and Donaldsonville
  13.9 against 15.4 kt/yr.

**Search for ground truth, 2026-12-31: too few sites for a test.** Two fertilizer plants were found with an ammonia rate
measured from aircraft: Enid, Oklahoma (350 ± 50 and 730 ± 125 kg/h on two days in 2016, about 3 and 6 kt/yr;
[Schobesberger et al. 2023](https://doi.org/10.5194/amt-16-247-2023)) and Piesteritz, Germany (about 2.2 kt/yr on two flights, or up to
about 12 on the first if the plume did not rise, which the authors think less likely; [Noppen et al. 2023](https://doi.org/10.1016/j.rse.2023.113559)). Both best estimates are
below IASI's detection limit of about 9.5 kt/yr, so this skill's estimate was not compared with them. The tier is unchanged.

- **Lifetime.** No measured lifetime was found for a plant's plume. Near Colorado feedlots on hot, dry middays, ammonia was lost at a
  rate equal to a lifetime of about 2.8-3.2 h
  ([Juncosa Calahorrano et al. 2025](https://doi.org/10.1029/2024JD041559); the conversion is ours). That is inside the 1.2-3.5 h
  range used here. It does not validate 2.5 h at a fertilizer plant.
- **Plume imaging,** also from satellites but with no assumed lifetime, disagrees with the published 2.5 h IASI values in both
  directions: about three times higher at Khor Al Zubair, Iraq (where the published CrIS value agrees with the imaging), and
  less than half at Tolyatti, Russia
  ([Tijhuis et al. 2026](https://doi.org/10.5194/amt-19-7131-2026), medians of detected scenes). These are single moments, not
  yearly means, so they do not show which is right.

## Script

Standard library only, so no `uv` is needed. No account or key.

```bash
S="${CLAUDE_PLUGIN_ROOT}/skills/satellite-ammonia"
python3 -I "$S/snh3.py" health
python3 -I "$S/snh3.py" ammonia --lat 30.0 --lon -90.5 --reported-tons 1000 --out area.json
python3 -I "$S/snh3.py" ethylene --lat 30.0 --lon -90.5
python3 -I "$S/snh3.py" validate --out result.json     # test 2 above
python3 -I "$S/snh3.py" tune                           # the settings table above
python3 -I "$S/test_snh3.py"                           # offline tests on made-up maps
```

- **Method.** Emission = ammonia in the fitted plume / lifetime. The maps are the
  ESA CCI IASI L3 v4R morning columns, monthly on a 0.2 degree grid, averaged by number of observations.
- **`ammonia`** defaults to 2008-2024. It prints the estimate, an interval from resampling years, the range over
  lifetimes of 1.2-3.5 h, the value at 12 h (Van Damme et al. 2018), and how many places 110-400 km away it exceeds.
- **`--reported-tons`** is the yearly mean, in short tons, of every ammonia reporter around the point, each weighted by
  how much of it the fit picks up. The rest of a distant source goes to the background:

  | Distance from the point | 0 km | 10 km | 15 km | 20 km | 25 km | 30 km | 40 km |
  |---|---|---|---|---|---|---|---|
  | Weight | 1 | 0.89 | 0.77 | 0.62 | 0.46 | 0.30 | 0.04 |

  Take the tons from `bayou:ldeq-eric-emissions` (`Ammonia - lb`, all facilities, same years) and cross-check
  a year or two with `bayou:epa-tri-search`. Do not add ERIC's `Ammonia - CRI - tons` or TRI to the ERIC pounds.
- **`ethylene`** gives published detections within the radius. No open numeric map or rate covers a US site, so
  no emission can be computed.
- **Size and time.** A new place reads a few MB in about a minute. `validate` reads about 65 MB and `tune` about 20 MB;
  get the user's agreement before `validate`. Maps are cached in `~/.cache/bayou-lab/satellite-ammonia`.
- **Exit codes:** 0 done or passed, 1 test failed, 2 usage, 3 no data, 5 source down or INCOMPLETE.

## Terms

- **Ammonia maps:** ESA Precursors for Aerosols and Ozone CCI, IASI NH3 L3 v4R (ULB-LATMOS), from
  [CEDA](https://catalogue.ceda.ac.uk/uuid/2ec5b1fb653445bdbbd0dcd69dd223da). Any use; acknowledge the ESA CCI and
  the project, and cite the dataset's DOI. If the maps are a major part of a scientific paper, the producers ask that
  co-authorship be considered.
- **Ethylene catalogue:** Franco et al. 2022, doi 10.5281/zenodo.7085725, CC BY 4.0.

## Presenting a result

- Lead with the tier line, and always name the area ("the plume centred on ..."), never one plant when
  others are within 30 km.
- Give the estimate with its lifetime range. The interval from resampling years covers year-to-year change only.
- State the value at 12 h too. If the reported total lies between the 12 h value and the top of the range, the satellite does not
  show under-reporting.
- If the place does not stand out from its region, report no emission.
- For ethylene, say "a published satellite source", and never read a missing place as no emission.

## Limits to carry into every output

- **The lifetime sets the answer.** Half the lifetime doubles the emission, and no local measurement fixes it.
- **Neighbours blur in.** Nearby complexes, farms, sewage works and traffic are partly counted. The sloping
  background removes only what is spread evenly.
- **One plume shape everywhere.** The fit assumes the same wind distance (30 km) at every site and winds from all sides.
- **April to September, mid-morning,** scaled to a full year. Winter and night releases are not seen.
- **Multi-year only.** It cannot show an incident, and a trend between periods mixes in weather and chemistry
  (less sulfur dioxide leaves more ammonia in the air).
- **Weak sources vanish.** Dammers et al. put their IASI detection limit near 9.5 kt/yr.
- **Not other gases.** IASI cannot show ethylene oxide or chloroprene here.
- **CAMRA.** These are satellite estimates, not monitoring data under La. R.S. 30:2383.1 et seq., but use the
  same caution: a gap is a lead, never a violation.
