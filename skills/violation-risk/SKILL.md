---
name: violation-risk
description: "Use to rank a state's permitted dischargers (NPDES/LPDES) by how likely they are to fail a Clean Water Act inspection, list high-risk ones nobody has inspected, or test whether inspections track risk or who lives nearby."
argument-hint: health | fetch --data DIR --yes | score --data DIR [--state LA] [--county LA089,LA093] [--years 5] [--out F] | audit --data DIR [--start D --end D] | compare --data DIR [--year Y] | validate forward --data DIR | validate hino --data DIR --reference R1 R4
allowed-tools: Bash, Read
metadata:
  freshness-verified: "2026-12-25"
  freshness-cadence: "annual"
  freshness-watch: "ECHO npdes_downloads.zip (eight member tables, their column names, HTTP range support, weekly refresh); EPA record numbers still issued in time order (NPDES_VIOLATION_ID, ACTIVITY_ID); Stanford record hr919hp5420; data.census.gov keyless table endpoint and newest ACS 5-year release; CenPop2020 block-group centres"
---

# Violation risk and inspection fairness

Inspections are scarce. This skill learns from past Clean Water Act inspections which permits are likely to
fail one, scores every permit in force, and lists high-scored permits with no recorded inspection. It then asks
whether inspections went where the risk was, and whether that differs by who lives nearby.

The method follows Hino, Benami & Brooks, "Machine learning for environmental monitoring", Nature
Sustainability 1:583-588 (2018), doi 10.1038/s41893-018-0142-9. The article is closed access and was not read;
the design comes from its abstract, its press release and the authors' public script. Their script and data are
CC BY-SA: the script was run outside this plugin and none of it is included here.

## Validation status

Evidence tier (bayou-lab README), after the 2026-12-25 tests:
- `score` for Louisiana: **published method**. Say when citing it that test (B) was amended after a first run.
- `score` for other states, `audit` and `compare`: **exploratory**.

**Pass rule, declared 2026-12-25 before any model was fitted.** Seen beforehand: the study's headline
results (abstract and press release; the article is closed access and was not read), the authors' script,
and yearly counts and failure rates of Louisiana inspections.

**(A) Reproduction.** Does the method give Hino, Benami & Brooks's published gain on their own data?
- **(A0) Their script,** run outside this plugin on their files, regression forest only, with the first 40 of
  its 500 random splits and a current version of `grf`. Passes if the unconstrained national reallocation finds
  at least 6.5 times the base share of failed inspections ("over seven times" in the abstract) and the most
  constrained one (state budgets, half of majors, random minimum for the rest) finds 1.5 to 2.5 times
  ("double").
- **(A1) This skill's own code** on the same data. Passes if both numbers fall in the same bands and each is
  within 15% of A0's.

**(B) Louisiana, forward in time.** "Unpermitted facility" records (LAU numbers) are left out throughout. For each year 2021-2024, train only on Louisiana inspections before 1
January of that year, score that year's inspections, pool the four years. 2025 and 2026 are left out: violations
are still being entered. Passes if all hold:
  1. pooled AUC at least 0.65, with the lower end of its 95% interval (permits resampled) above 0.60;
  2. the top-scored tenth of each year's inspections fails at least 1.75 times as often as all of them;
  3. pooled AUC is higher than that of a one-line rule: rank by violations recorded in the five years before.

**(C) Who is ranked high, reported, not scored.** After Benami et al. (2021): does a model of *whether* a permit
will exceed a limit pick different communities than a model of *how many* exceedances it will have?

**What a result means.** A0, A1 and B all pass: `score` is **published method**. A0 or A1 fails, or B fails:
`score` prints `UNVALIDATED`. `audit` is **exploratory** either way: nothing published checks it. A download or
parsing error is INCOMPLETE, not a miss. Any later change to these rules is labelled post hoc.

**Amended 2026-12-25 after (B)'s first run passed; its results had been seen.** That run is void: it used hindsight.
EPA gives the date a violation happened, not the date it was entered, and Louisiana's violations are entered a median
of about 14 months later. "History" therefore held records nobody could have seen. Now:
- each violation, inspection and enforcement action counts only from its estimated entry date, read from EPA's
  record numbers, which run in time order;
- training stops two years before each test year, and an inspection counts as failed only if the violation had been
  entered by the start of that year.
The four conditions are unchanged. The change can only take information away from the model, so a pass still counts.

**Last result, 2026-12-25:**

(A0) **PASS.** The authors' script: 7.37 times the base share unconstrained, 1.89 times under the tightest limits.
Three calls were adapted to current R packages, and rows were passed as plain tables.

(A1) **PASS, 4 of 4.** This skill's code: 7.61 and 2.06 times. 80,126 inspected facilities, AUC 0.922.
Both use random hold-outs, as the study did, not a test forward in time. They show that the published result
reproduces, not how well such a model would do in use.

(B) run 1, **void:** AUC 0.901, one-line rule 0.860, top tenth 4.30 times. Kept to show what hindsight is worth.

(B) run 2, under the amendment: **PASS, 4 of 4.** 2,363 inspections of 2,160 permits.

| | trained on | inspections | failed | AUC |
|---|---|---|---|---|
| 2021 | 4,966 | 622 | 18.0% | 0.773 |
| 2022 | 5,578 | 622 | 14.1% | 0.787 |
| 2023 | 6,071 | 570 | 12.8% | 0.772 |
| 2024 | 6,693 | 549 | 11.7% | 0.832 |
| pooled | | 2,363 | 14.3% | 0.786 (0.760 to 0.812) |

The one-line rule scored 0.696. The top-scored tenth failed 50.4% of the time, 3.54 times the average.

(C), 2024, reported only: ranking by *whether* and by *how many* picked lists that overlapped by 66%, with
almost the same people nearby (40.4% and 40.0% people of color, 38.2% for all permits). Benami et al. found a
gap nationally; none shows here.

## Script

```bash
S="${CLAUDE_PLUGIN_ROOT}/skills/violation-risk"
V() { uv run -q --no-project --python 3.12 --with numpy==2.3.5 --with scipy==1.16.3 --with pandas==2.3.3 \
        --with scikit-learn==1.7.2 --with pyreadr==0.5.3 python -I "$S/vrisk.py" "$@"; }

V health                                     # are the sources still there, and how big?
V fetch --data DIR                           # prints the size and stops; --yes once the user agrees
V score --data DIR --county LA089,LA093,LA095 --years 5 --out scores.csv
V audit --data DIR --start 2020-01-01 --end 2024-12-31
V compare --data DIR --year 2024
V validate forward --data DIR                # test (B)
V fetch --data DIR --hino                    # the study's files, 150 MB, for test (A1)
V validate hino --data DIR --reference 7.37 1.89
```

- **`fetch`** reads eight tables out of EPA's zip (about 280 MB in December 2026, 1.4 GB unpacked). State the size
  and get the user's agreement before adding `--yes`.
- The first run for a state cuts its rows out of the national tables: under a minute on a local disk, several
  minutes over a network share. Later runs reuse them.
- **`score`** gives each permit in force the chance that an inspection would record a violation, with a 90%
  interval from 50 refits. `--as-of` scores a past date using only what was on file then.
- **`audit`** scores permits as of `--start`, then checks which were inspected by `--end`.
- **`compare`** predicts next year's limit exceedances from quarterly records, which exist without an inspection.
- **Exit codes:** 1 test failed, 2 usage, 3 no data, 4 gate refused, 5 source changed or INCOMPLETE.

## Reading a result

- **Failed** means EPA holds a "single event violation" dated to the inspection's first or last day. These
  include late or missing reports as well as spills and broken equipment. Read the violation before describing it.
- **A blank in `years_since_inspection`** means no inspection on file, not that none happened.
- **`limit_exceedances_3y`** comes from the permit holder's own reports. A permit with many and no inspection is a
  stronger question for the agency than a high score alone.
- **Audit odds near 1 with an interval across 1** mean no difference was detected. That is not proof of fairness.
- Neither race, income nor location is a predictor. They could still enter through permit type or industry.

## Limits to carry into every output

- **Never a violation, and never a claim about a named permit from its score alone.** Check each one in
  `bayou:epa-echo-search` and `bayou:violation-ledger` before it appears anywhere public.
- **Only inspected permits have outcomes.** Louisiana inspects nearly all individual permits and few general ones,
  so scores for general permits rest on the few that were visited, often for a reason.
- Entry dates are estimates from record numbers. The newest two years are left out of training because their
  violations are still arriving, and 2024's failure rate may still rise.
- "Unpermitted facility" records are left out, so unpermitted dischargers never appear.
- The audit covers permits with coordinates, and looks at block groups centred within a mile (or the nearest).
- States enter violations very differently. Some enter almost none, and a model of such a state learns
  data entry. Run a forward test before using another state's scores.
