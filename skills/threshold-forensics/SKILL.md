---
name: threshold-forensics
description: "Use to ask whether self-reported compliance values (90th-percentile lead in drinking water, or any CSV of results against a limit) sit exactly at an action threshold more often than rounding explains, nationally or by state."
argument-hint: health | fetch --data DIR | lcr --data DIR [--state LA] [--start Y --end Y] | test --csv F --value-col C --threshold T --window LO HI --points P... | validate national --data DIR | validate simulate --data DIR
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "annual"
  freshness-watch: "ECHO SDWA_latest_downloads.zip (members SDWA_LCR_SAMPLES.csv and SDWA_PUB_WATER_SYSTEMS.csv, their column names, HTTP range support); Lead and Copper Rule thresholds (0.005 and 0.015 mg/L under the 1991 rule; the revised rules bring in 0.010 mg/L); Andarge et al. 2025 corrections or replication-package updates (openICPSR 210045)"
---

# Threshold forensics on self-reported data

Water systems report their own lead results. A result at or under 0.005 mg/L can earn reduced
monitoring; one at or under 0.015 mg/L avoids treatment and public notice. If reports pile up exactly at
those numbers, the record may understate the problem. Systems may also round to three decimals, which puts
honest reports at 0.005 too. Ordinary bunching tests cannot separate the two.

This skill implements the method that does: Andarge, Ghanem, Keiser & Lade, "Quantifying Threshold
Manipulation in the Presence of Rounding", AER: Insights 7(3):285-305 (2025), doi 10.1257/aeri.20240258
(open copy: PMC12530110). The code is written from the article and its appendix B.2; the authors'
replication package was not used.

## Validation status

Evidence tier (bayou-lab README), after the 2026-12-24 tests:
- `lcr`, nation, small and medium systems, 0.005 mg/L, 2011-2015 or 2016-2020: **published method**.
- Everything else is **exploratory**: large systems, 0.015 mg/L, other years, `--exclude-state`, `--state`, and
  `test` on other data.

Say this when citing the published-method results: test (A) passed only after its sample definition was
corrected, and the correction followed a run whose estimates had been seen. The amendment first said a pass
under it would earn only exploratory. The user reviewed the results and raised the tier on 2026-12-24, after
the pass, so the higher tier is a post hoc decision.

**Pass rule, declared 2026-12-24 before any row of EPA's data was read.** The published targets had been
read: a reproduction needs them. Both tests must pass.

**(A) National rerun.** Does the skill reproduce the paper's Table 2 at 0.005 mg/L from EPA's current data?
- **Sample, from the paper:** 90th-percentile lead reports, 2011-2020, from active water systems; zeros,
  non-detects and values over 100 mg/L dropped; before and from January 2016; small systems serve
  1-3,300 people, medium 3,301-50,000, large over 50,000.
- **Choices the paper leaves open, fixed here:** a report is dated by the end of its sampling period;
  "active" is activity code `A` today; one row per system and sample ID; system type is not filtered.
- **Settings, from appendix B.2:** roundable intervals of 0.0005 either side; manipulation windows
  (0.0035, 0.0075) and (0.0135, 0.0175), both censored in one fit; comparison points 0.001, 0.002, 0.003,
  0.008, 0.009 for the lower threshold and 0.010-0.013, 0.018-0.020 for the upper; simple average;
  standard errors from 200 bootstrap draws of water systems. An empty comparison interval is left out.
- **Passes if** all of these hold for excess rounding at 0.005 mg/L:
  1. medium systems 2011-2015 within 0.52 points of 3.114%, small within 0.17 of 0.535% (two published
     standard errors each);
  2. both are significant at 5% (estimate over 1.96 standard errors);
  3. medium and small systems 2016-2020 are both not significant at 5%.
- EPA revises these records and the authors used a 2021 copy, so an exact match is not expected.
- **INCOMPLETE, not a miss,** if any of the four sample sizes is more than 15% from the published one
  (small 57,774 and 44,858; medium 13,223 and 9,908): the data would then not be the paper's sample. The
  same goes for a download or parsing error.
- **Amended 2026-12-24 after run 1 came back INCOMPLETE (post hoc: run 1's estimates had been seen).** The
  sample is rebuilt to match the authors' 2021 copy: a report is dated by the *start* of its sampling
  period; only reports EPA first received by the end of 2021 count; a system that closed in 2021 or later
  counts as active. The change was chosen from row counts alone, by comparing nine row definitions with the
  paper's six sample sizes, and no estimate was computed during that search. The three pass conditions and
  the 15% limit are unchanged. One run is allowed under the amendment. Because the change came after a run
  whose estimates were seen, a pass under it earns **exploratory**, not published method.
- Reported but not scored: large systems, 0.015 mg/L, the probability-weighted average, the bounds, and
  the run without Alabama.

**(B) Simulation.** Does it recover a known share, and stay quiet when there is only rounding?
- 15,000 values per run from the distribution fitted to medium systems 2011-2015, as in the paper's
  Table 1. Rounding probability 0, 5 or 10%; shifted share 0, 2.5 or 5%: nine settings, 500 runs each,
  200 bootstrap draws per run.
- **The true value** is the paper's definition, P(X = c) − P(X(0) = c). It is slightly below the share
  shifted (about 4.9 for 5% shifted with 10% rounding), because some shifted values would have been
  rounded to the threshold anyway.
- **Passes if** in every setting the 95% interval covers the true value in at least 90% of runs, and in
  the settings with no shifting the interval-share test rejects in at most 8% of runs.

**What a result means.** If both pass, `lcr` for the nation at 0.005 mg/L is **published method**. If either
fails, everything prints `UNVALIDATED` and nothing is reported as a finding. State placement, other
periods, 0.015 mg/L and `test` on other data are **exploratory** either way: no published value checks
them. Any later change to these rules is labelled post hoc.

**Last result:**

(A) run 1, 2026-12-24: **INCOMPLETE.** Sample sizes for 2016-2020 were 42% (small) and 48% (medium) above the
paper's. Its estimates at 0.005 mg/L, for the record: medium 2011-2015 2.277% (SE 0.267), outside the band;
small 2011-2015 0.582% (0.087), inside; small 2016-2020 0.302% (0.059) and medium 2016-2020 1.268% (0.169),
both significant where the paper found nothing.

(A) run 2, 2026-12-24, under the amendment: **PASS, 6 of 6.** Excess rounding at 0.005 mg/L, percent (SE):

| | reports, here / paper | here | paper |
|---|---|---|---|
| small 2011-2015 | 54,855 / 57,774 | 0.575 (0.080) | 0.535 (0.083) |
| medium 2011-2015 | 13,270 / 13,223 | 2.970 (0.257) | 3.114 (0.261) |
| large 2011-2015, not scored | 1,716 / 1,613 | 1.443 (0.730) | 1.260 (0.718) |
| small 2016-2020 | 47,596 / 44,858 | 0.100 (0.069) | 0.070 (0.074) |
| medium 2016-2020 | 10,753 / 9,908 | 0.107 (0.158) | 0.052 (0.169) |
| large 2016-2020, not scored | 1,764 / 1,581 | -0.088 (0.468) | -0.151 (0.496) |

- Large 2011-2015 comes out just significant here and not in the paper. Large 2016-2020 trips the fit warning.
- Without Alabama, small 2011-2015 falls to 0.116 (0.088) and medium to 0.355 (0.181), neither significant.
  The paper still finds medium significant without Alabama.
- At 0.015 mg/L, medium 2011-2015 is 0.101 (0.053), not significant; the paper finds a small significant
  excess. Do not lean on the upper threshold.

(B), 2026-12-24: **PASS, 9 of 9 settings,** 500 runs each, no failed fits. Coverage of the 95% interval ran from
93.2% to 96.4% (100% in the setting with neither rounding nor shifting, where the estimate is exactly zero).
With no shifting, the interval test rejected in 4.2 to 4.8% of runs; with shifting, in all of them. The mean
estimate was within 0.005 points of the true value everywhere. The process was killed after eight settings; the
ninth was run alone afterwards with the seeds it would have had and unchanged estimator code. This shows the
code works on data built to its own assumptions, no more.

## Script

```bash
S="${CLAUDE_PLUGIN_ROOT}/skills/threshold-forensics"
T() { uv run -q --no-project --python 3.12 --with numpy==2.3.5 --with scipy==1.16.3 python -I "$S/tforen.py" "$@"; }

T health                              # are EPA's two tables still there?
T fetch --data DIR                    # 40.8 MB on 2026-12-24, 250 MB unpacked
T lcr --data DIR --start 2016 --end 2020 --state LA
T validate national --data DIR        # test (A), under a minute
T validate simulate --data DIR        # test (B), 15 minutes or more; half the cores, low priority; --only N for one
T test --csv dmr.csv --value-col value --cluster-col permit --threshold 0.05 --unit 0.01 \
       --window 0.035 0.075 --points 0.01 0.02 0.03 0.08 0.09
```

- **`fetch`** reads only two tables out of EPA's 558 MB drinking-water archive. It prints the size first and
  needs `--yes` over 50 MB. State the size and get the user's agreement before running it.
- **`lcr`** fits small, medium and large systems apart, for reports whose sampling period starts between
  `--start` and `--end`. `--exclude-state AL` shows how much one state drives a result. `--size` limits it to
  one class; `--out` writes JSON. It uses EPA's current file, not the 2021 copy that `validate` rebuilds.
- **`--state`** does not fit the state alone: no state has enough reports. It asks whether, among reports
  near a round number, more sit exactly on 0.005 than on the comparison points, in that state's own data.
  Some states' files hold almost only rounded values. The test is blind there and says `CANNOT TELL`; that is
  not reassurance. The line under it, the share of all reports near 0.005 beside other states', is context
  only: water chemistry and pipe age differ between states.
- **`test`** runs the same estimator on any CSV, for example discharge monitoring results for one parameter
  under one limit. It needs at least 500 positive values. Choose the window and points before looking at the
  result: the window runs from just under the threshold to the highest value worth pulling down to it, its
  ends must not be round values, and the points are round values outside it. Put one limit in each run;
  permits with different limits cannot be pooled as raw values.
- **Exit codes:** 1 test failed, 2 usage, 3 no data, 4 gate refused, 5 source changed or INCOMPLETE.

## Reading a result

- **Excess rounding** is the share of all reports sitting exactly at the threshold beyond what rounding
  elsewhere predicts. Give it with its standard error and the bounds, which show how far the answer moves if
  rounding near the threshold is allowed to differ.
- The **interval share** test asks whether the whole rounding interval holds too many or too few reports. Its
  size does not measure manipulation.
- **Largest fit gap** over 2 points prints a warning: the fitted curve is the counterfactual, so do not use
  that block.
- Run `--exclude-state` before writing about a national result. The paper's 2011-2015 cluster was mostly
  Alabama, whose regulator reported the lab's detection limit where a zero was due. A strong cluster was a
  paperwork practice.

## Limits to carry into every output

- **Never a fraud claim, and never about a named system.** The method cannot tell which reports are involved.
  It says "ask how these numbers were produced": lab detection limits, who computes the percentile, and the
  rounding rule used. For one system's record use `bayou:ldh-drinking-water`; to ask for lab sheets use
  `bayou:la-public-records-request`.
- **No excess is not a clean bill.** Only values placed exactly at the threshold are counted. Sampling
  low-risk homes, flushing taps or dropping samples leaves no mark here. With Louisiana's few reports, a null
  says little.
- Zeros and non-detects are left out, about a quarter of all lead reports on file, so shares are of detected
  reports only.
- 0.005 and 0.015 mg/L are the 1991 rule's numbers. Check which rule applied in the period studied: the
  revised rules bring in 0.010 mg/L, which is a comparison point here and could not stay one.
- EPA keeps receiving old reports, so results for the same years change between downloads. Cite the file date
  that `fetch` prints.
