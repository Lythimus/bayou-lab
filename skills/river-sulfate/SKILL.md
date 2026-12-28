---
name: river-sulfate
description: "Use to test whether sulfate in a Louisiana river rose or fell once river flow and season are removed, or how much sulfate in a sample is more than sea salt explains. Both failed their tests and print UNVALIDATED."
argument-hint: health [--install] | trend --data DIR --site ID --gauge NUMBER [--start Y --end Y] | seasalt --data DIR --site ID
allowed-tools: Bash, Read
metadata:
  freshness-verified: "2026-12-27"
  freshness-cadence: "annual"
  freshness-watch: "Water Quality Portal result service (resultPhysChem profile, characteristicName Sulfate and Chloride, column names); the Portal's newer wqx3 service (fullPhysChem profile), the only source of USGS samples after early 2024; USGS daily-values service in rdb format; EGRET 3.0.12 and EGRETci 2.0.5 on CRAN; USGS trend release doi 10.5066/P9EZZ17E"
---

# River sulfate: trends without flow and season, and sulfate beyond sea salt

Sulfate in a river moves with flow and season, so two years cannot simply be compared. `trend` removes both with
USGS's own method, Weighted Regressions on Time, Discharge and Season (WRTDS, R packages EGRET and EGRETci), and
gives the percent change between two water years with a 90% interval from 100 block-bootstrap refits. `seasalt`
subtracts the sulfate that sea salt would bring (0.140 times chloride) from each sample.

## Validation status

Evidence tier (bayou-lab README), after the 2026-12-27 tests:
- `trend`: **failed**. Test B missed one of its three limits, so every trend prints `UNVALIDATED`.
- `seasalt`: **failed**. Test D missed one of its two limits, so it prints `UNVALIDATED`.

Nothing either command gives is reported as a finding.

**Pass rule, declared 2026-12-27 before any model was fitted.** Concentration decides A, B and C. Load is scored on
A and B by the same limits.

**(A) Reproduce USGS.** 30 sites drawn at random from the accepted 2002-2017 sulfate models in USGS's release (doi
10.5066/P9EZZ17E), plus its four in Louisiana, rebuilt from raw samples and flow. Passes if all hold:
  1. the published change lies inside this skill's 90% interval at 80% of sites or more;
  2. the median absolute difference is 5 percentage points or less;
  3. direction agrees at 90% or more of the sites whose published interval excludes zero.

**(B) Known answers.** At 14 Louisiana sites, keep the real dates, flows and reporting limits, and replace sulfate with
simulated values whose true change is 0, +25% or -25%. Passes if all hold over the 42 runs:
  1. the 90% interval holds the true change in 34 or more;
  2. at most 4 of the 14 no-change runs report a change;
  3. the median error is 5 points or less.

**(C) Two agencies, one river.** LDEQ against USGS at Belle Chasse and St. Francisville, water years 2006 to 2024.
Passes if, at both, the trends differ by 15 points or less and the 90% interval of the difference includes zero.

**(D) Sea salt.** Samples with 10,000 mg/L of chloride or more, where nearly all sulfate should be sea salt. Passes if:
  1. the median of site medians of sulfate / (0.140 x chloride) is 0.95 to 1.05;
  2. the 90% interval includes zero excess in 80% or more of samples.

**What a result means.** A and B pass: trends from USGS and Arkansas samples are **published method**. LDEQ trends also
need C, and stay **exploratory** where over 10% of samples are below the reporting limit. A or B fails: every trend
prints `UNVALIDATED`. D stands alone. A run stopped by missing data or an error is INCOMPLETE. Any later change to
these rules is labelled post hoc.

**Changed before scoring.** Two of the 30 sites in A rest on samples that are not in the Water Quality Portal, and
were replaced by the same random draw. The Ouachita site LADEQWPD_WQX-0013 is compared from 2008, because its gauge
has no earlier flow. Three Louisiana sites in A take their flow from the USGS release's own input files. After B, C
and D were scored but before A was, `wrtds.R` was changed to skip a resample whose fit comes back empty and draw
another, because EGRETci stopped on one at site 09504000. No other site had stopped.

**Last result, 2026-12-27, each test scored once:**

(A) **PASS, 3 of 3.** All 34 published changes lay inside this skill's interval (34 of 34), the median difference was
0.7 points, and direction agreed at 23 of 24 sites. Load passed too: 34 of 34, 1.4 points, 21 of 21. The skill runs
USGS's method correctly; B is what shows the method is not accurate enough on these rivers.

(B) **FAIL, 2 of 3.** The interval held the true change in 38 of 42 runs, and 1 of 14 no-change runs reported a change.
The median error was 5.95 points against a limit of 5. Load failed the same way: 37 of 42, 1 of 14, 5.94 points.

(C) **PASS.** The agencies' trends differ by 4.3 points at Belle Chasse (90% interval -12 to +24) and 4.2 at St.
Francisville (-8 to +26). This does not rescue B.

(D) **FAIL, 1 of 2.** The ratio was 0.962. The interval included zero in 71% of 1,059 samples from 193 sites.

**Post hoc, for whoever picks this up.** These explain the failures and change nothing.
- B: the errors depend on the river. They averaged 2 to 13 points at the five Mississippi River sites and up to 30 at the
  smaller ones. A true rise of 25% was detected at 5 of 14 sites, and a true fall of 25% at 11 of 14.
- D: 25% of samples missed low and 4% missed high. 2010-2014 was worst (47% included zero, median ratio 0.89), when LDEQ
  was mixing two laboratory methods. That may affect LDEQ trends too.

## Script

```bash
S="${CLAUDE_PLUGIN_ROOT}/skills/river-sulfate"
W() { uv run -q --no-project --python 3.12 --with pandas==2.2.3 --with numpy==2.1.3 python -I "$S/rsulf.py" "$@"; }

W health                                     # is R ready, with the package versions tested?
W health --install                           # build EGRET and EGRETci into ~/.cache/bayou-lab
W trend --data DIR --site USGS-07374525 --gauge 07374000
W seasalt --data DIR --site LADEQWPD_WQX-0051
```

- **`trend`** needs R, 60 or more sample days, and daily flow from a gauge on the same river. One site takes several
  minutes. `--start` and `--end` are water years (October to September, named for the year they end in), 2006 and 2024
  by default. The 14 tested sites and their gauges are `SITES` in `rsulf.py`.
- **`seasalt`** writes one row per day with both sulfate and chloride to `seasalt-<site>.csv`.
- **R setup.** `RSULF_R_LIB` moves the package folder. `wrtds.R` stops if the versions differ from those tested. R can
  report success when packages failed to build, so run `health` afterwards. On a Mac with Homebrew R, the build can
  fail for two reasons that `--install` does not fix: R's Fortran library paths naming an older GCC than the one
  installed, and a missing udunits library. Set `FLIBS` and the udunits paths in a file named by `R_MAKEVARS_USER`.
- **Exit codes:** 1 test failed, 2 usage, 3 no data, 4 gate refused, 5 source changed or INCOMPLETE.
- **`validate.py`** (`prep`, `run`, `score`) reruns the tests. All 90 fits take about 90 minutes on a laptop. `prep`
  needs the USGS release files and Portal downloads in its data folder.

## Limits to carry into every output

- **Never a cause and never a violation.** A trend does not say where the sulfur came from: geology, farm runoff,
  wastewater and air pollution all add sulfate.
- **A wide interval is not "no change".** In test B most real 25% rises went undetected.
- LDEQ used two laboratory methods for sulfate from 2009 and changed its reporting limits, which can look like a trend.
- `seasalt` treats all chloride as sea salt, so oilfield brine, wells or sewage make its answer too low.
- For the samples themselves, use `bayou:usgs-water-data` and `bayou:cwa-watershed-context`.
