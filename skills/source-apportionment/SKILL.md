---
name: source-apportionment
description: "Receptor-model source apportionment of public speciated air monitoring data with EPA's ESAT (Environmental Source Apportionment Toolkit, Smith et al., JOSS 2024), the open-source successor to EPA PMF 5.0. Builds the concentration and uncertainty matrices from bayou's reference-data schema (bayou:public-air-monitors aqs.py rows for PAMS VOCs, speciated PM2.5 or HAPs) with PMF5's own uncertainty equations, below-detection and missing-value rules and S/N screening; then runs batches of uncertainty-weighted NMF for a chosen number of factors, with Q/Qexp by factor count, per-species fit, factor profiles (% of species), contribution time series and bootstrap mapping. An EXPERIMENTAL sampler layout factorizes one compound across a fenceline network (bayou's Method 325 benzene dashboard rows), periods by samplers, into spatial patterns. Running ESAT on supplied matrices reproduces EPA's published PMF5 Baton Rouge example; the bayou-schema builder failed its AQS rebuild test, so results built from bayou rows print UNVALIDATED. Use to ask which groups of co-varying species make up a monitor's VOC or PM record (for example a refinery-like, evaporative-gasoline, vehicle-exhaust or industrial-solvent factor) as a lead for wind-direction and tracer work. Factors are statistical groupings named by resemblance to known source profiles; a factor is never a named facility, and the output is never violation evidence."
argument-hint: health | prepare --rows F [--rows F ...] [--duration D] [--site S] [--ef 0.15] [--ef-code CODE=F ...] [--by sampler] --out DIR | run --data DIR --factors K|K1-K2 [--weak S,...] [--bad S,...] [--models 20] [--bootstrap N] --out DIR | validate batonrouge|aqs|synthetic
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "annual"
  freshness-watch: "esat on PyPI (pinned 2025.0.1, Python 3.10-3.12, Rust wheels; github.com/quanted/esat: BatchSA, DataHandler.load_dataframe, Bootstrap and esat_eval.simulator APIs); the PMF 5.0 example files pinned at quanted/esat commit 82d25373; EPA PMF 5.0 User Guide EPA/600/R-14/108 section 8.3; AQS PAMS parameter names in bayou reference-data-schema.md and aqs.py datamart; CAMRA (La. R.S. 30:2383.1 et seq.) and its pending challenge"
---

# Source apportionment of speciated monitors (ESAT)

A monitor that measures many species at once (a PAMS auto-GC or canister site measuring 50-odd
VOCs, a speciation site measuring PM2.5 elements and ions) records a mixture. Positive matrix
factorization splits that species × time record into a few factor profiles (which species travel
together, in what proportion) and a contribution time series for each. EPA's PMF 5.0 did this
for twenty years with a closed engine. ESAT is EPA ORD's open replacement: the same loss
function, the same error estimates, in Python and Rust.

The skill adds what ESAT leaves to the user: building the two matrices from bayou's reference
schema with PMF5's published rules, screening species, scanning factor counts, and writing the
result with the limits that go with it. It does not name factors. It lists each factor's leading
species; naming is interpretation, done by comparing with measured source profiles.

## Validation status

Evidence tier (bayou-lab README), after the 2026-12-09 tests:
- `run` on matrices you supply (con.csv and unc.csv, PMF5 layout): **published method**. Test (A)
  reproduced EPA's printed PMF5 results for its Baton Rouge example, 6 of 6, after a gate
  amendment that came before any model ran. This shows ESAT and these settings behave as PMF5
  did on a known case. It does not identify any factor anywhere.
- `prepare` (bayou schema → matrices): **failed** test (A2) as declared. Concentrations matched
  in 51.2% of cells, and 95% was needed. The causes found afterwards are AQS's present
  one-decimal storage of these values and the total variable's uncertainty; see Last result.
  Anything built by `prepare` prints `UNVALIDATED`, until a new test is declared and passes.
- The bootstrap mapping table, the K scan and any factor naming: **exploratory**.
- `prepare --by sampler` (fenceline networks): **exploratory, EXPERIMENTAL**. No pass rule: see
  Sampler layout below.

**Pass rules, declared 2026-12-09 before any ESAT run on any data, and before any value in
the uncertainty file was read.** What had been read: ESAT's source (DataHandler, BatchSA,
Simulator); EPA PMF 5.0 User Guide (EPA/600/R-14/108, 2014) section 8.3 in full, including
Table 7 (S/N), Table 8 (categories), Table 9 (bootstrap mapping), Figure 74 (profiles) and
Figure 78 (TNMOC shares); the concentration file's header, its first two rows and its last row
(307 samples × 41 species, no blanks, no values ≤ 0; several species carry 0.005000003, which
looks like a below-detection substitute). The uncertainty file's header and size only.

**(A) Reproduction of EPA's published PMF5 example on Baton Rouge PAMS data.** Can ESAT, run
with the guide's settings, recover the solution the guide prints?

- **Data.** `Dataset-BatonRouge-con.csv` and `Dataset-BatonRouge-unc.csv`, the PMF 5.0 example
  files, as shipped in ESAT's repository at commit
  `82d25373bf90473b2d4bee10a48aad66bf443a13` (sha256 `367020085b9c…70b5` and `8e907b3eb84f…1d`).
  3-hour VOC canister samples, Baton Rouge PAMS site, June–August 2005 and June–September 2006,
  307 samples, ppbC. Guide §8.3.1: uncertainty 15% of concentration; below detection,
  concentration MDL/2 and uncertainty 5/6 MDL.
- **Input gate (deterministic, before any model run).** ESAT's `DataHandler` S/N for each of the
  41 species must round to the value in Table 7 (2 decimals). ESAT computes PMF5's Equations 5-3
  and 5-4. A miss means the files or the formula differ from the guide's: the run is INCOMPLETE
  and the cause is found before anything else runs.
  - **Amended 2026-12-09, after run 1 stopped at this gate and before any model was run** (see
    Last result). ESAT's S/N matched Table 7 for 19 of 41 species. Every miss was a species with
    values below detection, and TNMOC. ESAT computes the guide's Eq. 5-3 as printed: a value
    below its uncertainty adds 0. Table 7 is reproduced exactly, 41 of 41, by the mean of
    |x − s| / s, which counts a below-uncertainty value by how far it falls short. A
    below-detection cell here has x/s = 0.6 and adds 0.4; TNMOC has x/s = 0.25 everywhere and
    gives 0.75. So the files and uncertainties are PMF5's. PMF5's program, not ESAT, departs
    from the printed equation.
  - The amended gate: all 41 Table 7 values must be reproduced by mean(|x − s| / s), to 2
    decimals. ESAT's Eq. 5-3 values are reported alongside. S/N only screens species, and
    (A) takes its categories from Table 8, so the model run is unaffected.
- **Settings, from the guide.** Categories as Table 8 after the re-run: Strong are
  2,2,4-trimethylpentane, acetylene, benzene, ethylbenzene, n-butane, n-heptane, o-xylene,
  propane, toluene; Weak (uncertainty ×3) are 2-methylheptane, ethylene, isobutane, isopentane,
  n-decane, n-hexane, n-nonane, n-octane, n-pentane, o-ethyltoluene, propylene and TNMOC; the
  other 20 species are Bad (excluded). 21 species in the model, the 21 of Figure 74. 4 factors,
  20 models, LS-NMF, extra modeling uncertainty 0, ESAT's convergence defaults (20,000
  iterations, ΔQ 0.1 over 100 steps), the model with the lowest Q(robust) reported, as PMF5
  does. Seed 25, as the guide's; ESAT's generator is not PMF5's, so the starting points differ
  and are not meant to match.
- **Naming, declared now, from the guide's own text and standard tracers.** Share of a species
  in factor k = 100 × H[k,j] × ΣW[:,k] / Σₖ(H[k,j] × ΣW[:,k]) (PMF5's "% of species").
  - Diesel exhaust: the factor with the largest share of n-decane (guide: "n-decane is
    predominately associated with the diesel factor").
  - Gasoline exhaust: the largest share of o-xylene (guide: "gasoline mobile source species,
    such as toluene and o-xylene"; o-xylene is chosen because acetylene and TNMOC are scored).
  - Evaporative gasoline: the largest share of isopentane (the standard evaporative-gasoline
    marker).
  - Refinery: the remaining factor.
  - If two rules pick the same factor, the naming is not reproduced and (A) fails.
- **Published values to match, all printed as numbers in the guide (6 values).**
  - TNMOC shares, Figure 78 legend: refinery 27.0%, evaporative gasoline 32.7%, gasoline
    exhaust 35.3%, diesel exhaust 5.0%.
  - Acetylene, §8.3.6: "84 and 14 percent of the acetylene was associated with the gasoline
    exhaust and refinery factors".
- **Tolerances, loose, and why.** ESAT's LS-NMF and PMF5's ME-2 are different solvers; the
  guide reports Q varying "by several hundred units" across its own 20 runs and calls the
  solution possibly unstable, and Table 9's bootstrap maps only 80–100% of runs to each base
  factor. A PMF5 point estimate cannot be matched tightly by a different engine.
  - Each TNMOC share within ±7 percentage points, except diesel within ±4 (a 5% share with
    ±7 would admit zero).
  - Acetylene: gasoline-exhaust share within ±10 points of 84; refinery share within ±10 of 14.
- **(A) passes only if the naming is one-to-one and all 6 values are within tolerance.**
- **Reported, not scored:** the bootstrap mapping (100 runs, block size from ESAT) against
  Table 9; Q(true) and Q(robust); each factor's top species.
- **The single diagnostic if (A) fails:** one rerun with 100 models instead of 20, labelled post
  hoc. It tests whether a better minimum changes the answer. The verdict stands.

**(A2) The production path: rebuild the Baton Rouge input from AQS through bayou.** In real use
the matrices come from bayou's schema, not a prepared file. (A2) checks that `prepare` builds
what the guide built. It is meaningful whatever (A) gives.

- **Rows.** `aqs.py datamart` sample data for East Baton Rouge Parish (22-033), 2005-06-01 to
  2005-08-31 and 2006-06-01 to 2006-09-30, for the AQS parameters whose names match the 41
  species. Parameter codes are found by name from AQS's own parameter list; the
  name map is written to the run output. (AirData's `hourly_VOCS` for the two years is
  106.6 MB, over the 50 MB gate; the keyed Data Mart avoids it.)
- **Site and time.** The guide's timestamps are read as `sample_start_local` (local standard
  time). The site is whichever 22-033 site has 3-hour VOC samples at those times. Structure
  checks, any of which makes the run INCOMPLETE rather than a miss: fewer than 290 of the 307
  timestamps found at one site; more than one site doing so; fewer than 35 of the 41 species
  matched by name.
- **Build.** `prepare` with the guide's rule (`--unc fraction --ef 0.15`): above MDL,
  uncertainty 0.15 × concentration; at or below MDL, concentration MDL/2 and uncertainty
  5/6 × MDL; MDL from the row's `mdl`. Only the 307 timestamps are compared.
- **Match.** A cell matches when |prepared − guide| ≤ max(0.01, 1% of the guide's value).
  AQS records are revised after the fact, so a share of cells may differ.
  1. At least 95% of matched-species concentration cells match.
  2. At least 95% of matched-species uncertainty cells match.
- **(A2) passes only if both hold.**

**(A3) A new `prepare` test: rebuild EPA's PMF5 Baltimore example input from AQS.** DRAFT,
written 2026-12-09 for the user's review. No AQS sample row for this site has been read. Any
change before the first run is recorded here; any change after it is post hoc.

- **What had been read.**
  - EPA PMF 5.0 User Guide: Table 2 and the text on the Baltimore example. It names neither the
    site nor AQS, and it says its equation-built uncertainty file does not match the shipped one.
  - Structure of `Dataset-Baltimore_con.txt` and `_unc.txt` (ESAT commit `82d25373…`), as for
    (A): 630 dated rows, 12/14/2000 to 7/5/2007, and 26 data columns.
    - No blanks and no values ≤ 0.
    - In most columns one value repeats in about 43 rows, and those rows have short-decimal
      uncertainties. That looks like median fill for missing samples.
    - Trace elements repeat one value in a large share of rows (arsenic 555, barium 576,
      selenium 525). That looks like one below-detection substitute per species.
    - Decimals per column were counted. Individual values were not listed.
  - AQS monitor metadata only, no sample rows:
    - 24-005-3001 (Essex, Baltimore County), POC 5 (CSN STN, opened 2000-10-01) is the only PM2.5
      speciation monitor in Baltimore City or County covering the file's span.
    - Its OC (88305) and EC (88307) STN TOT monitors close on 2007-07-05, the file's last date.
    - POC 6 is a collocated sampler running 2002-01-01 to 2002-03-03.
- **Rows.** `aqs.py datamart --site 24-005-3001`, 2000-12-14 to 2007-07-05, these codes, POC 5 only:
  - XRF elements: aluminum 88104, arsenic 88103, barium 88107, bromine 88109, calcium 88111,
    chlorine 88115, chromium 88112, copper 88114, iron 88126, lead 88128, manganese 88132,
    nickel 88136, selenium 88154, silicon 88165, titanium 88161, vanadium 88164, zinc 88167.
  - Ions: ammonium 88301, potassium ion 88303, sodium ion 88302, sulfate 88403, total nitrate
    88306.
  - Carbon: elemental carbon 88307 and organic carbon 88305 (STN TOT, unadjusted).
  - Species are mapped by these codes, not by name.
  - PM2.5 (88502 POC 5 and 88101 POC 1) is pulled for reporting only. OM is derived and is not
    compared.
- **Build.** `prepare --duration "24 HOUR" --unc pmf5 --ef 0.15`, on rows restricted to the file's
  630 dates, so that medians are taken over those dates (the validate harness does this filtering;
  `prepare` has no date-list filter). `--poc` gives 5 for every code. The file's `Date` is read as AQS
  `date_local`.
- **Cell classes**, each set from the AQS row:
  - *detected*: the AQS value is above the row's `mdl`;
  - *below detection*: the value is at or below `mdl`;
  - *missing*: no row for that date and code;
  - *unclassified*: no `mdl`.
- **Match.** A cell matches when |prepared − file| ≤ max(0.5 × 10^(−d), 1% of the file's value).
  Here d is the number of decimals in the AQS value as returned (`value_text`, read in plain
  decimal form, so `1e-05` counts as 5), so tolerance
  follows AQS's present storage precision, the cause of (A2)'s failure.
- **(A3) passes only if at least 95% of detected cells across the 24 codes match.**
- **No verdict** (the test cannot discriminate; `prepare` stays UNVALIDATED) if more than 20% of
  detected cells are loosely tested, meaning their tolerance exceeds 10% of the file's value.
- **INCOMPLETE** (structure):
  - fewer than 580 of the 630 dates have any of the 24 codes at POC 5 (about 43 look
    median-filled);
  - fewer than 23 of the 24 codes return rows.
- **Reported, not scored:**
  - match rates for below-detection cells under `prepare`'s per-row MDL/2, the number of
    distinct `mdl` values per species, and the missing-cell matches in the rows `prepare` builds;
  - dates absent from AQS;
  - PM2.5 cells against 88502 and against 88101;
  - uncertainty cells against `prepare`'s Eq. 5-2 and against AQS's reported `uncertainty`.
  - Below-detection cells are not scored, because the file looks like it uses one substitute per
    species and AQS's MDLs may vary by sample. Uncertainty is not scored, because the guide says
    the file's uncertainties are not equation-built, and fitting a rule to them would not be a test.
- **What a pass means:** `prepare` pulls, aligns and maps AQS speciated PM rows as EPA's example
  did. The below-detection, missing and uncertainty rules then rest on PMF5's published
  equations (Eq. 5-1, 5-2), not on this test. `prepare` becomes **published method** for 24-hour
  speciated PM2.5 only. PAMS VOC builds keep the (A2) result.

**(E) End to end: reproduce a published PMF 5.0 apportionment from AQS rows (Fairbanks NCore).**
DRAFT, written 2026-12-09 for the user's review. No AQS sample row for this site has been read.
(A) and (A3) test `run` and `prepare` apart; (E) tests them together, on a case EPA did not
prepare.

- **Source.** Ye & Wang 2020, *Atmosphere* 11:1203, doi 10.3390/atmos11111203, open access.
  - Read in full: Section 2.3, Section 3.4, Tables 3 and 6, Figure 7 (profiles, read at 500 dpi),
    Appendix A Table A1, Appendix B Tables A2–A3, and supplement Figures S2–S3.
  - Site: NCore 02-090-0034, Fairbanks. Speciation every third day.
  - PMF 5.0, 7 factors, base run (Fpeak 0), no extra modeling uncertainty.
- **Rows, from AQS metadata.** `aqs.py datamart --site 02-090-0034`, in two pulls, so that the
  paper's excluded Aug–Dec 2014 is never fetched: 2013-11-01 to 2014-07-31, and 2015-01-01 to
  2019-05-31. POC 5 for every code:
  - XRF elements: aluminum 88104, bromine 88109, calcium 88111, chlorine 88115, chromium 88112,
    copper 88114, iron 88126, magnesium 88140, potassium 88180, silicon 88165, sodium 88184,
    sulfur 88169, zinc 88167.
  - Ions: ammonium 88301, total nitrate 88306.
  - Carbon fractions (IMPROVE TOR; AQS rows begin 2015-11-20): OC1 88324, OC2 88325, OC3 88326,
    OC4 88327, EC1 88329, EC2 88330. EC3 is not pulled; the paper excluded it.
  - PM2.5: 88101 POC 1 (the NCore FRM). The harness keeps it only on dates that have speciation
    rows; `prepare` has no date-list filter. `--poc` gives 88101:1 and 5 for every other code.
  - Species are mapped by these codes. The paper writes K, Na, Cl and S without a charge, and
    NH4+ and NO3− with one. Table 3 fits the elements: Na has MDL 0.057 with 58.8% below
    detection, and S has mean 0.542, about a third of what sulfate would be.
- **PM2.5 is a model variable (a total).**
  - The text lists 21 species without it, but every Figure 7 profile has a PM2.5 column. Table 6
    gives contributions in µg/m³, and Figure S2 fits predicted against observed PM2.5 (y = 0.94x,
    R² 0.998).
  - Which PM2.5 record the paper used, and how it weighted it, are not stated. 88101 POC 1 and
    PMF5's Weak setting are this test's choices.
- **Build.** `prepare --duration "24 HOUR" --unc pmf5 --ef 0.10 --ef-code 88324=0.15
  --ef-code 88325=0.15 --ef-code 88326=0.15 --ef-code 88327=0.15 --ef-code 88329=0.15
  --ef-code 88330=0.15`.
  - This reads the paper's "uncertainty parameters ... 15 ... 10" as Eq. 5-2 error fractions in
    percent. Below detection and missing follow the Polissar rules, as the paper says.
  - MDL comes from each row's `mdl`. The paper's Table 3 prints one MDL per species, so this may
    differ.
  - The 2013–15 samples have no carbon fractions, so they are median-filled with 4× uncertainty.
    That matches Table 3's 34.5% missing for those species.
  - PM2.5 takes Eq. 5-2 like the other species. `prepare --total` (4× concentration) is not used,
    because PMF5's own total-variable setting is Weak.
- **Run.** `run --factors 7 --models 20 --seed 42 --ignore-suggested --weak` with Br, Na, Mg, Cr
  and Al, plus `--total` set to PM2.5 (Weak).
  - Every other species is Strong, as in the paper. LS-NMF, ESAT's convergence defaults, and
    the lowest-Q(robust) model.
- **Naming, declared now from Section 3.4 and checked against the paper's own Figure 7.** "Share"
  is PMF5's % of species, as in (A); Figure 7's dots plot the same quantity. Each factor takes the
  largest share of one tracer. Approximate Figure 7 values are in brackets.
  - Sulfate: sulfur [≈55%; next, gasoline ≈20%].
  - Nitrate: total nitrate [≈76%].
  - Soil: silicon [≈95%].
  - Road salt: chlorine [≈95%].
  - Wood smoke: OC4 [≈75%; next, gasoline ≈11%].
  - Diesel: zinc [≈68%].
  - Gasoline: EC2 [≈79%].
  - Text tracers that Figure 7 does not separate were rejected:
    - potassium: wood smoke ≈26% against sulfate ≈24%;
    - iron, between diesel and gasoline: ≈19% against ≈15%.
  - If two rules pick the same factor, the naming is not reproduced and (E) fails. Gasoline is
    named so that the naming is one-to-one, but it is not scored.
- **Values scored: 5 shares of PM2.5, the factors' % of the 7-factor total (Table 6, "Average").**
  Only the factors that mapped in 100% of the paper's bootstrap runs (Table A3) are scored.
  Gasoline (70%) and road salt (39%) fall below this skill's 80% rule.
  - Sulfate 32.7, wood smoke 19.3 and nitrate 15.7: each within ±7 points.
  - Diesel 9.2: within ±5.
  - Soil 3.8: within ±3.
- **Why the tolerances are loose.**
  - The engine differs: PMF5's ME-2 allows small negative contributions (Table 6's summer diesel
    mean is −0.018 µg/m³), while ESAT's NMF does not.
  - The matrix is a rebuild: per-row MDLs, and AQS revisions since 2020.
  - The PM2.5 treatment is assumed.
- **(E) passes only if the naming is one-to-one and all 5 shares are within tolerance.**
- **INCOMPLETE** (structure):
  - fewer than 21 codes return rows;
  - fewer than 450 speciation dates;
  - the carbon fractions' missing share is outside 34.5% ± 5 points (Table 3).
- **Reported, not scored:**
  - the gasoline and road salt shares, and the seasonal shares;
  - bootstrap mapping, 100 runs, against Table A3;
  - Q(robust)/Q(true) against 0.8892, and species with Q/Qexp > 2 against Table A2;
  - the same run with `prepare --total` (PM2.5 uncertainty 4× concentration).
- **The single diagnostic if (E) fails:** one rerun with 100 models, labelled post hoc. The verdict
  stands.
- **What a pass means:** for 24-hour speciated PM2.5, `prepare` then `run` on AQS rows reproduce
  a published PMF 5.0 apportionment's stable factors. It does not make any factor at any other
  site a named source. A fail leaves end-to-end PM results UNVALIDATED, whatever (A3) gives.

**(S) Solver sanity check on ESAT's own simulator (no tier).** ESAT's `Simulator`, seed 42,
6 factors, 30 features, 300 samples, its defaults otherwise (noise 10–12%, uncertainty 5%,
outliers on). Run through the skill's `run` with 6 factors, 20 models. Pass: ESAT's
`FactorCompare` mapping of the lowest-Q(robust) model has a profile R² of at least 0.80 for
every factor and a mean of at least 0.90. It checks that the wrapper drives ESAT correctly. It
says nothing about real data.

**Incomplete runs.** A network, TLS, install or library error, or a structure check that fails
as defined above, is not a miss. It gets no verdict; the cause is fixed and the run repeated.

**What a result means.**
- (A) passes: `run`'s factorization is **published method** (ESAT reproduces EPA's published
  PMF5 example). It says the engine and settings behave as PMF5 did on a known case, not that
  any factor anywhere is a particular source.
- (A) fails: `run` prints `UNVALIDATED` and its output is not reported as a finding.
- (A2) passes: `prepare`'s matrices from bayou's schema are **published method** (PMF5's
  rules, reproduced). (A2) fails or not run: `prepare` output carries a note that the builder
  is unchecked, and `run` on it prints `UNVALIDATED`.
- Choosing the number of factors and naming factors are interpretation, **exploratory** always.
- Any change to these settings or tolerances after a run is labelled post hoc.

**Last result:**

(A) run 1, 2026-12-09: **INCOMPLETE** at the S/N gate, before any model ran. ESAT's S/N matched
Table 7 for 19 of 41 species. The cause, and the amendment it led to, are under Input gate
above.

(A) run 2, 2026-12-09: **PASS, 6 of 6.** The amended gate passed 41 of 41 (ESAT's Eq. 5-3: 19 of
41). All 20 models converged. Model 12 had the lowest Q(robust): 4,987.6, against 4,987.6–5,063.2
across models; Q(true) 5,011.5. The naming rule was one-to-one.

| Value | Published | ESAT | Tolerance |
|---|---|---|---|
| TNMOC share, refinery | 27.0 | 27.01 | ±7 |
| TNMOC share, evaporative gasoline | 32.7 | 30.97 | ±7 |
| TNMOC share, gasoline exhaust | 35.3 | 35.93 | ±7 |
| TNMOC share, diesel exhaust | 5.0 | 6.09 | ±4 |
| Acetylene share, gasoline exhaust | 84 | 90.54 | ±10 |
| Acetylene share, refinery | 14 | 9.46 | ±10 |

- Leading species by share, consistent with the guide's text and, read by eye, its Figure 74:
  - refinery: isobutane 61%, propane 59%, n-butane 46%;
  - gasoline exhaust: acetylene 91%, ethylbenzene 83%, o-xylene 79%, toluene 77%;
  - evaporative gasoline: n-hexane 64%, isopentane 56%;
  - diesel: o-ethyltoluene 94%, n-decane 92%.
- Reported, not scored: bootstrap, 100 runs, ESAT's block size.
  - ESAT's own mapping table correlates per-species factor totals and thresholds r². That is not
    PMF5's rule. A total variable such as TNMOC dominates every factor's vector in it.
  - The skill therefore also maps by PMF5's documented rule: contributions over the same
    resampled samples, r ≥ 0.6.
  - Under that rule each base factor mapped in 58, 69, 43 and 56 of 100 runs (refinery,
    gasoline exhaust, evaporative gasoline, diesel). Table 9 has 80, 92, 100 and 87 for PMF5.
    ESAT's solution here is less bootstrap-stable than PMF5's; the printed shares still match.
- The declared diagnostic (100 models) was not needed.

(A2), 2026-12-09: **FAIL** (UNVALIDATED). 40 of 41 species matched by name; "Unidentified" has
no AQS parameter. Site 22-033-0009 held all 307 sample times; 22-033-0013 held 98. On 307 × 40
cells, concentration matched in 51.2% (95% needed) and uncertainty in 97.5%.
- Cause, found after the verdict: the Data Mart now returns these 2005–06 values to one decimal
  (the guide's 0.43 is AQS's 0.4; 1.65 is 1.7). Most small values miss a 0.01 tolerance.
  Uncertainty passed only because 15% of a 0.05 rounding error is under 0.01.
- AQS's TNMOC is not the guide's TNMOC (199 against 166.8 ppbC in the first sample). The guide's
  file gives TNMOC an uncertainty of 4× its concentration.
- Post hoc diagnostics, labelled, verdict unchanged:
  1. Within 0.05 + 1%, the half-unit of AQS's present precision: 99.9% of non-TNMOC cells match.
     Every one of the guide's 1,065 below-detection cells rebuilds to 0.005 (MDL/2).
  2. (A)'s settings run on the AQS-built matrices: 3 of the 6 values fell outside tolerance
     (gasoline exhaust 21.1% of TNMOC, diesel 17.9%, acetylene to gasoline exhaust 60.7%).
     With TNMOC's uncertainty set to 4× its concentration, as in the guide's file, all 6 fell
     within (28.5 / 32.1 / 31.0 / 8.4; 90.5 / 9.5). With the guide's own TNMOC column, all 6 fell
     within (27.2 / 30.5 / 35.8 / 6.5; 90.5 / 9.5).
- **Changed after (A2), post hoc:** `prepare --total` now sets the total variable's uncertainty
  to 4× its concentration, as the PMF5 example files do. A total left at an ordinary uncertainty
  steers the factors instead of being explained by them. No test covers this change.
- Any new test of `prepare` needs a case whose rows the run has not already seen.

(S), 2026-12-09: **PASS.** Lowest-Q(robust) model 19; profile R² 0.992, 0.950, 0.966, 0.976,
0.988, 0.968 (mean 0.973); contribution R² 0.77–0.93.

## Script

```bash
S="${CLAUDE_PLUGIN_ROOT}/skills/source-apportionment"
E() { uv run -q --no-project --python 3.12 --with esat==2025.0.1 python -I "$S/esat_sa.py" "$@"; }

E health
# rows from bayou (PAMS VOCs here; daily_SPEC/hourly_SPEC for PM2.5 species), one site, one duration
E prepare --rows voc1.csv --rows voc2.csv --site 22-033-0009 --duration "3 HOURS" \
    --total "Total NMOC (non-methane organic compound)" --out prep/
E run --data prep/ --factors 3-8 --out scan/            # Q/Qexp by factor count; no choice made
E run --data prep/ --factors 5 --bootstrap 100 --out k5/ [--weak A,B] [--bad C] [--total NAME]
# EXPERIMENTAL: one compound across a fenceline network (rows from bayou fenceline.js)
E prepare --rows fence.csv --by sampler --ef 0.2 --site FRS1,FRS2 --out fprep/
E validate batonrouge [--bootstrap 100]   # test (A): two pinned files, 0.3 MB
E validate aqs                            # test (A2): AQS Data Mart, needs AQS_EMAIL/AQS_KEY
E validate synthetic                      # (S)
```

- **Rows.** Get them with `bayou:public-air-monitors`: `aqs.py datamart --param <up to 5 codes>
  --site SS-CCC-NNNN --from --to` (keyed; one call per 5 parameters per year), or
  `aqs.py airdata --file hourly_VOCS|daily_SPEC ...` (the hourly VOC zips run 50–55 MB a year,
  over the 50 MB gate: state the size and ask first). The Data Mart's `list/parametersByClass`
  with `pc=PAMS` lists the VOC codes.
- **prepare** stops, and lists the choices, on:
  - more than one site (one matrix is one receptor);
  - more than one sample duration (a PAMS site can hold 1-hour auto-GC, 3-hour and 24-hour
    canister rows for the same compound);
  - more than one POC for a parameter (`--poc CODE:POC,...`);
  - a parameter in two units;
  - duplicate times;
  - AirData daily means, which have no MDL (`--allow-daily` uses the error fraction alone).
- **Matrix rules (PMF5).**
  - At or below the MDL: the concentration becomes MDL/2 and the uncertainty 5/6 × MDL.
  - Above it, `--unc pmf5` (default) uses √((EF·c)² + (MDL/2)²), Eq. 5-2; `--unc fraction`
    uses EF·c, the Baton Rouge example's rule.
  - EF is set with `--ef`, default 0.15. `--ef-code CODE=F` (repeatable) gives one AQS parameter
    code its own EF, as studies that weight carbon fractions more loosely than elements do.
    No test covers `--ef-code` beyond synthetic rows.
  - A missing value becomes the species median, with uncertainty 4× the median.
  - `--total` sets the total variable Weak, with uncertainty 4× its concentration.
  - Nothing is converted: AQS VOCs stay in ppbC and PM species in µg/m³.
- **species.csv** gives S/N two ways: `sn` is the guide's Eq. 5-3, as ESAT computes it, and
  `sn_pmf5_program` is mean |x−s|/s, which reproduces PMF5's Table 7. Categories are suggested
  from `sn` (Bad below 0.5, Weak below 1, the guide's screen), plus Bad when over half the
  samples are missing. They are suggestions: the guide sets categories from residuals and
  knowledge of the data, and `run --strong/--weak/--bad` overrides them.
- **run** uses ESAT's batch LS-NMF: 20 models by default, the lowest Q(robust) kept, convergence
  ΔQ 0.1 over 100 steps, at most 20,000 iterations. A range (`3-8`) writes `kscan.csv` only.
  A single K writes:
  - `profiles.csv`, `species_share_pct.csv` (PMF5's "% of species");
  - `contributions.csv`, with the sample times;
  - `species_fit.csv` (R², share of scaled residuals beyond ±3);
  - `bootstrap_mapping.csv` (PMF5's rule) and `bootstrap_mapping_esat.csv`;
  - `report.md` and `result.json`.
- **Runtime.** On a laptop, the 307 × 21 example takes about 20 s for 20 models plus 100
  bootstraps. 2,488 × 40 takes about 45 s for 20 models plus 20 bootstraps.
- **Python.** esat 2025.0.1's `model/sa.py` imports `idlelib.textview`, which needs Tk. The
  script stands in an empty module when Tk is missing (Homebrew's Python has none).
- **Exit codes:** 1 test failed, 2 usage, 3 no data, 4 gate refused, 5 source down or INCOMPLETE.

## Sampler layout (EXPERIMENTAL)

Refinery fenceline rows from `bayou:epa-webfire-reports` `fenceline.js` hold one compound
(benzene) at 20-odd samplers per two-week period. There is no species × time matrix, so the
standard method does not apply. `prepare --by sampler` turns it around: rows are periods, columns
are samplers. Factors are then groups of samplers whose readings rise and fall together. A group
on one side of the fenceline, set against wind for the same periods, points a direction to look.

- **Tier: exploratory, printed EXPERIMENTAL on every output.** No pass rule is declared. Nothing
  published applies NMF to a Method 325 network (the research report found no public code for
  source attribution on Method 325 files), so there is no result to reproduce. A future test
  would need, say, a network with a documented release on known dates and a pass rule written
  before its rows are read.
- **Uncertainty is an assumption.** Method 325 results carry no per-sample uncertainty, so
  `--ef` is required. Run it at two values (e.g. 0.15 and 0.30) and report whether the factors
  survive. Below-detection values use the reported detection limit as MDL.
- **What `prepare` does with dashboard rows:**
  - It needs one compound. The facility's several FRS IDs are named together with
    `--site ID,ID`, since the dashboard lists one facility under more than one.
  - Periods outside 10–21 days are left out and listed (`--min-days/--max-days`); the
    dashboard also holds 9-day and 76-day periods.
  - Samplers without coordinates are left out unless `--keep-uncoordinated`. They are usually
    field duplicates, which would form a factor of their own. `--exclude` drops named samplers.
  - Resubmitted sampler-period rows with one value are kept once, from the highest report ID,
    as `fenceline.js` keeps rows. Differing values stop the run.
  - Values the facility flagged as outliers are kept as reported and counted.
  - Nothing here recomputes Δc. Δc is the facility's own number (bayou schema cautions).
- species.csv carries each sampler's coordinates, for mapping a factor's leading samplers.
- **Smoke run, 2026-12-09 (no tier).** One Louisiana terminal's dashboard rows, 2021–2026,
  `--ef 0.2`: 122 periods × 24 samplers. Q/Qexp fell from 1.62 at 2 factors to 1.01 at 5. At 3
  factors the leading samplers formed neighbouring runs of the fenceline, but each factor mapped
  in only 38–52% of 50 bootstrap runs. On that data the patterns are not stable enough to read.
  Details stay in the user's project files.
- Denka's posted Method 325 file (EPA Region 6 page, xlsx, 2022–2025) holds chloroprene and
  1,3-butadiene and is not in the dashboard. It would need its own reader into bayou's schema
  first.

## Presenting a result

- Lead with what the receptor is: site, sample duration, dates, number of samples and species,
  units, and how uncertainty was set. If the report carries the `UNVALIDATED` line, say so first.
- Give Q(robust)/Qexp and the spread of Q across models. A ratio well above 1 means the
  uncertainties understate the data's noise or there are more sources than factors.
- Describe each factor by its leading species and its share of the total. Name a factor only by
  resemblance to a measured profile (EPA SPECIATE, Fujita 2001 for VOC sources), and say it is a
  resemblance: "a factor rich in ethane, propane and isobutane, like a refinery or
  natural-gas-processing profile".
- Give the bootstrap mapping. A factor mapped in fewer than 80% of runs is too unstable to
  interpret.
- Copy the limits below.

## Limits to carry into every output

- **A factor is not a facility.** It is a group of species that rise and fall together at one
  receptor. Several plants with similar emissions merge into one factor; one plant can split
  across two. Tying a factor to a place takes wind direction against its contribution time
  series and a unique tracer. Neither is done here. For the wind side, `bayou-lab:monitor-wind`
  gives each sample its wind sector (`sectors`) and computes CPF over a factor's contributions
  (`cpf --series`). Both are experimental and untested, so read their output as a lead.
- **Not violation evidence.** Inputs are reference and regulatory data, so CAMRA's limits on
  non-reference sensors do not bite. Under La. R.S. 30:2383.10, though, monitoring data cannot
  by itself show that a stationary source is in violation, and a statistical factor shows less
  than that. It is a lead for further work.
- **Rotational ambiguity.** NMF solutions are not unique. Different starts, factor counts and
  category choices move mass between factors. Report K, the categories and the Q spread with
  every result.
- **The sampler layout is an experiment.** Its factors are spatial patterns of one compound, not
  source profiles. Two samplers can co-vary because they share a source, a wind regime or a lab
  batch.
- **Low-cost sensor streams do not belong here.** Their uncertainty matrices would be invented.
