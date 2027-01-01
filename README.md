# bayou-lab

Environmental-justice data science for Louisiana and the Gulf South. A companion to the
[bayou](https://github.com/Lythimus/bayou-blockade-skills) Claude Code plugin.

bayou retrieves what agencies and companies publish (permits, inventories, enforcement records) and
turns it into comments. bayou-lab computes things nobody has published: spectra and bearing
inference from archived infrasound, flood-model runs of a fill scenario nobody modeled,
satellite-versus-reported NOx, CO₂ and ammonia comparisons for large plants and complexes, source apportionment of speciated
monitor records, monitor records set against the wind (roses, CPF, polar surfaces), tests of whether self-reported lead
results pile up at an action level, rankings of permitted dischargers by inspection risk, and, on the
roadmap, satellite-derived
NO₂ surfaces, flaring and subsidence time series. Every output
states how much weight it can bear.

**Outputs are leads and inference, not violation evidence.** Louisiana's Community Air Monitoring
Reliability Act (CAMRA, La. R.S. 30:2383.1 et seq.) limits how non-reference monitoring data may be
used. A satellite-versus-reported gap is a question to put to the agency, not a finding. A
flood-model scenario is a screening estimate, not a drainage study.

## Requirements

- Claude Code, with the **bayou plugin installed**. Several skills read bayou's emission and
  weather skills for the "reported" side of a comparison.
- [`uv`](https://docs.astral.sh/uv/). Scientific dependencies (obspy, numpy, scipy, and later
  xarray, earthaccess) are pinned per call with `uv run --with` and never installed globally.
- Compute: a laptop for everything shipped so far, except `satellite-sharpen`'s optional larger model,
  which needs a CUDA machine. Planned skills stay within one GPU for hours.
- `satellite-nox` only: free personal accounts at the ECMWF Climate Data Store (ERA5) and the
  Copernicus Data Space Ecosystem (TROPOMI model profiles); a CAMPD API key is recommended.
- Keys and accounts are stored the way bayou stores them: in the OS keyring or in
  `~/.claude/bayou-credentials.md`. bayou's `bayou-credentials.example.md` lists each name and how
  to set it up.
- `hecras-fill-scenario` only: Windows (or a Windows VM), an installed HEC-RAS with its terms
  accepted by you, and your own HEC-RAS 2D project files. The skill holds a method, not a model.

## Install

```
/plugin marketplace add <this repo>
/plugin install bayou-lab@bayou-lab
```

For local development next to a bayou checkout, list `./bayou-lab` in your local marketplace and
install `bayou-lab@<marketplace>`.

## Evidence tiers

Each SKILL.md opens with a **Validation status** section that gives each subcommand one of these:

| Tier | Meaning |
|---|---|
| `regulatory` | An EPA or state reference method or approved alternative. |
| `published method` | A peer-reviewed or standard method, reproduced here, that passes its own test. |
| `exploratory` | Runs and is documented, but has no passing ground-truth test yet. Report as inference. |
| `failed` | Failed its pre-declared test. Prints `UNVALIDATED`; nothing it gives is reported as a finding. |

Pass rules are written before a test runs, and changes made after seeing a result are labeled post
hoc. `lf-source-locate` publishes two failed validations in full, `satellite-nox` two more, `satellite-co2` two,
`satellite-flaring` one, `monitor-normalise` one (of a version since replaced), `satellite-sharpen` one that both its models failed, and `river-sulfate` two. That is the standard here.

## Skills

| Skill | What it does |
|---|---|
| `lf-acoustic-baselines` | Archived infrasound (BDF) and seismic spectra near a point from EarthScope: station epochs and instrument changes, MUSTANG and miniSEED PSDs, season-matched before/after peak comparison, infrasound↔seismic coherence, ComCat events |
| `lf-source-locate` | Bearing inference for a low-frequency tonal at one infrasound site: wind-conditioned bearing posterior and arc with permutation test, ERIC release points (via bayou) ranked against it, hourly features CSV seam; 2011–12 TA arrival-time locator for impulsive events (cross-spectral `bearing` and `tdoa` failed validation, diagnostic only) |
| `satellite-nox` | NOx emission estimates for a large, isolated plant from TROPOMI NO₂ plumes (Empa ddeq, cross-sectional flux with the Kuhlmann et al. 2026 settings), read pixel-window by pixel-window from AWS Open Data, compared with CAMPD hourly CEMS summed within 30 km (and LDEQ ERIC as context), with neighbour, size-floor and sampling flags (needs free ECMWF CDS and Copernicus Data Space accounts; reproduces the published estimates; failed its comparison with stack monitors, so it prints `UNVALIDATED`) |
| `satellite-co2` | Whether Carbon Mapper's published CO₂ plume rates (AVIRIS, GAO, EMIT, Tanager) fit what plants report: tested against CAMPD hourly stack CO₂ at US power plants, then set beside GHGRP annual totals for refineries and chemical plants (failed its test: median ratio 0.75 nationally and 0.53 in Louisiana, aircraft near half and satellites 0.86, so it prints `UNVALIDATED`; data fetched live under Carbon Mapper's non-commercial, share-alike terms) |
| `satellite-ammonia` | Multi-year ammonia emission of the plume centred on a point, from IASI satellite maps (ESA CCI via CEDA, no account), set beside the reported tons; plus whether a place is a published satellite ethylene source, detection only (exploratory: passed a test against published satellite estimates, not ground truth, at 47 unseen industrial sites: median ratio 1.11, rank correlation 0.65, 77% within a factor of 2; weaker against a second instrument, 0.50 and 65%, and never checked against a stack; the assumed 2.5-hour lifetime sets the answer) |
| `sensor-collocation` | Collocation audit of low-cost sensors (PurpleAir and similar) against an FRM/FEM monitor with EPA sensortoolkit 1.1.0: EPA's performance-target metrics at 1 and 24 hours, scored against EPA's non-regulatory targets, with a humidity split and the CAMRA uncertainty block for public release (reproduces all 48 values of EPA's published case study) |
| `source-apportionment` | Receptor-model source apportionment of public speciated monitors (PAMS VOCs, speciated PM2.5) with EPA ESAT, the open successor to PMF 5.0: PMF5's uncertainty, below-detection and missing-value rules applied to bayou's reference-schema rows, Q/Qexp by factor count, factor profiles and contributions, bootstrap mapping by PMF5's rule; an experimental sampler-by-period layout for one-compound fenceline networks (Method 325 benzene); factors are named only by resemblance and never as a facility (reproduces EPA's published PMF5 Baton Rouge example; the bayou-row builder failed its AQS rebuild test, so results from bayou rows print `UNVALIDATED`) |
| `monitor-wind` | A monitor's hourly record against the wind, with openair's statistics ported to Python: wind, pollution and percentile roses, polar frequency, CPF by 30° sector with a circular-shift permutation test, the smoothed polar surface and CBPF, and each candidate source's bearing relative to the peak sector; wind from the site's AQS record or the nearest ASOS station (IEM), joined on UTC hours, with a distance gate; experimental per-sample wind sectors and CPF over sample series for `source-apportionment` (roses and polar frequency reproduce openair 3.2.0 under openair's own calm, boundary and denominator rules, which the defaults do not use, and the polar surface reproduces openair's, test A; CPF's Louisiana SO₂ ground-truth test B: INCOMPLETE, too few source-oriented monitors with usable wind, so CPF and the roses are exploratory) |
| `monitor-normalise` | Whether a monitor's NO₂ changed after a dated event by more than monitors usually drift: a 12-months-after to 12-months-before ratio from a regression on season and time of day, less the median change at 3 or more monitors 20–300 km away, with a 90% interval taken from placebo dates and an optional 60° wind sector (exploratory: on 177 held-out US monitors the interval held "no change" at 95% and flagged a simulated 30% cut at 97%, and for one wind sector 93% and 98% of 124; only changes of about 20% or more can be seen; SO₂, NO₂ under 5 ppb and remote monitors were not tested, and the first two print `UNVALIDATED`; it replaced a random-forest version that failed its test); also breakpoints in a weather-normalised series after Grange & Carslaw 2019 (exploratory; needs R) |
| `complaint-trace` | Traces an air complaint back to candidate sources: the wind cone behind it (apex at the complainant's place and hour, half-width 30°, 2-hour travel distance) and the ERIC release points inside it, plus a HYSPLIT backward ensemble (NAM12) where the cone cannot answer because the wind is calm, shifting or too far away; also builds the LDEQ EDMS complaint test set. Both validation tests closed INCOMPLETE (frozen sheet held 7 qualifying complaints of the 30 asked for; the cone scored 5 and the HYSPLIT ensemble 2), so `cone` and `hysplit` are exploratory and outputs are leads, not violation evidence |
| `satellite-flaring` | Daytime gas-flare detection at a facility from Sentinel-2 L1C with the DAFI v2 rule (NHI_SWNIR and the extreme-pixel test on top-of-atmosphere radiance), occurrence frequency over years of overpasses and 25 m site grouping, read as small windows through Copernicus Data Space's Sentinel Hub (free account); lists DAFI's published catalogue sites near a point and lines detections up against reported flaring events from bayou (MSI only; failed its first recall test against DAFI's catalogue, then passed a second, truncation-aware test, but that rule was written after the failure, so it counts as exploratory rather than tested; so is the comparison with reported events) |
| `satellite-sharpen` | Before and after panels of a place from Sentinel-2, the real 10 m pixels beside a 2.5 m version drawn by the SEN2SR neural network, with "SHARPENED: model output, not a photograph" in every sharpened picture (exploratory: detail seen only in the sharpened picture may be invented, so it is a reason to check an aerial photo and never a finding; the list of new narrow lines, `narrow`, failed its pre-declared test with both models, where neither found more real lines than plain interpolation, so it prints `UNVALIDATED` and writes nothing) |
| `surface-no2` | Daily-maximum surface NO₂ on a 0.01° grid for the Texas–Louisiana Gulf South, rebuilding Murray et al. (ACS ES&T Air 2026) from the article: TEMPO V04 hourly columns made into daily and neighbourhood statistics, gridMET, GEOS-CF, AlphaEarth embeddings and land, road and population layers, fit to AQS daily maxima with LightGBM under location-grouped CV; adds a no-satellite baseline, cloud screening, near-road monitors held out, and 90% intervals checked on held-out monitors (pass rule passed 2026-12-10: CV RMSE 6.76 ppb paper configuration, 5.99 shipped against 6.22 without TEMPO; retrained on GEOS-CF v2 and passed again 2026-12-25: 6.74, 5.96 and 6.18; near-road and intervals not validated); `predict` writes a daily grid for a parish or box after a feature-parity check at a training monitor |
| `no2-exposure` | Who lives where modeled NO₂ is highest, from a `surface-no2` grid: population-weighted NO₂ per 2020 Census block group and tract with ACS race, ethnicity, poverty and age and CDC SVI, each group's mean, each block group's worst days; rings 0–1 and 1–3 miles around facilities over 100 tons/yr NOx against the rest of the parish; monitor-siting ranks by POD and QR pivoting with the daily field exported for mrDMDcc (inherits the grid's tier; siting pass rule declared 2026-12-10, not yet run) |
| `threshold-forensics` | Whether self-reported results sit exactly at an action threshold more often than rounding explains (Andarge et al., AER: Insights 2025): 90th-percentile lead in drinking water at 0.005 and 0.015 mg/L from EPA's bulk file, by system size and period, a state's rounding at the threshold against its own rounding elsewhere, and the same test on any CSV (reproduces the paper's national results at 0.005 mg/L and passed its simulation test, after a post hoc correction to the sample; other years, 0.015 mg/L, states and other data are exploratory; a cluster is a question about lab and reporting practice, never a claim about a named system) |
| `violation-risk` | Which permitted dischargers are likely to fail a Clean Water Act inspection (after Hino, Benami & Brooks 2018): a score with an interval for every permit in force in a state from EPA's bulk discharge-permit file, the high-scored ones with no recorded inspection, an audit of whether inspections tracked risk or who lives nearby, and a whether-versus-how-many comparison after Benami et al. 2021 (reproduces the published gain, 7.6 and 2.1 times; on Louisiana inspections of 2021–2024 AUC 0.79 and the top tenth failed 3.5 times as often, after an amendment that removed hindsight from the first run; the audit and other states are exploratory; a score is a question for the agency, never a violation) |
| `river-sulfate` | Whether sulfate in a Louisiana river rose or fell between two water years once flow and season are removed, with USGS's WRTDS method (EGRET, through R) and a 90% interval from 100 block-bootstrap refits; plus sulfate per sample beyond what sea salt explains, from chloride (both failed: it reproduces USGS's published trends at 34 of 34 sites, but against known simulated trends the median error was 5.95 points where 5 was allowed, though 38 of 42 intervals held the truth, and the sea-salt interval covered 71% of salty samples where 80% was needed, so both print `UNVALIDATED`; LDEQ and USGS trends agreed at both Mississippi River pairs; needs R) |
| `hecras-fill-scenario` | Whether raising a parcel (fill, a building pad, a development) pushes floodwater onto its neighbors: builds matched control and fill copies of an existing HEC-RAS 2D model, runs both headlessly, refuses to report unless both runs and the fill pass quality gates, and compares peak water level cell by cell by distance and direction (Windows and HEC-RAS required; exploratory) |

## Boundary with bayou

A skill lives here if it turns raw sensor, satellite or monitor data into a derived estimate with
its own uncertainty, or needs a scientific stack, a GPU or hardware. Retrieval, regulator-published
methods (bayou's AERMOD household tier, EPA per-ton health damages), citation and comment drafting
stay in bayou.

## Conventions

- Freshness metadata follows bayou's schema (bayou README → Conventions → Freshness). Lint with
  `python3 -I ../bayou/skills/freshness-audit/freshness.py --root . --lint`.
- Never commit credentials, model weights, training sets or downloaded rasters.
- Skills draft and analyze. They never file, send or purchase anything.

## License

Apache-2.0. See `LICENSE`.
