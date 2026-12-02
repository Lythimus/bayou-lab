# bayou-lab

Environmental-justice data science for Louisiana and the Gulf South. A companion to the
[bayou](https://github.com/Lythimus/bayou-blockade-skills) Claude Code plugin.

bayou retrieves what agencies and companies publish (permits, inventories, enforcement records) and
turns it into comments. bayou-lab computes things nobody has published: spectra and bearing
inference from archived infrasound, flood-model runs of a fill scenario nobody modeled,
satellite-versus-reported NOx comparisons for large plants, and, on the roadmap, satellite-derived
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
- Compute: a laptop for everything shipped so far. Planned skills stay within one GPU for hours.
- `satellite-nox` only: free personal accounts at the ECMWF Climate Data Store (ERA5) and the
  Copernicus Data Space Ecosystem (TROPOMI model profiles); a CAMPD API key is recommended.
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
hoc. `lf-source-locate` publishes two failed validations in full. That is the standard here.

## Skills

| Skill | What it does |
|---|---|
| `lf-acoustic-baselines` | Archived infrasound (BDF) and seismic spectra near a point from EarthScope: station epochs and instrument changes, MUSTANG and miniSEED PSDs, season-matched before/after peak comparison, infrasound↔seismic coherence, ComCat events |
| `lf-source-locate` | Bearing inference for a low-frequency tonal at one infrasound site: wind-conditioned bearing posterior and arc with permutation test, ERIC release points (via bayou) ranked against it, hourly features CSV seam; 2011–12 TA arrival-time locator for impulsive events (cross-spectral `bearing` and `tdoa` failed validation, diagnostic only) |
| `satellite-nox` | NOx emission estimates for a large, isolated plant from TROPOMI NO₂ plumes (Empa ddeq, cross-sectional flux with the Kuhlmann et al. 2026 settings), read pixel-window by pixel-window from AWS Open Data, compared with CAMPD hourly CEMS summed within 30 km (and LDEQ ERIC as context), with neighbour, size-floor and sampling flags (needs free ECMWF CDS and Copernicus Data Space accounts; exploratory until its reproduction test passes) |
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
