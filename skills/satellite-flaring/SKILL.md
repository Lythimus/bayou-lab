---
name: satellite-flaring
description: "Daytime gas-flare detection at a facility from Sentinel-2 MSI Level-1C, with the DAFI v2 method (Faruolo et al., ERL 2024): the Normalized Hotspot Index NHI_SWNIR and the extreme-pixel test on each scene's top-of-atmosphere radiance, then the occurrence frequency (hot scenes over all scenes) per 20 m pixel, sites grouped within 25 m and given DAFI's persistence class. Reads only a small window around the point through Copernicus Data Space's Sentinel Hub (free account), so years of scenes cost a few processing units. Also lists DAFI's own published catalogue sites near a point, and lines up per-scene detections against reported flaring events the user supplies (LDEQ incident reports, NRC reports, EPA WebFIRE, from bayou). Use to ask whether and how often a plant's flares were visibly burning on daytime overpasses, and which detection days have no reported event. The detector failed its first reproduction test against DAFI's catalogue (2026-12-10, recall 18 of 23 sites) and passed a second, truncation-aware one written after that failure (recall 30 of 30), so results print as exploratory: leads, not findings. Output is a lead, never a flared volume or violation evidence; a non-detection does not mean no flaring (5-day revisit, daytime only, enclosed and low-temperature flares are invisible)."
argument-hint: health | catalog --lat L --lon L [--radius-km 5] | scan --lat L --lon L --start D --end D [--radius-m 300] [--out DIR] | compare <scan-dir> --reported events.csv [--window-days 1] | validate reproduce [--dry-run]
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "semiannual"
  freshness-watch: "CDSE Sentinel Hub (sh.dataspace.copernicus.eu process and catalog APIs, sentinel-2-l1c harmonizeValues, CLP band, Copernicus General quotas 10,000 PU and 10,000 requests a month); Sentinel-2 L1C processing baselines and solar irradiance per satellite (S2A/S2B/S2C MTD_MSIL1C); the DAFI catalogue files (public Google Drive folders linked from the GF Explorer app at ee-mariapiafaruolo.projects.earthengine.app/view/gf-click-info; GF_2023 pinned by SHA-256 below); DAFI publications after Faruolo et al. 2024; EOG VIIRS Nightfire licensing (payneinstitute.mines.edu/viirs-nightfire-licensing); new versions of the EOG upstream flaring-volume release (Zenodo concept DOI 10.5281/zenodo.23091821)"
---

# Daytime flaring from Sentinel-2 (DAFI v2, MSI)

A flare burning at 1,500–2,000 K is bright enough at 1.6 µm (Sentinel-2 band 11) to outshine
reflected sunlight, while it adds almost nothing at 0.86 µm (band 8A). DAFI v2 flags a pixel as
hot on one scene when the normalized difference of those two radiances is positive, or when band
11 is near saturation and band 5 is not (a flare, not a bright cloud). Counting how often a pixel
is hot over years of scenes, cloudy ones included, separates a fixed flare stack from a one-off
fire. This skill runs that method on a small window around a facility.

It does not use Google Earth Engine (the authors' platform), whose free tier is non-commercial.
Pixels come from Copernicus Data Space's Sentinel Hub, which serves harmonized Level-1C
reflectance; the script turns it back into radiance.

## Validation status

Evidence tier (bayou-lab README):
- `scan`: **exploratory**. It failed test (A) on 2026-12-10 (recall 18 of 23, 20 needed), and
  the misses looked like a coordinate convention in the reference file, but that reading came
  after the result. Test (A2), declared after (A) failed, with a truncation-aware search area and
  30 new sites worldwide, passed on 2026-12-10 (recall 30 of 30, controls 0 of 20). Because (A2)'s
  rule was written after a failure, the pass earns exploratory and not published method. It prints
  the exploratory tier line; detections are leads, not findings. Had (A) passed, `scan` would be
  **published method** (DAFI v2, Faruolo et al., ERL 19:114053, 2024, doi
  10.1088/1748-9326/ad82fb), for the MSI half of the method only. Only a new test written before
  it is run, at sites not yet read, could raise it to that tier.
- `compare`: **exploratory** whatever (A) gives. There is no public record of daily flaring to
  test it against.
- `catalog`: retrieval of DAFI's published sites; no tier of its own.

**Pass rule, declared 2026-12-10 before any test site was read.**

**(A) Reproduction of DAFI v2's MSI occurrence frequency.** Does the pipeline find DAFI's
catalogue sites, with DAFI's occurrence frequencies, and not flag places DAFI left out?

- Reference: DAFI's 2013–2023 catalogue, file `GF_2023` (shapefile; 2,249 sites; every site has
  max(OF_OLI, OF_MSI) ≥ 5%, not the 10% the paper states). Fetched 2026-12-10 from the authors'
  public Drive folder. SHA-256: `.dbf 138958a5d23811c757802c56c22035a2909c53547387e0016c36ddac0426a13b`,
  `.shp 00d5743adbef69dc50dbec11f7b5a97c8ec8c5ddf8b9f616d951ac47f5d695f8`. A file with other
  hashes is not the reference, and the test stops.
- Sites: every `GF_2023` record with a non-null `OF_MSI_%` between 26° and 33.5° N and 104.5°
  and 88° W (the US Gulf states with the Permian Basin; 24 records), less any within 500 m of
  (30.053, −90.669). That one site's scenes were read while building the skill, so 23 remain.
- Controls: 20 points drawn uniformly in the same box with `numpy.random.default_rng(20261210)`,
  rejecting any point within 3 km of a `GF_2023` or `GF_2025` site or of the excluded site, in
  draw order until 20 are kept. They test that the detector does not flag ordinary ground, water
  or towns; they do not test industrial plants without flares (see the limits below).
- Scenes: Sentinel-2 L1C, 2015-06-23 to 2023-12-31, every acquisition with data at the pixel,
  cloudy ones included (DAFI's denominator is all images).
- Site OF: the highest pixel OF within 100 m of the catalogue point. The catalogue rounds
  coordinates to 0.001°, up to about 75 m from the true pixel.
- (A) passes only if all three hold:
  1. Recall: site OF ≥ 5% at 20 or more of the 23 sites.
  2. Agreement: the median of (skill OF ÷ DAFI `OF_MSI_%`) over the 23 sites lies in
     [0.75, 1.33], and the Spearman rank correlation between the two is at least 0.5.
  3. Controls: at most 1 of the 20 controls has OF ≥ 5%.

**Known deviations from DAFI, declared before the run:**
- MSI only. DAFI v2 also runs Landsat 8/9 OLI; Sentinel Hub serves Landsat L1 only as
  reflectance, and the conversion back to radiance needs per-scene MTL constants. Not built.
- One sample per acquisition (Sentinel Hub `ORBIT` mosaicking). On GEE each MGRS tile is a
  separate image, so a pixel in a tile overlap is counted twice there; the ratio should barely
  change.
- Harmonized L1C (`harmonizeValues`, removing the +1000 offset ESA added in baseline 04.00 from
  25 Jan 2022), and Sentinel Hub's current products, which for 2015–2021 and part of later years
  are ESA's reprocessed Collection-1 (baseline 05.xx). DAFI read what GEE held when it ran.
- Radiance from reflectance: L = ρ · E_sun · U · cos(SZA) / π, with E_sun per satellite from
  the product metadata (S2A, S2B, S2C), U from the date, and SZA from the scene's sun angle grid.
- The rule follows DAFI v2's flowchart (ERL 2024, Fig. 1): hot if NHI_SWNIR > 0, or if
  L(B11) ≥ 70 and L(B05) < 70 W m⁻² sr⁻¹ µm⁻¹. The 2022 DAFI paper mentions "an initial test on
  SWIR2 radiance", and Genzano et al. (2020) add a misregistration filter on band 5 and an
  ND12-8A index for MSI. The v2 flowchart and its band table (NIR and SWIR1 only) show neither,
  so neither is applied.
- No 25 m site clustering in the test: the test compares pixel OF at the catalogue point. `scan`
  groups pixels as DAFI does.

**Incomplete runs (declared 2026-12-10, before the test ran).** A site whose scenes hit a network,
authentication, quota or service error is not a miss. A run with any such site is INCOMPLETE and
gets no verdict; the cause is fixed and the run repeated. Cached responses make a rerun read the
same scenes.

**What a result means.**
- If (A) passes, `scan` prints `published method (DAFI v2, MSI)`; detections at a Louisiana
  plant are leads with that tier.
- If (A) fails, `scan` prints `UNVALIDATED` and nothing it gives is reported as a finding,
  unless a later declared test changes the tier (see (A2) below).
- Any change to these thresholds, sites or controls after a run is labelled post hoc.

**Limits the test does not cover.** DAFI states a 1% commission error, mostly at other hot
industrial plants (steel, coke, glass), estimated by inspecting very-high-resolution imagery. The
random controls will rarely land on one, so a pass says little about false flags at non-flare
industrial heat sources. Read every `scan` site against imagery before calling it a flare.

**Budget for the test:** up to 3,000 processing units and 1,500 requests of the account's 10,000
of each a month (Copernicus General quota, reset on the 1st). Build probes before the test used
about 3 PU and 6 requests.

**(A) result: FAIL, 2026-12-10** (first complete run, no errors; 858 PU and 774 requests,
ledger in `~/.cache/bayou-lab/satellite-flaring/test-A-ledger.json`).

| Criterion | Result |
|---|---|
| 1. Site OF ≥ 5% at 20 or more of 23 sites | 18 of 23 (missed) |
| 2. Median skill ÷ DAFI OF in [0.75, 1.33]; Spearman ≥ 0.5 | 0.985; 0.831 (met) |
| 3. At most 1 of 20 controls with OF ≥ 5% | 0 of 20; the highest was 0.1% (met) |

The five misses (skill OF within 100 m, then DAFI's `OF_MSI_%`): 30.151 −93.720 (4.3, 20.2);
26.890 −101.459 (2.3, 9.9); 29.835 −93.962 (1.0, 15.4); 30.944 −88.009 (0.6, 10.3); 29.740
−95.124 (4.7, 14.5). Each point had 482–1,059 acquisitions.

Run history: a first, serial run was stopped after 6 requests because each took about 40 s; it
was restarted with six points at a time. The requests and the cached replies are the same, so
this changed nothing a verdict depends on.

**Post hoc diagnostics (2026-12-10, after the result; none changes the verdict).** Read from the
cached replies only, with no new requests.
- *Every miss has a pixel with DAFI's OF just outside the 100 m radius.* The highest pixel OF
  in the 300 m window, and its distance from the catalogue point: 19.3% at 125 m; 10.6% at 132 m;
  30.5% at 134 m (this is the neighbouring catalogue site 29.834 −93.963, which DAFI lists
  separately at 30.0%); 10.4% at 118 m; 16.2% at 112 m. The pass/fail of 33.439 −88.570 (5.4%
  within 100 m against DAFI's 22.6%) turns the same way: 22.6% at 135 m.
- *The offset has a direction.* At all 23 sites, the pixel whose OF is closest to DAFI's lies
  north-west of the catalogue point: 6 m south to 132 m north, and 92 m west to 14 m east. If
  the catalogue truncated coordinates to 0.001° rather than rounding them, a flare would sit 0 to
  111 m north and 0 to 96 m west of its listed point at these latitudes, plus up to one pixel.
  Rounding would scatter the offsets around zero. The rule's 100 m radius assumed rounding.
- *Where the site was found, the frequencies match.* Over the 18 found sites the skill's OF is
  within 2.2 percentage points of DAFI's at 15 and within 4 at 17. The 18th is 33.439 −88.570,
  counted as found at 5.4% against 22.6%, which is the radius effect above. This supports the radiance conversion and the
  single-scene rule, but it does not make up for the recall criterion.
- *What it would take.* A new test, with a truncation-aware search area and sites the skill has
  not read, written down before any of their scenes are read. Rerunning this test with a wider
  radius would be loosening a rule after seeing the result, and is not done.

**(A2) Reproduction with a truncation-aware search area. Declared 2026-12-10, after (A)'s
result, at the user's request, before any (A2) site or control was drawn or read.** (A) stays a
FAIL whatever (A2) gives, and none of (A)'s 23 sites or the excluded build site is reused.
- Reference: the same `GF_2023` files, checked against the same SHA-256 values.
- Sites: 30 records drawn with `numpy.random.default_rng(20261211).choice(n, 30, replace=False)`
  from the `GF_2023` records, in file order, that have a non-null `OF_MSI_%` and lie outside (A)'s
  box (26–33.5° N, 104.5–88° W). Worldwide, so it includes high-latitude, desert, offshore and
  tropical sites.
- Controls: industrial surroundings this time, not random ground. For the drawn sites in draw
  order, a point 1.5 km from the site on a bearing drawn from the same generator,
  `uniform(0, 360)`; a bearing is redrawn (at most 50 times) while the point lies within 1 km of
  any `GF_2023` or `GF_2025` site, and a site with no acceptable bearing is skipped. Stop at 20.
  Because DAFI's own detector at the same 5% threshold would list any pixel of 5% or more, a
  control flagged here disagrees with DAFI, whether the skill is wrong there or DAFI missed it.
- Scenes: as in (A), 2015-06-23 to 2023-12-31, a 300 m window.
- Site OF: the highest pixel OF whose centre lies in the catalogue point's truncation cell,
  meaning latitude from the listed value to 0.001° further from the equator and longitude from the
  listed value to 0.001° further from the prime meridian, widened by 30 m on every side (one
  pixel and a half-pixel of centroid error). Control OF: the highest within 100 m, as in (A).
- (A2) passes only if all three hold, with (A)'s thresholds:
  1. Recall: site OF ≥ 5% at 26 or more of the 30 sites (87%, as 20 of 23 was).
  2. Agreement: median of (skill OF ÷ DAFI `OF_MSI_%`) in [0.75, 1.33], Spearman ≥ 0.5.
  3. Controls: at most 1 of the 20 with OF ≥ 5%.
- The search area comes from (A)'s post hoc diagnostics, so the rule was written after a failure.
  If (A2) passes, `scan` becomes **exploratory**, not published method. If it fails, `scan` stays
  `failed`.
- Incomplete runs: as declared for (A).
- Budget: up to 2,000 processing units and 1,500 requests (the month's quota is 10,000 of each;
  about 870 PU used so far this month).

**(A2) result: PASS, 2026-12-10** (first complete run, no errors or INCOMPLETE points; 1,120 PU
and 900 requests, ledger in `~/.cache/bayou-lab/satellite-flaring/test-A2-ledger.json`, every
point in `test-A2-result.json`). All 20 controls were drawn; no site was skipped.

| Criterion | Result |
|---|---|
| 1. Site OF ≥ 5% at 26 or more of 30 sites | 30 of 30 (met) |
| 2. Median skill ÷ DAFI OF in [0.75, 1.33]; Spearman ≥ 0.5 | 1.026; 0.978 (met) |
| 3. At most 1 of 20 controls with OF ≥ 5% | 0 of 20; every control was 0.0% (met) |

DAFI's OF at the 30 sites ran from 6.3% to 66.9%; each point had 475–1,218 acquisitions.

**Post hoc notes on (A2) (after the result; none changes the verdict).**
- *Margin.* The site nearest the threshold read 5.54% against DAFI's 6.25% (52.645 51.605). The
  ratios ran 0.886 to 1.187; the skill was within 2.2 percentage points of DAFI at 25 sites and
  within 4 at all 30.
- *Slight upward lean.* The skill read higher than DAFI at 21 of 30 sites. Taking the highest
  pixel over a search area of about 170 m north–south by 110–170 m east–west (narrower at high
  latitude), larger than DAFI's site footprint, would push
  that way; it is not tested here.
- *What it does not show.* The controls sit 1.5 km from a flare, so they test false flags on
  industrial ground nearby, not at other hot industrial plants (see Limits above). A pass also
  does not show the listed coordinate's truncation cell holds the same flare DAFI measured, only
  that a pixel with a matching OF lies there.

## Account (free, personal; the user creates it, never the skill)

| What | Why | Where the credential lives |
|---|---|---|
| Copernicus Data Space Ecosystem, OAuth client | Sentinel Hub catalog and process APIs | `CDSE_CLIENT_ID` / `CDSE_CLIENT_SECRET` in `~/.claude/bayou-credentials.md` (the same client bayou's `satellite-imagery` uses) |

The script reads `NAME: value` lines from that file and never prints them. `health` reports only
whether they are present and whether a token is issued. The DAFI catalogue needs no account.

## Script

```bash
S="${CLAUDE_PLUGIN_ROOT}/skills/satellite-flaring"
F() { uv run -q --no-project --python 3.12 --with numpy --with scipy --with tifffile \
        --with pyshp --with pyproj python -I "$S/flare.py" "$@"; }

F health
F catalog --lat 30.05 --lon -90.67 --radius-km 5
F scan --lat 30.05 --lon -90.67 --start 2023-01-01 --end 2023-12-31 --out flare-scan/
F compare flare-scan/ --reported events.csv
F validate reproduce --dry-run     # lists sites, controls and the estimated cost; reads no imagery
F validate reproduce               # test (A)
```

- **catalog.** Downloads DAFI's 2013–2023 and 2013–2025 shapefiles once (about 1 MB each,
  cached under `~/.cache/bayou-lab/satellite-flaring/`) and lists the sites within the radius:
  position, sensor (OLI, MSI or Both), OF per sensor and persistence class. The files carry no
  licence; the authors' site asks users to "credit the product generation to the CNR-IMIOT" and
  cite their papers. The script fetches
  them per run and never redistributes them. Coordinates in both files (attributes and point
  geometry) have three decimals and appear truncated rather than rounded (post hoc, test A), so a
  listed point can sit up to about 135 m south-east of the flare. Search north-west of it.
- **scan.** One window of `--radius-m` (default 300 m, at most 2 km) around the point, every
  Sentinel-2 L1C acquisition in the dates, read in half-year requests. Writes to `--out`:
  - `scenes.csv`: one row per acquisition: date and time (UTC), satellite, product, share of the
    window with data, cloud probability at the point (s2cloudless `CLP`, for reading
    non-detections only; it does not enter OF), hot pixels, extreme pixels, highest NHI_SWNIR,
    highest band-11 radiance.
  - `sites.json` / `sites.csv`: pixels with OF ≥ 5% (DAFI's catalogue threshold), each given a
    25 m (1.25 pixel) buffer and the buffers dissolved, so pixels under 50 m apart join. Each
    site has a centroid, highest OF, persistence class (low < 15%, mid-low 15–20%, mid-high
    20–30%, high ≥ 30%; DAFI labels 5–10% "low" too), and first and last hot date.
  - `report.md`: the tier line, sites, a month-by-month count of hot and clear acquisitions,
    and the caveats below.
  - Cost: about 0.035 processing units per acquisition at 300 m; one year at a point covered by
    one orbit is about 75 acquisitions, 3 PU and 2 requests. `scan` prints its estimate and stops
    above 500 PU unless `--yes` is given.
- **compare.** Lines `scenes.csv` up with a CSV of reported events: columns `date` (or `start`
  and `end`, ISO dates or date-times, local or UTC with offset), `source`, and optional
  `description`. Builds the CSV from bayou: `ldeq-edms-search` (incident and unauthorized-discharge
  reports), `csb-nrc-hazmat` (NRC reports), `epa-webfire-reports`. Gives:
  - hot acquisitions with no reported event within `--window-days` (default 1): the leads;
  - reported events that span a clear acquisition (CLP < 0.4 at the point) with no hot pixel;
    these are not contradictions, because enclosed, smokeless or low-rate flaring is invisible;
  - events under cloud or between overpasses, listed as unobservable.
  Exploratory; prints `EXPLORATORY` on every output.
- **Exit codes:** 1 test failed, 2 usage, 3 no data, 4 gate refused, 5 source down or INCOMPLETE.

## Presenting a result

- Lead with the tier line exactly as printed. If it says `UNVALIDATED`, say so first and do not
  present sites as flares.
- Say what OF means: the share of all daytime overpasses, cloudy or clear, on which the pixel
  was hot. An OF of 20% at a refinery stack means a visible flame on about one overpass in five,
  not 20% of the time and not a volume.
- Name the window, the number of acquisitions and how many were clear.
- Check each site against imagery (bayou `satellite-imagery`) before calling it a flare. Steel,
  coke and glass furnaces and some hot process equipment also trip the test.
- A detection day with no reported event is a question to put to the operator or LDEQ, not a
  finding of an unreported release. Routine flaring is often lawful and unreported.
- Louisiana's CAMRA (La. R.S. 30:2383.1 et seq.) governs how non-reference monitoring data may be
  used; see bayou's `skills/public-air-monitors/references/louisiana-camra-guidelines.md`. These
  are satellite observations, not community monitors, but present them the same way: with the
  method, its limits and its uncertainty.

## Caveats

- **Non-detection is not absence.** An ES&T validation in western Canada (PMC12529944, 2025)
  found that VIIRS Nightfire saw 387 of 5,750 reported flare sites and 1.0 of 2.2 BCM, with
  detection falling off sharply below about 10^6.5 m³ a year and enclosed combustors invisible.
  DAFI is biased toward flares above about 1,800 K and toward persistent ones. No hot pixel at a
  Louisiana plant does not mean no flaring.
- **Sampling.** About one daytime look every 5 days per orbit (2–3 days where orbits overlap,
  more since Sentinel-2C), near 10:30 local time. Short upsets, night flaring and anything under
  cloud are missed.
- **Radiance is not volume.** Band 11 saturates on large flares, and converting radiance to flared
  gas needs a site calibration this skill does not have.
- **Neighbours.** At 20 m two flares 30 m apart separate, but a site is a stack or a flare
  pad, not a facility. Match it to a permit's emission points before naming an owner.
- **Night side.** Not in this skill, which has no night detector.
  - Night detections: bayou `firms-active-fire` (NASA FIRMS VIIRS/MODIS active fire, night
    included, no licence).
  - Annual flared volume by site: EOG's open release on Zenodo (CC BY-NC 4.0; concept DOI
    10.5281/zenodo.23091821, which resolves to the latest version; v1.0 is
    10.5281/zenodo.23091822, MYC25Q4 catalogue, published 2026-10-01). `annual_flare_site_records.csv`
    (28 MB) gives annual volumes in BCM for 27,229 flare sites, 2012–2025; `data_dictionary.csv`
    describes the columns. It covers upstream oil, gas and mixed/unknown flares only. LNG,
    refinery and other facility classes are excluded, so it seldom has a row for an
    industrial-corridor plant. The 1,973 sites added in the MYC25Q4 update have only 2025
    processed; treat their 2012–2024 zeros as missing, not as no flaring. EOG's global gas flare
    page (eogdata.mines.edu/products/vnf/global_gas_flare.html) lists which years' volumes are
    published.
  - Daily VIIRS Nightfire (VNF) data: anyone with an academic affiliation can apply for EOG's
    no-cost one-year academic licence, a one-page form giving the affiliation and planned use,
    signed and sent to eog@mines.edu (payneinstitute.mines.edu/viirs-nightfire-licensing).
    Qualified non-profits can ask EOG about a paid annual tier. The licence comes through the
    affiliation, so use it only for work that affiliation covers. Read the terms before using
    VNF in a comment: no publishing current- or previous-year flared-volume or CO₂ estimates
    before EOG publishes its own (§1.e); no nightly time series finer than weekly outside
    internal use, static publications or an EOG-approved regional web service (§1.f); no
    redistributing the data in machine-readable form (§1.b); and every product carries EOG's
    notice (§2.a). (Academic agreement of 2026-01-26, read 2026-12-10.)

## Method notes

- NHI_SWNIR = (L₁.₆ − L₀.₈)/(L₁.₆ + L₀.₈), with Sentinel-2 bands 11 and 8A; extreme pixel:
  L₁.₆ ≥ 70 and L₀.₇₀₅ < 70 (band 5), W m⁻² sr⁻¹ µm⁻¹ (Faruolo et al. 2024, Fig. 1; Genzano et
  al., Remote Sens. 12:3232, 2020, Table 1).
- OF = Σ HP_daily / N, N = acquisitions with data at the pixel (Faruolo et al., Remote Sens.
  14:6319, 2022, Eq. 4).
- Sites: each pixel with OF ≥ threshold gets a 1.25-pixel (25 m) buffer and touching buffers
  dissolve into one site (pixel centres under 50 m apart); the site's
  persistence class comes from its highest pixel OF (ERL 2024, section 2).
- Open alternatives read for this skill, not used: Data Desk's `burnoff` (a DuckDB extension
  with a different, threshold-based Sentinel-2 detector) and `s2e`; neither repository states a
  licence (checked 2026-12-10).
