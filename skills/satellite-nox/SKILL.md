---
name: satellite-nox
description: "Satellite NOx emission estimates for a large, isolated point source (a power plant or big industrial stack) from TROPOMI NO2 plumes, compared with what the facility reported. Wraps Empa's ddeq library (cross-sectional flux method, as published by Kuhlmann et al., ACP 2026): reads only the pixels near the source from TROPOMI files on AWS Open Data, ERA5 effective wind (GNFR-A profile), air-mass-factor correction from TROPOMI's model profiles, the local NO2-to-NOx and lifetime correction with a Monte Carlo interval, then joins EPA CAMPD hourly CEMS (and LDEQ ERIC annual totals for Louisiana) summed within 30 km. Reports a satellite-to-reported ratio with an interval and flags neighbour sources, small sources, few overpasses and low wind. Use to ask whether a plant's reported NOx is consistent with what the satellite sees on a seasonal or annual basis. The comparison failed both of its out-of-sample tests (2026-12-02), so results print UNVALIDATED and are not findings. Output is at most a lead to explain a gap, never an emission rate for enforcement; sources below about 3 kt NOx a year, and sources inside dense industrial clusters, are out of range."
argument-hint: health | find <lat,lon> --start D --end D | estimate --name N --lat L --lon L --start D --end D [--dates ...] | compare <estimates.json> --orispl N [--eric] | validate reproduce|cems|isolated
allowed-tools: Bash, Read
metadata:
  freshness-cadence: "semiannual"
  freshness-watch: "ddeq releases (pinned 1.1 with numpy<2.4, xarray<2025.11, pandas<3; csf/amf/era5 APIs), TROPOMI NO2 processor versions on s3://meeo-s5p (RPRO 020400, OFFL 0208xx), CDSE AUX_CTMANA access, CDS ERA5 API (cds.climate.copernicus.eu/api), CAMPD apportioned/hourly endpoint"
---

# Satellite NOx vs reported NOx (TROPOMI, ddeq)

A large combustion source leaves an NO2 plume that TROPOMI can see on clear afternoons (overpass
about 13:30 local). Integrating that plume across the wind gives a flux. Converting NO2 to NOx and
correcting for chemical loss gives an emission estimate for that overpass. Averaged over a season or
a year, it can be set against what the plant reported to EPA (CEMS, through CAMPD) or LDEQ (ERIC).

This skill does not write a new inversion. It runs Empa's ddeq 1.1 with the settings Kuhlmann et
al. (2026) published, and it adds two things: reading only a small window of each TROPOMI orbit,
and joining the result to reported emissions.

## Validation status

Evidence tier (bayou-lab README), after the 2026-12-02 tests:
- `estimate`: **exploratory**. It reproduces the published estimates (test A, pass).
- `compare`: **failed**. It did not pass against stack monitors at either plant tested (B, B2).
  The rule below says the tier stays exploratory in this case; `failed` is the stricter reading,
  taken from the bayou-lab convention that a failed subcommand is labelled as such.

Both print `UNVALIDATED`. The user decided on 2026-12-02 to ship the skill this way and run no further
test. A future test needs a new pass rule and new plants, written down before any satellite data for
them is read; loosening a rule above to get a pass is not one. Had both tests passed, the tier would be **published method** (ddeq CSF as
in Kuhlmann et al., ACP 26:4405, 2026, doi 10.5194/acp-26-4405-2026).

**Pass rule, declared 2026-12-01 before any run of this skill.**

**(A) Reproduction.** Can the pipeline reproduce the paper's own per-overpass estimates?
- Plants: Labadie (Missouri) and Martin Lake (Texas), 2021, TROPOMI RPRO 020400.
- Overpasses: from the supplement's per-overpass estimates (local model, 50th percentile), take a
  plant's non-missing overpasses in time order. With n of them, pick indices
  `round(linspace(0, n-1, 15))`.
- Each plant passes only if all three hold:
  1. The skill gives an estimate for at least 12 of the 15.
  2. The median of the skill-to-paper ratios lies in [0.85, 1.15].
  3. At least 70% of the skill's estimates fall inside the paper's 16th–84th percentile range for
     that overpass.
- (A) passes when both plants pass.

**(B) Out of sample, against CEMS.** Does it work on a plant the paper never used?
- Plant: the Louisiana CAMPD facility with the highest 2021 NOx such that no other CAMPD facility
  emitting more than 0.5 kt NOx (as NO2) in 2021 lies within 30 km.
- If that facility emitted less than 3 kt in 2021, use the highest such Texas facility not in the
  paper's Table 1 instead.
- Overpasses: screen 2021 orbits every third day starting 2021-01-02, keeping each overpass that
  yields an estimate, until there are 15 or the year ends.
- Reported side: CAMPD hourly NOx mass for the hour containing the overpass, converted from local
  standard time, summed over every CAMPD unit within 30 km. NOx mass is already NO2-equivalent.
- Passes if both hold:
  1. At least 10 estimates are found.
  2. The median satellite-to-CEMS ratio lies in [0.70, 1.50], and its bootstrap 16th–84th
     percentile interval (2,000 resamples over overpasses) includes 1.0.

**Incomplete runs (declared 2026-12-01, before either test ran).** An overpass that hits a
network, TLS, credential, budget or library error is not a miss. A run with any such row is
INCOMPLETE and gets no verdict. The cause is read, then it is fixed and rerun. The caches make a
rerun cheap, and it reads the same overpasses. Only the declared filters, "plume centre line not
found", and a fit that ddeq itself rejects on valid inputs count against the estimate counts.

**What a result means.**
- If (A) fails, `estimate` and `compare` print `UNVALIDATED`, and nothing they give is reported as
  a finding.
- If (A) passes and (B) fails, the tier stays exploratory, with the (B) numbers published here.
- Any change to these thresholds or selections after a run is labelled post hoc.

**Data budget for the test:** up to 5 GB of network transfer, approved by the user on 2026-12-01 and raised to 6 GB
the same day, to 7 GB on 2026-12-02 to finish (B), and to 8 GB the same day for (B2).
The ledger closed at 7.95 GB, 2026-12-02, with no test left to run. Before either test ran, 1.94 GB had
gone to building the skill:
- 0.21 GB of build probes.
- 1.72 GB from one AUX probe that read the whole daily file. It ran before the ranged AUX reader
  and the pre-fetch guard existed.
- 8 MB measuring the fixed reader.

**Last result:**

(A) Reproduction: **PASS, 2026-12-02** (first run, no errors, 1.84 GB read; ledger 3.91 GB after it).

| | Labadie | Martin Lake |
|---|---|---|
| Estimates | 15 of 15 | 15 of 15 |
| Median skill-to-paper ratio | 1.017 | 1.012 |
| Range of the 15 ratios | 0.84–1.12 | 0.87–1.12 |
| Inside the paper's 16th–84th percentile range | 15 of 15 | 15 of 15 |

This shows the pipeline matches the published one. It says nothing yet about agreement with reported
emissions, which is test (B).

(B) Against CEMS: **FAIL, 2026-12-02** (no errors; ledger 6.17 GB after it). Plant chosen by the
rule: Ninemile Point, Louisiana (ORISPL 1403, 5.32 kt in 2021).

| Criterion | Result |
|---|---|
| At least 10 estimates | 15, from 2021-01-14 to 2021-06-13 (met) |
| Median satellite-to-CEMS ratio in [0.70, 1.50] | 1.73 (missed) |
| Bootstrap 16th–84th interval includes 1.0 | 1.40–2.40 (missed) |

Individual ratios run from 0.64 to 46.6. Of 29 usable overpasses, 10 were rejected for a Gaussian
shift or width over 10 km and 4 for low wind.

Run history: the first run stopped when the computer slept and the second stopped at the 6 GB cap,
neither with a verdict. Before the rerun and with no (B) estimate seen, retries for dropped
connections and a skip for orbits whose track cannot reach the plant (9 of 54 screened, none of
which held it) were added. Neither changes which overpasses qualify.

**Post hoc diagnostics (2026-12-02, after the result; none of these changes the verdict).**
- *The plant is not isolated.* The rule counted only CAMPD neighbours. ERIC 2021 lists 44 other
  facilities within 30 km that reported 11,641 tons of NOx (10.6 kt), about twice the plant's own.
  The largest are at Taft, Norco, Chalmette, Waggaman and St. Charles, 12–28 km away. Traffic and
  ships are not in ERIC.
- *The excess is at low output.* With CEMS under 0.2 kg/s (6 overpasses) the median ratio is 6.6
  and the median excess 0.29 kg/s. With CEMS over 0.4 kg/s (7 overpasses) the median ratio is
  0.82. Other sources in the plume would do this. So would keeping only overpasses where a plume
  was found. This data does not separate the two.
- *Comparison arithmetic checked.* Overpass hours map to the right CAMPD hours, and ERIC's 5,864
  tons for the plant equals CAMPD's 5.32 kt.
- *Test (A) estimates against CEMS (15 overpasses each; these plants are in the paper, so this is
  not out of sample).* Using this skill's hourly CEMS join, the median ratio is 1.05 at Labadie
  (interval 0.90–1.22). At Martin Lake it is 0.80 against the plant alone and 0.57 (0.51–0.62)
  against the 30 km sum, which adds 3.7 kt (2.75 kt of it H W Pirkey, 23.6 km away).
- *The 30 km sum can overcount.* The supplement's reported-emissions file gives Martin Lake alone
  (8.80 kt, against CAMPD's 8.81). Against it, the paper's estimates have a median ratio of about
  0.95 over all 115 overpasses, and 0.84 over the 15 in test (A), so those 15 run low. Its
  hourly series for both plants differs from CAMPD's hours, so it is not a check on the hour-level
  join. Both plants' annual totals match CAMPD.

**(B2) Isolated plant, against CEMS. Declared 2026-12-02, after (B)'s result and before any (B2)
satellite data was read.** (B) stays a FAIL whatever (B2) gives. Ninemile Point is not reused.
- Plant: the CAMPD facility in Louisiana, Texas, Mississippi or Arkansas with the highest 2021 NOx
  that meets all of these:
  - at least 3 kt;
  - all other NEI 2020 facilities (every point source and airport EPA lists, not only CAMPD) 2–30 km
    away together report no more than 10% of its NOx. Within 2 km counts as the plant itself;
  - no Census 2020 urban area of 100 km² or more has its centre within 50 km;
  - it is not in the paper's Table 1.
- Overpasses, reported side, filters and settings: exactly as in (B).
- Passes if both hold, with (B)'s thresholds unchanged:
  1. At least 10 estimates are found.
  2. The median satellite-to-CEMS ratio lies in [0.70, 1.50], and its bootstrap 16th–84th
     percentile interval (2,000 resamples) includes 1.0.
- The thresholds in the plant rule were set after listing candidates and their isolation from
  inventories, with no satellite data. Any other-source limit of 9% or more picks the same plant (Sam Seymour, Texas, 5.90 kt, 9%).
- If (B2) passes, `compare` becomes `exploratory` for plants that meet the same isolation rule and
  stays `UNVALIDATED` for all others. It does not become `published method`, because the rule was
  written after a failure. If it fails, `compare` stays `failed`.
- Data: the test budget rises to 8 GB total (approved 2026-12-02). An incomplete run gets no verdict,
  as above.

**(B2) result: FAIL, 2026-12-02** (no errors; ledger 7.95 GB after it). Sam Seymour, Texas
(ORISPL 6179, 5.90 kt in 2021).

| Criterion | Result |
|---|---|
| At least 10 estimates | 15, from 2021-01-02 to 2021-06-10 (met) |
| Median satellite-to-CEMS ratio in [0.70, 1.50] | 1.13 (met) |
| Bootstrap 16th–84th interval includes 1.0 | 1.03–1.29 (missed) |

Individual ratios run from 0.39 to 4.11. Of 23 usable overpasses, 6 were rejected for a Gaussian
shift or width over 10 km and 2 for low wind.

**Post hoc notes on (B2) (none changes the verdict).**
- The interval rule was strict. A 16th–84th interval leaves out the true value about a third of the
  time even for an unbiased method. A method running 9% high, as the paper reports for its best
  case, would often miss it. The rule was declared before the run, so the result stands, and the
  same rule must not be loosened to turn it into a pass.
- The median at the isolated plant (1.13) is close to the paper's +9 ± 20%, and far from Ninemile
  Point's 1.73. That fits Ninemile's neighbours being part of its excess, but it is two plants.
- The ratios shift with season: January–February 1.41 (8 overpasses), March–June 0.96 (7), with
  the last three 0.39–0.57. With a 15-overpass stop, the sample covers less than half the year.
  Winter-heavy samples may run high; this data cannot separate that from chance.

**Known deviations from the paper (declared before the run):**
- The paper dropped some estimates after visual inspection. This skill uses only the automatic
  filters (wind under 2 m/s, Gaussian shift or width over 10 km).
- Pixels are read from a window around the source, not a whole orbit chunk. ddeq's plume
  detection sees only that window.

## Accounts (free, personal; the user creates them, never the skill)

| What | Why | Where the credential lives |
|---|---|---|
| ECMWF Climate Data Store | ERA5 winds for the effective wind at the source | `ECMWF_CDS_API_KEY` (the profile-page token, not the password) in `~/.claude/bayou-credentials.md`, or `~/.cdsapirc`. The account must also have accepted the ERA5 licence (`cc-by`, revision 1 as of 2026-12): see **Licences** below |
| Copernicus Data Space Ecosystem | `AUX_CTMANA` daily TM5 profiles for the AMF correction (only CDSE serves them) | `CDSE_USERNAME` / `CDSE_PASSWORD` (account login) in `~/.claude/bayou-credentials.md`, or `~/.netrc`. The OAuth client (`CDSE_CLIENT_ID`/`SECRET`) bayou's satellite-imagery uses is refused by the download service (DAT-ZIP-609) |
| api.data.gov | CAMPD hourly CEMS (`DEMO_KEY` works but is rate-limited) | `CAMPD_API_KEY` in `~/.claude/bayou-credentials.md`, or `CAMPD_KEY` in the environment |

The script reads `NAME: value` lines from the credentials file as bayou's skills do and never
prints them. `health` reports only whether each one is present. TROPOMI L2 needs no
account: it comes from AWS Open Data (`s3://meeo-s5p`), read over HTTPS in byte ranges.

## Script

```bash
S="${CLAUDE_PLUGIN_ROOT}/skills/satellite-nox"
N() { uv run -q --no-project --python 3.12 --with ddeq==1.1 --with "numpy<2.4" --with "xarray<2025.11" \
        --with "pandas<3" --with h5py --with h5netcdf --with fsspec --with aiohttp --with requests \
        python -I "$S/snox.py" "$@"; }

N health
N licences                 # which ERA5 licences the CDS account still has to accept
N licences --accept        # only after the user has said they accept them
N find --lat 30.726 --lon -91.368 --start 2021-06-01 --end 2021-06-30 --every 3 --max-mb 600
N estimate --name "Big Cajun II" --lat 30.726 --lon -91.368 --start 2021-04-01 --end 2021-09-30 \
  --every 2 --max-mb 4000 --out bc2.json
N compare bc2.json --states LA,MS --eric
N validate reproduce --max-mb 7000      # test (A) in Validation status
N validate cems --max-mb 7000           # test (B)
N validate isolated --max-mb 8000       # test (B2)
```

ddeq 1.1 declares no upper bounds, and current releases break it. The pins keep the 2025 behaviour
it was written against:
- `numpy<2.4`: ddeq calls `float()` on one-element arrays (the supplement's
  `sources.sel(source=[NAME])`), which NumPy 2.4 and later reject.
- `xarray<2025.11`: from 2025.11, attributes survive scalar arithmetic. The temperature's `K`
  then reaches ucat 0.2's unit check inside the AMF correction, which fails with "Units mismatch:
  Expected 'mol/mol', found 'K'". 2025.11 and later also refuse `xr.Dataset(dataset)`, which
  ddeq's CSF uses.
- `pandas<3`: copy-on-write and string dtypes changed in 3.0. The pin is precautionary, not a
  known failure.

TLS: ERA5 files come from `object-store.os-api.cci2.ecmwf.int`, whose chain ends at HARICA TLS
RSA Root CA 2021. A custom bundle in `REQUESTS_CA_BUNDLE` / `SSL_CERT_FILE` that lacks that root
fails with "unable to get local issuer certificate". certifi has it.

The `validate` runs share one ledger (`~/.cache/bayou-lab/satellite-nox/validation/ledger.json`)
capped at the 8 GB the user approved. It also counts the probes spent building the skill, so
`--max-mb` can only lower that cap.

- **Licences.** ERA5 requests are refused with 403 ("required licences not accepted") until
  the CDS account accepts each dataset's licence. The refusal only comes after the request
  has waited in the CDS queue. `health` checks the licences, and `licences` lists each one
  with its revision. It reads the required ones from the datasets' public download forms and
  the accepted ones from the account profile.
  - Accepting a licence is the user's decision. Before running `licences --accept`, name the
    licence and revision and link the dataset's Download tab (for example
    `https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=download`).
    Then ask whether they accept it, and wait for a yes in the conversation.
  - `--accept` then accepts exactly the missing licences (`PUT /profiles/v1/account/licences/<id>`
    with the revision), which is the same as clicking Accept on the page.
  - Never accept licences as part of another command. A new revision means asking again.
- **Download gate.** Every command that reads the network takes `--max-mb` (default 50, the
  plugin's gate). A run that would need more stops with exit 4 before reading anything.
  - Screening one orbit (locate the source, read `qa_value`) is about 8 MB.
  - A usable overpass costs 36–77 MB more: NO₂, precision, averaging kernel, AMFs, bounds and
    surface fields. It is more near nadir, where pixels are smallest and more of them fall in the
    window. Reads use 64 KB blocks; 1 MB blocks gave identical output for about twice the bytes.
  - Each overpass day also needs an `AUX_CTMANA` box, about 4 MB, and two small ERA5 box files.
    Both count against the gate.
    - The daily AUX file is 1.7 GB of contiguous, uncompressed fields (48 half-hours × 34
      levels × 180 × 360 for each of no2, so2, ch2o, t).
    - The script takes each field's byte offset from h5py and fetches only the box's latitude
      rows at the two half-hours around the overpass, which is all ddeq's linear interpolation
      uses. It fetches four ranges at a time, because CDSE answers 429 to more concurrent
      connections.
    - Opening the box with xarray instead reads every field at every half-hour, which is the
      whole file. If the layout changes (chunked or compressed), the script refuses rather than
      fall back to that.
  - Before any AUX read, the script asks CDSE for one KB and refuses unless the server answers
    206 with the full size, so a server that ignores ranges cannot pull the whole 1.7 GB file.
  - Every ranged read is guarded: a fetch that would pass the cap raises before its bytes are
    requested.
  - Only the subsets are kept (about 0.6 MB per overpass) under `~/.cache/bayou-lab/satellite-nox/`.
  - State the size and get the user's agreement before passing a larger `--max-mb`.
- **Exit codes:** 1 test failed, 2 usage, 3 no data, 4 gate refused, 5 source down or a
  `validate` run INCOMPLETE, 6 credentials or licence missing.
- **What `estimate` does per overpass.** It follows the supplement's example notebook (Kuhlmann et
  al. 2026), step for step:
  1. `ddeq.sats.read_S5P` on the subset, with qa_value > 0.75.
  2. ERA5 GNFR-A effective wind.
  3. Plume located from the wind direction, 30 km downstream and ±40 km across.
  4. CSF with a linear background.
  5. AMF correction from the enhanced TM5 profile, then CSF again.
  6. Local NO₂-to-NOx factor (`NO2toNOxConversion("Janschwalde")`) and 2.5 h lifetime, in a
     10,000-draw Monte Carlo with a fixed seed.
  7. Drop the overpass if wind is under 2 m/s, or the Gaussian shift or width is over 10 km.
- **What `compare` does.**
  - Finds every CAMPD facility within 30 km and sums its hourly NOx mass for the hour containing
    each overpass. Part 75 hours are local standard time; the script converts.
  - Reports the ratio per overpass, the median ratio, and a bootstrap 16th–84th percentile
    interval.
  - Lists CAMPD sources of 0.5 kt a year or more between 30 and 60 km, and flags an overpass when
    one of them lies downwind.
  - `--eric` adds LDEQ ERIC annual NOx within 30 km (through `bayou:ldeq-eric-emissions`) as
    context for non-CEMS sources such as refineries and chemical plants. ERIC is annual, so it
    is not part of the per-overpass ratio.

## Presenting a result

- Lead with the validation tier. While `VALIDATED` is False, every output carries the
  `UNVALIDATED` banner and is not a finding. State that the comparison with stack monitors failed
  at both plants tested out of sample.
- Before any Louisiana comparison, run `compare --eric` and say how the plant's NOx compares with
  the total other ERIC NOx within 30 km. If the others are not small against the plant, do not
  present a ratio.
- Give the number of valid overpasses, their months, the median ratio, and its interval. Never give
  a single overpass as a result.
- Frame it as a question: "on N clear-sky afternoons, the satellite estimate ran X times what
  the plant reported for those hours; what explains the gap?"
- Name every source in the 30 km sum and every neighbour flag.
- Cite Kuhlmann et al. 2026 and ddeq (Kuhlmann et al., GMD 17:4773, 2024), and copy this
  section's limits into the output.

## Limits to carry into every output

- **Size floor.** The paper chose plants above 3 kt NOx a year (about 340 kg/h). Below that,
  estimates are flagged `below-size-floor`, and the ratio is not reported as meaningful.
- **Neighbours.**
  - The paper's best agreement (+9 ± 20%) came from summing all reported sources within 30 km. A
    single plant compared alone came out 34 ± 34% high.
  - Miami Fort came out 64% high because neighbouring plumes overlapped.
  - Every comparison here sums sources within 30 km. Any reported source of 0.5 kt a year or more
    between 30 and 60 km, in the downwind direction of an overpass, flags that overpass.
- **Industrial corridors.** Along the Mississippi River between Baton Rouge and New Orleans, many
  sources lie within one TROPOMI pixel (5.5 × 3.5 km) of each other. A corridor estimate is a
  cluster estimate at best. The skill names every source summed.
- **Sampling.**
  - Clear-sky afternoons only. The paper found 38–170 valid overpasses per plant-year, and few in
    winter (16% at US plants).
  - Days with low emissions fall below detection and drop out, which biases annual means upward.
  - So CEMS is sampled at the overpass hours, never as an annual total.
- **Retrieval bias.** TROPOMI v2.4 columns run low against ground-based instruments at polluted
  sites. The AMF correction addresses part of this. Treat the ratio as having at least the
  paper's spread.
- **CAMRA.** These are satellite estimates, not monitoring data under La. R.S. 30:2383.1 et seq.,
  but the same caution applies: present a gap as a question for LDEQ or EPA, with this section
  attached.
