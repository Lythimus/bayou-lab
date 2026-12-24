# Working on the bayou-lab plugin

A companion to `../bayou`: skills that compute new estimates from raw satellite, sensor and monitor
data. Read `ROADMAP.md` (git-ignored) first; its Resuming block says where work stands and its
Boundary table says what belongs here versus in bayou.

## What may be published

Every commit is public once pushed.

- No employer, institution or network details, and no employer accounts, cloud quota or data.
  Results computed on the user's own machine, or kept on its data share, may be published. This
  is personal work, unless stated otherwise in ~/.claude/bayou-profile.md.
- No home addresses, private individuals, local machine paths, credentials, model weights,
  training sets or downloaded rasters (see `.gitignore`).
- A skill says how a method works in general. A specific case belongs in the user's own project
  folder.

## Version

Every commit that changes what the plugin ships (skills, references, scripts, the manifest)
bumps the minor version in `.claude-plugin/plugin.json` and resets the patch to 0 (0.1.0 →
0.2.0). Claude Code runs an installed plugin from a copy under
`~/.claude/plugins/cache/<marketplace>/<plugin>/<version>/` and can skip an update when the
version is unchanged, so without a bump users keep running the old copy.

- Bump once per commit. If the working-tree version is already ahead of
  `git show HEAD:.claude-plugin/plugin.json`, it has been bumped for this commit; leave it. The
  first commit ships 0.1.0 as is.
- The version lives only in `plugin.json`, which overrides any `version` in a marketplace entry.

## Conventions

- Skills live in `skills/<name>/SKILL.md`; refer to helpers through
  `${CLAUDE_PLUGIN_ROOT}/skills/<name>/...`. Refer to bayou skills as `bayou:<name>`. bayou-lab
  requires bayou, so no fallback is needed; a script that calls a bayou script resolves bayou's
  root as `lf-source-locate` does (`BAYOU_ROOT`, a sibling checkout, or the plugin cache layout).
- Heavy dependencies are pinned per call with `uv run -q --no-project --with ...`, never installed
  into the plugin.
- Keys and passwords come from `scripts/bayou_creds.py` (environment, OS keyring, then bayou's
  credentials file), an identical copy of bayou's; change it in bayou and copy it here. Python
  imports it inside `try/except ImportError` as `no2x.py` does and calls `bayou_creds.get("NAME")`;
  never parse the credentials file. A SKILL.md fetches a key inside the command that uses it,
  `$(python3 "${CLAUDE_PLUGIN_ROOT}/scripts/bayou_creds.py" get NAME)`, and never has Claude `Read`
  the credentials file, which would put every stored key into the conversation. A new name also
  gets an entry in bayou's `bayou-credentials.example.md`.
- Every SKILL.md has a **Validation status** section: evidence tier (`regulatory`,
  `published method`, `exploratory`, or `failed`), the pre-declared pass rule, and the last result
  with its date. Write the pass rule before running the test; label later changes post hoc. A
  failed subcommand prints `UNVALIDATED` and its output is never reported as a finding.
- Outputs are leads, not violation evidence. Louisiana's CAMRA (La. R.S. 30:2383.1 et seq.) limits
  how non-reference monitoring data may be used; bayou's
  `skills/public-air-monitors/references/louisiana-camra-guidelines.md` is the shared reference.
- Downloads over the skill's gate (lf-acoustic-baselines uses 50 MB) need the user's agreement
  with the size stated.

## Freshness metadata

The schema and cadence rule are bayou's (bayou README, Conventions → Freshness); every SKILL.md
here carries the same `freshness-*` keys. Lint with bayou's tool pointed at this root:

```bash
python3 -I ../bayou/skills/freshness-audit/freshness.py --root . --lint
python3 -I ../bayou/skills/freshness-audit/freshness.py --root .
```

Set `freshness-verified` only after re-checking the skill against its live sources in this
session. A validation re-run is recorded in the Validation status section, not in
`freshness-verified`.
