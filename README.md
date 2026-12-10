# pm-maker council

`council/` is an adversarial model council for **pm-maker** research bundles (prediction-market
market making). A bundle must clear five pre-registered gates. The council checks them in four stages
and writes a `READ` report with one decision: **APPROVE**, **REJECT**, **BLOCKED** or **INCONCLUSIVE**.

```
Stage 0  zero-token pre-flight        hold-out seal (os.stat only) | secret blocker | sha256 manifest | baseline pytest
            any FAIL -> BLOCKED (exit 2), no model is called
Stage 1  deterministic referee        recomputes all five gates from the data in a read-only DuckDB sandbox
            any gate fails -> REJECT (exit 1), still zero tokens
Stage 2  blind parallel review        Reviewer_Alpha (google.colab.ai | agy -p)  ||  Reviewer_Beta (codex exec)
            each reply validated (pydantic + JSON Schema); every reproduction_sql_or_py is re-executed
Stage 3  conditional escalation       Reviewer_Gamma (Anthropic SDK) when the gate policy requires it
         post-review seal re-check -> decision -> READ.md + READ.json + ledger.jsonl
```

Python 3.12+. Runtime dependencies are `duckdb`, `numpy`, `pydantic` and `jsonschema`; the `anthropic`
SDK is needed only for escalation.

> **Spec status.** `COUNCIL_SPEC.md` was not in the repository when this was built. The package follows
> the build brief; the assumptions it had to make are listed under [Assumptions](#assumptions) so they
> can be checked against the spec.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -v tests/test_council.py
python -m council demo --scenario disagreement --gate prestate-freeze   # dry run, zero tokens
python -m council demo --scenario all --brief --gate live-deploy        # all six scenarios
```

The demo builds a synthetic bundle (120 markets in 40 events over 30 days, a sealed November hold-out,
a small pm-maker project with its own tests). It then runs the full pipeline with stub reviewers
that compute their numbers through the same sandbox. Scenarios:

| scenario | what it exercises | prestate-freeze | live-deploy | routine |
|---|---|---|---|---|
| `consensus` | both blind reviews PASS cleanly | APPROVE | APPROVE | APPROVE |
| `disagreement` | Beta doubts queue realism (INCONCLUSIVE) -> escalation | APPROVE | INCONCLUSIVE | INCONCLUSIVE |
| `bad-claim` | Beta's VERIFIED claim fails re-execution, so its PASS is void | APPROVE | INCONCLUSIVE | INCONCLUSIVE |
| `weak-edge` | second half loses money: referee REJECT, zero tokens | REJECT | REJECT | REJECT |
| `tampered-holdout` | a sealed file was touched: Stage 0 BLOCKED | BLOCKED | BLOCKED | BLOCKED |
| `leaked-secret` | an API key sits in the bundle: Stage 0 BLOCKED | BLOCKED | BLOCKED | BLOCKED |

### Colab

Open `notebooks/pm_maker_council.ipynb`. It clones the repo at `REPO_REF` (default `main`; set it to
the branch or tag that holds `council/`, and the first cell stops with instructions if the clone has
none), runs `council/colab_bootstrap.py`
(installs missing requirements, loads `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `CODEX_API_KEY` from
Colab Secrets without printing them, reports which provider CLIs exist), runs the tests and the
demo. Then it mounts Drive to seal, manifest and review a real bundle. Inside Colab,
Reviewer_Alpha uses `google.colab.ai`; `install_codex_cli()` installs the Codex CLI with npm.

The notebook also runs in plain Jupyter. Outside Colab it uses the local checkout and swaps the
Drive bundle for a fresh synthetic one. With no providers configured, the live run then fails closed
(INCONCLUSIVE, exit 3).

## Running on a real bundle

```bash
python -m council seal     --root BUNDLE --path holdout          # close the oven once (chmod 000/500 + metadata record)
python -m council manifest --root BUNDLE                         # MANIFEST.sha256 (sealed paths left out)
python -m council stage0   --bundle BUNDLE --project-dir PM_MAKER_CHECKOUT
python -m council referee  --bundle BUNDLE
python -m council run      --bundle BUNDLE --project-dir PM_MAKER_CHECKOUT --gate prestate-freeze \
                           --expect-sha256 <digest printed by stage0>
```

`seal` refuses to overwrite an existing seal record: re-sealing would re-baseline the guard and hide
any change made since the original seal (`--force` overrides). If the filesystem refuses `chmod`
(some FUSE or network mounts), `seal --no-lock` records the same metadata without locking: changes are
still detected, but nothing stops a write. `run --dry-run` uses the stub reviewers. `--alpha colab|agy` forces Alpha's transport.
`--beta-model`, `--gamma-model` (default `claude-opus-5-5`) and `--gamma-effort` (default `high`) pick
models. `--seal-profile portable` ignores inode/ctime/owner after a metadata-preserving copy (for
example to Drive); `strict` is the default. `python -m council schema --check` exits 1 if
`schema.json` is stale.

Exit codes: APPROVE 0, REJECT 1, BLOCKED 2, INCONCLUSIVE 3, usage error 64.

Each run writes `council_runs/<run_id>/` with `READ.md`, `READ.json`, `prompts/<reviewer>.txt` and
`raw/<reviewer>.txt`, and appends one line to `council_runs/ledger.jsonl` (under `flock`). A second
council on the same run root is refused (`council.lock`, non-blocking flock).

### Bundle layout

`bundle.json` at the bundle root names everything (all paths relative and inside the bundle except
`project_dir`):

```json
{
  "name": "pm-maker bundle 2026-10",
  "database": "data/research.duckdb",
  "data_dirs": ["data"],
  "manifest": "MANIFEST.sha256",
  "holdout_seal": "holdout.seal.json",
  "metrics_sql": "metrics.sql",
  "project_dir": "../project",
  "evaluation_window": {"start": "2026-10-01", "days": 30}
}
```

Data contract for the referee (DuckDB tables):

| table | columns | used for |
|---|---|---|
| `pnl_by_market_day` | `market_id`, `event_id` (optional), `day`, `settle_cw` | settle_cw total, halves, cluster bootstrap |
| `backtest_config` | `q_assumed`, `q0_verified`, `q0_verification`, `pnl_mark` (`'settlement'`) | queue-position gate, settlement marking |
| `move_g_obs` | `diff` | Move G z = mean / (sd / sqrt(n)) |

`metrics.sql` holds the pre-registered queries as `-- name: <metric>` blocks. The referee runs them
and records any disagreement with its own computation.

## The five gates

| gate | rule | referee computation |
|---|---|---|
| `settle_cw` | settlement-marked PnL, total > 0 over the window | sum of `settle_cw` in the window; `pnl_mark` must be `settlement` |
| `queue_position` | Q = 10 contracts ahead, or Q = 0 only when verified from book state | `q_assumed == 10`, or `q_assumed == 0` with `q0_verified` and written evidence |
| `clustered_bootstrap` | >= 20,000 resamples, integer seed, level >= 95%, CI_low > 0 | one-way bootstraps by event, market and day, and the two-way pigeonhole bootstrap (Owen 2007); the **minimum** CI_low governs; seeds derive from the bundle digest |
| `move_g` | one-sided z <= -1.645 | from `move_g_obs` |
| `half_split` | settle_cw > 0 in both contiguous 15-day halves | calendar halves; each needs data on all 15 days |

## Review output (`council/schema.json`)

Reviewers return one JSON object (JSON Schema draft 2020-12, `additionalProperties: false` everywhere;
the same rules are enforced again by strict pydantic models):

- `verdict`: `PASS | FAIL | INCONCLUSIVE`. PASS requires every gate passed, at least one VERIFIED
  claim, and no BLOCKER red flag.
- `epistemic_claims[]`: each with `status` `VERIFIED | SUPPORTED | HYPOTHESIS | UNKNOWN`, a mandatory
  non-empty `academic_basis` (registry `citation_key` + rubric item + relevance), and
  `reproduction_sql_or_py` (`language` sql|python|none, `code`, `expected`, `tolerance`). VERIFIED
  needs an executable reproduction with an expected value and tolerance.
- `independent_metrics_check`: one object per gate (`settle_cw`, `queue_position` with Q=10 or a
  verified Q=0, `clustered_bootstrap` with n >= 20,000 and CI_low > 0, `move_g` with z <= -1.645,
  `half_split` with both halves > 0), each with its own reproduction and `all_gates_pass`.
  `passed` must agree with the numbers in both directions.

The council re-executes every reproduction. A VERIFIED claim that errors or misses its `expected` by
more than `tolerance` is downgraded. The reviewer's PASS is then not counted (effective verdict
INCONCLUSIVE). The same happens when no VERIFIED claim survives, when a passing gate is not
reproduced, or when a reported number differs materially from the referee's. The headline number
each gate reproduction must return: settle_cw -> value, queue_position -> q_assumed,
clustered_bootstrap -> ci_low, move_g -> z, half_split -> min(first, second).

Providers get a shape-only subset of the schema (no numeric/string bounds or conditionals, `const`
as one-value `enum`). Each reviewer's copy pins `reviewer_id` to that reviewer, so its prompt names no
other council member.

## Gate policies

| policy | escalation to Gamma | APPROVE when | REJECT when |
|---|---|---|---|
| `routine` | never | Alpha and Beta both PASS | a FAIL and no PASS |
| `prestate-freeze` | any non-PASS, invalid review, failed reproduction, material referee discrepancy, or disagreement; skipped on unanimous FAIL | both PASS cleanly, or (escalated) Gamma PASS and at least one of Alpha/Beta PASS | both FAIL, or Gamma FAIL |
| `live-deploy` | always, unless a blind FAIL already forces REJECT | Alpha, Beta and Gamma all PASS | any FAIL |

Anything else is INCONCLUSIVE. The hold-out seal is checked again after the reviews; if anything
touched it during the run, the decision is BLOCKED.

## Providers

| reviewer | transport | notes |
|---|---|---|
| Reviewer_Alpha | `google.colab.ai.generate_text` inside Colab, else `agy -p` | `agy` runs under a pseudo-terminal (it prints nothing without a TTY); prompts over ~100 KB go through a file |
| Reviewer_Beta | `codex exec --ephemeral --sandbox read-only --skip-git-repo-check --output-schema S -o OUT -` | prompt on stdin, empty working directory, optional `-m` and `model_reasoning_effort`; `codex exec` sends only `CODEX_API_KEY` (it ignores `OPENAI_API_KEY`), so the council copies `OPENAI_API_KEY` into `CODEX_API_KEY` for the child process when that is unset |
| Reviewer_Gamma | Anthropic Python SDK, streaming | structured output (`output_config.format` json_schema), `effort` set explicitly, `max_tokens` 64,000 (thinking cannot be turned off on Opus 5.5 and counts against it), typed error handling, `refusal`/`max_tokens` stop reasons checked; server-side fallbacks enabled (`fallbacks="default"`, beta `server-side-fallback-2026-07-01`): if the requested model declines for policy reasons, the API retries on that model's default substitute; the council keeps only the serving model's text and records which model served |

How each path is tested:

- **Gamma:** the real `anthropic` SDK with only its HTTP transport mocked. The tests cover the
  request body and beta header, streaming, fallback-served turns, refusals, truncation and HTTP
  errors, plus a full escalation run.
- **Beta:** a fake `codex` executable, plus `test_real_codex_cli_accepts_the_council_command_line`.
  That test checks every flag against the installed CLI's `codex exec --help` (it runs when `codex`
  is on PATH or `COUNCIL_REAL_CODEX` points at it). Run by hand outside the suite: with a dummy
  key in `OPENAI_API_KEY` only, codex-cli 0.175.0 sends it and OpenAI rejects it as incorrect.
  Without the copy into `CODEX_API_KEY`, no key is sent.
- **Alpha:** a fake `google.colab.ai` module and a fake `agy` that prints only under a TTY.

A live run needs the provider credentials, and these paths have not been run against the live
services.

Alpha and Beta run in parallel threads with only their own prompt. Calls to the same provider are
serialized with a per-provider `flock` (compatible with `flock(1)`). Every prompt passes the secret
blocker before it is sent.

## Safety rails

- **Closed-oven seal**: `seal` records type, permission bits, size, mtime and (strict) inode, device,
  links, owner and ctime of every hold-out entry, and locks files `000` / directories `500`.
  Verification uses `os.lstat` only and never opens a sealed file. Changed atime is a warning, or a
  failure with `fail_on_atime`.
- **Secret blocker**: 20 patterns (Anthropic, OpenAI, Google, AWS, GitHub, Slack and Hugging Face
  tokens, private-key blocks, JWTs, bearer headers, credentials in URLs, EVM private keys, wallet
  mnemonics, Kalshi and CLOB API credentials, generic `*_API_KEY=` style assignments). It scans the
  bundle (sealed paths skipped) and every outgoing prompt; findings are reported redacted.
- **Manifest**: `MANIFEST.sha256` in `sha256sum` format; unlisted files fail; optional cross-check with
  coreutils `sha256sum --check --strict`; the bundle digest is the sha256 of the manifest.
- **Sandbox**: DuckDB opened `read_only` with `memory_limit='2GB'`, `threads=1`, extension
  autoload/autoinstall off, `allowed_directories` limited to the data dirs, external access off,
  configuration locked. SQL must be a single SELECT. Python snippets run in an isolated `-I -B`
  subprocess with rlimits, a scrubbed environment, an AST policy, restricted builtins and a
  PEP 578 audit hook denying writes, sockets and subprocesses. Every run has a timeout.

## Academic rubric

`council/prompts.py` embeds 27 rubric items in five families. `council/citations.py` holds the
50-entry registry reviewers must cite from (DOIs, or a URL for working papers).

| family | anchor literature | audits |
|---|---|---|
| INV | Glosten & Milgrom (1985), Kyle (1985), Ho & Stoll (1981), Avellaneda & Stoikov (2008), Gueant, Lehalle & Fernandez-Tapia (2013), Easley, Lopez de Prado & O'Hara (2012) | inventory risk, adverse selection, markouts, flow toxicity |
| QUE | Cont, Stoikov & Talreja (2010), Moallemi & Yuan (2016), Lo, MacKinlay & Zhang (2002), Huang, Lehalle & Rosenbaum (2015) | queue position, fill realism, Q=10 vs verified Q=0 |
| OVF | Bailey, Borwein, Lopez de Prado & Zhu (2014, 2017), Bailey & Lopez de Prado (2014), White (2000), Hansen (2005), Harvey, Liu & Zhu (2016) | backtest overfitting, deflated Sharpe, PBO, data snooping, pre-registration |
| PMK | Wolfers & Zitzewitz (2004, 2006), Manski (2006), Snowberg & Wolfers (2010), Rothschild & Sethi (2016), Burgi, Deng & Whelan (2025) | prediction-market pricing, favorite-longshot bias, settlement, maker/taker economics |
| CLU | Cameron, Gelbach & Miller (2008, 2011), Petersen (2009), Thompson (2011), Owen (2007), MacKinnon, Nielsen & Webb (2021, 2023), Menzel (2021) | multi-way clustering, cluster bootstrap, few-cluster corrections |

## Assumptions

These are interpretations of the build brief, pending `COUNCIL_SPEC.md`:

1. `settle_cw` is the settlement-marked PnL metric (`backtest_config.pnl_mark = 'settlement'`). The
   brief does not say what "cw" stands for, so the name is used as given.
2. "Move G" is a pre-registered one-sided z statistic computed from `move_g_obs.diff`. The demo
   defines it as strategy-fill adverse-selection cost minus queue-matched placebo; real bundles supply
   their own definition in `metrics.sql`.
3. The queue rule is taken literally: Q = 10, or Q = 0 only when verified with written evidence.
4. The bootstrap needs a recorded integer seed. The referee derives its seeds from the bundle digest.
5. The gate policies and exit codes above are the council's own design; "READ" is used as the report
   name without expanding it.
6. Escalation uses `claude-opus-5-5` at effort `high` with server-side fallbacks enabled.

## Layout

```
council/
  schemas.py          strict review models, JSON Schema, parsing and gate rules
  schema.json         generated: python -m council schema --write
  prompts.py          rubric, gate spec, blind review and escalation prompts
  citations.py        citation registry
  stage0_gates.py     seal guard, secret blocker, manifest, baseline pytest
  duckdb_sandbox.py   read-only reproduction sandbox (SQL and Python)
  metrics.py          deterministic referee and cluster bootstraps
  providers.py        Colab AI / agy / codex / Anthropic backends, flock, parallel runner
  runner.py           pipeline, policies, READ report, CLI
  demo.py             synthetic bundles and stub reviewers for dry runs
  colab_bootstrap.py  Colab setup
notebooks/pm_maker_council.ipynb
tests/test_council.py
```
