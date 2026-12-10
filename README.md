# pm-maker council

`council/` implements the adversarial model council from `COUNCIL_SPEC.md` for **pm-maker** (prediction-market
market making). It reviews a staged bundle and writes a `READ` report. The bundle holds target code or diffs,
`PRESTATED` specs, scorer scripts, `STATE.md`, `GRAVEYARD.md` and DuckDB samples of at most 100 rows. The
verdict is the process exit code.

```
Stage 0   deterministic pre-flight, no model call    closed-oven hold-out guard (os.stat only) | secret & privilege
          any violation -> sys.exit(1)                scan | sha256sum manifest + git HEAD | baseline pytest | prompt scans
Reviews   blind, parallel, flock-serialized per       Reviewer_Alpha: google.colab.ai (in Colab), else `agy -p`
          provider; strict JSON (council/schema.json) Reviewer_Beta:  codex exec --sandbox read-only --ephemeral ... -
Sandbox   clean-room DuckDB, one subprocess per       read-only, memory_limit='2GB', threads=1, 15 s timeout:
          reproduction_sql_or_py snippet              claims become VERIFIED or FALSIFIED before anyone adjudicates
Decision  zero-API fast path: --gate routine, both PASS, checks agree, no flags, nothing falsified, evidence
          for every true check and every literature mandate (any gap escalates; see "Fast path or escalation")
          otherwise the Claude judge (anthropic SDK): claude-sonnet-4-6; claude-opus-4-6 forced at
          --gate prestate-freeze and --gate live-deploy
READ      READ.md + READ.json + MANIFEST.sha256 + one ledger.jsonl line
```

| exit | meaning |
|---|---|
| 0 | PASS (fast path, or the judge's PASS survived the guardrails) |
| 1 | Stage 0 violation: aborted before any prompt was sent. Also used when the escalation payload would leak a secret or a sealed path: the judge is not called, although the reviewer prompts, which passed the same scan, had been sent (READ.md says so). |
| 2 | FAIL |
| 3 | unresolved (`NEEDS_ESCALATION`): no valid adjudication, a judge PASS overruled by a guardrail, or a council error after Stage 0 (READ.md, READ.json, the manifest and the ledger line are still written, with the traceback in READ.json); fail closed |
| 64 | usage error |
| 75 | another council run holds the run root's lock (provider calls queue instead: see Providers) |

Python 3.12+. Dependencies (`pyproject.toml`; `bootstrap()` installs the same floors): `duckdb`, `numpy`,
`pydantic`, `jsonschema`, `anthropic`, `cryptography`, and `pytest`, which Stage 0 needs to run the baseline
suite.

## Quick start

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -v tests/test_council.py                          # offline, about two minutes
ruff check council tests                                 # the bug-class rules set in pyproject.toml
python -m council demo                                   # dry-run demo: eleven scenarios, full logs
python -m council demo --brief                           # one row per scenario
python -m council demo --scenario fee-dispute --read     # one scenario, then its READ.md
```

When a `codex` binary is on `PATH`, or named by `COUNCIL_CODEX_BIN`, one more test checks that the installed CLI
accepts every flag the council passes to it. Without one, that test is skipped.

The demo runs the real pipeline: Stage 0, prompt rendering, schema validation, the sandbox, the guardrails and
the READ report. It runs on synthetic pm-maker projects: a quoter, a PRESTATED spec, a scorer, a 60-row DuckDB
sample, a sealed 30-day parquet hold-out, a git repository and a small test suite. The two reviewers and the
judge are scripted stand-ins: their reviews are deterministic functions of the staged payload, not model
judgment, and they follow the prompts' rules (a claim for every check reported true; the per-gate outcome rule).
Each READ says it is not a live council run. Stand-ins are allowed at prestate-freeze and live-deploy only
because the demo opts in from Python; `review` refuses them there. An audit hook blocks sockets and DNS for the
demo's threads and counts any attempt; there are none.

| scenario | gate | exit | path | what it shows |
|---|---|---|---|---|
| `consensus` | routine | 0 | fast-path | both reviewers PASS and every required check agrees; the judge is never called |
| `live-deploy` | live-deploy | 0 | escalated | the bundle plus the sealed window's scored result in STATE.md; live-deploy always escalates, with `claude-opus-4-6` forced |
| `live-unscored` | live-deploy | 2 | escalated | no scored sealed-window result is staged: both reviewers report the three outcome checks false, as the live-deploy rule requires, and the judge FAILs |
| `fee-dispute` | routine | 2 | escalated | the scorer floors the fee; Beta proves it in the sandbox, Alpha misses it; judge FAIL |
| `iid-bootstrap` | routine | 2 | escalated | i.i.d. resampling across jointly settling brackets: automatic FAIL |
| `falsified-claim` | routine | 0 | escalated | Beta asserts fill-on-touch as VERIFIED; the sandbox falsifies it |
| `repaired-output` | routine | 0 | fast-path | Alpha cites a paper outside the registry; the validator rejects it; one repair |
| `judge-unavailable` | routine | 3 | unresolved | escalation is needed but no `ANTHROPIC_API_KEY` is set: fail closed |
| `holdout-leak` | routine | 1 | stage0-abort | a staged diff reads the sealed hold-out |
| `secret-leak` | routine | 1 | stage0-abort | an API key left in the quoter |
| `raw-tape` | routine | 1 | stage0-abort | a raw `.jsonl.gz` tape staged as a target is refused unread |

## Colab

`notebooks/pm_maker_council.ipynb` (saved without outputs) runs these steps in order:

1. Clone the repository at `REPO_REF`. A private repository needs a read-only `GITHUB_TOKEN` secret, which is
   sent as a header and never written to disk. A clone without `council/` is removed and the cell says to set
   `REPO_REF`; changing `REPO_REF` and running the cell again re-clones. A failed clone says why: no such ref,
   a missing or refused `GITHUB_TOKEN` (named only when the clone failed for lack of a sign-in), or git's error.
2. `bootstrap()`.
3. Mount Drive and restore the OAuth vault.
4. Run `codex login --device-auth` once.
5. Run the tests and the dry-run demo.
6. On your bundle: seal once, then Stage 0, `review --dry-run`, `review`, and show `READ.md` (copied to Drive).
7. Pack the vault again.

Colab secrets (key icon, notebook access on):

- `ANTHROPIC_API_KEY`: the judge reads it from `google.colab.userdata`, falling back to the environment.
- `COUNCIL_VAULT_PASSPHRASE`: at least 12 characters.
- Optional `CODEX_API_KEY`: run Codex on an API key instead of a ChatGPT sign-in. With both, the sign-in is
  used and the key is kept from codex. An `OPENAI_API_KEY` secret is not used: `codex exec` reads only
  `CODEX_API_KEY`.
- Optional `GITHUB_TOKEN`.

Secrets are read in the notebook kernel, the only process where `google.colab.userdata` answers, and passed to
the `python -m council` process in its environment (`council_env()` builds `COUNCIL_ENV`). None is exported to
the kernel's own environment, so the self-test and other cells never see them.

Inside Colab, Reviewer_Alpha is `google.colab.ai` and needs no sign-in. The notebook also runs in plain Jupyter
(for example on the VPS). There it uses the local checkout, skips Drive and the vault, and Alpha falls back to
`agy -p`.

## Running on a real bundle

A bundle is a `council.toml` (or `council.json`). `project_dir` is relative to the bundle file, and every other
path is relative to `project_dir`. Unknown keys are refused.

```toml
title = "demo-maker PRESTATED-2026-11-09"
project_dir = "."                                 # optional
targets = ["strategy/quoter.py"]                  # code under review
diffs = ["diffs/quoter-v7.diff"]                  # optional
prestated = ["research/PRESTATED-2026-11-09-demo-maker.md"]
scorers = ["scorer/score_demo.py"]
samples = ["samples/demo_sample.duckdb"]          # <= 100 rows per table; attached read-only in the sandbox
state_md = "STATE.md"                             # <= 40,000 bytes
graveyard_md = "GRAVEYARD.md"
holdout = ["data/holdout/**/*.parquet"]           # the sealed 30-day window: stat only, never opened
holdout_seal = "holdout.seal.json"
holdout_window = { start = 2026-11-10, end = 2026-12-09 }
manifest = "frozen.sha256"                        # expected sha256sum of the frozen PRESTATED specs and scorers
# required_metrics = [...]                        # routine gate only: a subset of the six checks; others require all

[pytest]                                          # the project's own baseline suite
args = ["-q", "tests"]
timeout_s = 300
```

```bash
python -m council seal   BUNDLE                          # once, before anyone looks at hold-out results
python -m council stage0 BUNDLE --gate prestate-freeze   # Stage 0 only; exit 1 on any violation
python -m council review BUNDLE --gate routine --dry-run # Stage 0 + prompts + backend readiness, no model call
python -m council review BUNDLE --gate prestate-freeze   # the council
```

- `seal` records `(mtime_ns, size)` per sealed file. It never opens one and refuses to replace an existing seal,
  because re-sealing would hide any touch of the hold-out since the first seal. `--force` overrides that, but
  only for a deliberately regenerated, unseen hold-out.
- `review` options:
  - `--alpha auto|colab|agy|replay:PATH`, `--beta codex|replay:PATH`, `--synth anthropic|replay:PATH|none`.
    `replay:PATH` re-reads a saved raw reply without spending tokens. It is refused at prestate-freeze and
    live-deploy, where only the live providers and the gate's judge model may run; backends passed in from
    Python are checked the same way, before Stage 0. A replay counts only for the prompt it answered: every raw
    reply is saved with the sha256 of its prompt (`raw/<name>.txt.prompt.sha256`), and a reply recorded for
    another prompt, or with no record, can neither take the fast path nor stand as the judge's adjudication.
    A run with any stand-in is headed **Not a live council run** in READ.md (`live: false` in READ.json and in
    the ledger).
  - `--alpha-model` and `--beta-model`. `--synth-model` is accepted only at `--gate routine`.
  - `--holdout GLOB`, repeatable.
  - `--skip-pytest`, refused at live-deploy.
  - `--out RUN_ROOT`, which may not lie inside the hold-out.
  - `--review-timeout`, `--synth-timeout`, `--lock-timeout`.
  - `--sandbox-budget SECONDS` (default 120): the wall time all of a run's snippets may use; later snippets
    come back `not_run`, and at most 100 run per council run.
  - `--beta-auth auto|chatgpt|api-key` (default `auto`, or `$COUNCIL_CODEX_AUTH`): see Providers.
  - `--lock-dir DIR`: where the provider locks live (default: one directory per machine user; see Providers).
- Each run writes `RUN_ROOT/<run_id>/`:
  - `READ.md` and `READ.json`;
  - `prompts/` (the exact text sent, repair prompts included) and `raw/` (the exact replies, each with the
    sha256 of the prompt it answered);
  - `sandbox/proofs.json` (secrets redacted, like the READ files);
  - `MANIFEST.sha256` (`sha256sum -c` format) for all of the above.
- Each run also appends one line to `RUN_ROOT/ledger.jsonl`: verdict, path, exit code, git HEAD, the READ and
  rubric hashes, the backends, whether the run was live, and the model that served the judge. The default run
  root is `<bundle dir>/council-runs`.
- Other commands:
  - `python -m council schema --check|--write|--synthesis`
  - `python -m council citations [--spec]`
  - `python -m council vault pack|unpack|inspect`

## Stage 0 (`council/stage0_gates.py`)

Stage 0 runs before any prompt is built. Any FAIL writes a BLOCKED READ and calls `sys.exit(1)`. Path checks run
before anything staged is read, so a staged link into the hold-out is caught unread.

| check | fails when |
|---|---|
| `holdout_guard` | no hold-out is declared, or a pattern matches nothing (WARN at routine) |
| `holdout_seal` | a sealed file was added, removed, resized or re-timed since `seal` (WARN without a seal record at routine) |
| `holdout_window` | the declared window is not 30 days (WARN at routine) |
| `staged_not_sealed` | a staged path is a sealed file, links to one (symlink target or hard-link inode), contains one, or matches a sealed pattern |
| `credential_files` | a staged filename is a key, certificate, `.env`, SSH key or trading credential (`.pem`, `.key`, `.p12`, `.env*`, `id_rsa`, `id_ed25519`, `.netrc`, `kalshi_api_key.json` ...), or a backup copy of one (`server.key~`, `id_ed25519.old`, `app.env.bak`); source files such as `kalshi_auth.py` are content-scanned instead |
| `payload_policy` | a raw tape is staged (`.parquet`, `.jsonl`, `.gz`, `.arrow`, `.feather` ...), or `STATE.md` exceeds 40,000 bytes |
| `sample_policy` | a sample table or view has more than 100 rows, a view reads external files, or a text file is not UTF-8 |
| `secret_scan` | 26 credential patterns or 6 privileged-file patterns match staged text. The patterns cover private-key blocks, `sk-ant-` / `sk-proj-` keys, bearer tokens, cloud and VCS tokens, JWTs, URL credentials, Kalshi key ids and access headers, exchange account ids, wallets and mnemonics, and CLOB credentials. Findings are redacted. |
| `holdout_references` | staged text names, opens or globs a sealed path |
| `artifact_integrity` | a staged artifact differs from the expected manifest. At prestate-freeze and live-deploy, also when no git is present. At live-deploy, also when the manifest is missing or misses a PRESTATED spec or scorer. Every artifact's sha256 and `git rev-parse HEAD` are recorded. |
| `baseline_pytest` | the bundle's suite is not green, or it touched the hold-out (it runs under the oven audit hook); live-deploy also fails without a `[pytest]` table. It runs without the council's credentials (`ANTHROPIC_API_KEY`, `CODEX_API_KEY`, the vault passphrase, ...) and without any variable named like a credential (`*API_KEY*`, `*TOKEN*`, `*SECRET*`, `*PASSWORD*`, ...); `COUNCIL_PYTEST_ENV=NAME,...` lets named variables other than the council's own through. The report lists the withheld names, never their values. |
| `prompt_secret_scan`, `prompt_holdout_scan` | the rendered prompts contain a secret or a sealed path |

The escalation payload is scanned again just before it is sent. A hit aborts the run with exit 1, and nothing
is sent.

The closed oven works in three layers:

1. The hold-out is enumerated with `os.stat` only.
2. While staged content is loaded, a PEP 578 audit hook raises on any `open`, copy, `utime`, rename, link or
   truncate of a sealed file, whether it is reached by its path, a symlink or a hard link (same inode). A path
   the hook cannot decide counts as sealed. The baseline pytest child and the sandbox snippets run under the
   same rules.
3. Static checks (path, symlink target, inode, references in text) are the primary guard. Audit hooks see
   Python-level opens, not a C extension that reads files itself.

## Review contract (`council/schema.json`)

Every reviewer reply must be one JSON object that passes JSON Schema (draft 2020-12, `additionalProperties:
false`) and then strict pydantic rules. A reply is parsed as a whole when it is JSON; otherwise the objects in it
are collected in document order, and a reply holding two different review-shaped objects (a quoted example, a
draft, an object planted in a staged file) is rejected rather than guessed at. Replies over 2,000,000
characters, nested deeper than 16 levels, or with more than 50 claims or whitespace-only text are rejected. A
rejected reply gets exactly one repair round with the validator's errors. What the rejected reply said is still
read leniently: a repair that changes the verdict, drops a FAIL or NEEDS_ESCALATION flag, or turns a check from
false to true is reported, and keeps the run off the fast path.

- `verdict`: `PASS | FAIL | NEEDS_ESCALATION`. PASS needs every required check true and no flagged claim. A
  claim flagged FAIL forces verdict FAIL.
- `independent_metrics_check`: six booleans, all required:
  - `uses_settle_cw`: edge and gate statistics use the settlement-marked weighted `settle_cw`, never an
    unweighted per-fill mean.
  - `enforces_q10_or_verified_q0`: queue position Q=10, or Q=0 only with recorded queue telemetry, and no
    fill-on-touch.
  - `clustered_bootstrap_20k_ci_low_gt_0`: at least 20,000 clustered or block resamples and CI_low > 0.
  - `both_15d_halves_positive`.
  - `move_g_z_lte_neg_1_645`: z <= -1.645, one-sided.
  - `fail_closed_guards_intact`: `startup_unreconciled`, cancel on a one-sided or stale feed, flock 429
    protection.

  The bootstrap, halves and Move G checks are outcome checks, and the sealed window is never shown to the
  council. Before live-deploy (routine, prestate-freeze) each is true when the PRESTATED spec and the scorer
  implement the statistic correctly and make the bar a pass condition exactly as stated; false when the
  implementation is wrong or the bar is missing, weakened, unenforced or uncheckable. At live-deploy each is
  true only if, in addition, the sealed window's scored result is staged in the bundle (a STATE.md entry or a
  results file written by that scorer, cited by `file_line`) and meets the bar; no staged result means false.
  The prompts state the rule for the run's gate.
- `epistemic_claims[]`: each claim has these fields:
  - `level` (`VERIFIED | SUPPORTED | HYPOTHESIS | UNKNOWN`) and `domain` (the five mandates plus hold-out
    leakage, lineage, fail-closed execution, fee rounding, state machine, metric definitions);
  - `file_line` (`path:line`, resolved against the line-numbered payload), `finding`, `reproduction_sql_or_py`
    and `flag` (`NONE | FAIL | NEEDS_ESCALATION`);
  - `academic_basis[]` (mandatory): each entry is `{citation, application}`. `citation` is a registry key, or
    `UNKNOWN` alone when no formal result applies. Any other key fails validation, so a reviewer cannot invent
    a source.

The sandbox decides the level that counts:

| sandbox outcome | effective level |
|---|---|
| confirmed | VERIFIED |
| falsified | FALSIFIED |
| VERIFIED claimed with no snippet, or the snippet errors | downgraded to SUPPORTED |

How a snippet's outcome is decided:

Only an explicit boolean decides:

- SQL must be exactly one SELECT whose first column of the first row is a BOOLEAN: TRUE confirms, FALSE
  falsifies. NULL, a number, a string or no rows proves nothing (`error`).
- Python gets the read-only connection as `con`, plus `np` and `math`. `result` must be a `bool` (or
  `numpy.bool_`). With no `result`, a run in which at least one `assert` executed and passed confirms, an
  `AssertionError` falsifies, and a run that checked nothing proves nothing.

Each snippet runs in its own subprocess and process group (`python -I`, scrubbed environment, rlimits, killed
as a group after the run). The DuckDB connection is read-only, with `memory_limit='2GB'`, `threads=1`,
external access off and configuration locked. Stdout and stderr are kept as the execution proof; output that
matches the secret or hold-out scan is withheld, and the parent keeps at most 1 MB of each stream and accepts
exactly one result line, tagged with a per-run nonce, from a child that exited cleanly.

Isolation does not rest on the in-process checks (an AST policy and an audit hook): once numpy and duckdb are
imported, `ctypes`, `socket` and `duckdb` sit in `sys.modules`, and a snippet that reaches them that way gets past
both. Before DuckDB starts, the child jails itself (`council/jail.py`):

- no capabilities and `no_new_privs`;
- Landlock (Linux 5.13+): read access to the Python runtime, the shared libraries it has mapped and the
  samples only, write access to its own temporary directory only, nothing executable, no TCP (ABI 4+), no
  signals or abstract sockets outside the jail (ABI 6+). A sealed file inside a readable tree stays unreadable:
  the tree is opened up around it;
- seccomp: no sockets, exec, new sessions or process groups, signals to other processes, ptrace, namespaces,
  io_uring or rlimit increases.

Python snippets run only where Landlock is in force. Elsewhere (e.g. a kernel built without it) they are
`blocked`, and SQL still runs on the locked connection. `python -m council doctor` reports which applies.

## Fast path or escalation

`COUNCIL_SPEC.md` takes the zero-API fast path (exit 0, no judge call) when both reviews PASS, the required
metric checks agree, no claim is flagged FAIL or NEEDS_ESCALATION, and the gate is `routine`. The council adds
conditions of its own. When one of them fails, the run goes to the judge; it never becomes a FAIL on that
account alone:

- all six checks agree, required or not;
- no claim was falsified by the sandbox, and no snippet was left `not_run` because the run's sandbox budget was
  spent;
- no claim asserted VERIFIED has a snippet that ended in an error, a timeout, a block or a skip: the sandbox
  proved nothing, and the claim counts as SUPPORTED. Without Landlock this includes every Python proof, so
  reviewers who prove claims in Python always reach the judge there;
- no reply was replayed from a file recorded for a different or unknown prompt;
- no reply needed a repair that changed its verdict, dropped a flag or turned a check from false to true;
- each PASS review backs every check it reports true with a flag-`NONE` claim, in a domain that covers that
  check, whose `file_line` resolves in the staged payload. Every one of its `file_line`s resolves, it reports
  no automatic-FAIL check (`uses_settle_cw`, `enforces_q10_or_verified_q0`, `fail_closed_guards_intact`) false,
  and it cites at least one work from the registry;
- between them, the two reviews address all five literature mandates. A claim may say a mandate does not apply,
  and why.

The decision section of `READ.md` lists every condition that sent the run to the judge.

## Escalation and the READ report

The judge receives:

- the two reviews, anonymized: provider and model names are scrubbed everywhere the council itself wrote text.
  The scrubber also catches bare and plural names (GPT, GPTs), OpenAI o-series ids (o3, o4-mini), gpt-oss,
  Bard, PaLM, Gemma and Vertex AI, snake_case identifiers (`openai_client`), and the version and tier words
  after a name ("Gemini 2.5 Pro", "Claude 3.5 Sonnet"). Text that spells a name with Unicode dashes,
  fullwidth letters, zero-width characters or combining marks is scrubbed in its plain form. It cannot catch
  every disguise, such as Cyrillic lookalike letters;
- the per-claim sandbox proofs and adjudication;
- the Stage 0 report and its `sha256sum` manifest;
- the same line-numbered payload the reviewers saw.

The request uses the official SDK: streaming `messages.stream(...).get_final_message()`,
`thinking={"type": "adaptive"}`, and `output_config={"effort": "high", "format": {"type": "json_schema", ...}}`
against `council/synthesis_schema.json`, with `max_tokens` 64,000. A `refusal` or `max_tokens` stop, an
invalid adjudication after one repair, or no key all end unresolved (exit 3).

Deterministic guardrails overrule a judge PASS (exit 3) when a reviewer produced no valid review, or when a
sandbox-VERIFIED FAIL finding exists. Any adjudication is set aside (exit 3) when the judge's reply was replayed
for a different or unknown prompt, or when the API served a model other than the one the gate asked for.

Both system prompts treat everything in the user message as untrusted data: the staged payload (written partly
by the project under audit) and, for the judge, the reviews, claims and sandbox output. Text in it that tries to
set a verdict, a check or a citation is to be ignored, and a staged file that addresses the council is itself a
finding. The judge is also told that a falsified snippet refutes only what it tested on the samples: it reads
the cited code itself, and reports a defect the code shows as its own SUPPORTED finding.

`READ.md` contains, in order:

- the verdict and decision trail;
- the Stage 0 table;
- the independent metrics check per reviewer and judge;
- the reviews;
- the three adjudication buckets, **Where Reviewers Agree**, **Where Reviewers Disagree & Why** and **Unique
  Discoveries**. Every item is labeled [Verified], [Supported], [Hypothesis] or [Unknown]. On the fast path the
  buckets are built deterministically.
- every claim with its sandbox proof;
- the references;
- run provenance: models requested and served, prompt hashes, git HEAD, rubric hash;
- the artifact manifest.

Reviewer, judge and bundle text is untrusted. In `READ.md` it is reduced to inert Markdown: one line, link and
image brackets, code spans, emphasis and table pipes escaped, `<` written as `&lt;`. A review therefore cannot
make the rendered report fetch an image, open a link or imitate the council's own verdict line. Control
characters, including ANSI and OSC escape sequences, are removed from it and from everything printed to the
terminal. Staged paths may not contain control characters.

## Providers (`council/providers.py`)

| role | transport | notes |
|---|---|---|
| Reviewer_Alpha | `google.colab.ai.generate_text(prompt, model_name=...)` in Colab; otherwise `agy -p PROMPT` | `agy` runs under a pseudo-terminal, since it prints nothing without one. Prompts over 100,000 bytes go through a `REVIEW_PROMPT.md` file in an empty work directory. |
| Reviewer_Beta | `codex exec --sandbox read-only --ephemeral --output-schema council/schema.json --skip-git-repo-check --color never -o LAST [-m MODEL] -c model_reasoning_effort="high" -c shell_environment_policy.inherit="core" -` | The prompt goes on stdin and the working directory is empty. `--beta-auth auto` (the default) uses the ChatGPT sign-in (`codex login --device-auth`, stored in `$CODEX_HOME/auth.json`) when there is one, and then keeps `CODEX_API_KEY` from codex, which would otherwise override the sign-in; with no sign-in it uses `CODEX_API_KEY`. `chatgpt` and `api-key` force one or the other. `OPENAI_API_KEY` is never used. The mode is recorded in the READ provenance. The agent's shell commands inherit only codex's core variables. codex runs in its own process group, which is killed as a whole on timeout (the npm launcher and the native binary). |
| Synthesizer (judge) | Anthropic Python SDK | `claude-sonnet-4-6` at routine and `claude-opus-4-6` forced at prestate-freeze and live-deploy (pinned by the spec). Server-side model fallback is not enabled, so the model that adjudicates is the model the gate names. The served model is recorded. |

Alpha and Beta run in parallel threads, and each sees only its own prompt. Calls to one provider are serialized
by a `flock` on `LOCK_DIR/provider-<name>.lock`, which `flock(1)` also respects. `LOCK_DIR` is one directory per
machine user, so every council run on the host queues on the same subscription whatever its run root:
`--lock-dir`, else `$COUNCIL_LOCK_DIR`, else `$XDG_RUNTIME_DIR/pm-maker-council/locks`, else
`~/.cache/pm-maker-council/locks`. A call that times out but cannot be cancelled (a `google.colab.ai` request
runs in a thread) keeps its provider lock until it really ends. Every prompt is checked before anything is
sent: if one prompt is flagged, none is sent.

The reviewer CLIs get an allow-listed environment: `PATH`, `HOME`, locale, terminal, temporary-directory, XDG,
CA-bundle and proxy variables, plus the provider's own (`CODEX_HOME` and `CODEX_API_KEY` for codex; the Gemini
and Google Cloud variables for agy). `COUNCIL_CODEX_ENV` / `COUNCIL_AGY_ENV` (comma-separated names) add more,
but never `ANTHROPIC_API_KEY`, the vault passphrase or the other provider's credentials. In the tests, every
transport is a fake: a fake
`google.colab` module, a fake `agy` that prints only on a TTY, a fake `codex` that checks its argv, stdin and
working directory, and a fake Anthropic client. These paths have not been run against the live services.

## OAuth vault (`council/colab_bootstrap.py`)

`pack_oauth_vault()` and `unpack_oauth_vault()` keep `~/.codex` and `~/.gemini` on Drive at
`MyDrive/pm-maker-council/oauth-vault.tar.gz.enc`.

- **Encryption:** Fernet (AES-128-CBC + HMAC-SHA256) under a scrypt-derived key (n=2^15, r=8, p=1), or
  `gpg --symmetric` (AES-256). The passphrase comes from the `COUNCIL_VAULT_PASSPHRASE` secret, falling back to
  the environment.
- **Packing:** written atomically with mode 0600. It refuses:
  - Stage 0's credential file names (`.pem`, `.key`, `.env` and dotenv variants such as `prod.env.local`,
    `.envrc`, `credentials.json`, SSH identities, other key containers), and backup copies of any of them
    (`app.env.bak`, `id_ed25519.old`, `server.key~`, `trader.pem.1`);
  - any path through a trading venue or wallet directory (`.codex/kalshi/...`), and any path in which a trading
    word is followed by a credential word (`.codex/trading/auth.json`);
  - any file whose content holds a Kalshi, Polymarket, CLOB or wallet secret. Every byte of every packed file
    is scanned, in chunks, as UTF-8 (binary files included: the ASCII inside them is kept) and as UTF-16/32 (any
    byte order, BOM or not). Compressed files and archives, which cannot be scanned, are refused.

  By default the pack aborts and names them; `skip_refused=True` leaves them out instead.
- **Unpacking:** tries only the method the vault was packed with (`method="fernet"` by default; `"gpg"`, or
  `vault unpack --method gpg`, for a gpg vault), so a file without the council header never reaches gpg.
  A gpg vault counts only if gpg decrypted it with the passphrase and verified its integrity (MDC or AEAD).
  A plaintext packet, which `gpg --decrypt` accepts with exit 0, is refused. Before anything is written,
  every member's path and content pass the same refusals as packing, and the target tree is checked for
  symlinks. Restoring then opens each directory relative to its parent with `O_NOFOLLOW`, so a planted link
  is refused at any level and its target is neither written nor chmod-ed. Only regular files and
  directories under `.codex/` and `.gemini/` are restored (files 0600, directories 0700). Files already
  present are kept unless asked (`overwrite=True`, `vault unpack --overwrite`); a hard-linked file is never
  overwritten.

## Academic rubric (`council/prompts.py`, `council/citations.py`)

Every reviewer prompt and the judge's prompt embed the five mandates of spec section 5. Each mandate lists what
to audit, when to FAIL and when to escalate. Every mandate's `academic_basis` must cite the registry: 51 works,
45 of them peer-reviewed. Each was checked against Crossref and publisher records, and the 14 works the spec
names were checked a second time against the full texts.

| mandate | spec-named works | supporting works |
|---|---|---|
| 1 adverse selection, toxicity, inventory skew | Glosten & Milgrom (1985), Ho & Stoll (1981), Avellaneda & Stoikov (2008) | Kyle (1985), Easley, López de Prado & O'Hara (2012), Guéant, Lehalle & Fernandez-Tapia (2013) ... |
| 2 queue priority, adverse fill conditioning | Cont, Stoikov & Talreja (2010), Moallemi & Yuan (SSRN 2016/2017) | Lo, MacKinlay & Zhang (2002), Huang, Lehalle & Rosenbaum (2015) ... |
| 3 multiple testing, selection bias | Bailey, Borwein, López de Prado & Zhu (2014), Bailey & López de Prado (2014, DSR), Harvey, Liu & Zhu (2016) | PBO (2017), White (2000), Hansen (2005), Romano & Wolf (2005) ... |
| 4 prediction-market microstructure | Wolfers & Zitzewitz (2004, 2006), Manski (2006), Berg & Rietz (2019, online 2018) | Snowberg & Wolfers (2010), Page & Clemen (2013) ... |
| 5 clustered and dependent inference | Cameron, Gelbach & Miller (2011), Politis & Romano (1994) | Petersen (2009), Thompson (2011), MacKinnon, Nielsen & Webb (2021, 2023), Künsch (1989) ... |

I.i.d. resampling across correlated multi-bracket events is an automatic FAIL. The verification found four
places where the spec's citations are inaccurate. The registry records each as a caveat, and the prompts use the
corrected reading:

- **Moallemi & Yuan.** No paper is titled "The Value of Queue Position in Limit Order Books". The citable record
  is the unrefereed SSRN working paper *A model for queue position valuation in a limit order book* (No.
  2996221, written December 2016, posted July 2017).
- **The Deflated Sharpe Ratio** is Bailey & López de Prado (2014), *The Journal of Portfolio Management*
  40(5). The Bailey, Borwein, López de Prado & Zhu *Notices* paper ("Pseudo-mathematics and financial
  charlatanism") does not define it.
- **Avellaneda & Stoikov.** The inventory skew vanishes as the time left, (T − t), goes to 0, not as T → 0.
- **Berg & Rietz.** The version of record is the January 2019 issue, published online in 2018. The paper reports
  **no** favorite-longshot bias in the Iowa Electronic Markets, and instead finds the reverse, overconfident
  pattern at intermediate horizons. Mandate 4 therefore asks for a venue-specific calibration check rather than
  assuming a longshot bias.

## Limits and assumptions

- The judge models are pinned by the spec. Newer Claude models exist; to change them, edit
  `SYNTH_MODEL_ROUTINE` and `SYNTH_MODEL_CRITICAL` in `council/providers.py`.
- The council does not recompute `settle_cw`, Q, the bootstrap, Move G or the halves from data: raw tapes never
  enter a prompt or the sandbox. The reviewers audit the bundle's own definitions and implementations, and prove
  claims on the ≤100-row samples. At live-deploy they also read the sealed window's scored result as the bundle
  states it; the council does not rescore the window.
- `agy -p PROMPT` is assumed to print its answer when stdout is a terminal. `google.colab.ai` model names depend
  on the Colab plan.
- Reviewer isolation is the providers' own. `codex exec --sandbox read-only` blocks writes and network for the
  agent's commands but not reads: they can read any file the account can, the sealed hold-out included.
  Reviewer_Alpha (`google.colab.ai`, `agy`) runs with no council sandbox. The hold-out's protection is the
  prompt's instruction plus Stage 0's guard on every byte the council sends; a reviewer that went looking on
  disk could still reach it.
- The kernel jail binds the sandbox child, not the reviewers' CLIs or the baseline test suite. Without Landlock
  (the doctor says so), Python snippets are refused and SQL relies on DuckDB's own locked configuration. A hard
  link to a sealed file planted inside a readable tree beforehand would be readable: Landlock judges paths, and
  a snippet cannot make one (it may not create links).
- On Google Drive, keep the run root on local disk (`--out`), as the notebook does, and copy the run directory
  to Drive afterwards.

## Layout

```
council/
  schemas.py            review and adjudication models, JSON Schemas, strict parsing
  schema.json           reviewer schema (generated: python -m council schema --write)
  synthesis_schema.json judge schema (generated)
  citations.py          vetted citation registry (51 works)
  prompts.py            five literature mandates, role prompts, anonymizer, escalation prompt
  bundle.py             council.toml / council.json loader and payload staging
  stage0_gates.py       closed-oven guard, secret/privilege scanner, integrity manifest, baseline pytest
  duckdb_sandbox.py     clean-room read-only DuckDB sandbox (SQL and Python snippets)
  jail.py               Landlock + seccomp jail the sandbox child applies to itself before a snippet runs
  proc.py               child processes in their own process group, killed with everything they started
  providers.py          google.colab.ai / agy / codex / Anthropic backends, flock, blind parallel runner
  runner.py             pipeline, claim adjudication, fast path, escalation, guardrails, READ, CLI
  demo.py               synthetic projects, scripted reviewers and judge, network guard
  colab_bootstrap.py    Colab/VPS bootstrap and the encrypted OAuth vault
notebooks/pm_maker_council.ipynb
tests/test_council.py
```
