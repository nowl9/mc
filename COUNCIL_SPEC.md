# COUNCIL_SPEC.md — pm-maker Adversarial Model Council (Google Colab + VPS)

## 1. Runtime & Auth Constraints
- **Target Environment**: Google Colab ($20/mo Google AI Pro VM) and Ubuntu 24.04 VPS (Python 3.12+, DuckDB, PyArrow, NumPy, pytest). Never load raw multi-GB `.parquet` or `.jsonl.gz` tapes into LLM prompts—pass only target code/diffs, `PRESTATED` specs, `STATE.md` (<=40KB), `GRAVEYARD.md`, and <=100-row synthetic/schema DuckDB samples.
- **Reviewer_Alpha (Google $20 Pro)**: Prefer `from google.colab import ai; ai.generate_text(...)` when inside Colab; auto-fallback to headless subprocess `agy -p` when outside Colab. Role: Full-context repo, `STATE.md`/`GRAVEYARD.md` lineage, and cross-file hold-out leakage auditor.
- **Reviewer_Beta (OpenAI $20 Plus OAuth)**: Headless subprocess via `codex exec --sandbox read-only --ephemeral --output-schema council/schema.json -` (piping prompt via stdin). Role: Fail-closed execution (`startup_unreconciled`, cancel-on-one-sided/stale feed, `flock` 429 protection), fee rounding (Kalshi centicent vs whole-cent, PM-US tiers), and state-machine auditor.
- **Escalation Judge / Synthesizer (Anthropic API)**: Official `anthropic` Python SDK reading `ANTHROPIC_API_KEY` from `google.colab.userdata.get('ANTHROPIC_API_KEY')` with `os.environ` fallback. Default to `claude-sonnet-4-6` on routine disagreements; force `claude-opus-4-6` when `--gate prestate-freeze` or `--gate live-deploy` is passed.
- **Colab OAuth Persistence (`council/colab_bootstrap.py`)**: Provide helper functions using symmetric encryption (`cryptography.fernet` or `gpg` passphrase from Colab `userdata`) to pack/unpack `~/.codex` and `~/.gemini` to an encrypted `.tar.gz.enc` on mounted Google Drive (`/content/drive/MyDrive/...`), strictly refusing to archive `.pem`, `.key`, `.env`, or trading credentials.

## 2. Stage 0 Deterministic Pre-Flight (`council/stage0_gates.py`)
Must run before any LLM call and hard-abort (`sys.exit(1)`) on violation:
1. **Closed-Oven Hold-Out Guard**: Accept a list/glob of sealed 30-day hold-out paths. Permit ONLY `os.stat()` (mtime, byte size). Block and fail if any target file, diff, or sample attempts to open/read sealed hold-out files.
2. **Secret & Privilege Scanner**: Regex-scan all prompt payloads and staged files for private keys (`BEGIN .* PRIVATE KEY`), `.pem`/`.key`/`.env` filenames, bearer tokens (`sk-ant-`, `sk-proj-`), and exchange account identifiers.
3. **Artifact Integrity**: Compute and record `sha256sum` for every inspected `PRESTATED` spec, scorer script, and input sample, plus `git rev-parse HEAD`.

## 3. Blind Parallel Review & Clean-Room DuckDB Sandbox
- Strip all provider names when cross-comparing or escalating (`Reviewer_Alpha`, `Reviewer_Beta`).
- Require strict JSON matching `council/schema.json`:
  - `verdict`: `"PASS" | "FAIL" | "NEEDS_ESCALATION"`
  - `independent_metrics_check`: booleans verifying `uses_settle_cw` (never unweighted per-fill means), `enforces_q10_or_verified_q0` (no fill-on-touch assumptions), `clustered_bootstrap_20k_ci_low_gt_0`, `both_15d_halves_positive`, `move_g_z_lte_neg_1_645`, and `fail_closed_guards_intact`.
  - `epistemic_claims`: array of `{level: "VERIFIED"|"SUPPORTED"|"HYPOTHESIS"|"UNKNOWN", domain, file_line, finding, reproduction_sql_or_py}`.
- **`council/duckdb_sandbox.py`**: Execute any non-empty `reproduction_sql_or_py` snippet in an isolated subprocess / read-only DuckDB connection (`SET memory_limit='2GB'; SET threads=1;`) with a 15-second timeout, attaching execution stdout/stderr to the escalation payload so claims become `VERIFIED` or falsified before synthesis.

## 4. Escalation Logic & Final `READ` Report
- **Zero-API Fast Path**: If Alpha and Beta both return `PASS`, all required `independent_metrics_check` booleans agree, zero `FAIL`/`NEEDS_ESCALATION` flags exist, and `--gate` is `routine`, skip Anthropic API call and emit deterministic `READ` report (`exit 0`).
- **Claude Escalation Path**: Invoke Anthropic Synthesizer with anonymized Alpha + Beta JSONs, DuckDB sandbox execution proofs, and Stage 0 SHA-256 manifest. Output Perplexity-style 3-bucket adjudication (`Where Reviewers Agree`, `Where Reviewers Disagree & Why`, `Unique Discoveries`) with mandatory `Verified / Supported / Hypothesis / Unknown` labels and non-zero exit code on `FAIL`.
## 5. Academic Grounding & Literature Audit Mandates (`council/prompts.py`)
Every reviewer prompt and the Claude Escalation Synthesizer must evaluate `pm-maker` strategies and code against peer-reviewed quantitative finance and market-microstructure standards, explicitly citing relevant literature in `epistemic_claims[].academic_basis` (never fabricating citations; mark `UNKNOWN` if a formal theoretical bound does not exist):

1. **Adverse Selection, Toxicity & Inventory Skew**:
   - Audit spread-quoting, proximity guards, and cross-bracket skew against **Glosten & Milgrom (1985)** (informed vs. uninformed order flow toxicity), **Ho & Stoll (1981)**, and **Avellaneda & Stoikov (2008)** (reservation-price skew and inventory risk near terminal horizon $T \to 0$).
2. **Queue Priority & Adverse Fill Conditioning**:
   - Audit fill simulators against **Cont, Stoikov, & Talreja (2010)** and **Moallemi & Yuan (2017)** (*The Value of Queue Position in Limit Order Books*). Flag any model where passive fill probability is uncorrelated with subsequent adverse price drift ("winner's curse" on fills) or assumes $Q=0$ without verified queue-position telemetry.
3. **Multiple Testing, Selection Bias & False Discovery Control**:
   - Audit candidate discovery, `GRAVEYARD.md` accounting, and OOS pass bars against **Bailey, Borwein, López de Prado, & Zhu (2014)** (*Deflated Sharpe Ratio* / *Pseudo-Mathematics and Financial Charlatanism*) and **Harvey, Liu, & Zhu (2016)**. Flag implicit parameter snooping, post-hoc threshold tuning, or uncounted graveyard trials.
4. **Prediction-Market Microstructure & Binary Settlement Jumps**:
   - Audit fair-value anchors, tick rounding, and fee drag against **Wolfers & Zitzewitz (2004, 2006)**, **Manski (2006)**, and **Berg & Rietz (2018)** (favorite-longshot bias, probability-to-price mapping under transaction costs, and discontinuous binary settlement variance).
5. **Clustered & Dependent Time-Series Inference**:
   - Audit bootstrap and hypothesis tests against **Cameron, Gelbach, & Miller (2011)** (multi-way clustering across correlated contracts/events/dates) and **Politis & Romano (1994)** (stationary block bootstrap for serial dependence). Flag i.i.d. resampling across correlated multi-bracket events as an automatic `FAIL`.
