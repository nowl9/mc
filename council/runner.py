"""pm-maker council runner and CLI (COUNCIL_SPEC sections 2-4).

Pipeline, per run:

1. **Stage 0** (no model is called): closed-oven hold-out guard, secret and
   privilege scan of every staged file and of the exact prompts, SHA-256
   manifest plus ``git rev-parse HEAD``, payload policy, baseline pytest. Any
   violation writes a BLOCKED READ and hard-aborts with ``sys.exit(1)``.
2. **Blind parallel reviews**: Reviewer_Alpha (``google.colab.ai``, else
   ``agy -p``) and Reviewer_Beta (``codex exec ... -``) run concurrently, each
   with only its own prompt, each provider serialized by its own ``flock``.
   Every reply is validated against ``council/schema.json`` and the semantic
   rules; an invalid reply gets one repair attempt.
3. **Clean-room sandbox**: every non-empty ``reproduction_sql_or_py`` runs in
   an isolated read-only DuckDB subprocess (2GB, 1 thread, 15 s), so claims
   become VERIFIED or FALSIFIED before anyone adjudicates them.
4. **Zero-API fast path** (routine gate, both PASS, all six checks agree, no
   required check false (an unrequired automatic-FAIL check reported false
   only adds a READ note), every true check backed by a claim whose
   file_line resolves, registry citations and all five literature mandates
   addressed, no FAIL / NEEDS_ESCALATION flag, no falsified claim, no repair
   that changed a verdict, flag or check, no Stage 0 WARN that leaves a PASS
   without its usual backing, the sandbox budget kept) or
   **escalation** to the
   Anthropic judge (claude-sonnet-4-6 for routine, claude-opus-4-6 forced for
   prestate-freeze and live-deploy) with anonymized reviews, sandbox proofs and
   the Stage 0 manifest. Deterministic guardrails can overrule a judge PASS.
5. **READ** report (``READ.md`` + ``READ.json``), ``MANIFEST.sha256`` of the
   run directory, and one line in the append-only ``ledger.jsonl``.

Exit codes: 0 PASS; 1 Stage 0 violation (nothing was sent), or the escalation
payload failed its outbound scan (withheld from the judge; the reviewer prompts
had been sent); 2 FAIL; 3 unresolved (judge unavailable, refused, invalid, or
overruled by a guardrail, or a council error after Stage 0, which still writes
a READ); 64 usage error; 75 another council run holds the lock.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import secrets
import sys
import time
import traceback
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, TextIO

from . import __version__, envguard
from .bundle import Bundle, BundleError, Payload, load_bundle
from .citations import CITATION_KEYS, REGISTRY, bibliography
from .duckdb_sandbox import DuckDBSandbox, SnippetResult
from .prompts import (PROMPT_VERSION, ReviewPrompt, RunContext, anonymize, build_escalation_prompt,
                      build_repair_prompt, build_review_prompt, rubric_sha256)
from .providers import (LIVE_BACKENDS, PROMPT_SIDECAR, SYNTH_MODELS, AnthropicSynthesizer, Backend, CallResult,
                        CodexBackend, FlockLock, LockBusy, ReplayBackend, invoke, is_live, make_alpha_backend,
                        provider_lock_dir, run_parallel, strip_control, synth_model_for)
from .schemas import (AUTO_FAIL_CHECKS, GATES, MANDATE_DOMAINS, MAX_CLAIMS, METRIC_EVIDENCE_DOMAINS,
                      METRIC_FIELDS, REVIEWERS, SCHEMA_VERSION, UNKNOWN_BASIS, Review, Synthesis, reply_occurrences,
                      reviewer_schema, synthesis_schema, validate_review, validate_synthesis)
from .stage0_gates import (WARN, HoldoutGuard, Stage0Report, Stage0Result, create_seal, enforce, git_status_note,
                           redact_secrets, redact_tree, run_stage0, scan_outbound)

EXIT_PASS, EXIT_STAGE0, EXIT_FAIL, EXIT_UNRESOLVED, EXIT_USAGE, EXIT_BUSY = 0, 1, 2, 3, 64, 75
EXIT_MEANING = {EXIT_PASS: "PASS", EXIT_STAGE0: "Stage 0 violation (hard abort, nothing sent)", EXIT_FAIL: "FAIL",
                EXIT_UNRESOLVED: "unresolved NEEDS_ESCALATION", EXIT_USAGE: "usage error",
                EXIT_BUSY: "another council run holds the lock"}
# where a path's exit code means something more specific than EXIT_MEANING says
PATH_MEANING = {"outbound-abort": "outbound scan violation: the escalation payload was withheld from the judge (the "
                                  "reviewer prompts had been sent)",
                "error": "unresolved: council error after Stage 0 (fail closed)",
                "preflight": "preflight only (--dry-run): Stage 0 passed, the prompts were rendered and scanned, and "
                             "no model was called; this is not a verdict"}
SYNTH_ID = "Synthesizer"
CRITICAL_GATES = ("prestate-freeze", "live-deploy")


def exit_meaning(rec: dict) -> str:
    return PATH_MEANING.get(rec.get("path", ""), EXIT_MEANING.get(rec.get("exit_code"), "?"))  # type: ignore[arg-type]


class UsageError(ValueError):
    pass


# =========================================================================== configuration


@dataclass
class CouncilConfig:
    bundle: Path
    gate: str = "routine"
    project_dir: Path | None = None
    out_dir: Path | None = None          # run root; default <bundle dir>/council-runs
    alpha: str = "auto"                  # auto | colab | agy | replay:PATH
    beta: str = "codex"                  # codex | replay:PATH
    synth: str = "anthropic"             # anthropic | replay:PATH | none
    alpha_model: str | None = None
    beta_model: str | None = None
    synth_model: str | None = None       # routine gate only; prestate-freeze / live-deploy force Opus
    preflight_only: bool = False         # --dry-run: Stage 0 + prompts + backend check, no model call
    skip_pytest: bool = False
    extra_holdout: list[str] = field(default_factory=list)
    seal_tolerance_ns: int = 0
    review_timeout_s: float = 1800.0
    synth_timeout_s: float = 1800.0
    lock_timeout_s: float | None = 3600.0
    sandbox_overrides: dict = field(default_factory=dict)
    sandbox_workers: int = 2
    sandbox_budget_s: float = 120.0      # wall time for all snippets of a run; snippets past it are not run
    max_snippets: int = 2 * MAX_CLAIMS
    lock_dir: Path | None = None         # provider locks; default: one directory per machine user
    beta_auth: str | None = None         # codex: auto | chatgpt | api-key (default: $COUNCIL_CODEX_AUTH or auto)
    agy_executable: str = "agy"
    codex_executable: str = "codex"
    label: str = ""                      # shown in the READ header, e.g. "DEMO (stub reviewers)"
    run_id: str | None = None
    allow_test_backends: bool = False    # stubs or replays at prestate-freeze / live-deploy: tests and the demo only

    def validate(self) -> None:
        if self.gate not in GATES:
            raise UsageError(f"--gate must be one of {', '.join(GATES)}")
        if self.synth_model and self.gate != "routine":
            raise UsageError(f"--synth-model is not allowed at --gate {self.gate}: COUNCIL_SPEC forces "
                             f"{synth_model_for(self.gate)}")
        if self.skip_pytest and self.gate == "live-deploy":
            raise UsageError("--skip-pytest is not allowed at --gate live-deploy")
        for name, value, kinds in (("alpha", self.alpha, ("auto", "colab", "agy")), ("beta", self.beta, ("codex",)),
                                   ("synth", self.synth, ("anthropic", "none"))):
            if value not in kinds and not value.startswith("replay:"):
                raise UsageError(f"--{name} must be one of {', '.join(kinds)} or replay:PATH (got {value!r})")
            if value.startswith("replay:") and self.gate in CRITICAL_GATES and not self.allow_test_backends:
                raise UsageError(f"--{name} replay:PATH is not allowed at --gate {self.gate}: COUNCIL_SPEC requires "
                                 f"the live reviewers and {synth_model_for(self.gate)} there")
        if self.beta_auth is not None and self.beta_auth not in CodexBackend.AUTH_MODES:
            raise UsageError(f"--beta-auth must be one of {', '.join(CodexBackend.AUTH_MODES)}")
        if not (0 < self.sandbox_budget_s <= 3600):
            raise UsageError("--sandbox-budget must be between 0 and 3600 seconds")
        if not (0 <= self.max_snippets <= 2 * MAX_CLAIMS):
            raise UsageError(f"max_snippets must be between 0 and {2 * MAX_CLAIMS}")


def _replay(spec: str, name: str) -> ReplayBackend:
    return ReplayBackend(Path(spec.split(":", 1)[1]).expanduser(), name=name)


def live_backend_problems(gate: str, backends: dict[str, Backend | None]) -> list[str]:
    """Why ``backends`` are not the live council COUNCIL_SPEC requires at ``gate`` (empty: they are). A missing
    judge is allowed: the run then ends unresolved (exit 3), never PASS."""
    problems = []
    for rid in REVIEWERS:
        b = backends.get(rid)
        if not is_live(rid, b):
            problems.append(f"{rid} must be {' or '.join(c.__name__ for c in LIVE_BACKENDS[rid])}, not "
                            f"{b.describe() if b is not None else 'none'}")
    synth = backends.get(SYNTH_ID)
    if synth is not None:
        if not is_live(SYNTH_ID, synth):
            problems.append(f"the judge must be AnthropicSynthesizer, not {synth.describe()}")
        elif synth.model != synth_model_for(gate):
            problems.append(f"the judge must run {synth_model_for(gate)} at --gate {gate}, not {synth.model}")
    return problems


def replay_mismatches(calls: list[CallResult], who: str) -> list[str]:
    """Replayed replies that cannot be tied to the prompt this run sent (a reply recorded for other code)."""
    out = []
    for c in calls:
        meta = c.meta or {}
        if meta.get("transport") == "replay" and meta.get("prompt_matches") is not True:
            why = ("an unknown prompt (no recorded prompt sha256)" if meta.get("prompt_matches") is None
                   else "a different prompt than this run sent")
            out.append(f"{who}'s reply was replayed from {meta.get('path')}, recorded for {why}")
    return out


def served_model_problems(calls: list[CallResult], synth: Backend | None) -> list[str]:
    """The judge must be the model this gate asked for: a served model that differs is not an adjudication."""
    if not isinstance(synth, AnthropicSynthesizer):
        return []
    out = []
    for c in calls:
        served = (c.meta or {}).get("served_model")
        if c.ok and served and not str(served).startswith(str(synth.model)):
            out.append(f"the judge call asked for {synth.model} but was served {served}")
    return out


def default_backends(cfg: CouncilConfig) -> dict[str, Backend | None]:
    alpha = (_replay(cfg.alpha, "replay-alpha") if cfg.alpha.startswith("replay:")
             else make_alpha_backend(cfg.alpha, model=cfg.alpha_model, agy_executable=cfg.agy_executable))
    beta = (_replay(cfg.beta, "replay-beta") if cfg.beta.startswith("replay:")
            else CodexBackend(cfg.codex_executable, model=cfg.beta_model, auth=cfg.beta_auth))
    if cfg.synth == "none":
        synth: Backend | None = None
    elif cfg.synth.startswith("replay:"):
        synth = _replay(cfg.synth, "replay-synth")
    else:
        synth = AnthropicSynthesizer(cfg.synth_model if (cfg.synth_model and cfg.gate == "routine")
                                     else synth_model_for(cfg.gate))
    return {"Reviewer_Alpha": alpha, "Reviewer_Beta": beta, SYNTH_ID: synth}


# =========================================================================== small helpers


class Console:
    def __init__(self, out: TextIO | None = None, quiet: bool = False):
        self.out = out or sys.stdout
        self.quiet = quiet

    def __call__(self, line: str = "") -> None:
        if not self.quiet:                # model and bundle text may be echoed: never let it drive the terminal,
            print(strip_control(redact_secrets(line)), file=self.out, flush=True)   # and never echo a secret

    def section(self, title: str) -> None:
        self(f"\n== {title} " + "=" * max(3, 74 - len(title)))


def _utc(now: dt.datetime | None = None) -> str:
    return (now or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", errors="backslashreplace")   # a lone surrogate cannot crash a write
    os.replace(tmp, path)
    return path


def _write_raw(path: Path, call: CallResult) -> None:
    """A provider's raw reply, plus the sha256 of the prompt it answered (what a later replay is checked against)."""
    _write(path, call.text if call.ok else f"[provider error] {call.error}\n")
    _write(path.with_name(path.name + PROMPT_SIDECAR), f"{call.prompt_sha256}  prompt answered by {path.name}\n")


def _short(text: str, n: int = 160) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


# =========================================================================== claims adjudication


_FILE_LINE = re.compile(r"^\s*(?P<path>[^:\s][^:]*?)\s*:\s*L?(?P<a>\d+)(?:\s*[-–]\s*L?(?P<b>\d+))?\s*$")


def resolve_file_line(ref: str, payload: Payload) -> str:
    """resolved | out_of_range | unresolved (not a staged file) | unparsed | n/a (empty)."""
    if not ref or not ref.strip():
        return "n/a"
    m = _FILE_LINE.match(ref)
    if not m:
        return "unparsed"
    path = m["path"].strip().removeprefix("./")
    f = payload.file(path)
    if f is None:
        return "unresolved"
    n = len(f.text.splitlines())
    a, b = int(m["a"]), int(m["b"] or m["a"])
    return "resolved" if 1 <= a <= b <= n else "out_of_range"


@dataclass
class ClaimRecord:
    reviewer: str
    index: int
    level_claimed: str
    level_effective: str          # VERIFIED | SUPPORTED | HYPOTHESIS | UNKNOWN | FALSIFIED
    flag: str
    domain: str
    file_line: str
    file_line_status: str
    finding: str
    academic_basis: list[dict]
    snippet: str
    sandbox: dict | None          # SnippetResult.to_dict(), None when no snippet was supplied
    note: str = ""

    @property
    def sandbox_status(self) -> str:
        return (self.sandbox or {}).get("status", "none")

    def to_dict(self) -> dict:
        return asdict(self)

    def for_judge(self) -> dict:
        sb = self.sandbox or {}
        return {
            "reviewer": self.reviewer, "claim": self.index, "level_claimed": self.level_claimed,
            "level_after_sandbox": self.level_effective, "flag": self.flag, "domain": self.domain,
            "file_line": self.file_line, "file_line_status": self.file_line_status, "finding": self.finding,
            "reproduction_sql_or_py": self.snippet,
            "sandbox": None if not self.sandbox else {
                k: sb.get(k) for k in ("status", "language", "detail", "value", "columns", "rows", "stdout",
                                       "stderr", "elapsed_s", "settings", "code_sha256")},
            "note": self.note,
        }


def adjudicate_claim(reviewer: str, index: int, claim: Any, result: SnippetResult | None,
                     payload: Payload) -> ClaimRecord:
    """Deterministic: a confirming snippet makes the claim VERIFIED, a falsifying one FALSIFIED; a VERIFIED claim
    without a decisive snippet drops to SUPPORTED."""
    level = claim.level
    note = ""
    status = result.status if result is not None else "skipped"
    if status == "confirmed":
        effective = "VERIFIED"
        if level != "VERIFIED":
            note = f"claimed {level}; the sandbox confirmed it"
    elif status == "falsified":
        effective = "FALSIFIED"
        note = "the reproduction snippet falsified the claim on the sample data"
    else:
        effective = "SUPPORTED" if level == "VERIFIED" else level
        if level == "VERIFIED":
            note = ("claimed VERIFIED without a reproduction snippet: downgraded to SUPPORTED" if status == "skipped"
                    else f"claimed VERIFIED but the snippet ended '{status}': downgraded to SUPPORTED")
    return ClaimRecord(
        reviewer=reviewer, index=index, level_claimed=level, level_effective=effective, flag=claim.flag,
        domain=claim.domain, file_line=claim.file_line, file_line_status=resolve_file_line(claim.file_line, payload),
        finding=claim.finding, academic_basis=[b.model_dump() for b in claim.academic_basis],
        snippet=claim.reproduction_sql_or_py,
        sandbox=None if result is None or status == "skipped" else result.to_dict(), note=note)


# =========================================================================== reviewer outcomes


@dataclass
class ReviewerOutcome:
    reviewer: str
    status: str                   # valid | invalid | error
    review: Review | None = None
    data: dict | None = None
    errors: list[str] = field(default_factory=list)
    calls: list[CallResult] = field(default_factory=list)
    repaired: bool = False
    repair_changes: list[str] = field(default_factory=list)   # what the repair changed against the rejected reply

    def to_dict(self) -> dict:
        return {"reviewer": self.reviewer, "status": self.status, "repaired": self.repaired,
                "repair_changes": self.repair_changes,
                "errors": self.errors[:40], "review": self.data if self.status == "valid" else None,
                "calls": [c.to_dict() for c in self.calls]}


def repair_changes(rejected_text: str, repaired: Review, repaired_text: str) -> list[str]:
    """What a repair changed that matters for the verdict, against the rejected reply read leniently.

    A repair exists to fix the form of a reply (a citation key, a missing field), not its findings. A changed
    verdict, a FAIL / NEEDS_ESCALATION flag that disappeared, or a metric check that went from false to true is
    reported here, and keeps the run off the fast path. Both replies are read the same way (key and value in JSON,
    JSON inside envelopes, a Python dict, YAML or Markdown; "verdict is X" phrasings in any case), and a reading
    the repair kept word for word (a finding that quotes an earlier council's "Verdict: FAIL") cancels out; one it
    dropped or reworded does not. An upper-case FAIL / NEEDS_ESCALATION said more often before the repair than
    after counts too (a Markdown table cell or prose names no verdict or flag). Lower-case prose with no verdict
    key ("my verdict would be fail") is not read."""
    first, second = reply_occurrences(rejected_text), reply_occurrences(repaired_text)

    def dropped(kind: str) -> list[str]:
        kept = Counter(second[kind])
        left = []
        for o in first[kind]:
            if kept[o] > 0:
                kept[o] -= 1
            else:
                left.append(o[0])
        return left

    out: list[str] = []
    said = sorted({v for v, _ in first["verdict"]})
    if any(v != repaired.verdict for v in dropped("verdict")):
        out.append(f"the repair changed the verdict ({'/'.join(said)} -> {repaired.verdict})")
    counts, gone = repaired.flag_counts(), Counter(dropped("flag"))
    for f in ("FAIL", "NEEDS_ESCALATION"):
        before = sum(1 for v, _ in first["flag"] if v == f)
        kept = max(counts[f], before - gone[f])
        if before > kept:
            out.append(f"the repair dropped {before - kept} {f} flag(s)")
    now = repaired.independent_metrics_check.as_dict()
    flipped = sorted({v.split("=")[0] for v in dropped("metric")
                      if v.endswith("=false") and now.get(v.split("=")[0])})
    if flipped:
        out.append("the repair turned " + ", ".join(flipped) + " from false to true")
    if not out:
        before, after = Counter(v for v, _ in first["token"]), Counter(v for v, _ in second["token"])
        for f in ("FAIL", "NEEDS_ESCALATION"):
            if before[f] > after[f]:
                out.append(f"the rejected reply said {f} {before[f] - after[f]} more time(s) than its repair (a "
                           "table cell, a code span or prose the council reads as no verdict or flag)")
    return out


def stage0_fast_path_warnings(report: Stage0Report) -> list[str]:
    """Stage 0 WARNs that leave a two-reviewer PASS without its usual backing: no closed-oven guard, no git HEAD
    or no comparison of the staged files with it, a hold-out window other than 30 days, a green baseline suite the
    tripwire could not fully watch or that could have read the council's keys. A dirty working tree alone is not
    one of them: the per-file hashes pin the reviewed code, and routine reviews of uncommitted work are the common
    case; but the reviewers must have been told which files differ (:func:`council.stage0_gates.git_status_note`
    names them), so git must have compared every staged file (``git_compared``: none outside the repository)."""
    out = []
    for c in report.checks:
        if c.status != WARN:
            continue
        if c.name == "artifact_integrity" and (c.data or {}).get("git_compared"):
            continue
        out.append(f"Stage 0 {c.name} WARN: {c.detail}")
    return out


def fast_path_blockers(gate: str, outcomes: dict[str, ReviewerOutcome], claims: list[ClaimRecord],
                       required: tuple[str, ...], stage0_warnings: list[str] | tuple[str, ...] = ()) -> list[str]:
    """Why the zero-API fast path does not apply (empty list = it applies)."""
    reasons: list[str] = []
    if gate != "routine":
        reasons.append(f"gate {gate}: always escalates to {synth_model_for(gate)}")
    reasons += list(stage0_warnings)
    valid = {rid: o.review for rid, o in outcomes.items() if o.review is not None}
    for rid in REVIEWERS:
        o = outcomes.get(rid)
        reasons += replay_mismatches(o.calls, rid) if o is not None else []
        if o is None or o.review is None:
            reasons.append(f"{rid} produced no valid review ({o.status if o else 'missing'})")
        elif o.review.verdict != "PASS":
            reasons.append(f"{rid} verdict {o.review.verdict}")
    if len(valid) == len(REVIEWERS):
        a, b = (valid[rid].independent_metrics_check.as_dict() for rid in REVIEWERS)
        diff = [k for k in required if a[k] != b[k]]
        if diff:
            reasons.append("required metric checks disagree: " + ", ".join(diff))
        rest = [k for k in METRIC_FIELDS if k not in required and a[k] != b[k]]
        if rest:  # the fast path needs agreement on all six, not only on the bundle's required set
            reasons.append("metric checks outside the required set disagree: " + ", ".join(rest))
    for rid in REVIEWERS:
        o = outcomes.get(rid)
        if o is not None and o.repair_changes:
            reasons += [f"{rid}: {change}" for change in o.repair_changes]
    flagged = [c for c in claims if c.flag in ("FAIL", "NEEDS_ESCALATION")]
    if flagged:
        counts = {f: sum(1 for c in flagged if c.flag == f) for f in ("FAIL", "NEEDS_ESCALATION")}
        reasons.append("flagged claims: " + ", ".join(f"{n} {f}" for f, n in counts.items() if n))
    falsified = [c for c in claims if c.level_effective == "FALSIFIED"]
    if falsified:
        reasons.append(f"{len(falsified)} claim(s) falsified by the sandbox")
    unrun = [c for c in claims if c.sandbox_status == "not_run"]
    if unrun:
        reasons.append(f"{len(unrun)} snippet(s) not run: the sandbox budget for this run was spent")
    unproven = [c for c in claims if c.level_claimed == "VERIFIED" and c.sandbox_status in UNPROVEN_STATUSES]
    if unproven:  # the reviewer asserted a proof the sandbox could not run: the judge weighs what is left
        reasons.append(f"{len(unproven)} claim(s) asserted VERIFIED but the sandbox proved nothing ("
                       + ", ".join(f"{c.reviewer}#{c.index} {c.sandbox_status}" for c in unproven[:8]) + ")")
    reasons += evidence_gaps(outcomes, claims)
    return reasons


_UNRESOLVED_LINES = ("unresolved", "out_of_range", "unparsed")
UNPROVEN_STATUSES = ("error", "timeout", "blocked", "skipped")   # a snippet ran into these: no proof either way


def evidence_gaps(outcomes: dict[str, ReviewerOutcome], claims: list[ClaimRecord]) -> list[str]:
    """What a PASS review leaves unbacked (the fast path needs none of these; the judge weighs them otherwise):

    - a claim whose file_line does not resolve to a staged file and line;
    - a check reported true without a flag-NONE claim, in a domain that covers it, whose file_line resolves
      (the prompt asks for exactly that claim for every true check);
    - no citation from the registry at all (UNKNOWN only);
    - with both reviews PASS: a literature mandate (COUNCIL_SPEC section 5) that no claim addresses."""
    out: list[str] = []
    passing = [rid for rid in REVIEWERS
               if outcomes.get(rid) is not None and outcomes[rid].review is not None
               and outcomes[rid].review.verdict == "PASS"]
    for rid in passing:
        review = outcomes[rid].review
        assert review is not None
        mine = [c for c in claims if c.reviewer == rid]
        bad = [c for c in mine if c.file_line_status in _UNRESOLVED_LINES]
        if bad:
            out.append(f"{rid}: {len(bad)} claim(s) cite a file_line that does not resolve in the staged payload ("
                       + ", ".join(f"#{c.index} {c.file_line_status}" for c in bad[:8]) + ")")
        checks = review.independent_metrics_check.as_dict()
        unbacked = [k for k in METRIC_FIELDS if checks[k] and not any(
            c.flag == "NONE" and c.domain in METRIC_EVIDENCE_DOMAINS[k] and c.file_line_status == "resolved"
            for c in mine)]
        if unbacked:
            out.append(f"{rid} reports true, without a flag-NONE claim whose file_line resolves in a domain that "
                       "covers the check: " + ", ".join(unbacked))
        if not {b["citation"] for c in mine for b in c.academic_basis} - {UNKNOWN_BASIS}:
            out.append(f"{rid}: the PASS cites no work from the citation registry (UNKNOWN only)")
    if len(passing) == len(REVIEWERS):
        covered = {c.domain for c in claims if c.reviewer in passing}
        missing = [d for d in MANDATE_DOMAINS if d not in covered]
        if missing:
            out.append("no claim addresses literature mandate(s) "
                       + ", ".join(f"{MANDATE_DOMAINS.index(d) + 1} ({d})" for d in missing))
    return out


def judge_guardrails(synthesis: Synthesis, outcomes: dict[str, ReviewerOutcome], claims: list[ClaimRecord]) -> list[str]:
    """Deterministic checks that can overrule a judge PASS (fail closed)."""
    problems: list[str] = []
    if synthesis.verdict == "PASS":
        missing = [rid for rid in REVIEWERS if outcomes.get(rid) is None or outcomes[rid].review is None]
        if missing:
            problems.append("judge PASS without a valid review from " + ", ".join(missing))
        upheld = [c for c in claims if c.flag == "FAIL" and c.level_effective == "VERIFIED"]
        if upheld:
            problems.append(f"judge PASS contradicts {len(upheld)} sandbox-VERIFIED FAIL finding(s): "
                            + "; ".join(f"{c.reviewer}#{c.index}" for c in upheld))
    return problems


# =========================================================================== deterministic buckets


def unrequired_false_notes(outcomes: dict[str, ReviewerOutcome], required: tuple[str, ...]) -> list[str]:
    """READ notes, never fast-path blockers: a PASS review that reports an automatic-FAIL check false which the
    bundle does not require. A PASS carries no FAIL flag, so the reviewer found no such defect, only no evidence:
    the verdict does not rest on the check, and nothing in the run establishes it either."""
    notes: list[str] = []
    for rid in REVIEWERS:
        o = outcomes.get(rid)
        if o is None or o.review is None or o.review.verdict != "PASS":
            continue
        checks = o.review.independent_metrics_check.as_dict()
        off = [k for k in AUTO_FAIL_CHECKS if not checks[k] and k not in required]
        if off:
            notes.append(f"{rid} reports {', '.join(off)} false and flags no defect: this bundle does not require "
                         f"{'that check' if len(off) == 1 else 'those checks'}, so the PASS does not rest on "
                         f"{'it' if len(off) == 1 else 'them'}, but this run does not establish "
                         f"{'it' if len(off) == 1 else 'them'} either")
    return notes


def deterministic_buckets(outcomes: dict[str, ReviewerOutcome], claims: list[ClaimRecord],
                          required: tuple[str, ...]) -> dict[str, list[dict]]:
    """Three buckets built without a model (fast path, unresolved runs). Labels: the claims' effective levels."""
    agree: list[dict] = []
    disagree: list[dict] = []
    unique: list[dict] = []
    valid = {rid: o.review for rid, o in outcomes.items() if o.review is not None}
    if len(valid) == len(REVIEWERS):
        ma, mb = (valid[rid].independent_metrics_check.as_dict() for rid in REVIEWERS)
        both_true = [k for k in METRIC_FIELDS if ma[k] and mb[k]]
        if both_true:
            agree.append({"label": "SUPPORTED", "domain": "metrics_definition",
                          "statement": "Both reviewers independently judged true: " + ", ".join(both_true) + ".",
                          "evidence": "independent_metrics_check of each review", "academic_basis": []})
        for k in METRIC_FIELDS:
            if ma[k] != mb[k]:
                disagree.append({"label": "UNKNOWN", "domain": "metrics_definition", "topic": k,
                                 "reviewer_alpha_position": str(ma[k]).lower(),
                                 "reviewer_beta_position": str(mb[k]).lower(),
                                 "why_they_differ": "independent judgements differ",
                                 "resolution": ("required for this bundle: unresolved without the judge" if k in
                                                required else "not required for this bundle"),
                                 "academic_basis": []})
        va, vb = (valid[rid].verdict for rid in REVIEWERS)
        if va == vb:
            agree.append({"label": "SUPPORTED", "domain": "other", "statement": f"Both reviewers' verdict: {va}.",
                          "evidence": "the two blind reviews", "academic_basis": []})
        else:
            disagree.append({"label": "UNKNOWN", "domain": "other", "topic": "verdict",
                             "reviewer_alpha_position": va, "reviewer_beta_position": vb,
                             "why_they_differ": "see the flagged claims below",
                             "resolution": "unresolved without the judge", "academic_basis": []})
    rank = {"VERIFIED": 3, "SUPPORTED": 2, "HYPOTHESIS": 1, "UNKNOWN": 0}
    by_domain: dict[str, dict[str, list[ClaimRecord]]] = {}
    for c in claims:
        by_domain.setdefault(c.domain, {}).setdefault(c.reviewer, []).append(c)
    for domain, per in by_domain.items():
        cs = [c for rid in REVIEWERS for c in per.get(rid, [])]
        clean = all(c.flag == "NONE" and c.level_effective != "FALSIFIED" for c in cs)
        if len(per) == len(REVIEWERS) and clean:
            basis: dict[str, dict] = {}
            for c in cs:
                for b in c.academic_basis:
                    basis.setdefault(b["citation"], b)
            agree.append({
                "label": min((c.level_effective for c in cs), key=lambda lv: rank[lv]), "domain": domain,
                "statement": "Both reviewers examined this domain and flagged no defect. " + " | ".join(
                    f"{c.reviewer}: {_short(c.finding, 240)}" for c in cs),
                "evidence": "; ".join(c.file_line for c in cs if c.file_line) or "(no file_line)",
                "academic_basis": list(basis.values())})
            continue
        for c in cs:
            unique.append({
                "label": c.level_effective if c.level_effective != "FALSIFIED" else "UNKNOWN", "domain": c.domain,
                "reviewer": c.reviewer, "finding": c.finding,
                "assessment": (f"flag {c.flag}; {c.level_claimed} -> {c.level_effective}; sandbox {c.sandbox_status}"
                               + (f"; {c.note}" if c.note else "")),
                "academic_basis": c.academic_basis})
    # COUNCIL_SPEC section 3: provider names are stripped when the reviews are cross-compared, judge or no judge
    return anonymize({"where_reviewers_agree": agree, "where_reviewers_disagree": disagree,
                      "unique_discoveries": unique})


# =========================================================================== result


@dataclass
class CouncilResult:
    exit_code: int
    verdict: str                 # PASS | FAIL | NEEDS_ESCALATION | BLOCKED | PREFLIGHT
    path: str                    # fast-path | escalated | unresolved | stage0-abort | outbound-abort | preflight
    run_dir: Path | None
    record: dict

    @property
    def read_md(self) -> Path | None:
        return self.run_dir / "READ.md" if self.run_dir else None


# =========================================================================== the pipeline


def run_council(cfg: CouncilConfig, *, backends: dict[str, Backend | None] | None = None,
                out: TextIO | None = None, quiet: bool = False) -> CouncilResult:
    """Run one council review. Stage 0 violations raise ``SystemExit(1)`` (COUNCIL_SPEC section 2)."""
    say = Console(out, quiet)
    cfg.validate()
    try:
        bundle = load_bundle(cfg.bundle, project_dir=cfg.project_dir, extra_holdout=cfg.extra_holdout)
    except BundleError as exc:
        raise UsageError(str(exc)) from exc
    run_root = Path(cfg.out_dir).expanduser().absolute() if cfg.out_dir else bundle.config_path.parent / "council-runs"
    why = HoldoutGuard(bundle.holdout, bundle.project_dir).inside_oven(run_root)   # stat-only probe
    if why:
        raise UsageError(f"refusing to write council runs into the sealed hold-out: {run_root} {why}")
    run_id = cfg.run_id or new_run_id()
    run_dir = run_root / run_id
    lock = FlockLock(run_root / "council.lock", blocking=False)
    try:
        lock.acquire()
    except LockBusy:
        say(f"another council run holds {run_root / 'council.lock'} (exit {EXIT_BUSY})")
        return CouncilResult(EXIT_BUSY, "BUSY", "busy", None, {})
    try:
        return _pipeline(cfg, bundle, run_root, run_dir, run_id, backends, say)
    finally:
        lock.release()


def _pipeline(cfg: CouncilConfig, bundle: Bundle, run_root: Path, run_dir: Path, run_id: str,
              injected: dict[str, Backend | None] | None, say: Console) -> CouncilResult:
    """The pipeline, guarded: a crash after Stage 0 (a prompt may have gone out) still writes READ, READ.json,
    MANIFEST and a ledger line, and ends unresolved (exit 3). Usage errors and sys.exit propagate."""
    state: dict[str, Any] = {"sent": []}
    try:
        return _pipeline_body(cfg, bundle, run_root, run_dir, run_id, injected, say, state)
    except UsageError:
        raise
    except Exception as exc:
        if not state.get("after_stage0"):
            raise
        return _crashed(state, exc, run_root, run_dir, say)


def _crashed(state: dict, exc: BaseException, run_root: Path, run_dir: Path, say: Console) -> CouncilResult:
    rec = state["rec"]
    kind = type(exc).__name__
    say(f"  COUNCIL ERROR after Stage 0: {kind}: {_short(strip_control(str(exc)), 300)}")
    rec["error"] = {"type": kind, "message": strip_control(str(exc))[:4000],
                    "traceback": strip_control("".join(traceback.format_exception(exc)))[-20000:]}
    sent = state["sent"]
    buckets = None
    if state.get("outcomes") is not None and state.get("claims") is not None:
        try:
            buckets = deterministic_buckets(state["outcomes"], state["claims"], state["required"])
        except Exception:  # noqa: BLE001 - the report must still be written
            buckets = None
    rec.update(verdict="NEEDS_ESCALATION", path="error", exit_code=EXIT_UNRESOLVED, buckets=buckets,
               decision=[f"council error after Stage 0 ({kind}: {_short(str(exc), 400)}); no verdict was reached "
                         "(fail closed)",
                         "sent before the error: " + (", ".join(sent) if sent else "nothing")])
    rec.setdefault("synthesis", None)
    try:
        return _finish(rec, run_root, run_dir, say, state["t_start"])
    except Exception as again:  # noqa: BLE001 - last resort: a plain, ASCII-only record
        rec["error"]["finish_error"] = f"{type(again).__name__}: {again}"[:2000]
        run_dir.mkdir(parents=True, exist_ok=True)
        body = json.dumps(rec, indent=1, ensure_ascii=True, default=str)
        _write(run_dir / "READ.json", body)
        _write(run_dir / "READ.md", f"# READ: council error\n\n**Verdict: NEEDS_ESCALATION** (exit {EXIT_UNRESOLVED}: "
               f"{PATH_MEANING['error']}); path: `error`\n\n- {kind} after Stage 0; the full report could not be "
               "rendered (see READ.json)\n")
        with open(run_root / "ledger.jsonl", "a", encoding="utf-8", errors="backslashreplace") as fh:
            fh.write(json.dumps({"run_id": rec.get("run_id"), "finished_utc": _utc(), "gate": rec.get("gate"),
                                 "verdict": "NEEDS_ESCALATION", "path": "error", "exit_code": EXIT_UNRESOLVED,
                                 "error": kind}, ensure_ascii=True) + "\n")
        return CouncilResult(EXIT_UNRESOLVED, "NEEDS_ESCALATION", "error", run_dir, rec)


def _context(bundle: Bundle, gate: str, required: tuple[str, ...], manifest: dict) -> RunContext:
    git = manifest.get("git") or {}
    summary = manifest.get("holdout_summary") or {}
    head = git.get("head")
    return RunContext(title=bundle.title, gate=gate, required=required, git_head=head,
                      git_status=git_status_note(git),
                      holdout_files=int(summary.get("files") or 0), holdout_bytes=int(summary.get("bytes") or 0),
                      holdout_window=bundle.holdout_window, manifest_sha256sum=manifest.get("sha256sum", ""))


def _pipeline_body(cfg: CouncilConfig, bundle: Bundle, run_root: Path, run_dir: Path, run_id: str,
                   injected: dict[str, Backend | None] | None, say: Console, state: dict) -> CouncilResult:
    gate = cfg.gate
    required = bundle.required_for(gate)
    t_start = time.monotonic()
    backends = default_backends(cfg) if injected is None else dict(injected)
    for rid in REVIEWERS:
        if rid not in backends:
            raise UsageError(f"no backend for {rid}")
    if gate in CRITICAL_GATES and not cfg.allow_test_backends:   # refused before anything runs
        problems = live_backend_problems(gate, backends)
        if problems:
            raise UsageError(f"--gate {gate} runs only the live council (COUNCIL_SPEC section 1): "
                             + "; ".join(problems))
    rec: dict[str, Any] = {
        "council": {"version": __version__, "schema": SCHEMA_VERSION, "prompts": PROMPT_VERSION,
                    "rubric_sha256": rubric_sha256()},
        "run_id": run_id, "started_utc": _utc(), "label": cfg.label, "gate": gate,
        "bundle": {"title": bundle.title, "config": str(bundle.config_path), "project_dir": str(bundle.project_dir),
                   "required_metrics": list(required),
                   "required_metrics_requested": list(bundle.required_metrics),
                   "holdout_window": list(bundle.holdout_window) if bundle.holdout_window else None},
        "backends": {rid: (b.describe() if b is not None else None) for rid, b in
                     ((rid, backends.get(rid)) for rid in (*REVIEWERS, SYNTH_ID))},
        "live": all(is_live(rid, backends.get(rid)) for rid in REVIEWERS)
        and (backends.get(SYNTH_ID) is None or is_live(SYNTH_ID, backends.get(SYNTH_ID))),
    }
    state.update(rec=rec, t_start=t_start, required=required)
    say(f"pm-maker council {__version__} | run {run_id} | gate {gate} | bundle {bundle.title}"
        + (f" | {cfg.label}" if cfg.label else ""))
    if tuple(bundle.required_metrics) != required:
        say(f"  gate {gate} requires all six metric checks (bundle asked for {len(bundle.required_metrics)})")

    # ---------------------------------------------------------------- Stage 0
    # before any child starts: no key left in this process's environment block, and the process not dumpable
    rec["process_guard"] = envguard.describe(envguard.guard_process())
    say.section("Stage 0: deterministic pre-flight (no model is called)")
    prompts: dict[str, ReviewPrompt] = {}
    holder: dict[str, RunContext] = {}

    def render(payload: Payload, manifest: dict) -> dict[str, str]:
        ctx = _context(bundle, gate, required, manifest)
        holder["ctx"] = ctx
        for rid in REVIEWERS:
            prompts[rid] = build_review_prompt(rid, payload, ctx)
        return {f"prompt:{rid}": p.combined() for rid, p in prompts.items()}

    replays = {f"{rid} replay": b.path for rid, b in backends.items() if isinstance(b, ReplayBackend)}
    replays |= {f"{label} prompt sidecar": p.with_name(p.name + PROMPT_SIDECAR) for label, p in replays.items()}
    s0 = run_stage0(bundle, gate=gate, render_prompts=render, run_pytest=not cfg.skip_pytest,
                    seal_tolerance_ns=cfg.seal_tolerance_ns, council_inputs=replays)
    for line in s0.report.lines():
        say(line)
    rec["stage0"] = s0.report.to_dict()
    rec["manifest"] = {k: v for k, v in s0.manifest.items() if k != "holdout"}
    rec["holdout_seal_record"] = s0.manifest.get("holdout")
    if not s0.passed:
        rec.update(verdict="BLOCKED", path="stage0-abort", exit_code=EXIT_STAGE0,
                   decision=["Stage 0 violation: no prompt was sent to any provider"]
                   + [f"{c.name}: {c.detail}" for c in s0.report.violations])
        try:
            _finish(rec, run_root, run_dir, say, t_start)
        except Exception as exc:  # noqa: BLE001 - the report is best effort; the abort is not
            say(f"could not write the BLOCKED READ ({type(exc).__name__}: {exc}); aborting all the same")
        enforce(s0, say)  # sys.exit(1)
    state["after_stage0"] = True
    payload = s0.payload
    assert payload is not None
    ctx = holder["ctx"]
    for rid, p in prompts.items():
        _write(run_dir / "prompts" / f"{rid}.txt", p.combined())
    rec["prompts"] = {rid: {"sha256": p.sha256(), "chars": len(p.combined())} for rid, p in prompts.items()}
    outbound = _outbound_check(s0)

    # ---------------------------------------------------------------- preflight (--dry-run)
    if cfg.preflight_only:
        return _preflight(cfg, rec, prompts, backends, run_root, run_dir, say, t_start)

    # ---------------------------------------------------------------- blind parallel reviews
    say.section("Blind parallel reviews (Reviewer_Alpha || Reviewer_Beta)")
    locks = cfg.lock_dir or provider_lock_dir()    # one per machine user: all of that user's runs queue on the same files
    state["sent"].append("the reviewer prompts")
    calls = run_parallel({rid: (backends[rid], prompts[rid]) for rid in REVIEWERS}, schema=reviewer_schema(),
                         timeout_s=cfg.review_timeout_s, lock_dir=locks, lock_timeout_s=cfg.lock_timeout_s,
                         outbound_check=outbound)
    outcomes: dict[str, ReviewerOutcome] = {}
    state["outcomes"] = outcomes
    repairs: dict[str, ReviewPrompt] = {}
    for rid in REVIEWERS:
        call = calls[rid]
        _write_raw(run_dir / "raw" / f"{rid}.txt", call)
        o = ReviewerOutcome(rid, "error", calls=[call])
        if not call.ok:
            o.errors = [call.error or "provider call failed"]
        else:
            v = validate_review(call.text, required)
            if v.ok:
                o.status, o.review, o.data = "valid", v.model, v.data
            else:
                o.status, o.errors = "invalid", v.errors
                rp = build_repair_prompt(prompts[rid], call.text, v.errors)
                if outbound(rp.combined(), f"repair prompt for {rid}"):
                    o.errors.append("repair prompt refused by the outbound scan (the reply echoed a secret or a "
                                    "sealed path); no repair attempted")
                else:
                    repairs[rid] = rp
                    _write(run_dir / "prompts" / f"{rid}.repair.txt", rp.combined())
        outcomes[rid] = o
    if repairs:
        say(f"  repairing invalid output from {', '.join(repairs)} (one attempt each)")
        state["sent"].append("repair prompts to " + ", ".join(repairs))
        rcalls = run_parallel({rid: (backends[rid], rp) for rid, rp in repairs.items()}, schema=reviewer_schema(),
                              timeout_s=cfg.review_timeout_s, lock_dir=locks, lock_timeout_s=cfg.lock_timeout_s,
                              outbound_check=outbound)
        for rid, call in rcalls.items():
            o = outcomes[rid]
            o.calls.append(call)
            _write_raw(run_dir / "raw" / f"{rid}.repair.txt", call)
            if not call.ok:
                o.errors.append(f"repair call failed: {call.error}")
                continue
            v = validate_review(call.text, required)
            if v.ok:
                o.status, o.review, o.data, o.repaired = "valid", v.model, v.data, True
                o.repair_changes = repair_changes(o.calls[0].text, v.model, call.text)
            else:
                o.errors += ["after repair: " + e for e in v.errors]
    for rid in REVIEWERS:
        o = outcomes[rid]
        c0 = o.calls[0]
        if o.review is not None:
            fc = o.review.flag_counts()
            say(f"  {rid}: {o.review.verdict:<16} {len(o.review.epistemic_claims)} claims "
                f"(FAIL {fc['FAIL']}, NEEDS_ESCALATION {fc['NEEDS_ESCALATION']})"
                f"{' after repair' if o.repaired else ''} | {c0.elapsed_s:.1f}s, lock wait {c0.lock_wait_s:.1f}s")
            for change in o.repair_changes:
                say(f"    ! {change}")
        else:
            say(f"  {rid}: {o.status.upper()} | {_short('; '.join(o.errors), 200)}")
    rec["reviews"] = {rid: o.to_dict() for rid, o in outcomes.items()}

    # ---------------------------------------------------------------- clean-room sandbox
    say.section("Clean-room DuckDB sandbox (read-only, 2GB, 1 thread, 15 s per snippet)")
    sandbox = DuckDBSandbox.for_run(payload, s0.guard, **cfg.sandbox_overrides)
    jobs = [(rid, i, cl) for rid in REVIEWERS if outcomes[rid].review is not None
            for i, cl in enumerate(outcomes[rid].review.epistemic_claims)]
    with_code = [(rid, i, cl) for rid, i, cl in jobs if cl.reproduction_sql_or_py.strip()]
    results = dict(zip([(rid, i) for rid, i, _ in with_code],
                       sandbox.run_many([cl.reproduction_sql_or_py for _, _, cl in with_code],
                                        max_workers=cfg.sandbox_workers, budget_s=cfg.sandbox_budget_s,
                                        max_snippets=cfg.max_snippets), strict=True))
    claims = [adjudicate_claim(rid, i, cl, results.get((rid, i)), payload) for rid, i, cl in jobs]
    state["claims"] = claims
    for c in claims:
        if c.sandbox is not None:
            say(f"  {c.reviewer}#{c.index:<2} {c.sandbox_status:<9} {c.level_claimed:>10} -> {c.level_effective:<10}"
                f" {_short((c.sandbox or {}).get('detail', ''), 90)}")
    n_unrun = sum(1 for c in claims if c.sandbox_status == "not_run")
    n_exec = sum(1 for c in claims if c.sandbox is not None) - n_unrun
    say(f"  {n_exec} snippet(s) executed; {sum(c.level_effective == 'VERIFIED' for c in claims)} VERIFIED, "
        f"{sum(c.level_effective == 'FALSIFIED' for c in claims)} FALSIFIED, "
        f"{sum(1 for c in claims if c.sandbox is None)} claim(s) without a snippet"
        + (f", {n_unrun} snippet(s) not run (sandbox budget {cfg.sandbox_budget_s:g} s / {cfg.max_snippets} "
           "snippets spent)" if n_unrun else ""))
    rec["claims"] = [c.to_dict() for c in claims]
    _write(run_dir / "sandbox" / "proofs.json", json.dumps(redact_tree([c.for_judge() for c in claims]), indent=1,
                                                           ensure_ascii=False))

    # ---------------------------------------------------------------- fast path or escalation
    blockers = fast_path_blockers(gate, outcomes, claims, required, stage0_fast_path_warnings(s0.report))
    rec["notes"] = unrequired_false_notes(outcomes, required)
    for n in rec["notes"]:
        say(f"  note: {n}")
    if not blockers:
        say.section("Decision: zero-API fast path")
        say("  routine gate, both PASS, all six checks agree and every true check is backed by a claim pointing "
            "at the code, no FAIL/NEEDS_ESCALATION flag, no falsified claim")
        rec.update(verdict="PASS", path="fast-path", exit_code=EXIT_PASS,
                   decision=["zero-API fast path: routine gate, both reviewers PASS, every required metric check "
                             "true in both reviews and all six in agreement, each true check backed by a flag-NONE "
                             "claim whose file_line resolves, registry citations and all five literature mandates "
                             "addressed, no FAIL or NEEDS_ESCALATION flag, no falsified claim"],
                   buckets=deterministic_buckets(outcomes, claims, required), synthesis=None)
        return _finish(rec, run_root, run_dir, say, t_start)

    say.section("Escalation to the Anthropic judge")
    for r in blockers:
        say(f"  - {r}")
    synth = backends.get(SYNTH_ID)
    model_for_gate = cfg.synth_model if (cfg.synth_model and gate == "routine") else synth_model_for(gate)
    rec["escalation"] = {"reasons": blockers, "model_for_gate": model_for_gate,
                         "backend": synth.describe() if synth is not None else None}
    eprompt = build_escalation_prompt(ctx=ctx, reviews={rid: o.data for rid, o in outcomes.items()},
                                      claims=[c.for_judge() for c in claims], stage0_lines=s0.report.lines(),
                                      payload=payload, reasons=blockers)
    leaks = outbound(eprompt.combined(), "escalation payload")
    if leaks:
        rec.update(verdict="BLOCKED", path="outbound-abort", exit_code=EXIT_STAGE0,
                   decision=["the escalation payload failed its outbound scan and was withheld: the judge was not "
                             "called (the reviewer prompts, which passed the same scan, had been sent)"] + leaks[:20],
                   buckets=deterministic_buckets(outcomes, claims, required), synthesis=None)
        _finish(rec, run_root, run_dir, say, t_start)
        say("OUTBOUND SCAN VIOLATION: the escalation payload was withheld from the judge (exit 1)")
        sys.exit(EXIT_STAGE0)
    _write(run_dir / "prompts" / "escalation.txt", eprompt.combined())
    rec["prompts"]["escalation"] = {"sha256": eprompt.sha256(), "chars": len(eprompt.combined())}
    if isinstance(synth, AnthropicSynthesizer):
        say(f"  judge: Anthropic Messages API, model {synth.model} (adaptive thinking, effort {synth.effort}, "
            f"JSON-schema output)")
    elif synth is not None:
        say(f"  judge: {synth.describe()} standing in for {model_for_gate}")
    if synth is not None:
        state["sent"].append("the escalation payload")
    synthesis, sdata, serrors, scalls = _judge(synth, eprompt, cfg, required, locks, outbound, run_dir)
    rec["escalation"]["calls"] = [c.to_dict() for c in scalls]
    rec["escalation"]["errors"] = serrors[:40]
    if synthesis is None:
        reason = serrors[0] if serrors else "escalation judge unavailable"
        say(f"  UNRESOLVED: {_short(reason, 300)}")
        rec.update(verdict="NEEDS_ESCALATION", path="unresolved", exit_code=EXIT_UNRESOLVED,
                   decision=["escalation required but no valid adjudication was obtained (fail closed)"]
                   + [_short(e, 400) for e in serrors[:5]],
                   buckets=deterministic_buckets(outcomes, claims, required), synthesis=None)
        return _finish(rec, run_root, run_dir, say, t_start)
    rec["synthesis"] = sdata
    problems = judge_guardrails(synthesis, outcomes, claims) + replay_mismatches(scalls, "the judge") \
        + served_model_problems(scalls, synth)
    if problems:
        for p in problems:
            say(f"  GUARDRAIL: {p}")
        rec.update(verdict="NEEDS_ESCALATION", path="unresolved", exit_code=EXIT_UNRESOLVED,
                   decision=[f"the judge returned {synthesis.verdict}, overruled by a deterministic guardrail "
                             "(fail closed)"] + problems,
                   buckets=_buckets_from(sdata))
        return _finish(rec, run_root, run_dir, say, t_start)
    verdict = synthesis.verdict
    rec.update(verdict=verdict, path="escalated", exit_code=EXIT_PASS if verdict == "PASS" else EXIT_FAIL,
               decision=[f"escalation judge verdict {verdict}: {_short(synthesis.rationale, 600)}"],
               buckets=_buckets_from(sdata))
    return _finish(rec, run_root, run_dir, say, t_start)


def _outbound_check(s0: Stage0Result) -> Callable[[str, str], list[str]]:
    def check(text: str, label: str) -> list[str]:
        return scan_outbound({label: text}, s0.guard)
    return check


def _buckets_from(sdata: dict) -> dict[str, list[dict]]:
    return {k: anonymize(sdata.get(k, [])) for k in ("where_reviewers_agree", "where_reviewers_disagree",
                                                       "unique_discoveries")}


def _judge(synth: Backend | None, prompt: ReviewPrompt, cfg: CouncilConfig, required: tuple[str, ...], locks: Path,
           outbound: Callable[[str, str], list[str]], run_dir: Path
           ) -> tuple[Synthesis | None, dict | None, list[str], list[CallResult]]:
    if synth is None:
        return None, None, ["escalation judge disabled (--synth none)"], []
    calls: list[CallResult] = []
    errors: list[str] = []
    current = prompt
    for attempt in (1, 2):
        call = invoke(synth, current, reviewer_id=SYNTH_ID, schema=synthesis_schema(), timeout_s=cfg.synth_timeout_s,
                      lock_dir=locks, lock_timeout_s=cfg.lock_timeout_s, outbound_check=outbound)
        calls.append(call)
        _write_raw(run_dir / "raw" / ("synthesis.txt" if attempt == 1 else "synthesis.repair.txt"), call)
        if not call.ok:     # "failed" once the prompt was handed to the judge's backend; before that, "not called"
            attempted = (call.meta or {}).get("attempted")
            errors.append(f"judge call failed: {call.error}" if attempted else f"judge not called: {call.error}")
            return None, None, errors, calls
        v = validate_synthesis(call.text, required)
        if v.ok:
            return v.model, v.data, errors, calls
        errors += [("after repair: " if attempt == 2 else "") + e for e in v.errors]
        if attempt == 1:
            current = build_repair_prompt(prompt, call.text, v.errors)
            if outbound(current.combined(), "judge repair prompt"):
                errors.append("judge repair prompt refused by the outbound scan")
                break
            _write(run_dir / "prompts" / "escalation.repair.txt", current.combined())
    errors.insert(0, "the judge's adjudication failed validation (after one repair attempt)")
    return None, None, errors, calls


def _preflight(cfg: CouncilConfig, rec: dict, prompts: dict[str, ReviewPrompt], backends: dict[str, Backend | None],
               run_root: Path, run_dir: Path, say: Console, t_start: float) -> CouncilResult:
    say.section("Preflight (--dry-run): no model is called")
    status = {}
    for rid in (*REVIEWERS, SYNTH_ID):
        b = backends.get(rid)
        if b is None:
            status[rid] = {"backend": None, "available": False, "why": "disabled"}
        else:
            ok, why = b.available()
            status[rid] = {"backend": b.describe(), "available": ok, "why": why}
        st = status[rid]
        say(f"  {rid:<15} {str(st['backend']):<40} {'ready' if st['available'] else 'NOT READY: ' + st['why']}")
    for rid, p in prompts.items():
        say(f"  prompt {rid}: {len(p.combined()):,} chars, sha256 {p.sha256()[:16]}…  -> "
            f"{run_dir / 'prompts' / (rid + '.txt')}")
    say(f"  escalation model for gate {cfg.gate}: "
        f"{cfg.synth_model if (cfg.synth_model and cfg.gate == 'routine') else synth_model_for(cfg.gate)}")
    rec.update(verdict="PREFLIGHT", path="preflight", exit_code=EXIT_PASS, backends=status,
               decision=["preflight only (--dry-run): Stage 0 passed and the prompts were rendered and scanned; "
                         "no model was called"])
    return _finish(rec, run_root, run_dir, say, t_start)


# =========================================================================== READ report


def _finish(rec: dict, run_root: Path, run_dir: Path, say: Console, t_start: float) -> CouncilResult:
    rec = redact_tree(rec)              # e.g. a bundle title that Stage 0 blocked for holding a key
    rec["finished_utc"] = _utc()
    rec["elapsed_s"] = round(time.monotonic() - t_start, 3)
    run_dir.mkdir(parents=True, exist_ok=True)
    md = render_read_md(rec)
    _write(run_dir / "READ.md", md)
    _write(run_dir / "READ.json", json.dumps(rec, indent=1, ensure_ascii=False, default=str))
    files = sorted(p for p in run_dir.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256")
    _write(run_dir / "MANIFEST.sha256", "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(run_dir).as_posix()}\n" for p in files))
    line = {"run_id": rec["run_id"], "finished_utc": rec["finished_utc"], "bundle": rec["bundle"]["title"],
            "config": rec["bundle"]["config"], "gate": rec["gate"], "verdict": rec["verdict"], "path": rec["path"],
            "exit_code": rec["exit_code"], "git_head": ((rec.get("manifest") or {}).get("git") or {}).get("head"),
            "read_sha256": _sha256_text(md), "rubric_sha256": rec["council"]["rubric_sha256"], "label": rec["label"],
            "live": rec.get("live"), "backends": rec.get("backends"),
            "judge_served_model": next((((c.get("meta") or {}).get("served_model")) for c in reversed(
                (rec.get("escalation") or {}).get("calls") or []) if (c.get("meta") or {}).get("served_model")),
                None)}
    if rec.get("error"):
        line["error"] = rec["error"].get("type")
    run_root.mkdir(parents=True, exist_ok=True)
    with open(run_root / "ledger.jsonl", "a", encoding="utf-8", errors="backslashreplace") as fh:
        fh.write(json.dumps(line, ensure_ascii=False) + "\n")
    say.section(f"READ: {rec['verdict']} (exit {rec['exit_code']}, {rec['path']})")
    for d in rec.get("decision", [])[:6]:
        say(f"  {_short(d, 300)}")
    say(f"  report: {run_dir / 'READ.md'}")
    return CouncilResult(rec["exit_code"], rec["verdict"], rec["path"], run_dir, rec)


def _basis_text(basis: list[dict]) -> str:
    keys = [b.get("citation") for b in basis or []]
    return ", ".join(k for k in keys if k) or "-"


# Inline Markdown that can render: link and image brackets, code spans, emphasis, table pipes, and the backslash
# itself; an underscore only where it can open or close emphasis (identifiers such as settle_cw stay readable).
_MD_INLINE = re.compile(r"[\\`*\[\]|]|(?<![0-9A-Za-z])_|_(?![0-9A-Za-z])")


def _cell(text: Any, n: int = 220) -> str:
    """Untrusted text (reviewer, judge, bundle) as one inert line of Markdown. READ.md is rendered (the notebook
    displays it), so model output must not be able to add an image or link a viewer would fetch, raw HTML, a
    code-span or table breakout, or emphasis that imitates the council's own verdict lines."""
    s = _MD_INLINE.sub(lambda m: "\\" + m.group(0), _short(strip_control(str(text)), n))
    return s.replace("<", "&lt;")


def _code(text: Any, n: int = 80) -> str:
    """Untrusted text for a `code span`: backslash escapes are literal there, so backticks are replaced; the pipe
    is still escaped because GFM splits table cells before it parses code spans."""
    return _short(strip_control(str(text)), n).replace("`", "'").replace("|", "\\|")


def render_read_md(rec: dict) -> str:
    v, code, path = rec.get("verdict"), rec.get("exit_code"), rec.get("path")
    title = rec.get("bundle", {}).get("title", "?")
    git = ((rec.get("manifest") or {}).get("git") or {})
    L: list[str] = [f"# READ: {_cell(title, 200)}", ""]
    if rec.get("label"):
        L += [f"> {_cell(rec['label'], 300)}", ""]
    L += [f"**Verdict: {v}** (exit {code}: {exit_meaning(rec)}); path: `{path}`; gate: `{rec.get('gate')}`", ""]
    if rec.get("live") is False:
        shown = ", ".join(f"{rid} `{_code(b or 'none')}`" for rid, b in (rec.get("backends") or {}).items())
        L += ["> **Not a live council run**: stubs or replays stood in for the providers COUNCIL_SPEC names "
              f"({shown}).", ""]
    if rec.get("error"):
        L += [f"> **Council error after Stage 0**: {_cell(rec['error'].get('type'), 80)}: "
              f"{_cell(rec['error'].get('message'), 600)} (traceback in READ.json)", ""]
    L += [f"- run `{rec.get('run_id')}`, {rec.get('started_utc')} to {rec.get('finished_utc')} "
          f"({rec.get('elapsed_s')} s)",
          f"- git HEAD `{_code(git.get('head') or 'n/a')}`"
          + (f" ({_cell(git_status_note(git), 900)})" if git.get("head") else ""),
          f"- council {rec['council']['version']}, schema `{rec['council']['schema']}`, prompts "
          f"`{rec['council']['prompts']}`, rubric sha256 `{rec['council']['rubric_sha256'][:16]}…`",
          f"- required metric checks: {', '.join(rec['bundle']['required_metrics']) or '(none)'}", ""]
    L += ["## Decision", ""] + [f"- {_cell(d, 700)}" for d in rec.get("decision", [])] + [""]
    esc = rec.get("escalation") or {}
    reasons = esc.get("reasons") or []
    if reasons:     # "sent" only once a call came back from the judge; a call handed to its backend that then
        # failed (no connection, refused, timed out) is "failed"; no call at all (--synth none, an outbound
        # abort, a judge without a key, a provider lock that never freed) is "not called"
        calls = esc.get("calls") or ()
        if any(c.get("ok") for c in calls):
            head = "Sent to the judge because:"
        elif any((c.get("meta") or {}).get("attempted") for c in calls):
            head = "Escalation needed because (the judge call failed):"
        else:
            head = "Escalation needed because (judge not called):"
        L += [head, ""] + [f"- {_cell(anonymize(r), 500)}" for r in reasons] + [""]
    if rec.get("notes"):
        L += ["Notes:", ""] + [f"- {_cell(anonymize(n), 500)}" for n in rec["notes"]] + [""]

    L += ["## Stage 0 (deterministic pre-flight)", "", "| check | status | detail |", "|---|---|---|"]
    for c in (rec.get("stage0") or {}).get("checks", []):
        detail = c.get("detail", "")
        if c.get("findings"):
            detail += " — " + "; ".join(c["findings"][:4])
        L.append(f"| {c['name']} | {c['status']} | {_cell(detail, 400)} |")
    L.append("")

    reviews = rec.get("reviews") or {}
    synth = rec.get("synthesis")
    if reviews:
        L += ["## Independent metrics check", "", "| check | required | Reviewer_Alpha | Reviewer_Beta | judge |",
              "|---|---|---|---|---|"]
        req = set(rec["bundle"]["required_metrics"])
        for k in METRIC_FIELDS:
            row = [k, "yes" if k in req else "no"]
            for rid in REVIEWERS:
                doc = (reviews.get(rid) or {}).get("review")
                row.append(str(doc["independent_metrics_check"][k]).lower() if doc else "n/a")
            row.append(str(synth["independent_metrics_check"][k]).lower() if synth else "-")
            L.append("| " + " | ".join(row) + " |")
        L.append("")
        L += ["## Reviews", ""]
        for rid in REVIEWERS:
            r = reviews.get(rid) or {}
            doc = r.get("review")
            if doc:
                L.append(f"- **{rid}**: {doc['verdict']}{' (after one repair)' if r.get('repaired') else ''}. "
                         f"{_cell(anonymize(doc['summary']), 600)}")
            else:
                L.append(f"- **{rid}**: {str(r.get('status', 'missing')).upper()}: "
                         f"{_cell('; '.join(r.get('errors', [])), 400)}")
        L.append("")

    buckets = rec.get("buckets")
    if buckets is not None:
        src = "the escalation judge" if synth else "deterministic, no judge"
        L += [f"_Three-bucket adjudication: {src}._", "", "## Where Reviewers Agree", ""]
        L += [f"- **[{i['label'].title()}]** `{i['domain']}` {_cell(i['statement'], 600)} "
              f"Evidence: {_cell(i['evidence'], 300)} Basis: {_basis_text(i['academic_basis'])}"
              for i in buckets.get("where_reviewers_agree", [])] or ["- (none)"]
        L += ["", "## Where Reviewers Disagree & Why", ""]
        L += [f"- **[{i['label'].title()}]** `{i['domain']}` **{_cell(i['topic'], 200)}**. Reviewer_Alpha: "
              f"{_cell(i['reviewer_alpha_position'], 400)} Reviewer_Beta: {_cell(i['reviewer_beta_position'], 400)} "
              f"Why: {_cell(i['why_they_differ'], 400)} Resolution: {_cell(i['resolution'], 500)} "
              f"Basis: {_basis_text(i['academic_basis'])}"
              for i in buckets.get("where_reviewers_disagree", [])] or ["- (none)"]
        L += ["", "## Unique Discoveries", ""]
        L += [f"- **[{i['label'].title()}]** `{i['domain']}` ({i['reviewer']}) {_cell(i['finding'], 600)} "
              f"Assessment: {_cell(i['assessment'], 500)} Basis: {_basis_text(i['academic_basis'])}"
              for i in buckets.get("unique_discoveries", [])] or ["- (none)"]
        L.append("")
        if synth:
            L += ["### Judge's rationale", "", _cell(anonymize(synth.get("rationale", "")), 4000), ""]

    claims = rec.get("claims") or []
    if claims:
        L += ["## Claims and sandbox proofs", "",
              "| reviewer#claim | claimed -> after sandbox | flag | domain | file_line | sandbox | detail |",
              "|---|---|---|---|---|---|---|"]
        for c in claims:
            sb = c.get("sandbox") or {}
            L.append(f"| {c['reviewer']}#{c['index']} | {c['level_claimed']} -> {c['level_effective']} | {c['flag']} | "
                     f"{c['domain']} | `{_code(c['file_line'] or '-', 80)}` ({c['file_line_status']}) | "
                     f"{sb.get('status', 'none')} | {_cell(sb.get('detail') or c.get('note') or '', 160)} |")
        L.append("")

    cited = sorted({b.get("citation") for c in claims for b in c.get("academic_basis", [])}
                   | {b.get("citation") for items in (buckets or {}).values() for i in items
                      for b in i.get("academic_basis", [])})
    cited = [k for k in cited if k in REGISTRY]
    if cited:
        L += ["## References", ""] + [f"- {line}" for line in bibliography(cited).splitlines()] + [""]

    L += ["## Run provenance", ""]
    for rid in REVIEWERS:
        r = reviews.get(rid) or {}
        for i, c in enumerate(r.get("calls", [])):
            auth = (c.get("meta") or {}).get("auth")
            jailed = (c.get("meta") or {}).get("confinement")
            L.append(f"- {rid} call {i + 1}: backend `{_code(c.get('backend'))}`, "
                     f"model `{_code(c.get('model') or 'default')}`, "
                     + (f"auth `{_code(auth)}`, " if auth else "")
                     + (f"started {_cell(jailed, 200)}, " if jailed else "")
                     + f"ok={c.get('ok')}, {c.get('elapsed_s', 0):.1f} s, lock wait {c.get('lock_wait_s', 0):.1f} s, "
                     f"prompt sha256 `{str(c.get('prompt_sha256'))[:16]}…`")
    if any(((reviews.get(rid) or {}).get("calls") or [{}])[0].get("backend") in ("codex", "agy")
           for rid in REVIEWERS):
        calls = [(f"{rid} call {i + 1}", c.get("meta") or {}) for rid in REVIEWERS
                 for i, c in enumerate((reviews.get(rid) or {}).get("calls", []))]
        started = [who for who, meta in calls if meta.get("confinement")]
        open_ways = [who for who, meta in calls if meta.get("keys_within_reach")]
        shared = [(who, meta["council_keys_given"]) for who, meta in calls
                  if isinstance(meta.get("council_keys_given"), list) and meta["council_keys_given"]]
        L.append("- reviewer isolation: the reviewer CLIs get an allow-listed environment (no judge key, no vault "
                 "passphrase, no Colab token); "
                 + ("the line of each call whose CLI started says how it was confined (`started ...`)" if started
                    else "no reviewer CLI started")
                 + "; codex's read-only sandbox blocks writes and network for the agent's commands but not reads, "
                 "so the hold-out's protection is Stage 0's guard on every byte sent"
                 + "".join(f"; {who} was handed the value of {', '.join(f'`{_code(n)}`' for n in names)} all the "
                           "same, as its own key (`council_keys_given` in READ.json)" for who, names in shared)
                 + (f"; a way to the council's keys stayed open for {', '.join(open_ways)} (`keys_within_reach` in "
                    "READ.json)" if open_ways else ""))
    if rec.get("process_guard"):
        L.append(f"- process guard: {_cell(rec['process_guard'], 300)}")
    esc = rec.get("escalation")
    if esc:
        L.append(f"- escalation: model for this gate `{_code(esc.get('model_for_gate'))}`, "
                 f"backend `{_code(esc.get('backend'))}`")
        for i, c in enumerate(esc.get("calls", [])):
            meta = c.get("meta") or {}
            if c.get("ok") or meta.get("attempted"):
                served = meta.get("served_model") or ("none (the call failed)" if not c.get("ok") else c.get("model"))
                what = f"served model `{_code(served)}`, stop `{_code(meta.get('stop_reason', '-'))}`"
            else:           # the lock or the judge's own availability check stopped it: nothing left this process
                what = "not attempted (the prompt was never handed to the judge's backend)"
            L.append(f"- judge call {i + 1}: ok={c.get('ok')}, {what}, {c.get('elapsed_s', 0):.1f} s"
                     + (f", error: `{_code(c.get('error'), 300)}`" if c.get("error") else ""))
    for rid, p in (rec.get("prompts") or {}).items():
        L.append(f"- prompt {rid}: {p['chars']:,} chars, sha256 `{p['sha256']}`")
    sums = (rec.get("manifest") or {}).get("sha256sum")
    if sums:
        L += ["", "Stage 0 manifest (`sha256sum -c` format):", "", "```", sums.rstrip(), "```"]
    L.append("")
    return "\n".join(L)


# =========================================================================== CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m council", description=(
        "pm-maker adversarial model council (COUNCIL_SPEC). Exit codes: 0 PASS, 1 Stage 0 violation, 2 FAIL, "
        "3 unresolved, 64 usage, 75 busy."))
    p.add_argument("--version", action="version", version=f"council {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("review", help="run the council on a bundle (council.toml)")
    r.add_argument("bundle", type=Path, help="council.toml / council.json, or the directory holding it")
    r.add_argument("--gate", choices=GATES, default="routine")
    r.add_argument("--dry-run", action="store_true",
                   help="preflight only: Stage 0, render and scan the prompts, check backends; call no model")
    r.add_argument("--alpha", default="auto", help="auto (google.colab.ai, else agy -p) | colab | agy | replay:PATH")
    r.add_argument("--beta", default="codex", help="codex | replay:PATH")
    r.add_argument("--synth", default="anthropic", help="anthropic | replay:PATH | none")
    r.add_argument("--alpha-model")
    r.add_argument("--beta-model")
    r.add_argument("--synth-model", help="routine gate only (prestate-freeze / live-deploy force claude-opus-4-6)")
    r.add_argument("--project-dir", type=Path)
    r.add_argument("--out", type=Path, help="run root (default: <bundle dir>/council-runs)")
    r.add_argument("--holdout", action="append", default=[], help="extra sealed hold-out glob (repeatable)")
    r.add_argument("--skip-pytest", action="store_true", help="skip the baseline pytest (not at live-deploy)")
    r.add_argument("--seal-tolerance-ns", type=int, default=0)
    r.add_argument("--review-timeout", type=float, default=1800.0)
    r.add_argument("--synth-timeout", type=float, default=1800.0)
    r.add_argument("--lock-timeout", type=float, default=3600.0)
    r.add_argument("--beta-auth", choices=CodexBackend.AUTH_MODES,
                   help="codex credential: auto (the stored `codex login` if any, else CODEX_API_KEY), chatgpt, "
                        "api-key (default: $COUNCIL_CODEX_AUTH or auto)")
    r.add_argument("--lock-dir", type=Path,
                   help="provider lock directory (default: $COUNCIL_LOCK_DIR, $XDG_RUNTIME_DIR/pm-maker-council/"
                        "locks or ~/.cache/pm-maker-council/locks)")
    r.add_argument("--sandbox-budget", type=float, default=120.0,
                   help="seconds of sandbox wall time for all snippets of the run (snippets past it are not run, "
                        "and the run escalates)")
    r.add_argument("--quiet", action="store_true")

    s = sub.add_parser("stage0", help="run Stage 0 only (exit 1 on any violation)")
    s.add_argument("bundle", type=Path)
    s.add_argument("--gate", choices=GATES, default="routine")
    s.add_argument("--project-dir", type=Path)
    s.add_argument("--holdout", action="append", default=[])
    s.add_argument("--skip-pytest", action="store_true")
    s.add_argument("--json", action="store_true", help="print the report as JSON")

    se = sub.add_parser("seal", help="record the hold-out's stat-only seal (mtime, size); never opens a file")
    se.add_argument("bundle", type=Path)
    se.add_argument("--out", type=Path, help="default: the bundle's holdout_seal, else <bundle dir>/holdout.seal.json")
    se.add_argument("--project-dir", type=Path)
    se.add_argument("--force", action="store_true",
                    help="replace an existing seal record (re-baselines the guard: only for a deliberately "
                         "regenerated hold-out that nobody has looked at)")

    sc = sub.add_parser("schema", help="print, write or check council/schema.json and synthesis_schema.json")
    g = sc.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="exit 1 if a schema file is stale")
    g.add_argument("--write", action="store_true")
    g.add_argument("--synthesis", action="store_true", help="print the judge's schema instead")

    sub.add_parser("doctor", help="what this machine offers: reviewers, judge, vault tools, the sandbox's kernel jail")

    ci = sub.add_parser("citations", help="print the vetted citation registry")
    ci.add_argument("--spec", action="store_true", help="only the works COUNCIL_SPEC section 5 names")

    d = sub.add_parser("demo", help="dry-run demo: synthetic pm-maker bundles, stub reviewers and judge, no network")
    d.add_argument("--scenario", default="all")
    d.add_argument("--out", type=Path)
    d.add_argument("--brief", action="store_true", help="one table row per scenario instead of the full logs")
    d.add_argument("--list", action="store_true")
    d.add_argument("--read", action="store_true", help="print each scenario's READ.md after its log")

    v = sub.add_parser("vault", help="encrypted ~/.codex + ~/.gemini OAuth vault on Google Drive")
    vs = v.add_subparsers(dest="vault_cmd", required=True)
    vp = vs.add_parser("pack")
    vp.add_argument("--dest", type=Path, help="default: /content/drive/MyDrive/pm-maker-council/oauth-vault.tar.gz.enc")
    vp.add_argument("--method", choices=("fernet", "gpg"), default="fernet")
    vp.add_argument("--skip-refused", action="store_true",
                    help="leave refused files (keys, dotenv, trading credentials) out instead of aborting")
    vp.add_argument("--exclude", action="append", default=[], metavar="NAME",
                    help="also leave out files or directories with this name, at any depth, or a whole vault "
                         "directory (.codex, .gemini); repeatable, added to the default exclusions. E.g. a bulky "
                         "cache that would put the vault over its size limit (the refusal names the largest "
                         "entries). A path or a sign-in file (auth.json, oauth_creds.json, google_accounts.json) "
                         "is a usage error (exit 64); a name that matched nothing is reported")
    vu = vs.add_parser("unpack")
    vu.add_argument("--src", type=Path)
    vu.add_argument("--home", type=Path, help="restore under this home directory (default: ~)")
    vu.add_argument("--overwrite", action="store_true")
    vu.add_argument("--method", choices=("fernet", "gpg"), default="fernet",
                    help="the method the vault was packed with; only that one is tried")
    vi = vs.add_parser("inspect")
    vi.add_argument("--src", type=Path)
    vi.add_argument("--method", choices=("fernet", "gpg"), default="fernet")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse: --help -> 0, bad usage -> 2; COUNCIL_SPEC exit 2 means FAIL
        return EXIT_PASS if exc.code == 0 else EXIT_USAGE
    try:
        return _dispatch(args)
    except UsageError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return EXIT_USAGE


def _dispatch(args: argparse.Namespace) -> int:
    if args.cmd == "review":
        cfg = CouncilConfig(
            bundle=args.bundle, gate=args.gate, project_dir=args.project_dir, out_dir=args.out, alpha=args.alpha,
            beta=args.beta, synth=args.synth, alpha_model=args.alpha_model, beta_model=args.beta_model,
            synth_model=args.synth_model, preflight_only=args.dry_run, skip_pytest=args.skip_pytest,
            extra_holdout=args.holdout, seal_tolerance_ns=args.seal_tolerance_ns,
            review_timeout_s=args.review_timeout, synth_timeout_s=args.synth_timeout,
            lock_timeout_s=args.lock_timeout, sandbox_budget_s=args.sandbox_budget, lock_dir=args.lock_dir,
            beta_auth=args.beta_auth)
        try:
            return run_council(cfg, quiet=args.quiet).exit_code
        except (UsageError, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001 - before Stage 0 finished: nothing was sent, no verdict
            print("council error before any prompt was sent (no READ written; fail closed):\n"
                  + strip_control("".join(traceback.format_exception(exc))), file=sys.stderr)
            return EXIT_UNRESOLVED
    if args.cmd == "stage0":
        try:
            bundle = load_bundle(args.bundle, project_dir=args.project_dir, extra_holdout=args.holdout)
        except BundleError as exc:
            raise UsageError(str(exc)) from exc
        required = bundle.required_for(args.gate)

        def render(payload: Payload, manifest: dict) -> dict[str, str]:   # the exact prompts `review` would send
            ctx = _context(bundle, args.gate, required, manifest)
            return {f"prompt:{rid}": build_review_prompt(rid, payload, ctx).combined() for rid in REVIEWERS}

        res = run_stage0(bundle, gate=args.gate, render_prompts=render, run_pytest=not args.skip_pytest)
        say = Console()
        if args.json:
            print(redact_secrets(json.dumps(redact_tree({"report": res.report.to_dict(), "manifest": res.manifest}),
                                            indent=1, default=str)))
        else:
            say(f"Stage 0 for {bundle.title} at gate {args.gate}:")
            for line in res.report.lines():
                say(line)
        enforce(res, lambda line: print(strip_control(redact_secrets(line)), file=sys.stderr))
        print("Stage 0 PASSED: the council opened nothing sealed, found no secret and hashed every artifact.")
        return EXIT_PASS
    if args.cmd == "seal":
        try:
            bundle = load_bundle(args.bundle, project_dir=args.project_dir)
        except BundleError as exc:
            raise UsageError(str(exc)) from exc
        guard = HoldoutGuard(bundle.holdout, bundle.project_dir)
        if guard.unmatched:
            raise UsageError("hold-out pattern(s) match nothing: " + ", ".join(guard.unmatched))
        out = args.out or bundle.holdout_seal or (bundle.config_path.parent / "holdout.seal.json")
        try:
            path = create_seal(guard, out, force=args.force)
        except ValueError as exc:
            raise UsageError(str(exc)) from exc
        s = guard.summary()
        print(f"sealed {s['files']} file(s), {s['bytes']} bytes (stat only) -> {path}")
        return EXIT_PASS
    if args.cmd == "schema":
        from . import schemas
        if args.check:
            stale = schemas.stale_schemas()
            for pth in stale:
                print(f"stale: {pth} (run: python -m council schema --write)")
            if not stale:
                print("schema files are up to date")
            return 1 if stale else 0
        if args.write:
            for pth in schemas.write_schemas():
                print(f"wrote {pth}")
            return 0
        print(json.dumps(synthesis_schema() if args.synthesis else reviewer_schema(), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "doctor":
        from .colab_bootstrap import tool_status

        say = Console()
        for name, status in tool_status().items():
            say(f"{name:<16} {status}")
        return 0
    if args.cmd == "citations":
        keys = [k for k in CITATION_KEYS if REGISTRY[k].spec_named] if args.spec else None
        print(bibliography(keys))
        return 0
    if args.cmd == "demo":
        from . import demo
        return demo.main_from_args(args)
    if args.cmd == "vault":
        from . import colab_bootstrap
        return colab_bootstrap.vault_cli(args)
    raise UsageError(f"unknown command {args.cmd}")  # pragma: no cover


__all__ = ["CouncilConfig", "CouncilResult", "ClaimRecord", "ReviewerOutcome", "run_council", "main",
           "fast_path_blockers", "judge_guardrails", "adjudicate_claim", "resolve_file_line", "render_read_md",
           "deterministic_buckets", "EXIT_PASS", "EXIT_STAGE0", "EXIT_FAIL", "EXIT_UNRESOLVED", "EXIT_USAGE",
           "EXIT_BUSY", "SYNTH_MODELS", "UsageError"]
