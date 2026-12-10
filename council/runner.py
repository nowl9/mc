"""Council runner and CLI.

Pipeline (fail-closed at every step)::

    Stage 0  zero-token pre-flight  (seal guard, secret blocker, sha256 manifest, baseline pytest) -> BLOCKED
    Stage 1  deterministic referee  (recompute the five gates in the read-only sandbox)            -> REJECT
    Stage 2  blind parallel reviews (Alpha | Beta, flock-serialized per provider)
             parse + validate (pydantic AND JSON Schema) + re-execute every reproduction
    Stage 3  conditional escalation (Gamma via the Anthropic SDK) per --gate policy
    Seal re-check, decision, READ report (READ.md + READ.json), ledger line

Gate policies
-------------
routine          no escalation. APPROVE iff Alpha and Beta are both (effectively) PASS.
prestate-freeze  escalate on any non-PASS, invalid review, failed reproduction, Alpha/Beta
                 disagreement or material discrepancy with the referee (a unanimous FAIL is
                 rejected without escalating). APPROVE without escalation iff both PASS cleanly;
                 after escalation APPROVE iff Gamma PASS and at least one of Alpha/Beta PASS.
live-deploy      escalation is mandatory; APPROVE iff Alpha, Beta and Gamma all PASS; any FAIL rejects.

Exit codes: APPROVE 0, REJECT 1, BLOCKED 2, INCONCLUSIVE 3, usage error 64.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import secrets
import shutil
import sys
import textwrap
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TextIO

from . import __version__, citations, schemas
from .duckdb_sandbox import DuckDBSandbox, SandboxConfig, SandboxPolicyError, SandboxResult
from .metrics import RefereeReport, compare_with_referee, compute_referee, gate_headline, parse_named_sql
from .prompts import PacketFile, ReviewPacket, build_escalation_prompt, build_review_prompt
from .providers import (DEFAULT_GAMMA_MODEL, AnthropicBackend, Backend, CallResult, CodexBackend, FlockLock,
                        LockBusy, invoke, make_alpha_backend, run_parallel)
from .stage0_gates import (FAIL, MANIFEST_NAME, PASS, GateResult, is_under, parse_manifest,
                           run_stage0, sealed_paths_from, sha256_file, verify_seal)

ALPHA, BETA, GAMMA = schemas.REVIEWER_IDS
EXIT_CODES = {"APPROVE": 0, "REJECT": 1, "BLOCKED": 2, "INCONCLUSIVE": 3}
TEXT_SUFFIXES = {".md", ".txt", ".json", ".sql", ".py", ".yaml", ".yml", ".toml", ".csv", ".cfg", ".ini", ".rst"}
PACKET_FILE_LIMIT = 60_000
PACKET_TOTAL_LIMIT = 250_000
GATE_TOLERANCE_REL = 1e-6


# =========================================================================== bundle


@dataclass
class BundleSpec:
    root: Path
    name: str
    database: Path
    data_dirs: tuple[Path, ...]
    manifest: Path
    seal_file: Path
    project_dir: Path | None
    metrics_sql: Path | None
    window: dict | None

    @classmethod
    def load(cls, bundle_dir: Path | str, *, project_dir: Path | str | None = None) -> "BundleSpec":
        root = Path(bundle_dir).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"bundle directory not found: {root}")
        spec_file = root / "bundle.json"
        raw = schemas.strict_json_loads(spec_file.read_text(encoding="utf-8")) if spec_file.exists() else {}

        def inside(rel: str, what: str) -> Path:
            p = (root / rel).resolve()
            if not is_under(p, [root]):
                raise ValueError(f"bundle.json: {what} must stay inside the bundle: {rel!r}")
            return p

        proj = project_dir if project_dir is not None else raw.get("project_dir")
        msql = raw.get("metrics_sql", "metrics.sql")
        return cls(
            root=root,
            name=str(raw.get("name", root.name)),
            database=inside(raw.get("database", "data/research.duckdb"), "database"),
            data_dirs=tuple(inside(d, "data_dirs") for d in raw.get("data_dirs", ["data"])),
            manifest=inside(raw.get("manifest", MANIFEST_NAME), "manifest"),
            seal_file=inside(raw.get("holdout_seal", "holdout.seal.json"), "holdout_seal"),
            project_dir=(root / proj).resolve() if proj else None,
            metrics_sql=inside(msql, "metrics_sql") if msql and (root / msql).exists() else None,
            window=raw.get("evaluation_window"),
        )


def build_packet(spec: BundleSpec, bundle_sha256: str, sandbox: DuckDBSandbox, sealed: list[Path],
                 referee: RefereeReport | None, metrics_sql: dict[str, str]) -> ReviewPacket:
    """Evidence packet: manifest-verified files only, sealed hold-out never included."""
    entries = parse_manifest(spec.manifest.read_text(encoding="utf-8"))
    files: list[PacketFile] = []
    budget = PACKET_TOTAL_LIMIT
    for e in sorted(entries, key=lambda x: x.path):
        full = spec.root / e.path
        if is_under(full, sealed):
            continue
        size = full.stat().st_size
        if full == spec.seal_file:
            files.append(PacketFile(e.path, e.digest, size, None, note="hold-out seal record (metadata only)"))
            continue
        if full.suffix.lower() not in TEXT_SUFFIXES:
            note = "DuckDB database: schema below; query it via reproductions" if full == spec.database else "binary"
            files.append(PacketFile(e.path, e.digest, size, None, note=note))
            continue
        raw = full.read_bytes()
        if b"\x00" in raw[:8192]:
            files.append(PacketFile(e.path, e.digest, size, None, note="binary"))
            continue
        text = raw.decode("utf-8", errors="replace")
        limit = min(PACKET_FILE_LIMIT, max(0, budget))
        truncated = len(text) > limit
        text = text[:limit]
        budget -= len(text)
        files.append(PacketFile(e.path, e.digest, size, text if text else None, truncated,
                                "packet budget exhausted" if not text else ""))
    window = ""
    if referee is not None:
        hs = referee.half_split
        window = (f"{referee.window_start}..{referee.window_end} ({referee.window_days} days); halves "
                  f"{hs['first_half']['start']}..{hs['first_half']['end']} and "
                  f"{hs['second_half']['start']}..{hs['second_half']['end']}")
    return ReviewPacket(bundle_sha256=bundle_sha256, bundle_name=spec.name, files=tuple(files),
                        database_schema=sandbox.describe(sample_rows=3), metrics_sql=metrics_sql, window=window)


# =========================================================================== assessment


@dataclass
class ReproRecord:
    reviewer_id: str
    item: str
    language: str
    claimed_status: str | None
    expected: float | None
    reported: float | None
    value: float | None
    ok: bool
    agrees: bool | None
    error: str | None
    elapsed_s: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Assessment:
    reviewer_id: str
    backend: str
    model: str | None
    call_ok: bool
    valid: bool
    errors: list[str]
    verdict: str | None
    effective: str  # PASS | FAIL | INCONCLUSIVE | INVALID
    notes: list[str] = field(default_factory=list)
    status_counts: dict = field(default_factory=dict)
    effective_status_counts: dict = field(default_factory=dict)
    downgraded: list[str] = field(default_factory=list)
    gate_results: dict = field(default_factory=dict)
    gate_reproduced: dict = field(default_factory=dict)
    discrepancies: list[str] = field(default_factory=list)
    material_discrepancies: int = 0
    red_flags: list[dict] = field(default_factory=list)
    required_actions: list[str] = field(default_factory=list)
    rationale: str = ""
    citations: list[str] = field(default_factory=list)
    repro: list[ReproRecord] = field(default_factory=list)
    review: dict | None = None
    elapsed_s: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def repro_failures(self) -> int:
        return sum(1 for r in self.repro if not r.ok or r.agrees is False)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["repro_failures"] = self.repro_failures
        return d


def _invalid(call: CallResult, errors: list[str]) -> Assessment:
    return Assessment(call.reviewer_id, call.backend, call.model, call.ok, False, errors, None, "INVALID",
                      elapsed_s=call.elapsed_s, meta=call.meta)


class Reproducer:
    """Re-executes reproductions in the sandbox, caching identical snippets."""

    def __init__(self, sandbox: DuckDBSandbox):
        self.sandbox = sandbox
        self._cache: dict[tuple[str, str], SandboxResult] = {}

    def run(self, language: str, code: str) -> SandboxResult:
        key = (language, code)
        if key not in self._cache:
            self._cache[key] = self.sandbox.run({"language": language, "code": code, "expected": None,
                                                 "tolerance": None})
        return self._cache[key]


def _agrees(value: float | None, target: float | None, tolerance: float | None) -> bool | None:
    if target is None:
        return None
    if value is None:
        return False
    tol = tolerance if tolerance is not None else GATE_TOLERANCE_REL * max(1.0, abs(target))
    return abs(value - target) <= tol + 1e-12 * max(1.0, abs(target))


def assess(call: CallResult, *, gate: str, bundle_sha256: str, reproducer: Reproducer,
           referee: RefereeReport | None) -> Assessment:
    if not call.ok:
        return _invalid(call, [f"provider: {call.error}"])
    try:
        data = schemas.extract_json_object(call.text)
    except schemas.ReviewParseError as exc:
        return _invalid(call, [f"parse: {exc}"])
    outcome = schemas.validate_review(data, expected_reviewer=call.reviewer_id, expected_gate=gate,
                                      expected_bundle=bundle_sha256)
    if not outcome.ok or outcome.review is None:
        a = _invalid(call, outcome.errors[:15] + ([f"... {len(outcome.errors) - 15} more"] if len(outcome.errors) > 15 else []))
        a.review = outcome.data
        return a
    review = outcome.review
    a = Assessment(call.reviewer_id, call.backend, call.model, True, True, [], review.verdict, review.verdict,
                   status_counts=review.status_counts(), rationale=review.verdict_rationale,
                   red_flags=[f.model_dump() for f in review.red_flags], required_actions=list(review.required_actions),
                   review=outcome.data, elapsed_s=call.elapsed_s, meta=call.meta)
    cites = {b.citation_key for c in review.epistemic_claims for b in c.academic_basis}
    cites |= {f.citation_key for f in review.red_flags}
    a.citations = sorted(cites)

    # -- re-execute claim reproductions
    eff_counts = dict(a.status_counts)
    for c in review.epistemic_claims:
        r = c.reproduction_sql_or_py
        if not r.executable:
            continue
        res = reproducer.run(r.language, r.code)
        agrees = _agrees(res.value, r.expected, r.tolerance) if res.ok else (None if r.expected is None else False)
        a.repro.append(ReproRecord(call.reviewer_id, f"claim {c.claim_id}", r.language, c.status, r.expected, None,
                                   res.value, res.ok, agrees, res.error, res.elapsed_s))
        failed = (not res.ok) or agrees is False
        if failed and c.status in ("VERIFIED", "SUPPORTED"):
            new = "UNKNOWN" if c.status == "VERIFIED" else "HYPOTHESIS"
            eff_counts[c.status] -= 1
            eff_counts[new] += 1
            why = res.error or f"returned {res.value!r}, expected {r.expected!r} +/- {r.tolerance!r}"
            a.downgraded.append(f"{c.claim_id} {c.status}->{new}: {why}")
    a.effective_status_counts = eff_counts

    # -- re-execute gate reproductions and compare with the reported headline numbers
    imc = review.independent_metrics_check
    a.gate_results = imc.gate_results()
    for g in schemas.GATE_NAMES:
        r = getattr(imc, g).reproduction_sql_or_py
        headline = gate_headline(imc, g)
        if not r.executable:
            a.gate_reproduced[g] = None
            continue
        res = reproducer.run(r.language, r.code)
        agrees = _agrees(res.value, headline, r.tolerance) if res.ok else False
        if agrees and r.expected is not None:
            agrees = bool(_agrees(res.value, r.expected, r.tolerance))
        a.gate_reproduced[g] = bool(res.ok and agrees)
        a.repro.append(ReproRecord(call.reviewer_id, f"gate {g}", r.language, None, r.expected, headline, res.value,
                                   res.ok, agrees, res.error, res.elapsed_s))

    # -- compare with the deterministic referee
    if referee is not None:
        disc = compare_with_referee(imc, referee)
        a.discrepancies = [str(d) for d in disc]
        a.material_discrepancies = sum(1 for d in disc if d.material)

    # -- effective verdict: a PASS counts only if everything it rests on survived re-execution
    if review.verdict == "PASS":
        unreproduced = [g for g, ok in a.gate_results.items() if ok and a.gate_reproduced.get(g) is not True]
        verified_downgraded = [d.split(" ")[0] for d in a.downgraded if "VERIFIED->" in d]
        if verified_downgraded:
            a.effective = "INCONCLUSIVE"
            a.notes.append(f"PASS not counted: VERIFIED claim(s) {', '.join(verified_downgraded)} failed re-execution")
        elif eff_counts["VERIFIED"] < 1:
            a.effective = "INCONCLUSIVE"
            a.notes.append("PASS not counted: no VERIFIED claim survived re-execution")
        elif unreproduced:
            a.effective = "INCONCLUSIVE"
            a.notes.append(f"PASS not counted: passing gate(s) {', '.join(unreproduced)} not reproduced")
        elif a.material_discrepancies:
            a.effective = "INCONCLUSIVE"
            a.notes.append(f"PASS not counted: {a.material_discrepancies} material discrepancy(ies) with the referee")
    return a


# =========================================================================== policy


def escalation_plan(gate: str, a: Assessment, b: Assessment) -> tuple[list[str], str | None]:
    """Return (reasons, skip_reason). Escalate iff reasons is non-empty and skip_reason is None."""
    if gate == "routine":
        return [], "routine gate: no escalation"
    reasons: list[str] = []
    if gate == "live-deploy":
        reasons.append("live-deploy: independent third review is mandatory")
    for x in (a, b):
        if x.effective == "INVALID":
            reasons.append(f"{x.reviewer_id}: invalid review ({x.errors[0] if x.errors else 'no detail'})")
        elif x.effective != "PASS":
            reasons.append(f"{x.reviewer_id}: effective verdict {x.effective}")
        if x.repro_failures:
            reasons.append(f"{x.reviewer_id}: {x.repro_failures} reproduction(s) failed or disagreed on re-execution")
        if x.material_discrepancies:
            reasons.append(f"{x.reviewer_id}: {x.material_discrepancies} material discrepancy(ies) with the referee")
    if a.effective != b.effective:
        reasons.append(f"disagreement: {a.reviewer_id} {a.effective} vs {b.reviewer_id} {b.effective}")
    if gate == "prestate-freeze" and a.effective == b.effective == "FAIL":
        return reasons, "unanimous FAIL: rejection does not need a third review"
    if gate == "live-deploy" and "FAIL" in (a.effective, b.effective):
        return reasons, "a blind review FAILed: live-deploy requires unanimity, so the outcome is already REJECT"
    return reasons, None


def decide(gate: str, a: Assessment, b: Assessment, g: Assessment | None, *, escalated: bool) -> tuple[str, list[str]]:
    A, B = a.effective, b.effective
    G = g.effective if g is not None else "MISSING"
    if gate == "routine":
        if A == B == "PASS":
            return "APPROVE", ["both blind reviews PASS after re-execution of every reproduction"]
        if "FAIL" in (A, B) and "PASS" not in (A, B):
            return "REJECT", [f"blind reviews: {A} / {B} with no PASS"]
        return "INCONCLUSIVE", [f"blind reviews: {A} / {B}; routine gate does not escalate"]
    if gate == "prestate-freeze":
        if not escalated:
            if A == B == "PASS":
                return "APPROVE", ["both blind reviews PASS cleanly: reproductions re-executed, consistent with the referee"]
            if A == B == "FAIL":
                return "REJECT", ["both blind reviews FAIL"]
            return "INCONCLUSIVE", ["escalation was required but did not run"]
        if G == "PASS" and "PASS" in (A, B):
            return "APPROVE", [f"escalated: Gamma PASS with {ALPHA if A == 'PASS' else BETA} PASS (2 of 3)"]
        if G == "FAIL":
            return "REJECT", ["escalated: Gamma FAIL"]
        if G in ("INVALID", "MISSING"):
            return "INCONCLUSIVE", [f"escalation did not produce a usable review ({G})"]
        return "INCONCLUSIVE", [f"escalated: Gamma {G}; Alpha {A} / Beta {B} do not form a PASS majority"]
    # live-deploy
    if "FAIL" in (A, B, G):
        return "REJECT", [f"live-deploy unanimity broken by FAIL (Alpha {A}, Beta {B}, Gamma {G})"]
    if A == B == G == "PASS":
        return "APPROVE", ["live-deploy: Alpha, Beta and Gamma all PASS after re-execution"]
    return "INCONCLUSIVE", [f"live-deploy requires three PASS verdicts (Alpha {A}, Beta {B}, Gamma {G})"]


# =========================================================================== config / result


@dataclass
class CouncilConfig:
    bundle_dir: Path
    gate: str = "prestate-freeze"
    project_dir: Path | None = None
    run_root: Path = Path("council_runs")
    dry_run: bool = False
    scenario: str = "consensus"
    backends: dict[str, Backend] | None = None
    alpha: str = "auto"
    alpha_model: str | None = None
    beta_model: str | None = None
    gamma_model: str = DEFAULT_GAMMA_MODEL
    gamma_effort: str = "high"
    provider_timeout_s: float = 1800.0
    lock_timeout_s: float | None = 3600.0
    sandbox_timeout_s: float = 120.0
    n_resamples: int = schemas.BOOTSTRAP_MIN_RESAMPLES
    ci_level: float = schemas.BOOTSTRAP_MIN_CI_LEVEL
    seal_profile: str = "strict"
    use_coreutils: bool = True
    expected_bundle_sha256: str | None = None
    review_anyway: bool = False
    pytest_timeout_s: float = 900.0
    quiet: bool = False


@dataclass
class CouncilResult:
    decision: str
    exit_code: int
    run_id: str
    run_dir: Path
    read_md: Path
    read_json: Path
    record: dict


class Console:
    def __init__(self, out: TextIO, quiet: bool = False):
        self.out = out
        self.quiet = quiet

    def __call__(self, line: str = "") -> None:
        if not self.quiet:
            print(line, file=self.out, flush=True)

    def section(self, title: str) -> None:
        self()
        self(f"== {title} ==")


def _fmt(x: Any, nd: int = 2) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return str(x)


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _default_backends(cfg: CouncilConfig) -> dict[str, Backend]:
    return {
        ALPHA: make_alpha_backend(cfg.alpha, model=cfg.alpha_model),
        BETA: CodexBackend(model=cfg.beta_model),
        GAMMA: AnthropicBackend(cfg.gamma_model, effort=cfg.gamma_effort, timeout_s=cfg.provider_timeout_s),
    }


# =========================================================================== orchestration


def run_council(cfg: CouncilConfig, out: TextIO | None = None) -> CouncilResult:
    if cfg.gate not in schemas.COUNCIL_GATES:
        raise ValueError(f"--gate must be one of {', '.join(schemas.COUNCIL_GATES)}")
    say = Console(out or sys.stdout, cfg.quiet)
    t_start = time.monotonic()
    spec = BundleSpec.load(cfg.bundle_dir, project_dir=cfg.project_dir)
    run_root = Path(cfg.run_root).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    pre_digest = sha256_file(spec.manifest) if spec.manifest.is_file() else "0" * 64
    created = _utcnow()
    run_id = f"{created.strftime('%Y%m%dT%H%M%SZ')}-{pre_digest[:8]}-{secrets.token_hex(2)}"
    run_dir = run_root / run_id
    run_dir.mkdir(parents=True)
    mode = "dry-run: stub providers, zero tokens" if cfg.dry_run else "live providers"
    rec: dict[str, Any] = {
        "council_version": __version__, "schema_version": schemas.SCHEMA_VERSION, "run_id": run_id,
        "created_at": created.isoformat(timespec="seconds"), "gate": cfg.gate, "dry_run": cfg.dry_run,
        "scenario": cfg.scenario if cfg.dry_run else None,
        "bundle": {"name": spec.name, "root": str(spec.root), "sha256": None},
        "stage0": None, "referee": None, "reviews": {}, "providers": {}, "prompts": {},
        "escalation": {"required": False, "reasons": [], "performed": False, "skipped": None},
        "post_review_seal": None, "decision": None, "exit_code": None, "rationale": [],
        "tokens": {"stage0": 0, "referee": 0, "providers_called": 0},
    }
    say(f"pm-maker council {__version__} | gate={cfg.gate} | {mode}")
    say(f"bundle : {spec.name}  ({spec.root})")
    say(f"run    : {run_id}")

    lock = FlockLock(run_root / "council.lock", blocking=False)
    try:
        lock.acquire()
    except LockBusy:
        say("council.lock is held by another council run: refusing to run concurrently")
        return _finish(rec, "BLOCKED", ["another council run holds council.lock (flock)"], run_dir, run_root,
                       say, t_start, lock=None)
    try:
        return _pipeline(cfg, spec, rec, run_dir, run_root, say, t_start, lock)
    finally:
        lock.release()


def _pipeline(cfg: CouncilConfig, spec: BundleSpec, rec: dict, run_dir: Path, run_root: Path, say: Console,
              t_start: float, lock: FlockLock) -> CouncilResult:
    # ---------------------------------------------------------------- Stage 0
    say.section("Stage 0 | zero-token pre-flight")
    report = run_stage0(bundle_dir=spec.root, seal_file=spec.seal_file, manifest=spec.manifest,
                        project_dir=spec.project_dir, seal_profile=cfg.seal_profile,
                        use_coreutils=cfg.use_coreutils and shutil.which("sha256sum") is not None,
                        pytest_timeout_s=cfg.pytest_timeout_s)
    man = report.by_name("sha256_manifest")
    digest = man.data.get("bundle_sha256")
    rec["bundle"]["sha256"] = digest
    if cfg.expected_bundle_sha256 and man.status == PASS:
        pinned = cfg.expected_bundle_sha256.lower()
        report.results.append(GateResult(
            "bundle_pin", PASS if digest == pinned else FAIL,
            "bundle digest matches the pinned prestate" if digest == pinned
            else f"bundle digest {digest[:16]}... != pinned {pinned[:16]}..."))
    for r in report.results:
        extra = ""
        if r.name == "sha256_manifest" and r.data.get("coreutils_check") is not None:
            extra = f" [coreutils sha256sum --check: {'agrees' if r.data['coreutils_check'] else 'DISAGREES'}]"
        say(f"  {r.status:<5} {r.name:<16} {r.summary}{extra}")
        for d in r.details[:8]:
            say(f"        - {d}")
    say(f"  tokens spent: {report.tokens_spent}")
    rec["stage0"] = report.to_dict()
    if not report.passed:
        failed = [r.name for r in report.results if r.blocking]
        return _finish(rec, "BLOCKED", [f"Stage 0 failed: {', '.join(failed)}; no provider was called"], run_dir,
                       run_root, say, t_start, lock)

    # ---------------------------------------------------------------- Stage 1
    say.section("Stage 1 | deterministic referee (zero tokens)")
    sealed = sealed_paths_from(spec.seal_file, spec.root)
    try:
        sandbox = DuckDBSandbox(SandboxConfig(database=spec.database, data_dirs=spec.data_dirs,
                                              denied_paths=tuple(sealed), timeout_s=cfg.sandbox_timeout_s))
        settings = sandbox.settings()
    except (SandboxPolicyError, FileNotFoundError) as exc:
        return _finish(rec, "BLOCKED", [f"sandbox refused to start: {exc}"], run_dir, run_root, say, t_start, lock)
    say(f"  sandbox: access_mode={settings['access_mode']} memory_limit={settings['memory_limit']} "
        f"threads={settings['threads']} external_access={settings['enable_external_access']} "
        f"config_locked={settings['lock_configuration']}")
    metrics_sql = parse_named_sql(spec.metrics_sql.read_text(encoding="utf-8")) if spec.metrics_sql else {}
    try:
        referee = compute_referee(sandbox, bundle_sha256=digest, window=spec.window, metrics_sql=metrics_sql,
                                  n_resamples=cfg.n_resamples, ci_level=cfg.ci_level)
    except Exception as exc:  # data contract violated: the gates cannot be established
        rec["referee"] = {"error": f"{type(exc).__name__}: {exc}"}
        return _finish(rec, "REJECT", [f"referee could not recompute the gates: {exc}"], run_dir, run_root, say,
                       t_start, lock)
    rec["referee"] = referee.to_dict()
    rec["sandbox_settings"] = settings
    _print_referee(say, referee)
    if not referee.all_gates_pass and not cfg.review_anyway:
        failed = [g for g, ok in referee.gates.items() if not ok]
        return _finish(rec, "REJECT", [f"referee: pre-registered gate(s) failed: {', '.join(failed)}; "
                                       "rejected before any model call (zero tokens)"], run_dir, run_root, say,
                       t_start, lock)

    # ---------------------------------------------------------------- Stage 2
    say.section("Stage 2 | blind parallel reviews")
    packet = build_packet(spec, digest, sandbox, sealed, referee, metrics_sql)
    prompts = {rid: build_review_prompt(packet, rid, cfg.gate) for rid in (ALPHA, BETA)}
    (run_dir / "prompts").mkdir()
    for rid, p in prompts.items():
        (run_dir / "prompts" / f"{rid}.txt").write_text(p.combined(), encoding="utf-8")
        rec["prompts"][rid] = p.sha256()
    if cfg.backends is not None:
        backends = cfg.backends
    elif cfg.dry_run:
        from .demo import stub_backends

        backends = stub_backends(sandbox, scenario=cfg.scenario)
    else:
        backends = _default_backends(cfg)
    for rid in (ALPHA, BETA, GAMMA):
        ok, why = backends[rid].available()
        say(f"  {rid:<15} -> {backends[rid].describe():<34} {'ready' if ok else 'UNAVAILABLE: ' + why}")
    say(f"  blind: each reviewer gets only its own prompt (sha256 Alpha {rec['prompts'][ALPHA][:12]}..., "
        f"Beta {rec['prompts'][BETA][:12]}...); parallel threads, flock per provider")
    lock_dir = run_root / "locks"
    try:
        calls = run_parallel({rid: (backends[rid], prompts[rid]) for rid in (ALPHA, BETA)},
                             schema=schemas.provider_schema,
                             timeout_s=cfg.provider_timeout_s, lock_dir=lock_dir, lock_timeout_s=cfg.lock_timeout_s)
    except PermissionError as exc:
        return _finish(rec, "BLOCKED", [f"secret blocker refused to send a prompt: {exc}"], run_dir, run_root, say,
                       t_start, lock)
    rec["tokens"]["providers_called"] += sum(1 for c in calls.values() if c.ok)
    reproducer = Reproducer(sandbox)
    assessments: dict[str, Assessment] = {}
    (run_dir / "raw").mkdir()
    for rid in (ALPHA, BETA):
        c = calls[rid]
        (run_dir / "raw" / f"{rid}.txt").write_text(c.text or f"<no output: {c.error}>", encoding="utf-8")
        rec["providers"][rid] = c.to_dict()
        assessments[rid] = assess(c, gate=cfg.gate, bundle_sha256=digest, reproducer=reproducer, referee=referee)
        _print_assessment(say, assessments[rid], c)
    a, b = assessments[ALPHA], assessments[BETA]

    # ---------------------------------------------------------------- Stage 3
    say.section(f"Stage 3 | escalation policy ({cfg.gate})")
    reasons, skip = escalation_plan(cfg.gate, a, b)
    rec["escalation"].update(required=bool(reasons) and skip is None, reasons=reasons, skipped=skip)
    g: Assessment | None = None
    if reasons and skip is None:
        for r in reasons:
            say(f"  reason: {r}")
        gprompt = build_escalation_prompt(
            packet, cfg.gate,
            reviews={rid: (x.review if x.valid else {"invalid": True, "errors": x.errors}) for rid, x in assessments.items()},
            reproduction_log=[r.to_dict() for x in assessments.values() for r in x.repro],
            referee=referee.to_dict(), reasons=reasons)
        (run_dir / "prompts" / f"{GAMMA}.txt").write_text(gprompt.combined(), encoding="utf-8")
        rec["prompts"][GAMMA] = gprompt.sha256()
        try:
            gc = invoke(backends[GAMMA], gprompt, reviewer_id=GAMMA, schema=schemas.provider_schema(GAMMA),
                        timeout_s=cfg.provider_timeout_s,
                        lock_dir=lock_dir, lock_timeout_s=cfg.lock_timeout_s)
        except PermissionError as exc:
            return _finish(rec, "BLOCKED", [f"secret blocker refused to send the escalation prompt: {exc}"], run_dir,
                           run_root, say, t_start, lock)
        rec["tokens"]["providers_called"] += int(gc.ok)
        (run_dir / "raw" / f"{GAMMA}.txt").write_text(gc.text or f"<no output: {gc.error}>", encoding="utf-8")
        rec["providers"][GAMMA] = gc.to_dict()
        g = assess(gc, gate=cfg.gate, bundle_sha256=digest, reproducer=reproducer, referee=referee)
        assessments[GAMMA] = g
        rec["escalation"]["performed"] = True
        _print_assessment(say, g, gc)
    else:
        say(f"  no escalation: {skip or 'both blind reviews PASS cleanly (reproduced, consistent with the referee)'}")
    rec["reviews"] = {rid: x.to_dict() for rid, x in assessments.items()}

    # ---------------------------------------------------------------- seal re-check + decision
    say.section("Decision")
    post = verify_seal(spec.seal_file, spec.root, profile=cfg.seal_profile)
    rec["post_review_seal"] = asdict(post)
    say(f"  post-review seal re-check: {post.status} ({post.summary})")
    if post.blocking:
        return _finish(rec, "BLOCKED", ["the sealed hold-out changed during the review: " + "; ".join(post.details[:3])],
                       run_dir, run_root, say, t_start, lock)
    decision, why = decide(cfg.gate, a, b, g, escalated=rec["escalation"]["performed"])
    return _finish(rec, decision, why, run_dir, run_root, say, t_start, lock)


def _print_referee(say: Console, ref: RefereeReport) -> None:
    say(f"  window {ref.window_start}..{ref.window_end} ({ref.window_days} days)")
    st = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
    s, q, bt, mg, hs = ref.settle_cw, ref.queue_position, ref.clustered_bootstrap, ref.move_g, ref.half_split
    say(f"  {st(s['passed']):<5} settle_cw            total {_fmt(s['value'])}, "
        f"{'settlement-marked' if s['settlement_marked'] else 'NOT settlement-marked'}")
    qtxt = f"Q={q['q_assumed']}" + (" (verified Q=0)" if q["q_assumed"] == 0 and q["q0_verified"] else
                                    " (conservative haircut)" if q["q_assumed"] == schemas.Q_CONSERVATIVE else "")
    say(f"  {st(q['passed']):<5} queue_position       {qtxt}")
    say(f"  {st(bt['passed']):<5} clustered_bootstrap  CI_low {_fmt(bt['ci_low'])} (governing: {bt['governing_scheme']}; "
        f"{bt['n_resamples']:,} resamples; {bt['ci_level']:.0%} percentile CI)")
    for name, sc in bt["schemes"].items():
        say(f"          {name:<38} [{_fmt(sc['ci_low'])}, {_fmt(sc['ci_high'])}]  clusters={sc['clusters']}")
    say(f"  {st(mg['passed']):<5} move_g               z = {_fmt(mg['z'], 3)} (threshold <= {schemas.MOVE_G_Z_MAX}; "
        f"n={mg['n']})")
    f1, f2 = hs["first_half"], hs["second_half"]
    say(f"  {st(hs['passed']):<5} half_split           {f1['start']}..{f1['end']}: {_fmt(f1['settle_cw'])} "
        f"({f1['data_days']}/15 days) | {f2['start']}..{f2['end']}: {_fmt(f2['settle_cw'])} ({f2['data_days']}/15 days)")
    for n in ref.notes:
        say(f"        note: {n}")
    say(f"  referee: {'ALL GATES PASS' if ref.all_gates_pass else 'GATE FAILURE'} in {ref.elapsed_s:.2f}s, tokens spent: 0")


def _print_assessment(say: Console, a: Assessment, call: CallResult) -> None:
    say(f"  {a.reviewer_id} [{call.backend}] {call.elapsed_s:.2f}s"
        + (f" (waited {call.lock_wait_s:.2f}s for provider lock)" if call.lock_wait_s > 0.05 else ""))
    if call.meta.get("fallback_used"):
        say(f"    served by {call.meta.get('served_model')} via server-side fallback "
            f"(requested {call.meta.get('requested_model')})")
    if not a.valid:
        say(f"    INVALID review ({len(a.errors)} problem(s)):")
        for e in a.errors[:6]:
            say(f"      - {e}")
        return
    sc, ec = a.status_counts, a.effective_status_counts
    say(f"    verdict {a.verdict} -> effective {a.effective} | claims VERIFIED {sc['VERIFIED']} SUPPORTED "
        f"{sc['SUPPORTED']} HYPOTHESIS {sc['HYPOTHESIS']} UNKNOWN {sc['UNKNOWN']}"
        + ("" if sc == ec else f" (after re-execution: V{ec['VERIFIED']} S{ec['SUPPORTED']} H{ec['HYPOTHESIS']} "
                               f"U{ec['UNKNOWN']})"))
    ok = sum(1 for r in a.repro if r.ok and r.agrees is not False)
    say(f"    reproductions re-executed in sandbox: {ok}/{len(a.repro)} agree; gates reported passing: "
        f"{sum(a.gate_results.values())}/5; referee discrepancies: {len(a.discrepancies)} "
        f"({a.material_discrepancies} material)")
    for r in a.repro:
        if not r.ok or r.agrees is False:
            target = r.expected if r.expected is not None else r.reported
            say(f"      x {r.item} ({r.language}): got {_fmt(r.value, 6)}, claimed {_fmt(target, 6)}"
                + (f" | {r.error}" if r.error else ""))
    for d in a.downgraded:
        say(f"      downgraded {d}")
    for d in a.discrepancies[:5]:
        say(f"      {d}")
    for f in a.red_flags[:4]:
        say(f"      red flag {f['severity']} {f['rubric_item']} ({f['citation_key']}): {textwrap.shorten(f['description'], 150, placeholder=' ...')}")
    for n in a.notes:
        say(f"      {n}")


# =========================================================================== READ report


def _finish(rec: dict, decision: str, rationale: list[str], run_dir: Path, run_root: Path, say: Console,
            t_start: float, lock: FlockLock | None) -> CouncilResult:
    rec["decision"] = decision
    rec["exit_code"] = EXIT_CODES[decision]
    rec["rationale"] = rationale
    rec["elapsed_s"] = round(time.monotonic() - t_start, 3)
    cited: set[str] = set()
    for r in rec.get("reviews", {}).values():
        cited |= set(r.get("citations") or [])
    rec["citations_used"] = sorted(cited)
    read_json = run_dir / "READ.json"
    read_md = run_dir / "READ.md"
    read_json.write_text(json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    read_md.write_text(render_read_md(rec), encoding="utf-8")
    line = {"run_id": rec["run_id"], "created_at": rec["created_at"], "gate": rec["gate"], "decision": decision,
            "exit_code": rec["exit_code"], "bundle_sha256": rec["bundle"]["sha256"], "dry_run": rec["dry_run"],
            "read_json": str(read_json)}
    ledger = run_root / "ledger.jsonl"
    with FlockLock(run_root / "ledger.lock"):
        with open(ledger, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, sort_keys=True) + "\n")
    say()
    say(f"DECISION: {decision} (exit {rec['exit_code']})")
    for r in rationale:
        say(f"  - {r}")
    say(f"READ report: {read_md}")
    say(f"             {read_json}")
    say(f"tokens: stage0=0 referee=0 provider_calls={rec['tokens']['providers_called']}"
        f"{' (stubs: zero tokens)' if rec['dry_run'] else ''} | elapsed {rec['elapsed_s']:.2f}s")
    return CouncilResult(decision, rec["exit_code"], rec["run_id"], run_dir, read_md, read_json, rec)


def render_read_md(rec: dict) -> str:
    L: list[str] = []
    b = rec["bundle"]
    L += [f"# Council READ: {b['name']}", "",
          "| field | value |", "|---|---|",
          f"| Decision | **{rec['decision']}** (exit {rec['exit_code']}) |",
          f"| Gate | `{rec['gate']}` |",
          f"| Bundle sha256 | `{b['sha256'] or 'n/a'}` |",
          f"| Run | `{rec['run_id']}` ({rec['created_at']}) |",
          f"| Mode | {'dry run (stub providers, zero tokens)' if rec['dry_run'] else 'live providers'} |",
          f"| Council | {rec['council_version']} / schema {rec['schema_version']} |", "",
          "## Rationale", ""]
    L += [f"- {r}" for r in rec["rationale"]] + [""]
    if rec.get("stage0"):
        L += ["## Stage 0: zero-token pre-flight", "", "| check | status | summary |", "|---|---|---|"]
        for r in rec["stage0"]["results"]:
            L.append(f"| {r['name']} | {r['status']} | {r['summary']} |")
        for r in rec["stage0"]["results"]:
            for d in r["details"][:10]:
                L.append(f"- `{r['name']}`: {d}")
        L.append("")
    ref = rec.get("referee")
    if ref and "gates" in ref:
        L += ["## Stage 1: deterministic referee (zero tokens)", "",
              f"Window {ref['window_start']}..{ref['window_end']} ({ref['window_days']} days).", "",
              "| gate | referee value | rule | result |", "|---|---|---|---|"]
        s, q, bt, mg, hs = (ref[k] for k in ("settle_cw", "queue_position", "clustered_bootstrap", "move_g", "half_split"))
        pf = lambda ok: "PASS" if ok else "**FAIL**"  # noqa: E731
        L.append(f"| settle_cw | {_fmt(s['value'])} ({'settlement-marked' if s['settlement_marked'] else 'not settlement-marked'}) | > 0, settlement-marked | {pf(s['passed'])} |")
        L.append(f"| queue_position | Q={q['q_assumed']} (q0_verified={q['q0_verified']}) | Q=10, or Q=0 verified | {pf(q['passed'])} |")
        L.append(f"| clustered_bootstrap | CI_low {_fmt(bt['ci_low'])} ({bt['governing_scheme']}) | n >= 20,000, level >= 95%, CI_low > 0 | {pf(bt['passed'])} |")
        L.append(f"| move_g | z = {_fmt(mg['z'], 3)} (n={mg['n']}) | z <= {schemas.MOVE_G_Z_MAX} | {pf(mg['passed'])} |")
        L.append(f"| half_split | {_fmt(hs['first_half']['settle_cw'])} / {_fmt(hs['second_half']['settle_cw'])} | both 15-day halves > 0 | {pf(hs['passed'])} |")
        L += ["", "| bootstrap scheme | CI_low | CI_high | clusters | seed |", "|---|---|---|---|---|"]
        order = ("rows", "cols", "twoway")  # READ.json is key-sorted; render in a fixed order either way
        for name, sc in sorted(bt["schemes"].items(),
                               key=lambda kv: (order.index(kv[1]["kind"]) if kv[1]["kind"] in order else 9, kv[0])):
            L.append(f"| {name} | {_fmt(sc['ci_low'])} | {_fmt(sc['ci_high'])} | {sc['clusters']} | {sc['seed']} |")
        L += [""] + [f"- note: {n}" for n in ref["notes"]] + ([""] if ref["notes"] else [])
    elif ref:
        L += ["## Stage 1: deterministic referee", "", f"Error: {ref.get('error')}", ""]
    if rec.get("reviews"):
        L += ["## Reviews", "", "| reviewer | backend | verdict | effective | V/S/H/U | reproductions agree | referee discrepancies |",
              "|---|---|---|---|---|---|---|"]
        for rid, r in rec["reviews"].items():
            sc = r.get("status_counts") or {}
            vshu = "/".join(str(sc.get(k, 0)) for k in ("VERIFIED", "SUPPORTED", "HYPOTHESIS", "UNKNOWN")) if sc else "-"
            agree = sum(1 for x in r["repro"] if x["ok"] and x["agrees"] is not False)
            L.append(f"| {rid} | {r['backend']} | {r['verdict'] or 'n/a'} | **{r['effective']}** | {vshu} | "
                     f"{agree}/{len(r['repro'])} | {len(r['discrepancies'])} ({r['material_discrepancies']} material) |")
        L.append("")
        for rid, r in rec["reviews"].items():
            L += [f"### {rid}", ""]
            if not r["valid"]:
                L += ["Invalid review:", ""] + [f"- {e}" for e in r["errors"]] + [""]
                continue
            L += [r["rationale"], ""]
            for n in r["notes"] + r["downgraded"]:
                L.append(f"- {n}")
            for d in r["discrepancies"]:
                L.append(f"- {d}")
            for f in r["red_flags"]:
                L.append(f"- red flag {f['severity']} {f['rubric_item']} ({f['citation_key']}): {f['description']}")
            for act in r["required_actions"]:
                L.append(f"- required action: {act}")
            claims = (r.get("review") or {}).get("epistemic_claims", [])
            if claims:
                L += ["", "| claim | status | statement | academic basis |", "|---|---|---|---|"]
                for c in claims:
                    basis = "; ".join(f"{x['citation_key']} ({x['rubric_item']})" for x in c["academic_basis"])
                    stmt = c["statement"].replace("|", "/").replace("\n", " ")
                    L.append(f"| {c['claim_id']} | {c['status']} | {stmt} | {basis} |")
            L.append("")
        L += ["## Reproduction log (re-executed in the read-only sandbox)", "",
              "| reviewer | item | lang | claimed | got | agrees | error |", "|---|---|---|---|---|---|---|"]
        for rid, r in rec["reviews"].items():
            for x in r["repro"]:
                target = x["expected"] if x["expected"] is not None else x["reported"]
                L.append(f"| {rid} | {x['item']} | {x['language']} | {_fmt(target, 6)} | {_fmt(x['value'], 6)} | "
                         f"{x['agrees']} | {(x['error'] or '').replace('|', '/')[:120]} |")
        L.append("")
    esc = rec["escalation"]
    if rec.get("reviews"):
        L += ["## Escalation", ""]
        if esc["performed"]:
            L.append("Escalated to Reviewer_Gamma:")
        elif esc["skipped"]:
            L.append(f"Not escalated: {esc['skipped']}.")
        else:
            L.append("Not escalated: both blind reviews PASS cleanly.")
        L += [f"- {r}" for r in esc["reasons"]] + [""]
    if rec.get("post_review_seal"):
        p = rec["post_review_seal"]
        L += ["## Post-review seal re-check", "", f"{p['status']}: {p['summary']}", ""]
    if rec.get("citations_used"):
        L += ["## Academic basis cited by the reviews", ""]
        for k in rec["citations_used"]:
            L.append(f"- `{k}`: {citations.get(k).reference()}")
        L.append("")
    L += ["## Provenance", "", "| reviewer | backend | model | ok | elapsed s | prompt sha256 |", "|---|---|---|---|---|---|"]
    for rid, p in rec.get("providers", {}).items():
        meta = p.get("meta") or {}
        model = p["model"] or ""
        if meta.get("fallback_used"):
            model = f"{model} -> served by {meta.get('served_model')} (server-side fallback)"
        elif meta.get("served_model") and meta["served_model"] != model:
            model = f"{model} (served: {meta['served_model']})"
        L.append(f"| {rid} | {p['backend']} | {model} | {p['ok']} | {p['elapsed_s']:.2f} | "
                 f"`{(p['prompt_sha256'] or '')[:16]}...` |")
    L += ["", f"Tokens: Stage 0 = 0, referee = 0, provider calls = {rec['tokens']['providers_called']}"
          f"{' (stub providers)' if rec['dry_run'] else ''}. Elapsed {rec.get('elapsed_s', 0):.2f}s.", ""]
    return "\n".join(L)


# =========================================================================== CLI


def _add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--gate", choices=schemas.COUNCIL_GATES, default="prestate-freeze",
                   help="decision policy (default: prestate-freeze)")
    p.add_argument("--run-root", type=Path, default=None, help="where run folders and the ledger go")
    p.add_argument("--alpha", choices=("auto", "colab", "agy"), default="auto",
                   help="Reviewer_Alpha backend: google.colab.ai inside Colab, else agy -p (default: auto)")
    p.add_argument("--alpha-model", default=None)
    p.add_argument("--beta-model", default=None, help="codex exec -m MODEL")
    p.add_argument("--gamma-model", default=DEFAULT_GAMMA_MODEL)
    p.add_argument("--gamma-effort", default="high", choices=("low", "medium", "high", "xhigh", "max"))
    p.add_argument("--timeout", type=float, default=1800.0, help="per provider call, seconds")
    p.add_argument("--sandbox-timeout", type=float, default=120.0, help="per reproduction, seconds")
    p.add_argument("--resamples", type=int, default=schemas.BOOTSTRAP_MIN_RESAMPLES)
    p.add_argument("--seal-profile", choices=("strict", "portable"), default="strict",
                   help="portable ignores inode/ctime/owner (use after copying the bundle)")
    p.add_argument("--expect-sha256", default=None, help="pin the bundle digest (prestate freeze)")
    p.add_argument("--review-anyway", action="store_true",
                   help="call reviewers even when the referee already failed a gate")
    p.add_argument("--quiet", action="store_true")


def _config_from(args: argparse.Namespace, bundle: Path, *, dry_run: bool, scenario: str,
                 project_dir: Path | None, run_root: Path) -> CouncilConfig:
    return CouncilConfig(
        bundle_dir=bundle, gate=args.gate, project_dir=project_dir, run_root=run_root, dry_run=dry_run,
        scenario=scenario, alpha=args.alpha, alpha_model=args.alpha_model, beta_model=args.beta_model,
        gamma_model=args.gamma_model, gamma_effort=args.gamma_effort, provider_timeout_s=args.timeout,
        sandbox_timeout_s=args.sandbox_timeout, n_resamples=args.resamples, seal_profile=args.seal_profile,
        expected_bundle_sha256=args.expect_sha256, review_anyway=args.review_anyway, quiet=args.quiet)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m council",
                                 description="pm-maker adversarial model council (exit: APPROVE 0, REJECT 1, "
                                             "BLOCKED 2, INCONCLUSIVE 3)")
    ap.add_argument("--version", action="version", version=f"council {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run the council on a bundle")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--project-dir", type=Path, default=None, help="pm-maker checkout for the baseline pytest")
    p.add_argument("--dry-run", action="store_true", help="stub providers (zero tokens)")
    p.add_argument("--scenario", default="consensus", help="stub behaviour for --dry-run")
    _add_run_args(p)

    d = sub.add_parser("demo", help="build a synthetic bundle and run a dry-run council on it")
    from .demo import SCENARIOS

    d.add_argument("--scenario", default="consensus", choices=(*SCENARIOS, "all"))
    d.add_argument("--workdir", type=Path, default=None, help="default: a new temporary directory")
    d.add_argument("--brief", action="store_true", help="one line per run (for --scenario all)")
    _add_run_args(d)

    s0 = sub.add_parser("stage0", help="zero-token pre-flight only")
    s0.add_argument("--bundle", type=Path, required=True)
    s0.add_argument("--project-dir", type=Path, default=None)
    s0.add_argument("--seal-profile", choices=("strict", "portable"), default="strict")

    rf = sub.add_parser("referee", help="deterministic gate recomputation only (zero tokens)")
    rf.add_argument("--bundle", type=Path, required=True)
    rf.add_argument("--resamples", type=int, default=schemas.BOOTSTRAP_MIN_RESAMPLES)

    se = sub.add_parser("seal", help="close the oven: lock and record hold-out metadata")
    se.add_argument("--root", type=Path, required=True)
    se.add_argument("--path", action="append", required=True, help="relative path to seal (repeatable)")
    se.add_argument("--seal-file", type=Path, default=None)
    se.add_argument("--no-lock", action="store_true", help="record metadata without chmod")
    se.add_argument("--force", action="store_true", help="overwrite an existing seal record (re-baselines the guard)")

    mf = sub.add_parser("manifest", help="write a sha256sum-compatible MANIFEST.sha256")
    mf.add_argument("--root", type=Path, required=True)
    mf.add_argument("--exclude", type=Path, action="append", default=[])

    sc = sub.add_parser("schema", help="print or write the review JSON Schema")
    sc.add_argument("--write", action="store_true", help=f"write {schemas.SCHEMA_PATH.name}")
    sc.add_argument("--provider", action="store_true", help="the provider-safe subset")
    sc.add_argument("--check", action="store_true", help="exit 1 if schema.json is stale")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _dispatch(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 64


def _dispatch(args: argparse.Namespace) -> int:
    from . import stage0_gates as s0

    if args.cmd == "run":
        root = args.run_root or Path("council_runs")
        cfg = _config_from(args, args.bundle, dry_run=args.dry_run, scenario=args.scenario,
                           project_dir=args.project_dir, run_root=root)
        return run_council(cfg).exit_code
    if args.cmd == "demo":
        from .demo import run_demo

        return run_demo(args)
    if args.cmd == "stage0":
        spec = BundleSpec.load(args.bundle, project_dir=args.project_dir)
        rep = s0.run_stage0(bundle_dir=spec.root, seal_file=spec.seal_file, manifest=spec.manifest,
                            project_dir=spec.project_dir, seal_profile=args.seal_profile,
                            use_coreutils=shutil.which("sha256sum") is not None)
        for r in rep.results:
            print(f"{r.status:<5} {r.name:<16} {r.summary}")
            for d in r.details[:20]:
                print(f"      - {d}")
        print(f"Stage 0 {'PASSED' if rep.passed else 'FAILED'} (tokens spent: 0)")
        return 0 if rep.passed else 2
    if args.cmd == "referee":
        spec = BundleSpec.load(args.bundle)
        sealed = s0.sealed_paths_from(spec.seal_file, spec.root) if spec.seal_file.exists() else []
        sb = DuckDBSandbox(SandboxConfig(database=spec.database, data_dirs=spec.data_dirs, denied_paths=tuple(sealed)))
        digest = sha256_file(spec.manifest) if spec.manifest.exists() else "0" * 64
        msql = parse_named_sql(spec.metrics_sql.read_text(encoding="utf-8")) if spec.metrics_sql else {}
        ref = compute_referee(sb, bundle_sha256=digest, window=spec.window, metrics_sql=msql, n_resamples=args.resamples)
        _print_referee(Console(sys.stdout), ref)
        return 0 if ref.all_gates_pass else 1
    if args.cmd == "seal":
        root = args.root.resolve()
        seal_file = args.seal_file or root / "holdout.seal.json"
        if seal_file.exists() and not args.force:
            print(f"error: {seal_file} already exists: the oven is closed. Re-sealing re-baselines the guard and "
                  "would hide any change since the original seal; pass --force only if that is intended.",
                  file=sys.stderr)
            return 64
        rec = s0.create_seal(root, args.path, seal_file, lock=not args.no_lock)
        print(f"sealed {len(rec['entries'])} entries under {', '.join(rec['roots'])} -> {seal_file}")
        return 0
    if args.cmd == "manifest":
        root = args.root.resolve()
        excl = [(root / p) if not p.is_absolute() else p for p in args.exclude]
        seal = root / "holdout.seal.json"
        if seal.exists():
            excl += s0.sealed_paths_from(seal, root)
        path = s0.write_manifest(root, exclude=excl)
        print(f"wrote {path} (bundle sha256 {s0.bundle_digest(path)})")
        return 0
    if args.cmd == "schema":
        if args.check:
            current = schemas.load_schema() if schemas.SCHEMA_PATH.exists() else None
            fresh = schemas.build_json_schema()
            print("schema.json is up to date" if current == fresh else "schema.json is STALE: run `schema --write`")
            return 0 if current == fresh else 1
        if args.write:
            print(f"wrote {schemas.write_schema()}")
            return 0
        print(json.dumps(schemas.provider_schema() if args.provider else schemas.build_json_schema(), indent=1))
        return 0
    raise ValueError(f"unknown command {args.cmd}")  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
