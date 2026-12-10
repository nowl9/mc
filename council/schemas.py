"""Strict JSON output contract for council reviews.

Two validators enforce the same contract and both must pass:

* pydantic v2 models in strict mode (``extra="forbid"``, no coercion, no NaN or
  Infinity), with cross-field validators for the gate logic, and
* the exported JSON Schema (draft 2020-12, ``council/schema.json``), which
  encodes the same gate logic as bidirectional ``if``/``then`` rules
  (``passed`` is true if and only if the reported numbers satisfy the gate).

The pass/fail arithmetic lives in the pure ``*_gate`` functions below. The
council's own deterministic referee (``council.metrics``) uses the same
functions, so the thresholds have a single source of truth.

Providers cannot enforce conditional schemas or numeric bounds, so
:func:`provider_schema` derives the shape-only subset (types, enums, required
keys, ``additionalProperties: false``) that structured-output modes accept.
Everything removed there is checked again locally by :func:`validate_review`.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .citations import CITATION_KEYS
from .prompts import RUBRIC_IDS

SCHEMA_VERSION = "pm-maker-council/1.0"
SCHEMA_ID = "urn:pm-maker:council:review:1.0"
SCHEMA_PATH = Path(__file__).with_name("schema.json")

# Pre-registered thresholds (single source of truth).
Q_CONSERVATIVE = 10
Q_FRONT = 0
BOOTSTRAP_MIN_RESAMPLES = 20_000
BOOTSTRAP_MIN_CI_LEVEL = 0.95
MOVE_G_Z_MAX = -1.645
HALF_WINDOW_DAYS = 15
EXECUTABLE_LANGUAGES = ("sql", "python")
GATE_NAMES = ("settle_cw", "queue_position", "clustered_bootstrap", "move_g", "half_split")

Verdict = Literal["PASS", "FAIL", "INCONCLUSIVE"]
EpistemicStatus = Literal["VERIFIED", "SUPPORTED", "HYPOTHESIS", "UNKNOWN"]
ReviewerId = Literal["Reviewer_Alpha", "Reviewer_Beta", "Reviewer_Gamma"]
CouncilGate = Literal["routine", "prestate-freeze", "live-deploy"]
Language = Literal["sql", "python", "none"]
Severity = Literal["BLOCKER", "MAJOR", "MINOR"]
ClusterDim = Literal["market", "event", "day", "series"]
CitationKey = Literal[CITATION_KEYS]  # type: ignore[valid-type]
RubricId = Literal[RUBRIC_IDS]  # type: ignore[valid-type]

REVIEWER_IDS: tuple[str, ...] = ("Reviewer_Alpha", "Reviewer_Beta", "Reviewer_Gamma")
COUNCIL_GATES: tuple[str, ...] = ("routine", "prestate-freeze", "live-deploy")

# --------------------------------------------------------------------------- gate arithmetic


def queue_gate(*, q_assumed: int, q0_verified: bool, q0_verification: str | None, executable: bool) -> bool:
    """Q=10 conservative haircut, or Q=0 only when verified with written evidence."""
    if not executable:
        return False
    if q_assumed == Q_CONSERVATIVE:
        return True
    return q_assumed == Q_FRONT and bool(q0_verified) and bool(q0_verification and q0_verification.strip())


def settle_cw_gate(*, settlement_marked: bool, value: float, executable: bool) -> bool:
    return bool(executable and settlement_marked and value > 0)


def bootstrap_gate(*, n_resamples: int, ci_level: float, ci_low: float, seed: int | None, executable: bool) -> bool:
    return bool(
        executable
        and n_resamples >= BOOTSTRAP_MIN_RESAMPLES
        and ci_level >= BOOTSTRAP_MIN_CI_LEVEL
        and ci_low > 0
        and seed is not None
    )


def move_g_gate(*, z: float, executable: bool) -> bool:
    return bool(executable and z <= MOVE_G_Z_MAX)


def half_split_gate(*, first_days: int, first_value: float, second_days: int, second_value: float,
                    executable: bool) -> bool:
    return bool(
        executable
        and first_days == HALF_WINDOW_DAYS
        and second_days == HALF_WINDOW_DAYS
        and first_value > 0
        and second_value > 0
    )


# --------------------------------------------------------------------------- models


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class Reproduction(_Strict):
    """Executable evidence for a claim or gate, re-run in the read-only DuckDB sandbox."""

    language: Language
    code: str = Field(max_length=20_000)
    expected: float | None
    tolerance: Annotated[float, Field(ge=0)] | None

    @property
    def executable(self) -> bool:
        return self.language in EXECUTABLE_LANGUAGES

    @model_validator(mode="after")
    def _consistent(self) -> "Reproduction":
        if self.language == "none":
            if self.code != "":
                raise ValueError("language 'none' requires code == ''")
            if self.expected is not None:
                raise ValueError("language 'none' cannot declare an expected value")
        elif not self.code.strip():
            raise ValueError(f"language {self.language!r} requires non-blank code")
        if (self.expected is None) != (self.tolerance is None):
            raise ValueError("expected and tolerance must both be null or both be numbers")
        return self


class AcademicBasis(_Strict):
    citation_key: CitationKey
    rubric_item: RubricId
    relevance: str = Field(min_length=20, max_length=600)


class EpistemicClaim(_Strict):
    claim_id: str = Field(pattern=r"^C[0-9]{1,3}$")
    statement: str = Field(min_length=10, max_length=2000)
    status: EpistemicStatus
    academic_basis: list[AcademicBasis] = Field(min_length=1, max_length=8)
    reproduction_sql_or_py: Reproduction
    falsification_test: str = Field(min_length=10, max_length=1000)

    @model_validator(mode="after")
    def _ladder(self) -> "EpistemicClaim":
        r = self.reproduction_sql_or_py
        if self.status == "VERIFIED" and (not r.executable or r.expected is None):
            raise ValueError("VERIFIED claims need an executable reproduction with an expected scalar and tolerance")
        if self.status == "SUPPORTED" and not r.executable:
            raise ValueError("SUPPORTED claims need an executable reproduction (sql or python)")
        pairs = [(b.citation_key, b.rubric_item) for b in self.academic_basis]
        if len(set(pairs)) != len(pairs):
            raise ValueError("duplicate (citation_key, rubric_item) in academic_basis")
        return self


class RedFlag(_Strict):
    rubric_item: RubricId
    severity: Severity
    citation_key: CitationKey
    description: str = Field(min_length=10, max_length=1500)


class SettleCwCheck(_Strict):
    pnl_metric: Literal["settle_cw"]
    settlement_marked: bool
    value: float
    reproduction_sql_or_py: Reproduction
    passed: bool

    @model_validator(mode="after")
    def _gate(self) -> "SettleCwCheck":
        want = settle_cw_gate(settlement_marked=self.settlement_marked, value=self.value,
                              executable=self.reproduction_sql_or_py.executable)
        if self.passed != want:
            raise ValueError(f"settle_cw.passed={self.passed} contradicts the reported numbers (rule gives {want})")
        return self


class QueuePositionCheck(_Strict):
    q_assumed: int = Field(ge=0, le=100_000)
    q0_verified: bool
    q0_verification: Annotated[str, Field(max_length=2000)] | None
    reproduction_sql_or_py: Reproduction
    passed: bool

    @model_validator(mode="after")
    def _gate(self) -> "QueuePositionCheck":
        if self.q0_verified and not (self.q0_verification and self.q0_verification.strip()):
            raise ValueError("q0_verified=true requires written q0_verification evidence")
        want = queue_gate(q_assumed=self.q_assumed, q0_verified=self.q0_verified,
                          q0_verification=self.q0_verification, executable=self.reproduction_sql_or_py.executable)
        if self.passed != want:
            raise ValueError(f"queue_position.passed={self.passed} contradicts the reported numbers (rule gives {want})")
        return self


class ClusteredBootstrapCheck(_Strict):
    n_resamples: int = Field(ge=1, le=10_000_000)
    cluster_dims: list[ClusterDim] = Field(min_length=1, max_length=4)
    ci_level: float = Field(ge=0.5, lt=1.0)
    ci_low: float
    ci_high: float
    seed: int | None
    reproduction_sql_or_py: Reproduction
    passed: bool

    @model_validator(mode="after")
    def _gate(self) -> "ClusteredBootstrapCheck":
        if len(set(self.cluster_dims)) != len(self.cluster_dims):
            raise ValueError("cluster_dims must be unique")
        if self.ci_low > self.ci_high:
            raise ValueError("ci_low must be <= ci_high")
        want = bootstrap_gate(n_resamples=self.n_resamples, ci_level=self.ci_level, ci_low=self.ci_low,
                              seed=self.seed, executable=self.reproduction_sql_or_py.executable)
        if self.passed != want:
            raise ValueError(f"clustered_bootstrap.passed={self.passed} contradicts the reported numbers "
                             f"(rule gives {want})")
        return self


class MoveGCheck(_Strict):
    z: float
    reproduction_sql_or_py: Reproduction
    passed: bool

    @model_validator(mode="after")
    def _gate(self) -> "MoveGCheck":
        want = move_g_gate(z=self.z, executable=self.reproduction_sql_or_py.executable)
        if self.passed != want:
            raise ValueError(f"move_g.passed={self.passed} contradicts z={self.z} (rule gives {want})")
        return self


class HalfWindow(_Strict):
    start: dt.date
    end: dt.date
    days: int = Field(ge=1, le=366)
    settle_cw: float

    @model_validator(mode="after")
    def _span(self) -> "HalfWindow":
        if (self.end - self.start).days + 1 != self.days:
            raise ValueError("days must equal end - start + 1 (inclusive calendar days)")
        return self


class HalfSplitCheck(_Strict):
    first_half: HalfWindow
    second_half: HalfWindow
    reproduction_sql_or_py: Reproduction
    passed: bool

    @model_validator(mode="after")
    def _gate(self) -> "HalfSplitCheck":
        if self.second_half.start != self.first_half.end + dt.timedelta(days=1):
            raise ValueError("halves must be contiguous: second_half.start == first_half.end + 1 day")
        want = half_split_gate(first_days=self.first_half.days, first_value=self.first_half.settle_cw,
                               second_days=self.second_half.days, second_value=self.second_half.settle_cw,
                               executable=self.reproduction_sql_or_py.executable)
        if self.passed != want:
            raise ValueError(f"half_split.passed={self.passed} contradicts the reported numbers (rule gives {want})")
        return self


class IndependentMetricsCheck(_Strict):
    settle_cw: SettleCwCheck
    queue_position: QueuePositionCheck
    clustered_bootstrap: ClusteredBootstrapCheck
    move_g: MoveGCheck
    half_split: HalfSplitCheck
    all_gates_pass: bool

    def gate_results(self) -> dict[str, bool]:
        return {name: getattr(self, name).passed for name in GATE_NAMES}

    @model_validator(mode="after")
    def _all(self) -> "IndependentMetricsCheck":
        want = all(self.gate_results().values())
        if self.all_gates_pass != want:
            raise ValueError(f"all_gates_pass={self.all_gates_pass} but the AND of the gates is {want}")
        return self


class CouncilReview(_Strict):
    """One reviewer's complete, strict JSON output."""

    schema_version: Literal[SCHEMA_VERSION]  # type: ignore[valid-type]
    reviewer_id: ReviewerId
    gate: CouncilGate
    bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    verdict: Verdict
    verdict_rationale: str = Field(min_length=40, max_length=4000)
    epistemic_claims: list[EpistemicClaim] = Field(min_length=1, max_length=40)
    independent_metrics_check: IndependentMetricsCheck
    red_flags: list[RedFlag] = Field(max_length=40)
    required_actions: list[Annotated[str, Field(min_length=5, max_length=500)]] = Field(max_length=20)

    @model_validator(mode="after")
    def _verdict(self) -> "CouncilReview":
        ids = [c.claim_id for c in self.epistemic_claims]
        if len(set(ids)) != len(ids):
            raise ValueError("claim_id values must be unique")
        if self.verdict == "PASS":
            if not self.independent_metrics_check.all_gates_pass:
                raise ValueError("verdict PASS requires all_gates_pass = true")
            if any(f.severity == "BLOCKER" for f in self.red_flags):
                raise ValueError("verdict PASS is incompatible with a BLOCKER red flag")
            if not any(c.status == "VERIFIED" for c in self.epistemic_claims):
                raise ValueError("verdict PASS requires at least one VERIFIED claim")
        return self

    def status_counts(self) -> dict[str, int]:
        counts = {s: 0 for s in ("VERIFIED", "SUPPORTED", "HYPOTHESIS", "UNKNOWN")}
        for c in self.epistemic_claims:
            counts[c.status] += 1
        return counts


# --------------------------------------------------------------------------- JSON Schema export

_EXEC = {"properties": {"language": {"enum": list(EXECUTABLE_LANGUAGES)}}}


def _exec_repro() -> dict:
    return {"properties": {"reproduction_sql_or_py": copy.deepcopy(_EXEC)}}


def _iff_passed(cond: dict) -> list[dict]:
    """passed == true  <=>  cond holds."""
    return [
        {"if": {"properties": {"passed": {"const": True}}}, "then": cond},
        {"if": cond, "then": {"properties": {"passed": {"const": True}}}},
    ]


def _conditionals() -> dict[str, list[dict]]:
    nonblank = {"type": "string", "pattern": r"\S"}
    half_ok = {"properties": {"days": {"const": HALF_WINDOW_DAYS}, "settle_cw": {"exclusiveMinimum": 0}}}
    all_true = {"properties": {g: {"properties": {"passed": {"const": True}}} for g in GATE_NAMES}}
    return {
        "Reproduction": [
            {"if": {"properties": {"language": {"const": "none"}}},
             "then": {"properties": {"code": {"const": ""}, "expected": {"type": "null"}}},
             "else": {"properties": {"code": {"pattern": r"\S"}}}},
            {"if": {"properties": {"expected": {"type": "null"}}},
             "then": {"properties": {"tolerance": {"type": "null"}}},
             "else": {"properties": {"tolerance": {"type": "number"}}}},
        ],
        "EpistemicClaim": [
            {"if": {"properties": {"status": {"const": "VERIFIED"}}},
             "then": {"properties": {"reproduction_sql_or_py": {"properties": {
                 "language": {"enum": list(EXECUTABLE_LANGUAGES)}, "expected": {"type": "number"}}}}}},
            {"if": {"properties": {"status": {"const": "SUPPORTED"}}},
             "then": _exec_repro()},
        ],
        "SettleCwCheck": _iff_passed({"allOf": [_exec_repro(), {"properties": {
            "settlement_marked": {"const": True}, "value": {"exclusiveMinimum": 0}}}]}),
        "QueuePositionCheck": [
            {"if": {"properties": {"q0_verified": {"const": True}}},
             "then": {"properties": {"q0_verification": nonblank}}},
            *_iff_passed({"allOf": [_exec_repro(), {"anyOf": [
                {"properties": {"q_assumed": {"const": Q_CONSERVATIVE}}},
                {"properties": {"q_assumed": {"const": Q_FRONT}, "q0_verified": {"const": True},
                                "q0_verification": nonblank}},
            ]}]}),
        ],
        "ClusteredBootstrapCheck": _iff_passed({"allOf": [_exec_repro(), {"properties": {
            "n_resamples": {"minimum": BOOTSTRAP_MIN_RESAMPLES},
            "ci_level": {"minimum": BOOTSTRAP_MIN_CI_LEVEL},
            "ci_low": {"exclusiveMinimum": 0},
            "seed": {"type": "integer"}}}]}),
        "MoveGCheck": _iff_passed({"allOf": [_exec_repro(), {"properties": {"z": {"maximum": MOVE_G_Z_MAX}}}]}),
        "HalfSplitCheck": _iff_passed({"allOf": [_exec_repro(), {"properties": {
            "first_half": half_ok, "second_half": copy.deepcopy(half_ok)}}]}),
        "IndependentMetricsCheck": [
            {"if": {"properties": {"all_gates_pass": {"const": True}}}, "then": all_true},
            {"if": copy.deepcopy(all_true), "then": {"properties": {"all_gates_pass": {"const": True}}}},
        ],
        "__root__": [
            {"if": {"properties": {"verdict": {"const": "PASS"}}},
             "then": {"properties": {
                 "independent_metrics_check": {"properties": {"all_gates_pass": {"const": True}}},
                 "red_flags": {"not": {"contains": {"properties": {"severity": {"const": "BLOCKER"}}}}},
                 "epistemic_claims": {"contains": {"properties": {"status": {"const": "VERIFIED"}}}},
             }}},
        ],
    }


def _base_schema() -> dict:
    return CouncilReview.model_json_schema(mode="validation", ref_template="#/$defs/{model}")


def build_json_schema() -> dict:
    """Canonical strict schema (what ``council/schema.json`` must contain)."""
    schema = _base_schema()
    defs = schema["$defs"]
    for name, rules in _conditionals().items():
        target = schema if name == "__root__" else defs[name]
        target["allOf"] = rules
    defs["EpistemicClaim"]["properties"]["academic_basis"]["uniqueItems"] = True
    defs["ClusteredBootstrapCheck"]["properties"]["cluster_dims"]["uniqueItems"] = True
    schema["properties"]["epistemic_claims"]["description"] = "claim_id values must be unique (checked by schemas.py)"
    ordered = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "title": "pm-maker council review",
        "description": (
            "Strict output of one council reviewer. Gate objects carry `passed` flags that must equal the "
            "pre-registered rules applied to the reported numbers (settle_cw > 0 and settlement-marked; "
            f"Q={Q_CONSERVATIVE} or verified Q={Q_FRONT}; >= {BOOTSTRAP_MIN_RESAMPLES} clustered bootstrap "
            f"resamples with CI_low > 0; Move G z <= {MOVE_G_Z_MAX}; both {HALF_WINDOW_DAYS}-day halves > 0). "
            "Cross-field rules JSON Schema cannot express (unique claim ids, date arithmetic, ci_low <= ci_high) "
            "are enforced by council/schemas.py."
        ),
    }
    ordered.update({k: v for k, v in schema.items() if k not in ordered})
    return ordered


_PROVIDER_DROP = {
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength", "maxLength",
    "pattern", "minItems", "maxItems", "uniqueItems", "allOf", "if", "then", "else", "not", "contains",
    "title", "$schema", "$id", "default",
}


def _strip(node: Any, *, in_properties: bool = False) -> Any:
    """Drop constraint keywords providers reject; ``const`` becomes a one-value ``enum`` (widely supported).
    Keys of a ``properties`` mapping are field names, never keywords, so they are always kept."""
    if isinstance(node, dict):
        if in_properties:
            return {k: _strip(v) for k, v in node.items()}
        out = {k: _strip(v, in_properties=(k in ("properties", "$defs"))) for k, v in node.items()
               if k not in _PROVIDER_DROP}
        if "const" in out:
            out["enum"] = [out.pop("const")]
        return out
    if isinstance(node, list):
        return [_strip(v) for v in node]
    return node


def provider_schema(reviewer_id: str | None = None) -> dict:
    """Shape-only schema for provider structured-output modes (Codex --output-schema, Anthropic json_schema).

    With ``reviewer_id`` the ``reviewer_id`` property is pinned to that one value, so a reviewer's prompt
    and structured-output schema name no other council member (blindness) and it cannot sign as another.
    """
    s = _strip(_base_schema())
    if reviewer_id is not None:
        if reviewer_id not in REVIEWER_IDS:
            raise ValueError(f"unknown reviewer_id {reviewer_id!r}")
        s["properties"]["reviewer_id"] = {**s["properties"]["reviewer_id"], "enum": [reviewer_id]}
    return s


def write_schema(path: Path = SCHEMA_PATH) -> Path:
    path.write_text(json.dumps(build_json_schema(), indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def load_schema(path: Path = SCHEMA_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- parsing & validation


class ReviewParseError(ValueError):
    pass


def _reject_constant(token: str) -> float:
    raise ReviewParseError(f"non-finite JSON number {token!r} is not allowed")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ReviewParseError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def strict_json_loads(text: str) -> Any:
    """json.loads that rejects NaN/Infinity and duplicate keys (both are ambiguity vectors)."""
    try:
        return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise ReviewParseError(f"invalid JSON: {exc}") from exc


_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")
_FENCE = re.compile(r"```(?:json|JSON)?\s*\n(.*?)```", re.DOTALL)
_ENVELOPE_KEYS = ("response", "result", "text", "output", "content", "message")


def _candidates(text: str) -> list[dict]:
    found: list[dict] = []
    dec = json.JSONDecoder(parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys)
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except (json.JSONDecodeError, ReviewParseError):
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            found.append(obj)
        i = text.find("{", end)
    return found


def extract_json_object(text: str, _depth: int = 0) -> dict:
    """Pull the review object out of raw provider output (fences, ANSI, CRs, wrapper envelopes)."""
    if _depth > 3:
        raise ReviewParseError("JSON envelope nesting too deep")
    clean = _ANSI.sub("", text).replace("\r", "")
    stripped = clean.strip()
    pools: list[list[dict]] = []
    try:
        whole = strict_json_loads(stripped)
        if isinstance(whole, dict):
            pools.append([whole])
    except ReviewParseError:
        pass
    pools.append([o for block in _FENCE.findall(clean) for o in _candidates(block)])
    pools.append(_candidates(clean))
    for pool in pools:
        reviews = [o for o in pool if "verdict" in o and "schema_version" in o]
        if reviews:
            return reviews[-1]
        for o in pool:  # provider envelopes such as {"response": "<json string>"}
            for key in _ENVELOPE_KEYS:
                if isinstance(o.get(key), str) and "{" in o[key]:
                    try:
                        return extract_json_object(o[key], _depth + 1)
                    except ReviewParseError:
                        continue
    raise ReviewParseError("no review JSON object (with 'schema_version' and 'verdict') found in provider output")


@dataclass
class ValidationOutcome:
    ok: bool
    review: CouncilReview | None
    errors: list[str] = field(default_factory=list)
    data: dict | None = None


_VALIDATOR: Draft202012Validator | None = None


def _validator() -> Draft202012Validator:
    global _VALIDATOR
    if _VALIDATOR is None:
        schema = build_json_schema()
        Draft202012Validator.check_schema(schema)
        _VALIDATOR = Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)
    return _VALIDATOR


def jsonschema_errors(data: Any) -> list[str]:
    errs = sorted(_validator().iter_errors(data), key=lambda e: (list(e.absolute_path), e.message))
    return [f"jsonschema: /{'/'.join(map(str, e.absolute_path))}: {e.message[:300]}" for e in errs]


def pydantic_errors(data: Any) -> tuple[CouncilReview | None, list[str]]:
    try:
        return CouncilReview.model_validate_json(json.dumps(data, allow_nan=False)), []
    except (ValidationError, ValueError) as exc:
        if isinstance(exc, ValidationError):
            return None, [
                f"pydantic: /{'/'.join(map(str, e['loc']))}: {e['msg'][:300]}" for e in exc.errors()
            ]
        return None, [f"pydantic: {exc}"]


def validate_review(
    payload: str | dict,
    *,
    expected_reviewer: str | None = None,
    expected_gate: str | None = None,
    expected_bundle: str | None = None,
) -> ValidationOutcome:
    """Validate with BOTH validators plus echo checks. ``ok`` only if everything passes."""
    try:
        data = strict_json_loads(payload) if isinstance(payload, str) else copy.deepcopy(payload)
    except ReviewParseError as exc:
        return ValidationOutcome(False, None, [str(exc)])
    if not isinstance(data, dict):
        return ValidationOutcome(False, None, ["review must be a JSON object"])
    errors = jsonschema_errors(data)
    review, perrs = pydantic_errors(data)
    errors += perrs
    for key, want in (("reviewer_id", expected_reviewer), ("gate", expected_gate), ("bundle_sha256", expected_bundle)):
        if want is not None and data.get(key) != want:
            errors.append(f"echo: {key}={data.get(key)!r} but the council expected {want!r}")
    ok = not errors
    return ValidationOutcome(ok, review if ok else None, errors, data)
