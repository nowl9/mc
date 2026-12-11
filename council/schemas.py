"""Strict JSON contracts for the council (COUNCIL_SPEC.md section 3 and 4).

Two documents are defined here:

* the **reviewer review** (``council/schema.json``), returned by Reviewer_Alpha
  and Reviewer_Beta: ``verdict`` (PASS | FAIL | NEEDS_ESCALATION), six
  ``independent_metrics_check`` booleans and ``epistemic_claims``, each tagged
  VERIFIED | SUPPORTED | HYPOTHESIS | UNKNOWN with ``academic_basis`` citations
  drawn only from :mod:`council.citations`;
* the **synthesis** (``council/synthesis_schema.json``), returned by the
  escalation judge: a PASS | FAIL verdict and the three adjudication buckets
  ("Where Reviewers Agree", "Where Reviewers Disagree & Why", "Unique
  Discoveries"), every item labelled Verified / Supported / Hypothesis / Unknown.

Both JSON Schemas are written in the subset that strict structured-output
modes accept (every object closed with ``additionalProperties: false``, every
property required, only ``type``/``properties``/``required``/``items``/
``enum``/``description``), so ``codex exec --output-schema council/schema.json``
and the Anthropic ``output_config.format`` can enforce them at decode time.
Rules a strict schema cannot express (non-empty text, citation hygiene,
verdict/flag/boolean consistency) are enforced by the pydantic models below;
:func:`validate_review` and :func:`validate_synthesis` run both layers.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from jsonschema import Draft202012Validator
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, model_validator

from .citations import CITATION_KEYS

SCHEMA_VERSION = "pm-maker-council/2.0"
SCHEMA_PATH = Path(__file__).with_name("schema.json")
SYNTHESIS_SCHEMA_PATH = Path(__file__).with_name("synthesis_schema.json")

# Pre-registered pass bars, quoted by the prompts and the READ report.
Q_CONSERVATIVE = 10
BOOTSTRAP_RESAMPLES = 20_000
MOVE_G_Z_MAX = -1.645
HALF_WINDOW_DAYS = 15
HOLDOUT_DAYS = 30

GATES: tuple[str, ...] = ("routine", "prestate-freeze", "live-deploy")
REVIEWERS: tuple[str, ...] = ("Reviewer_Alpha", "Reviewer_Beta")
VERDICTS: tuple[str, ...] = ("PASS", "FAIL", "NEEDS_ESCALATION")
SYNTHESIS_VERDICTS: tuple[str, ...] = ("PASS", "FAIL")
LEVELS: tuple[str, ...] = ("VERIFIED", "SUPPORTED", "HYPOTHESIS", "UNKNOWN")
FLAGS: tuple[str, ...] = ("NONE", "FAIL", "NEEDS_ESCALATION")
UNKNOWN_BASIS = "UNKNOWN"
BASIS_KEYS: tuple[str, ...] = tuple(CITATION_KEYS) + (UNKNOWN_BASIS,)

# The six required booleans, with the exact meaning both reviewers and the judge are held to.
METRIC_CHECKS: dict[str, str] = {
    "uses_settle_cw": (
        "Edge and every gate statistic are computed on settle_cw, the settlement-marked weighted PnL defined in "
        "the PRESTATED spec; nowhere is an unweighted mean over individual fills used as the edge."),
    "enforces_q10_or_verified_q0": (
        f"The passive-fill simulator assumes queue position Q={Q_CONSERVATIVE} as defined in the PRESTATED spec, "
        "or Q=0 only where queue position is verified by recorded queue-position telemetry; there is no "
        "fill-on-touch assumption and fills are conditioned on the trade-through that would have reached the order."),
    "clustered_bootstrap_20k_ci_low_gt_0": (
        f"The gate's inference uses at least {BOOTSTRAP_RESAMPLES:,} clustered bootstrap resamples that respect the "
        "dependence structure (clusters over correlated events/contracts/dates, or stationary blocks over time), "
        "and it passes only if the lower confidence bound of settle_cw edge is strictly greater than 0. I.i.d. "
        "resampling across correlated multi-bracket events is an automatic FAIL."),
    "both_15d_halves_positive": (
        f"The gate splits the {HOLDOUT_DAYS}-day evaluation window into its two {HALF_WINDOW_DAYS}-day halves and "
        "passes only if settle_cw edge is strictly greater than 0 in each half."),
    "move_g_z_lte_neg_1_645": (
        f"The Move G statistic is computed as the PRESTATED spec defines it, and the gate passes only if "
        f"z <= {MOVE_G_Z_MAX} (one-sided 5% level)."),
    "fail_closed_guards_intact": (
        "Execution keeps every fail-closed guard: quoting stays blocked while startup_unreconciled holds, quotes "
        "are cancelled on a one-sided or stale feed, exchange API access is flock-serialized against 429 rate "
        "limits, and no guard is bypassed, weakened or defaulted open."),
}
METRIC_FIELDS: tuple[str, ...] = tuple(METRIC_CHECKS)

# Three checks are pass bars on the sealed evaluation window, which no reviewer or judge ever sees. What "true"
# means for them depends on how far the strategy has gone through its gates.
OUTCOME_CHECKS: tuple[str, ...] = ("clustered_bootstrap_20k_ci_low_gt_0", "both_15d_halves_positive",
                                   "move_g_z_lte_neg_1_645")
_OUTCOME_BAR = (f"the PRESTATED spec and the scorer implement the statistic correctly and make the bar a pass "
                f"condition exactly as stated (CI lower bound > 0 strictly, each half > 0 strictly, "
                f"z <= {MOVE_G_Z_MAX})")
_OUTCOME_IMPLEMENTED = (f"true when {_OUTCOME_BAR}; false when the implementation is wrong, or the bar is missing, "
                        "weakened, not enforced or cannot be checked from the payload")
OUTCOME_RULES: dict[str, str] = {
    "routine": (f"The sealed window's results are never shown to the council. Report each outcome check "
                f"{_OUTCOME_IMPLEMENTED}. Never assert an outcome on the sealed window."),
    "prestate-freeze": (f"The sealed window has not been scored yet, and its results are never shown to the council. "
                        f"Report each outcome check {_OUTCOME_IMPLEMENTED}. Never assert an outcome on the sealed "
                        "window."),
    "live-deploy": (f"Report each outcome check true only when both hold: {_OUTCOME_BAR}; and the scored result for "
                    "the sealed window, staged in the bundle (a STATE.md entry or a results file written by that "
                    "scorer; cite its file_line), meets the bar. No staged result, a result from another scorer or "
                    "spec, or a result that misses the bar means false."),
}

# Claim domains: the five literature mandates (COUNCIL_SPEC section 5) and the reviewer roles (section 1).
DOMAINS: dict[str, str] = {
    "adverse_selection_inventory": "Mandate 1: adverse selection, order-flow toxicity and inventory skew "
                                   "(spread quoting, proximity guards, cross-bracket skew)",
    "queue_priority_fill_realism": "Mandate 2: queue priority and adverse fill conditioning in fill simulators",
    "multiple_testing_selection_bias": "Mandate 3: multiple testing, selection bias, GRAVEYARD trial accounting, "
                                       "OOS pass bars",
    "prediction_market_microstructure": "Mandate 4: fair-value anchors, tick rounding, fee drag, favorite-longshot "
                                        "bias, binary settlement jumps",
    "clustered_dependent_inference": "Mandate 5: clustered and dependent inference (multi-way clusters, "
                                     "block bootstrap)",
    "holdout_leakage": "closed-oven hold-out discipline and cross-file leakage of the sealed window",
    "state_graveyard_lineage": "STATE.md / GRAVEYARD.md lineage, provenance and trial accounting",
    "fail_closed_execution": "startup_unreconciled, cancel on one-sided or stale feed, flock 429 protection",
    "fee_rounding": "Kalshi centicent versus whole-cent fee rounding, PM-US fee tiers",
    "state_machine": "order, quote and position state-machine transitions and invariants",
    "metrics_definition": "definitions and implementations of settle_cw, Q, the bootstrap, Move G and the halves",
    "other": "anything that fits no other domain",
}
DOMAIN_KEYS: tuple[str, ...] = tuple(DOMAINS)

Verdict = Literal["PASS", "FAIL", "NEEDS_ESCALATION"]
SynthesisVerdict = Literal["PASS", "FAIL"]
Level = Literal["VERIFIED", "SUPPORTED", "HYPOTHESIS", "UNKNOWN"]
Flag = Literal["NONE", "FAIL", "NEEDS_ESCALATION"]
Gate = Literal["routine", "prestate-freeze", "live-deploy"]
ReviewerName = Literal["Reviewer_Alpha", "Reviewer_Beta"]
Domain = Literal[DOMAIN_KEYS]  # type: ignore[valid-type]
BasisKey = Literal[BASIS_KEYS]  # type: ignore[valid-type]

MAX_TEXT = 6_000
MAX_SNIPPET = 20_000
MAX_CLAIMS = 50                 # claims per review (each may carry a snippet the sandbox runs)
MAX_REPLY_CHARS = 2_000_000     # a provider reply longer than this is rejected unread
MAX_JSON_DEPTH = 16             # the contract nests 5 deep; anything far deeper is not a review

# The five literature mandates of COUNCIL_SPEC section 5, as claim domains.
MANDATE_DOMAINS: tuple[str, ...] = (
    "adverse_selection_inventory", "queue_priority_fill_realism", "multiple_testing_selection_bias",
    "prediction_market_microstructure", "clustered_dependent_inference")

# Checks whose defect the rubric treats as an automatic FAIL whether or not the bundle requires the check: an
# unweighted per-fill mean as the edge, fill-on-touch or unverified Q=0, a fail-closed guard defaulted open. The
# defect is what fails the run, flagged FAIL in a claim; a check that is false only because the payload cannot show
# it is not a defect, and fails a run only where the bundle requires that check.
AUTO_FAIL_DEFECTS: dict[str, str] = {
    "uses_settle_cw": "the edge is an unweighted per-fill mean instead of settle_cw",
    "enforces_q10_or_verified_q0": "fills are booked on touch, or Q=0 is assumed without verified queue-position "
                                   "telemetry",
    "fail_closed_guards_intact": "a fail-closed guard is bypassed, weakened or defaulted open",
}
AUTO_FAIL_CHECKS: tuple[str, ...] = tuple(AUTO_FAIL_DEFECTS)

# The claim domains whose flag-NONE claims can carry the evidence for a check reported true. The prompt asks for
# such a claim, with a file_line pointing at the implementing code, for every true check; the fast path checks it.
METRIC_EVIDENCE_DOMAINS: dict[str, tuple[str, ...]] = {
    "uses_settle_cw": ("metrics_definition", "fee_rounding", "prediction_market_microstructure"),
    "enforces_q10_or_verified_q0": ("queue_priority_fill_realism",),
    "clustered_bootstrap_20k_ci_low_gt_0": ("clustered_dependent_inference",),
    "both_15d_halves_positive": ("metrics_definition", "holdout_leakage"),
    "move_g_z_lte_neg_1_645": ("metrics_definition", "adverse_selection_inventory"),
    "fail_closed_guards_intact": ("fail_closed_execution", "state_machine"),
}

# --------------------------------------------------------------------------- JSON Schemas (strict subset)


def _obj(properties: dict[str, dict], description: str | None = None) -> dict:
    node: dict[str, Any] = {"type": "object"}
    if description:
        node["description"] = description
    node.update({"properties": properties, "required": list(properties), "additionalProperties": False})
    return node


def _str(description: str, enum: tuple[str, ...] | None = None) -> dict:
    node: dict[str, Any] = {"type": "string", "description": description}
    if enum is not None:
        node["enum"] = list(enum)
    return node


def _arr(items: dict, description: str) -> dict:
    # minItems / maxItems stay out: they are outside the strict subset both structured-output modes accept, so
    # array bounds are stated in the description and enforced by the pydantic layer.
    return {"type": "array", "description": description, "items": items}


def _metrics_node(who: str) -> dict:
    outcome = (" Outcome check: before live-deploy, true means the spec and scorer implement and enforce this bar; at "
               "live-deploy, the staged scored result of the sealed window must also meet it.")
    return _obj(
        {k: {"type": "boolean", "description": f"true only if {who} confirmed: {v}"
             + (outcome if k in OUTCOME_CHECKS else "")} for k, v in METRIC_CHECKS.items()},
        "Six required checks. true = independently confirmed in the supplied artifacts; false = violated OR not "
        "confirmable from the supplied artifacts (fail closed).",
    )


def _basis_node() -> dict:
    return _arr(
        _obj({
            "citation": _str("A key from the council citation registry, or UNKNOWN when no formal theoretical "
                             "bound or literature result applies (never invent a source).", BASIS_KEYS),
            "application": _str("How this source bears on the finding (or, for UNKNOWN, why no formal bound "
                                "exists)."),
        }),
        "At least one entry. Cite only registry keys; UNKNOWN must then be the only entry.",
    )


def _label(desc: str) -> dict:
    return _str(desc, LEVELS)


def reviewer_schema() -> dict:
    """The reviewer contract written to ``council/schema.json`` (fed to ``codex exec --output-schema``)."""
    claim = _obj({
        "level": _label("VERIFIED = reproduced by the attached snippet; SUPPORTED = direct evidence in the "
                        "artifacts; HYPOTHESIS = plausible but unconfirmed; UNKNOWN = cannot be determined."),
        "domain": _str("The audit domain this claim belongs to.", DOMAIN_KEYS),
        "file_line": _str("Where the evidence is, as path:line or path:start-end relative to the bundle "
                          "(empty string if not tied to a file)."),
        "finding": _str("The claim itself, specific and falsifiable."),
        "reproduction_sql_or_py": _str(
            "Empty string, or ONE DuckDB SQL SELECT whose first column of the first row is a BOOLEAN that is TRUE "
            "when the claim holds, or Python that sets `result` to a bool (or asserts) when it holds. Runs "
            "read-only against the <=100-row samples with a 15-second timeout."),
        "flag": _str("NONE = no defect; FAIL = a defect that blocks this gate; NEEDS_ESCALATION = a possible "
                     "defect that needs adjudication.", FLAGS),
        "academic_basis": _basis_node(),
    })
    return _obj({
        "verdict": _str("PASS only if every REQUIRED independent_metrics_check (the prompt names them; all six "
                        "unless it says otherwise) is true and no claim is flagged FAIL or NEEDS_ESCALATION.",
                        VERDICTS),
        "summary": _str("Two to five sentences: what was checked and why the verdict follows."),
        "independent_metrics_check": _metrics_node("you"),
        "epistemic_claims": _arr(claim, f"One to {MAX_CLAIMS} claims; every flagged defect must appear here."),
    }, "pm-maker council review (Reviewer_Alpha / Reviewer_Beta).")


def synthesis_schema() -> dict:
    """The escalation judge's contract (``council/synthesis_schema.json``, Anthropic ``output_config``)."""
    who = _str("Which reviewer raised it.", REVIEWERS)
    agree = _obj({
        "label": _label("Verified / Supported / Hypothesis / Unknown, judged on the evidence."),
        "domain": _str("Audit domain.", DOMAIN_KEYS),
        "statement": _str("The point both reviewers agree on."),
        "evidence": _str("The artifacts, file_line references and sandbox proofs that bear on it."),
        "academic_basis": _basis_node(),
    })
    disagree = _obj({
        "label": _label("Verified / Supported / Hypothesis / Unknown for the resolution you reach."),
        "domain": _str("Audit domain.", DOMAIN_KEYS),
        "topic": _str("What the reviewers disagree about."),
        "reviewer_alpha_position": _str("Reviewer_Alpha's position."),
        "reviewer_beta_position": _str("Reviewer_Beta's position."),
        "why_they_differ": _str("Why the positions differ (evidence seen, assumptions, sandbox outcome)."),
        "resolution": _str("Your adjudication and the evidence that decides it."),
        "academic_basis": _basis_node(),
    })
    unique = _obj({
        "label": _label("Verified / Supported / Hypothesis / Unknown, judged on the evidence."),
        "domain": _str("Audit domain.", DOMAIN_KEYS),
        "reviewer": who,
        "finding": _str("The discovery only one reviewer made."),
        "assessment": _str("Whether it holds and how much it matters."),
        "academic_basis": _basis_node(),
    })
    return _obj({
        "verdict": _str("FAIL unless every REQUIRED independent_metrics_check below (the prompt names them; all six "
                        "unless it says otherwise) is true and nothing in the buckets blocks the gate.",
                        SYNTHESIS_VERDICTS),
        "rationale": _str("Three to eight sentences explaining the verdict."),
        "where_reviewers_agree": _arr(agree, "Where Reviewers Agree."),
        "where_reviewers_disagree": _arr(disagree, "Where Reviewers Disagree & Why."),
        "unique_discoveries": _arr(unique, "Unique Discoveries."),
        "independent_metrics_check": _metrics_node("you, from the reviews and sandbox proofs,"),
    }, "pm-maker council escalation adjudication.")


ALLOWED_SCHEMA_KEYWORDS = frozenset({"type", "description", "properties", "required", "additionalProperties",
                                     "items", "enum"})


def strict_mode_problems(schema: dict) -> list[str]:
    """Why ``schema`` would be rejected by a strict structured-output mode (empty list = compatible)."""
    problems: list[str] = []

    def walk(node: Any, path: str, depth: int) -> None:
        if not isinstance(node, dict):
            problems.append(f"{path}: schema node is not an object")
            return
        for k in node:
            if k not in ALLOWED_SCHEMA_KEYWORDS:
                problems.append(f"{path}: keyword {k!r} is outside the strict subset")
        t = node.get("type")
        if t == "object":
            props = node.get("properties", {})
            if node.get("additionalProperties") is not False:
                problems.append(f"{path}: object must set additionalProperties: false")
            if sorted(node.get("required", [])) != sorted(props):
                problems.append(f"{path}: every property must be required")
            for name, sub in props.items():
                walk(sub, f"{path}.{name}", depth + 1)
        elif t == "array":
            walk(node.get("items"), f"{path}[]", depth + 1)
        elif t not in ("string", "boolean", "integer", "number"):
            problems.append(f"{path}: unsupported or missing type {t!r}")
        if "enum" in node and not all(isinstance(v, str) for v in node["enum"]):
            problems.append(f"{path}: enum values must be strings")
        if depth > 10:
            problems.append(f"{path}: nesting deeper than 10")

    if schema.get("type") != "object":
        problems.append("root: must be an object")
    walk(schema, "root", 0)
    return problems


def _dump(schema: dict) -> str:
    return json.dumps(schema, indent=2, ensure_ascii=False) + "\n"


def write_schemas() -> list[Path]:
    SCHEMA_PATH.write_text(_dump(reviewer_schema()), encoding="utf-8")
    SYNTHESIS_SCHEMA_PATH.write_text(_dump(synthesis_schema()), encoding="utf-8")
    return [SCHEMA_PATH, SYNTHESIS_SCHEMA_PATH]


def stale_schemas() -> list[Path]:
    """Schema files on disk that differ from what this module generates."""
    out = []
    for path, build in ((SCHEMA_PATH, reviewer_schema), (SYNTHESIS_SCHEMA_PATH, synthesis_schema)):
        if not path.exists() or path.read_text(encoding="utf-8") != _dump(build()):
            out.append(path)
    return out


def load_schema(path: Path = SCHEMA_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- pydantic models (semantic layer)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


def _nonblank(text: str) -> str:
    if not text.strip():
        raise ValueError("must contain more than whitespace")
    return text


# Free text the contract requires: at least one non-whitespace character (a lone " " is not an answer).
Text = Annotated[str, Field(min_length=1, max_length=MAX_TEXT), AfterValidator(_nonblank)]
LongText = Annotated[str, Field(min_length=1, max_length=4 * MAX_TEXT), AfterValidator(_nonblank)]


class Basis(_Strict):
    citation: BasisKey
    application: Text


def _check_basis(basis: list[Basis], where: str) -> None:
    keys = [b.citation for b in basis]
    if not keys:
        raise ValueError(f"{where}: academic_basis needs at least one entry (a registry key, or UNKNOWN)")
    if UNKNOWN_BASIS in keys and len(keys) > 1:
        raise ValueError(f"{where}: UNKNOWN must be the only academic_basis entry")
    if len(set(keys)) != len(keys):
        raise ValueError(f"{where}: duplicate citation in academic_basis")


class Claim(_Strict):
    level: Level
    domain: Domain
    file_line: str = Field(max_length=300)
    finding: Text
    reproduction_sql_or_py: str = Field(max_length=MAX_SNIPPET)
    flag: Flag
    academic_basis: list[Basis]

    @model_validator(mode="after")
    def _basis(self) -> "Claim":
        _check_basis(self.academic_basis, "claim")
        return self


class MetricsCheck(_Strict):
    uses_settle_cw: bool
    enforces_q10_or_verified_q0: bool
    clustered_bootstrap_20k_ci_low_gt_0: bool
    both_15d_halves_positive: bool
    move_g_z_lte_neg_1_645: bool
    fail_closed_guards_intact: bool

    def as_dict(self) -> dict[str, bool]:
        return {k: getattr(self, k) for k in METRIC_FIELDS}

    def failing(self, required: tuple[str, ...] | None = None) -> list[str]:
        """Checks reported false, restricted to ``required`` (all six when None)."""
        keys = METRIC_FIELDS if required is None else tuple(k for k in METRIC_FIELDS if k in required)
        return [k for k in keys if not getattr(self, k)]


def _required(info: ValidationInfo) -> tuple[str, ...]:
    """The metric checks a document must satisfy, from the validation context (default: all six)."""
    ctx = info.context or {}
    req = ctx.get("required")
    return METRIC_FIELDS if req is None else tuple(k for k in METRIC_FIELDS if k in req)


class Review(_Strict):
    verdict: Verdict
    summary: Text
    independent_metrics_check: MetricsCheck
    epistemic_claims: list[Claim] = Field(max_length=MAX_CLAIMS)

    @model_validator(mode="after")
    def _consistent(self, info: ValidationInfo) -> "Review":
        if not self.epistemic_claims:
            raise ValueError("epistemic_claims must contain at least one claim")
        flags = {c.flag for c in self.epistemic_claims}
        false_checks = self.independent_metrics_check.failing(_required(info))
        if self.verdict == "PASS":
            if false_checks:
                raise ValueError(f"verdict PASS but required independent_metrics_check is false for {false_checks}")
            if flags & {"FAIL", "NEEDS_ESCALATION"}:
                raise ValueError("verdict PASS but a claim is flagged FAIL or NEEDS_ESCALATION")
        if "FAIL" in flags and self.verdict != "FAIL":
            raise ValueError("a claim is flagged FAIL, so the verdict must be FAIL")
        if self.verdict == "FAIL" and "FAIL" not in flags and not false_checks:
            raise ValueError("verdict FAIL needs a claim flagged FAIL or a false required independent_metrics_check")
        if self.verdict == "NEEDS_ESCALATION" and "NEEDS_ESCALATION" not in flags and not false_checks:
            raise ValueError("verdict NEEDS_ESCALATION needs a claim flagged NEEDS_ESCALATION or a false required "
                             "check")
        return self

    def flag_counts(self) -> dict[str, int]:
        out = {f: 0 for f in FLAGS}
        for c in self.epistemic_claims:
            out[c.flag] += 1
        return out


class AgreeItem(_Strict):
    label: Level
    domain: Domain
    statement: Text
    evidence: Text
    academic_basis: list[Basis]

    @model_validator(mode="after")
    def _basis(self) -> "AgreeItem":
        _check_basis(self.academic_basis, "where_reviewers_agree")
        return self


class DisagreeItem(_Strict):
    label: Level
    domain: Domain
    topic: Text
    reviewer_alpha_position: Text
    reviewer_beta_position: Text
    why_they_differ: Text
    resolution: Text
    academic_basis: list[Basis]

    @model_validator(mode="after")
    def _basis(self) -> "DisagreeItem":
        _check_basis(self.academic_basis, "where_reviewers_disagree")
        return self


class UniqueItem(_Strict):
    label: Level
    domain: Domain
    reviewer: ReviewerName
    finding: Text
    assessment: Text
    academic_basis: list[Basis]

    @model_validator(mode="after")
    def _basis(self) -> "UniqueItem":
        _check_basis(self.academic_basis, "unique_discoveries")
        return self


class Synthesis(_Strict):
    verdict: SynthesisVerdict
    rationale: LongText
    where_reviewers_agree: list[AgreeItem]
    where_reviewers_disagree: list[DisagreeItem]
    unique_discoveries: list[UniqueItem]
    independent_metrics_check: MetricsCheck

    @model_validator(mode="after")
    def _consistent(self, info: ValidationInfo) -> "Synthesis":
        false_checks = self.independent_metrics_check.failing(_required(info))
        if self.verdict == "PASS" and false_checks:
            raise ValueError(f"verdict PASS but required independent_metrics_check is false for {false_checks}")
        if not (self.where_reviewers_agree or self.where_reviewers_disagree or self.unique_discoveries):
            raise ValueError("the adjudication must fill at least one of the three buckets")
        return self


# --------------------------------------------------------------------------- parsing


class ReviewParseError(ValueError):
    pass


class AmbiguousReplyError(ReviewParseError):
    """The reply holds more than one different contract object, so which one is the answer cannot be decided."""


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
    except RecursionError as exc:
        raise ReviewParseError("JSON nesting too deep") from exc


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def scrub_surrogates(obj: Any) -> Any:
    """Replace lone UTF-16 surrogates with U+FFFD, in place, in a decoded JSON value. JSON may spell them as
    escapes ("\\ud800"), but no UTF-8 file, prompt or report can hold them."""
    if isinstance(obj, str):
        return _LONE_SURROGATE.sub("\ufffd", obj)
    stack = [obj]
    while stack:
        o = stack.pop()
        items = list(o.items()) if isinstance(o, dict) else list(enumerate(o)) if isinstance(o, list) else []
        for k, v in items:
            if isinstance(v, str):
                v = _LONE_SURROGATE.sub("\ufffd", v)
            elif isinstance(v, (dict, list)):
                stack.append(v)
            if isinstance(o, dict) and isinstance(k, str) and _LONE_SURROGATE.search(k):
                del o[k]
                k = _LONE_SURROGATE.sub("\ufffd", k)
            o[k] = v
    return obj


def json_depth(obj: Any) -> int:
    """Nesting depth of a decoded JSON value (iterative, so a hostile value cannot exhaust the stack)."""
    best, stack = 0, [(obj, 1)]
    while stack:
        o, d = stack.pop()
        if isinstance(o, dict):
            best = max(best, d)
            stack.extend((v, d + 1) for v in o.values())
        elif isinstance(o, list):
            best = max(best, d)
            stack.extend((v, d + 1) for v in o)
        if best > MAX_JSON_DEPTH:
            break
    return best


_ANSI = re.compile(r"\x1b\[[0-9;?]*+[ -/]*+[@-~]|\x1b\][^\x07\x1b]*+\x07")
_ENVELOPE_KEYS = ("response", "result", "text", "output", "content", "message")
REVIEW_KEYS = ("verdict", "independent_metrics_check", "epistemic_claims")
SYNTHESIS_KEYS = ("verdict", "where_reviewers_agree", "where_reviewers_disagree", "unique_discoveries")


def _candidates(text: str) -> list[tuple[dict, int, int]]:
    """Every top-level JSON object in ``text`` with its span, in document order (code fences included)."""
    found: list[tuple[dict, int, int]] = []
    dec = json.JSONDecoder(parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys)
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except (json.JSONDecodeError, ReviewParseError, RecursionError):
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            found.append((obj, i, end))
        i = text.find("{", end)
    return found


def _contradicting_leftovers(outside: str, obj: dict) -> list[str]:
    """What the text around the accepted object says against it, read leniently (``loose_review_facts``): a
    malformed draft that strict parsing skips still counts. A verdict other than the object's, a FAIL or
    NEEDS_ESCALATION flag the object lacks, or a check reported false that the object reports true."""
    facts = loose_review_facts(outside)
    out = [f"another verdict ({v})" for v in facts["verdicts"] if v != obj.get("verdict")]
    claims = obj.get("epistemic_claims")
    flags = {c.get("flag") for c in claims if isinstance(c, dict)} if isinstance(claims, list) else set()
    out += [f"a {f} flag" for f, n in facts["flags"].items() if n and f not in flags]
    checks = obj.get("independent_metrics_check")
    checks = checks if isinstance(checks, dict) else {}
    out += [f"{k} = false" for k in facts["false_checks"] if checks.get(k) is True]
    return out


def _canonical(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def extract_json_object(text: str, keys: tuple[str, ...] = REVIEW_KEYS, _depth: int = 0) -> dict:
    """Pull the contract object out of raw provider output (ANSI codes, CRs, prose, code fences, envelopes).

    The answer must be unambiguous: if the output holds several *different* objects with the contract's keys
    (a quoted example, a fixture from the payload, a draft and a final answer), the reply is rejected instead of
    guessing which one the reviewer meant. Identical repeats are accepted. Objects are found in document order
    whether or not they sit in a code fence, so a fenced quote can never outrank the reviewer's own answer."""
    if _depth > 3:
        raise ReviewParseError("JSON envelope nesting too deep")
    if len(text) > MAX_REPLY_CHARS:
        raise ReviewParseError(f"provider output is {len(text):,} characters, over the {MAX_REPLY_CHARS:,} limit")
    clean = _ANSI.sub("", text).replace("\r", "")
    try:
        whole = strict_json_loads(clean.strip())
    except ReviewParseError:
        whole = None
    spans = [(whole, 0, len(clean))] if isinstance(whole, dict) else _candidates(clean)
    hits = [(o, s, e) for o, s, e in spans if all(k in o for k in keys)]
    if hits:
        distinct = {_canonical(o) for o, _, _ in hits}
        if len(distinct) > 1:
            raise AmbiguousReplyError(
                f"provider output holds {len(distinct)} different JSON objects with keys {list(keys)}; the reply "
                "must contain exactly one (no quoted examples, drafts or alternatives)")
        obj = hits[-1][0]
        if json_depth(obj) > MAX_JSON_DEPTH:
            raise ReviewParseError(f"JSON nesting deeper than {MAX_JSON_DEPTH} levels")
        outside = clean
        for _, s, e in sorted(hits, key=lambda h: -h[1]):
            outside = outside[:s] + "\n" + outside[e:]
        against = _contradicting_leftovers(outside, obj)
        if against:     # e.g. a draft with a trailing comma, which strict parsing skipped, said FAIL
            raise AmbiguousReplyError(
                "provider output holds, outside the one valid JSON object, text that contradicts it ("
                + ", ".join(sorted(set(against))) + "); the reply must contain exactly one answer")
        return obj
    # Provider envelopes such as {"response": "<json string>"}: every one is opened, and the same rules hold as for
    # a bare reply. Two envelopes with different answers are ambiguous, and so is text around the envelopes (a
    # malformed draft) that contradicts the answer.
    found: list[tuple[dict, int, int]] = []
    for o, s, e in spans:
        for key in _ENVELOPE_KEYS:
            if isinstance(o.get(key), str) and "{" in o[key]:
                try:
                    found.append((extract_json_object(o[key], keys, _depth + 1), s, e))
                except AmbiguousReplyError:
                    raise
                except ReviewParseError:
                    continue
    if found:
        distinct = {_canonical(x) for x, _, _ in found}
        if len(distinct) > 1:
            raise AmbiguousReplyError(
                f"provider output holds {len(distinct)} envelopes with different JSON objects with keys "
                f"{list(keys)}; the reply must contain exactly one")
        obj = found[-1][0]
        outside = clean
        for s, e in sorted({(s, e) for _, s, e in found}, key=lambda se: -se[0]):
            outside = outside[:s] + "\n" + outside[e:]
        against = _contradicting_leftovers(outside, obj)
        if against:
            raise AmbiguousReplyError(
                "provider output holds, outside the envelope with the one valid JSON object, text that contradicts "
                "it (" + ", ".join(sorted(set(against))) + "); the reply must contain exactly one answer")
        return obj
    raise ReviewParseError(f"no JSON object with keys {list(keys)} found in provider output")


# All of these run over raw provider output (up to MAX_REPLY_CHARS) inside the council lock, so no input may make
# them backtrack: the JSON readers' repeats are possessive, and the any-form readers run over normalized text.
# (A pattern that opens on a run of backslashes starts only at the run's first one, or every position inside a
# long run would rescan it.)
_Q = r'\\*+"'  # a quote, possibly escaped, any number of times (a review serialized inside envelope strings)
_LOOSE_VERDICT = re.compile(r"(?<!\\)" + _Q + "verdict" + _Q + r"\s*+:\s*+" + _Q + "(PASS|FAIL|NEEDS_ESCALATION)"
                            + _Q)
_LOOSE_FLAG = re.compile(r"(?<!\\)" + _Q + "flag" + _Q + r"\s*+:\s*+" + _Q + "(FAIL|NEEDS_ESCALATION)" + _Q)
_LOOSE_METRIC = re.compile(r"(?<!\\)" + _Q + "(" + "|".join(METRIC_FIELDS) + ")" + _Q + r"\s*+:\s*+(true|false)\b")
# The same facts in any form a reply may take besides JSON: a Python dict, YAML, Markdown (tables, bold, code
# spans) or prose: "Verdict: FAIL", "| Verdict | **FAIL** |", "**Verdict:** `FAIL`", "verdict => FAIL", "Final
# verdict (FAIL)", "flag = FAIL", "`uses_settle_cw`: `false`", "uses_settle_cw is false". They read text with
# quotes (escaped any number of times), backticks, asterisks and table pipes taken out and blanks collapsed, so
# between a name and its value there is at most a blank, one operator and a blank. A value must end there:
# "fail-closed", "FAILED" and "PASSing" are words, not values.
_NORM_ESCAPE = re.compile(r"(?<!\\)\\++[nrt]")
_NORM_MARK = re.compile(r"""[\\"'`*|]+""")
_NORM_BLANK = re.compile(r"\s+")
_OP = r" ?(?:(?:=>|->|[:=\-–—(]|is) ?)?"
_ANY_VERDICT = re.compile(r"(?<![A-Za-z0-9_])verdict" + _OP + r"(PASS|FAIL|NEEDS_ESCALATION)(?![\w\-])", re.I)
_ANY_FLAG = re.compile(r"(?<![A-Za-z0-9_])flag" + _OP + r"(FAIL|NEEDS_ESCALATION)(?![\w\-])", re.I)
_ANY_METRIC = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(METRIC_FIELDS) + ")" + _OP + r"(true|false)(?![\w\-])",
                         re.I)
# A table cell, a code span or a sentence can say FAIL without naming a verdict or a flag ("| 3 | fees | FAIL |"):
# upper-case tokens are counted as well.
_FAIL_TOKEN = re.compile(r"(?<![\w\-])(FAIL|NEEDS_ESCALATION)(?![\w\-])")
_CONTEXT_CHARS = 32


def normalize_reply(text: str) -> str:
    """The words of a reply however it was serialized (JSON, JSON inside envelope strings, YAML, Markdown, prose):
    escapes, quotes, backticks, emphasis and table pipes out, blanks collapsed."""
    t = _NORM_ESCAPE.sub(" ", _ANSI.sub("", text[:MAX_REPLY_CHARS]))
    return _NORM_BLANK.sub(" ", _NORM_MARK.sub(" ", t))


def reply_occurrences(text: str) -> dict[str, list[tuple[str, str]]]:
    """Every verdict, flag and metric reading in ``text`` (a name, at most one operator, a value), however the reply
    was serialized, each with the words just before it (so a sentence a repair kept can be told from one it
    dropped), and every upper-case FAIL / NEEDS_ESCALATION token. Prose that puts other words between the name and
    the value ("my verdict would be fail") holds no reading."""
    t = normalize_reply(text)

    def occ(rx: re.Pattern, value: Callable[[re.Match], str]) -> list[tuple[str, str]]:
        return [(value(m), t[max(0, m.start() - _CONTEXT_CHARS):m.start()].lower() + m.group(0).lower())
                for m in rx.finditer(t)]

    return {"verdict": occ(_ANY_VERDICT, lambda m: m.group(1).upper()),
            "flag": occ(_ANY_FLAG, lambda m: m.group(1).upper()),
            "metric": occ(_ANY_METRIC, lambda m: f"{m.group(1).lower()}={m.group(2).lower()}"),
            "token": [(m.group(1), "") for m in _FAIL_TOKEN.finditer(t)]}


def loose_review_facts(text: str, *, any_form: bool = False) -> dict[str, Any]:
    """What a reply said, read leniently with regexes over the raw text, so that a truncated, malformed or
    ambiguous reply still counts: every verdict it gave, how many claims it flagged FAIL / NEEDS_ESCALATION, and
    every metric check it reported false. Used to keep a repair round from silently dropping a FAIL.

    By default only JSON-shaped facts count (``"verdict": "FAIL"``). With ``any_form``, a Python dict, YAML,
    Markdown or prose counts too (:func:`reply_occurrences`)."""
    if any_form:
        occ = reply_occurrences(text)
        verdicts = [v for v, _ in occ["verdict"]]
        flags = [v for v, _ in occ["flag"]]
        metrics = [tuple(v.split("=")) for v, _ in occ["metric"]]
    else:
        clean = _ANSI.sub("", text[:MAX_REPLY_CHARS])
        verdicts, flags, metrics = _LOOSE_VERDICT.findall(clean), _LOOSE_FLAG.findall(clean), _LOOSE_METRIC.findall(
            clean)
    return {"verdicts": sorted(set(verdicts)),
            "flags": {f: flags.count(f) for f in ("FAIL", "NEEDS_ESCALATION")},
            "false_checks": sorted({k for k, v in metrics if v == "false"})}


# --------------------------------------------------------------------------- validation (both layers)


@dataclass
class ValidationOutcome:
    ok: bool
    model: Review | Synthesis | None
    errors: list[str] = field(default_factory=list)
    data: dict | None = None


_VALIDATORS: dict[str, Draft202012Validator] = {}


def _validator(kind: str) -> Draft202012Validator:
    if kind not in _VALIDATORS:
        schema = reviewer_schema() if kind == "review" else synthesis_schema()
        Draft202012Validator.check_schema(schema)
        _VALIDATORS[kind] = Draft202012Validator(schema)
    return _VALIDATORS[kind]


def _validate(payload: str | dict, kind: str, required: tuple[str, ...] | None = None) -> ValidationOutcome:
    keys = REVIEW_KEYS if kind == "review" else SYNTHESIS_KEYS
    model_cls = Review if kind == "review" else Synthesis
    try:
        if isinstance(payload, str):
            data = extract_json_object(payload, keys)
        else:
            if json_depth(payload) > MAX_JSON_DEPTH:
                raise ReviewParseError(f"JSON nesting deeper than {MAX_JSON_DEPTH} levels")
            data = copy.deepcopy(payload)
    except ReviewParseError as exc:
        return ValidationOutcome(False, None, [str(exc)])
    if not isinstance(data, dict):
        return ValidationOutcome(False, None, [f"{kind} must be a JSON object"])
    scrub_surrogates(data)   # a fresh object either way: decoded from text, or a deep copy
    errors = [f"jsonschema: /{'/'.join(map(str, e.absolute_path))}: {e.message[:300]}"
              for e in sorted(_validator(kind).iter_errors(data), key=lambda e: list(map(str, e.absolute_path)))]
    model = None
    try:
        model = model_cls.model_validate_json(json.dumps(data, allow_nan=False),
                                              context={"required": required})
    except ValidationError as exc:
        errors += [f"pydantic: /{'/'.join(map(str, e['loc']))}: {e['msg'][:300]}" for e in exc.errors()]
    except ValueError as exc:
        errors.append(f"pydantic: {exc}")
    ok = not errors
    return ValidationOutcome(ok, model if ok else None, errors, data)


def validate_review(payload: str | dict, required: tuple[str, ...] | None = None) -> ValidationOutcome:
    """Validate a reviewer document against schema.json AND the semantic rules. ``ok`` only if both pass.

    ``required`` names the metric checks a PASS must show true (all six when None)."""
    return _validate(payload, "review", required)


def validate_synthesis(payload: str | dict, required: tuple[str, ...] | None = None) -> ValidationOutcome:
    """Validate an escalation judgement against synthesis_schema.json AND the semantic rules."""
    return _validate(payload, "synthesis", required)
