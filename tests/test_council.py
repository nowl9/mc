"""Tests for the pm-maker council package. Run: pytest -v tests/test_council.py"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import random
import re
import shutil
import stat
import string
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from council import __version__, citations, schemas
from council.demo import EXPECTED, SCENARIOS, WINDOW_START, StubReviewer, build_demo, stub_backends
from council.duckdb_sandbox import DuckDBSandbox, SandboxConfig, SandboxPolicyError, check_python_policy
from council.metrics import (cluster_bootstrap_totals, compare_with_referee, compute_referee, derive_seed,
                             parse_named_sql, percentile_ci)
from council.prompts import (RUBRIC, RUBRIC_IDS, GATE_SPEC, ReviewPrompt, build_escalation_prompt,
                             build_review_prompt)
from council.providers import (SERVER_FALLBACK_BETA, AgyBackend, AnthropicBackend, Backend, CallResult,
                               ColabAIBackend, CodexBackend, FlockLock, LockBusy, ProviderError, StubBackend,
                               clean_terminal_text, invoke, make_alpha_backend, run_parallel)
from council.runner import (Assessment, BundleSpec, CouncilConfig, Reproducer, ReproRecord, assess, build_packet,
                            decide, escalation_plan, main, render_read_md, run_council)
from council.stage0_gates import (FAIL, PASS, WARN, _PLACEHOLDER, assert_no_secrets, bundle_digest, create_seal,
                                  run_baseline_pytest, scan_secrets, scan_text, sealed_paths_from, verify_manifest, verify_seal, write_manifest)

ALPHA, BETA, GAMMA = schemas.REVIEWER_IDS
REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


# =========================================================================== fixtures


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return build_demo(tmp_path_factory.mktemp("demo") / "consensus", "consensus")


@pytest.fixture(scope="module")
def digest(demo):
    return bundle_digest(demo.manifest)


@pytest.fixture(scope="module")
def sandbox(demo):
    return DuckDBSandbox(SandboxConfig(database=demo.bundle / "data" / "research.duckdb",
                                       data_dirs=(demo.bundle / "data",), denied_paths=(demo.bundle / "holdout",),
                                       timeout_s=60))


@pytest.fixture(scope="module")
def referee(sandbox, digest):
    spec = BundleSpec.load(demo_bundle_path := sandbox.database.parents[1])
    msql = parse_named_sql((demo_bundle_path / "metrics.sql").read_text())
    return compute_referee(sandbox, bundle_sha256=digest, window=spec.window, metrics_sql=msql)


@pytest.fixture(scope="module")
def alpha_review_master(sandbox, digest):
    return StubReviewer(sandbox, "consensus").review(ALPHA, "prestate-freeze", digest, WINDOW_START)


@pytest.fixture()
def review(alpha_review_master):
    return copy.deepcopy(alpha_review_master)


def _rand(n: int, alphabet: str = string.ascii_letters + string.digits, seed: int = 1) -> str:
    rnd = random.Random(seed)
    while True:
        s = "".join(rnd.choice(alphabet) for _ in range(n))
        if not _PLACEHOLDER.search(s):
            return s


def _both_reject(data) -> tuple[list[str], list[str]]:
    js = schemas.jsonschema_errors(data)
    _, pe = schemas.pydantic_errors(data)
    return js, pe


# =========================================================================== schemas


def test_schema_json_on_disk_is_current():
    assert schemas.SCHEMA_PATH.exists(), "run: python -m council schema --write"
    assert schemas.load_schema() == schemas.build_json_schema()


def test_schema_is_valid_draft_2020_12():
    from jsonschema import Draft202012Validator

    s = schemas.build_json_schema()
    Draft202012Validator.check_schema(s)
    assert s["$schema"].endswith("2020-12/schema") and s["additionalProperties"] is False
    for name in ("SettleCwCheck", "QueuePositionCheck", "ClusteredBootstrapCheck", "MoveGCheck", "HalfSplitCheck"):
        assert "allOf" in s["$defs"][name], name


def _walk(node, fn, path="#"):
    if isinstance(node, dict):
        fn(node, path)
        for k, v in node.items():
            _walk(v, fn, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _walk(v, fn, f"{path}/{i}")


def test_provider_schema_is_shape_only_and_complete():
    prov, canon = schemas.provider_schema(), schemas.build_json_schema()
    banned = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength", "pattern",
              "allOf", "if", "then", "else", "not", "contains", "minItems", "maxItems", "uniqueItems", "const"}

    def check(node, path):
        if "properties" in node:
            assert node.get("additionalProperties") is False, path
            assert set(node["required"]) == set(node["properties"]), path
        bad = banned & {k for k in node if not path.endswith("/properties")}
        assert not bad, (path, bad)

    _walk(prov, check)
    assert set(prov["properties"]) == set(canon["properties"])
    for name, d in canon["$defs"].items():
        assert set(prov["$defs"][name]["properties"]) == set(d["properties"]), name


def test_valid_review_passes_both_validators(review, digest):
    out = schemas.validate_review(review, expected_reviewer=ALPHA, expected_gate="prestate-freeze",
                                  expected_bundle=digest)
    assert out.ok, out.errors
    assert out.review.verdict == "PASS" and out.review.independent_metrics_check.all_gates_pass
    assert out.review.status_counts() == {"VERIFIED": 3, "SUPPORTED": 2, "HYPOTHESIS": 1, "UNKNOWN": 1}


def _m_missing_basis(r): del r["epistemic_claims"][0]["academic_basis"]
def _m_empty_basis(r): r["epistemic_claims"][0]["academic_basis"] = []
def _m_unknown_citation(r): r["epistemic_claims"][0]["academic_basis"][0]["citation_key"] = "made_up_2099"
def _m_unknown_rubric(r): r["epistemic_claims"][0]["academic_basis"][0]["rubric_item"] = "XYZ-9"
def _m_verified_no_repro(r): r["epistemic_claims"][0]["reproduction_sql_or_py"] = {"language": "none", "code": "", "expected": None, "tolerance": None}
def _m_verified_null_expected(r): r["epistemic_claims"][0]["reproduction_sql_or_py"].update(expected=None, tolerance=None)
def _m_extra_root(r): r["confidence"] = 0.9
def _m_extra_nested(r): r["independent_metrics_check"]["move_g"]["p_value"] = 0.01
def _m_bad_status(r): r["epistemic_claims"][0]["status"] = "PROBABLE"
def _m_q5_passed(r): r["independent_metrics_check"]["queue_position"]["q_assumed"] = 5
def _m_q0_unverified_passed(r): r["independent_metrics_check"]["queue_position"]["q_assumed"] = 0
def _m_resamples_low(r): r["independent_metrics_check"]["clustered_bootstrap"]["n_resamples"] = 19_999
def _m_ci_low_negative(r): r["independent_metrics_check"]["clustered_bootstrap"]["ci_low"] = -1.0
def _m_ci_level_low(r): r["independent_metrics_check"]["clustered_bootstrap"]["ci_level"] = 0.9
def _m_seed_null(r): r["independent_metrics_check"]["clustered_bootstrap"]["seed"] = None
def _m_move_g_weak(r): r["independent_metrics_check"]["move_g"]["z"] = -1.6
def _m_half_negative(r): r["independent_metrics_check"]["half_split"]["second_half"]["settle_cw"] = -5.0
def _m_half_14_days(r): r["independent_metrics_check"]["half_split"]["first_half"]["days"] = 14
def _m_settle_unmarked(r): r["independent_metrics_check"]["settle_cw"]["settlement_marked"] = False
def _m_metric_name(r): r["independent_metrics_check"]["settle_cw"]["pnl_metric"] = "mid_marked"
def _m_all_gates_lie(r): r["independent_metrics_check"]["all_gates_pass"] = False


def _m_pass_with_failing_gate(r):
    r["independent_metrics_check"]["move_g"].update(z=-1.0, passed=False)
    r["independent_metrics_check"]["all_gates_pass"] = False


def _m_pass_with_blocker(r):
    r["red_flags"] = [{"rubric_item": "OVF-1", "severity": "BLOCKER", "citation_key": "nosek_et_al_2018",
                       "description": "hold-out was opened before the freeze"}]


def _m_pass_without_verified(r):
    for c in r["epistemic_claims"]:
        if c["status"] == "VERIFIED":
            c["status"] = "SUPPORTED"


def _m_gate_repro_none(r):
    r["independent_metrics_check"]["move_g"]["reproduction_sql_or_py"] = {"language": "none", "code": "",
                                                                           "expected": None, "tolerance": None}


def _m_bad_digest(r): r["bundle_sha256"] = "XYZ"
def _m_schema_version(r): r["schema_version"] = "pm-maker-council/0.9"
def _m_tolerance_without_expected(r): r["epistemic_claims"][2]["reproduction_sql_or_py"]["expected"] = None


BOTH_REJECT = [
    _m_missing_basis, _m_empty_basis, _m_unknown_citation, _m_unknown_rubric, _m_verified_no_repro,
    _m_verified_null_expected, _m_extra_root, _m_extra_nested, _m_bad_status, _m_q5_passed, _m_q0_unverified_passed,
    _m_resamples_low, _m_ci_low_negative, _m_ci_level_low, _m_seed_null, _m_move_g_weak, _m_half_negative,
    _m_half_14_days, _m_settle_unmarked, _m_metric_name, _m_all_gates_lie, _m_pass_with_failing_gate,
    _m_pass_with_blocker, _m_pass_without_verified, _m_gate_repro_none, _m_bad_digest, _m_schema_version,
    _m_tolerance_without_expected,
]


@pytest.mark.parametrize("mutate", BOTH_REJECT, ids=lambda f: f.__name__[3:])
def test_invalid_reviews_rejected_by_both_validators(review, mutate):
    mutate(review)
    js, pe = _both_reject(review)
    assert js, "JSON Schema accepted an invalid review"
    assert pe, "pydantic accepted an invalid review"
    assert not schemas.validate_review(review).ok


def test_rules_only_pydantic_can_express(review):
    dup = copy.deepcopy(review)
    dup["epistemic_claims"][1]["claim_id"] = "C1"
    assert not schemas.validate_review(dup).ok
    span = copy.deepcopy(review)
    span["independent_metrics_check"]["half_split"]["second_half"]["start"] = "2026-10-17"
    assert not schemas.validate_review(span).ok
    inv = copy.deepcopy(review)
    inv["independent_metrics_check"]["clustered_bootstrap"]["ci_high"] = 1.0
    assert not schemas.validate_review(inv).ok


def test_q0_accepted_only_when_verified_with_evidence(review):
    qp = review["independent_metrics_check"]["queue_position"]
    qp.update(q_assumed=0, q0_verified=True, q0_verification="L2 snapshots: our quotes were first in queue on "
                                                            "97% of fills (sample of 40 markets)", passed=True)
    assert schemas.validate_review(review).ok
    qp["q0_verification"] = "   "
    assert not schemas.validate_review(review).ok


def test_move_g_threshold_boundary(review):
    mg = review["independent_metrics_check"]["move_g"]
    mg.update(z=-1.645, passed=True)
    assert schemas.validate_review(review).ok
    mg.update(z=-1.6449, passed=True)
    assert not schemas.validate_review(review).ok
    mg.update(passed=False)
    review["independent_metrics_check"]["all_gates_pass"] = False
    review["verdict"] = "FAIL"
    assert schemas.validate_review(review).ok


@pytest.mark.parametrize("gate", schemas.GATE_NAMES)
def test_validators_agree_when_passed_flag_flips(review, gate):
    for flip_all in (False, True):
        r = copy.deepcopy(review)
        r["independent_metrics_check"][gate]["passed"] = False
        r["verdict"] = "FAIL"
        if flip_all:
            r["independent_metrics_check"]["all_gates_pass"] = False
        js, pe = _both_reject(r)
        assert bool(js) == bool(pe)
        assert js  # every gate passes on these numbers, so passed=false contradicts the rule


def test_echo_mismatch_and_strict_parsing(review, digest):
    out = schemas.validate_review(review, expected_reviewer=BETA, expected_bundle=digest)
    assert not out.ok and any("echo: reviewer_id" in e for e in out.errors)
    text = json.dumps(review).replace(json.dumps(review["independent_metrics_check"]["move_g"]["z"]), "NaN", 1)
    assert not schemas.validate_review(text).ok
    with pytest.raises(schemas.ReviewParseError):
        schemas.strict_json_loads('{"a": 1, "a": 2}')
    with pytest.raises(schemas.ReviewParseError):
        schemas.strict_json_loads('{"a": Infinity}')


def test_extract_json_object_variants(review):
    body = json.dumps(review)
    noisy = f"\x1b[2m⠋ thinking\r\x1b[0mSure! Here it is:\n```json\n{body}\n```\nanything else?"
    assert schemas.extract_json_object(noisy)["reviewer_id"] == ALPHA
    assert schemas.extract_json_object(json.dumps({"type": "result", "result": body}))["verdict"] == "PASS"
    two = f'{{"note": "draft"}}\nprose {body} trailing'
    assert schemas.extract_json_object(two)["schema_version"] == schemas.SCHEMA_VERSION
    with pytest.raises(schemas.ReviewParseError):
        schemas.extract_json_object("I cannot do that.")


# =========================================================================== citations and prompts


def test_registry_and_rubric_are_consistent():
    assert len(citations.REGISTRY) >= 40
    keys = set(citations.CITATION_KEYS)
    families = {i.family for i in RUBRIC}
    assert families == set(citations.FAMILIES) == {"INV", "QUE", "OVF", "PMK", "CLU"}
    for item in RUBRIC:
        assert item.citations and set(item.citations) <= keys, item.id
    gates = {i.gate for i in RUBRIC if i.gate}
    assert gates == set(schemas.GATE_NAMES) == {g for g, _ in GATE_SPEC}
    for c in citations.REGISTRY.values():
        assert c.doi is None or re.fullmatch(r"10\.\d{4,9}/\S+", c.doi), c.key
        assert c.doi or c.url, f"{c.key} needs a DOI or a URL"
        assert c.families and set(c.families) <= set(citations.FAMILIES)
    must_have = {"glosten_milgrom_1985", "avellaneda_stoikov_2008", "cont_stoikov_talreja_2010", "moallemi_yuan_2016",
                 "bailey_borwein_lopezdeprado_zhu_2014", "bailey_lopezdeprado_2014_dsr", "wolfers_zitzewitz_2004",
                 "cameron_gelbach_miller_2011"}
    assert must_have <= keys


def test_review_prompts_are_blind_and_complete(sandbox, referee, demo, digest):
    spec = BundleSpec.load(demo.bundle)
    sealed = sealed_paths_from(spec.seal_file, spec.root)
    packet = build_packet(spec, digest, sandbox, sealed, referee, parse_named_sql((demo.bundle / "metrics.sql").read_text()))
    pa, pb = (build_review_prompt(packet, rid, "prestate-freeze") for rid in (ALPHA, BETA))
    assert pa.combined().replace(ALPHA, "X") == pb.combined().replace(BETA, "X")
    assert BETA not in pa.combined() and ALPHA not in pb.combined()
    text = pa.combined()
    for needle in ("ACADEMIC AUDIT RUBRIC", "CITATION REGISTRY", "OUTPUT SCHEMA", "UNTRUSTED DATA",
                   "<<<BEGIN FILE README.md", "memory_limit='2GB', threads=1", "clustered_bootstrap -> ci_low",
                   "pnl_by_market_day", "-- name: move_g_z", *RUBRIC_IDS):
        assert needle in text, needle
    assert "oos_pnl_2026-11.csv" not in text and "MKT-000-A,EV-000,2026-11" not in text
    assert all(not f.path.startswith("holdout/") for f in packet.files)
    assert_no_secrets(text, "prompt")
    esc = build_escalation_prompt(packet, "live-deploy", reviews={ALPHA: {"verdict": "PASS"}, BETA: None},
                                  reproduction_log=[{"item": "claim C1"}], referee=referee.to_dict(),
                                  reasons=["disagreement"])
    assert "ESCALATION" in esc.user and "REVIEWER_ID: Reviewer_Gamma" in esc.user and "COUNCIL RECORD" in esc.user


# =========================================================================== Stage 0: seal guard


def _mk_holdout(root: Path) -> Path:
    h = root / "holdout"
    (h / "sub").mkdir(parents=True)
    (h / "a.csv").write_text("x\n1\n")
    (h / "sub" / "b.csv").write_text("y\n2\n")
    return h


def test_seal_locks_permissions_and_verifies_without_opening(tmp_path, monkeypatch):
    h = _mk_holdout(tmp_path)
    rec = create_seal(tmp_path, ["holdout"], tmp_path / "seal.json", lock=True)
    assert len(rec["entries"]) == 4
    assert stat.S_IMODE(os.lstat(h / "a.csv").st_mode) == 0o000
    assert stat.S_IMODE(os.lstat(h).st_mode) == 0o500
    import builtins
    import io as _io

    real_open, real_os_open = builtins.open, os.open

    def guard(path, *a, **k):
        if str(Path(os.fsdecode(path)).resolve()).startswith(str(h.resolve())):
            raise AssertionError(f"sealed file opened: {path}")
        return real_open(path, *a, **k)

    def guard_os(path, *a, **k):
        if str(Path(os.fsdecode(path)).resolve()).startswith(str(h.resolve())):
            raise AssertionError(f"sealed file opened: {path}")
        return real_os_open(path, *a, **k)

    monkeypatch.setattr(builtins, "open", guard)
    monkeypatch.setattr(_io, "open", guard)
    monkeypatch.setattr(os, "open", guard_os)
    res = verify_seal(tmp_path / "seal.json", tmp_path)
    assert res.status == PASS, res.details
    sec = scan_secrets(tmp_path, exclude=[h])
    assert sec.status == PASS


def _t_mtime(h): os.utime(h / "a.csv", ns=(os.lstat(h / "a.csv").st_atime_ns, os.lstat(h / "a.csv").st_mtime_ns + 10**9))
def _t_size(h): (h / "a.csv").write_text("x\n1\n2\n")
def _t_chmod(h): os.chmod(h / "a.csv", 0o644)
def _t_missing(h): (h / "sub" / "b.csv").unlink()
def _t_added(h): (h / "sub" / "c.csv").write_text("z\n")


def _t_replaced(h):
    st = os.lstat(h / "a.csv")
    data = (h / "a.csv").read_bytes()
    (h / "a.csv").unlink()
    (h / "a.csv").write_bytes(data)
    os.chmod(h / "a.csv", stat.S_IMODE(st.st_mode))
    os.utime(h / "a.csv", ns=(st.st_atime_ns, st.st_mtime_ns))


def _t_copied(h):
    """Like `cp -a` / `rsync -a` restoring the tree: new inode and ctime, every other field preserved."""
    st_dir = os.lstat(h)
    _t_replaced(h)
    os.utime(h, ns=(st_dir.st_atime_ns, st_dir.st_mtime_ns))


@pytest.mark.parametrize("tamper", [_t_mtime, _t_size, _t_chmod, _t_missing, _t_added, _t_replaced, _t_copied],
                         ids=lambda f: f.__name__[3:])
def test_seal_detects_tampering(tmp_path, tamper):
    h = _mk_holdout(tmp_path)
    create_seal(tmp_path, ["holdout"], tmp_path / "seal.json", lock=False)
    assert verify_seal(tmp_path / "seal.json", tmp_path).status == PASS
    tamper(h)
    res = verify_seal(tmp_path / "seal.json", tmp_path)
    assert res.status == FAIL and res.blocking, res.details


def test_seal_profiles_and_atime(tmp_path):
    h = _mk_holdout(tmp_path)
    create_seal(tmp_path, ["holdout"], tmp_path / "seal.json", lock=False)
    _t_copied(h)  # what a metadata-preserving copy to/from Drive looks like
    assert verify_seal(tmp_path / "seal.json", tmp_path, profile="strict").status == FAIL
    assert verify_seal(tmp_path / "seal.json", tmp_path, profile="portable").status == PASS
    st_dir = os.lstat(h)
    _t_replaced(h)  # unlink + recreate also bumps the directory mtime, which even the portable profile sees
    assert verify_seal(tmp_path / "seal.json", tmp_path, profile="portable").status == FAIL
    os.utime(h, ns=(st_dir.st_atime_ns, st_dir.st_mtime_ns))
    assert verify_seal(tmp_path / "seal.json", tmp_path, profile="portable").status == PASS
    st = os.lstat(h / "sub" / "b.csv")
    os.utime(h / "sub" / "b.csv", ns=(st.st_atime_ns + 5 * 10**9, st.st_mtime_ns))
    res = verify_seal(tmp_path / "seal.json", tmp_path, profile="portable")
    assert res.status == WARN and not res.blocking
    assert verify_seal(tmp_path / "seal.json", tmp_path, profile="portable", fail_on_atime=True).status == FAIL
    assert verify_seal(None, tmp_path).status == FAIL
    with pytest.raises(ValueError):
        create_seal(tmp_path, ["../etc"], tmp_path / "x.json")


# =========================================================================== Stage 0: secret blocker

SECRET_SAMPLES = {
    "anthropic_api_key": lambda: "key: " + "sk-" + "ant-" + "api03-" + _rand(64),
    "openai_api_key": lambda: "OPENAI=" + "sk-" + "proj-" + _rand(48, seed=2),
    "aws_access_key_id": lambda: "aws_id=" + "AK" + "IA" + _rand(16, string.ascii_uppercase + string.digits, 3),
    "github_token": lambda: "token " + "gh" + "p_" + _rand(36, seed=4),
    "huggingface_token": lambda: "hf" + "_" + _rand(34, seed=5),
    "google_api_key": lambda: "AI" + "za" + _rand(35, seed=6),
    "private_key_block": lambda: "-----BEGIN " + "OPENSSH PRIVATE KEY-----\nabc\n",
    "evm_private_key": lambda: "private_key = '0x" + _rand(64, "0123456789abcdef", 7) + "'",
    "url_credentials": lambda: "postgres://admin:" + _rand(14, seed=8) + "@db.internal:5432/pm",
    "slack_token": lambda: "xo" + "xb-" + _rand(30, string.digits + string.ascii_letters, 9),
    "generic_secret_assignment": lambda: 'client_secret = "' + _rand(24, seed=10) + '"',
}


@pytest.mark.parametrize("name", sorted(SECRET_SAMPLES))
def test_secret_patterns_detect_and_redact(name):
    text = SECRET_SAMPLES[name]()
    hits = scan_text(f"line one\n{text}\n", "f.txt")
    assert any(h.pattern == name for h in hits), hits
    secret_core = re.sub(r"^[^=:'\"]*[=:]\s*|^token |^key: ", "", text).strip("'\"")[8:]
    for h in hits:
        assert h.line == 2
        assert secret_core not in str(h)


def test_secret_scanner_has_no_false_positives_on_bundle_noise():
    noise = "\n".join([
        f"{hashlib.sha256(b'x').hexdigest()}  data/research.duckdb",
        "commit 3f2a9c4e1b7d8a6f5e4d3c2b1a0f9e8d7c6b5a49",
        "run_id 7b1e4c2a-9f3d-4e5b-8a6c-1d2e3f4a5b6c",
        "ANTHROPIC_API_KEY=sk-ant-api03-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
        "aws_access_key_id = AKIAIOSFODNN7EXAMPLE",
        "password = '<your-password-here>'",
        "api_key = os.environ['ANTHROPIC_API_KEY']",
        "SELECT sum(settle_cw) FROM pnl_by_market_day",
    ])
    assert scan_text(noise) == []


def test_secret_blocker_files_and_prompt_guard(tmp_path):
    (tmp_path / ".env").write_text("A=1\n")
    (tmp_path / "notes.md").write_text("deploy with " + SECRET_SAMPLES["anthropic_api_key"]() + "\n")
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01" + b"sk-ant-api03-" + b"A" * 50)
    res = scan_secrets(tmp_path)
    assert res.status == FAIL
    assert {d.split(": ")[1].split(" ")[0] for d in res.details} >= {"credential_filename", "anthropic_api_key"}
    assert res.data["binary_skipped"] == 1
    with pytest.raises(PermissionError):
        assert_no_secrets("x " + SECRET_SAMPLES["github_token"](), "prompt")


# =========================================================================== Stage 0: manifest


def _mk_bundle(root: Path) -> Path:
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("alpha\n")
    (root / "sub" / "b.json").write_text('{"b": 1}\n')
    return write_manifest(root)


def test_manifest_round_trip_and_digest(tmp_path):
    m = _mk_bundle(tmp_path)
    res = verify_manifest(tmp_path)
    assert res.status == PASS and res.data["files_verified"] == 2
    assert res.data["bundle_sha256"] == hashlib.sha256(m.read_bytes()).hexdigest()
    if shutil.which("sha256sum"):
        both = verify_manifest(tmp_path, use_coreutils=True)
        assert both.status == PASS and both.data["coreutils_check"] is True


def _mm_flip(root, m): (root / "a.txt").write_text("alphA\n")
def _mm_missing(root, m): (root / "sub" / "b.json").unlink()
def _mm_unlisted(root, m): (root / "new.py").write_text("print(1)\n")
def _mm_traversal(root, m): m.write_text(m.read_text() + f"{'0' * 64}  ../outside.txt\n")
def _mm_duplicate(root, m): m.write_text(m.read_text() + m.read_text().splitlines()[0] + "\n")
def _mm_malformed(root, m): m.write_text("not-a-digest  a.txt\n")


def _mm_symlink(root, m):
    (root / "a.txt").unlink()
    (root / "a.txt").symlink_to(root / "sub" / "b.json")


@pytest.mark.parametrize("tamper", [_mm_flip, _mm_missing, _mm_unlisted, _mm_traversal, _mm_duplicate,
                                    _mm_malformed, _mm_symlink], ids=lambda f: f.__name__[4:])
def test_manifest_detects_problems(tmp_path, tamper):
    m = _mk_bundle(tmp_path)
    tamper(tmp_path, m)
    res = verify_manifest(tmp_path)
    assert res.status == FAIL, res
    assert res.details or "malformed" in res.summary


def test_manifest_refuses_to_hash_sealed_paths(tmp_path):
    _mk_holdout(tmp_path)
    (tmp_path / "a.txt").write_text("a\n")
    write_manifest(tmp_path)  # careless: lists the hold-out
    res = verify_manifest(tmp_path, sealed=[tmp_path / "holdout"])
    assert res.status == FAIL and any("SEALED" in d for d in res.details)
    write_manifest(tmp_path, exclude=[tmp_path / "holdout"])
    assert verify_manifest(tmp_path, sealed=[tmp_path / "holdout"]).status == PASS


# =========================================================================== Stage 0: baseline pytest


def test_baseline_pytest_runner(tmp_path):
    good, bad, empty = tmp_path / "good", tmp_path / "bad", tmp_path / "empty"
    for d in (good, bad, empty):
        d.mkdir()
        (d / "pytest.ini").write_text("[pytest]\n")
    (good / "test_ok.py").write_text("def test_ok():\n    assert 1 + 1 == 2\n")
    (bad / "test_no.py").write_text("def test_no():\n    assert False\n")
    r = run_baseline_pytest(good)
    assert r.status == PASS and "1 passed" in r.summary
    r = run_baseline_pytest(bad)
    assert r.status == FAIL and "1 failed" in r.summary
    assert run_baseline_pytest(empty).status == FAIL
    assert run_baseline_pytest(empty, allow_no_tests=True).status == WARN
    assert run_baseline_pytest(None).status == FAIL
    assert run_baseline_pytest(tmp_path / "nope").status == FAIL


# =========================================================================== sandbox


def test_sandbox_settings_are_locked_read_only(sandbox):
    s = sandbox.settings()
    assert s["access_mode"] == "read_only"
    assert s["memory_limit"] in ("1.8 GiB", "1.9 GiB", "2.0 GB", "2GB")  # DuckDB reports 2GB as 1.8 GiB
    assert s["threads"] == 1
    assert s["enable_external_access"] is False and s["lock_configuration"] is True
    assert s["autoload_known_extensions"] is False and s["autoinstall_known_extensions"] is False


def test_sandbox_sql_scalar_and_comparison(sandbox):
    r = sandbox.run_sql("SELECT count(*) FROM pnl_by_market_day", expected=3600.0, tolerance=0.0)
    assert r.ok and r.value == 3600.0 and r.matched is True
    r = sandbox.run_sql("SELECT count(*) FROM pnl_by_market_day", expected=3601.0, tolerance=0.5)
    assert r.ok and r.matched is False
    r = sandbox.run_sql("WITH t AS (SELECT 2 AS x) SELECT x * 21 FROM t")
    assert r.ok and r.value == 42.0 and r.matched is None


@pytest.mark.parametrize("sql", [
    "CREATE TEMP TABLE t AS SELECT 1",
    "INSERT INTO markets VALUES ('x','y','z','w',true,1,DATE '2026-01-01')",
    "DELETE FROM markets",
    "COPY markets TO 'out.csv'",
    "ATTACH 'other.duckdb'",
    "SET threads = 8",
    "PRAGMA version",
    "INSTALL httpfs",
    "SELECT 1; SELECT 2",
    "SELECT * FROM read_text('/etc/passwd')",
    "SELECT * FROM read_csv('/etc/hostname')",
    "SELECT * FROM glob('/root/*')",
])
def test_sandbox_sql_policy_blocks(sandbox, sql):
    r = sandbox.run_sql(sql, expected=1.0, tolerance=0.0)
    assert not r.ok and r.matched is False and r.error


def test_sandbox_blocks_holdout_references_and_overlap(sandbox, demo):
    holdout_file = demo.bundle / "holdout" / "oos_pnl_2026-11.csv"
    r = sandbox.run_sql(f"SELECT count(*) FROM read_csv('{holdout_file}')")
    assert not r.ok and "hold-out" in r.error
    with pytest.raises(SandboxPolicyError):
        DuckDBSandbox(SandboxConfig(database=demo.bundle / "data" / "research.duckdb", data_dirs=(demo.bundle,),
                                    denied_paths=(demo.bundle / "holdout",)))


def test_sandbox_python_snippets(sandbox):
    ok = sandbox.run_python("rows = con.execute('SELECT settle_cw FROM pnl_by_market_day').fetchall()\n"
                            "result = float(np.sum([r[0] for r in rows]))")
    ref = sandbox.run_sql("SELECT sum(settle_cw) FROM pnl_by_market_day")
    assert ok.ok and abs(ok.value - ref.value) < 1e-6
    assert not sandbox.run_python("import json\nresult = 'not a number'").ok


@pytest.mark.parametrize("code", [
    "import os\nresult = 1",
    "import subprocess\nresult = 1",
    "from os import path\nresult = 1",
    "result = open('/etc/passwd').read()",
    "result = eval('1')",
    "result = (1).__class__",
    "result = getattr(np, 'save')",
    "x = np.zeros(3)\nx.tofile('a.bin')\nresult = 1",
    "import numpy\nresult = numpy.ctypeslib",
    "global con\nresult = 1",
])
def test_python_policy_rejects_statically(code):
    with pytest.raises(SandboxPolicyError):
        check_python_policy(code)


def test_python_runtime_guards(sandbox):
    r = sandbox.run_python("np.save('x.npy', np.zeros(3))\nresult = 1.0")
    assert not r.ok and "denied" in r.error
    r = sandbox.run_python("result = con.execute(\"COPY markets TO 'm.csv'\").fetchone()[0]")
    assert not r.ok
    quick = DuckDBSandbox(SandboxConfig(database=sandbox.database, data_dirs=sandbox.data_dirs,
                                        denied_paths=sandbox.denied, timeout_s=2))
    t0 = time.monotonic()
    r = quick.run_python("while True:\n    pass")
    assert not r.ok and "timeout" in r.error and time.monotonic() - t0 < 15


def test_sandbox_is_thread_safe(sandbox):
    results, errors = [], []

    def worker():
        for _ in range(5):
            r = sandbox.run_sql("SELECT count(*) FROM markets")
            (results if r.ok else errors).append(r)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(results) == 20


# =========================================================================== referee


def test_parse_named_sql():
    q = parse_named_sql("-- header\n-- name: a\nSELECT 1;\n\n-- name: b_2\n-- comment\nSELECT 2\n;\n")
    assert q == {"a": "SELECT 1", "b_2": "-- comment\nSELECT 2"}


def test_bootstrap_reproducible_and_chunk_invariant():
    y = np.random.default_rng(0).normal(1.0, 3.0, size=(12, 9))
    for scheme in ("rows", "cols", "twoway"):
        a = cluster_bootstrap_totals(y, scheme=scheme, n_resamples=5000, seed=99)
        b = cluster_bootstrap_totals(y, scheme=scheme, n_resamples=5000, seed=99, chunk=7)
        c = cluster_bootstrap_totals(y, scheme=scheme, n_resamples=5000, seed=100)
        # same draws whatever the chunk size; BLAS may round the products differently in the last ulp
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=0)
        assert np.array_equal(a, cluster_bootstrap_totals(y, scheme=scheme, n_resamples=5000, seed=99))
        assert not np.allclose(a, c)
        assert abs(a.mean() - y.sum()) < 4 * a.std() / np.sqrt(5000)  # the bootstrap total is unbiased
    rows = cluster_bootstrap_totals(y, scheme="rows", n_resamples=20000, seed=1)
    expected_sd = np.sqrt(12 * np.var(y.sum(axis=1)))  # multinomial resampling of 12 cluster totals
    assert abs(rows.std() - expected_sd) / expected_sd < 0.05
    lo, hi = percentile_ci(rows, 0.95)
    assert lo < y.sum() < hi
    with pytest.raises(ValueError):
        cluster_bootstrap_totals(y, scheme="threeway", n_resamples=10, seed=1)


def test_referee_on_demo_bundle(referee, sandbox, digest):
    assert referee.all_gates_pass, referee.gates
    total = sandbox.run_sql("SELECT sum(settle_cw) FROM pnl_by_market_day").value
    assert abs(referee.settle_cw["value"] - total) < 1e-6
    hs = referee.half_split
    assert abs(hs["first_half"]["settle_cw"] + hs["second_half"]["settle_cw"] - total) < 1e-6
    assert hs["first_half"]["data_days"] == hs["second_half"]["data_days"] == 15
    bt = referee.clustered_bootstrap
    assert bt["n_resamples"] == 20_000 and len(bt["schemes"]) == 4
    assert bt["ci_low"] == min(s["ci_low"] for s in bt["schemes"].values()) > 0
    assert bt["seed"] == derive_seed(digest, bt["governing_scheme"])
    assert referee.move_g["z"] <= -1.645 and referee.queue_position["q_assumed"] == 10
    assert referee.notes == []


def test_referee_rejects_weak_edge(tmp_path):
    d = build_demo(tmp_path / "w", "weak-edge")
    sb = DuckDBSandbox(SandboxConfig(database=d.bundle / "data" / "research.duckdb", data_dirs=(d.bundle / "data",),
                                     denied_paths=(d.bundle / "holdout",)))
    ref = compute_referee(sb, bundle_sha256="0" * 64, window={"start": "2026-10-01", "days": 30})
    assert not ref.gates["half_split"] and not ref.all_gates_pass
    assert ref.half_split["second_half"]["settle_cw"] < 0


def test_compare_with_referee(review, referee):
    imc = schemas.CouncilReview.model_validate_json(json.dumps(review)).independent_metrics_check
    assert compare_with_referee(imc, referee) == []
    bad = copy.deepcopy(review)
    bad["independent_metrics_check"]["settle_cw"]["value"] *= 1.5
    bad["independent_metrics_check"]["settle_cw"]["reproduction_sql_or_py"]["expected"] *= 1.5
    imc2 = schemas.CouncilReview.model_validate_json(json.dumps(bad)).independent_metrics_check
    d = compare_with_referee(imc2, referee)
    assert any(x.material and x.gate == "settle_cw" and x.field == "value" for x in d)


# =========================================================================== providers


def test_flock_lock_is_exclusive_and_interoperates_with_flock1(tmp_path):
    p = tmp_path / "x.lock"
    with FlockLock(p):
        with pytest.raises(LockBusy):
            FlockLock(p, blocking=False).acquire()
        with pytest.raises(LockBusy):
            FlockLock(p, timeout_s=0.2).acquire()
        if shutil.which("flock"):
            assert subprocess.run(["flock", "-n", str(p), "true"]).returncode == 1
    if shutil.which("flock"):
        assert subprocess.run(["flock", "-n", str(p), "true"]).returncode == 0
    lk = FlockLock(p, blocking=False).acquire()
    assert lk.held
    lk.release()
    assert not lk.held


def _sleepy(name: str, delay: float) -> StubBackend:
    return StubBackend(name, lambda p: "{}", delay_s=delay)


def test_blind_reviews_run_in_parallel_but_providers_are_serialized(tmp_path):
    prompt = ReviewPrompt("system", "user")
    t0 = time.monotonic()
    out = run_parallel({ALPHA: (_sleepy("prov-a", 0.6), prompt), BETA: (_sleepy("prov-b", 0.6), prompt)},
                       schema={}, timeout_s=10, lock_dir=tmp_path)
    parallel = time.monotonic() - t0
    assert all(c.ok for c in out.values()) and parallel < 1.1
    t0 = time.monotonic()
    out = run_parallel({ALPHA: (_sleepy("same", 0.6), prompt), BETA: (_sleepy("same", 0.6), prompt)},
                       schema={}, timeout_s=10, lock_dir=tmp_path)
    serial = time.monotonic() - t0
    assert serial >= 1.15 and max(c.lock_wait_s for c in out.values()) > 0.4


def test_invoke_refuses_prompts_with_secrets(tmp_path):
    called = []
    be = StubBackend("s", lambda p: called.append(1) or "{}")
    with pytest.raises(PermissionError):
        invoke(be, ReviewPrompt("sys", "use " + SECRET_SAMPLES["openai_api_key"]()), reviewer_id=ALPHA, schema={},
               timeout_s=5, lock_dir=tmp_path)
    assert called == []
    bad = StubBackend("boom", lambda p: (_ for _ in ()).throw(RuntimeError("kaput")))
    res = invoke(bad, ReviewPrompt("s", "u"), reviewer_id=ALPHA, schema={}, timeout_s=5, lock_dir=tmp_path)
    assert not res.ok and "kaput" in res.error


def _fake_exe(bindir: Path, name: str, body: str) -> Path:
    bindir.mkdir(exist_ok=True)
    p = bindir / name
    p.write_text(f"#!{PY}\n{body}")
    p.chmod(0o755)
    return p


FAKE_CODEX = r'''
import json, os, sys
args = sys.argv[1:]
prompt = sys.stdin.read()
out = args[args.index("-o") + 1]
schema = json.load(open(args[args.index("--output-schema") + 1]))
open(os.environ["FAKE_LOG"], "w").write(json.dumps({"argv": args, "prompt_len": len(prompt), "cwd_files": os.listdir("."),
                                                     "schema_keys": sorted(schema),
                                                     "codex_key": os.environ.get("CODEX_API_KEY")}))
if not os.environ.get("CODEX_API_KEY"):  # what codex-cli 0.175.0 prints when no key is sent
    sys.stderr.write("ERROR: unexpected status 401 Unauthorized: Missing bearer or basic authentication in header\n")
    sys.exit(1)
open(out, "w").write(open(os.environ["FAKE_REPLY"]).read())
print("codex: session finished")
'''

FAKE_AGY = r'''
import os, sys
args = sys.argv[1:]
assert args[0] == "-p"
prompt = args[1]
if prompt.startswith("Read the file ./REVIEW_PROMPT.md"):
    prompt = open("REVIEW_PROMPT.md").read()
open(os.environ["FAKE_LOG"], "w").write(f"{len(prompt)} tty={sys.stdout.isatty()}")
if sys.stdout.isatty():  # mimics the headless bug: nothing is printed when stdout is not a terminal
    sys.stdout.write("\x1b[2m⠋ reviewing\r\x1b[0m```json\n" + open(os.environ["FAKE_REPLY"]).read() + "\n```\n")
    sys.stdout.flush()
'''


def test_codex_backend_with_fake_cli(tmp_path, monkeypatch, review):
    _fake_exe(tmp_path / "bin", "codex", FAKE_CODEX)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    (tmp_path / "reply.json").write_text(json.dumps(review))
    monkeypatch.setenv("FAKE_REPLY", str(tmp_path / "reply.json"))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "log.json"))
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-placeholder")
    be = CodexBackend(model="gpt-test", reasoning_effort="high")
    cmd = be.command(Path("/s.json"), Path("/o.json"))
    assert cmd[1:6] == ["exec", "--ephemeral", "--sandbox", "read-only", "--skip-git-repo-check"]
    assert cmd[cmd.index("--output-schema") + 1] == "/s.json" and cmd[cmd.index("-o") + 1] == "/o.json"
    assert cmd[cmd.index("-m") + 1] == "gpt-test" and 'model_reasoning_effort="high"' in cmd and cmd[-1] == "-"
    reply = be.complete(ReviewPrompt("sys", "user prompt"), schema=schemas.provider_schema(), timeout_s=30)
    assert json.loads(reply.text)["reviewer_id"] == ALPHA and reply.meta["source"] == "output-last-message"
    log = json.loads((tmp_path / "log.json").read_text())
    assert log["prompt_len"] == len("sys\n\nuser prompt") and log["cwd_files"] == []
    assert "$defs" in log["schema_keys"]
    # codex exec reads only CODEX_API_KEY: the OpenAI key is handed over in the child, os.environ is untouched
    assert log["codex_key"] == "openai-placeholder" and "CODEX_API_KEY" not in os.environ


def test_codex_backend_key_precedence_and_auth_hint(tmp_path, monkeypatch, review):
    _fake_exe(tmp_path / "bin", "codex", FAKE_CODEX)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    (tmp_path / "reply.json").write_text(json.dumps(review))
    monkeypatch.setenv("FAKE_REPLY", str(tmp_path / "reply.json"))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "log.json"))
    assert CodexBackend.env({"OPENAI_API_KEY": "a", "CODEX_API_KEY": "b"})["CODEX_API_KEY"] == "b"
    assert CodexBackend.env({"OPENAI_API_KEY": "a", "CODEX_API_KEY": ""})["CODEX_API_KEY"] == "a"
    assert "CODEX_API_KEY" not in CodexBackend.env({"PATH": "/bin"})
    monkeypatch.setenv("OPENAI_API_KEY", "openai-placeholder")
    monkeypatch.setenv("CODEX_API_KEY", "codex-placeholder")
    CodexBackend().complete(ReviewPrompt("sys", "p"), schema=schemas.provider_schema(), timeout_s=30)
    assert json.loads((tmp_path / "log.json").read_text())["codex_key"] == "codex-placeholder"
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("CODEX_API_KEY")
    with pytest.raises(ProviderError, match=r"Missing bearer.*set CODEX_API_KEY or OPENAI_API_KEY, or run `codex login`"):
        CodexBackend().complete(ReviewPrompt("sys", "p"), schema=schemas.provider_schema(), timeout_s=30)


def test_real_codex_cli_accepts_the_council_command_line(tmp_path):
    """Checks every flag CodexBackend passes against the installed Codex CLI's own `codex exec --help`.

    Runs where the real CLI exists (Colab after `bootstrap(install_codex=True)`, or COUNCIL_REAL_CODEX=<path>);
    `--help` only, so no credentials and no tokens.
    """
    exe = os.environ.get("COUNCIL_REAL_CODEX") or shutil.which("codex")
    if not exe:
        pytest.skip("the real Codex CLI is not installed (put codex on PATH or set COUNCIL_REAL_CODEX)")
    proc = subprocess.run([exe, "exec", "--help"], capture_output=True, text=True, timeout=120)
    help_text = proc.stdout + proc.stderr
    if "Usage: codex exec" not in help_text:
        pytest.skip(f"{exe} is not the OpenAI Codex CLI")
    cmd = CodexBackend(executable=exe, model="any-model").command(tmp_path / "schema.json", tmp_path / "last.txt")
    flags = [t for t in cmd[2:] if t.startswith("-") and t != "-"]
    assert {"--ephemeral", "--sandbox", "--skip-git-repo-check", "--output-schema", "-o", "-m", "-c"} <= set(flags)
    for flag in flags:
        assert re.search(rf"(?:^|[\s,]){re.escape(flag)}(?:[\s,=<]|$)", help_text, re.M), f"codex exec lacks {flag}"
    assert "read-only" in help_text and "stdin" in help_text  # sandbox mode value; `-` reads the prompt from stdin


def test_agy_backend_needs_a_pty(tmp_path, monkeypatch, review):
    _fake_exe(tmp_path / "bin", "agy", FAKE_AGY)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    (tmp_path / "reply.json").write_text(json.dumps(review))
    monkeypatch.setenv("FAKE_REPLY", str(tmp_path / "reply.json"))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "log.txt"))
    small = ReviewPrompt("sys", "short prompt")
    reply = AgyBackend().complete(small, schema={}, timeout_s=30)
    assert "tty=True" in (tmp_path / "log.txt").read_text()
    assert schemas.extract_json_object(reply.text)["verdict"] == "PASS" and "\x1b" not in reply.text
    assert reply.meta["transport"] == "pty+arg"
    with pytest.raises(ProviderError, match="no output"):
        AgyBackend(use_pty=False).complete(small, schema={}, timeout_s=30)
    big = ReviewPrompt("sys", "x" * 150_000)
    reply = AgyBackend().complete(big, schema={}, timeout_s=30)
    assert reply.meta["transport"] == "pty+file"
    assert (tmp_path / "log.txt").read_text().startswith(str(len(big.combined())))


def test_clean_terminal_text():
    assert clean_terminal_text("\x1b[31mred\x1b[0m\r\nok") == "red\nok"
    assert clean_terminal_text("spin 1\rspin 2\rdone") == "done"
    assert clean_terminal_text("\x1b]0;title\x07body") == "body"


def _fake_colab(monkeypatch, reply_text: str, calls: list):
    google = types.ModuleType("google")
    colab = types.ModuleType("google.colab")
    ai = types.ModuleType("google.colab.ai")

    def generate_text(prompt, model_name=None):
        calls.append((len(prompt), model_name))
        return reply_text

    ai.generate_text = generate_text
    ai.list_models = lambda: ["google/gemini-2.5-flash"]
    colab.ai = ai
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "google.colab.ai", ai)


def test_colab_ai_backend_and_alpha_selection(monkeypatch, review):
    monkeypatch.delitem(sys.modules, "google.colab.ai", raising=False)
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    assert isinstance(make_alpha_backend("auto"), (AgyBackend, ColabAIBackend))
    calls: list = []
    _fake_colab(monkeypatch, json.dumps(review), calls)
    be = make_alpha_backend("auto", model="google/gemini-2.5-flash")
    assert isinstance(be, ColabAIBackend) and be.available() == (True, "")
    reply = be.complete(ReviewPrompt("s", "u"), schema={}, timeout_s=10)
    assert json.loads(reply.text)["verdict"] == "PASS" and calls == [(len("s\n\nu"), "google/gemini-2.5-flash")]
    assert be.list_models() == ["google/gemini-2.5-flash"]
    assert isinstance(make_alpha_backend("agy"), AgyBackend)


class _FakeStream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


class _FakeMessages:
    def __init__(self, msg=None, exc=None):
        self.msg, self.exc, self.kwargs = msg, exc, None

    def stream(self, **kwargs):
        self.kwargs = kwargs
        if self.exc:
            raise self.exc
        return _FakeStream(self.msg)


def _fake_client(msg=None, exc=None):
    return types.SimpleNamespace(beta=types.SimpleNamespace(messages=_FakeMessages(msg, exc)))


def _msg(text, stop="end_turn"):
    return types.SimpleNamespace(
        content=[types.SimpleNamespace(type="thinking", thinking="..."), types.SimpleNamespace(type="text", text=text)],
        stop_reason=stop, model="claude-opus-5-5", usage=types.SimpleNamespace(input_tokens=11, output_tokens=22))


def test_anthropic_backend_request_shape(review):
    client = _fake_client(_msg(json.dumps(review)))
    be = AnthropicBackend(client=client)
    schema = schemas.provider_schema()
    reply = be.complete(ReviewPrompt("SYSTEM", "USER"), schema=schema, timeout_s=10)
    kw = client.beta.messages.kwargs
    assert kw["model"] == "claude-opus-5-5" and kw["system"] == "SYSTEM"
    assert kw["messages"] == [{"role": "user", "content": "USER"}]
    assert kw["output_config"] == {"effort": "high", "format": {"type": "json_schema", "schema": schema}}
    assert kw["betas"] == [SERVER_FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert not {"temperature", "top_p", "top_k", "thinking"} & set(kw)
    assert json.loads(reply.text)["verdict"] == "PASS"
    assert reply.meta["served_model"] == "claude-opus-5-5" and reply.meta["output_tokens"] == 22


@pytest.mark.parametrize("stop,match", [("refusal", "declined"), ("max_tokens", "truncated")])
def test_anthropic_backend_stop_reasons(stop, match):
    with pytest.raises(ProviderError, match=match):
        AnthropicBackend(client=_fake_client(_msg("{}", stop))).complete(ReviewPrompt("s", "u"), schema={}, timeout_s=10)


def test_anthropic_backend_error_mapping():
    import anthropic

    try:  # the SDK's HTTP layer: httpx2 in current releases, httpx in older ones
        import httpx2 as httpx
    except ImportError:
        import httpx

    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    cases = [
        (anthropic.APITimeoutError(request=req), "timed out"),
        (anthropic.APIConnectionError(request=req), "could not reach"),
        (anthropic.RateLimitError("slow down", response=httpx.Response(429, request=req), body=None), "429"),
        (anthropic.AuthenticationError("bad key", response=httpx.Response(401, request=req), body=None), "401"),
    ]
    for exc, match in cases:
        with pytest.raises(ProviderError, match=match):
            AnthropicBackend(client=_fake_client(exc=exc)).complete(ReviewPrompt("s", "u"), schema={}, timeout_s=10)


def test_anthropic_backend_availability(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    ok, why = AnthropicBackend().available()
    assert not ok and "ANTHROPIC_API_KEY" in why
    assert AnthropicBackend(client=object()).available() == (True, "")


# ---------------------------------------------- Gamma through the real Anthropic SDK (only the HTTP layer is mocked)


def _http():
    try:  # the SDK's HTTP layer: httpx2 in current releases, httpx in older ones
        import httpx2 as http
    except ImportError:
        import httpx as http
    return http


def _sse(blocks, *, model="claude-opus-5-5", stop="end_turn", iterations=None, stop_details=None) -> bytes:
    """A Messages API event stream. ``blocks``: text strings, or dicts sent as other content blocks."""
    ev = [("message_start", {"type": "message_start", "message": {
        "id": "msg_test", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 1234, "output_tokens": 1, "cache_creation_input_tokens": 0,
                  "cache_read_input_tokens": 0}}})]
    for i, b in enumerate(blocks):
        if isinstance(b, str):
            ev.append(("content_block_start", {"type": "content_block_start", "index": i,
                                               "content_block": {"type": "text", "text": ""}}))
            ev += [("content_block_delta", {"type": "content_block_delta", "index": i,
                                            "delta": {"type": "text_delta", "text": b[j:j + 3000]}})
                   for j in range(0, len(b), 3000)]
        else:
            ev.append(("content_block_start", {"type": "content_block_start", "index": i, "content_block": b}))
        ev.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    usage = {"output_tokens": 987, **({"iterations": iterations} if iterations is not None else {})}
    ev += [("message_delta", {"type": "message_delta", "usage": usage,
                              "delta": {"stop_reason": stop, "stop_sequence": None, "stop_details": stop_details}}),
           ("message_stop", {"type": "message_stop"})]
    return "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in ev).encode()


def _sse_response(payload: bytes):
    return _http().Response(200, headers={"content-type": "text/event-stream"}, content=payload)


def _sdk_client(handler):
    anthropic = pytest.importorskip("anthropic")
    http = _http()
    return anthropic.Anthropic(api_key="placeholder-not-a-key", base_url="https://api.anthropic.invalid",
                               max_retries=0, http_client=http.Client(transport=http.MockTransport(handler)))


def _fallback_payload(text: str, served: str = "fallback-model-under-test") -> bytes:
    hop = {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": served},
           "trigger": {"category": None}}
    zero = {"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    iterations = [{"type": "message", "model": "claude-opus-5-5", "input_tokens": 1000, "output_tokens": 5, **zero},
                  {"type": "fallback_message", "model": served, "input_tokens": 1234, "output_tokens": 980, **zero}]
    return _sse(['{"declined": "partial out', hop, text], iterations=iterations)


def test_anthropic_backend_real_sdk_request_and_stream(review):
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), headers=request.headers, body=json.loads(request.read()))
        return _sse_response(_sse([json.dumps(review)]))

    schema = schemas.provider_schema(GAMMA)
    reply = AnthropicBackend(client=_sdk_client(handler)).complete(ReviewPrompt("sys", "usr"), schema=schema,
                                                                   timeout_s=30)
    assert json.loads(reply.text) == review
    assert reply.meta["served_model"] == "claude-opus-5-5" and reply.meta["fallback_used"] is False
    assert (reply.meta["input_tokens"], reply.meta["output_tokens"]) == (1234, 987)
    body = seen["body"]
    assert seen["url"].startswith("https://api.anthropic.invalid/v1/messages")
    assert SERVER_FALLBACK_BETA in seen["headers"]["anthropic-beta"]
    assert body["model"] == "claude-opus-5-5" and body["max_tokens"] == 64000 and body["stream"] is True
    assert body["system"] == "sys" and body["messages"] == [{"role": "user", "content": "usr"}]
    assert body["fallbacks"] == "default"
    assert body["output_config"] == {"effort": "high", "format": {"type": "json_schema", "schema": schema}}
    assert body["output_config"]["format"]["schema"]["properties"]["reviewer_id"]["enum"] == [GAMMA]
    assert not {"thinking", "temperature", "top_p", "top_k"} & set(body)


def test_anthropic_backend_real_sdk_keeps_only_the_serving_models_text(review):
    payload = _fallback_payload(json.dumps(review))
    reply = AnthropicBackend(client=_sdk_client(lambda r: _sse_response(payload))).complete(
        ReviewPrompt("s", "u"), schema={}, timeout_s=30)
    assert json.loads(reply.text) == review  # the declined model's partial output is not part of the review
    assert reply.meta["fallback_used"] and reply.meta["served_model"] == "fallback-model-under-test"
    assert reply.meta["requested_model"] == "claude-opus-5-5"
    assert reply.meta["fallback_hops"] == [{"from": "claude-opus-5-5", "to": "fallback-model-under-test",
                                            "category": None}]


def test_anthropic_backend_real_sdk_refusal_and_http_errors():
    http = _http()
    refusal = _sse([], stop="refusal", stop_details={"type": "refusal", "category": "general_harms"})
    with pytest.raises(ProviderError, match="declined.*category=general_harms.*after server-side fallbacks"):
        AnthropicBackend(client=_sdk_client(lambda r: _sse_response(refusal))).complete(
            ReviewPrompt("s", "u"), schema={}, timeout_s=30)
    truncated = _sse(['{"verdict": "PA'], stop="max_tokens")
    with pytest.raises(ProviderError, match="truncated"):
        AnthropicBackend(client=_sdk_client(lambda r: _sse_response(truncated))).complete(
            ReviewPrompt("s", "u"), schema={}, timeout_s=30)

    def status(code, kind):
        return lambda r: http.Response(code, json={"type": "error", "error": {"type": kind, "message": kind}})

    for code, kind, match in [(400, "invalid_request_error", r"rejected the request \(400\)"),
                              (401, "authentication_error", "authentication failed"),
                              (404, "not_found_error", "not found"),
                              (429, "rate_limit_error", "rate limit"),
                              (529, "overloaded_error", "error 529")]:
        with pytest.raises(ProviderError, match=match):
            AnthropicBackend(client=_sdk_client(status(code, kind))).complete(ReviewPrompt("s", "u"), schema={},
                                                                              timeout_s=30)

    def down(request):
        raise http.ConnectError("connection refused", request=request)

    with pytest.raises(ProviderError, match="could not reach"):
        AnthropicBackend(client=_sdk_client(down)).complete(ReviewPrompt("s", "u"), schema={}, timeout_s=30)


@pytest.mark.parametrize("fallback", [False, True], ids=["served-as-requested", "served-by-fallback"])
def test_e2e_escalation_through_real_anthropic_sdk(tmp_path, fallback):
    d = build_demo(tmp_path / "disagreement", "disagreement")
    sb = DuckDBSandbox(SandboxConfig(database=d.bundle / "data" / "research.duckdb", data_dirs=(d.bundle / "data",),
                                     denied_paths=(d.bundle / "holdout",)))
    stubs, reviewer, bodies = stub_backends(sb, scenario="disagreement"), StubReviewer(sb, "disagreement"), []

    def handler(request):
        body = json.loads(request.read())
        bodies.append(body)
        text = reviewer(ReviewPrompt(system=body["system"], user=body["messages"][0]["content"]))
        return _sse_response(_fallback_payload(text) if fallback else _sse([text]))

    backends = {ALPHA: stubs[ALPHA], BETA: stubs[BETA], GAMMA: AnthropicBackend(client=_sdk_client(handler))}
    out = io.StringIO()
    res = run_council(CouncilConfig(bundle_dir=d.bundle, gate="prestate-freeze", project_dir=d.project,
                                    run_root=tmp_path / "runs", backends=backends, sandbox_timeout_s=60), out=out)
    assert res.decision == "APPROVE" and res.exit_code == 0 and len(bodies) == 1
    assert "ESCALATION" in bodies[0]["messages"][0]["content"] and bodies[0]["fallbacks"] == "default"
    assert bodies[0]["output_config"]["format"]["schema"]["properties"]["reviewer_id"]["enum"] == [GAMMA]
    rec = res.record
    assert rec["reviews"][GAMMA]["effective"] == "PASS" and rec["escalation"]["performed"]
    meta = rec["providers"][GAMMA]["meta"]
    md = res.read_md.read_text()
    if fallback:
        assert meta["fallback_used"] and meta["served_model"] == "fallback-model-under-test"
        assert "served by fallback-model-under-test via server-side fallback" in out.getvalue()
        assert "| Reviewer_Gamma | anthropic | claude-opus-5-5 -> served by fallback-model-under-test" in md
    else:
        assert not meta["fallback_used"] and meta["served_model"] == "claude-opus-5-5"
        assert "| Reviewer_Gamma | anthropic | claude-opus-5-5 | True |" in md


# =========================================================================== runner: assessment and policy


def _call(rid: str, text: str, ok: bool = True) -> CallResult:
    return CallResult(rid, "test", None, ok, text, None if ok else "boom", 0.1, 0.0, "0" * 64)


def test_assess_reexecutes_and_downgrades(review, sandbox, referee, digest):
    rep = Reproducer(sandbox)
    a = assess(_call(ALPHA, json.dumps(review)), gate="prestate-freeze", bundle_sha256=digest, reproducer=rep,
               referee=referee)
    assert a.valid and a.effective == "PASS" and a.repro_failures == 0 and len(a.repro) == 10
    assert all(a.gate_reproduced.values()) and a.material_discrepancies == 0
    fake = copy.deepcopy(review)
    fake["epistemic_claims"][0]["reproduction_sql_or_py"]["expected"] += 1000.0
    b = assess(_call(ALPHA, json.dumps(fake)), gate="prestate-freeze", bundle_sha256=digest, reproducer=rep,
               referee=referee)
    assert b.effective == "INCONCLUSIVE" and b.downgraded and b.effective_status_counts["VERIFIED"] == 2
    lie = copy.deepcopy(review)
    lie["independent_metrics_check"]["move_g"]["z"] = -9.0
    lie["independent_metrics_check"]["move_g"]["reproduction_sql_or_py"]["expected"] = -9.0
    c = assess(_call(ALPHA, json.dumps(lie)), gate="prestate-freeze", bundle_sha256=digest, reproducer=rep,
               referee=referee)
    assert c.effective == "INCONCLUSIVE" and c.gate_reproduced["move_g"] is False and c.material_discrepancies
    g = assess(_call(ALPHA, "no json here"), gate="prestate-freeze", bundle_sha256=digest, reproducer=rep,
               referee=referee)
    assert g.effective == "INVALID" and "parse" in g.errors[0]
    w = assess(_call(BETA, json.dumps(review)), gate="prestate-freeze", bundle_sha256=digest, reproducer=rep,
               referee=referee)
    assert w.effective == "INVALID" and any("echo" in e for e in w.errors)


def _A(rid, eff, *, repro_fail=False, material=0):
    a = Assessment(rid, "t", None, True, eff != "INVALID", [] if eff != "INVALID" else ["bad json"],
                   None if eff == "INVALID" else eff, eff)
    if repro_fail:
        a.repro.append(ReproRecord(rid, "claim C1", "sql", "VERIFIED", 1.0, None, 2.0, True, False, None, 0.0))
    a.material_discrepancies = material
    return a


@pytest.mark.parametrize("gate,a,b,g,escalates,decision", [
    ("routine", "PASS", "PASS", None, False, "APPROVE"),
    ("routine", "PASS", "FAIL", None, False, "INCONCLUSIVE"),
    ("routine", "FAIL", "INCONCLUSIVE", None, False, "REJECT"),
    ("routine", "PASS", "INVALID", None, False, "INCONCLUSIVE"),
    ("prestate-freeze", "PASS", "PASS", None, False, "APPROVE"),
    ("prestate-freeze", "PASS", "INCONCLUSIVE", "PASS", True, "APPROVE"),
    ("prestate-freeze", "PASS", "INCONCLUSIVE", "FAIL", True, "REJECT"),
    ("prestate-freeze", "PASS", "INCONCLUSIVE", "INCONCLUSIVE", True, "INCONCLUSIVE"),
    ("prestate-freeze", "PASS", "INVALID", "INVALID", True, "INCONCLUSIVE"),
    ("prestate-freeze", "FAIL", "INCONCLUSIVE", "PASS", True, "INCONCLUSIVE"),
    ("prestate-freeze", "FAIL", "PASS", "PASS", True, "APPROVE"),
    ("prestate-freeze", "FAIL", "FAIL", None, False, "REJECT"),
    ("live-deploy", "PASS", "PASS", "PASS", True, "APPROVE"),
    ("live-deploy", "PASS", "PASS", "INCONCLUSIVE", True, "INCONCLUSIVE"),
    ("live-deploy", "PASS", "PASS", "FAIL", True, "REJECT"),
    ("live-deploy", "PASS", "INCONCLUSIVE", "PASS", True, "INCONCLUSIVE"),
    ("live-deploy", "PASS", "FAIL", None, False, "REJECT"),
])
def test_escalation_and_decision_policy(gate, a, b, g, escalates, decision):
    A, B = _A(ALPHA, a), _A(BETA, b)
    reasons, skip = escalation_plan(gate, A, B)
    assert (bool(reasons) and skip is None) == escalates
    G = _A(GAMMA, g) if g else None
    assert decide(gate, A, B, G, escalated=escalates)[0] == decision


def test_reproduction_failures_and_referee_discrepancies_force_escalation():
    reasons, skip = escalation_plan("prestate-freeze", _A(ALPHA, "PASS", repro_fail=True), _A(BETA, "PASS"))
    assert skip is None and any("reproduction" in r for r in reasons)
    reasons, skip = escalation_plan("prestate-freeze", _A(ALPHA, "PASS"), _A(BETA, "PASS", material=2))
    assert skip is None and any("material" in r for r in reasons)
    assert escalation_plan("routine", _A(ALPHA, "PASS", repro_fail=True), _A(BETA, "FAIL"))[0] == []


# =========================================================================== runner: end to end (dry run)


class Spy(Backend):
    def __init__(self, inner: Backend, before=None):
        self.inner, self.before, self.calls = inner, before, 0
        self.name, self.model = inner.name, inner.model

    def complete(self, prompt, *, schema, timeout_s):
        self.calls += 1
        if self.before:
            self.before()
        return self.inner.complete(prompt, schema=schema, timeout_s=timeout_s)


def _spies(d, scenario="consensus", before=None):
    sb = DuckDBSandbox(SandboxConfig(database=d.bundle / "data" / "research.duckdb", data_dirs=(d.bundle / "data",),
                                     denied_paths=(d.bundle / "holdout",)))
    return {rid: Spy(be, before if rid == ALPHA else None) for rid, be in stub_backends(sb, scenario=scenario).items()}


def _run(tmp_path, scenario, gate, *, spies=True, before=None, **kw):
    d = build_demo(tmp_path / scenario, scenario)
    backends = _spies(d, scenario, before) if spies else None
    out = io.StringIO()
    cfg = CouncilConfig(bundle_dir=d.bundle, gate=gate, project_dir=d.project, run_root=tmp_path / "runs",
                        dry_run=True, scenario=scenario, backends=backends, sandbox_timeout_s=60, **kw)
    res = run_council(cfg, out=out)
    return d, res, backends, out.getvalue()


def test_e2e_consensus_prestate_approves_without_escalation(tmp_path):
    d, res, be, out = _run(tmp_path, "consensus", "prestate-freeze")
    assert res.decision == "APPROVE" and res.exit_code == 0
    assert be[ALPHA].calls == be[BETA].calls == 1 and be[GAMMA].calls == 0
    rec = json.loads(res.read_json.read_text())
    assert rec["escalation"]["performed"] is False and rec["stage0"]["tokens_spent"] == 0
    assert rec["referee"]["all_gates_pass"] and rec["sandbox_settings"]["threads"] == 1
    assert {r["name"] for r in rec["stage0"]["results"]} == {"holdout_seal", "secret_scan", "sha256_manifest",
                                                              "baseline_pytest"}
    md = res.read_md.read_text()
    assert "**APPROVE**" in md and "Reproduction log" in md and "Academic basis cited" in md
    assert md == render_read_md(rec)
    ledger = [json.loads(x) for x in (tmp_path / "runs" / "ledger.jsonl").read_text().splitlines()]
    assert ledger[-1]["run_id"] == res.run_id and ledger[-1]["decision"] == "APPROVE"
    prompts = sorted(p.name for p in (res.run_dir / "prompts").iterdir())
    assert prompts == ["Reviewer_Alpha.txt", "Reviewer_Beta.txt"]
    assert "Stage 0 | zero-token pre-flight" in out and "DECISION: APPROVE" in out


def test_e2e_disagreement_escalates(tmp_path):
    d, res, be, out = _run(tmp_path, "disagreement", "prestate-freeze")
    assert res.decision == "APPROVE" and be[GAMMA].calls == 1
    rec = res.record
    assert rec["escalation"]["performed"] and any("disagreement" in r for r in rec["escalation"]["reasons"])
    assert rec["reviews"][BETA]["effective"] == "INCONCLUSIVE" and rec["reviews"][GAMMA]["effective"] == "PASS"
    gamma_prompt = (res.run_dir / "prompts" / "Reviewer_Gamma.txt").read_text()
    assert "ESCALATION" in gamma_prompt and "Q=10 haircut cannot be shown" in gamma_prompt


def test_e2e_live_deploy_requires_unanimity(tmp_path):
    _, res, be, _ = _run(tmp_path, "disagreement", "live-deploy")
    assert res.decision == "INCONCLUSIVE" and res.exit_code == 3 and be[GAMMA].calls == 1
    _, res2, be2, _ = _run(tmp_path / "c", "consensus", "live-deploy")
    assert res2.decision == "APPROVE" and be2[GAMMA].calls == 1


def test_e2e_bad_claim_is_downgraded(tmp_path):
    _, res, _, out = _run(tmp_path, "bad-claim", "prestate-freeze")
    beta = res.record["reviews"][BETA]
    assert beta["verdict"] == "PASS" and beta["effective"] == "INCONCLUSIVE"
    assert beta["downgraded"][0].startswith("C1 VERIFIED->UNKNOWN")
    assert res.decision == "APPROVE" and "PASS not counted" in out


def test_e2e_weak_edge_rejected_with_zero_provider_calls(tmp_path):
    _, res, be, out = _run(tmp_path, "weak-edge", "live-deploy")
    assert res.decision == "REJECT" and res.exit_code == 1
    assert sum(b.calls for b in be.values()) == 0 and res.record["tokens"]["providers_called"] == 0
    assert "half_split" in res.record["rationale"][0]


@pytest.mark.parametrize("scenario,gate_name", [("tampered-holdout", "holdout_seal"), ("leaked-secret", "secret_scan")])
def test_e2e_stage0_blocks_before_any_provider_call(tmp_path, scenario, gate_name):
    d, res, be, out = _run(tmp_path, scenario, "prestate-freeze")
    assert res.decision == "BLOCKED" and res.exit_code == 2
    assert sum(b.calls for b in be.values()) == 0
    failed = [r["name"] for r in res.record["stage0"]["results"] if r["status"] == FAIL]
    assert failed == [gate_name]
    if scenario == "leaked-secret":
        secret = (d.bundle / "code" / "deploy_notes.md").read_text().split("=", 1)[1].strip()
        for blob in (out, res.read_md.read_text(), res.read_json.read_text()):
            assert secret not in blob and secret[12:40] not in blob


def test_e2e_holdout_touched_during_review_blocks(tmp_path):
    target = {}

    def peek():
        f = target["file"]
        os.chmod(f.parent, 0o700)
        os.chmod(f, 0o600)
        f.write_text(f.read_text() + "peeked\n")

    d = build_demo(tmp_path / "x", "consensus")
    target["file"] = d.bundle / "holdout" / "README.txt"
    backends = _spies(d, "consensus", before=peek)
    res = run_council(CouncilConfig(bundle_dir=d.bundle, gate="prestate-freeze", project_dir=d.project,
                                    run_root=tmp_path / "runs", backends=backends, quiet=True))
    assert res.decision == "BLOCKED" and "hold-out changed during the review" in res.record["rationale"][0]


def test_e2e_lock_busy_and_pin_mismatch_block(tmp_path):
    d = build_demo(tmp_path / "x", "consensus")
    runs = tmp_path / "runs"
    runs.mkdir()
    with FlockLock(runs / "council.lock"):
        res = run_council(CouncilConfig(bundle_dir=d.bundle, project_dir=d.project, run_root=runs, dry_run=True,
                                        quiet=True))
    assert res.decision == "BLOCKED" and "council.lock" in res.record["rationale"][0]
    res = run_council(CouncilConfig(bundle_dir=d.bundle, project_dir=d.project, run_root=runs, dry_run=True,
                                    quiet=True, expected_bundle_sha256="f" * 64))
    assert res.decision == "BLOCKED" and "bundle_pin" in res.record["rationale"][0]


def test_e2e_invalid_review_is_fail_closed(tmp_path):
    d = build_demo(tmp_path / "x", "consensus")
    backends = _spies(d)
    backends[BETA] = StubBackend("codex[garbage]", lambda p: "Sorry, I could not complete the review.")
    res = run_council(CouncilConfig(bundle_dir=d.bundle, gate="prestate-freeze", project_dir=d.project,
                                    run_root=tmp_path / "runs", backends=backends, quiet=True))
    assert res.record["reviews"][BETA]["effective"] == "INVALID"
    assert res.record["escalation"]["performed"] and res.decision == "APPROVE"  # Gamma PASS + Alpha PASS
    res = run_council(CouncilConfig(bundle_dir=d.bundle, gate="live-deploy", project_dir=d.project,
                                    run_root=tmp_path / "runs", backends=backends, quiet=True))
    assert res.decision == "INCONCLUSIVE"


# =========================================================================== CLI, bootstrap, notebook


def test_cli_commands(tmp_path, capsys):
    assert main(["schema", "--check"]) == 0
    assert main(["demo", "--scenario", "consensus", "--gate", "routine", "--workdir", str(tmp_path / "demo"),
                 "--quiet"]) == 0
    bundle, project = tmp_path / "demo" / "consensus" / "bundle", tmp_path / "demo" / "consensus" / "project"
    assert main(["stage0", "--bundle", str(bundle), "--project-dir", str(project)]) == 0
    assert main(["referee", "--bundle", str(bundle), "--resamples", "20000"]) == 0
    raw = tmp_path / "raw"
    _mk_holdout(raw)
    (raw / "doc.md").write_text("hello\n")
    assert main(["seal", "--root", str(raw), "--path", "holdout"]) == 0
    first = (raw / "holdout.seal.json").read_bytes()
    assert main(["seal", "--root", str(raw), "--path", "holdout"]) == 64  # the oven stays closed
    assert (raw / "holdout.seal.json").read_bytes() == first
    early = capsys.readouterr()
    assert "already exists" in early.err
    assert main(["seal", "--root", str(raw), "--path", "holdout", "--force"]) == 0
    assert main(["manifest", "--root", str(raw)]) == 0
    assert "holdout/" not in (raw / "MANIFEST.sha256").read_text()
    out = early.out + capsys.readouterr().out
    assert "Stage 0 PASSED" in out and "ALL GATES PASS" in out
    assert main(["run", "--bundle", str(tmp_path / "missing")]) == 64
    v = subprocess.run([PY, "-m", "council", "--version"], cwd=REPO, capture_output=True, text=True)
    assert v.returncode == 0 and __version__ in v.stdout


def test_fresh_bundle_flow_seal_manifest_stage0(tmp_path, capsys):
    """The notebook's "your bundle" flow on an unsealed export: seal once, manifest, Stage 0."""
    d = build_demo(tmp_path / "fresh", "consensus", seal=False)
    assert not d.seal_file.exists() and not d.manifest.exists()
    assert main(["seal", "--root", str(d.bundle), "--path", "holdout"]) == 0
    assert stat.S_IMODE(os.lstat(d.bundle / "holdout" / "oos_pnl_2026-11.csv").st_mode) == 0o000
    assert main(["manifest", "--root", str(d.bundle)]) == 0
    assert "holdout/" not in d.manifest.read_text()
    assert main(["stage0", "--bundle", str(d.bundle), "--project-dir", str(d.project)]) == 0
    assert "Stage 0 PASSED" in capsys.readouterr().out
    with pytest.raises(ValueError):
        build_demo(tmp_path / "t", "tampered-holdout", seal=False)


def test_demo_expectations_cover_every_gate():
    for sc in SCENARIOS:
        assert set(EXPECTED[sc]) == set(schemas.COUNCIL_GATES)


def test_colab_bootstrap_outside_colab(monkeypatch, capsys):
    from council import colab_bootstrap as cb

    for m in ("google.colab", "google.colab.userdata", "google.colab.ai"):
        monkeypatch.delitem(sys.modules, m, raising=False)
    monkeypatch.setattr(cb, "in_colab", lambda: False)
    st = cb.bootstrap(install_missing=False)
    assert st["in_colab"] is False and st["missing_requirements"] == [] and st["pip_install_ok"] is None
    assert cb.missing_requirements({"x": "surely-not-installed-dist-123>=1.0"}) == ["surely-not-installed-dist-123>=1.0"]
    assert "council bootstrap" in capsys.readouterr().out


def test_colab_bootstrap_loads_secrets_without_printing_them(monkeypatch, capsys):
    from council import colab_bootstrap as cb

    secret = SECRET_SAMPLES["anthropic_api_key"]().split(": ")[1]
    google, colab, userdata = (types.ModuleType(n) for n in ("google", "google.colab", "google.colab.userdata"))

    class SecretNotFoundError(Exception):
        pass

    def get(name):
        if name == "ANTHROPIC_API_KEY":
            return secret
        raise SecretNotFoundError(name)

    userdata.get = get
    colab.userdata = userdata
    google.colab = colab
    for name, mod in (("google", google), ("google.colab", colab), ("google.colab.userdata", userdata)):
        monkeypatch.setitem(sys.modules, name, mod)
    for n in cb.SECRET_NAMES:
        monkeypatch.delenv(n, raising=False)
    st = cb.bootstrap(install_missing=False)
    assert os.environ["ANTHROPIC_API_KEY"] == secret
    assert st["secrets"]["ANTHROPIC_API_KEY"] == "loaded"
    assert st["secrets"]["OPENAI_API_KEY"].startswith("absent")
    assert secret not in capsys.readouterr().out and secret not in json.dumps(st)


def test_notebook_is_valid_and_code_compiles():
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.read(REPO / "notebooks" / "pm_maker_council.ipynb", as_version=4)
    nbformat.validate(nb)
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    assert len(code) >= 8
    for src in code:  # shell escapes and magics become `pass` at their indentation; continuations dropped
        lines, cont = [], False
        for line in src.splitlines():
            if cont:
                cont = line.rstrip().endswith("\\")
                continue
            body = line.lstrip()
            if body.startswith(("!", "%")):
                lines.append(line[: len(line) - len(body)] + "pass")
                cont = line.rstrip().endswith("\\")
            else:
                lines.append(line)
        compile("\n".join(lines), "<cell>", "exec")
    text = "\n".join(code)
    for needle in ("colab_bootstrap", "-m council demo", "--gate prestate-freeze", "-m council seal",
                   "-m council manifest", "-m council stage0", "-m council run", "-m pytest -q tests/test_council.py",
                   "IN_COLAB", "drive.mount", "--branch {REPO_REF}", "no council/ package in"):
        assert needle in text, needle
