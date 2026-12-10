"""Stage 0: zero-token pre-flight gates. Nothing here calls a model provider.

Four gates run before any token is spent:

1. ``verify_seal``: closed-oven hold-out guard. It reads ``os.lstat`` metadata
   and directory listings only. It never opens, reads or hashes a sealed file,
   because hashing would itself open the oven. The seal records, per sealed
   entry, its type, permission bits, size, mtime_ns and (in strict mode) inode,
   device, link count, owner and ctime_ns. ctime cannot be set from user space,
   so a chmod, rewrite or rename after sealing is detectable. An advancing atime
   is reported as a possible peek (advisory: noatime/relatime mounts and root
   access limit what atime can prove).
2. ``scan_secrets``: regex secret/key blocker over every text file that could
   reach a provider. Findings are redacted and never echo the secret.
3. ``verify_manifest``: ``sha256sum``-compatible manifest verifier (optionally
   cross-checked with coreutils ``sha256sum --check --strict``). It refuses
   manifests that list sealed paths, escape the bundle root or omit files.
4. ``run_baseline_pytest``: the project's own test suite must be green first.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

PASS, FAIL, WARN, SKIP = "PASS", "FAIL", "WARN", "SKIP"


@dataclass
class GateResult:
    name: str
    status: str  # PASS | FAIL | WARN | SKIP
    summary: str
    details: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)
    elapsed_s: float = 0.0

    @property
    def blocking(self) -> bool:
        return self.status == FAIL


@dataclass
class Stage0Report:
    results: list[GateResult]
    tokens_spent: int = 0  # by construction: Stage 0 never calls a provider

    @property
    def passed(self) -> bool:
        return not any(r.blocking for r in self.results)

    def by_name(self, name: str) -> GateResult:
        return next(r for r in self.results if r.name == name)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "tokens_spent": self.tokens_spent, "results": [asdict(r) for r in self.results]}


# =========================================================================== 1. seal guard

SEAL_VERSION = 1
PORTABLE_FIELDS = ("type", "perm", "st_size", "st_mtime_ns")
STRICT_FIELDS = PORTABLE_FIELDS + ("st_ino", "st_dev", "st_nlink", "st_uid", "st_gid", "st_ctime_ns")
LOCK_FILE_MODE = 0o000  # closed oven: no read bit for anyone (root still bypasses DAC; ctime/atime catch that)
LOCK_DIR_MODE = 0o500   # listable by the owner so the guard can detect added/removed entries


def _kind(mode: int) -> str:
    if stat.S_ISLNK(mode):
        return "symlink"
    if stat.S_ISDIR(mode):
        return "dir"
    if stat.S_ISREG(mode):
        return "file"
    return "other"


def _meta(path: Path) -> dict:
    st = os.lstat(path)  # metadata only; never follows symlinks, never opens the file
    return {
        "type": _kind(st.st_mode),
        "perm": stat.S_IMODE(st.st_mode),
        "st_size": st.st_size,
        "st_mtime_ns": st.st_mtime_ns,
        "st_ino": st.st_ino,
        "st_dev": st.st_dev,
        "st_nlink": st.st_nlink,
        "st_uid": st.st_uid,
        "st_gid": st.st_gid,
        "st_ctime_ns": st.st_ctime_ns,
        "st_atime_ns": st.st_atime_ns,
    }


def _walk_sealed(root: Path, rel_paths: Iterable[str]) -> list[str]:
    """Relative paths of every sealed entry. Uses lstat + scandir (directory metadata), never file contents."""
    out: list[str] = []
    for rel in rel_paths:
        top = root / rel
        st = os.lstat(top)
        out.append(Path(rel).as_posix())
        if stat.S_ISDIR(st.st_mode):
            stack = [top]
            while stack:
                d = stack.pop()
                with os.scandir(d) as it:
                    for entry in sorted(it, key=lambda e: e.name):
                        p = Path(entry.path)
                        out.append(p.relative_to(root).as_posix())
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(p)
    return sorted(set(out))


def _safe_rel(rel: str) -> str:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or rel in ("", "."):
        raise ValueError(f"sealed path must be a relative path inside the root: {rel!r}")
    return p.as_posix()


def create_seal(root: Path, rel_paths: Iterable[str], seal_file: Path, *, lock: bool = True,
                note: str = "") -> dict:
    """Seal hold-out entries ("close the oven"): lock permissions, then record lstat metadata."""
    root = Path(root).resolve()
    rels = [_safe_rel(r) for r in rel_paths]
    entries = _walk_sealed(root, rels)
    if lock:
        for rel in sorted(entries, key=lambda r: r.count("/"), reverse=True):  # children first
            p = root / rel
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                continue
            os.chmod(p, LOCK_DIR_MODE if stat.S_ISDIR(st.st_mode) else LOCK_FILE_MODE)
    record = {
        "version": SEAL_VERSION,
        "sealed_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "note": note,
        "roots": rels,
        "locked": lock,
        "entries": {rel: _meta(root / rel) for rel in entries},
    }
    Path(seal_file).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return record


def sealed_paths_from(seal_file: Path, root: Path) -> list[Path]:
    """Absolute paths of the sealed roots (for exclusion lists). Reads only the seal record."""
    rec = json.loads(Path(seal_file).read_text(encoding="utf-8"))
    return [(Path(root) / r).resolve() for r in rec.get("roots", [])]


def verify_seal(seal_file: Path | None, root: Path, *, profile: str = "strict", mtime_tolerance_ns: int = 0,
                fail_on_atime: bool = False) -> GateResult:
    """Check the closed oven using os.lstat metadata only (never opens a sealed file)."""
    t0 = time.monotonic()
    name = "holdout_seal"
    if seal_file is None or not Path(seal_file).exists():
        return GateResult(name, FAIL, "no hold-out seal record: the closed oven is not established",
                          elapsed_s=time.monotonic() - t0)
    try:
        rec = json.loads(Path(seal_file).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return GateResult(name, FAIL, f"unreadable seal record: {exc}", elapsed_s=time.monotonic() - t0)
    if rec.get("version") != SEAL_VERSION or not isinstance(rec.get("entries"), dict):
        return GateResult(name, FAIL, "seal record has an unknown format", elapsed_s=time.monotonic() - t0)
    fields = STRICT_FIELDS if profile == "strict" else PORTABLE_FIELDS
    root = Path(root).resolve()
    sealed: dict[str, dict] = rec["entries"]
    problems: list[str] = []
    warnings: list[str] = []
    try:
        now_entries = set(_walk_sealed(root, rec.get("roots", [])))
    except FileNotFoundError as exc:
        return GateResult(name, FAIL, f"sealed root missing: {exc.filename}", elapsed_s=time.monotonic() - t0)
    for rel in sorted(now_entries - set(sealed)):
        problems.append(f"{rel}: entry added to the sealed hold-out after sealing")
    for rel in sorted(set(sealed) - now_entries):
        problems.append(f"{rel}: sealed entry missing")
    for rel in sorted(set(sealed) & now_entries):
        was, now = sealed[rel], _meta(root / rel)
        for f in fields:
            if f == "st_mtime_ns" and abs(now[f] - was[f]) <= mtime_tolerance_ns:
                continue
            if now[f] != was[f]:
                shown = (oct(was[f]), oct(now[f])) if f == "perm" else (was[f], now[f])
                problems.append(f"{rel}: {f} changed {shown[0]} -> {shown[1]}")
        if now["type"] == "file" and now["st_atime_ns"] > was["st_atime_ns"]:
            msg = f"{rel}: atime advanced since sealing (possible read of the hold-out)"
            (problems if fail_on_atime else warnings).append(msg)
    data = {"entries": len(sealed), "profile": profile, "sealed_at": rec.get("sealed_at"), "locked": rec.get("locked")}
    elapsed = time.monotonic() - t0
    if problems:
        return GateResult(name, FAIL, f"closed oven breached: {len(problems)} change(s)", problems + warnings, data, elapsed)
    if warnings:
        return GateResult(name, WARN, f"seal intact ({len(sealed)} entries) with advisory warnings", warnings, data, elapsed)
    return GateResult(name, PASS, f"seal intact: {len(sealed)} sealed entries unchanged ({profile} profile)",
                      [], data, elapsed)


def is_under(path: Path, roots: Iterable[Path]) -> bool:
    p = Path(path).resolve()
    for r in roots:
        r = Path(r).resolve()
        if p == r or r in p.parents:
            return True
    return False


# =========================================================================== 2. secret blocker


@dataclass(frozen=True)
class SecretPattern:
    name: str
    regex: re.Pattern
    group: int = 0          # capture group holding the secret value
    min_entropy: float = 0.0  # Shannon bits/char; 0 disables the check


def _p(name: str, rx: str, group: int = 0, min_entropy: float = 0.0, flags: int = 0) -> SecretPattern:
    return SecretPattern(name, re.compile(rx, flags), group, min_entropy)


SECRET_PATTERNS: tuple[SecretPattern, ...] = (
    _p("anthropic_api_key", r"\bsk-ant-[a-z]{2,8}\d{0,3}-[A-Za-z0-9_\-]{32,}"),
    _p("openai_api_key", r"\bsk-(?:proj|svcacct|admin)-[A-Za-z0-9_\-]{32,}"),
    _p("openai_legacy_key", r"\bsk-[A-Za-z0-9]{20}T3BlbkFJ[A-Za-z0-9]{20}\b"),
    _p("google_api_key", r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    _p("google_oauth_token", r"\bya29\.[0-9A-Za-z_\-]{20,}"),
    _p("aws_access_key_id", r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b"),
    _p("aws_secret_access_key",
       r"(?i)\baws_?(?:secret_?access_?key|secret_?key)\b[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9/+=]{40})\b", 1, 3.5),
    _p("github_token", r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b"),
    _p("github_fine_grained_pat", r"\bgithub_pat_[A-Za-z0-9_]{60,}\b"),
    _p("slack_token", r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
    _p("huggingface_token", r"\bhf_[A-Za-z0-9]{30,}\b"),
    _p("private_key_block", r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"),
    _p("jwt", r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),
    _p("bearer_header", r"(?i)\bauthorization\s*:\s*bearer\s+([A-Za-z0-9._~+/\-]{20,}=*)", 1, 3.0),
    _p("url_credentials", r"\b[a-z][a-z0-9+.\-]*://[^/\s:@'\"]+:([^/\s:@'\"]{6,})@[^\s'\"]+", 1, 2.5),
    # Prediction-market venues: wallet keys (Polymarket/EVM) and exchange API credentials (Kalshi, CLOB).
    _p("evm_private_key",
       r"(?i)\b(?:private[_\- ]?key|priv[_\-]?key|pk|signer[_\-]?key|wallet[_\-]?key|eth[_\-]?key)\b[\"']?\s*[:=]\s*"
       r"[\"']?((?:0x)?[0-9a-fA-F]{64})\b", 1),
    _p("mnemonic_phrase",
       r"(?i)\b(?:mnemonic|seed[_ ]?phrase|recovery[_ ]?phrase)\b[\"']?\s*[:=]\s*[\"']?((?:[a-z]{3,8}\s+){11,23}[a-z]{3,8})", 1),
    _p("kalshi_api_key_id",
       r"(?i)\bkalshi[_\-]?(?:api[_\-]?)?key[_\-]?id\b[\"']?\s*[:=]\s*[\"']?"
       r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", 1),
    _p("clob_api_secret",
       r"(?i)\b(?:poly(?:market)?|clob)[_\-]?(?:api[_\-]?)?(?:secret|passphrase)\b[\"']?\s*[:=]\s*[\"']([^\"'\s]{16,})[\"']",
       1, 3.0),
    _p("generic_secret_assignment",
       r"(?i)\b(?:api[_\-]?key|apikey|secret[_\-]?key|client[_\-]?secret|access[_\-]?token|auth[_\-]?token|"
       r"password|passwd)\b[\"']?\s*[:=]\s*[\"']([^\"'\s]{12,})[\"']", 1, 3.0),
)

SECRET_FILENAMES = re.compile(
    r"(?i)(^|/)(\.env(\..+)?|\.netrc|\.pgpass|id_(rsa|dsa|ecdsa|ed25519)|credentials(\.json)?|"
    r"[^/]*\.(pem|key|p12|pfx|keystore|jks))$"
)
_PLACEHOLDER = re.compile(
    r"(?i)(x{6,}|\*{4,}|<[^>]*>|\$\{[^}]*\}|\{\{[^}]*\}\}|your[_\-]?|example|placeholder|changeme|dummy|"
    r"redacted|insert|replace[_\-]?me|fake|sample|test[_\-]?key|\.\.\.|0{16,})"
)
_ALLOWLISTED_VALUES = frozenset({"AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"})


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def redact(value: str) -> str:
    v = value.strip()
    return f"{v[:4]}...<{len(v)} chars redacted>" if len(v) > 8 else "<redacted>"


@dataclass(frozen=True)
class SecretFinding:
    path: str
    line: int
    pattern: str
    preview: str  # redacted

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.pattern} ({self.preview})"


def scan_text(text: str, path: str = "<text>") -> list[SecretFinding]:
    findings: list[SecretFinding] = []
    for pat in SECRET_PATTERNS:
        for m in pat.regex.finditer(text):
            value = m.group(pat.group) if pat.group else m.group(0)
            if value in _ALLOWLISTED_VALUES or _PLACEHOLDER.search(value):
                continue
            if pat.min_entropy and shannon_entropy(value) < pat.min_entropy:
                continue
            line = text.count("\n", 0, m.start()) + 1
            findings.append(SecretFinding(path, line, pat.name, redact(value)))
    return findings


def _is_probably_text(chunk: bytes) -> bool:
    return b"\x00" not in chunk


def scan_secrets(root: Path, *, exclude: Iterable[Path] = (), max_bytes: int = 50_000_000,
                 extra_texts: dict[str, str] | None = None) -> GateResult:
    """Scan every text file under ``root`` (sealed paths excluded, never opened) plus ``extra_texts``."""
    t0 = time.monotonic()
    root = Path(root).resolve()
    excluded = [Path(p).resolve() for p in exclude]
    findings: list[SecretFinding] = []
    scanned = skipped_binary = 0
    oversize: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        d = Path(dirpath)
        if is_under(d, excluded):
            dirnames[:] = []
            continue
        dirnames[:] = sorted(n for n in dirnames if not is_under(d / n, excluded) and n not in (".git", "__pycache__"))
        for fn in sorted(filenames):
            p = d / fn
            if is_under(p, excluded):
                continue
            rel = p.relative_to(root).as_posix()
            if SECRET_FILENAMES.search(rel):
                findings.append(SecretFinding(rel, 0, "credential_filename", "file name indicates key material"))
                continue
            st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode):
                continue
            if st.st_size > max_bytes:
                oversize.append(rel)
                continue
            with open(p, "rb") as fh:
                raw = fh.read()
            if not _is_probably_text(raw[:8192]):
                skipped_binary += 1
                continue
            scanned += 1
            findings.extend(scan_text(raw.decode("utf-8", errors="replace"), rel))
    for label, text in (extra_texts or {}).items():
        scanned += 1
        findings.extend(scan_text(text, label))
    details = [str(f) for f in findings] + [f"{r}: too large to scan ({max_bytes} byte limit); excluded" for r in oversize]
    data = {"files_scanned": scanned, "binary_skipped": skipped_binary, "findings": len(findings),
            "patterns": len(SECRET_PATTERNS)}
    elapsed = time.monotonic() - t0
    if findings or oversize:
        return GateResult("secret_scan", FAIL, f"{len(findings)} potential secret(s) found; nothing may leave this machine",
                          details, data, elapsed)
    return GateResult("secret_scan", PASS, f"no secrets in {scanned} text file(s) ({len(SECRET_PATTERNS)} patterns)",
                      [], data, elapsed)


def assert_no_secrets(text: str, label: str) -> None:
    """Last-line defense right before bytes leave for a provider."""
    hits = scan_text(text, label)
    if hits:
        raise PermissionError("refusing to send: " + "; ".join(map(str, hits)))


# =========================================================================== 3. manifest verifier

MANIFEST_NAME = "MANIFEST.sha256"
_MANIFEST_LINE = re.compile(r"^([0-9a-fA-F]{64}) ([ *])(.+)$")


@dataclass(frozen=True)
class ManifestEntry:
    digest: str
    path: str
    binary: bool


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def parse_manifest(text: str) -> list[ManifestEntry]:
    entries: list[ManifestEntry] = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        if line.startswith("\\"):
            raise ValueError(f"line {n}: escaped file names are not supported")
        m = _MANIFEST_LINE.match(line)
        if not m:
            raise ValueError(f"line {n}: not in sha256sum format ('<64 hex>  <path>')")
        entries.append(ManifestEntry(m.group(1).lower(), m.group(3), m.group(2) == "*"))
    return entries


def _bundle_files(root: Path, excluded: list[Path], skip: set[str]) -> list[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        d = Path(dirpath)
        dirnames[:] = sorted(n for n in dirnames if not is_under(d / n, excluded) and n not in ("__pycache__",))
        for fn in sorted(filenames):
            p = d / fn
            rel = p.relative_to(root).as_posix()
            if rel in skip or is_under(p, excluded):
                continue
            out.append(rel)
    return out


def write_manifest(root: Path, *, exclude: Iterable[Path] = (), manifest_name: str = MANIFEST_NAME) -> Path:
    root = Path(root).resolve()
    excluded = [Path(p).resolve() for p in exclude]
    lines = [f"{sha256_file(root / rel)}  {rel}" for rel in _bundle_files(root, excluded, {manifest_name})]
    path = root / manifest_name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def bundle_digest(manifest_path: Path) -> str:
    """The bundle's identity: sha256 of the manifest bytes (it commits to every file's digest)."""
    return sha256_file(Path(manifest_path))


def verify_manifest(root: Path, manifest_path: Path | None = None, *, sealed: Iterable[Path] = (),
                    strict_unlisted: bool = True, use_coreutils: bool = False,
                    ignore_unlisted: Iterable[str] = ()) -> GateResult:
    t0 = time.monotonic()
    root = Path(root).resolve()
    manifest_path = Path(manifest_path) if manifest_path else root / MANIFEST_NAME
    sealed_abs = [Path(p).resolve() for p in sealed]
    name = "sha256_manifest"
    if not manifest_path.exists():
        return GateResult(name, FAIL, f"manifest not found: {manifest_path.name}", elapsed_s=time.monotonic() - t0)
    try:
        entries = parse_manifest(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        return GateResult(name, FAIL, f"malformed manifest: {exc}", elapsed_s=time.monotonic() - t0)
    problems: list[str] = []
    seen: set[str] = set()
    ok = 0
    for e in entries:
        p = Path(e.path)
        if p.is_absolute() or ".." in p.parts or "\x00" in e.path:
            problems.append(f"{e.path}: path escapes the bundle root")
            continue
        if e.path in seen:
            problems.append(f"{e.path}: listed twice")
            continue
        seen.add(e.path)
        full = root / e.path
        if is_under(full, sealed_abs):
            problems.append(f"{e.path}: manifest lists a SEALED hold-out path; hashing it would open the closed oven")
            continue
        if full.is_symlink() or not is_under(full.resolve(), [root]):
            problems.append(f"{e.path}: symlink or path resolving outside the bundle")
            continue
        if not full.is_file():
            problems.append(f"{e.path}: listed but missing")
            continue
        if sha256_file(full) != e.digest:
            problems.append(f"{e.path}: sha256 mismatch")
            continue
        ok += 1
    unlisted: list[str] = []
    if strict_unlisted:
        skip = {manifest_path.relative_to(root).as_posix() if is_under(manifest_path, [root]) else ""} | set(ignore_unlisted)
        unlisted = [r for r in _bundle_files(root, sealed_abs, skip) if r not in seen]
        problems += [f"{r}: present in the bundle but not in the manifest" for r in unlisted]
    coreutils = None
    if use_coreutils and shutil.which("sha256sum") and not problems:
        proc = subprocess.run(["sha256sum", "--check", "--strict", "--quiet", str(manifest_path)],
                              cwd=root, capture_output=True, text=True, timeout=600)
        coreutils = proc.returncode == 0
        if not coreutils:
            problems.append(f"coreutils sha256sum --check disagrees: {proc.stdout.strip() or proc.stderr.strip()}")
    digest = bundle_digest(manifest_path)
    data = {"files_verified": ok, "listed": len(entries), "bundle_sha256": digest, "coreutils_check": coreutils}
    elapsed = time.monotonic() - t0
    if problems:
        return GateResult(name, FAIL, f"manifest verification failed ({len(problems)} problem(s))", problems, data, elapsed)
    return GateResult(name, PASS, f"{ok}/{len(entries)} files match; bundle sha256 {digest[:16]}...", [], data, elapsed)


# =========================================================================== 4. baseline pytest

_PYTEST_SUMMARY = re.compile(r"(\d+ (?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?|deselected)"
                             r"(?:, \d+ \w+)*) in [\d.]+s")


def run_baseline_pytest(project_dir: Path | None, *, args: tuple[str, ...] = ("-q", "-p", "no:cacheprovider"),
                        timeout_s: float = 900.0, allow_no_tests: bool = False,
                        python: str | None = None) -> GateResult:
    t0 = time.monotonic()
    name = "baseline_pytest"
    if project_dir is None:
        return GateResult(name, FAIL, "no project directory given: the baseline test suite must be run first")
    project_dir = Path(project_dir).resolve()
    if not project_dir.is_dir():
        return GateResult(name, FAIL, f"project directory not found: {project_dir.name}")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "COUNCIL_"))}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "NO_COLOR": "1"})
    cmd = [python or sys.executable, "-m", "pytest", *args]
    try:
        proc = subprocess.run(cmd, cwd=project_dir, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return GateResult(name, FAIL, f"baseline pytest timed out after {timeout_s:.0f}s",
                          elapsed_s=time.monotonic() - t0)
    out = (proc.stdout or "") + (proc.stderr or "")
    matches = list(_PYTEST_SUMMARY.finditer(out))
    m = matches[-1] if matches else None
    summary = m.group(1) if m else (out.strip().splitlines()[-1] if out.strip() else "no output")
    data = {"returncode": proc.returncode, "summary": summary, "command": " ".join(cmd[1:])}
    tail = out.strip().splitlines()[-15:]
    elapsed = time.monotonic() - t0
    if proc.returncode == 0:
        return GateResult(name, PASS, f"baseline suite green: {summary}", [], data, elapsed)
    if proc.returncode == 5 and allow_no_tests:
        return GateResult(name, WARN, "baseline suite collected no tests", tail, data, elapsed)
    return GateResult(name, FAIL, f"baseline suite not green (exit {proc.returncode}): {summary}", tail, data, elapsed)


# =========================================================================== orchestration


def run_stage0(*, bundle_dir: Path, seal_file: Path | None, manifest: Path | None, project_dir: Path | None,
               seal_profile: str = "strict", use_coreutils: bool = False, fail_fast: bool = False,
               pytest_timeout_s: float = 900.0) -> Stage0Report:
    bundle_dir = Path(bundle_dir).resolve()
    sealed: list[Path] = []
    if seal_file is not None and Path(seal_file).exists():
        try:
            sealed = sealed_paths_from(seal_file, bundle_dir)
        except (OSError, json.JSONDecodeError):
            sealed = []
    results: list[GateResult] = []
    checks = (
        lambda: verify_seal(seal_file, bundle_dir, profile=seal_profile),
        lambda: scan_secrets(bundle_dir, exclude=sealed),
        lambda: verify_manifest(bundle_dir, manifest, sealed=sealed, use_coreutils=use_coreutils),
        lambda: run_baseline_pytest(project_dir, timeout_s=pytest_timeout_s),
    )
    for check in checks:
        results.append(check())
        if fail_fast and results[-1].blocking:
            break
    return Stage0Report(results)
