"""Stage 0: deterministic, zero-token pre-flight (COUNCIL_SPEC.md section 2).

Runs before any model is called and hard-aborts with ``sys.exit(1)`` on any
violation (:func:`enforce`). The checks, in order:

1. **Closed-oven hold-out guard.** The sealed 30-day hold-out is given as a
   list of paths/globs. The guard expands them and records ONLY ``os.stat``
   metadata (mtime, byte size; device/inode to catch hard links). It never
   opens a sealed file. It fails the run when a staged artifact *is* a sealed
   file (by path, symlink target or inode), when any target file, diff, spec,
   sample (table rows and view definitions) or rendered prompt references a
   sealed path, and when a ``holdout_seal`` stat record no longer matches.
   While the council runs, :meth:`HoldoutGuard.armed` installs a PEP 578 audit
   hook that raises ``PermissionError`` on any attempt in this process to open,
   copy, truncate, rename, chmod or re-time a sealed file; the baseline pytest
   run gets the same hook, and the DuckDB sandbox denies the same paths.
2. **Secret & privilege scanner.** Regex scan of every staged file and every
   prompt payload for private keys (``BEGIN ... PRIVATE KEY``), ``.pem`` /
   ``.key`` / ``.env`` filenames, bearer tokens (``sk-ant-``, ``sk-proj-`` and
   other vendor formats) and exchange account identifiers (Kalshi key ids,
   account/member ids, Polymarket wallet addresses and CLOB credentials).
   Staged files *named* like credentials are refused outright.
3. **Artifact integrity.** SHA-256 of every inspected PRESTATED spec, scorer
   script, input sample and other staged artifact, written in ``sha256sum``
   format, plus ``git rev-parse HEAD`` and which staged files differ from it,
   are not in it, or lie outside the repository; an expected manifest, when
   given, is verified like ``sha256sum -c``.
4. **Payload policy.** No raw tapes (``.parquet``, ``.jsonl.gz`` ...), and no
   more than 100 raw data records in any code file, judged by content (a diff
   per file and per side; STATE.md, GRAVEYARD.md and PRESTATED specs keep their
   tables); STATE.md <= 40,000 bytes, any other text file <= 250,000, all of
   them <= 1,000,000, one rendered prompt <= 1,250,000; samples are DuckDB
   files with <= 100 rows in all their tables and views together, in every
   schema, and no view or macro reads an external file.
5. **Baseline pytest** of the project, under the hold-out audit hook.
"""

from __future__ import annotations

import bisect
import csv
import glob
import hashlib
import json
import math
import os
import re
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from . import envguard
from .bundle import SAMPLE_MAX_ROWS, Bundle, Payload, StagedPath, load_payload, sha256_file
from .jail import describe_child
from .proc import confined, run_group
from .schemas import HOLDOUT_DAYS

PASS, FAIL, WARN, SKIP = "PASS", "FAIL", "WARN", "SKIP"

STATE_MD_MAX_BYTES = 40_000
TEXT_FILE_MAX_BYTES = 250_000
PAYLOAD_MAX_BYTES = 1_000_000          # every text that may reach a prompt, sample renderings included
PROMPT_MAX_BYTES = 1_250_000           # one rendered prompt: the payload plus the rubric, context and manifest
SAMPLE_MAX_TABLES = 64
CSV_MAX_DATA_ROWS = SAMPLE_MAX_ROWS
SAMPLE_MAX_BYTES = 64 * 1024 * 1024
RAW_TAPE_SUFFIXES = (
    ".parquet", ".pq", ".jsonl", ".ndjson", ".gz", ".zst", ".zstd", ".bz2", ".xz", ".lz4", ".arrow", ".feather",
    ".ipc", ".orc", ".avro", ".tar", ".tgz", ".zip", ".7z", ".npy", ".npz", ".pkl", ".pickle", ".h5", ".hdf5",
)
SAMPLE_SUFFIXES = (".duckdb", ".db", ".ddb")
SEAL_VERSION = 2


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str
    findings: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)
    elapsed_s: float = 0.0

    @property
    def blocking(self) -> bool:
        return self.status == FAIL

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Stage0Report:
    gate: str
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(c.blocking for c in self.checks)

    @property
    def violations(self) -> list[CheckResult]:
        return [c for c in self.checks if c.blocking]

    def add(self, check: CheckResult) -> CheckResult:
        self.checks.append(check)
        return check

    def by_name(self, name: str) -> CheckResult:
        for c in self.checks:
            if c.name == name:
                return c
        raise KeyError(name)

    def to_dict(self) -> dict:
        return {"gate": self.gate, "passed": self.passed, "checks": [c.to_dict() for c in self.checks]}

    def lines(self, max_findings: int = 8) -> list[str]:
        out = []
        for c in self.checks:
            out.append(f"  [{c.status}] {c.name:<20} {c.detail}")
            for f in c.findings[:max_findings]:
                out.append(f"         - {f}")
            if len(c.findings) > max_findings:
                out.append(f"         - ... {len(c.findings) - max_findings} more")
        return out


# =========================================================================== 1. closed-oven hold-out guard


@dataclass(frozen=True)
class SealedFile:
    path: str        # absolute (as matched)
    real: str        # symlinks resolved
    rel: str         # relative to the project root when inside it
    mtime_ns: int
    size: int
    dev: int
    ino: int


_MAGIC = re.compile(r"[*?\[]")


def _glob_body(pattern: str) -> str:
    """Translate a recursive glob (``**`` aware, ``[...]`` classes) into an unanchored regex over posix paths."""
    i, out = 0, []
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = pattern.find("]", i + 1)
            if j == -1:
                out.append(re.escape(c))
                i += 1
            else:
                body = pattern[i + 1:j]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append(f"[{body}]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


def _glob_regex(pattern: str) -> re.Pattern:
    """Anchored regex for a sealed pattern over absolute posix paths. It also covers everything below a match: a
    pattern that names a directory seals its whole subtree, including files created after the guard expanded it."""
    return re.compile("^" + _glob_body(pattern) + "(?:/.*)?$")


_BRACES = re.compile(r"\{([^{}]*,[^{}]*)\}")


def expand_braces(text: str, limit: int = 64) -> list[str]:
    """Shell/DuckDB-style ``{a,b}`` alternatives, expanded (``data/{hold,x}out/*`` -> two globs); at most about
    ``limit`` results, the rest left unexpanded."""
    done: list[str] = []
    todo = [text]
    while todo:
        t = todo.pop()
        m = _BRACES.search(t)
        if m is None or len(done) + len(todo) >= limit:
            done.append(t)
            continue
        todo.extend(t[:m.start()] + alt + t[m.end():] for alt in m.group(1).split(","))
    return done


def _literal_root(pattern: str) -> str:
    parts = Path(pattern).parts
    root: list[str] = []
    for p in parts:
        if _MAGIC.search(p):
            break
        root.append(p)
    return str(Path(*root)) if root else pattern


class HoldoutGuard:
    """Closed-oven guard over the sealed hold-out. Uses ``os.stat`` only; never opens a sealed file."""

    def __init__(self, patterns: Iterable[str], base: Path | str):
        self.base = Path(base).absolute()
        self.patterns = [p for p in patterns if p and p.strip()]
        self.abs_patterns = [self._absolutize(p) for p in self.patterns]
        self.regexes = [_glob_regex(Path(p).as_posix()) for p in self.abs_patterns]
        self.roots = [_literal_root(p) for p in self.abs_patterns]
        self.files: dict[str, SealedFile] = {}
        self.unmatched: list[str] = []
        self.non_regular: list[str] = []
        self._expand()
        self._real = {f.real for f in self.files.values()} | set(self.files)
        self._inodes = {(f.dev, f.ino) for f in self.files.values()}
        self._needles = self._build_needles()

    # -- expansion (stat only) ----------------------------------------------------------------
    def _absolutize(self, pattern: str) -> str:
        p = os.path.expanduser(pattern.strip())
        return os.path.normpath(p if os.path.isabs(p) else os.path.join(self.base, p))

    def _rel(self, path: str) -> str:
        try:
            return Path(path).relative_to(self.base).as_posix()
        except ValueError:
            return Path(path).as_posix()

    def _add(self, path: str) -> None:
        st = os.stat(path)  # follows symlinks: the oven is the data, wherever the link points
        if not stat.S_ISREG(st.st_mode):
            self.non_regular.append(path)
            return
        ap = os.path.abspath(path)
        self.files[ap] = SealedFile(ap, os.path.realpath(ap), self._rel(ap), st.st_mtime_ns, st.st_size,
                                    st.st_dev, st.st_ino)

    def _expand(self) -> None:
        for pat in self.abs_patterns:
            matches = sorted(glob.glob(pat, recursive=True, include_hidden=True))
            if not matches:
                self.unmatched.append(pat)
            for m in matches:
                st = os.stat(m)
                if stat.S_ISDIR(st.st_mode):
                    seen: set[str] = set()
                    for root, dirs, names in os.walk(m, followlinks=True):   # a symlinked day is sealed too
                        real = os.path.realpath(root)
                        if real in seen:                                      # symlink cycle
                            dirs[:] = []
                            continue
                        seen.add(real)
                        dirs.sort()
                        for n in sorted(names):
                            self._add(os.path.join(root, n))
                else:
                    self._add(m)

    # -- membership -----------------------------------------------------------------------------
    def matches_pattern(self, path: str | Path) -> bool:
        p = Path(os.path.abspath(path)).as_posix()
        return any(rx.match(p) for rx in self.regexes)

    def is_sealed(self, path: str | Path) -> str | None:
        """Why ``path`` is (part of) the sealed hold-out, or None. Uses lstat/stat/realpath only."""
        ap = os.path.abspath(path)
        real = os.path.realpath(ap)
        if ap in self._real or real in self._real:
            return "is a sealed hold-out file" if ap in self.files else "resolves to a sealed hold-out file"
        if self.matches_pattern(ap) or self.matches_pattern(real):
            return "matches a sealed hold-out pattern"
        for f in self.files.values():
            if f.real.startswith(real.rstrip(os.sep) + os.sep):
                return "is a directory containing sealed hold-out files"
        try:
            st = os.stat(ap)
        except OSError:
            return None
        if (st.st_dev, st.st_ino) in self._inodes:
            return "is a hard link to a sealed hold-out file"
        return None

    def inside_oven(self, path: str | Path) -> str | None:
        """Why writing files at or under directory ``path`` would put them into the sealed hold-out, or None.

        A pattern's wildcard-free root (``data/holdout`` for ``data/holdout/**/*.parquet``) is the oven, unless that
        root is the project itself or one of its ancestors (``**/*.parquet``); then only pattern matches count."""
        ap = os.path.abspath(path)
        real = os.path.realpath(ap)
        base = str(self.base)
        for p in (ap, real):
            if p in self._real:
                return "is a sealed hold-out file"
            if self.matches_pattern(p) or self.matches_pattern(os.path.join(p, "READ.md")):
                return "matches a sealed hold-out pattern"
        for root in self.roots:
            r = root.rstrip(os.sep) or os.sep
            if base == r or base.startswith(r.rstrip(os.sep) + os.sep):
                continue
            if any(p == r or p.startswith(r + os.sep) for p in (ap, real)):
                return f"lies under the sealed hold-out directory {self._rel(r)}"
        return None

    # -- reference scanning ---------------------------------------------------------------------
    def _build_needles(self) -> dict:
        """Three kinds of needle: exact absolute strings, component runs that may appear anywhere in a path
        token (>= 2 components, e.g. ``holdout/2026-11-03/fills.parquet``), and heads that a project-relative
        path token must start with (e.g. ``holdout`` for a root-level sealed directory)."""
        exact: set[str] = set()
        runs: set[tuple[str, ...]] = set()
        heads: set[tuple[str, ...]] = set()
        joined: list[tuple[str, re.Pattern]] = []

        def comps_of(p: str) -> tuple[tuple[str, ...], bool]:
            rel = self._rel(p)
            inside = not Path(rel).is_absolute()
            return tuple(c for c in rel.split("/") if c not in ("", ".")), inside

        for f in self.files.values():
            exact.update({f.path, f.real})
            comps, inside = comps_of(f.path)
            if inside:
                heads.add(comps)
            for k in range(2, len(comps) + 1):
                runs.add(comps[-k:])
        for root in self.roots:
            root_abs = Path(root).as_posix()
            exact.add(root_abs)
            comps, inside = comps_of(root_abs)
            if not comps:
                continue
            if inside:
                heads.add(comps)
            use = comps if inside else comps[-2:]
            if len(use) >= 2:
                runs.add(use)
                sep = r"[\s\"'`),+]*[/\\,][\s\"'`(+]*"
                joined.append(("/".join(use), re.compile(r"(?<![\w.\-])" + sep.join(re.escape(c) for c in use)
                                                         + r"(?![\w\-])")))
        for p in self.patterns:
            if "/" in p:
                exact.add(p.strip())
        return {"exact": {e for e in exact if len(e) > 3}, "runs": runs, "heads": heads, "joined": joined,
                "max_run": max((len(r) for r in runs), default=0)}

    _TOKEN = re.compile(r"[A-Za-z0-9_.\-~/\\*?\[\]{}$:]+")
    _BRACE_TOKEN = re.compile(r"[A-Za-z0-9_.\-~/\\*?\[\]{}$:,]*\{[^{}\s]*,[^{}\s]*\}[A-Za-z0-9_.\-~/\\*?\[\]{}$:,]*")
    _GLOB_WILD = re.compile(r"\[[^\]/]*\]|[*?]")
    _GLOB_LITERAL = re.compile(r"[A-Za-z0-9_\-]{2,}")

    def glob_target(self, token: str) -> str | None:
        """The sealed file a glob token (``data/hold*/*/fills.parquet``, ``data/**/2026-1[12]-*/*``) can expand to.

        A relative glob may run from any working directory, so it is matched against every tail of a sealed path;
        it also counts when it expands to a directory above sealed files (a recursive read). A glob with no literal
        text (``/*``, ``*/*``) names nothing in particular and is ignored."""
        t = token.replace("\\", "/").rstrip("/")
        if "/" not in t or not _MAGIC.search(t) or not self._GLOB_LITERAL.search(self._GLOB_WILD.sub("", t)):
            return None
        t = re.sub(r"^\$\{?\w+\}?/", "", t)                 # $DATA/...: the variable's value is unknown
        if t.startswith("~"):
            t = os.path.expanduser(t)
        absolute = t.startswith("/")
        t = re.sub(r"^(?:\.\.?/)+", "", t)
        try:
            rx = re.compile(("^" if absolute else "(?:^|/)") + _glob_body(t) + "(?:/.*)?$")
        except re.error:
            return None
        for f in self.files.values():
            if any(rx.search(c) for c in ((f.path, f.real) if absolute else (f.rel, f.path, f.real))):
                return f.rel
        return None

    def scan_text(self, text: str, label: str) -> list[str]:
        """References to sealed paths inside ``text`` (a staged file, a sample rendering or a prompt): sealed paths
        and their tails, the oven directory split across string literals (``"data/" + "hold" + "out"`` is read
        joined as well), and globs (``{a,b}`` alternatives expanded) that can expand to a sealed file. A path
        computed at run time is not text: the baseline suite's runtime layers and the reviewers are left for it."""
        if not self.patterns:
            return []
        hits = self._scan_refs(text)
        joined, at, shift = _join_literals(text)
        if at:
            for key, (pos, message) in self._scan_refs(joined).items():
                if key not in hits:
                    k = bisect.bisect_right(at, pos)
                    hits[key] = (pos + (shift[k - 1] if k else 0), message + " (split across string literals)")
        lines = {key: (text.count("\n", 0, pos) + 1, msg) for key, (pos, msg) in hits.items()}
        return [f"{label}:{line}: {msg}" for line, msg in sorted(lines.values())]

    def _scan_refs(self, text: str) -> dict[str, tuple[int, str]]:
        hits: dict[str, tuple[int, str]] = {}

        def hit(key: str, pos: int, message: str | None = None) -> None:
            hits.setdefault(key, (pos, message or f"references sealed hold-out path {key!r}"))

        n = self._needles
        for needle in n["exact"]:
            i = text.find(needle)
            if i >= 0:
                hit(needle, i)
        runs, heads, max_run = n["runs"], n["heads"], n["max_run"]
        tokens = [(m.group(0), m.start()) for m in self._TOKEN.finditer(text)]
        tokens += [(alt, m.start()) for m in self._BRACE_TOKEN.finditer(text) for alt in expand_braces(m.group(0))]
        globs: dict[str, str | None] = {}
        for raw, pos in tokens:
            tok = raw.replace("\\", "/")
            if "/" not in tok and not heads:
                continue
            comps = tuple(c for c in tok.split("/") if c not in ("", "."))
            for k in range(1, len(comps) + 1):
                if comps[:k] in heads and not tok.startswith(("/", "~", "..")):
                    hit("/".join(comps[:k]), pos)
            for i in range(len(comps)):
                for j in range(i + 2, min(len(comps), i + max_run) + 1):
                    if comps[i:j] in runs:
                        hit("/".join(comps[i:j]), pos)
            if _MAGIC.search(tok):
                if tok not in globs:
                    globs[tok] = self.glob_target(tok)
                if globs[tok]:
                    hit(f"glob:{tok}", pos, f"glob {tok!r} can expand to sealed hold-out file {globs[tok]!r}")
        for name, rx in n["joined"]:
            mm = rx.search(text)
            if mm:
                hit(name, mm.start())
        return hits

    # -- stat record ----------------------------------------------------------------------------
    def stat_record(self) -> dict:
        return {
            "version": SEAL_VERSION,
            "patterns": self.patterns,
            "base": str(self.base),
            "files": {f.rel: {"mtime_ns": f.mtime_ns, "size": f.size} for f in self.files.values()},
        }

    def summary(self) -> dict:
        return {"patterns": self.patterns, "files": len(self.files),
                "bytes": sum(f.size for f in self.files.values()),
                "newest_mtime_ns": max((f.mtime_ns for f in self.files.values()), default=None)}

    # -- runtime enforcement --------------------------------------------------------------------
    @contextmanager
    def armed(self) -> Iterator["HoldoutGuard"]:
        """Block, in this process, every audited attempt to open or modify a sealed file."""
        _install_audit_hook()
        with _ARM_LOCK:
            _ARMED.append(self)
        try:
            yield self
        finally:
            with _ARM_LOCK:
                _ARMED.remove(self)

    def blocks(self, path: object) -> bool:
        if not isinstance(path, (str, bytes, os.PathLike)):
            return False
        try:
            p = os.fsdecode(path)
            ap = os.path.abspath(p)
            if ap in self._real or self.matches_pattern(ap):
                return True
            real = os.path.realpath(ap)
            if real in self._real or self.matches_pattern(real):
                return True
            try:
                st = os.stat(ap)            # a hard link has its own path but the sealed file's inode
            except OSError:                 # no such file (yet): creating new files stays allowed
                return False
            return (st.st_dev, st.st_ino) in self._inodes
        except Exception:  # an undecidable path is treated as sealed: the closed oven fails closed
            return True


_ARMED: list[HoldoutGuard] = []
_ARM_LOCK = threading.Lock()
_HOOK_INSTALLED = False
_GUARDED_EVENTS = frozenset({
    "open", "shutil.copyfile", "shutil.copytree", "shutil.rmtree", "os.truncate", "os.remove", "os.rename",
    "os.chmod", "os.chown", "os.utime", "os.link", "os.symlink", "os.rmdir",
})


def _audit(event: str, args: tuple) -> None:
    if not _ARMED or event not in _GUARDED_EVENTS:
        return
    for a in args[:2]:
        for g in list(_ARMED):
            if g.blocks(a):
                raise PermissionError(f"closed oven: {event} on a sealed hold-out file is not permitted "
                                      f"({os.fsdecode(a)})")


def _install_audit_hook() -> None:
    global _HOOK_INSTALLED
    with _ARM_LOCK:
        if not _HOOK_INSTALLED:
            sys.addaudithook(_audit)
            _HOOK_INSTALLED = True


def create_seal(guard: HoldoutGuard, out: Path, *, force: bool = False) -> Path:
    """Write the stat-only seal record (mtime, size per sealed file).

    An existing record is never replaced unless ``force``: re-sealing re-baselines the closed-oven guard, which
    would silently absorb any touch of the hold-out since the original seal."""
    if not guard.files:
        raise ValueError("the hold-out patterns match no files; nothing to seal")
    out = Path(out)
    why = guard.is_sealed(out) or guard.inside_oven(out.parent)
    if why:
        raise ValueError(f"refusing to write the seal record into the sealed hold-out: {out} {why}")
    if out.exists() and not force:
        raise ValueError(f"{out} already exists; re-sealing would re-baseline the closed-oven guard and hide any "
                         f"change since the original seal (use --force only if the hold-out was deliberately "
                         f"regenerated, before anyone looked at it)")
    record = guard.stat_record()
    record["sealed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return out


def verify_seal(guard: HoldoutGuard, seal_file: Path, *, mtime_tolerance_ns: int = 0) -> list[str]:
    """Differences between the hold-out now and its seal record (empty list = untouched).

    The record must live outside the oven (:func:`create_seal` refuses to write it there); one that is, or lies
    in, the sealed hold-out is never opened. The record is read under the armed guard."""
    seal_file = Path(seal_file)
    why = guard.is_sealed(seal_file) or guard.inside_oven(seal_file.parent)
    if why:
        return [f"seal record {seal_file} is not opened ({why}); keep it outside the sealed hold-out"]
    try:
        with guard.armed():
            record = json.loads(seal_file.read_text(encoding="utf-8"))
        then = record["files"]
        if not isinstance(then, dict):
            raise TypeError("files is not a mapping")
    except OSError as exc:
        return [f"seal record unreadable: {exc.strerror or type(exc).__name__}"]
    except (ValueError, KeyError, TypeError) as exc:     # the message could echo record bytes: name the type only
        return [f"seal record unreadable: not a council seal record ({type(exc).__name__})"]
    now = {f.rel: f for f in guard.files.values()}
    problems = [f"sealed file removed: {r}" for r in sorted(set(then) - set(now))]
    problems += [f"file added to the sealed hold-out: {r}" for r in sorted(set(now) - set(then))]
    for r in sorted(set(then) & set(now)):
        f, t = now[r], then[r]
        if f.size != t.get("size"):
            problems.append(f"{r}: size changed {t.get('size')} -> {f.size}")
        if abs(f.mtime_ns - int(t.get("mtime_ns", -1))) > mtime_tolerance_ns:
            problems.append(f"{r}: mtime changed (the oven was opened or the data regenerated)")
    if sorted(record.get("patterns", [])) != sorted(guard.patterns):
        problems.append("hold-out patterns differ from the sealed record")
    return problems


def check_holdout(guard: HoldoutGuard, *, gate: str, seal_file: Path | None,
                  mtime_tolerance_ns: int = 0) -> list[CheckResult]:
    t0 = time.monotonic()
    out: list[CheckResult] = []
    if not guard.patterns:
        status = WARN if gate == "routine" else FAIL
        out.append(CheckResult("holdout_guard", status,
                               "no sealed hold-out declared (the closed-oven guard is inactive)"
                               + ("" if status == WARN else f"; gate {gate} requires one")))
        return out
    findings = [f"pattern matched no files: {p}" for p in guard.unmatched]
    findings += [f"not a regular file: {p}" for p in guard.non_regular]
    status = FAIL if findings else PASS
    detail = (f"{len(guard.files)} sealed files stat-recorded (mtime, size) from {len(guard.patterns)} "
              f"pattern(s); never opened")
    out.append(CheckResult("holdout_guard", status, detail, findings, guard.summary(), time.monotonic() - t0))
    if seal_file is not None:
        problems = verify_seal(guard, seal_file, mtime_tolerance_ns=mtime_tolerance_ns)
        out.append(CheckResult("holdout_seal", FAIL if problems else PASS,
                               f"{len(problems)} difference(s) from the seal record" if problems
                               else f"stat record matches ({len(guard.files)} files unchanged)", problems))
    elif gate != "routine":
        out.append(CheckResult("holdout_seal", WARN, "no holdout_seal record: tampering since sealing cannot "
                               "be detected (create one with `python -m council seal`)"))
    return out


def check_staged_not_sealed(staged: list[StagedPath], guard: HoldoutGuard) -> CheckResult:
    findings = []
    for s in staged:
        why = guard.is_sealed(s.path)
        if why:
            findings.append(f"{s.label} {why}")
    return CheckResult("staged_not_sealed", FAIL if findings else PASS,
                       f"{len(findings)} staged artifact(s) inside the sealed hold-out" if findings
                       else f"{len(staged)} staged artifacts, none sealed (checked by path, link target, inode)",
                       findings)


def check_council_inputs(inputs: dict[str, Path], guard: HoldoutGuard) -> CheckResult:
    """Files the council itself will read later in the run (a replayed reply and its prompt sidecar) must not be
    sealed either. Checked here by path, link target and inode, before the run reads any of them."""
    findings = [f"{label} ({p}) {why}" for label, p in sorted(inputs.items()) if (why := guard.is_sealed(p))]
    return CheckResult("council_inputs", FAIL if findings else PASS,
                       f"{len(findings)} file(s) the council would read lie inside the sealed hold-out" if findings
                       else f"{len(inputs)} replay input(s), none sealed", findings)


# =========================================================================== 2. secret & privilege scanner


@dataclass(frozen=True)
class SecretPattern:
    name: str
    regex: re.Pattern
    group: int = 0
    min_entropy: float = 0.0


def _p(name: str, rx: str, group: int = 0, min_entropy: float = 0.0, flags: int = 0) -> SecretPattern:
    return SecretPattern(name, re.compile(rx, flags), group, min_entropy)


_Q = r"[\"']?\s*[:=]\s*"
# Looser separator for identifiers: ``=`` / ``:`` / a table pipe / a comma / "is" / "#" / plain spaces, quoted or not
# (``KALSHI_MEMBER_ID=<id>``, ``| account_id | <id> |``, ``kalshi member id is <id>``). After a bare comma, a
# lowercase snake_case word is the next column of a list (``SELECT trader_id, markout_5s``), not a value.
_SEP = (r"[\"'`]?[ \t]*(?:[:=|#]|\.(?=[ \t])|\bis\b|->|,(?![ \t]*[\"'`]?(?-i:[a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b))?"
        r"[ \t]*[\"'`]?")
# An identifier value has at least three digits (``TR-00912345``, ``M12345AB``, a UUID), and is not a date: a label
# such as ``mm-quoter-v7`` or a column such as ``bucket_1h`` is not an account number.
_ID_VALUE = r"(?!\d{4}-\d{2}-\d{2}\b)((?=(?:[A-Za-z_\-]*\d){3})[A-Za-z0-9][A-Za-z0-9_\-]{%d,})(?![\w\-])"
# A PEM label: words of letters, digits, dots and hyphens (``RSA``, ``X9.62 EC``, ``ML-DSA-65``, none for PKCS#8).
_PEM_LABEL = r"(?:(?!PRIVATE )[A-Za-z0-9][A-Za-z0-9.\-]*+ )*+"      # (possessive: a run of words is read once)
_PEM_HEADER = r"-{4,5} ?BEGIN " + _PEM_LABEL + r"PRIVATE KEY ?-{4,5}"
SECRET_PATTERNS: tuple[SecretPattern, ...] = (
    # COUNCIL_SPEC's private-key pattern: a PEM private-key header, any PEM label inside PEM framing (letters,
    # digits, dots, hyphens), else uppercase label words without it. Unlike the pattern taken literally, it also
    # catches PKCS#8's unlabelled header, and it flags neither text that quotes the pattern nor code that only
    # describes a header (a redaction regex, a format template).
    _p("private_key_block", _PEM_HEADER + r"|BEGIN(?: (?!PRIVATE |BEGIN )[A-Z0-9]++)*+ PRIVATE KEY"),
    _p("anthropic_key", r"\bsk-ant-[A-Za-z0-9_\-]{8,}"),
    _p("openai_project_key", r"\bsk-proj-[A-Za-z0-9_\-]{8,}"),
    _p("openai_key", r"\bsk-(?:svcacct|admin|None)-[A-Za-z0-9_\-]{8,}"),
    _p("openai_legacy_key", r"\bsk-[A-Za-z0-9]{20}T3BlbkFJ[A-Za-z0-9]{20}\b"),
    _p("bearer_token", r"(?i)\bbearer\s+([A-Za-z0-9._~+/\-]{20,}=*)", 1, 3.0),
    _p("google_api_key", r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    _p("google_oauth_token", r"\bya29\.[0-9A-Za-z_\-]{20,}"),
    _p("aws_access_key_id", r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b"),
    _p("aws_secret_access_key", r"(?i)\baws_?(?:secret_?access_?key|secret_?key)\b" + _Q + r"[\"']?([A-Za-z0-9/+=]{40})\b",
       1, 3.5),
    _p("github_token", r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b"),
    _p("github_fine_grained_pat", r"\bgithub_pat_[A-Za-z0-9_]{60,}\b"),
    _p("slack_token", r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
    _p("huggingface_token", r"\bhf_[A-Za-z0-9]{30,}\b"),
    _p("jwt", r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),
    _p("url_credentials", r"(?<![A-Za-z0-9+.\-])[a-z][a-z0-9+.\-]*+://[^/\s:@'\"]++:([^/\s:@'\"]{6,}+)@[^\s'\"]+",
       1, 2.5),
    _p("generic_secret_assignment",
       r"(?i)\b(?:api[_\-]?key|apikey|secret[_\-]?key|client[_\-]?secret|access[_\-]?token|auth[_\-]?token|"
       r"refresh[_\-]?token|password|passwd|passphrase)\b" + _Q + r"[\"']([^\"'\s]{12,})[\"']", 1, 3.0),
    # Exchange credentials and account identifiers (Kalshi, Polymarket / PM-US, CLOB, EVM wallets).
    _p("kalshi_api_key_id", r"(?i)\bkalshi[_\-]?(?:api[_\-]?)?(?:access[_\-]?)?key(?:[_\-]?id)?\b" + _Q
       + r"[\"']?([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", 1),
    _p("kalshi_access_header", r"(?i)\bkalshi-access-(?:key|signature)\b" + _Q + r"[\"']?([A-Za-z0-9+/=_\-]{16,})", 1),
    _p("exchange_account_id",
       r"(?i)\b(?:kalshi|polymarket|poly|pm[_\-]?us|clob|exchange|broker|venue)[_\-\s]?(?:account|acct|member|user|"
       r"trader|sub[_\-\s]?account|portfolio)[_\-\s]?(?:id|no|num|number|uuid)?\b" + _SEP + _ID_VALUE % 4, 1),
    _p("account_id_assignment",
       r"(?i)\b(?:account|acct|member|trader|sub[_\-\s]?account)[_\-\s]?(?:id|no|num|number)\b" + _SEP
       + _ID_VALUE % 5, 1),
    # A prefix is allowed (POLYMARKET_PROXY_WALLET, PM_FUNDER, CLOB_FUNDER_ADDRESS): ``\b`` never matches after "_".
    # A suffix only if it still names the account's address (FUNDER_ADDRESS_PROD); a public contract such as
    # PROXY_WALLET_FACTORY or DEPOSIT_ADDRESS_REGISTRY is not an account identifier.
    _p("evm_wallet_address",
       r"(?i)(?<![A-Za-z0-9])(?:funder|proxy[_\-]?(?:wallet|address)|wallet[_\-]?address|"
       r"polymarket[_\-]?(?:wallet|address)|deposit[_\-]?address|signer[_\-]?address)"
       r"(?:[_\-](?:address|addr|wallet|eoa|account|acct|main|prod|live|default|primary|\d+))*\b"
       + _Q + r"[\"']?(0x[0-9a-fA-F]{40})\b", 1),
    _p("evm_private_key",
       r"(?i)(?<![A-Za-z0-9])(?:private[_\- ]?key|priv[_\-]?key|pk|signer[_\-]?key|wallet[_\-]?key|eth[_\-]?key)"
       r"(?:[_\-][A-Za-z0-9]+)*\b" + _Q + r"[\"']?((?:0x)?[0-9a-fA-F]{64})\b", 1),
    # (The name is taken whole from its first character, possessively, and the keyword found by a lookahead, so a
    # long run of name characters is scanned once, not once per position.)
    _p("hex_secret_assignment",
       r"(?i)(?<![A-Za-z0-9_\-])(?=[A-Za-z0-9_\-]*?(?:key|secret|seed|priv|mnemonic))[A-Za-z0-9_\-]++" + _Q
       + r"[\"']?(0x[0-9a-fA-F]{64})\b", 1, 3.0),
    _p("mnemonic_phrase",
       r"(?i)\b(?:mnemonic|seed[_ ]?phrase|recovery[_ ]?phrase)\b" + _Q + r"[\"']?((?:[a-z]{3,8}\s+){11,23}[a-z]{3,8})", 1),
    _p("clob_credentials",
       r"(?i)\b(?:poly(?:market)?|clob|pm[_\-]?us)[_\-]?(?:api[_\-]?)?(?:key|secret|passphrase)\b" + _Q
       + r"[\"']([^\"'\s]{16,})[\"']", 1, 3.0),
)

# References to credential files inside text. ``.pem`` is matched anywhere; ``.key`` / ``.env`` only where they
# are plainly filenames (quoted, path-anchored or a bare dotenv token), so ``obj.key`` / ``self.env`` do not trip.
PRIVILEGED_REF_PATTERNS: tuple[SecretPattern, ...] = (
    _p("pem_filename", r"(?<![\w.\-/~])((?:~|\.{1,2})?/?(?:[\w.\-]++/)*+[\w.\-]*\w\.pem)\b", flags=re.I),
    _p("key_or_env_filename", r"[\"'`]((?:[\w.~\-]*/)*[\w.~\-]*\.(?:key|env|pem)(?:\.[\w\-]+)*)[\"'`]", flags=re.I),
    _p("key_or_env_path", r"(?:(?<=[\s=:(,\[{])|^)((?:~|\.{1,2})?/(?:[\w.\-]+/)*[\w.\-]*\.(?:key|env)(?:\.[\w\-]+)*)"
       r"(?![\w/])", flags=re.M | re.I),
    _p("key_or_env_relpath", r"(?:(?<=[\s=:(,\[{])|^)((?:[\w.~\-]+/)+[\w.~\-]*\.(?:key|env)(?:\.[\w\-]+)*)(?![\w/])",
       flags=re.M | re.I),
    _p("dotenv_filename", r"(?:(?<=[\s=:(,\[{])|^)(\.env(?:\.[\w\-]+)*)(?![\w./])", flags=re.M | re.I),
    _p("key_filename", r"(?:(?<=\s)|^)((?=[\w\-]*?[_\-\d])[\w\-]++\.key)(?=\s|$)", flags=re.M | re.I),
)
# In prose and config files a bare ``kalshi.key`` / ``prod.env`` is a filename; in code it is usually an attribute
# (``self.env``, ``obj.key``), so this one applies only to texts whose label names such a file.
PROSE_REF_PATTERNS: tuple[SecretPattern, ...] = (
    _p("bare_credential_filename",
       r"(?:(?<=[\s=:(,\[{>*`\"'])|^)([A-Za-z0-9~\-][\w.~\-]*\.(?:key|env|pem|p12|pfx))(?=[\s.,;:)\]}!?*`\"'<]|$)",
       flags=re.M | re.I),
)
_PROSE_LABEL = re.compile(r"(?i)\.(?:md|markdown|txt|rst|adoc|sh|bash|zsh|cfg|ini|conf|toml|ya?ml)$")

# Tabular identifiers: a CSV / TSV / markdown header naming an account column, then values under it.
_ACCOUNT_ID_COLUMN = re.compile(
    r"(?i)^(?:[a-z0-9]+[_\- ])*(?:(?:account|acct|member|sub[_\- ]?account)(?:[_\- ]?(?:id|no|num|number|uuid))?|"
    r"(?:trader|customer|portfolio|user)[_\- ]?(?:id|no|num|number|uuid))$")
_ADDRESS_COLUMN = re.compile(
    r"(?i)^(?:[a-z0-9]+[_\- ])*(?:wallet|funder|proxy[_\- ]?wallet|signer|owner|maker|taker|trader|user)"
    r"(?:[_\- ]?(?:address|addr))?$|^(?:[a-z0-9]+[_\- ])*address$")
_ID_CELL = re.compile(r"^(?!\d{4}-\d{2}-\d{2}$)(?=[A-Za-z0-9_\-:.]*\d)[A-Za-z0-9][A-Za-z0-9_\-:.]{4,}$")
_EVM_ADDRESS = re.compile(r"^0x[0-9a-fA-F]{40}$")
# A secret split into adjacent string literals ("sk-ant-" "api03..." or 'sk-ant-' + 'api03...') is rejoined, also
# across a backslash line continuation or a comment between them. Possessive, so a long blank run stays linear.
_JOIN_GAP = r"(?:\s|\\\r?\n|#[^\n]{0,200}+\n)*+"          # (a comment is bounded: no line can be rescanned per quote)
_LITERAL_JOIN = re.compile(r"[\"']" + _JOIN_GAP + r"\+?" + _JOIN_GAP + r"[\"']")

# Credential-file names: dotenv files (``.env``, ``.env.production``, ``prod.env``, ``prod.env.local``, ``.envrc``),
# credential stores, SSH identities and private-key containers. Matched against each of filename_variants(), so a
# backup or editor copy (``app.env.bak``, ``id_ed25519.old``, ``server.key~``, ``trader.pem.1``, ``key.pem `` with a
# trailing space) is the credential file it copies.
SECRET_FILENAMES = re.compile(
    r"(?i)(^|/)(\.env(\..+)?|\.envrc|[^/]*\.env(\.[^/]+)?|\.netrc|\.pgpass|\.npmrc|\.pypirc|"
    r"id_(rsa|dsa|ecdsa|ed25519)(_sk)?|credentials(\.json)?|"
    r"[^/]*\.(pem|key|p12|pfx|p8|ppk|keystore|jks|kdbx|asc|gpg|pgp))$")
# Suffixes that do not change what a file holds: backups, editor swap files, rotations, dotenv layers.
_INERT_SUFFIX = re.compile(r"(?i)(?:~|\.(?:bak|backup|old|orig|save|saved|swp|swo|tmp|temp|prev|copy|local|\d+))$")
TRADING_CREDENTIAL_NAMES = re.compile(       # (matched against file names and paths only, at most 4,096 characters)
    r"(?i)(kalshi|polymarket|poly|pm[_\-]?us|clob|exchange|broker|trading|wallet)[\w.\-]*"
    r"(key|secret|cred|token|auth|passphrase|mnemonic|seed)")
# Source and prose files may be NAMED after credentials without holding one (kalshi_auth.py implements auth); their
# content is still secret-scanned. Config and data formats (.json, .yaml, .toml, .ini, .txt, .csv ...) are where
# credentials are kept, so a trading-credential name refuses them outright, as the OAuth vault does.
CODE_SUFFIXES = (".py", ".md", ".sql", ".diff", ".patch", ".rst", ".ipynb", ".sh")

_PLACEHOLDER = re.compile(
    r"(?i)(x{6,}|\*{4,}|<[^>]{0,200}>|\$\{[^}]{0,200}\}|\{\{[^}]{0,200}\}\}|your[_\-]?|example|placeholder|"
    r"changeme|dummy|"
    r"redacted|replace[_\-]?me|\.\.\.|0{16,}|path/to)")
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
    label: str
    line: int
    pattern: str
    preview: str

    def __str__(self) -> str:
        return f"{self.label}:{self.line}: {self.pattern} ({self.preview})"


def _value(m: re.Match, group: int) -> str:
    if group:
        return m.group(group) or ""
    groups = [g for g in m.groups() if g]
    return groups[0] if groups else m.group(0)


def _cells(line: str, delim: str) -> list[str]:
    if delim == "|":
        return [c.strip() for c in line.strip().strip("|").split("|")]
    if delim == ",":
        try:
            return [c.strip() for c in next(csv.reader([line]))]
        except (csv.Error, StopIteration):
            return [c.strip() for c in line.split(",")]
    return [c.strip() for c in line.split(delim)]


def _scan_tables(text: str, label: str) -> list[SecretFinding]:
    """Account identifiers and wallet addresses under a CSV / TSV / markdown-table header that names them."""
    findings: list[SecretFinding] = []
    header: tuple[str, dict[int, tuple[str, str]]] | None = None     # delimiter, column -> (kind, name)
    reported: set[tuple[str, str]] = set()
    for n, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        delim = ("|" if stripped.count("|") >= 2 else "\t" if "\t" in stripped else "," if "," in stripped
                 else None)
        if delim is None:
            header = None
            continue
        cells = _cells(stripped, delim)
        names = [c.strip("\"'`*") for c in cells]
        cols = {i: ("id" if _ACCOUNT_ID_COLUMN.match(c) else "address", c)
                for i, c in enumerate(names) if _ACCOUNT_ID_COLUMN.match(c) or _ADDRESS_COLUMN.match(c)}
        if cols:
            header = (delim, cols)
            continue
        if header is None or header[0] != delim:
            continue
        for i, (kind, col) in header[1].items():
            if i >= len(cells):
                continue
            v = cells[i].strip().strip("\"'`")
            ok = _EVM_ADDRESS.match(v) if kind == "address" else (_ID_CELL.match(v) or _EVM_ADDRESS.match(v))
            if ok and not _PLACEHOLDER.search(v) and (delim, col) not in reported:
                reported.add((delim, col))
                what = "wallet address" if kind == "address" else "account identifier"
                findings.append(SecretFinding(label, n, f"account_id_column ({what} under {col!r})", redact(v)))
    return findings


def _join_literals(text: str) -> tuple[str, list[int], list[int]]:
    """``text`` with adjacent string literals joined, plus an offset map back to ``text``."""
    pieces, at, shift = [], [], []
    last = removed = 0
    for m in _LITERAL_JOIN.finditer(text):
        pieces.append(text[last:m.start()])
        removed += m.end() - m.start()
        at.append(m.start() - (removed - (m.end() - m.start())))
        shift.append(removed)
        last = m.end()
    pieces.append(text[last:])
    return "".join(pieces), at, shift


_VENDOR_PREFIX = re.compile(r"^(?:sk-(?:ant-(?:[a-z]+\d+-)?|proj-|svcacct-|admin-|None-)|gh[pousr]_|github_pat_|"
                            r"xox[abposr]-|hf_|AIza|ya29\.)")


def _random_token(value: str) -> bool:
    """A long, high-entropy body mixing upper case, lower case and digits, with no template punctuation, is a real
    token even if a placeholder word (``your``, ``Example``, ``dummy``) happens to occur inside it: about 1 real
    ``sk-ant-`` key in 12,500 would otherwise be skipped. The vendor prefix is not part of the body."""
    body = _VENDOR_PREFIX.sub("", value)
    return (len(body) >= 32 and shannon_entropy(body) >= 4.0 and not re.search(r"[<>{}$*]|\.\.\.", body)
            and any(c.isupper() for c in body) and any(c.islower() for c in body)
            and any(c.isdigit() for c in body))


def _secret_matches(text: str) -> Iterator[tuple[SecretPattern, re.Match, str]]:
    for pat in SECRET_PATTERNS:
        for m in pat.regex.finditer(text):
            value = _value(m, pat.group)
            if not value or value in _ALLOWLISTED_VALUES or (_PLACEHOLDER.search(value) and not _random_token(value)):
                continue
            if pat.min_entropy and shannon_entropy(value) < pat.min_entropy:
                continue
            yield pat, m, value


def scan_text(text: str, label: str = "<text>") -> list[SecretFinding]:
    """Secrets, credential-file references and exchange identifiers in ``text`` (values redacted)."""
    findings: list[SecretFinding] = []
    for pat, m, value in _secret_matches(text):
        findings.append(SecretFinding(label, text.count("\n", 0, m.start()) + 1, pat.name, redact(value)))
    seen_values = {f.preview for f in findings}
    joined, at, shift = _join_literals(text)
    if at:
        for pat, m, value in _secret_matches(joined):
            if redact(value) in seen_values:
                continue
            k = bisect.bisect_right(at, m.start())
            orig = m.start() + (shift[k - 1] if k else 0)
            findings.append(SecretFinding(label, text.count("\n", 0, orig) + 1,
                                          f"{pat.name} (split across string literals)", redact(value)))
    refs = PRIVILEGED_REF_PATTERNS + (PROSE_REF_PATTERNS if _PROSE_LABEL.search(label) else ())
    for pat in refs:
        for m in pat.regex.finditer(text):
            name = _value(m, 1)
            if _PLACEHOLDER.search(name):
                continue
            findings.append(SecretFinding(label, text.count("\n", 0, m.start()) + 1, pat.name, name[-60:]))
    findings += _scan_tables(text, label)
    uniq: dict[tuple[int, str, str], SecretFinding] = {}
    for f in findings:
        uniq.setdefault((f.line, f.pattern, f.preview), f)
    return sorted(uniq.values(), key=lambda f: (f.line, f.pattern))


# A whole block to its END line; without one, the rest of the text only if a key body follows the header (a
# truncated key), else the header alone, so a finding that quotes a header keeps the words after it.
_PEM_BLOCK = re.compile(_PEM_HEADER + r"(?:.*?-{4,5} ?END " + _PEM_LABEL + r"PRIVATE KEY ?-{4,5}"
                        r"|(?=\s*(?:[\w\-]+:[^\n]*\n\s*)*[A-Za-z0-9+/]{16,}).*\Z|)", re.S)


def redact_secrets(text: str) -> str:
    """``text`` with every value the secret patterns match replaced by its redacted preview (PEM blocks whole).

    Applied to everything the council writes or prints (READ.md, READ.json, the ledger, the console), so a
    secret that Stage 0 found (say, in a bundle title) is reported without being copied into the report."""
    if not isinstance(text, str) or not text:
        return text
    text = _PEM_BLOCK.sub("<private key block redacted>", text)
    spans: list[tuple[int, int]] = []
    for pat, m, _ in _secret_matches(text):
        g = pat.group or next((i for i in range(1, (m.re.groups or 0) + 1) if m.group(i)), 0)
        spans.append(m.span(g))
    if not spans:
        return text
    merged: list[list[int]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    for a, b in reversed(merged):
        text = text[:a] + redact(text[a:b]) + text[b:]
    return text


def redact_tree(obj: object) -> object:
    """:func:`redact_secrets` over every string in a JSON-like structure (dict keys kept)."""
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, dict):
        return {k: redact_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_tree(v) for v in obj]
    return obj


def filename_variants(name: str) -> list[str]:
    """``name``, then ``name`` without trailing blanks and dots, then without each inert suffix in turn
    (``prod.env.local.bak`` -> ``prod.env.local`` -> ``prod.env``)."""
    out = [name]
    n = name
    while True:
        stripped = n.rstrip(" \t.")
        m = _INERT_SUFFIX.search(stripped)
        if m and m.start() > 0:
            stripped = stripped[:m.start()].rstrip(" \t.")
        if not stripped or stripped == n:
            return out
        out.append(stripped)
        n = stripped


def secret_filename(rel: str) -> bool:
    """True if the last component of ``rel`` (posix) names a credential file, or a backup copy of one."""
    head, sep, name = rel.rpartition("/")
    return any(SECRET_FILENAMES.search(head + sep + v) for v in filename_variants(name))


def credential_filename(rel: str) -> str | None:
    """Why a staged file's *name* marks it as a credential file, or None."""
    if secret_filename(rel):
        return "credential/key/env filename"
    name = Path(rel).name
    if Path(name).suffix.lower() not in CODE_SUFFIXES and TRADING_CREDENTIAL_NAMES.search(name):
        return "trading-credential filename"
    return None


def check_credential_filenames(staged: list[StagedPath]) -> CheckResult:
    findings = [f"{s.label}: {why}" for s in staged if (why := credential_filename(s.rel))]
    return CheckResult("credential_files", FAIL if findings else PASS,
                       f"{len(findings)} staged file(s) named like credentials" if findings
                       else f"{len(staged)} staged filenames clean (.pem/.key/.env/trading credentials)", findings)


def check_secrets(texts: dict[str, str], name: str = "secret_scan") -> CheckResult:
    t0 = time.monotonic()
    findings = [str(f) for label, text in texts.items() for f in scan_text(text, label)]
    return CheckResult(name, FAIL if findings else PASS,
                       f"{len(findings)} secret/privilege finding(s)" if findings
                       else f"{len(texts)} text(s), {sum(len(t) for t in texts.values()):,} chars: no private keys, "
                            "credential filenames, bearer tokens or exchange identifiers",
                       findings, {"patterns": [p.name for p in SECRET_PATTERNS + PRIVILEGED_REF_PATTERNS]},
                       time.monotonic() - t0)


def check_holdout_references(texts: dict[str, str], guard: HoldoutGuard, name: str = "holdout_references"
                             ) -> CheckResult:
    if not guard.patterns:
        return CheckResult(name, SKIP, "no sealed hold-out declared")
    findings = [h for label, text in texts.items() for h in guard.scan_text(text, label)]
    return CheckResult(name, FAIL if findings else PASS,
                       f"{len(findings)} reference(s) to the sealed hold-out" if findings
                       else f"{len(texts)} text(s) checked: nothing opens, globs or names a sealed path", findings)


# =========================================================================== 4. payload policy


def _lower_suffixes(path: Path) -> str:
    return "".join(path.suffixes).lower()


def check_payload_paths(staged: list[StagedPath], project_dir: Path) -> CheckResult:
    """Before anything is read: existence, file type, raw-tape suffixes, size caps (stat only)."""
    findings: list[str] = []
    total = 0
    proj_real = os.path.realpath(project_dir)
    for s in staged:
        try:
            st = os.stat(s.path)
        except OSError:
            findings.append(f"{s.label}: not found")
            continue
        if not stat.S_ISREG(st.st_mode):
            findings.append(f"{s.label}: not a regular file")
            continue
        real = os.path.realpath(s.path)
        if os.path.islink(s.path) and not (real == proj_real or real.startswith(proj_real + os.sep)):
            findings.append(f"{s.label}: symlink pointing outside the project")
        sfx = _lower_suffixes(s.path)
        if s.kind == "sample":
            if Path(s.path).suffix.lower() not in SAMPLE_SUFFIXES:
                findings.append(f"{s.label}: samples must be DuckDB files ({', '.join(SAMPLE_SUFFIXES)})")
            elif st.st_size > SAMPLE_MAX_BYTES:
                findings.append(f"{s.label}: {st.st_size:,} bytes is not a <= {SAMPLE_MAX_ROWS}-row sample "
                                f"(limit {SAMPLE_MAX_BYTES:,} bytes)")
            elif wal := sample_sidecar(s.path):
                findings.append(f"{s.label}: has a write-ahead log {wal} that DuckDB would replay on ATTACH, "
                                "unhashed and unvetted; checkpoint the sample (or remove the .wal) and stage it again")
            continue
        if any(sfx.endswith(t) for t in RAW_TAPE_SUFFIXES) or Path(s.path).suffix.lower() in RAW_TAPE_SUFFIXES:
            findings.append(f"{s.label}: raw tape/archive ({sfx}) may never enter a prompt; stage a <=100-row "
                            "DuckDB sample instead")
            continue
        if (s.kind == "state" or Path(s.rel).name.lower() == "state.md") and st.st_size > STATE_MD_MAX_BYTES:
            findings.append(f"{s.label}: STATE.md is {st.st_size:,} bytes (limit {STATE_MD_MAX_BYTES:,})")
        elif st.st_size > TEXT_FILE_MAX_BYTES:
            findings.append(f"{s.label}: {st.st_size:,} bytes exceeds the per-file limit {TEXT_FILE_MAX_BYTES:,}")
        total += st.st_size
    if total > PAYLOAD_MAX_BYTES:
        findings.append(f"text payload totals {total:,} bytes (limit {PAYLOAD_MAX_BYTES:,})")
    return CheckResult("payload_policy", FAIL if findings else PASS,
                       f"{len(findings)} policy violation(s)" if findings
                       else f"{len(staged)} artifacts: no raw tapes, STATE.md <= {STATE_MD_MAX_BYTES:,} B, "
                            f"text payload {total:,} B", findings, {"text_bytes": total})


def sample_sidecar(path: str | Path) -> str | None:
    """A DuckDB write-ahead log next to a sample (``x.duckdb.wal``), by the staged path or its target; or None.

    DuckDB replays the WAL when it attaches the file, even read-only, so the log is part of what the reviewers
    would see, and a WAL that is a link into the oven would be read natively. Stage 0 refuses such samples."""
    for base in {os.fspath(path), os.path.realpath(path)}:
        if os.path.lexists(base + ".wal"):
            return Path(base + ".wal").name
    return None


_DATA_NUMBER = re.compile(r"[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?|\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}"
                          r"(?::\d{2}(?:\.\d+)?)?(?:Z|[+\-]\d{2}:?\d{2})?)?")


def _json_records(value: object) -> int:
    """The longest list of objects or arrays inside a parsed JSON value (to depth 3): its record count."""
    best, stack = 0, [(value, 0)]
    while stack:
        v, depth = stack.pop()
        if isinstance(v, list):
            if v and all(isinstance(x, (dict, list)) for x in v):
                best = max(best, len(v))
            if depth < 3:
                stack.extend((x, depth + 1) for x in v[:1000] if isinstance(x, (dict, list)))
        elif isinstance(v, dict) and depth < 3:
            stack.extend((x, depth + 1) for x in v.values() if isinstance(x, (dict, list)))
    return best


# A line that calls something before its first delimiter (``np.insert(a, 1, 6)``, ``array([1, 2, 3])``,
# ``pytest.param(1, 0.07, id="x")``) is code, and so is a doctest prompt; a row literal starts with a bracket.
_CALL_LINE = re.compile(r"^[+\-]?+(?![(\[])[^,\t|;(]*+(?<=\w)\(")
_DOCTEST_PROMPT = re.compile(r"^(?:>>>|\.\.\.)(?:\s|$)")


def _notebook_records(nb: dict) -> int:
    """An nbformat notebook's cells are code, not records: count only record lists inside its outputs' data."""
    best = 0
    for cell in nb.get("cells") or []:
        for out in (cell.get("outputs") or []) if isinstance(cell, dict) else []:
            if isinstance(out, dict):
                best = max(best, _json_records(out.get("data")))
    return best


def data_records(text: str) -> int:
    """How many raw data records ``text`` holds, judged by content, not by file suffix: a line that is a JSON object
    or array (JSONL, also as a diff's added or removed line), a line of mostly numbers or timestamps split by
    commas, tabs, pipes or semicolons (CSV/TSV), or a JSON document's longest list of records. A tape excerpt
    renamed to ``.txt`` or ``.py`` is still a tape excerpt. A notebook's cells, doctest prompts and lines that call
    something with numeric arguments are code, not records."""
    whole = 0
    stripped = text.lstrip("﻿").strip()                  # a BOM (Windows tools) must not hide a JSON dump
    if stripped[:1] in "[{":
        try:
            doc = json.loads(stripped)
        except ValueError:
            doc = None
        if isinstance(doc, dict) and "cells" in doc and "nbformat" in doc:
            whole = _notebook_records(doc)
        elif doc is not None:
            whole = _json_records(doc)
    lines = 0
    for ln in text.splitlines():
        t = ln.strip().lstrip("﻿")
        if t[:1] in "+-" and t[1:2] in "{[":
            t = t[1:]
        t = t[:-1].rstrip() if t.endswith(",") else t
        if _DOCTEST_PROMPT.match(t):
            continue
        if t[:1] in "{[" and t[-1:] in "}]":
            try:
                v = json.loads(t)
            except ValueError:
                v = None
            if isinstance(v, dict):
                lines += 1
                continue
            if isinstance(v, list) and len(v) >= 2:
                lines += _json_records(v) or 1
                continue
        if _CALL_LINE.match(t):
            continue
        for sep in (",", "\t", "|", ";"):
            fields = [f.strip().strip("\"'") for f in t.split(sep)]
            filled = [f for f in fields if f]
            if len(fields) >= 3 and len(filled) >= 2:
                nums = sum(1 for f in filled if _DATA_NUMBER.fullmatch(f))
                if nums >= 2 and 2 * nums >= len(filled):
                    lines += 1
                    break
    return max(whole, lines)


_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_DIFF_HEADER = re.compile(r"^(?:diff |index |old mode |new mode |deleted file mode |new file mode |similarity index |"
                          r"dissimilarity index |rename from |rename to |copy from |copy to |Binary files )")
LINEAGE_NAMES = ("STATE.md", "GRAVEYARD.md")


def diff_sides(text: str) -> list[tuple[str, str, str]] | None:
    """Split a unified diff per file into ``(path, old version's lines, new version's lines)``, context on both
    sides; text outside the hunks (a commit message, anything appended) is its own section, on both sides.
    ``None`` when ``text`` holds no hunk at all."""
    sections: list[tuple[str, list[str], list[str]]] = []
    other: list[str] = []
    path, cur, old_left, new_left = "", None, 0, 0
    for ln in text.splitlines():
        if old_left > 0 or new_left > 0:
            tag, body = ln[:1], ln[1:]
            if tag == "\\":                                        # "\ No newline at end of file"
                continue
            if tag == "-":
                cur[1].append(body)
                old_left -= 1
            elif tag == "+":
                cur[2].append(body)
                new_left -= 1
            else:                                                  # context (or a blank context line)
                cur[1].append(body)
                cur[2].append(body)
                old_left, new_left = old_left - 1, new_left - 1
            continue
        if ln.startswith(("--- ", "+++ ")):
            p = ln[4:].split("\t")[0].strip()
            if p != "/dev/null" or ln.startswith("--- "):
                path = p[2:] if p[:2] in ("a/", "b/") else p
            cur = None
            continue
        m = _HUNK.match(ln)
        if m:
            old_left = int(m.group(1)) if m.group(1) is not None else 1
            new_left = int(m.group(2)) if m.group(2) is not None else 1
            if cur is None:
                cur = (path, [], [])
                sections.append(cur)
            continue
        if not _DIFF_HEADER.match(ln):
            other.append(ln)
    if not sections:
        return None
    out = [(p, "\n".join(o), "\n".join(n)) for p, o, n in sections]
    if any(ln.strip() for ln in other):
        out.append(("", "\n".join(other), "\n".join(other)))
    return out


def is_lineage_doc(rel: str, staged: frozenset[str] = frozenset()) -> bool:
    """STATE.md, GRAVEYARD.md and the staged PRESTATED specs go to the reviewers as they are, tables included."""
    rel = rel.replace("\\", "/")
    return (rel.rsplit("/", 1)[-1] in LINEAGE_NAMES
            or any(rel == s or rel.endswith("/" + s) or s.endswith("/" + rel) for s in staged if rel))


def diff_records(text: str, staged: frozenset[str] = frozenset()) -> int:
    """A diff's raw data records, judged per file and per side (the old or the new version, whichever holds more)
    so a table whose every row changed is not counted twice; sections of STATE.md, GRAVEYARD.md and the staged
    PRESTATED specs are exempt, as those files are."""
    sides = diff_sides(text)
    if sides is None:
        return data_records(text)
    return max((max(data_records(o), data_records(n)) for p, o, n in sides if not is_lineage_doc(p, staged)),
               default=0)


# What a view or macro may not do: call a file or database reader (read_*, parquet_*, *_scan, glob ...), name a
# URL, or scan a path directly (``FROM 'x.parquet'``, which DuckDB stores in a macro as ``FROM "x.parquet"``; it
# quotes a keyword-like function name the same way: ``"glob"(...)``).
_EXTERNAL_READ = re.compile(
    r"(?i)\b(?:read_\w+|parquet_\w+|iceberg_\w+|delta_\w+|sqlite_\w+|postgres_\w+|mysql_\w+|\w+_scan|glob|"
    r"sniff_csv)[\"`]?\s*\(|[\"'](?:s3a?|gs|gcs|az|azure|abfss?|https?|hf|r2|file)://|"
    r"\b(?:FROM|JOIN)\s+(?:'[^'\n]*'|\"[^\"\n]*(?:/|\\|\.(?:parquet|csv|tsv|json|jsonl|ndjson|gz|zst|txt|duckdb|"
    r"db|sqlite|xlsx|arrow|feather))[^\"\n]*\")")


def check_payload_content(payload: Payload) -> CheckResult:
    """After reading: binary files, CSV row counts, sample table sizes and external reads in views."""
    findings: list[str] = []
    lineage = frozenset(f.rel for f in payload.files if f.kind in ("state", "graveyard", "prestated"))
    for f in payload.files:
        if f.binary:
            findings.append(f"{f.label}: binary or non-UTF-8 content cannot enter a prompt")
        if f.path.suffix.lower() in (".csv", ".tsv"):
            rows = max(0, len([ln for ln in f.text.splitlines() if ln.strip()]) - 1)
            if rows > CSV_MAX_DATA_ROWS:
                findings.append(f"{f.label}: {rows} data rows (raw data limit {CSV_MAX_DATA_ROWS})")
        elif f.kind in ("target", "diff", "scorer") and not f.binary and not is_lineage_doc(f.rel, lineage):
            # code goes in as code; data only as a <=100-row DuckDB sample (STATE.md, GRAVEYARD.md and PRESTATED
            # specs are passed as they are, tables included, also as a diff's sections)
            rows = diff_records(f.text, lineage) if f.kind == "diff" else data_records(f.text)
            if rows > CSV_MAX_DATA_ROWS:
                findings.append(f"{f.label}: {rows} raw data records by content (JSON or delimited rows; raw data "
                                f"limit {CSV_MAX_DATA_ROWS}: stage data as a DuckDB sample)")
    tables = 0
    for s in payload.samples:
        if s.error:
            findings.append(f"{s.label}: not a readable DuckDB database ({s.error})")
        if len(s.tables) > SAMPLE_MAX_TABLES:
            findings.append(f"{s.label}: {len(s.tables)} tables/views (limit {SAMPLE_MAX_TABLES})")
        n_before = len(findings)
        for t in s.tables:
            tables += 1
            if t.view_sql and _EXTERNAL_READ.search(t.view_sql):
                findings.append(f"{s.label}: view {t.name} reads external files")
            if t.error:
                findings.append(f"{s.label}: {t.kind.lower()} {t.name} unreadable read-only ({t.error})")
            elif t.row_count is not None and t.row_count > SAMPLE_MAX_ROWS:
                findings.append(f"{s.label}: {t.name} has {t.row_count:,} rows (limit {SAMPLE_MAX_ROWS})")
        for name, definition in s.macros:
            if _EXTERNAL_READ.search(definition):
                findings.append(f"{s.label}: macro {name} reads external files")
        total = sum(t.row_count or 0 for t in s.tables)
        if total > SAMPLE_MAX_ROWS and len(findings) == n_before:     # COUNCIL_SPEC: <=100-row samples
            findings.append(f"{s.label}: {total:,} rows across its {len(s.tables)} tables/views (limit "
                            f"{SAMPLE_MAX_ROWS} per sample)")
    rendered = {label: len(text.encode("utf-8")) for label, text in payload.texts().items()}
    size = sum(rendered.values())
    if size > PAYLOAD_MAX_BYTES:
        biggest = sorted(rendered.items(), key=lambda kv: -kv[1])[:3]
        findings.append(f"the payload as the reviewers would see it totals {size:,} bytes (limit "
                        f"{PAYLOAD_MAX_BYTES:,}; largest: " + ", ".join(f"{k} {v:,} B" for k, v in biggest) + ")")
    return CheckResult("sample_policy", FAIL if findings else PASS,
                       f"{len(findings)} content violation(s)" if findings
                       else f"{len(payload.samples)} sample DB(s), {tables} table(s)/view(s), <= "
                            f"{SAMPLE_MAX_ROWS} rows per sample, no external reads; all text files UTF-8; payload as "
                            f"rendered {size:,} B", findings, {"rendered_bytes": size})


def check_prompt_sizes(prompts: dict[str, str]) -> CheckResult:
    """Every rendered prompt stays under a fixed byte budget (no raw tape can ride along in a sample cell)."""
    sizes = {label: len(text.encode("utf-8")) for label, text in prompts.items()}
    over = [f"{label}: {n:,} bytes (limit {PROMPT_MAX_BYTES:,})" for label, n in sizes.items() if n > PROMPT_MAX_BYTES]
    return CheckResult("prompt_size", FAIL if over else PASS,
                       f"{len(over)} prompt(s) over budget" if over
                       else f"{len(sizes)} prompt(s), largest {max(sizes.values(), default=0):,} B "
                            f"(limit {PROMPT_MAX_BYTES:,})", over, {"bytes": sizes})


# =========================================================================== 3. artifact integrity


_MANIFEST_LINE = re.compile(r"^([0-9a-fA-F]{64}) [ *](.+)$")


def sha256sum_text(rows: Iterable[tuple[str, str]]) -> str:
    """``sha256sum``-compatible text: ``<hex>  <path>`` per line."""
    return "".join(f"{sha}  {rel}\n" for sha, rel in rows)


def parse_sha256sum(text: str) -> list[tuple[str, str]]:
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _MANIFEST_LINE.match(line.rstrip("\n"))
        if not m:
            raise ValueError(f"line {n}: not '<sha256>  <path>'")
        out.append((m.group(1).lower(), m.group(2)))
    return out


# SUDO_UID: run as root through sudo, git accepts a repository the invoking user owns (safe.directory).
GIT_ENV_KEEP = frozenset({"PATH", "HOME", "XDG_CONFIG_HOME", "LANG", "LANGUAGE", "TMPDIR", "TZ", "SYSTEMROOT",
                          "SUDO_UID"})
# git's global pathspec settings: Stage 0 passes --literal-pathspecs, and git refuses to combine that with a glob or
# case-blind one, so none of them is passed on.
GIT_PATHSPEC_VARS = frozenset({"GIT_LITERAL_PATHSPECS", "GIT_GLOB_PATHSPECS", "GIT_NOGLOB_PATHSPECS",
                               "GIT_ICASE_PATHSPECS"})


def git_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """The environment Stage 0 runs git with: what git reads (``PATH``, ``HOME`` and ``XDG_CONFIG_HOME`` for the
    user's config, the locale, ``TMPDIR``, ``SUDO_UID``, ``GIT_*`` settings but the global pathspec ones,
    :data:`GIT_PATHSPEC_VARS`), never a credential-named variable and no copy of a key of 16 or more characters
    under another name (an ``LC_*`` variable ssh forwards; :func:`council.envguard.key_values`), except in git's
    configuration entries (``GIT_CONFIG_COUNT``, ``GIT_CONFIG_KEY_<n>``, ``GIT_CONFIG_VALUE_<n>``), which git needs
    whole (:func:`council.envguard.is_key_copy`). A repository's config can name programs for git to run; they
    would get this environment, not the keys. ``GIT_NO_LAZY_FETCH`` keeps git from fetching an object a partial
    clone lacks."""
    src = os.environ if environ is None else environ
    copies = envguard.key_values(envguard.held_secrets(src))
    env = {k: v for k, v in src.items()
           if (k in GIT_ENV_KEEP or k.startswith(("LC_", "GIT_"))) and k not in GIT_PATHSPEC_VARS
           and not envguard.is_credential_name(k) and not envguard.is_key_copy(k, v, copies)}
    env["GIT_NO_LAZY_FETCH"] = "1"
    return env


def _git_error(proc: subprocess.CompletedProcess, default: str) -> str:
    """git's own reason for a failure: its first ``fatal:`` or ``error:`` line (hints follow it), else its last
    line, at most 200 characters."""
    lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
    return next((ln for ln in lines if ln.startswith(("fatal:", "error:"))), lines[-1] if lines else default)[:200]


# Where a repository, its work tree, index and object store are: git exports these to the hooks and aliases it runs,
# and a shell can export them too. Config passed in the environment (GIT_CONFIG_COUNT, GIT_CONFIG_PARAMETERS:
# safe.directory, url rewrites) is not one.
GIT_LOCATION_VARS = ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_IMPLICIT_WORK_TREE", "GIT_PREFIX",
                     "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES")
# Those of them that hold one path, which git reads relative to its own working directory.
_GIT_PATH_VARS = ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY")


def _inherited_repository(git: Callable[..., subprocess.CompletedProcess], env: dict[str, str]
                          ) -> tuple[str | None, dict[str, str]]:
    """Why the repository variables the council inherited (:data:`GIT_LOCATION_VARS`: a hook gets ``GIT_DIR``)
    point git at another repository than the one it finds from the project directory (None when they do not, or
    none is set), and the environment git runs with from then on. Variables that name the project's own repository
    are set aside, so git finds the work tree from the project directory: a hook in a linked worktree gets that
    worktree's ``GIT_DIR``, with which git takes the current directory for the top of the work tree. A relative
    path is read from the council's working directory, where whoever exported it meant it: ``git submodule
    foreach`` and ``git --git-dir=.git <alias>`` export ``GIT_DIR=.git`` for the directory they run the command
    in, while git runs here in the project directory, which may lie below it."""
    inherited = [k for k in GIT_LOCATION_VARS if k in env]
    if not inherited:
        return None, env
    plain = {k: v for k, v in env.items() if k not in GIT_LOCATION_VARS}
    try:
        here = os.getcwd()
    except OSError:                 # no working directory left: git then reads one from the project directory
        here = ""
    meant = {k: os.path.join(here, v) if k in _GIT_PATH_VARS and here and v and not os.path.isabs(v) else v
             for k, v in env.items()}
    where = ("rev-parse", "--absolute-git-dir", "--show-toplevel")
    found = git(*where, environ=plain)
    named = git(*where, environ=meant)

    def repository(proc: subprocess.CompletedProcess) -> str | None:
        lines = proc.stdout.splitlines() if proc.returncode == 0 else []
        return os.path.realpath(lines[0]) if lines and lines[0] else None
    if repository(found) == repository(named):          # the same repository, or none either way
        return None, plain

    def said(proc: subprocess.CompletedProcess, none: str) -> str:
        return (" with the work tree ".join(proc.stdout.splitlines()) if proc.returncode == 0
                else f"{none} ({_git_error(proc, 'no repository')})")
    return (f"the inherited {', '.join(inherited)} {'points' if len(inherited) == 1 else 'point'} git at "
            f"{said(named, 'no repository')}, not at the repository the project directory is in "
            f"({said(found, 'none')}), whose HEAD alone pins the staged files"), env


class _Untrusted(Exception):
    """HEAD's objects do not show what HEAD holds: git could not read one, or one is not what its id says."""


_TREE_MODE = re.compile(rb"[0-7]+")      # a tree entry's mode: octal digits, nothing else (tree-walk.c)


def _canon_mode(mode: int) -> int:
    """A tree entry's mode as git uses it (``canon_mode``): its type bits decide, so a regular file is 100644 or
    100755, a link 120000, a directory 040000, and any other mode a gitlink (160000)."""
    kind = mode & 0o170000
    if kind == 0o100000:
        return 0o100755 if mode & 0o100 else 0o100644
    return kind if kind in (0o120000, 0o040000) else 0o160000


def _head_entries(git: Callable[..., subprocess.CompletedProcess], root: Path, head: str, rels: list[str]
                  ) -> dict[str, tuple[str, str, str]]:
    """``rels`` (paths below the work tree's top, ``root``) as HEAD holds them: path -> (mode, type, object id),
    as ``git ls-tree -r`` lists them; a path HEAD lacks, or holds as a directory, is left out.

    HEAD's commit and each tree down to a path's directory are read here, and each must hash to the id it is read
    by: git mostly reads an object without checking that (``git show HEAD:path`` reads a substituted commit or
    tree unchecked, ``git ls-tree -r`` a substituted subtree), so an object copied over another's file in ``.git``
    could stand an edited directory in for HEAD's, with no ref, replace ref or config changed. Each is read as git
    reads it (``tree-walk.c``, ``commit.c``): a commit starts ``tree <id>``, and an entry's mode is octal digits,
    which git takes by their type bits (to git, ``644`` is a gitlink and ``120644`` a link). A tree whose entries
    git cannot read, or whose names hold a ``/`` (a checkout writes such an entry as that path, where ``git show``
    reads another) or repeat, does not pin the files below it. Last, ``git ls-tree -r``, given the same paths, must
    list each exactly as the trees hold it, once: it reads the same trees, so this fails where git parses them
    otherwise (a commit git calls bogus; an entry out of git's order that makes the listing skip a path), though
    not where only a path lookup (``git show HEAD:path``) misses a file a checkout still writes. Each of these
    raises :class:`_Untrusted`. What is checked is what HEAD's id pins: an edited second copy of an object, filed
    under the same id in another pack or an alternate, can still make a checkout from this repository write other
    files (``git fsck`` reports it). A path's own object is not read: the working file is hashed and compared with
    its id."""
    algo = {40: "sha1", 64: "sha256"}.get(len(head))
    if algo is None or not re.fullmatch(r"[0-9a-f]+", head):
        raise _Untrusted(f"HEAD's id {head[:80]!r} is neither a SHA-1 nor a SHA-256 object id")
    width = len(head) // 2

    def read(oids: list[str], kind: str) -> dict[str, bytes]:
        unique = list(dict.fromkeys(oids))
        proc = git("cat-file", "--batch", cwd=root, input="".join(f"{o}\n" for o in unique).encode(), raw=True)
        if proc.returncode != 0:
            raise _Untrusted(_git_error(proc, "git cat-file failed"))
        out, at, bodies = proc.stdout, 0, {}
        for oid in unique:
            end = out.find(b"\n", at)
            header = out[at:end].decode("ascii", "replace").split() if end >= 0 else []
            if len(header) != 3 or header[0] != oid or not header[2].isdigit():
                said = " ".join(header[1:]) or "no answer"
                raise _Untrusted(f"git could not read HEAD's {kind} {oid[:12]} ({said[:80]})")
            size = int(header[2])
            body = out[end + 1:end + 1 + size]
            at = end + 2 + size
            if len(body) != size:
                raise _Untrusted(f"git cut HEAD's {kind} {oid[:12]} short")
            if header[1] != kind:
                raise _Untrusted(f"HEAD names {oid[:12]} as a {kind}, but it is a {header[1]}")
            if hashlib.new(algo, f"{kind} {size}\0".encode() + body).hexdigest() != oid:
                raise _Untrusted(f"HEAD's {kind} {oid[:12]} does not hash to its id: .git holds another object "
                                 "under that name (git fsck reports it), so HEAD does not pin what git shows")
            bodies[oid] = body
        return bodies

    def entries(oid: str, body: bytes) -> dict[bytes, tuple[int, str]]:
        """A tree's entries: name -> (mode as git takes it, object id)."""
        kids: dict[bytes, tuple[int, str]] = {}
        at = 0
        while at < len(body):
            space = body.find(b" ", at)
            nul = body.find(b"\0", space + 1) if space >= 0 else -1
            mode, name, ref = body[at:space], body[space + 1:nul], body[nul + 1:nul + 1 + width]
            if space < 0 or nul < 0 or len(ref) != width or not _TREE_MODE.fullmatch(mode) or not name:
                raise _Untrusted(f"HEAD's tree {oid[:12]} is malformed: git cannot read its entries")
            if b"/" in name or name in kids:
                why = (f"two entries are named {os.fsdecode(name)!r}" if name in kids else
                       f"an entry is named {os.fsdecode(name)!r}, which a checkout writes as that path")
                raise _Untrusted(f"HEAD's tree {oid[:12]} is malformed: {why} (git fsck reports it), so HEAD does "
                                 "not pin one version of the files below it")
            kids[name] = (_canon_mode(int(mode, 8)), ref.hex())
            at = nul + 1 + width
        return kids

    named = re.match(rb"tree ([0-9a-fA-F]{%d})\n" % len(head), read([head], "commit")[head])
    if not named:
        raise _Untrusted(f"HEAD's commit {head[:12]} is malformed: it does not start with its tree's id, so git "
                         "cannot read it")
    found: dict[str, tuple[str, str, str]] = {}
    # directory -> (its tree's id, the paths below it), one depth at a time: each path is looked at once a level
    level: dict[str, tuple[str, list[str]]] = {"": (named.group(1).decode().lower(), rels)}
    while level:
        trees = read([oid for oid, _ in level.values()], "tree")
        below: dict[str, tuple[str, list[str]]] = {}
        for d, (oid, under) in level.items():
            kids = entries(oid, trees[oid])
            prefix = f"{d}/" if d else ""
            for rel in under:
                name, deeper, _ = rel[len(prefix):].partition("/")
                mode, ref = kids.get(os.fsencode(name), (0, ""))
                if deeper:
                    if mode == 0o40000:
                        below.setdefault(prefix + name, (ref, []))[1].append(rel)
                elif ref and mode != 0o40000:
                    found[rel] = (f"{mode:06o}", "commit" if mode == 0o160000 else "blob", ref)
        level = below
    # git's own listing of the same objects must agree: exactly one entry per path, the one the trees hold
    listed = git("ls-tree", "-r", "-z", "--full-tree", head, "--", *rels, cwd=root)
    if listed.returncode != 0:
        raise _Untrusted(_git_error(listed, "git ls-tree failed"))
    shown: dict[str, list[tuple[str, ...]]] = {}
    for entry in (e for e in listed.stdout.split("\0") if e):
        meta, _, path = entry.partition("\t")
        shown.setdefault(path, []).append(tuple(meta.split(" ")))

    def said(listing: list[tuple[str, ...]]) -> str:
        return " and ".join(" ".join(e[:2] + (e[2][:12],)) if len(e) == 3 else " ".join(e)[:60]
                            for e in listing) or "nothing"
    for rel in rels:
        held = [found[rel]] if rel in found else []
        if shown.get(rel, []) != held:
            raise _Untrusted(f"git ls-tree lists {said(shown.get(rel, []))} at {rel} in HEAD, where HEAD's trees hold "
                             f"{said(held)}, so HEAD does not pin one version of it")
    return found


def git_state(project_dir: Path, paths: Iterable[Path] = ()) -> dict:
    """git HEAD, which of ``paths`` (the staged files) differ from it, which are not in it at all (new, never
    committed) and how many lie outside the repository.

    Each staged file HEAD has is compared by content: HEAD's object ids come from its trees, each of which, from
    HEAD's commit down to a staged file's directory, must hash to its own id and be well formed, with
    ``git ls-tree`` listing the same (:func:`_head_entries`), and ``hash-object --no-filters`` hashes the working
    files (a link's target, for a link HEAD stores as one). The index plays no part, so neither its stat data, nor
    an ``assume-unchanged`` or ``skip-worktree`` bit, nor an fsmonitor hook can make an edited file look like
    HEAD's. No program the repository's config names (a hook, a clean filter) runs, so a file git stores through a
    filter (LFS, CRLF conversion) counts as differing. ``git status`` is not used: it refreshes the whole index, and
    to do that git re-reads every tracked file whose stat data is racily clean or has changed. In a project that
    commits its hold-out, that includes the sealed files, and the armed audit hook cannot see a git child. Only the
    staged paths are read, and Stage 0 has already checked that none of them is sealed. git runs with
    :func:`git_env`, without the council's keys, and ignores replace refs (``git replace`` can stand another tree in
    for HEAD's, which a fresh clone never gets): ``--no-replace-objects``, and ``core.useReplaceRefs=false`` on its
    command line, which outranks the repository's own config (git before 2.42 reads a repository's
    ``core.useReplaceRefs=true`` after ``--no-replace-objects`` and turns them back on). Inherited repository
    variables (``GIT_DIR`` from a hook) that point git at another repository than the project's leave no HEAD at all
    rather than another repository's; ones that name the project's own repository (a relative one read from the
    council's working directory) are set aside, so git finds the work tree from the project directory. A git that
    cannot compare (no work tree, as with ``core.bare``; a failing or timed-out command; an object that does not
    hash to its id; a malformed commit or tree) leaves ``dirty_error``, never a silent match."""
    env = git_env()

    def git(*args: str, cwd: Path = project_dir, input: str | bytes | None = None,
            environ: dict[str, str] | None = None, raw: bool = False) -> subprocess.CompletedProcess:
        # ``env`` is read at each call: once the inherited variables are settled, every later call runs with it
        proc = subprocess.run(["git", "--no-optional-locks", "--no-replace-objects", "-c", "core.useReplaceRefs=false",
                               "--literal-pathspecs", "-C", str(cwd), *args], input=input, capture_output=True,
                              env=env if environ is None else environ, timeout=30,
                              **({} if raw else {"encoding": "utf-8", "errors": "surrogateescape"}))
        if raw:             # bytes on stdout; git's messages as text, as _git_error reads them
            proc.stderr = proc.stderr.decode("utf-8", "surrogateescape")
        return proc
    try:
        elsewhere, env = _inherited_repository(git, env)
        head = git("rev-parse", "HEAD")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"head": None, "error": f"git unavailable: {exc}"}
    if elsewhere:
        return {"head": None, "error": elsewhere}
    if head.returncode != 0:
        return {"head": None, "error": _git_error(head, "not a git repository")}
    state: dict = {"head": head.stdout.strip(), "toplevel": "", "dirty_tracked_files": 0, "dirty": []}
    try:
        shown = git("rev-parse", "--show-toplevel")
    except (OSError, subprocess.TimeoutExpired) as exc:
        state["dirty_error"] = f"git unavailable: {exc}"
        return state
    top = shown.stdout.strip() if shown.returncode == 0 else ""
    if not top:                                     # a bare repository, or core.bare set in its config
        state["dirty_error"] = ("git has no work tree here, so nothing could be compared with HEAD: "
                                + _git_error(shown, "rev-parse --show-toplevel printed nothing"))
        return state
    state["toplevel"] = top
    root = Path(os.path.realpath(top))
    rels: list[str] = []
    outside = 0
    for p in paths:
        p = Path(os.path.abspath(p))
        try:            # resolve the directory, not the file: a staged link stays the link git tracks
            rels.append((Path(os.path.realpath(p.parent)) / p.name).relative_to(root).as_posix())
        except ValueError:
            outside += 1    # outside this repository: git has no record of it
    state.update(outside_repo=outside, not_in_head_files=0, not_in_head=[])
    if not rels:
        return state
    rels = sorted(set(rels))
    try:
        # Only HEAD's commit and trees are read here, never a working file. A path HEAD lacks (a new file nobody
        # committed yet) is listed as such, or a reviewer would be told the code is HEAD's.
        try:
            in_head = _head_entries(git, root, state["head"], rels)   # path -> (mode, type, object id)
        except _Untrusted as exc:
            state["dirty_error"] = str(exc)
            return state
        absent = [r for r in rels if r not in in_head]
        state.update(not_in_head_files=len(absent), not_in_head=absent[:50])
        dirty: list[str] = []
        files: list[str] = []
        for rel in (r for r in rels if r in in_head):
            mode, kind, oid = in_head[rel]
            f = root / rel
            if kind != "blob":
                dirty.append(rel)
            elif mode == "120000":                              # HEAD has a link: compare where it points
                now = git("hash-object", "--no-filters", "--stdin", cwd=root,
                          input=os.readlink(f)) if f.is_symlink() else None
                if now is None or now.returncode != 0 or now.stdout.strip() != oid:
                    dirty.append(rel)
            elif f.is_symlink() or not f.is_file():
                dirty.append(rel)
            else:
                files.append(rel)
        if files:
            now = git("hash-object", "--no-filters", "--", *files, cwd=root)
            if now.returncode != 0:
                state["dirty_error"] = _git_error(now, "git hash-object failed")
                return state
            ids = now.stdout.split()
            if len(ids) != len(files):
                state["dirty_error"] = f"git hash-object returned {len(ids)} ids for {len(files)} files"
                return state
            dirty += [rel for rel, got in zip(files, ids, strict=True) if got != in_head[rel][2]]
        dirty.sort()
    except (OSError, subprocess.TimeoutExpired) as exc:
        state["dirty_error"] = f"git unavailable: {exc}"
        return state
    state.update(dirty_tracked_files=len(dirty), dirty=dirty[:50])
    return state


def git_status_note(git: dict) -> str | None:
    """How the staged files stand against git HEAD, in words for the prompts and READ (None without a HEAD)."""
    if not git.get("head"):
        return None
    if git.get("dirty_error"):
        return "the staged files could not be compared with it"

    def named(n: int, names: list[str]) -> str:
        shown = names[:10]
        more = n - len(shown)
        return ", ".join(shown) + (f" and {more} more" if more > 0 else "")
    parts = []
    if git.get("dirty_tracked_files"):
        parts.append(f"{git['dirty_tracked_files']} staged file(s) differ from it: "
                     f"{named(git['dirty_tracked_files'], git.get('dirty') or [])}")
    if git.get("not_in_head_files"):
        parts.append(f"{git['not_in_head_files']} staged file(s) are not in it: "
                     f"{named(git['not_in_head_files'], git.get('not_in_head') or [])}")
    if git.get("outside_repo"):
        parts.append(f"{git['outside_repo']} staged file(s) lie outside its repository")
    return "; ".join(parts) or "the staged files match it"


def check_integrity(payload: Payload, bundle: Bundle, guard: HoldoutGuard, *, gate: str) -> tuple[CheckResult, dict]:
    """Hash every staged artifact, record git HEAD and verify the expected manifest (sha256sum -c)."""
    t0 = time.monotonic()
    findings: list[str] = []
    artifacts = [{"kind": k, "path": rel, "sha256": sha, "bytes": size} for k, rel, sha, size in payload.artifacts()]
    git = git_state(bundle.project_dir, [s.path for s in bundle.staged])
    status = PASS
    if not git.get("head"):
        findings.append(f"no git HEAD recorded: {git.get('error')}"
                        + ("" if gate == "routine" else f" (gate {gate} requires a git HEAD to pin the reviewed code)"))
        status = WARN if gate == "routine" else FAIL
    elif git.get("dirty_error"):
        findings.append(f"could not compare the staged files with git HEAD: {git['dirty_error']}"
                        + ("" if gate == "routine" else f" (gate {gate} requires the reviewed code to be compared with "
                                                        "the commit that pins it)"))
        status = WARN if gate == "routine" else FAIL
    else:
        pinned = "HEAD alone does not identify the reviewed code (the per-file hashes do)"
        if git.get("dirty_tracked_files"):
            findings.append(f"{git['dirty_tracked_files']} staged file(s) differ from git HEAD "
                            f"({', '.join(git['dirty'][:5])}): {pinned}")
        if git.get("not_in_head_files"):
            findings.append(f"{git['not_in_head_files']} staged file(s) are not in git HEAD "
                            f"({', '.join(git['not_in_head'][:5])}): {pinned}")
        if git.get("outside_repo"):
            findings.append(f"{git['outside_repo']} staged file(s) lie outside the git repository: {pinned}")
        if findings:
            status = WARN
    verified = 0
    if bundle.manifest is not None:
        try:
            expected = parse_sha256sum(Path(bundle.manifest).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            expected = []
            findings.append(f"expected manifest unreadable: {exc}")
            status = FAIL
        listed = set()
        for sha, rel in expected:
            p = Path(rel) if Path(rel).is_absolute() else bundle.project_dir / rel
            listed.add(Path(os.path.abspath(p)))
            if guard.is_sealed(p):
                findings.append(f"manifest lists a sealed hold-out file ({rel}); it is never opened, not even "
                                "to hash it (the seal record covers it)")
                status = FAIL
                continue
            try:
                got = sha256_file(p)
            except OSError:
                findings.append(f"{rel}: FAILED open or read")
                status = FAIL
                continue
            if got != sha:
                findings.append(f"{rel}: FAILED (sha256 {got[:12]}... != expected {sha[:12]}...)")
                status = FAIL
            else:
                verified += 1
        if gate == "live-deploy":
            for s in bundle.staged:
                if s.kind in ("prestated", "scorer") and Path(os.path.abspath(s.path)) not in listed:
                    findings.append(f"{s.label} is not covered by the expected manifest (live-deploy needs the "
                                    "frozen spec and scorer hashes)")
                    status = FAIL
    elif gate == "live-deploy":
        findings.append("live-deploy requires an expected manifest of the frozen PRESTATED specs and scorers")
        status = FAIL
    if status == PASS and findings:
        status = WARN
    kinds = Counter(a["kind"] for a in artifacts)
    detail = (f"{len(artifacts)} artifacts hashed ({', '.join(f'{v} {k}' for k, v in sorted(kinds.items()))}); "
              f"git HEAD {str(git.get('head') or 'n/a')[:12]}"
              + (f"; expected manifest: {verified} OK" if bundle.manifest is not None else ""))
    manifest = {"git": git, "artifacts": artifacts,
                "sha256sum": sha256sum_text((a["sha256"], a["path"]) for a in artifacts)}
    # HEAD found and every staged file compared with it: a file outside the repository was never compared
    compared = bool(git.get("head")) and not git.get("dirty_error") and not git.get("outside_repo")
    return CheckResult("artifact_integrity", status, detail, findings,
                       {"git_head": git.get("head"), "git_compared": compared, "artifacts": len(artifacts)},
                       time.monotonic() - t0), manifest


# =========================================================================== 5. baseline pytest


_PYTEST_SUMMARY = re.compile(r"(?<!\d)(\d++ (?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?|deselected)"
                             r"(?:, \d++ \w++)*+) in [\d.]++s")

_PYTEST_BOOT = r'''
import json, os, re, sys
with open(os.environ["COUNCIL_SEALED_FILE"], encoding="utf-8") as _fh:
    _cfg = json.load(_fh)
_SEALED = set(_cfg["paths"])
_INODES = {tuple(i) for i in _cfg["inodes"]}
_PATS = [re.compile(p) for p in _cfg["patterns"]]
_LOG = open(os.environ["COUNCIL_BLOCKED_LOG"], "a", encoding="utf-8")
_EVENTS = set(_cfg["events"])
def _hit(a):
    try:
        p = os.path.abspath(os.fsdecode(a))
        if p in _SEALED or any(r.match(p) for r in _PATS):
            return True
        r = os.path.realpath(p)
        if r in _SEALED or any(x.match(r) for x in _PATS):
            return True
        try:
            st = os.stat(p)
        except OSError:
            return False
        return (st.st_dev, st.st_ino) in _INODES
    except Exception:
        return True
def _hook(event, args):
    if event in _EVENTS:
        for a in args[:2]:
            if isinstance(a, (str, bytes, os.PathLike)) and _hit(a):
                _LOG.write(event + "\t" + os.fsdecode(a) + "\n"); _LOG.flush()
                raise PermissionError("closed oven: sealed hold-out file " + os.fsdecode(a))
sys.addaudithook(_hook)
class _Tally:
    passed = 0
    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed:
            _Tally.passed += 1
import pytest
_rc = pytest.main(_cfg["args"], plugins=[_Tally()])
with open(os.environ["COUNCIL_TALLY_FILE"], "w", encoding="utf-8") as _fh:
    json.dump({"passed": _Tally.passed}, _fh)
sys.exit(_rc)
'''


_IN_ACCESS, _IN_MODIFY, _IN_ATTRIB, _IN_OPEN = 0x001, 0x002, 0x004, 0x020
_IN_DELETE_SELF, _IN_MOVE_SELF, _IN_Q_OVERFLOW = 0x400, 0x800, 0x4000
_IN_EVENT = struct.Struct("iIII")
_IN_KINDS = ((_IN_OPEN, "open"), (_IN_ACCESS, "read"), (_IN_MODIFY, "write"), (_IN_ATTRIB, "metadata change"),
             (_IN_DELETE_SELF, "delete"), (_IN_MOVE_SELF, "move"))


class OvenTripwire:
    """Kernel record (Linux inotify) of every open, read or change of a sealed file while a child process runs.

    The audit hook in the baseline pytest child only sees what its Python interpreter does. A test suite can also
    read through native code (DuckDB, PyArrow, mmap) or a subprocess (``cat``), which no hook sees. An inotify
    watch is a mark on the sealed file's inode, so the kernel reports an open or read by any process, through any
    path or hard link. Adding a watch resolves the path the way ``os.stat`` does; it never opens the file, and
    ``os.stat`` itself raises no event. Other processes on the machine are recorded too: a hit is reported as
    "a sealed file was opened while the suite ran", which fails closed."""

    MASK = _IN_ACCESS | _IN_MODIFY | _IN_ATTRIB | _IN_OPEN | _IN_DELETE_SELF | _IN_MOVE_SELF

    def __init__(self, paths: Iterable[str]):
        self.paths = sorted(set(paths))
        self.fd = -1
        self.watches: dict[int, str] = {}
        self.unwatched: list[str] = []
        self.error: str | None = None

    def __enter__(self) -> "OvenTripwire":
        if not sys.platform.startswith("linux"):
            self.error = f"inotify is Linux-only (platform {sys.platform})"
            return self
        try:
            import ctypes
            import ctypes.util
            libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
            init1, add = libc.inotify_init1, libc.inotify_add_watch
            add.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        except (OSError, AttributeError) as exc:
            self.error = f"inotify unavailable ({type(exc).__name__})"
            return self
        fd = init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if fd < 0:
            self.error = f"inotify_init1 failed: {os.strerror(ctypes.get_errno())}"
            return self
        self.fd = fd
        for p in self.paths:
            wd = add(fd, os.fsencode(p), self.MASK)
            if wd < 0:
                self.unwatched.append(p)
            else:
                self.watches[wd] = p          # a path and its symlink target share one inode, hence one watch
        return self

    def status(self) -> str:
        if self.error:
            return f"off: {self.error}"
        n = len(self.watches)
        return f"on: {n} sealed inode(s) watched" + (f", {len(self.unwatched)} path(s) unwatchable"
                                                       if self.unwatched else "")

    def events(self) -> tuple[dict[str, list[str]], bool]:
        """(sealed path -> kinds of access seen, whether the kernel queue overflowed). Read before closing."""
        seen: dict[str, set[str]] = {}
        overflow = False
        if self.fd < 0:
            return {}, False
        buf = bytearray()
        while True:
            try:
                chunk = os.read(self.fd, 1 << 16)
            except BlockingIOError:
                break
            except InterruptedError:
                continue
            if not chunk:
                break
            buf += chunk
        off = 0
        while off + _IN_EVENT.size <= len(buf):
            wd, mask, _cookie, nlen = _IN_EVENT.unpack_from(buf, off)
            off += _IN_EVENT.size + nlen
            if mask & _IN_Q_OVERFLOW:
                overflow = True
                continue
            kinds = [name for bit, name in _IN_KINDS if mask & bit]
            if wd in self.watches and kinds:
                seen.setdefault(self.watches[wd], set()).update(kinds)
        return {p: sorted(k) for p, k in sorted(seen.items())}, overflow

    def __exit__(self, *exc: object) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


# The project's own test suite runs without the council's credentials (the judge's key, the reviewers' keys,
# Colab's google.colab.ai token, the vault passphrase) and without anything else named like a credential: code
# under review should not be able to read them. COUNCIL_PYTEST_ENV (comma-separated names) lets a named
# non-council variable through. Nor can the suite read them from the council itself: envguard keeps them out of
# the council's environment block and makes it non-dumpable, and the suite starts without CAP_SYS_PTRACE, in a
# Landlock domain where the kernel has one (council.proc.confined), so the council's memory is out of its reach.
COUNCIL_CREDENTIALS: tuple[str, ...] = envguard.CREDENTIAL_NAMES
_CREDENTIAL_NAME = envguard.CREDENTIAL_NAME


def baseline_env(environ: dict[str, str] | None = None) -> tuple[dict[str, str], list[str]]:
    """The environment for the baseline suite, and the names withheld from it (names only, never values).

    Withheld: the council's own credentials, and any variable that holds one of their values of 16 characters or
    more (:func:`council.envguard.key_values`), always; other credential-named variables, and variables of any
    name that hold another key's value, unless ``COUNCIL_PYTEST_ENV`` (comma-separated names) lets them through. A
    copy of a shorter key cannot be told from a setting, so it is not withheld: the suite's check reports such a
    key instead (:func:`council.envguard.keys_within_reach`)."""
    src = os.environ if environ is None else environ
    let_through = {n.strip() for n in src.get("COUNCIL_PYTEST_ENV", "").split(",") if n.strip()}
    keys = envguard.held_secrets(src)
    council_values = envguard.key_values({n: v for n, v in keys.items() if n in COUNCIL_CREDENTIALS})
    other_values = envguard.key_values(keys)
    env: dict[str, str] = {}
    withheld: list[str] = []
    for k, v in src.items():
        if k.startswith(("PYTEST_", "COUNCIL_")):
            continue
        if k in COUNCIL_CREDENTIALS or v in council_values or (
                (_CREDENTIAL_NAME.search(k) or v in other_values) and k not in let_through):
            withheld.append(k)
            continue
        env[k] = v
    return env, sorted(withheld)


# How the baseline suite starts (council.proc.confined): no CAP_SYS_PTRACE, no_new_privs, and a Landlock domain
# on any ABI (a signal scope on 6+, a block-device domain before that).
SUITE_CONFINEMENT: dict[str, Any] = {"landlock": "any", "no_new_privs": True}


def run_baseline_pytest(project_dir: Path, args: list[str], guard: HoldoutGuard, *, timeout_s: float = 900.0,
                        python: str | None = None) -> CheckResult:
    t0 = time.monotonic()
    name = "baseline_pytest"
    full_args = list(args or ["-q"]) + ["-p", "no:cacheprovider"]
    with tempfile.TemporaryDirectory(prefix="council-pytest-") as tmp:
        cfg = Path(tmp) / "sealed.json"
        log = Path(tmp) / "blocked.log"
        tally = Path(tmp) / "tally.json"
        cfg.write_text(json.dumps({"paths": sorted(guard._real), "inodes": sorted(guard._inodes),
                                   "patterns": [r.pattern for r in guard.regexes],
                                   "events": sorted(_GUARDED_EVENTS), "args": full_args}), encoding="utf-8")
        log.write_text("", encoding="utf-8")
        exposed = envguard.guard_process()["exposed"]     # the council's own environment block, as /proc shows it
        env, withheld = baseline_env()
        env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "NO_COLOR": "1",
                    "COUNCIL_SEALED_FILE": str(cfg), "COUNCIL_BLOCKED_LOG": str(log),
                    "COUNCIL_TALLY_FILE": str(tally)})
        with OvenTripwire(guard._real) as wire, \
                confined([python or sys.executable, "-c", _PYTEST_BOOT], given=env,
                         **SUITE_CONFINEMENT) as (cmd, confinement, fds):
            try:
                proc = run_group(cmd, cwd=project_dir, env=env, timeout=timeout_s, pass_fds=fds)
            except subprocess.TimeoutExpired:
                return CheckResult(name, FAIL, f"baseline pytest timed out after {timeout_s:.0f}s",
                                   elapsed_s=time.monotonic() - t0)
            touched, overflow = wire.events()
            tripwire = wire.status()
            partial = bool(guard._real) and (wire.error is not None or bool(wire.unwatched))
            confinement_status = confinement()
        reach = envguard.keys_within_reach(confinement_status)
        blocked = [ln for ln in log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        try:
            passed = int(json.loads(tally.read_text(encoding="utf-8"))["passed"])
        except (OSError, ValueError, KeyError, TypeError):
            passed = None                                   # the child died before pytest returned
    out = (proc.stdout or "") + (proc.stderr or "")
    matches = list(_PYTEST_SUMMARY.finditer(out))
    summary = matches[-1].group(1) if matches else (out.strip().splitlines()[-1] if out.strip() else "no output")
    data = {"returncode": proc.returncode, "summary": summary, "args": full_args, "passed_tests": passed,
            "tripwire": tripwire, "env_withheld": withheld, "confinement": confinement_status,
            "council_environ_exposed": exposed, "keys_within_reach": reach}
    jailed = describe_child(confinement_status)
    elapsed = time.monotonic() - t0
    tail = out.strip().splitlines()[-12:]
    if blocked:
        return CheckResult(name, FAIL, f"the test suite tried to open the sealed hold-out ({len(blocked)} attempt(s) "
                           "blocked)", [f"blocked {b}" for b in blocked], data, elapsed)
    if touched or overflow:
        rel = {f.path: f.rel for f in guard.files.values()} | {f.real: f.rel for f in guard.files.values()}
        return CheckResult(name, FAIL, "the kernel saw sealed hold-out files opened or read while the baseline suite "
                           "ran (native code, a subprocess or another process; the audit hook cannot see these)",
                           [f"{rel.get(p, p)}: {', '.join(kinds)}" for p, kinds in touched.items()]
                           + (["inotify queue overflowed: accesses may have gone unrecorded"] if overflow else []),
                           data, elapsed)
    if proc.returncode == 0 and not passed:     # e.g. --collect-only, or every test skipped: nothing was checked
        return CheckResult(name, FAIL, f"baseline suite ran no passing test (pytest exit 0: {summary}); a green "
                           "baseline needs at least one test that ran and passed", tail, data, elapsed)
    if proc.returncode == 0 and partial:        # green, but a native or subprocess read could have gone unseen
        return CheckResult(name, WARN, f"baseline suite green: {summary}; but the sealed-file tripwire is {tripwire}, "
                           "so a read by native code or a subprocess may have gone unrecorded (on Linux, raise "
                           "fs.inotify.max_user_watches)", [], data, elapsed)
    if proc.returncode == 0 and reach:          # green, but a way to the council's keys stayed open for the suite
        return CheckResult(name, WARN, f"baseline suite green: {summary}; but the suite could reach the council's "
                           f"credentials ({len(reach)} way(s))", reach, data, elapsed)
    if proc.returncode == 0:
        return CheckResult(name, PASS, f"baseline suite green: {summary}; sealed-file tripwire {tripwire}"
                           + (f"; {len(withheld)} credential variable(s) withheld from it" if withheld else "")
                           + f"; test process {jailed}", [], data, elapsed)
    return CheckResult(name, FAIL, f"baseline suite not green (exit {proc.returncode}): {summary}", tail, data, elapsed)


# =========================================================================== orchestration


@dataclass
class Stage0Result:
    report: Stage0Report
    guard: HoldoutGuard
    payload: Payload | None = None
    prompts: dict[str, str] = field(default_factory=dict)
    manifest: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.report.passed


def check_holdout_window(bundle: Bundle, *, gate: str) -> CheckResult:
    """The declared hold-out window must span HOLDOUT_DAYS (30) days; WARN at routine, FAIL at other gates."""
    if bundle.holdout_window is None:
        return CheckResult("holdout_window", SKIP, "no holdout_window declared in the bundle")
    days = bundle.holdout_days
    detail = f"{bundle.holdout_window[0]} to {bundle.holdout_window[1]} ({days} days)"
    if days == HOLDOUT_DAYS:
        return CheckResult("holdout_window", PASS, detail)
    return CheckResult("holdout_window", WARN if gate == "routine" else FAIL,
                       f"{detail}: the sealed hold-out must span {HOLDOUT_DAYS} days")


def run_stage0(bundle: Bundle, *, gate: str,
               render_prompts: Callable[[Payload, dict], dict[str, str]] | None = None,
               run_pytest: bool = True, seal_tolerance_ns: int = 0, python: str | None = None,
               council_inputs: dict[str, Path] | None = None) -> Stage0Result:
    """All Stage 0 checks. Never calls a model. Stops reading files as soon as a path-level check fails.

    A pre-flight that cannot complete (a staged file the OS will not read, a sealed hold-out that cannot be listed,
    a bug) has not shown that the run is safe, so it is a violation too: a FAIL ``stage0_error`` check, which ends
    the run like any other, with a BLOCKED READ and ``sys.exit(1)``. Nothing it loaded is kept. (A file that is not
    UTF-8 and a sample DuckDB cannot open fail ``sample_policy``; a failing git is an ``artifact_integrity`` WARN or
    FAIL.)"""
    report = Stage0Report(gate)
    try:
        guard = HoldoutGuard(bundle.holdout, bundle.project_dir)
    except Exception as exc:                                    # noqa: BLE001 - any failure is a violation
        res = Stage0Result(report, HoldoutGuard([], bundle.project_dir))
        report.add(_stage0_error(exc, "while enumerating the sealed hold-out"))
        return res
    res = Stage0Result(report, guard)
    try:
        _stage0_checks(bundle, res, gate=gate, render_prompts=render_prompts, run_pytest=run_pytest,
                       seal_tolerance_ns=seal_tolerance_ns, python=python, council_inputs=council_inputs or {})
    except Exception as exc:                                    # noqa: BLE001 - any failure is a violation
        res.payload, res.prompts = None, {}
        report.add(_stage0_error(exc, f"after {len(report.checks)} check(s)"))
    return res


def _stage0_error(exc: BaseException, where: str) -> CheckResult:
    import traceback
    return CheckResult("stage0_error", FAIL, f"Stage 0 could not complete {where}: {type(exc).__name__}: "
                       f"{str(exc)[:300]} (fail closed: nothing was sent)",
                       traceback.format_exception_only(type(exc), exc)[-1:])


def _stage0_checks(bundle: Bundle, res: Stage0Result, *, gate: str,
                   render_prompts: Callable[[Payload, dict], dict[str, str]] | None, run_pytest: bool,
                   seal_tolerance_ns: int, python: str | None, council_inputs: dict[str, Path]) -> None:
    report, guard = res.report, res.guard

    # A. paths only (nothing staged is opened yet)
    for c in check_holdout(guard, gate=gate, seal_file=bundle.holdout_seal, mtime_tolerance_ns=seal_tolerance_ns):
        report.add(c)
    report.add(check_holdout_window(bundle, gate=gate))
    report.add(check_staged_not_sealed(bundle.staged, guard))
    report.add(check_credential_filenames(bundle.staged))
    report.add(check_payload_paths(bundle.staged, bundle.project_dir))
    if council_inputs:
        report.add(check_council_inputs(council_inputs, guard))
    if not report.passed:
        return

    # B. contents (under the armed guard, so even an unforeseen path cannot open a sealed file)
    with guard.armed():
        payload = load_payload(bundle)
        res.payload = payload
        texts = payload.scan_texts()            # samples in full, not only their (clipped) prompt rendering
        report.add(check_payload_content(payload))
        report.add(check_secrets(texts))
        report.add(check_holdout_references(texts, guard))
        integrity, res.manifest = check_integrity(payload, bundle, guard, gate=gate)
        report.add(integrity)
        res.manifest["holdout"] = guard.stat_record() if guard.patterns else None
        res.manifest["holdout_summary"] = guard.summary()
        if bundle.pytest_args is not None and run_pytest and not report.passed:
            report.add(CheckResult("baseline_pytest", SKIP, "not run: an earlier Stage 0 check failed"))
        elif bundle.pytest_args is not None and run_pytest:
            report.add(run_baseline_pytest(bundle.project_dir, bundle.pytest_args, guard,
                                           timeout_s=bundle.pytest_timeout_s, python=python))
        elif gate == "live-deploy":
            report.add(CheckResult("baseline_pytest", FAIL, "live-deploy requires a baseline [pytest] run"))
        else:
            report.add(CheckResult("baseline_pytest", SKIP, "no [pytest] table in the bundle" if bundle.pytest_args
                                   is None else "skipped on request"))
        if not report.passed or render_prompts is None:
            return

        # C. the exact prompt payloads that would leave this machine
        res.prompts = render_prompts(payload, res.manifest)
        report.add(check_prompt_sizes(res.prompts))
        report.add(check_secrets(res.prompts, "prompt_secret_scan"))
        report.add(check_holdout_references(res.prompts, guard, "prompt_holdout_scan"))


def enforce(result: Stage0Result, say: Callable[[str], None] = print) -> None:
    """COUNCIL_SPEC section 2: hard-abort with ``sys.exit(1)`` on any Stage 0 violation."""
    if result.report.passed:
        return
    say("STAGE 0 VIOLATION: aborting before any model call (exit 1)")
    for c in result.report.violations:
        say(f"  [{c.status}] {c.name}: {c.detail}")
        for f in c.findings[:20]:
            say(f"      - {f}")
    sys.exit(1)


def scan_outbound(texts: dict[str, str], guard: HoldoutGuard) -> list[str]:
    """Re-scan a payload about to leave the machine (e.g. the escalation request)."""
    return ([str(f) for label, text in texts.items() for f in scan_text(text, label)]
            + [h for label, text in texts.items() for h in guard.scan_text(text, label)])
