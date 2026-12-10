"""Read-only DuckDB sandbox for ``reproduction_sql_or_py`` snippets.

Every connection the council hands to untrusted code is opened
``read_only=True`` with ``memory_limit='2GB'`` and ``threads=1``. Extension
auto-install and auto-load are off, file access is limited to the bundle's
declared data directories (``allowed_directories``), then
``enable_external_access=false``, and finally ``lock_configuration=true`` so a
snippet cannot ``SET`` its way out. The sealed hold-out may never sit under an
allowed directory: the constructor refuses that configuration.

SQL snippets must be exactly one ``SELECT`` (checked with DuckDB's own parser
via ``extract_statements``). Python snippets run in a separate interpreter
(``-I`` isolated mode) with a scrubbed environment, a fresh temporary working
directory, and these OS limits: RLIMIT_AS, RLIMIT_CPU, RLIMIT_FSIZE=0 (no file
content can be written), RLIMIT_NOFILE. Two in-process layers sit on top:

* a static AST policy: allow-listed imports only, no dunder or private
  attributes, no ``open``/``eval``/``exec``/``getattr``-style builtins;
* a PEP 578 audit hook, which cannot be removed once installed: it denies
  write-mode opens, any access to sealed paths, subprocess/exec/fork, sockets
  and ctypes.

This is defence in depth for model-written snippets, not a hostile-code
jail. On Colab the VM is the outer boundary.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator

SANDBOX_MEMORY_LIMIT = "2GB"
SANDBOX_THREADS = 1
RESULT_SENTINEL = "__COUNCIL_RESULT__"

ALLOWED_IMPORT_ROOTS = frozenset({
    "math", "statistics", "json", "numpy", "datetime", "decimal", "fractions", "itertools", "functools",
    "collections", "operator", "re", "random", "typing", "dataclasses", "bisect", "heapq",
})
BANNED_NAMES = frozenset({
    "open", "eval", "exec", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "input", "breakpoint", "exit", "quit", "help", "memoryview", "__builtins__", "__loader__",
    "__spec__", "duckdb",
})
BANNED_ATTRS = frozenset({
    "ctypeslib", "tofile", "fromfile", "memmap", "savetxt", "loadtxt", "genfromtxt", "DataSource",
    "system", "popen", "connect",
})


class SandboxPolicyError(ValueError):
    """Snippet rejected before execution."""


@dataclass
class SandboxResult:
    ok: bool
    language: str
    value: float | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    error: str | None = None
    elapsed_s: float = 0.0
    expected: float | None = None
    tolerance: float | None = None
    matched: bool | None = None  # None when no expectation was declared
    stdout: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _scalar(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float, Decimal)):
        f = float(v)
        return f if math.isfinite(f) else None
    try:  # numpy scalars
        import numpy as np

        if isinstance(v, np.generic):
            f = float(v)
            return f if math.isfinite(f) else None
    except ImportError:  # pragma: no cover
        pass
    return None


def compare(value: float | None, expected: float | None, tolerance: float | None) -> bool | None:
    if expected is None:
        return None
    if value is None or not math.isfinite(value):
        return False
    return abs(value - expected) <= (tolerance or 0.0) + 1e-12 * max(1.0, abs(expected))


def _jsonable(v: Any) -> Any:
    if isinstance(v, (str, int, bool)) or v is None:
        return v
    if isinstance(v, (float, Decimal)):
        f = float(v)
        return f if math.isfinite(f) else str(f)
    return str(v)


# --------------------------------------------------------------------------- python policy


def check_python_policy(code: str) -> None:
    """Static policy for Python snippets. Raises SandboxPolicyError on violation."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxPolicyError(f"syntax error: {exc.msg} (line {exc.lineno})") from exc
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if isinstance(node, ast.ImportFrom) and node.level:
                raise SandboxPolicyError("relative imports are not allowed")
            for full in names:
                parts = full.split(".")
                if parts[0] not in ALLOWED_IMPORT_ROOTS or any(p in BANNED_ATTRS or p.startswith("_") for p in parts):
                    raise SandboxPolicyError(f"import of {full!r} is not allowed")
            if isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name == "*" or a.name.startswith("_") or a.name in BANNED_ATTRS:
                        raise SandboxPolicyError(f"from-import of {a.name!r} is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in BANNED_ATTRS:
                raise SandboxPolicyError(f"attribute {node.attr!r} is not allowed")
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES or (node.id.startswith("__") and node.id.endswith("__")):
                raise SandboxPolicyError(f"name {node.id!r} is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise SandboxPolicyError("global/nonlocal statements are not allowed")


# The child-process harness. It reads one JSON payload on stdin, opens the locked read-only
# connection, installs the (irremovable) audit hook, then executes the snippet with restricted builtins.
_HARNESS = r'''
import builtins, json, math, os, signal, sys
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
payload = json.loads(sys.stdin.read())
import numpy as np
import duckdb

def _lock(con, dirs):
    if dirs:
        con.execute("SET allowed_directories = ?", [dirs])
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")

con = duckdb.connect(payload["database"], read_only=True, config={
    "memory_limit": payload["memory_limit"], "threads": payload["threads"],
    "autoinstall_known_extensions": False, "autoload_known_extensions": False})
_lock(con, payload["data_dirs"])

DENIED = [os.path.realpath(p) for p in payload["denied_paths"]]
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
# Note: "compile" is NOT blocked here: lazily imported library modules compile from source when no
# bytecode cache exists. The static policy already forbids compile/eval/exec in the snippet itself.
BLOCKED_PREFIXES = ("subprocess.", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
                    "pty.", "socket.", "ctypes.", "os.system", "os.kill", "os.remove", "os.unlink",
                    "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.truncate",
                    "os.symlink", "os.link", "os.utime", "shutil.", "webbrowser.", "urllib.", "http.",
                    "sys.addaudithook", "sys.settrace", "sys.setprofile")

def _denied_path(p):
    try:
        rp = os.path.realpath(os.fsdecode(p))
    except Exception:
        return False
    return any(rp == d or rp.startswith(d + os.sep) for d in DENIED)

def _hook(event, args):
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        if isinstance(path, (str, bytes, os.PathLike)) and _denied_path(path):
            raise PermissionError("sandbox: sealed hold-out path")
        if isinstance(mode, str) and any(c in mode for c in "wax+"):
            raise PermissionError("sandbox: write access denied")
        if isinstance(flags, int) and flags & WRITE_FLAGS:
            raise PermissionError("sandbox: write access denied")
    elif event in ("os.listdir", "os.scandir") and args and _denied_path(args[0]):
        raise PermissionError("sandbox: sealed hold-out path")
    elif event.startswith(BLOCKED_PREFIXES) or event == "import" and args and str(args[0]).split(".")[0] in (
            "subprocess", "socket", "ctypes", "multiprocessing", "pty", "shutil", "urllib", "http", "ssl",
            "asyncio", "pickle", "marshal", "tempfile", "glob"):
        raise PermissionError(f"sandbox: {event} denied")

ALLOWED = set(payload["allowed_imports"])
_real_import = builtins.__import__
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED:
        raise ImportError(f"sandbox: import of {name!r} is not allowed")
    return _real_import(name, globals, locals, fromlist, level)

safe_builtins = {k: v for k, v in vars(builtins).items() if k not in set(payload["banned_names"])}
safe_builtins["__import__"] = _safe_import
code = compile(payload["code"], "<reproduction>", "exec")
sys.addaudithook(_hook)
ns = {"__builtins__": safe_builtins, "con": con, "np": np, "math": math, "result": None}
import io
_buf = io.StringIO()
_stdout, sys.stdout = sys.stdout, _buf
status = {"ok": True}
try:
    exec(code, ns)
except BaseException as exc:
    status = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
finally:
    sys.stdout = _stdout
res = ns.get("result")
try:
    import numpy as _np
    if isinstance(res, _np.generic):
        res = res.item()
except Exception:
    pass
if status["ok"]:
    if isinstance(res, bool) or not isinstance(res, (int, float)) or not math.isfinite(float(res)):
        status = {"ok": False, "error": f"`result` must be a finite number, got {type(res).__name__}"}
    else:
        status["value"] = float(res)
status["stdout"] = _buf.getvalue()[-4000:]
sys.stdout.write("\n" + payload["sentinel"] + json.dumps(status) + "\n")
sys.stdout.flush()
'''


# --------------------------------------------------------------------------- sandbox


@dataclass
class SandboxConfig:
    database: Path
    data_dirs: tuple[Path, ...] = ()
    denied_paths: tuple[Path, ...] = ()
    memory_limit: str = SANDBOX_MEMORY_LIMIT
    threads: int = SANDBOX_THREADS
    timeout_s: float = 120.0
    max_rows: int = 50
    python_address_space_bytes: int = 8 * 1024**3
    python_executable: str = field(default_factory=lambda: sys.executable)


_DB_LOCKS: dict[str, threading.RLock] = {}
_DB_LOCKS_GUARD = threading.Lock()


def _db_lock(path: Path) -> threading.RLock:
    with _DB_LOCKS_GUARD:
        return _DB_LOCKS.setdefault(str(path), threading.RLock())


class DuckDBSandbox:
    def __init__(self, config: SandboxConfig):
        self.config = config
        self.database = Path(config.database).resolve()
        if not self.database.is_file():
            raise FileNotFoundError(f"sandbox database not found: {self.database}")
        self.data_dirs = tuple(Path(d).resolve() for d in config.data_dirs)
        self.denied = tuple(Path(d).resolve() for d in config.denied_paths)
        for d in self.denied:
            for a in self.data_dirs:
                if d == a or a in d.parents or d in a.parents:
                    raise SandboxPolicyError(
                        f"sealed path {d.name!r} overlaps allowed data directory {a.name!r}; refusing to start")
            if d == self.database or d in self.database.parents:
                raise SandboxPolicyError("the sandbox database lives inside the sealed hold-out; refusing to start")

    # -- connections ------------------------------------------------------------------------
    @contextmanager
    def connection(self) -> Iterator[Any]:
        """A locked, read-only connection. In-process use is serialized per database file: DuckDB shares one
        database instance (and its settings) between connections to the same file, so concurrent threads
        would otherwise race on the configuration lock."""
        import duckdb

        with _db_lock(self.database):
            con = duckdb.connect(str(self.database), read_only=True, config={
                "memory_limit": self.config.memory_limit,
                "threads": self.config.threads,
                "autoinstall_known_extensions": False,
                "autoload_known_extensions": False,
            })
            try:
                allowed = [str(d) + os.sep for d in self.data_dirs]
                if con.execute("SELECT current_setting('lock_configuration')").fetchone()[0]:
                    # Instance already locked by another live connection: accept it only if it is ours.
                    ext, dirs = con.execute("SELECT current_setting('enable_external_access'), "
                                            "current_setting('allowed_directories')").fetchone()
                    if ext or sorted(dirs or []) != sorted(allowed):
                        raise SandboxPolicyError("database instance is already open with a different configuration")
                else:
                    if allowed:
                        con.execute("SET allowed_directories = ?", [allowed])
                    con.execute("SET enable_external_access = false")
                    con.execute("SET lock_configuration = true")
                yield con
            finally:
                con.close()

    def settings(self) -> dict[str, Any]:
        with self.connection() as con:
            row = con.execute(
                "SELECT current_setting('access_mode'), current_setting('memory_limit'), current_setting('threads'), "
                "current_setting('enable_external_access'), current_setting('lock_configuration'), "
                "current_setting('autoload_known_extensions'), current_setting('autoinstall_known_extensions')"
            ).fetchone()
        keys = ("access_mode", "memory_limit", "threads", "enable_external_access", "lock_configuration",
                "autoload_known_extensions", "autoinstall_known_extensions")
        return dict(zip(keys, row, strict=True))

    def query(self, sql: str, params: list | None = None) -> list[tuple]:
        """Trusted internal query (council's own SQL) on the same locked read-only connection."""
        with self.connection() as con:
            return con.execute(sql, params or []).fetchall()

    def describe(self, sample_rows: int = 3) -> str:
        """Schema summary for the review packet: tables/views, columns, row counts, a few sample rows."""
        lines: list[str] = []
        with self.connection() as con:
            objs = con.execute(
                "SELECT table_name, table_type FROM information_schema.tables "
                "WHERE table_schema = 'main' ORDER BY table_name").fetchall()
            for name, kind in objs:
                cols = con.execute(
                    "SELECT column_name, data_type FROM information_schema.columns WHERE table_schema='main' "
                    "AND table_name = ? ORDER BY ordinal_position", [name]).fetchall()
                n = con.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
                kind_s = "VIEW" if "VIEW" in kind.upper() else "TABLE"
                lines.append(f"{kind_s} {name} ({n} rows): " + ", ".join(f"{c} {t}" for c, t in cols))
                if sample_rows:
                    for r in con.execute(f'SELECT * FROM "{name}" LIMIT {int(sample_rows)}').fetchall():
                        lines.append("    " + json.dumps([_jsonable(v) for v in r]))
        return "\n".join(lines)

    # -- policy -------------------------------------------------------------------------------
    def _check_paths(self, code: str) -> None:
        for d in self.denied:
            needles = {str(d), d.as_posix()}
            if any(n in code for n in needles) or re.search(rf"(?<![\w-]){re.escape(d.name)}(?![\w-])", code):
                raise SandboxPolicyError(f"snippet references the sealed hold-out ({d.name!r})")

    # -- execution ----------------------------------------------------------------------------
    def run_sql(self, sql: str, *, expected: float | None = None, tolerance: float | None = None) -> SandboxResult:
        import duckdb

        t0 = time.monotonic()
        res = SandboxResult(ok=False, language="sql", expected=expected, tolerance=tolerance)
        try:
            self._check_paths(sql)
            with self.connection() as con:
                stmts = con.extract_statements(sql)
                if len(stmts) != 1:
                    raise SandboxPolicyError(f"exactly one SQL statement is allowed (got {len(stmts)})")
                if stmts[0].type != duckdb.StatementType.SELECT:
                    raise SandboxPolicyError(f"only SELECT statements are allowed (got {stmts[0].type.name})")
                timer = threading.Timer(self.config.timeout_s, con.interrupt)
                timer.start()
                try:
                    cur = con.execute(sql)
                    res.columns = [d[0] for d in (cur.description or [])]
                    rows = cur.fetchmany(self.config.max_rows + 1)
                finally:
                    timer.cancel()
            res.rows = [[_jsonable(v) for v in r] for r in rows[: self.config.max_rows]]
            if not rows or not rows[0]:
                raise SandboxPolicyError("query returned no rows; a scalar result is required")
            res.value = _scalar(rows[0][0])
            if res.value is None and expected is not None:
                raise SandboxPolicyError(f"first column of first row is not a finite number: {rows[0][0]!r}")
            res.ok = True
        except SandboxPolicyError as exc:
            res.error = f"policy: {exc}"
        except Exception as exc:  # duckdb errors, interrupts
            res.error = f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"
        res.elapsed_s = time.monotonic() - t0
        res.matched = compare(res.value, expected, tolerance) if res.ok else (None if expected is None else False)
        return res

    def _rlimits(self):  # runs in the child between fork and exec
        import resource

        cpu = int(self.config.timeout_s) + 5
        for lim, val in ((resource.RLIMIT_AS, self.config.python_address_space_bytes),
                         (resource.RLIMIT_CPU, cpu),
                         (resource.RLIMIT_FSIZE, 0),
                         (resource.RLIMIT_NOFILE, 256)):
            try:
                resource.setrlimit(lim, (val, val))
            except (ValueError, OSError):  # pragma: no cover - platform dependent
                pass
        os.setsid()

    def run_python(self, code: str, *, expected: float | None = None, tolerance: float | None = None) -> SandboxResult:
        t0 = time.monotonic()
        res = SandboxResult(ok=False, language="python", expected=expected, tolerance=tolerance)
        try:
            self._check_paths(code)
            check_python_policy(code)
        except SandboxPolicyError as exc:
            res.error = f"policy: {exc}"
            res.matched = None if expected is None else False
            res.elapsed_s = time.monotonic() - t0
            return res
        payload = {
            "code": code, "database": str(self.database), "data_dirs": [str(d) + os.sep for d in self.data_dirs],
            "denied_paths": [str(d) for d in self.denied], "memory_limit": self.config.memory_limit,
            "threads": self.config.threads, "allowed_imports": sorted(ALLOWED_IMPORT_ROOTS),
            "banned_names": sorted(BANNED_NAMES - {"__builtins__", "__loader__", "__spec__"}),
            "sentinel": RESULT_SENTINEL,
        }
        env = {
            "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
        }
        with tempfile.TemporaryDirectory(prefix="council-sbx-") as tmp:
            harness = Path(tmp) / "harness.py"
            harness.write_text(_HARNESS, encoding="utf-8")
            os.chmod(harness, 0o400)
            env["HOME"] = tmp
            try:
                proc = subprocess.run(
                    [self.config.python_executable, "-I", "-B", str(harness)],
                    input=json.dumps(payload), capture_output=True, text=True, cwd=tmp, env=env,
                    timeout=self.config.timeout_s, preexec_fn=self._rlimits,
                )
            except subprocess.TimeoutExpired:
                res.error = f"timeout after {self.config.timeout_s:.0f}s"
                res.matched = None if expected is None else False
                res.elapsed_s = time.monotonic() - t0
                return res
        status = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(RESULT_SENTINEL):
                status = json.loads(line[len(RESULT_SENTINEL):])
                break
        if status is None:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["no output"]
            res.error = f"sandbox process failed (exit {proc.returncode}): {tail[0][:300]}"
        elif not status.get("ok"):
            res.error = status.get("error", "unknown error")[:500]
            res.stdout = status.get("stdout", "")
        else:
            res.ok = True
            res.value = float(status["value"])
            res.stdout = status.get("stdout", "")
        res.elapsed_s = time.monotonic() - t0
        res.matched = compare(res.value, expected, tolerance) if res.ok else (None if expected is None else False)
        return res

    def run(self, reproduction: Any) -> SandboxResult:
        """Execute a schemas.Reproduction (or an equivalent dict)."""
        r = reproduction if isinstance(reproduction, dict) else reproduction.model_dump()
        lang = r["language"]
        if lang == "sql":
            return self.run_sql(r["code"], expected=r.get("expected"), tolerance=r.get("tolerance"))
        if lang == "python":
            return self.run_python(r["code"], expected=r.get("expected"), tolerance=r.get("tolerance"))
        return SandboxResult(ok=False, language="none", error="no executable reproduction supplied")
