"""Clean-room DuckDB sandbox for ``reproduction_sql_or_py`` snippets (COUNCIL_SPEC section 3).

Every non-empty snippet runs in its own subprocess (``python -I``, scrubbed environment, fresh temporary
directory, its own process group) against a **read-only** DuckDB connection configured with
``SET memory_limit='2GB'; SET threads=1;``, with a hard **15-second** wall-clock timeout. The connection's own
catalog is an empty database file opened ``read_only=True``; the bundle's <=100-row samples are ATTACHed
``READ_ONLY`` under their aliases; then external access is disabled (no ``read_parquet``, ``COPY``, ``ATTACH`` or
HTTP) and the configuration is locked so a snippet cannot ``SET`` its way out. The snippet's stdout and stderr
are captured and returned with the outcome, so they can be attached to the escalation payload as execution
proofs.

Outcome convention (how a claim becomes VERIFIED or falsified). Only an explicit boolean decides:

* SQL (exactly one SELECT): the first column of the first row must be a BOOLEAN. TRUE -> ``confirmed``,
  FALSE -> ``falsified``. NULL, a number, a string or no rows proves nothing (``error``).
* Python: the snippet gets ``con`` (the read-only connection), ``np`` and ``math``. If it sets ``result``, that
  must be a ``bool`` (or ``numpy.bool_``). If it does not, a run in which at least one ``assert`` executed and
  passed confirms, an ``AssertionError`` falsifies, and a run that checked nothing proves nothing.
* Anything else (syntax error, policy violation, timeout, crash) is ``error``/``timeout``/``blocked``.

Isolation. Before DuckDB starts (its I/O threads inherit what the main thread has), the child jails itself
with :mod:`council.jail`: no capabilities, a Landlock ruleset that lets it read only the Python runtime and the
samples and write only its temporary directory (a sealed hold-out file inside a readable tree stays unreadable;
nothing is executable; no TCP), and a seccomp filter against sockets, exec, leaving the process group and
signalling other processes. That jail is what holds when a snippet reaches ``ctypes`` or a fresh ``duckdb``
connection through ``sys.modules``. Python snippets run only when Landlock is in force; elsewhere they are
``blocked`` and SQL, which runs on the locked connection, still works. In front of the jail, Python snippets
pass a static AST policy (allow-listed imports; no dunder, whether named, defined, bound by a pattern or spelled
in a string; no ``open``/``eval``/``exec``; no frame, introspection or raw-memory attribute, read directly or
through a class pattern) and run under a PEP 578 audit hook that denies writes, subprocesses, sockets, any
sealed hold-out path, frame getters and dynamic code (every ``exec`` and ``compile`` except the snippet's own and
the modules the import system loads); OS limits cap CPU time, address space and file writes (RLIMIT_FSIZE=0).
The parent keeps at most 1 MB of each output stream, accepts exactly one result line carrying a per-run nonce
from a child that exited cleanly, and withholds any output that matches the outbound secret / hold-out scan,
whatever status the child reported. The policy and the hook close the known routes from a snippet to the
harness's own state (the nonce, the result line); they do not make CPython a security boundary, and a hostile
snippet that corrupted the interpreter's memory could still misreport its own result. The kernel jail is what
contains it, and every proof travels with its code.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import jail
from .proc import run_group

SANDBOX_MEMORY_LIMIT = "2GB"
SANDBOX_THREADS = 1
SANDBOX_TIMEOUT_S = 15.0
RESULT_SENTINEL = "__COUNCIL_SANDBOX_RESULT__"
MAX_CAPTURE = 8_000
MAX_ROWS = 20
MAX_OUTPUT_BYTES = 1_000_000            # per stream, kept from the end: the result line is written last
# Read-only paths DuckDB consults while it opens a database: cgroup limits, online CPUs, the local time zone.
DUCKDB_RUNTIME_READ_DIRS = ("/sys/fs/cgroup", "/sys/devices/system/cpu", "/usr/share/zoneinfo")
DUCKDB_RUNTIME_READ_FILES = ("/proc/self/cgroup", "/etc/localtime")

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
    "system", "popen", "connect", "load", "save", "savez", "savez_compressed",
    # routes to already-imported modules (typing.sys.modules["ctypes"], operator.attrgetter("sys")(typing))
    "sys", "modules", "builtins", "os", "environ", "getenv", "attrgetter", "methodcaller",
    # frames, which lead to the harness's own globals (a generator's gi_frame.f_back.f_back.f_globals)
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await", "cr_origin", "ag_frame", "ag_code",
    "ag_await", "tb_frame", "tb_next", "f_back", "f_globals", "f_locals", "f_builtins", "f_code", "f_trace",
    # introspection modules an allowed module carries as an attribute (dataclasses.inspect.getmembers)
    "inspect", "gc", "types", "importlib", "traceback", "linecache", "weakref", "copyreg",
    # functions that evaluate strings as Python (a string annotation is code to typing.get_type_hints)
    "get_type_hints", "singledispatch", "singledispatchmethod", "ForwardRef", "evaluate_forward_ref",
    # raw memory: an array over any address, an object's address, a metaclass to build one with
    "as_strided", "DummyArray", "ctypes", "ABCMeta",
    # deserializers that call what the data names (a pickle can set the harness's globals)
    "pickle", "marshal", "shelve", "Unpickler",
})
# A dunder spelled inside a string: '{0.__globals__}'.format(f), {"__array_interface__": ...}
_DUNDER_TEXT = re.compile(r"__\w+__")
STATUSES = ("confirmed", "falsified", "error", "timeout", "blocked", "skipped")


class SandboxPolicyError(ValueError):
    """Snippet rejected before execution."""


@dataclass
class SnippetResult:
    status: str                      # confirmed | falsified | error | timeout | blocked | skipped | not_run
    language: str                    # sql | python | none
    detail: str = ""
    value: str | None = None         # repr of the deciding value
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    elapsed_s: float = 0.0
    settings: dict[str, Any] = field(default_factory=dict)
    code_sha256: str = ""

    @property
    def decisive(self) -> bool:
        return self.status in ("confirmed", "falsified")

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- language & policy

_FENCED = re.compile(r"^```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)\n?```\s*$", re.S)


def detect_language(snippet: str) -> tuple[str, str]:
    """('sql' | 'python', code). Fences and a leading ``-- sql`` / ``# python`` marker decide; otherwise code
    that parses as Python is Python and everything else is SQL."""
    code = snippet.strip()
    hint = ""
    m = _FENCED.match(code)
    if m:
        hint, code = m.group(1).lower(), m.group(2).strip()
    first = code.splitlines()[0].strip().lower() if code else ""
    if hint in ("sql", "duckdb") or re.match(r"^--\s*(sql|duckdb)\b", first):
        return "sql", code
    if hint in ("python", "py", "python3") or re.match(r"^#\s*(python|py)\b", first):
        return "python", code
    try:
        ast.parse(code)
        return "python", code
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return "sql", code


def check_python_policy(code: str) -> None:
    """Static policy for Python snippets. Raises SandboxPolicyError on violation."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxPolicyError(f"syntax error: {exc.msg} (line {exc.lineno})") from exc
    except (ValueError, RecursionError, MemoryError) as exc:
        raise SandboxPolicyError(f"unparseable snippet: {type(exc).__name__}") from exc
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
        elif isinstance(node, ast.MatchClass):         # case object(gi_frame=f) reads the attribute too
            for attr in node.kwd_attrs:
                if attr.startswith("_") or attr in BANNED_ATTRS:
                    raise SandboxPolicyError(f"attribute {attr!r} is not allowed (in a class pattern)")
        elif isinstance(node, ast.Name):
            _check_bound_name(node.id)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise SandboxPolicyError("global/nonlocal statements are not allowed")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            text = node.value if isinstance(node.value, str) else node.value.decode("latin-1")
            m = _DUNDER_TEXT.search(text)
            if m:
                raise SandboxPolicyError(f"a string spelling the dunder {m.group(0)!r} is not allowed")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.MatchMapping)):
            _check_bound_name(node.rest if isinstance(node, ast.MatchMapping) else node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar, ast.ExceptHandler)):
            _check_bound_name(node.name)
        elif isinstance(node, ast.arg):
            _check_bound_name(node.arg)
        elif isinstance(node, ast.alias):
            _check_bound_name(node.asname)


def _check_bound_name(name: str | None) -> None:
    """A name the snippet reads or binds (a variable, a ``def``/``class``, a ``case ... as`` capture, a parameter,
    an ``import ... as`` alias): neither a banned builtin nor a dunder (a class defining ``__array_interface__``
    hands numpy a raw address)."""
    if name and (name in BANNED_NAMES or (name.startswith("__") and name.endswith("__"))):
        raise SandboxPolicyError(f"name {name!r} is not allowed")


# --------------------------------------------------------------------------- child harness

_HARNESS = r'''
import ast, builtins, io, json, math, os, signal, sys
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
P = json.loads(sys.stdin.read())
_real_stdout = sys.stdout
def _emit(status):
    _real_stdout.write("\n" + P["sentinel"] + json.dumps(status, default=str) + "\n")
    _real_stdout.flush()
import numpy as np
import duckdb

# The kernel jail closes before DuckDB opens anything: its I/O threads then start inside it.
JAIL = {"landlock": 0}
JAIL_TEXT = "kernel jail turned off"
if P["jail"]["enabled"]:
    _jail = {"__name__": "council_jail"}
    try:
        exec(compile(P["jail"]["source"], P["jail"]["filename"], "exec"), _jail)
        JAIL = _jail["apply"](
            read=_jail["runtime_read_roots"]([np, duckdb]) + P["jail"]["read"],
            read_files=P["jail"]["read_files"], write=P["jail"]["write"], sealed=P["denied"],
            sealed_roots=P["denied_roots"], sealed_regexes=P["denied_patterns"])
        JAIL_TEXT = _jail["describe"](JAIL)
    except Exception as exc:
        JAIL = {"landlock": 0}
        JAIL_TEXT = "kernel jail failed: %s: %s" % (type(exc).__name__, exc)
    del _jail
if P["language"] == "python" and not JAIL.get("landlock"):
    _emit({"status": "blocked", "settings": {"jail": JAIL_TEXT},
           "detail": "Python snippets run only inside the Landlock jail, which is not in force here (%s); "
                     "write the check as one SQL SELECT whose first column is a BOOLEAN" % JAIL_TEXT})
    sys.exit(0)

def _connect():
    con = duckdb.connect(P["main_db"], read_only=True, config={
        "threads": int(P["threads"]), "memory_limit": P["memory_limit"],
        "autoinstall_known_extensions": False, "autoload_known_extensions": False})
    con.execute("SET memory_limit='" + P["memory_limit"] + "'")
    con.execute("SET threads=" + str(int(P["threads"])))
    for alias, path in P["samples"]:
        con.execute("ATTACH '" + path.replace("'", "''") + "' AS \"" + alias + "\" (READ_ONLY)")
    if P["samples"]:
        con.execute('USE "' + P["samples"][0][0] + '"')
        con.execute("SET search_path = '" + ",".join(a for a, _ in P["samples"]) + "'")
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con

try:
    con = _connect()
    row = con.execute(
        "SELECT current_setting('memory_limit'), current_setting('threads'), current_setting('access_mode'), "
        "current_setting('enable_external_access'), current_setting('lock_configuration')").fetchone()
    SETTINGS = dict(zip(["memory_limit", "threads", "access_mode", "enable_external_access",
                         "lock_configuration"], row))
    SETTINGS["jail"] = JAIL_TEXT
except Exception as exc:
    _emit({"status": "error", "settings": {"jail": JAIL_TEXT},
           "detail": "sandbox setup failed: %s: %s" % (type(exc).__name__, exc)})
    sys.exit(0)

def _jsonable(v):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    return str(v)

def _verdict(v):
    """True / False for an explicit boolean; None for anything else (NULL, numbers, strings, arrays)."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return None

def _repr(v):
    try:
        return repr(v)[:200]
    except Exception:
        return "<%s>" % type(v).__name__

DENIED = set(P["denied"])
DENIED_INO = {tuple(i) for i in P["denied_inodes"]}
import re as _re
DENIED_RX = [_re.compile(p) for p in P["denied_patterns"]]
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
BLOCKED_PREFIXES = ("subprocess.", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
                    "pty.", "socket.", "ctypes.", "os.system", "os.kill", "os.remove", "os.unlink",
                    "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.truncate",
                    "os.symlink", "os.link", "os.utime", "shutil.", "webbrowser.", "urllib.", "http.",
                    "resource.setrlimit", "mmap.")
# Matched exactly: as prefixes they would also catch harmless events (sys._getframemodulename, which
# collections.namedtuple raises whenever library code builds a namedtuple class).
BLOCKED_EVENTS = frozenset(("sys.addaudithook", "sys.settrace", "sys.setprofile", "sys._getframe",
                            "sys._current_frames", "code.__new__"))
# Frames lead to the harness's globals: reading a generator's, coroutine's or traceback's frame is denied.
FRAME_GETTERS = frozenset(("gi_frame", "cr_frame", "ag_frame", "tb_frame"))
_SNIPPET = [None]     # the snippet's own code object: the one exec allowed outside the import system
DYNAMIC = ("sandbox: dynamic code denied (eval, exec, compile, string annotations, namedtuple and dataclass "
           "construction)")
import threading
_WALKING = set()      # threads inside _importing(): their own audit events are not policed

def _importing():
    """True when the code being executed or compiled is a module the import system is loading (a module may
    build namedtuples and dataclasses as it loads), with no snippet frame between it and the import system: a
    snippet function called during an import gets no exemption."""
    tid = threading.get_ident()
    _WALKING.add(tid)
    try:
        f = sys._getframe(2)
        while f is not None:
            name = f.f_code.co_filename
            if name == "<reproduction>":
                return False
            if name.startswith("<frozen importlib._bootstrap"):
                return True
            f = f.f_back
        return False
    finally:
        _WALKING.discard(tid)
BLOCKED_MODULES = ("subprocess", "socket", "ctypes", "multiprocessing", "pty", "shutil", "urllib", "http", "ssl",
                   "asyncio", "pickle", "marshal", "tempfile", "glob", "_posixsubprocess", "_ctypes", "_socket",
                   "_multiprocessing", "resource", "mmap", "fcntl", "signal", "posix")

def _denied(p):
    try:
        a = os.path.abspath(os.fsdecode(p))
        r = os.path.realpath(a)
        if any(x in DENIED or any(rx.match(x) for rx in DENIED_RX) for x in (a, r)):
            return True
        try:
            st = os.stat(a)
        except OSError:
            return False
        return (st.st_dev, st.st_ino) in DENIED_INO     # a hard link to a sealed file
    except Exception:
        return True                                      # undecidable: fail closed

def _hook(event, args):
    if _WALKING and threading.get_ident() in _WALKING:
        return
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        if isinstance(path, (str, bytes, os.PathLike)) and _denied(path):
            raise PermissionError("sandbox: sealed hold-out path")
        if isinstance(mode, str) and any(c in mode for c in "wax+"):
            raise PermissionError("sandbox: write access denied")
        if isinstance(flags, int) and flags & WRITE_FLAGS:
            raise PermissionError("sandbox: write access denied")
    elif (event in ("os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes, os.PathLike))
          and _denied(args[0])):
        raise PermissionError("sandbox: sealed hold-out path")
    elif event == "object.__getattr__" and len(args) > 1 and args[1] in FRAME_GETTERS:
        raise PermissionError("sandbox: frame access denied (%s)" % args[1])
    elif event in ("exec", "compile"):
        if event == "exec" and args and _SNIPPET[0] is not None and args[0] is _SNIPPET[0]:
            return
        if not _importing():
            raise PermissionError(DYNAMIC)
    elif event in BLOCKED_EVENTS or event.startswith(BLOCKED_PREFIXES) or (
            event == "import" and args and str(args[0]).split(".")[0] in BLOCKED_MODULES):
        raise PermissionError("sandbox: %s denied" % event)

out = {"settings": SETTINGS}

class _Tee(io.TextIOBase):
    """The snippet's stdout or stderr: kept for the result, and passed on to the real pipe as it is written, so a
    snippet killed at the time limit still leaves what it printed for the parent to attach."""
    def __init__(self, real):
        self._buf, self._real = io.StringIO(), real
    def writable(self):
        return True
    def write(self, s):
        s = str(s)
        self._buf.write(s)
        try:
            self._real.write(s)
            self._real.flush()
        except Exception:
            pass
        return len(s)
    def getvalue(self):
        return self._buf.getvalue()

buf_out, buf_err = _Tee(_real_stdout), _Tee(sys.stderr)

if P["language"] == "sql":
    try:
        stmts = con.extract_statements(P["code"])
        if len(stmts) != 1:
            raise ValueError("exactly one SQL statement is allowed (got %d)" % len(stmts))
        if stmts[0].type != duckdb.StatementType.SELECT:
            raise ValueError("only a SELECT statement is allowed (got %s)" % stmts[0].type.name)
        sys.addaudithook(_hook)
        cur = con.execute(P["code"])
        cols = [d[0] for d in (cur.description or [])]
        rows = cur.fetchmany(P["max_rows"] + 1)
        out["columns"] = cols
        out["rows"] = [[_jsonable(v) for v in r] for r in rows[:P["max_rows"]]]
        if not rows:
            out.update(status="error", value=None,
                       detail="query returned no rows; return one row whose first column is a BOOLEAN")
        else:
            v = rows[0][0]
            t = _verdict(v)
            if t is None:
                out.update(status="error", value=_repr(_jsonable(v)),
                           detail="first column must be a BOOLEAN (TRUE confirms, FALSE falsifies), got %s"
                           % ("NULL" if v is None else type(v).__name__))
            else:
                out.update(status="confirmed" if t else "falsified", value=repr(t),
                           detail="first column of first row is %s" % ("TRUE" if t else "FALSE"))
    except Exception as exc:
        out.update(status="error", detail="%s: %s" % (type(exc).__name__, (str(exc).splitlines() or [""])[0][:400]))
    _emit(out)
    sys.exit(0)

ALLOWED = set(P["allowed_imports"])
_real_import = builtins.__import__
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED:
        raise ImportError("sandbox: import of %r is not allowed" % name)
    return _real_import(name, globals, locals, fromlist, level)

safe_builtins = {k: v for k, v in vars(builtins).items() if k not in set(P["banned_names"])}
safe_builtins["__import__"] = _safe_import
_UNSET = object()
_ASSERTS = [0]
def _tick():
    _ASSERTS[0] += 1

class _CountAsserts(ast.NodeTransformer):
    """Count asserts that actually run: a snippet that checks nothing must not confirm anything."""
    def visit_Assert(self, node):
        tick = ast.Expr(ast.Call(ast.Name("__council_assert__", ast.Load()), [], []))
        return [ast.copy_location(tick, node), node]

ns = {"__builtins__": safe_builtins, "con": con, "np": np, "math": math, "result": _UNSET,
      "__council_assert__": _tick}
try:
    tree = _CountAsserts().visit(ast.parse(P["code"], "<reproduction>", "exec"))
    code = compile(ast.fix_missing_locations(tree), "<reproduction>", "exec")
except SyntaxError as exc:
    out.update(status="error", detail="SyntaxError: %s (line %s)" % (exc.msg, exc.lineno))
    _emit(out)
    sys.exit(0)
_SNIPPET[0] = code
sys.addaudithook(_hook)
sys.stdout, sys.stderr = buf_out, buf_err
try:
    exec(code, ns)
    res = ns.get("result", _UNSET)
    if res is _UNSET:
        if _ASSERTS[0]:
            out.update(status="confirmed", value=None,
                       detail="ran to completion; %d assert(s) executed and passed" % _ASSERTS[0])
        else:
            out.update(status="error", value=None,
                       detail="nothing was checked: set `result` to a bool or assert the claim")
    else:
        t = _verdict(res)
        if t is None:
            out.update(status="error", value=_repr(res),
                       detail="`result` must be a bool (True confirms, False falsifies), got %s" % type(res).__name__)
        else:
            out.update(status="confirmed" if t else "falsified", value=repr(t), detail="`result` is %s" % t)
except AssertionError as exc:
    out.update(status="falsified", detail="AssertionError: %s" % (str(exc)[:400] or "assertion failed"))
except BaseException as exc:
    try:
        msg = (str(exc).splitlines() or [""])[0][:400]
    except Exception:
        msg = ""
    out.update(status="error", detail="%s: %s" % (type(exc).__name__, msg))
finally:
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
out["stdout"] = buf_out.getvalue()[-P["max_capture"]:]
out["stderr"] = buf_err.getvalue()[-P["max_capture"]:]
_emit(out)
'''

_JAIL_SOURCE: str | None = None


def _jail_source() -> str:
    global _JAIL_SOURCE
    if _JAIL_SOURCE is None:
        _JAIL_SOURCE = Path(jail.__file__).read_text(encoding="utf-8")
    return _JAIL_SOURCE


# --------------------------------------------------------------------------- sandbox


@dataclass
class SandboxConfig:
    samples: list[tuple[str, Path]] = field(default_factory=list)   # (alias, path) attached READ_ONLY
    denied_paths: tuple[str, ...] = ()                                # sealed files (abs and real paths)
    denied_patterns: tuple[str, ...] = ()                             # sealed glob regexes
    denied_roots: tuple[str, ...] = ()                                # literal roots of the sealed globs
    denied_inodes: tuple[tuple[int, int], ...] = ()                   # (st_dev, st_ino): hard links too
    reference_check: Callable[[str, str], list[str]] | None = None    # static hold-out reference scan
    output_check: Callable[[str], list[str]] | None = None            # names of secret / hold-out hits
    memory_limit: str = SANDBOX_MEMORY_LIMIT
    threads: int = SANDBOX_THREADS
    timeout_s: float = SANDBOX_TIMEOUT_S
    max_rows: int = MAX_ROWS
    address_space_bytes: int = 8 * 1024**3
    python_executable: str = field(default_factory=lambda: sys.executable)
    jail: bool = True              # the kernel jail; without it Python snippets are refused
    static_policy: bool = True     # tests switch this off to show the jail holds when the AST policy is bypassed


class DuckDBSandbox:
    def __init__(self, config: SandboxConfig | None = None):
        self.config = config or SandboxConfig()
        self.samples = [(a, Path(p).resolve()) for a, p in self.config.samples]
        for alias, p in self.samples:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", alias):
                raise SandboxPolicyError(f"invalid sample alias {alias!r}")
            if not p.is_file():
                raise FileNotFoundError(f"sample database not found: {p}")
            st = p.stat()
            if str(p) in self.config.denied_paths or (st.st_dev, st.st_ino) in set(self.config.denied_inodes):
                raise SandboxPolicyError("a sample database is a sealed hold-out file; refusing to start")
        for alias, given in self.config.samples:
            for base in {os.fspath(given), os.path.realpath(given)}:
                if os.path.lexists(base + ".wal"):   # DuckDB replays a WAL on ATTACH, read-only or not
                    raise SandboxPolicyError(f"sample {alias} has a write-ahead log ({Path(base).name}.wal) that "
                                             "Stage 0 never vetted; refusing to start")

    @classmethod
    def for_run(cls, payload: Any, guard: Any, **overrides: Any) -> "DuckDBSandbox":
        """Sandbox over a Stage 0 payload's samples, denying the guard's sealed paths and withholding output
        that the outbound scan would stop."""
        from .stage0_gates import scan_text as scan_secrets

        samples = [(s.alias, s.path) for s in getattr(payload, "samples", [])]
        denied = tuple(sorted(guard._real)) if guard is not None else ()
        pats = tuple(r.pattern for r in guard.regexes) if guard is not None else ()
        roots = tuple(guard.roots) if guard is not None else ()
        inodes = tuple(sorted(guard._inodes)) if guard is not None else ()
        check = guard.scan_text if guard is not None and guard.patterns else None

        def output_check(text: str) -> list[str]:
            hits = sorted({f.pattern for f in scan_secrets(text, "sandbox output")})
            if check is not None and check(text, "sandbox output"):
                hits.append("sealed hold-out reference")
            return hits

        cfg = dict(samples=samples, denied_paths=denied, denied_patterns=pats, denied_roots=roots,
                   denied_inodes=inodes, reference_check=check, output_check=output_check)
        cfg.update(overrides)
        return cls(SandboxConfig(**cfg))

    @staticmethod
    def jail_status() -> str:
        """What the kernel offers the jail here (for ``doctor`` and the READ report)."""
        abi = jail.landlock_abi()
        return (f"Landlock ABI {abi}: Python and SQL snippets run jailed" if abi
                else "no Landlock on this kernel: Python snippets are refused, SQL runs on the locked connection")

    def _rlimits(self) -> None:  # runs in the child between fork and exec (start_new_session already ran)
        import resource

        cpu = int(self.config.timeout_s) + 5
        for lim, val in ((resource.RLIMIT_AS, self.config.address_space_bytes),
                         (resource.RLIMIT_CPU, cpu),
                         (resource.RLIMIT_FSIZE, 0),
                         (resource.RLIMIT_NOFILE, 256)):
            try:
                resource.setrlimit(lim, (val, val))
            except (ValueError, OSError):  # pragma: no cover - platform dependent
                pass

    def run(self, snippet: str) -> SnippetResult:
        """Execute one ``reproduction_sql_or_py`` snippet. Empty snippets are skipped, never executed. Never
        raises: a failure of the sandbox itself is an ``error`` result."""
        t0 = time.monotonic()
        try:
            res = self._run(snippet, t0)
        except Exception as exc:  # the council must reach its report whatever a snippet does
            res = SnippetResult("error", "none", f"sandbox failure: {type(exc).__name__}: {exc}"[:500])
        res.elapsed_s = time.monotonic() - t0
        return self._screen(res)

    def _screen(self, res: SnippetResult) -> SnippetResult:
        """Withhold output the outbound scan would stop (a secret, a sealed hold-out path): it would otherwise
        travel to the judge inside the execution proofs. Every result the child reported is screened, whatever its
        status; only the ``skipped`` and ``blocked`` results this process made itself, before any child ran, are
        not (a child that claims ``blocked`` is still screened)."""
        if self.config.output_check is None or getattr(res, "_made_here", False):
            return res
        blob = "\n".join([res.detail or "", res.value or "", res.stdout or "", res.stderr or "",
                          json.dumps(res.columns, default=str), json.dumps(res.rows, default=str)])
        try:
            hits = self.config.output_check(blob)
        except Exception as exc:
            hits = [f"scan failed: {type(exc).__name__}"]
        if hits:
            res.status = "error"
            res.detail = ("output withheld: it matched the outbound scan (" + ", ".join(hits)[:300]
                          + "); the claim stays unverified")
            res.value, res.stdout, res.stderr, res.rows, res.columns = None, "", "", [], []
        return res

    def _run(self, snippet: str, t0: float) -> SnippetResult:
        if not snippet or not snippet.strip():
            return _made_here(SnippetResult("skipped", "none", "no reproduction supplied"))
        language, code = detect_language(snippet)
        res = SnippetResult("error", language, code_sha256=hashlib.sha256(code.encode()).hexdigest())
        try:
            if self.config.reference_check is not None:
                refs = self.config.reference_check(code, "snippet")
                if refs:   # which sealed paths is itself hold-out metadata: count them, never echo them
                    raise SandboxPolicyError(f"snippet references the sealed hold-out ({len(refs)} reference(s))")
            if language == "python" and self.config.static_policy:
                check_python_policy(code)
        except SandboxPolicyError as exc:
            res.status, res.detail = "blocked", f"policy: {exc}"
            return _made_here(res)
        sentinel = f"{RESULT_SENTINEL}{secrets.token_hex(12)}:"
        payload = {
            "language": language, "code": code, "samples": [[a, str(p)] for a, p in self.samples],
            "memory_limit": self.config.memory_limit, "threads": self.config.threads,
            "denied": list(self.config.denied_paths), "denied_patterns": list(self.config.denied_patterns),
            "denied_roots": list(self.config.denied_roots),
            "denied_inodes": [list(i) for i in self.config.denied_inodes],
            "allowed_imports": sorted(ALLOWED_IMPORT_ROOTS),
            "banned_names": sorted(BANNED_NAMES - {"__builtins__", "__loader__", "__spec__"}),
            "sentinel": sentinel, "max_rows": self.config.max_rows, "max_capture": MAX_CAPTURE,
        }
        env = {
            "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
        }
        with tempfile.TemporaryDirectory(prefix="council-sbx-") as tmp:
            import duckdb

            main_db = Path(tmp) / "main.duckdb"
            duckdb.connect(str(main_db)).close()   # an empty catalog the child opens read_only=True
            payload["main_db"] = str(main_db)
            payload["jail"] = {
                "enabled": bool(self.config.jail), "source": _jail_source(), "filename": jail.__file__,
                "read": list(DUCKDB_RUNTIME_READ_DIRS), "write": [str(Path(tmp).resolve())],
                "read_files": [str(p) for _, p in self.samples] + list(DUCKDB_RUNTIME_READ_FILES),
            }
            harness = Path(tmp) / "harness.py"
            harness.write_text(_HARNESS, encoding="utf-8")
            os.chmod(harness, 0o400)
            env["HOME"] = tmp
            try:
                proc = run_group(
                    [self.config.python_executable, "-I", "-B", str(harness)], input=json.dumps(payload),
                    timeout=self.config.timeout_s, max_output=MAX_OUTPUT_BYTES, cwd=tmp, env=env,
                    preexec_fn=self._rlimits)
            except subprocess.TimeoutExpired as exc:
                res.status = "timeout"
                res.detail = f"killed after the {self.config.timeout_s:g}-second limit"
                res.stdout = _tail(_without(exc.stdout, sentinel))
                res.stderr = _tail(exc.stderr)
                return res
        lines = [ln for ln in (proc.stdout or "").splitlines() if ln.startswith(sentinel)]
        status: Any = None
        problem = ""
        if len(lines) > 1:
            problem = f"the result channel carried {len(lines)} result lines (the snippet wrote its own)"
        elif proc.returncode != 0:
            problem = f"sandbox process died (exit {proc.returncode})"
        elif lines:
            try:
                status = json.loads(lines[0][len(sentinel):])
            except ValueError:
                problem = "the result line is not valid JSON"
            if status is not None and not isinstance(status, dict):
                status, problem = None, "the result line is not a JSON object"
        else:
            problem = f"sandbox process exited (status {proc.returncode}) without a result"
        if status is None:
            tail = ((proc.stderr or "").strip().splitlines() or [""])[-1][:300]
            res.detail = problem + (f": {tail}" if tail else "")
            res.stdout = _tail(_without(proc.stdout, sentinel))
            res.stderr = _tail(proc.stderr)
            return res
        res.status = status.get("status") if status.get("status") in STATUSES else "error"
        res.detail = _text(status.get("detail"), 1_000)
        value = status.get("value")
        res.value = None if value is None else _text(value, 300)
        res.columns = [_text(c, 200) for c in (status.get("columns") or [])[:64]] if isinstance(
            status.get("columns"), list) else []
        rows = status.get("rows") if isinstance(status.get("rows"), list) else []
        res.rows = [[_cell(v) for v in r[:64]] for r in rows[:self.config.max_rows] if isinstance(r, list)]
        res.stdout = _text(status.get("stdout"), MAX_CAPTURE, tail=True)
        # The snippet's stderr was passed on as it was written, so the raw stream already holds it, in order with
        # anything the process itself wrote there: adding the result's copy would print it twice.
        res.stderr = _tail(proc.stderr)
        settings = status.get("settings") if isinstance(status.get("settings"), dict) else {}
        res.settings = {_text(k, 64): (v if isinstance(v, (bool, int, float)) or v is None else _text(v, 500))
                        for k, v in list(settings.items())[:16]}
        if getattr(proc, "truncated", 0):
            res.stderr = (res.stderr + f"\n[sandbox: {proc.truncated:,} bytes of raw output dropped]")[-MAX_CAPTURE:]
        return res

    def run_many(self, snippets: list[str], max_workers: int = 4, *, budget_s: float | None = None,
                 max_snippets: int | None = None) -> list[SnippetResult]:
        """Run ``snippets`` in order, ``max_workers`` at a time. A snippet past ``max_snippets``, or one that would
        start after ``budget_s`` seconds of wall time, is not run: it comes back ``not_run`` (never decisive)."""
        deadline = None if budget_s is None else time.monotonic() + budget_s

        def one(item: tuple[int, str]) -> SnippetResult:
            i, code = item
            if max_snippets is not None and i >= max_snippets:
                return SnippetResult("not_run", "none",
                                     f"not run: at most {max_snippets} snippets are run per council run",
                                     code_sha256=hashlib.sha256(code.encode("utf-8", "replace")).hexdigest())
            if deadline is not None and time.monotonic() >= deadline:
                return SnippetResult("not_run", "none",
                                     f"not run: the run's sandbox budget of {budget_s:g} s was spent",
                                     code_sha256=hashlib.sha256(code.encode("utf-8", "replace")).hexdigest())
            return self.run(code)

        with ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="council-sandbox") as ex:
            return list(ex.map(one, enumerate(snippets)))


def _made_here(res: SnippetResult) -> SnippetResult:
    """Mark a result this process made without running a child (not a field: READ.json does not carry it)."""
    res._made_here = True    # type: ignore[attr-defined]
    return res


def _text(v: Any, limit: int, tail: bool = False) -> str:
    s = v if isinstance(v, str) else ("" if v is None else str(v))
    return s[-limit:] if tail else s[:limit]


def _cell(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    return _text(v, 200)


def _without(text: str | bytes | None, sentinel: str) -> str:
    if not text:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return "\n".join(ln for ln in text.splitlines() if not ln.startswith(sentinel))


def _tail(text: str | bytes | None) -> str:
    if not text:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text[-MAX_CAPTURE:]
