"""Review bundles: what may be shown to the reviewers, and how it is loaded.

A bundle is a ``council.toml`` (or ``council.json``) file that names, relative
to the pm-maker project root, exactly the artifacts COUNCIL_SPEC section 1
allows into a prompt:

* ``targets``      target code files,
* ``diffs``        unified diffs under review,
* ``prestated``    PRESTATED specs (pre-registered hypotheses and pass bars),
* ``scorers``      scorer scripts,
* ``samples``      DuckDB sample databases, <= 100 rows in all their tables and views together (every schema),
* ``state_md``     STATE.md (<= 40,000 bytes),
* ``graveyard_md`` GRAVEYARD.md,

plus ``holdout`` (globs of the sealed 30-day hold-out, which is only ever
``os.stat``-ed), an optional ``holdout_window`` (``{start, end}`` ISO dates of
the sealed window, shown to the reviewers so they can audit date filters for
leakage), an optional ``holdout_seal`` record, an optional expected
``manifest`` (``sha256sum`` format), an optional ``required_metrics`` list (the
``independent_metrics_check`` booleans a PASS must show; all six by default,
and always all six at the prestate-freeze and live-deploy gates) and an
optional ``[pytest]`` table for the baseline test run. Raw tapes (``.parquet``, ``.jsonl.gz`` ...) can never be
staged: Stage 0 refuses them before any file is opened.

Loading is split in two so Stage 0 can vet paths before a single byte is read:
:func:`load_bundle` resolves paths only; :func:`load_payload` reads the files.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schemas import METRIC_FIELDS

PAYLOAD_KINDS = ("target", "diff", "prestated", "scorer", "sample", "state", "graveyard")
LIST_KEYS = {"targets": "target", "diffs": "diff", "prestated": "prestated", "scorers": "scorer", "samples": "sample"}
SINGLE_KEYS = {"state_md": "state", "graveyard_md": "graveyard"}
KNOWN_KEYS = set(LIST_KEYS) | set(SINGLE_KEYS) | {
    "title", "project_dir", "holdout", "holdout_window", "holdout_seal", "manifest", "required_metrics", "pytest"}

SAMPLE_MAX_ROWS = 100
SAMPLE_RENDER_ROWS = 100
# A <=100-row sample can still smuggle a tape inside its cells (one JSONL blob per cell) or a view definition.
# What a sample may put into a prompt is therefore bounded however it is built:
SAMPLE_CELL_MAX_CHARS = 200
SAMPLE_VIEW_SQL_MAX_CHARS = 4_000
SAMPLE_TABLE_RENDER_MAX_CHARS = 24_000
SAMPLE_RENDER_MAX_CHARS = 96_000


class BundleError(ValueError):
    """The bundle file is malformed (a usage error, not a Stage 0 violation)."""


@dataclass(frozen=True)
class StagedPath:
    kind: str
    rel: str      # as written in the bundle, posix, relative to the project root
    path: Path    # absolute, normalised (symlinks NOT resolved, so a link to a sealed file stays visible)

    @property
    def label(self) -> str:
        return f"{self.kind}:{self.rel}"


@dataclass
class Bundle:
    config_path: Path
    project_dir: Path
    title: str
    staged: list[StagedPath]
    holdout: list[str]
    holdout_seal: Path | None
    manifest: Path | None
    pytest_args: list[str] | None
    pytest_timeout_s: float = 900.0
    raw: dict = field(default_factory=dict)
    required_metrics: tuple[str, ...] = METRIC_FIELDS
    holdout_window: tuple[str, str] | None = None   # ISO dates, inclusive

    def required_for(self, gate: str) -> tuple[str, ...]:
        """Metric checks a PASS must show at ``gate``: all six at prestate-freeze and live-deploy."""
        return METRIC_FIELDS if gate != "routine" else self.required_metrics

    @property
    def holdout_days(self) -> int | None:
        if not self.holdout_window:
            return None
        a, b = (dt.date.fromisoformat(d) for d in self.holdout_window)
        return (b - a).days + 1

    def of_kind(self, kind: str) -> list[StagedPath]:
        return [s for s in self.staged if s.kind == kind]


def _as_list(value: Any, key: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return list(value)
    raise BundleError(f"bundle key {key!r} must be a string or a list of strings")


def _norm(project: Path, rel: str) -> Path:
    if any(ord(ch) < 32 or 127 <= ord(ch) < 160 for ch in rel):
        raise BundleError(f"staged path {rel!r} contains a control character")
    p = Path(rel).expanduser()
    p = p if p.is_absolute() else project / p
    return Path(*p.parts) if p.is_absolute() else p  # no resolve(): symlinks must stay visible to Stage 0


def _posix_rel(project: Path, p: Path) -> str:
    try:
        return p.relative_to(project).as_posix()
    except ValueError:
        return p.as_posix()


def read_bundle_file(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    try:
        if path.suffix == ".json":
            data = json.loads(text)
        else:
            data = tomllib.loads(text)
    except (json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        raise BundleError(f"cannot parse {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise BundleError(f"{path.name} must hold a table/object at the top level")
    return data


def load_bundle(config: Path | str, *, project_dir: Path | str | None = None,
                extra_holdout: list[str] | None = None) -> Bundle:
    """Resolve the bundle's paths. Reads only the bundle file itself."""
    config_path = Path(config).expanduser().absolute()
    if config_path.is_dir():
        for name in ("council.toml", "council.json"):
            if (config_path / name).is_file():
                config_path = config_path / name
                break
        else:
            raise BundleError(f"no council.toml or council.json in {config_path}")
    if not config_path.is_file():
        raise BundleError(f"bundle file not found: {config_path}")
    data = read_bundle_file(config_path)
    unknown = sorted(set(data) - KNOWN_KEYS)
    if unknown:
        raise BundleError(f"unknown bundle keys: {', '.join(unknown)}")
    base = config_path.parent
    proj = Path(project_dir).expanduser() if project_dir else Path(str(data.get("project_dir", ".")))
    project = Path(*((proj if proj.is_absolute() else base / proj).absolute().parts))

    staged: list[StagedPath] = []
    for key, kind in LIST_KEYS.items():
        for rel in _as_list(data.get(key), key):
            p = _norm(project, rel)
            staged.append(StagedPath(kind, _posix_rel(project, p), p))
    for key, kind in SINGLE_KEYS.items():
        value = data.get(key)
        if value is not None:
            if not isinstance(value, str):
                raise BundleError(f"bundle key {key!r} must be a single path")
            p = _norm(project, value)
            staged.append(StagedPath(kind, _posix_rel(project, p), p))
    seen: set[Path] = set()
    for s in staged:
        if s.path in seen:
            raise BundleError(f"{s.rel} is staged twice")
        seen.add(s.path)
    if not staged:
        raise BundleError("the bundle stages no artifacts")

    pytest_cfg = data.get("pytest")
    if pytest_cfg is not None and not isinstance(pytest_cfg, dict):
        raise BundleError("[pytest] must be a table with 'args' (list) and optional 'timeout_s'")
    pytest_args = _as_list(pytest_cfg.get("args", []), "pytest.args") if pytest_cfg is not None else None

    def opt_path(key: str) -> Path | None:
        v = data.get(key)
        if v is None:
            return None
        if not isinstance(v, str):
            raise BundleError(f"bundle key {key!r} must be a single path")
        return _norm(project, v)

    req = data.get("required_metrics")
    if req is None:
        required = METRIC_FIELDS
    else:
        names = _as_list(req, "required_metrics")
        bad = [n for n in names if n not in METRIC_FIELDS]
        if bad:
            raise BundleError(f"required_metrics: unknown check(s) {bad}; choose from {list(METRIC_FIELDS)}")
        if len(set(names)) != len(names):
            raise BundleError("required_metrics lists a check twice")
        if not names:
            raise BundleError("required_metrics is empty: a PASS must rest on at least one check (leave the key out "
                              "to require all six)")
        required = tuple(k for k in METRIC_FIELDS if k in names)

    window = data.get("holdout_window")
    holdout_window = None
    if window is not None:
        if not (isinstance(window, dict) and set(window) == {"start", "end"}
                and all(isinstance(window[k], (str, dt.date)) for k in ("start", "end"))):
            raise BundleError("holdout_window must be a table with exactly 'start' and 'end' ISO dates")
        try:
            start, end = (v if isinstance(v, dt.date) else dt.date.fromisoformat(v)
                          for v in (window["start"], window["end"]))
        except ValueError as exc:
            raise BundleError(f"holdout_window: {exc}") from exc
        if end < start:
            raise BundleError("holdout_window: end is before start")
        holdout_window = (start.isoformat(), end.isoformat())

    return Bundle(
        config_path=config_path,
        project_dir=project,
        title=str(data.get("title", config_path.parent.name)),
        staged=staged,
        holdout=_as_list(data.get("holdout"), "holdout") + list(extra_holdout or []),
        holdout_seal=opt_path("holdout_seal"),
        manifest=opt_path("manifest"),
        pytest_args=pytest_args,
        pytest_timeout_s=float((pytest_cfg or {}).get("timeout_s", 900.0)),
        raw=data,
        required_metrics=required,
        holdout_window=holdout_window,
    )


# --------------------------------------------------------------------------- payload (reads files)


@dataclass
class PayloadFile:
    kind: str
    rel: str
    path: Path
    text: str
    sha256: str
    size: int
    binary: bool = False   # NUL bytes or not valid UTF-8: Stage 0 refuses it

    @property
    def label(self) -> str:
        return f"{self.kind}:{self.rel}"


@dataclass
class SampleTable:
    name: str            # qualified as <alias>.<table>
    kind: str            # TABLE | VIEW
    columns: list[tuple[str, str]]
    row_count: int | None
    rows_text: str       # CSV-like rendering of up to SAMPLE_RENDER_ROWS rows
    view_sql: str | None = None
    error: str | None = None


@dataclass
class SampleFile:
    rel: str
    path: Path
    alias: str
    sha256: str
    size: int
    tables: list[SampleTable] = field(default_factory=list)
    error: str | None = None
    macros: list[tuple[str, str]] = field(default_factory=list)   # stored (table) macros: name, definition
    # Every table, column and macro name, view and macro definition and cell value (as column=value), unclipped:
    # Stage 0's secret and hold-out scanners read it in full. It is never rendered into a prompt.
    full_text: str = ""

    @property
    def label(self) -> str:
        return f"sample:{self.rel}"

    def render(self) -> str:
        lines = [f"-- DuckDB sample {self.rel} (attached read-only as `{self.alias}`)"]
        if self.error:
            lines.append(f"-- unreadable: {self.error}")
        for t in self.tables:
            cols = ", ".join(f"{_clip(c)} {ty}" for c, ty in t.columns)
            n = "?" if t.row_count is None else t.row_count
            lines.append(f"{t.kind} {t.name} ({n} rows): {cols}")
            if t.view_sql:
                lines.append(f"  view definition: {_clip(t.view_sql.strip(), SAMPLE_VIEW_SQL_MAX_CHARS)}")
            if t.error:
                lines.append(f"  error: {t.error}")
            elif t.rows_text:
                lines.extend("  " + ln for ln in t.rows_text.splitlines())
        for name, definition in self.macros:
            lines.append(f"MACRO {self.alias}.{_clip(name)}: {_clip(definition.strip(), SAMPLE_VIEW_SQL_MAX_CHARS)}")
        text = "\n".join(lines)
        if len(text) > SAMPLE_RENDER_MAX_CHARS:
            text = (text[:SAMPLE_RENDER_MAX_CHARS]
                    + f"\n-- ... rendering truncated at {SAMPLE_RENDER_MAX_CHARS:,} characters (sample render limit)")
        return text


@dataclass
class Payload:
    files: list[PayloadFile]
    samples: list[SampleFile]

    def texts(self) -> dict[str, str]:
        """Every text that may reach a prompt, keyed by a stable label."""
        out = {f.label: f.text for f in self.files}
        out.update({s.label: s.render() for s in self.samples})
        return out

    def scan_texts(self) -> dict[str, str]:
        """``texts()`` plus every sample's full contents, unclipped. For Stage 0's scanners; never a prompt."""
        out = self.texts()
        out.update({f"{s.label} (all contents)": s.full_text for s in self.samples if s.full_text})
        return out

    def artifacts(self) -> list[tuple[str, str, str, int]]:
        """(kind, rel, sha256, size) for every staged artifact, in bundle order."""
        rows = [(f.kind, f.rel, f.sha256, f.size) for f in self.files]
        rows += [("sample", s.rel, s.sha256, s.size) for s in self.samples]
        return rows

    def file(self, rel: str) -> PayloadFile | None:
        for f in self.files:
            if f.rel == rel:
                return f
        return None


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sample_alias(rel: str, used: set[str]) -> str:
    stem = "".join(ch if ch.isalnum() else "_" for ch in Path(rel).stem.lower()).strip("_") or "sample"
    if stem[0].isdigit():
        stem = f"s_{stem}"
    alias, n = stem, 2
    while alias in used or alias in ("main", "temp", "system", "memory"):
        alias, n = f"{stem}_{n}", n + 1
    used.add(alias)
    return alias


def hardened_connection(samples: list[tuple[str, Path]], *, memory_limit: str = "2GB", threads: int = 1) -> Any:
    """In-memory DuckDB with every sample ATTACHed READ_ONLY, then external access disabled and locked."""
    import duckdb

    con = duckdb.connect(":memory:", config={
        "autoinstall_known_extensions": False, "autoload_known_extensions": False})
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={int(threads)}")
    for alias, path in samples:
        con.execute(f"ATTACH '{_sql_str(str(path))}' AS \"{alias}\" (READ_ONLY)")
    if samples:
        con.execute(f'USE "{samples[0][0]}"')
        con.execute("SET search_path = '" + ",".join(a for a, _ in samples) + "'")
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


def _sql_str(s: str) -> str:
    return s.replace("'", "''")


def _clip(s: str, n: int = SAMPLE_CELL_MAX_CHARS) -> str:
    return s if len(s) <= n else f"{s[:n]}...(+{len(s) - n:,} chars)"


def _render_rows(cols: list[str], rows: list[tuple]) -> str:
    """CSV-like rendering: every cell clipped to SAMPLE_CELL_MAX_CHARS, the table to SAMPLE_TABLE_RENDER_MAX_CHARS."""
    def cell(v: Any) -> str:
        s = _clip("NULL" if v is None else str(v))
        return '"' + s.replace('"', '""') + '"' if any(c in s for c in ',"\n') else s
    lines = [",".join(cell(c) for c in cols)]
    size = len(lines[0])
    for i, r in enumerate(rows):
        line = ",".join(cell(v) for v in r)
        if size + len(line) + 1 > SAMPLE_TABLE_RENDER_MAX_CHARS:
            lines.append(f"... {len(rows) - i} more row(s) not rendered (table render limit "
                         f"{SAMPLE_TABLE_RENDER_MAX_CHARS:,} characters)")
            break
        lines.append(line)
        size += len(line) + 1
    return "\n".join(lines)


def _scan_value(v: Any) -> str:
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v).decode("utf-8", errors="replace")
    return v if isinstance(v, str) else str(v)


def inspect_sample(rel: str, path: Path, alias: str) -> SampleFile:
    """Describe one sample DB through a hardened read-only connection: tables, views (<=100 rows rendered each,
    within the render limits) and stored macros, plus the unclipped contents Stage 0 scans."""
    sf = SampleFile(rel=rel, path=path, alias=alias, sha256=sha256_file(path), size=path.stat().st_size)
    try:
        con = hardened_connection([(alias, path)])
    except Exception as exc:  # not a DuckDB file, corrupt, locked ...
        sf.error = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
        return sf
    try:
        # Every schema, not only main: a staging schema left in the file (raw.fills beside a trimmed main.fills) is
        # attached in the sandbox with the rest, so it is counted, rendered and scanned like any other object.
        objs = con.execute(
            "SELECT table_schema, table_name, table_type FROM information_schema.tables "
            "WHERE table_catalog = ? ORDER BY table_schema, table_name", [alias]).fetchall()
        views = {(s, n): sql for s, n, sql in con.execute(
            "SELECT schema_name, view_name, sql FROM duckdb_views() WHERE database_name = ? AND NOT internal",
            [alias]).fetchall()}
        sf.macros = [(str(n) if s == "main" else f"{s}.{n}", str(d or "")) for s, n, d in con.execute(
            "SELECT schema_name, function_name, macro_definition FROM duckdb_functions() WHERE database_name = ? "
            "AND NOT internal AND function_type IN ('macro', 'table_macro') ORDER BY schema_name, function_name",
            [alias]).fetchall()]
        full: list[str] = [f"MACRO {n}: {d}" for n, d in sf.macros]
        for schema, name, ttype in objs:
            kind = "VIEW" if "VIEW" in ttype.upper() else "TABLE"
            cols = con.execute(
                "SELECT column_name, data_type FROM information_schema.columns WHERE table_catalog = ? "
                "AND table_schema = ? AND table_name = ? ORDER BY ordinal_position", [alias, schema, name]).fetchall()
            label = name if schema == "main" else f"{schema}.{name}"
            t = SampleTable(name=f"{alias}.{label}", kind=kind, columns=[(c, d) for c, d in cols], row_count=None,
                            rows_text="", view_sql=views.get((schema, name)))
            full.append(f"{kind} {label}: " + ", ".join(f"{c} {d}" for c, d in cols))
            if t.view_sql:
                full.append(f"view definition: {t.view_sql}")
            ref = '"{}"."{}"."{}"'.format(alias, schema.replace('"', '""'), name.replace('"', '""'))
            try:
                t.row_count = con.execute(f"SELECT count(*) FROM {ref}").fetchone()[0]
                cur = con.execute(f"SELECT * FROM {ref} LIMIT {max(SAMPLE_RENDER_ROWS, SAMPLE_MAX_ROWS)}")
                names = [d[0] for d in cur.description]
                rows = cur.fetchall()
                t.rows_text = _render_rows(names, rows[:SAMPLE_RENDER_ROWS])
                full.extend(f"{c}={_scan_value(v)}" for r in rows for c, v in zip(names, r, strict=True)
                            if v is not None)
            except Exception as exc:
                t.error = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
            sf.tables.append(t)
        sf.full_text = "\n".join(full)
    finally:
        con.close()
    return sf


def load_payload(bundle: Bundle) -> Payload:
    """Read every staged artifact. Call only after Stage 0 has vetted the paths."""
    files: list[PayloadFile] = []
    samples: list[SampleFile] = []
    used: set[str] = set()
    for s in bundle.staged:
        if s.kind == "sample":
            samples.append(inspect_sample(s.rel, s.path, sample_alias(s.rel, used)))
            continue
        raw = s.path.read_bytes()
        try:
            text, binary = raw.decode("utf-8"), b"\x00" in raw
        except UnicodeDecodeError:
            text, binary = raw.decode("utf-8", errors="replace"), True
        files.append(PayloadFile(s.kind, s.rel, s.path, text, hashlib.sha256(raw).hexdigest(), len(raw), binary))
    return Payload(files, samples)
