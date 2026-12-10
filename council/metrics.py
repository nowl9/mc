"""Deterministic referee: the council's own recomputation of the five pre-registered gates.

Zero tokens. It reads the bundle's data through the same locked, read-only DuckDB sandbox the
reviewers' reproductions use, and applies the gate arithmetic from :mod:`council.schemas`, so
thresholds have one source of truth. Reviewer numbers are compared against it; a reviewer PASS
that contradicts it is not counted, and if the referee itself fails a gate the bundle is
rejected before any model is called.

Data contract (inside the bundle's DuckDB file)
-----------------------------------------------
``pnl_by_market_day(market_id, [event_id], day DATE, settle_cw DOUBLE)``
    One row per market and day: settlement-marked PnL ("settle_cw"). ``event_id`` groups
    markets that resolve on the same underlying event (mutually exclusive outcomes).
``backtest_config(q_assumed INTEGER, q0_verified BOOLEAN, q0_verification VARCHAR, pnl_mark VARCHAR)``
    One row. ``pnl_mark = 'settlement'`` declares settlement marking (Wolfers and Zitzewitz 2004).
``move_g_obs(diff DOUBLE)`` (view or table)
    One row per independent unit for the pre-registered one-sided Move G statistic
    z = mean(diff) / (sd(diff) / sqrt(n)). If it is absent the bundle's ``move_g_z`` query from
    ``metrics.sql`` is used and the report says so.

Clustered bootstrap
-------------------
The statistic is the window total of settle_cw. Cross-sectional clusters are events when the
bundle has them, else markets (Cameron, Gelbach and Miller 2011: cluster at the coarsest level
that captures the dependence). The referee runs one-way cluster bootstraps (events, markets,
days) and the two-way pigeonhole bootstrap (Owen 2007; Davezies, D'Haultfoeuille and Guyonvarch
2021) with independent multinomial cluster weights, T* = c_rows' Y c_days. The gate uses the
most conservative (smallest) percentile CI_low across schemes. Seeds derive from the bundle
digest, so nobody can shop for a favourable seed.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from . import schemas
from .duckdb_sandbox import DuckDBSandbox

PNL_TABLE = "pnl_by_market_day"
CONFIG_TABLE = "backtest_config"
MOVE_G_TABLE = "move_g_obs"
WINDOW_DAYS = 2 * schemas.HALF_WINDOW_DAYS
BOOTSTRAP_CHUNK = 2000

# A difference larger than these is "material": it triggers escalation at prestate-freeze.
MATERIAL_REL = 0.01      # 1% of the referee's value (settle_cw totals, halves)
MATERIAL_ABS = 1e-6
MATERIAL_Z = 0.10        # Move G z

_NAME = re.compile(r"^--\s*name:\s*([A-Za-z_][A-Za-z0-9_]*)\s*$", re.M)


def parse_named_sql(text: str) -> dict[str, str]:
    """Split a metrics.sql file into named queries (``-- name: settle_cw_total`` headers)."""
    out: dict[str, str] = {}
    marks = list(_NAME.finditer(text))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[m.end():end].strip().rstrip(";").strip()
        if body:
            out[m.group(1)] = body
    return out


def derive_seed(bundle_sha256: str, label: str) -> int:
    digest = hashlib.sha256(f"pm-maker-council:{bundle_sha256}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1  # < 2**63, JSON-safe as a Python int


# --------------------------------------------------------------------------- bootstrap


def cluster_bootstrap_totals(matrix: np.ndarray, *, scheme: str, n_resamples: int, seed: int,
                             chunk: int = BOOTSTRAP_CHUNK) -> np.ndarray:
    """Bootstrap distribution of the grand total of ``matrix`` (clusters x days).

    ``rows``: one-way, resample cross-sectional clusters. ``cols``: one-way, resample days.
    ``twoway``: pigeonhole bootstrap, independent multinomial weights for rows and columns.
    Row and column weights come from separate generators, so the draws do not depend on ``chunk``
    (the totals agree to floating-point rounding; the same ``chunk`` reproduces them bit for bit).
    """
    y = np.asarray(matrix, dtype=float)
    if y.ndim != 2 or 0 in y.shape:
        raise ValueError("matrix must be a non-empty 2-D array")
    g, d = y.shape
    rng_rows, rng_cols = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    p_rows, p_cols = np.full(g, 1.0 / g), np.full(d, 1.0 / d)
    row_tot, col_tot = y.sum(axis=1), y.sum(axis=0)
    out = np.empty(n_resamples)
    for start in range(0, n_resamples, chunk):
        b = min(chunk, n_resamples - start)
        if scheme == "rows":
            out[start:start + b] = rng_rows.multinomial(g, p_rows, size=b) @ row_tot
        elif scheme == "cols":
            out[start:start + b] = rng_cols.multinomial(d, p_cols, size=b) @ col_tot
        elif scheme == "twoway":
            cr = rng_rows.multinomial(g, p_rows, size=b)
            cc = rng_cols.multinomial(d, p_cols, size=b)
            out[start:start + b] = ((cr @ y) * cc).sum(axis=1)
        else:
            raise ValueError(f"unknown bootstrap scheme {scheme!r}")
    return out


def percentile_ci(draws: np.ndarray, level: float) -> tuple[float, float]:
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(draws, [a, 1.0 - a])
    return float(lo), float(hi)


# --------------------------------------------------------------------------- report


@dataclass
class RefereeReport:
    window_start: str
    window_end: str
    window_days: int
    settle_cw: dict
    queue_position: dict
    clustered_bootstrap: dict
    move_g: dict
    half_split: dict
    gates: dict[str, bool]
    all_gates_pass: bool
    notes: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def headline(self) -> dict[str, float | None]:
        hs = self.half_split
        return {
            "settle_cw": self.settle_cw["value"],
            "queue_position": float(self.queue_position["q_assumed"]) if self.queue_position["q_assumed"] is not None
            else None,
            "clustered_bootstrap": self.clustered_bootstrap["ci_low"],
            "move_g": self.move_g["z"],
            "half_split": min(hs["first_half"]["settle_cw"], hs["second_half"]["settle_cw"]),
        }


def _columns(sb: DuckDBSandbox, table: str) -> list[str]:
    rows = sb.query("SELECT column_name FROM information_schema.columns WHERE table_schema = 'main' "
                    "AND table_name = ? ORDER BY ordinal_position", [table])
    return [r[0] for r in rows]


def _as_date(v: Any) -> dt.date:
    return v if isinstance(v, dt.date) else dt.date.fromisoformat(str(v))


def compute_referee(sb: DuckDBSandbox, *, bundle_sha256: str, window: dict | None = None,
                    metrics_sql: dict[str, str] | None = None,
                    n_resamples: int = schemas.BOOTSTRAP_MIN_RESAMPLES,
                    ci_level: float = schemas.BOOTSTRAP_MIN_CI_LEVEL) -> RefereeReport:
    t0 = time.monotonic()
    notes: list[str] = []
    metrics_sql = metrics_sql or {}
    pnl_cols = _columns(sb, PNL_TABLE)
    if not {"market_id", "day", "settle_cw"} <= set(pnl_cols):
        raise ValueError(f"bundle database lacks {PNL_TABLE}(market_id, day, settle_cw); cannot referee")
    has_events = "event_id" in pnl_cols

    # ---- evaluation window (pre-registered in bundle.json; else inferred and flagged)
    if window and window.get("start"):
        start = _as_date(window["start"])
        days = int(window.get("days", WINDOW_DAYS))
    else:
        start = _as_date(sb.query(f"SELECT min(day) FROM {PNL_TABLE}")[0][0])
        days = WINDOW_DAYS
        notes.append("evaluation window not pre-registered in bundle.json; inferred from the first data day")
    if days != WINDOW_DAYS:
        notes.append(f"evaluation window is {days} days; the half-split gate is defined on {WINDOW_DAYS}")
    end = start + dt.timedelta(days=days - 1)
    outside = sb.query(f"SELECT count(*) FROM {PNL_TABLE} WHERE day < ? OR day > ?", [start, end])[0][0]
    if outside:
        notes.append(f"{outside} row(s) outside the evaluation window were excluded")

    ev = "coalesce(CAST(event_id AS VARCHAR), CAST(market_id AS VARCHAR))" if has_events else "CAST(market_id AS VARCHAR)"
    rows = sb.query(
        f"SELECT CAST(market_id AS VARCHAR), {ev}, day, CAST(settle_cw AS DOUBLE) FROM {PNL_TABLE} "
        f"WHERE day BETWEEN ? AND ? ORDER BY 1, 3", [start, end])
    if not rows:
        raise ValueError("no PnL rows inside the evaluation window")
    if any(r[3] is None or not math.isfinite(r[3]) for r in rows):
        raise ValueError("settle_cw contains NULL or non-finite values")
    day_index = {start + dt.timedelta(days=i): i for i in range(days)}
    markets = sorted({r[0] for r in rows})
    events = sorted({r[1] for r in rows})
    m_idx = {m: i for i, m in enumerate(markets)}
    e_idx = {e: i for i, e in enumerate(events)}
    y_market = np.zeros((len(markets), days))
    y_event = np.zeros((len(events), days))
    for market, event, day, val in rows:
        j = day_index[_as_date(day)]
        y_market[m_idx[market], j] += val
        y_event[e_idx[event], j] += val
    total = float(y_market.sum())

    # ---- gate 1: settle_cw
    cfg_cols = _columns(sb, CONFIG_TABLE)
    cfg: dict[str, Any] = {}
    if cfg_cols:
        got = sb.query(f"SELECT * FROM {CONFIG_TABLE} LIMIT 2")
        if len(got) != 1:
            notes.append(f"{CONFIG_TABLE} must have exactly one row (found {len(got)})")
        if got:
            cfg = dict(zip(cfg_cols, got[0], strict=True))
    else:
        notes.append(f"{CONFIG_TABLE} missing: settlement marking and queue assumption are unverifiable")
    settlement_marked = str(cfg.get("pnl_mark", "")).strip().lower() == "settlement"
    if cfg and not settlement_marked:
        notes.append(f"pnl_mark={cfg.get('pnl_mark')!r}: PnL is not settlement-marked")
    settle = {"pnl_metric": "settle_cw", "value": total, "settlement_marked": settlement_marked,
              "passed": schemas.settle_cw_gate(settlement_marked=settlement_marked, value=total, executable=True)}
    if "settle_cw_total" in metrics_sql:
        r = sb.run_sql(metrics_sql["settle_cw_total"])
        if not r.ok or r.value is None:
            notes.append(f"bundle query settle_cw_total failed in the sandbox: {r.error}")
        elif abs(r.value - total) > max(MATERIAL_ABS, MATERIAL_REL * abs(total)):
            notes.append(f"bundle query settle_cw_total returns {r.value:.6g}; referee computes {total:.6g}")

    # ---- gate 2: queue position
    q_assumed = cfg.get("q_assumed")
    q0_verified = bool(cfg.get("q0_verified") or False)
    q0_text = cfg.get("q0_verification")
    q_ok = q_assumed is not None and schemas.queue_gate(q_assumed=int(q_assumed), q0_verified=q0_verified,
                                                         q0_verification=q0_text, executable=True)
    queue = {"q_assumed": None if q_assumed is None else int(q_assumed), "q0_verified": q0_verified,
             "q0_verification": q0_text, "passed": bool(q_ok)}

    # ---- gate 3: clustered bootstrap (most conservative scheme governs)
    cross = ("event", y_event) if has_events and len(events) < len(markets) else ("market", y_market)
    plans: list[tuple[str, np.ndarray, str]] = [(f"{cross[0]} (one-way)", cross[1], "rows")]
    if cross[0] == "event":
        plans.append(("market (one-way)", y_market, "rows"))
    plans += [("day (one-way)", y_market, "cols"), (f"{cross[0]} x day (two-way pigeonhole)", cross[1], "twoway")]
    schemes: dict[str, dict] = {}
    for label, mat, kind in plans:
        seed = derive_seed(bundle_sha256, label)
        draws = cluster_bootstrap_totals(mat, scheme=kind, n_resamples=n_resamples, seed=seed)
        lo, hi = percentile_ci(draws, ci_level)
        clusters = {"rows": str(mat.shape[0]), "cols": str(mat.shape[1])}.get(kind, f"{mat.shape[0]}x{mat.shape[1]}")
        schemes[label] = {"ci_low": lo, "ci_high": hi, "seed": seed, "kind": kind, "clusters": clusters,
                          "se": float(np.std(draws, ddof=1))}
    worst = min(schemes, key=lambda k: schemes[k]["ci_low"])
    w = schemes[worst]
    boot = {"n_resamples": n_resamples, "ci_level": ci_level, "statistic": "window total of settle_cw",
            "ci_low": w["ci_low"], "ci_high": w["ci_high"], "seed": w["seed"], "governing_scheme": worst,
            "schemes": schemes,
            "passed": schemas.bootstrap_gate(n_resamples=n_resamples, ci_level=ci_level, ci_low=w["ci_low"],
                                             seed=w["seed"], executable=True)}

    # ---- gate 4: Move G
    z: float | None = None
    source = "unavailable"
    n_obs = 0
    if _columns(sb, MOVE_G_TABLE):
        n_obs, mean, sd = sb.query(f"SELECT count(diff), avg(diff), stddev_samp(diff) FROM {MOVE_G_TABLE}")[0]
        if n_obs and n_obs >= 2 and sd and sd > 0:
            z = float(mean) / (float(sd) / math.sqrt(n_obs))
            source = f"referee: mean/se over {MOVE_G_TABLE}.diff"
        else:
            notes.append(f"{MOVE_G_TABLE} has too few rows or zero variance")
    if "move_g_z" in metrics_sql:
        r = sb.run_sql(metrics_sql["move_g_z"])
        if not r.ok or r.value is None:
            notes.append(f"bundle query move_g_z failed in the sandbox: {r.error}")
        elif z is None:
            z, source = r.value, "bundle metrics.sql move_g_z (no move_g_obs to recompute from)"
        elif abs(r.value - z) > MATERIAL_Z:
            notes.append(f"bundle query move_g_z returns {r.value:.4f}; referee computes {z:.4f}")
    if z is None:
        notes.append("Move G could not be computed: no move_g_obs and no usable move_g_z query")
    move = {"z": z, "n": int(n_obs or 0), "source": source, "threshold": schemas.MOVE_G_Z_MAX,
            "passed": z is not None and schemas.move_g_gate(z=z, executable=True)}

    # ---- gate 5: half split
    present = {day_index[_as_date(r[2])] for r in rows}
    halves = []
    for k in range(2):
        h0 = k * schemas.HALF_WINDOW_DAYS
        h1 = min(h0 + schemas.HALF_WINDOW_DAYS, days)
        hs, he = start + dt.timedelta(days=h0), start + dt.timedelta(days=h0 + schemas.HALF_WINDOW_DAYS - 1)
        halves.append({"start": hs.isoformat(), "end": he.isoformat(), "days": schemas.HALF_WINDOW_DAYS,
                       "data_days": sum(1 for j in present if h0 <= j < h1),
                       "settle_cw": float(y_market[:, h0:h1].sum()) if h1 > h0 else 0.0})
    half_ok = days == WINDOW_DAYS and schemas.half_split_gate(
        first_days=halves[0]["data_days"], first_value=halves[0]["settle_cw"],
        second_days=halves[1]["data_days"], second_value=halves[1]["settle_cw"], executable=True)
    for h in halves:
        if h["data_days"] != schemas.HALF_WINDOW_DAYS:
            notes.append(f"half {h['start']}..{h['end']} has data on {h['data_days']} of 15 days")
    half = {"first_half": halves[0], "second_half": halves[1], "passed": bool(half_ok)}

    gates = {"settle_cw": settle["passed"], "queue_position": queue["passed"], "clustered_bootstrap": boot["passed"],
             "move_g": move["passed"], "half_split": half["passed"]}
    return RefereeReport(
        window_start=start.isoformat(), window_end=end.isoformat(), window_days=days,
        settle_cw=settle, queue_position=queue, clustered_bootstrap=boot, move_g=move, half_split=half,
        gates=gates, all_gates_pass=all(gates.values()), notes=notes, elapsed_s=time.monotonic() - t0,
    )


# --------------------------------------------------------------------------- reviewer vs referee


def gate_headline(imc: schemas.IndependentMetricsCheck, gate: str) -> float:
    """The scalar a gate's reproduction must return (see the prompt's sandbox contract)."""
    if gate == "settle_cw":
        return imc.settle_cw.value
    if gate == "queue_position":
        return float(imc.queue_position.q_assumed)
    if gate == "clustered_bootstrap":
        return imc.clustered_bootstrap.ci_low
    if gate == "move_g":
        return imc.move_g.z
    if gate == "half_split":
        return min(imc.half_split.first_half.settle_cw, imc.half_split.second_half.settle_cw)
    raise KeyError(gate)


@dataclass
class Discrepancy:
    gate: str
    field: str
    reviewer: Any
    referee: Any
    material: bool

    def __str__(self) -> str:
        tag = "MATERIAL" if self.material else "minor"
        return f"[{tag}] {self.gate}.{self.field}: reviewer {self.reviewer!r} vs referee {self.referee!r}"


def _rel_diff(a: float, b: float) -> bool:
    return abs(a - b) > max(MATERIAL_ABS, MATERIAL_REL * abs(b))


def compare_with_referee(imc: schemas.IndependentMetricsCheck, ref: RefereeReport) -> list[Discrepancy]:
    out: list[Discrepancy] = []
    for gate, ok in imc.gate_results().items():
        if ok != ref.gates[gate]:
            out.append(Discrepancy(gate, "passed", ok, ref.gates[gate], True))
    if _rel_diff(imc.settle_cw.value, ref.settle_cw["value"]):
        out.append(Discrepancy("settle_cw", "value", round(imc.settle_cw.value, 6), round(ref.settle_cw["value"], 6), True))
    if imc.settle_cw.settlement_marked != ref.settle_cw["settlement_marked"]:
        out.append(Discrepancy("settle_cw", "settlement_marked", imc.settle_cw.settlement_marked,
                               ref.settle_cw["settlement_marked"], True))
    if ref.queue_position["q_assumed"] is not None and imc.queue_position.q_assumed != ref.queue_position["q_assumed"]:
        out.append(Discrepancy("queue_position", "q_assumed", imc.queue_position.q_assumed,
                               ref.queue_position["q_assumed"], True))
    if ref.move_g["z"] is not None and abs(imc.move_g.z - ref.move_g["z"]) > MATERIAL_Z:
        out.append(Discrepancy("move_g", "z", round(imc.move_g.z, 4), round(ref.move_g["z"], 4), True))
    for name in ("first_half", "second_half"):
        mine, theirs = getattr(imc.half_split, name), ref.half_split[name]
        if mine.start.isoformat() != theirs["start"] or mine.end.isoformat() != theirs["end"]:
            out.append(Discrepancy("half_split", f"{name}.window", f"{mine.start}..{mine.end}",
                                   f"{theirs['start']}..{theirs['end']}", True))
        if _rel_diff(mine.settle_cw, theirs["settle_cw"]):
            out.append(Discrepancy("half_split", f"{name}.settle_cw", round(mine.settle_cw, 6),
                                   round(theirs["settle_cw"], 6), True))
    ref_lo = ref.clustered_bootstrap["ci_low"]
    if imc.clustered_bootstrap.ci_low > 0 and ref_lo <= 0:
        out.append(Discrepancy("clustered_bootstrap", "ci_low", round(imc.clustered_bootstrap.ci_low, 6),
                               round(ref_lo, 6), True))
    elif _rel_diff(imc.clustered_bootstrap.ci_low, ref_lo) and abs(imc.clustered_bootstrap.ci_low - ref_lo) > 0.5 * abs(ref_lo):
        out.append(Discrepancy("clustered_bootstrap", "ci_low", round(imc.clustered_bootstrap.ci_low, 6),
                               round(ref_lo, 6), False))
    return out
