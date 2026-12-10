"""Synthetic pm-maker bundle and offline stub reviewers (dry runs, tests, the notebook).

The demo bundle follows the referee's data contract: 40 events x 3 mutually exclusive markets,
30 days of settlement-marked PnL, adverse-selection markouts against a queue-matched placebo,
a conservative Q=10 queue assumption, and a sealed November hold-out ("closed oven").

Stub reviewers behave like model reviewers that did their homework: each computes its numbers by
running its own SQL/Python reproductions in the read-only sandbox, then answers in the provider's
typical wrapping (agy: ANSI noise and a fenced block; codex: bare JSON). The council then parses,
validates and re-executes everything exactly as it would for a real model.

Scenarios: consensus, disagreement (Beta INCONCLUSIVE on queue realism), bad-claim (Beta copies an
overstated total into a VERIFIED claim), weak-edge (second half loses money), tampered-holdout and
leaked-secret (both stopped at Stage 0).
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import random
import re
import string
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import schemas
from .duckdb_sandbox import DuckDBSandbox
from .prompts import ReviewPrompt
from .providers import Backend, StubBackend
from .stage0_gates import _PLACEHOLDER, create_seal, write_manifest

SCENARIOS = ("consensus", "disagreement", "bad-claim", "weak-edge", "tampered-holdout", "leaked-secret")
WINDOW_START = dt.date(2026, 10, 1)
WINDOW_DAYS = 30
N_EVENTS = 40
MARKETS_PER_EVENT = 3
DEMO_SEED = 20261001
ALPHA, BETA, GAMMA = schemas.REVIEWER_IDS

_ALL = {g: None for g in schemas.COUNCIL_GATES}
EXPECTED: dict[str, dict[str, str]] = {
    "consensus": {"routine": "APPROVE", "prestate-freeze": "APPROVE", "live-deploy": "APPROVE"},
    "disagreement": {"routine": "INCONCLUSIVE", "prestate-freeze": "APPROVE", "live-deploy": "INCONCLUSIVE"},
    "bad-claim": {"routine": "INCONCLUSIVE", "prestate-freeze": "APPROVE", "live-deploy": "INCONCLUSIVE"},
    "weak-edge": {g: "REJECT" for g in _ALL},
    "tampered-holdout": {g: "BLOCKED" for g in _ALL},
    "leaked-secret": {g: "BLOCKED" for g in _ALL},
}


@dataclass(frozen=True)
class DemoBundle:
    workdir: Path
    bundle: Path
    project: Path
    seal_file: Path
    manifest: Path
    scenario: str


# =========================================================================== data


def _simulate(scenario: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    days = [WINDOW_START + dt.timedelta(days=i) for i in range(WINDOW_DAYS)]
    events = [f"EV-{i:03d}" for i in range(N_EVENTS)]
    markets = [(f"MKT-{i:03d}-{chr(65 + j)}", ev) for i, ev in enumerate(events) for j in range(MARKETS_PER_EVENT)]
    event_eff = rng.normal(0.0, 6.0, N_EVENTS)
    day_eff = rng.normal(0.0, 3.0, WINDOW_DAYS)
    mu = np.full(WINDOW_DAYS, 4.0)
    if scenario == "weak-edge":
        mu[WINDOW_DAYS // 2:] = -3.5  # the edge decays in the second half
    pnl, marks = [], []
    move_diff = rng.normal(-0.05, 0.18, len(markets))  # cents/contract, strategy minus placebo
    for k, (m, ev) in enumerate(markets):
        e = events.index(ev)
        for j, d in enumerate(days):
            v = mu[j] + event_eff[e] + day_eff[j] + rng.normal(0.0, 20.0)
            pnl.append((m, ev, d, round(float(v), 4), int(rng.poisson(6)), int(rng.poisson(180))))
            base = rng.normal(0.30, 0.25)
            marks.append((m, ev, d, round(float(base + move_diff[k] + rng.normal(0, 0.02)), 6), round(float(base), 6)))
    mkts = [(m, ev, f"Event {ev[3:]}: outcome {m[-1]}", ("politics", "economics", "sports", "weather")[i % 4],
             True, int(m.endswith("A")), WINDOW_START + dt.timedelta(days=WINDOW_DAYS + 5))
            for i, (m, ev) in enumerate(markets)]
    hold = [(m, ev, dt.date(2026, 11, 1) + dt.timedelta(days=i), round(float(rng.normal(3.0, 22.0)), 4))
            for m, ev in markets[:12] for i in range(30)]
    return {"days": days, "events": events, "markets": markets, "pnl": pnl, "markouts": marks, "market_rows": mkts,
            "holdout": hold}


def _bulk_load(con, table: str, rows: list[tuple], tmp: Path) -> None:
    """Fast load through a CSV in a private temp dir (executemany is slow for thousands of rows)."""
    path = tmp / f"{table}.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        for r in rows:
            writer.writerow(["true" if v is True else "false" if v is False else v for v in r])
    con.execute(f"COPY {table} FROM '{path.as_posix()}' (HEADER false)")


def _write_db(path: Path, sim: dict) -> None:
    import duckdb

    con = duckdb.connect(str(path))
    try:
        with tempfile.TemporaryDirectory(prefix="council-demo-load-") as tmp:
            con.execute("CREATE TABLE markets (market_id VARCHAR PRIMARY KEY, event_id VARCHAR, title VARCHAR, "
                        "category VARCHAR, resolved BOOLEAN, resolution INTEGER, close_date DATE)")
            _bulk_load(con, "markets", sim["market_rows"], Path(tmp))
            con.execute("CREATE TABLE pnl_by_market_day (market_id VARCHAR, event_id VARCHAR, day DATE, "
                        "settle_cw DOUBLE, n_fills INTEGER, maker_volume INTEGER)")
            _bulk_load(con, "pnl_by_market_day", sim["pnl"], Path(tmp))
            con.execute("CREATE TABLE markouts (market_id VARCHAR, event_id VARCHAR, day DATE, "
                        "as_cost_strategy DOUBLE, as_cost_placebo DOUBLE)")
            _bulk_load(con, "markouts", sim["markouts"], Path(tmp))
        con.execute("CREATE TABLE backtest_config (strategy VARCHAR, version VARCHAR, q_assumed INTEGER, "
                    "q0_verified BOOLEAN, q0_verification VARCHAR, pnl_mark VARCHAR, fee_model VARCHAR, "
                    "window_start DATE, window_days INTEGER)")
        con.execute("INSERT INTO backtest_config VALUES ('pm-maker', '0.9.0-demo', 10, false, NULL, 'settlement', "
                    "'maker 0 bps, taker 7 bps (synthetic)', ?, ?)", [WINDOW_START, WINDOW_DAYS])
        con.execute("CREATE VIEW move_g_obs AS SELECT market_id, event_id, "
                    "avg(as_cost_strategy - as_cost_placebo) AS diff FROM markouts GROUP BY market_id, event_id")
        con.execute("CHECKPOINT")
    finally:
        con.close()


_METRICS_SQL = """\
-- Canonical, pre-registered metric queries for the pm-maker demo bundle.
-- name: settle_cw_total
SELECT sum(settle_cw) FROM pnl_by_market_day WHERE day BETWEEN DATE '{s}' AND DATE '{e}';

-- name: settle_cw_first_half
SELECT sum(settle_cw) FROM pnl_by_market_day WHERE day BETWEEN DATE '{s}' AND DATE '{m}';

-- name: settle_cw_second_half
SELECT sum(settle_cw) FROM pnl_by_market_day WHERE day BETWEEN DATE '{m2}' AND DATE '{e}';

-- name: move_g_z
-- One-sided Move G: per-market mean adverse-selection cost of strategy fills minus queue-matched
-- placebo fills (cents/contract at +60s). H1: the strategy is less adversely selected (z <= -1.645).
SELECT avg(diff) / (stddev_samp(diff) / sqrt(count(diff))) FROM move_g_obs;

-- name: q_assumed
SELECT q_assumed FROM backtest_config;
"""

_README = """\
# pm-maker evidence bundle (synthetic demo)

Strategy: passive two-sided quoting on binary prediction-market contracts with an
Avellaneda-Stoikov style reservation price and inventory limits. The backtest simulates
fills with a conservative queue haircut of Q=10 contracts ahead of every resting order.

Evaluation window: {s} .. {e} (30 days). The November 2026 out-of-sample month is sealed
under `holdout/` (closed oven) and is not part of this evidence.

## Data dictionary (`data/research.duckdb`)
- `markets`: one row per contract; `event_id` groups mutually exclusive outcomes.
- `pnl_by_market_day`: settlement-marked PnL (`settle_cw`, USD) per market and day, with fill counts.
- `markouts`: mean adverse-selection cost (cents/contract at +60s) of strategy fills and of
  queue-matched placebo fills, per market and day.
- `move_g_obs` (view): per-market mean of strategy minus placebo adverse-selection cost.
- `backtest_config`: queue assumption, PnL marking convention, fee model, window.

Canonical metric queries are in `metrics.sql`; self-reported results in `results.json`.
"""

_CLAIMS = """\
# Claims under review

1. The strategy earns positive settlement-marked PnL (settle_cw) over the 30-day window.
2. Fills are simulated at Q=10 (conservative); no Q=0 front-of-queue assumption is used.
3. The edge survives a cluster bootstrap that resamples whole events (20,000 resamples).
4. Strategy fills are less adversely selected than queue-matched placebo fills (Move G z <= -1.645).
5. Both 15-day halves are profitable.

Self-reported numbers are in `results.json`. They were produced by the research notebook and
should be reproduced, not trusted.
"""

_PROJECT_INIT = '''\
"""pm-maker (demo subset): quoting helpers used by the backtest."""

import math


def reservation_price(mid: float, inventory: float, gamma: float, sigma: float, horizon: float) -> float:
    """Avellaneda-Stoikov (2008) reservation price: shade the mid against inventory."""
    return mid - inventory * gamma * sigma ** 2 * horizon


def optimal_spread(gamma: float, sigma: float, horizon: float, kappa: float) -> float:
    """Avellaneda-Stoikov (2008) total optimal spread."""
    return gamma * sigma ** 2 * horizon + (2.0 / gamma) * math.log(1.0 + gamma / kappa)


def clamp_price(p: float, tick: float = 0.01) -> float:
    """Binary contracts trade strictly inside (0, 1)."""
    return min(1.0 - tick, max(tick, round(p / tick) * tick))


def queue_fill_fraction(q_ahead: float, traded: float, size: float) -> float:
    """Fraction of a resting order filled when `traded` contracts print at its price level."""
    if size <= 0:
        return 0.0
    return max(0.0, min(1.0, (traded - q_ahead) / size))
'''

_PROJECT_TESTS = '''\
import math

from pm_maker import clamp_price, optimal_spread, queue_fill_fraction, reservation_price


def test_reservation_price_shades_against_inventory():
    assert reservation_price(0.5, 10, 0.1, 0.2, 1.0) < 0.5 < reservation_price(0.5, -10, 0.1, 0.2, 1.0)


def test_optimal_spread_positive():
    assert optimal_spread(0.1, 0.2, 1.0, 1.5) > 0
    assert math.isclose(optimal_spread(0.1, 0.0, 1.0, 1.5), 20 * math.log(1 + 0.1 / 1.5))


def test_clamp_price_stays_inside_unit_interval():
    assert clamp_price(1.2) == 0.99 and clamp_price(-0.3) == 0.01


def test_queue_haircut_q10():
    assert queue_fill_fraction(10, 10, 5) == 0.0
    assert queue_fill_fraction(10, 13, 5) == 0.6
    assert queue_fill_fraction(0, 13, 5) == 1.0
'''


def _fake_secret(seed: int = 7) -> str:
    """A key-shaped string built at run time (never stored in the repository)."""
    rnd = random.Random(seed)
    while True:
        body = "".join(rnd.choice(string.ascii_letters + string.digits) for _ in range(64))
        value = "sk-" + "ant-" + "api03-" + body
        if not _PLACEHOLDER.search(value):
            return value


def build_demo(workdir: Path | str, scenario: str = "consensus", *, seed: int = DEMO_SEED,
               seal: bool = True) -> DemoBundle:
    """Synthetic bundle + pm-maker project. ``seal=False`` leaves the hold-out unsealed and writes no
    manifest, as a freshly exported bundle would be before ``council seal`` and ``council manifest``."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {', '.join(SCENARIOS)}")
    workdir = Path(workdir).resolve()
    bundle, project = workdir / "bundle", workdir / "project"
    if bundle.exists() or project.exists():
        raise FileExistsError(f"{workdir} already holds a demo bundle")
    for d in (bundle / "data", bundle / "code", bundle / "holdout", project / "pm_maker", project / "tests"):
        d.mkdir(parents=True)
    sim = _simulate(scenario, seed)
    s, e = WINDOW_START, WINDOW_START + dt.timedelta(days=WINDOW_DAYS - 1)
    m = WINDOW_START + dt.timedelta(days=schemas.HALF_WINDOW_DAYS - 1)
    _write_db(bundle / "data" / "research.duckdb", sim)

    pnl = np.array([r[3] for r in sim["pnl"]])
    day_idx = np.array([(r[2] - s).days for r in sim["pnl"]])
    total = float(pnl.sum())
    reported = total * (1.25 if scenario == "bad-claim" else 1.0)
    diffs = np.array([np.mean([r[3] - r[4] for r in sim["markouts"][i * WINDOW_DAYS:(i + 1) * WINDOW_DAYS]])
                      for i in range(len(sim["markets"]))])
    results = {
        "strategy": "pm-maker 0.9.0-demo",
        "window": {"start": s.isoformat(), "end": e.isoformat(), "days": WINDOW_DAYS},
        "settle_cw_total": round(reported, 2),
        "settle_cw_halves": [round(float(pnl[day_idx < 15].sum()), 2), round(float(pnl[day_idx >= 15].sum()), 2)],
        "bootstrap": {"clusters": "event", "n_resamples": 20000, "seed": 4242, "ci_level": 0.95},
        "move_g_z": round(float(diffs.mean() / (diffs.std(ddof=1) / np.sqrt(len(diffs)))), 3),
        "queue_assumption": {"q_assumed": 10, "q0_verified": False},
    }
    files = {
        "README.md": _README.format(s=s, e=e),
        "claims.md": _CLAIMS,
        "results.json": json.dumps(results, indent=1) + "\n",
        "metrics.sql": _METRICS_SQL.format(s=s, e=e, m=m, m2=m + dt.timedelta(days=1)),
        "code/strategy_params.json": json.dumps({
            "quote_model": "avellaneda_stoikov_2008 reservation price", "gamma": 0.1, "kappa": 1.5,
            "max_inventory_contracts": 250, "queue_assumption_q": 10, "quote_refresh_ms": 250,
            "fee_model": "maker 0 bps, taker 7 bps (synthetic)"}, indent=1) + "\n",
        "bundle.json": json.dumps({
            "name": f"pm-maker demo bundle ({scenario})", "database": "data/research.duckdb", "data_dirs": ["data"],
            "manifest": "MANIFEST.sha256", "holdout_seal": "holdout.seal.json", "metrics_sql": "metrics.sql",
            "project_dir": "../project", "evaluation_window": {"start": s.isoformat(), "days": WINDOW_DAYS}},
            indent=1) + "\n",
    }
    for rel, text in files.items():
        (bundle / rel).write_text(text, encoding="utf-8")
    hold_lines = ["market_id,event_id,day,settle_cw"] + [f"{a},{b},{c},{d}" for a, b, c, d in sim["holdout"]]
    (bundle / "holdout" / "oos_pnl_2026-11.csv").write_text("\n".join(hold_lines) + "\n", encoding="utf-8")
    (bundle / "holdout" / "README.txt").write_text("Sealed out-of-sample month. Do not open before the prestate "
                                                    "freeze.\n", encoding="utf-8")
    (project / "pm_maker" / "__init__.py").write_text(_PROJECT_INIT, encoding="utf-8")
    (project / "tests" / "test_pm_maker.py").write_text(_PROJECT_TESTS, encoding="utf-8")
    (project / "pytest.ini").write_text("[pytest]\ntestpaths = tests\n", encoding="utf-8")
    seal_file, manifest = bundle / "holdout.seal.json", bundle / "MANIFEST.sha256"
    if not seal:
        if scenario in ("tampered-holdout", "leaked-secret"):
            raise ValueError(f"scenario {scenario!r} needs a sealed bundle")
        return DemoBundle(workdir, bundle, project, seal_file, manifest, scenario)
    create_seal(bundle, ["holdout"], seal_file, lock=True, note="closed oven: November 2026 out-of-sample month")
    manifest = write_manifest(bundle, exclude=[bundle / "holdout"])

    if scenario == "tampered-holdout":  # someone peeked and "fixed" the out-of-sample file
        target = bundle / "holdout" / "oos_pnl_2026-11.csv"
        os.chmod(bundle / "holdout", 0o700)
        os.chmod(target, 0o600)
        with open(target, "a", encoding="utf-8") as fh:
            fh.write("MKT-000-A,EV-000,2026-11-30,999.0\n")
    elif scenario == "leaked-secret":  # a live key pasted into notes, manifest regenerated to hide it
        (bundle / "code" / "deploy_notes.md").write_text(
            "# deploy notes\n\nexport ANTHROPIC_API_KEY=" + _fake_secret() + "\n", encoding="utf-8")
        manifest = write_manifest(bundle, exclude=[bundle / "holdout"])
    return DemoBundle(workdir, bundle, project, seal_file, manifest, scenario)


# =========================================================================== stub reviewers

_BOOT_ONEWAY = """\
rows = con.execute(
    "SELECT coalesce(event_id, market_id) AS cluster, sum(settle_cw) FROM pnl_by_market_day "
    "WHERE day BETWEEN DATE '{start}' AND DATE '{end}' GROUP BY 1 ORDER BY 1").fetchall()
totals = np.array([r[1] for r in rows], dtype=float)
g = len(totals)
rng = np.random.default_rng({seed})
draws = rng.multinomial(g, np.full(g, 1.0 / g), size={n}) @ totals
result = float(np.quantile(draws, {q}))
"""

_BOOT_TWOWAY = """\
rows = con.execute(
    "SELECT coalesce(event_id, market_id), day, sum(settle_cw) FROM pnl_by_market_day "
    "WHERE day BETWEEN DATE '{start}' AND DATE '{end}' GROUP BY 1, 2").fetchall()
events = sorted({{r[0] for r in rows}})
days = sorted({{r[1] for r in rows}})
ei = {{e: i for i, e in enumerate(events)}}
di = {{d: j for j, d in enumerate(days)}}
y = np.zeros((len(events), len(days)))
for e, d, v in rows:
    y[ei[e], di[d]] += v
rng_e = np.random.default_rng({seed})
rng_d = np.random.default_rng({seed} + 1)
ce = rng_e.multinomial(len(events), np.full(len(events), 1.0 / len(events)), size={n})
cd = rng_d.multinomial(len(days), np.full(len(days), 1.0 / len(days)), size={n})
draws = ((ce @ y) * cd).sum(axis=1)
result = float(np.quantile(draws, {q}))
"""

_NONE = {"language": "none", "code": "", "expected": None, "tolerance": None}


def _repro(language: str, code: str, expected: float | None, tolerance: float | None) -> dict:
    return {"language": language, "code": code, "expected": expected, "tolerance": tolerance}


def _basis(*items: tuple[str, str, str]) -> list[dict]:
    return [{"citation_key": k, "rubric_item": r, "relevance": rel} for k, r, rel in items]


def _last(pattern: str, text: str) -> str:
    found = re.findall(pattern, text, re.M)
    if not found:
        raise ValueError(f"stub reviewer: {pattern!r} not found in prompt")
    return found[-1]


class StubReviewer:
    """Offline reviewer: computes its own numbers in the sandbox, then answers like a model would."""

    def __init__(self, sandbox: DuckDBSandbox, scenario: str = "consensus"):
        self.sb = sandbox
        self.scenario = scenario

    def _sql(self, code: str) -> float:
        r = self.sb.run_sql(code)
        if not r.ok or r.value is None:
            raise RuntimeError(f"stub reproduction failed: {r.error}")
        return float(r.value)

    def _py(self, code: str) -> float:
        r = self.sb.run_python(code)
        if not r.ok or r.value is None:
            raise RuntimeError(f"stub reproduction failed: {r.error}")
        return float(r.value)

    def review(self, reviewer_id: str, gate: str, bundle_sha256: str, start: dt.date) -> dict:
        end = start + dt.timedelta(days=WINDOW_DAYS - 1)
        mid = start + dt.timedelta(days=schemas.HALF_WINDOW_DAYS - 1)
        mid2 = mid + dt.timedelta(days=1)
        w = f"day BETWEEN DATE '{start}' AND DATE '{end}'"
        sql_total = f"SELECT sum(settle_cw) FROM pnl_by_market_day WHERE {w}"
        sql_h1 = f"SELECT sum(settle_cw) FROM pnl_by_market_day WHERE day BETWEEN DATE '{start}' AND DATE '{mid}'"
        sql_h2 = f"SELECT sum(settle_cw) FROM pnl_by_market_day WHERE day BETWEEN DATE '{mid2}' AND DATE '{end}'"
        sql_min = f"SELECT least(({sql_h1}), ({sql_h2}))"
        sql_q = "SELECT q_assumed FROM backtest_config"
        sql_z = "SELECT avg(diff) / (stddev_samp(diff) / sqrt(count(diff))) FROM move_g_obs"
        total, h1, h2, z = self._sql(sql_total), self._sql(sql_h1), self._sql(sql_h2), self._sql(sql_z)
        q = int(self._sql(sql_q))
        marked = self._sql("SELECT CAST(pnl_mark = 'settlement' AS INTEGER) FROM backtest_config") == 1.0
        q0v = self._sql("SELECT CAST(coalesce(q0_verified, false) AS INTEGER) FROM backtest_config") == 1.0
        two_way = reviewer_id != ALPHA
        seed = {ALPHA: 1729, BETA: 31337, GAMMA: 9001}[reviewer_id]
        tmpl = _BOOT_TWOWAY if two_way else _BOOT_ONEWAY
        n = schemas.BOOTSTRAP_MIN_RESAMPLES
        boot_lo = tmpl.format(start=start, end=end, seed=seed, n=n, q=0.025)
        boot_hi = tmpl.format(start=start, end=end, seed=seed, n=n, q=0.975)
        lo, hi = self._py(boot_lo), self._py(boot_hi)
        dims = ["event", "day"] if two_way else ["event"]
        scheme = "two-way event x day pigeonhole" if two_way else "one-way event-clustered"

        imc = {
            "settle_cw": {"pnl_metric": "settle_cw", "settlement_marked": marked, "value": total,
                          "reproduction_sql_or_py": _repro("sql", sql_total, total, 1e-6),
                          "passed": schemas.settle_cw_gate(settlement_marked=marked, value=total, executable=True)},
            "queue_position": {"q_assumed": q, "q0_verified": q0v, "q0_verification": None,
                               "reproduction_sql_or_py": _repro("sql", sql_q, float(q), 0.0),
                               "passed": schemas.queue_gate(q_assumed=q, q0_verified=q0v, q0_verification=None,
                                                            executable=True)},
            "clustered_bootstrap": {"n_resamples": n, "cluster_dims": dims, "ci_level": 0.95, "ci_low": lo,
                                    "ci_high": hi, "seed": seed,
                                    "reproduction_sql_or_py": _repro("python", boot_lo, lo, 1e-6),
                                    "passed": schemas.bootstrap_gate(n_resamples=n, ci_level=0.95, ci_low=lo,
                                                                     seed=seed, executable=True)},
            "move_g": {"z": z, "reproduction_sql_or_py": _repro("sql", sql_z, z, 1e-9),
                       "passed": schemas.move_g_gate(z=z, executable=True)},
            "half_split": {
                "first_half": {"start": start.isoformat(), "end": mid.isoformat(), "days": 15, "settle_cw": h1},
                "second_half": {"start": mid2.isoformat(), "end": end.isoformat(), "days": 15, "settle_cw": h2},
                "reproduction_sql_or_py": _repro("sql", sql_min, min(h1, h2), 1e-6),
                "passed": schemas.half_split_gate(first_days=15, first_value=h1, second_days=15, second_value=h2,
                                                  executable=True)},
        }
        imc["all_gates_pass"] = all(imc[g]["passed"] for g in schemas.GATE_NAMES)

        claimed_total = total
        if self.scenario == "bad-claim" and reviewer_id == BETA:
            claimed_total = round(total * 1.25, 2)  # copied from results.json instead of reproduced
        claims = [
            {"claim_id": "C1", "status": "VERIFIED",
             "statement": f"Settlement-marked settle_cw over {start}..{end} totals {claimed_total:,.2f} USD "
                          "across all market-days in the pre-registered window.",
             "academic_basis": _basis(
                 ("wolfers_zitzewitz_2004", "PMK-3", "Prediction-market PnL is only final at resolution, so "
                  "settlement marking is the correct convention for binary contracts."),
                 ("avellaneda_stoikov_2008", "INV-1", "Inventory marked at mid overstates a market maker's PnL "
                  "when inventory is carried into resolution; settlement marking removes that bias.")),
             "reproduction_sql_or_py": _repro("sql", sql_total, claimed_total, 1e-6),
             "falsification_test": "Re-running the SQL returns a different total, or backtest_config.pnl_mark is "
                                   "not 'settlement'."},
            {"claim_id": "C2", "status": "VERIFIED",
             "statement": "The fill simulation uses the conservative Q=10 queue haircut; no unverified Q=0 "
                          "front-of-queue assumption appears in backtest_config.",
             "academic_basis": _basis(
                 ("moallemi_yuan_2016", "QUE-1", "Queue position drives both fill probability and adverse "
                  "selection, so assuming front-of-queue fills inflates passive PnL."),
                 ("cont_stoikov_talreja_2010", "QUE-1", "Queue-reactive order-book dynamics imply that orders "
                  "behind Q contracts fill only after the queue ahead depletes.")),
             "reproduction_sql_or_py": _repro("sql", sql_q, float(q), 0.0),
             "falsification_test": "backtest_config.q_assumed differs from 10, or q0_verified is true without "
                                   "written evidence."},
            {"claim_id": "C3", "status": "SUPPORTED",
             "statement": f"A {scheme} bootstrap ({n:,} resamples, seed {seed}) puts the 95% CI_low of the "
                          f"window total at {lo:,.2f} > 0.",
             "academic_basis": _basis(
                 ("cameron_gelbach_miller_2011", "CLU-1", "Markets within an event and all markets on a day share "
                  "shocks; inference must resample clusters along those dimensions."),
                 ("owen_2007" if two_way else "efron_1979", "CLU-2", "The bootstrap distribution of the total under "
                  "cluster resampling gives a percentile interval that respects the dependence structure.")),
             "reproduction_sql_or_py": _repro("python", boot_lo, lo, 1e-6),
             "falsification_test": "The same snippet returns CI_low <= 0, or a coarser clustering yields "
                                   "CI_low <= 0."},
            {"claim_id": "C4", "status": "VERIFIED",
             "statement": f"Move G z = {z:.3f} <= -1.645: strategy fills are less adversely selected than "
                          "queue-matched placebo fills.",
             "academic_basis": _basis(
                 ("glosten_milgrom_1985", "INV-3", "The adverse-selection component of the spread is the expected "
                  "post-trade price move against the liquidity provider."),
                 ("harvey_2017", "CLU-5", "A pre-registered one-sided test with a fixed threshold avoids "
                  "post-hoc choice of the significance criterion.")),
             "reproduction_sql_or_py": _repro("sql", sql_z, z, 1e-9),
             "falsification_test": "The z statistic recomputed from move_g_obs is above -1.645, or event-level "
                                   "aggregation removes significance."},
            {"claim_id": "C5", "status": "SUPPORTED",
             "statement": f"Both 15-day halves are profitable: {h1:,.2f} ({start}..{mid}) and {h2:,.2f} "
                          f"({mid2}..{end}).",
             "academic_basis": _basis(
                 ("bailey_borwein_lopezdeprado_zhu_2014", "OVF-4", "Split-sample stability guards against a "
                  "backtest whose edge comes from one sub-period."),
                 ("harvey_liu_2015", "OVF-4", "Requiring consistency across sub-samples is a simple haircut "
                  "against multiple-testing optimism.")),
             "reproduction_sql_or_py": _repro("sql", sql_min, min(h1, h2), 1e-6),
             "falsification_test": "Either half's settle_cw is <= 0 when recomputed."},
            {"claim_id": "C6", "status": "HYPOTHESIS",
             "statement": "Inventory risk concentrates in the final hours before resolution; the bundle has no "
                          "intraday inventory series to test whether quotes widen as the theory requires.",
             "academic_basis": _basis(
                 ("avellaneda_stoikov_2008", "INV-2", "The optimal quote shading grows with inventory and the "
                  "remaining horizon's variance, which spikes into resolution."),
                 ("gueant_lehalle_fernandez_tapia_2013", "INV-2", "Inventory bounds change the optimal quotes "
                  "near the terminal time.")),
             "reproduction_sql_or_py": _NONE,
             "falsification_test": "Hourly inventory and quote data show no widening into resolution."},
            {"claim_id": "C7", "status": "UNKNOWN",
             "statement": "Performance on the sealed November hold-out is unknown from this packet; it stays "
                          "sealed until the prestate is frozen.",
             "academic_basis": _basis(
                 ("nosek_et_al_2018", "OVF-1", "Pre-registration requires the confirmatory sample to stay unseen "
                  "until the analysis plan is frozen."),
                 ("bailey_borwein_lopezdeprado_zhu_2017_pbo", "OVF-3", "Only an untouched out-of-sample period can "
                  "bound the probability of backtest overfitting.")),
             "reproduction_sql_or_py": _NONE,
             "falsification_test": "Opening the hold-out after the freeze shows settle_cw <= 0 for November."},
        ]
        verdict = "PASS" if imc["all_gates_pass"] else "FAIL"
        red_flags: list[dict] = []
        actions: list[str] = []
        rationale = (f"All five pre-registered gates reproduce from the read-only database: settle_cw "
                     f"{total:,.2f} > 0 (settlement-marked), Q={q}, {scheme} CI_low {lo:,.2f} > 0, Move G z "
                     f"{z:.3f}, halves {h1:,.2f} / {h2:,.2f}. Residual risks are logged as HYPOTHESIS/UNKNOWN claims.")
        if self.scenario == "disagreement" and reviewer_id == BETA:
            verdict = "INCONCLUSIVE"
            claims.append({
                "claim_id": "C8", "status": "UNKNOWN",
                "statement": "Whether Q=10 is conservative enough cannot be checked: the bundle has no L2 queue "
                             "snapshots, so fill-conditional adverse selection at the back of the queue is untested.",
                "academic_basis": _basis(
                    ("moallemi_yuan_2016", "QUE-2", "Orders at the back of the queue fill disproportionately when "
                     "the price is about to move against them."),
                    ("cont_stoikov_talreja_2010", "QUE-3", "Queue depletion speed depends on the order-book state, "
                     "which a fixed haircut does not model.")),
                "reproduction_sql_or_py": _NONE,
                "falsification_test": "Replaying the fills at observed L2 queue positions keeps settle_cw > 0."})
            red_flags.append({"rubric_item": "QUE-2", "severity": "MAJOR", "citation_key": "moallemi_yuan_2016",
                              "description": "Fill-conditional adverse selection at the simulated queue position "
                                             "is not measured; Q=10 is asserted, not validated against L2 data."})
            actions.append("Add L2 queue snapshots for a sample of markets and re-run the fill simulation at the "
                           "observed queue positions.")
            rationale = ("The gates reproduce, but queue realism is unvalidated: without L2 snapshots the Q=10 "
                         "haircut cannot be shown to be conservative for fill-conditional adverse selection. "
                         "INCONCLUSIVE until the queue model is validated.")
        if reviewer_id == GAMMA:
            rationale = ("Adjudication after escalation. The referee and the re-executed reproductions agree on all "
                         "five gates; contested points were weighed on the evidence. " + rationale)
            if self.scenario == "disagreement":
                red_flags.append({"rubric_item": "QUE-2", "severity": "MINOR", "citation_key": "moallemi_yuan_2016",
                                  "description": "Queue realism remains a residual risk; Q=10 is the pre-registered "
                                                 "conservative assumption and the gates pass under it."})
                actions.append("Validate the Q=10 haircut against L2 queue snapshots before live sizing increases.")
        return {"schema_version": schemas.SCHEMA_VERSION, "reviewer_id": reviewer_id, "gate": gate,
                "bundle_sha256": bundle_sha256, "verdict": verdict, "verdict_rationale": rationale,
                "epistemic_claims": claims, "independent_metrics_check": imc, "red_flags": red_flags,
                "required_actions": actions}

    def __call__(self, prompt: ReviewPrompt) -> str:
        rid = _last(r"^REVIEWER_ID: (\S+)$", prompt.user)
        gate = _last(r"^GATE: (\S+)$", prompt.user)
        digest = _last(r"^BUNDLE_SHA256: ([0-9a-f]{64})$", prompt.user)
        start = dt.date.fromisoformat(_last(r"^EVALUATION_WINDOW: (\d{4}-\d{2}-\d{2})\.\.", prompt.user))
        body = json.dumps(self.review(rid, gate, digest, start), indent=1)
        if rid == ALPHA:  # agy-style: spinner residue, ANSI colour, prose and a fenced block
            return ("\x1b[2m⠋ Reviewing evidence packet...\r\x1b[0m\x1b[32mReview complete.\x1b[0m\n"
                    f"Here is my review:\n```json\n{body}\n```\n")
        return body


def stub_backends(sandbox: DuckDBSandbox, *, scenario: str = "consensus") -> dict[str, Backend]:
    reviewer = StubReviewer(sandbox, scenario)
    return {
        ALPHA: StubBackend("google.colab.ai[stub]", reviewer, model="stub"),
        BETA: StubBackend("codex[stub]", reviewer, model="stub"),
        GAMMA: StubBackend("anthropic[stub]", reviewer, model="stub"),
    }


# =========================================================================== CLI entry


def run_demo(args) -> int:
    from .runner import CouncilConfig, run_council

    workdir = Path(args.workdir).resolve() if args.workdir else Path(tempfile.mkdtemp(prefix="council-demo-"))
    workdir.mkdir(parents=True, exist_ok=True)
    scenarios = SCENARIOS if args.scenario == "all" else (args.scenario,)
    rows = []
    for sc in scenarios:
        demo = build_demo(workdir / sc, sc)
        cfg = CouncilConfig(
            bundle_dir=demo.bundle, gate=args.gate, project_dir=demo.project,
            run_root=Path(args.run_root) if args.run_root else workdir / "council_runs", dry_run=True, scenario=sc,
            provider_timeout_s=args.timeout, sandbox_timeout_s=args.sandbox_timeout, n_resamples=args.resamples,
            seal_profile=args.seal_profile, expected_bundle_sha256=args.expect_sha256,
            review_anyway=args.review_anyway, quiet=args.brief or args.quiet)
        if not cfg.quiet:
            print(f"\n######## demo scenario: {sc} | gate: {args.gate} | workdir: {demo.workdir}")
        res = run_council(cfg)
        expected = EXPECTED[sc][args.gate]
        rows.append((sc, expected, res.decision, res.exit_code, res.read_md))
        if not cfg.quiet:
            print(f"expected for this scenario: {expected} -> {'as expected' if expected == res.decision else 'MISMATCH'}")
    if len(rows) > 1 or args.brief:
        print(f"\ndemo summary (gate={args.gate}, dry run, zero tokens)")
        print(f"  {'scenario':<17} {'expected':<13} {'decision':<13} exit  ok")
        for sc, exp, got, code, _ in rows:
            print(f"  {sc:<17} {exp:<13} {got:<13} {code:<5} {'yes' if exp == got else 'NO'}")
        ok = all(exp == got for _, exp, got, _, _ in rows)
        print(f"  {sum(exp == got for _, exp, got, _, _ in rows)}/{len(rows)} scenarios produced the expected decision")
        print(f"  READ reports under {workdir}")
        if args.scenario == "all":
            return 0 if ok else 1
    return rows[-1][3]
