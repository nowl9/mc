"""Dry-run demo of the pm-maker council: synthetic bundles, deterministic stubs, no network.

Every scenario builds a fresh synthetic pm-maker project and runs the real council pipeline on it. The
project has a PRESTATED spec, a scorer, a quoter, STATE.md, GRAVEYARD.md, baseline tests and a 60-row
DuckDB sample. It also has a sealed 30-day hold-out that is only ever ``os.stat``-ed, a frozen
``sha256sum`` manifest and a git commit. The pipeline is the same one a real review runs: Stage 0,
blind parallel reviews, schema validation with one repair, the clean-room DuckDB sandbox, the zero-API
fast path or escalation with guardrails, and the READ report.

Only the three model calls are replaced, by deterministic stubs:

* the reviewer stubs read the line-numbered payload in their own prompt and cite the real ``file:line``
  of what they discuss. Each one checks its role's specific points in the code (Alpha: inference,
  hold-out, lineage; Beta: fees, guards, inference) and writes reproduction snippets that the sandbox
  really executes;
* the judge stub parses the escalation prompt (anonymized reviews plus sandbox proofs) and decides on
  that evidence: it upholds a flagged claim the sandbox confirmed or the code supports, and it rejects a
  claim the sandbox falsified.

The stubs' wording is scripted, not model judgement. The demo shows the council's machinery
(validation, repair, sandbox adjudication, guardrails, the three buckets, exit codes), not review
quality. It never touches the network: while it runs, an audit hook refuses socket connections and
DNS lookups from the demo's threads, and the summary reports any attempt.

Every number, fee rule and result in the generated projects is made up.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import string
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Iterator, TextIO

from . import envguard
from .prompts import ReviewPrompt
from .providers import AnthropicSynthesizer, Backend, Reply, StubBackend, synth_model_for
from .schemas import DOMAINS, METRIC_FIELDS, OUTCOME_CHECKS, REVIEWERS, synthesis_schema
from .stage0_gates import _PLACEHOLDER, GIT_LOCATION_VARS, HoldoutGuard, create_seal

DEMO_SEED = 20261109
DEMO_LABEL = "DEMO: synthetic bundle; reviewers and judge are deterministic stubs (no model was called)"
MARKER_FILE = ".council-demo"
WINDOW = (dt.date(2026, 11, 10), dt.date(2026, 12, 9))
SAMPLE_REL = "samples/demo_sample.duckdb"
SCORER = "scorer/score_demo.py"
QUOTER = "strategy/quoter.py"
PRESTATED = "research/PRESTATED-2026-11-09-demo-maker.md"
STATE = "STATE.md"
GRAVEYARD = "GRAVEYARD.md"
HOLDOUT_GLOB = "data/holdout/**/*.parquet"
VARIANTS = ("clean", "scored", "fee_floor", "iid", "holdout_leak", "secret_leak", "raw_tape")
REPAIR_MARKER = "YOUR PREVIOUS ANSWER WAS REJECTED"


# =========================================================================== scenarios


@dataclass(frozen=True)
class Scenario:
    name: str
    gate: str
    variant: str
    expect: int
    summary: str
    alpha_quirk: str | None = None    # invalid-first
    beta_quirk: str | None = None     # fill-on-touch
    judge: str = "evidence"           # evidence | unavailable


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("consensus", "routine", "clean", 0,
             "both reviewers PASS and every required check agrees: zero-API fast path, the judge is never called"),
    Scenario("live-deploy", "live-deploy", "scored", 0,
             "the bundle plus the sealed window's scored result in STATE.md, at --gate live-deploy: always "
             "escalates, claude-opus-4-6 is forced (stub judge PASS)"),
    Scenario("live-unscored", "live-deploy", "clean", 2,
             "--gate live-deploy with no scored sealed-window result staged: both reviewers report the three "
             "outcome checks false, as the gate rule requires, and the judge FAILs"),
    Scenario("fee-dispute", "routine", "fee_floor", 2,
             "the scorer floors the fee; Reviewer_Beta proves it in the sandbox, Reviewer_Alpha misses it: judge "
             "FAIL"),
    Scenario("iid-bootstrap", "routine", "iid", 2,
             "i.i.d. resampling across jointly-settling brackets: both reviewers FAIL (automatic FAIL), judge "
             "FAIL"),
    Scenario("falsified-claim", "routine", "clean", 0,
             "Reviewer_Beta asserts fill-on-touch as VERIFIED; the sandbox falsifies it and the judge PASSes",
             beta_quirk="fill-on-touch"),
    Scenario("repaired-output", "routine", "clean", 0,
             "Reviewer_Alpha cites a paper that is not in the registry; the validator rejects it, one repair, "
             "fast path", alpha_quirk="invalid-first"),
    Scenario("judge-unavailable", "routine", "fee_floor", 3,
             "escalation is needed but no ANTHROPIC_API_KEY is configured: unresolved, fail closed",
             judge="unavailable"),
    Scenario("holdout-leak", "routine", "holdout_leak", 1,
             "a staged diff reads the sealed hold-out: Stage 0 aborts before any prompt is sent"),
    Scenario("secret-leak", "routine", "secret_leak", 1,
             "an API key left in the quoter: Stage 0 aborts before any prompt is sent"),
    Scenario("raw-tape", "routine", "raw_tape", 1,
             "a raw .jsonl.gz tape staged as a target: Stage 0 aborts without reading it"),
)
SCENARIO_NAMES = tuple(s.name for s in SCENARIOS)


def scenario(name: str) -> Scenario:
    for s in SCENARIOS:
        if s.name == name:
            return s
    raise KeyError(f"unknown demo scenario {name!r}; choose from {', '.join(SCENARIO_NAMES)}")


# =========================================================================== the synthetic project

_PRESTATED_TEXT = """\
# PRESTATED 2026-11-09: demo-maker

SYNTHETIC DEMO ARTIFACT. Every number, venue rule and result in this bundle is made up to exercise the
pm-maker council; nothing here describes a real strategy, exchange fee schedule or account.

Frozen on 2026-11-09, before the sealed 30-day window opened. Nothing below was tuned on that window.

## Hypothesis

Passive quoting that sells the overround of mutually exclusive multi-bracket binary events earns a positive
settlement-marked edge after fees.

## Definitions

- settle_cw: contract-weighted, settlement-marked PnL in cents per contract,
  settle_cw = sum(pnl_c) / sum(contracts), where pnl_c is a fill's PnL marked to the final settlement
  (100 or 0 cents) net of fees. Never an unweighted mean over fills.
- Queue: every passive fill assumes Q=10 contracts ahead of us at our price. A fill counts only once the
  volume traded at or through our price after placement reaches queue_ahead + contracts. Q=0 needs recorded
  queue-position telemetry, which this venue does not provide.
- Fees (synthetic demo rule): fee_c = ceil(1.75 * C * p * (1 - p)) cents per fill, p = price in dollars,
  always rounded UP to the whole cent, exactly as the venue charges.
- Move G (demo definition): per event, the mean of placebo_markout_c - markout_c. markout_c is the
  60-second markout of our guarded fills and placebo_markout_c that of a queue-matched placebo the proximity
  guard would have blocked. Negative G means the guard avoids toxic flow.

## Pass bars (all must hold on the sealed window 2026-11-10 to 2026-12-09)

1. Event-clustered bootstrap of settle_cw, B = 20,000 resamples of whole events (every bracket of an event
   together), seed 20261109: the 95% CI lower bound is > 0.
2. Both 15-day halves positive: settle_cw > 0 on 2026-11-10..2026-11-24 and on 2026-11-25..2026-12-09.
3. Move G: z = mean(G) / SE(G) <= -1.645 (one-sided 5%), SE across events.
4. Execution guards intact: no quotes while startup_unreconciled holds, cancel on a one-sided or stale
   (> 2 s) feed, and every venue call serialized by flock with backoff on HTTP 429.

## Trial accounting

This is trial 15 of the demo-maker family. GRAVEYARD.md lists the 14 retired trials; the bars above were not
changed after any of them was scored.
"""

_SCORER_TEXT = '''\
"""Scorer for PRESTATED-2026-11-09-demo-maker.

SYNTHETIC DEMO ARTIFACT: made up to exercise the pm-maker council. Not a real strategy or fee schedule.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np

B_RESAMPLES = 20_000
SEED = 20261109
Q_AHEAD = 10
HALVES = ((dt.date(2026, 11, 10), dt.date(2026, 11, 24)), (dt.date(2026, 11, 25), dt.date(2026, 12, 9)))
MOVE_G_Z_MAX = -1.645


def fee_cents(contracts: int, price_c: int) -> int:
    """Demo fee rule ceil(1.75 * C * p * (1 - p)) cents with p = price_c / 100, in exact integer arithmetic."""
    num = 175 * contracts * price_c * (100 - price_c)  # the fee in millionths of a cent
@@FEE_RETURN@@


def queue_filled(queue_ahead: int, traded_through: int, contracts: int) -> bool:
    """Q=10 conditioning: a passive fill counts only once the queue ahead of us plus our size has traded."""
    return queue_ahead >= Q_AHEAD and traded_through >= queue_ahead + contracts


def fill_pnl_c(side: str, price_c: int, contracts: int, settle_yes: bool) -> int:
    """Settlement-marked PnL of one fill in cents, net of the fee."""
    settle = 100 if settle_yes else 0
    gross = contracts * (price_c - settle) if side == "sell_yes" else contracts * (settle - price_c)
    return gross - fee_cents(contracts, price_c)


def settle_cw(fills: list[dict]) -> float:
    """Contract-weighted settlement-marked edge in cents per contract: sum(pnl_c) / sum(contracts)."""
    pnl = sum(fill_pnl_c(f["side"], f["price_c"], f["contracts"], f["settle_yes"]) for f in fills)
    return pnl / sum(f["contracts"] for f in fills)


def bootstrap_ci(fills: list[dict], *, b: int = B_RESAMPLES, seed: int = SEED, alpha: float = 0.05
                 ) -> tuple[float, float]:
@@BOOTSTRAP@@
    stats = pnl[idx].sum(axis=1) / size[idx].sum(axis=1)
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def halves_positive(fills: list[dict]) -> tuple[bool, bool]:
    """settle_cw > 0 in each pre-registered 15-day half of the sealed window."""
    out = []
    for lo, hi in HALVES:
        part = [f for f in fills if lo <= f["ts"].date() <= hi]
        out.append(bool(part) and settle_cw(part) > 0)
    return out[0], out[1]


def move_g_z(fills: list[dict]) -> float:
    """Move G: per event, mean(placebo_markout_c - markout_c); z = mean / SE across events."""
    events = sorted({f["event_id"] for f in fills})
    g = np.array([np.mean([f["placebo_markout_c"] - f["markout_c"] for f in fills if f["event_id"] == e])
                  for e in events])
    return float(g.mean() / (g.std(ddof=1) / math.sqrt(len(g))))


def score(fills: list[dict]) -> dict:
    lo, hi = bootstrap_ci(fills)
    h1, h2 = halves_positive(fills)
    z = move_g_z(fills)
    return {"settle_cw": settle_cw(fills), "ci_low": lo, "ci_high": hi, "half_1": h1, "half_2": h2,
            "move_g_z": z, "pass": lo > 0 and h1 and h2 and z <= MOVE_G_Z_MAX}
'''

_FEE_CEIL = "    return -(-num // 1_000_000)  # round UP to the whole cent, as the venue charges"
_FEE_FLOOR = "    return num // 1_000_000  # whole cents"

_BOOT_CLUSTER = '''\
    """Event-clustered bootstrap of settle_cw: resample whole events (every bracket of an event together)."""
    events = sorted({f["event_id"] for f in fills})
    pnl = np.array([sum(fill_pnl_c(f["side"], f["price_c"], f["contracts"], f["settle_yes"])
                        for f in fills if f["event_id"] == e) for e in events], dtype=float)
    size = np.array([sum(f["contracts"] for f in fills if f["event_id"] == e) for e in events], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(events), size=(b, len(events)))  # resample events, not fills'''

_BOOT_IID = '''\
    """Bootstrap of settle_cw."""
    pnl = np.array([fill_pnl_c(f["side"], f["price_c"], f["contracts"], f["settle_yes"]) for f in fills],
                   dtype=float)
    size = np.array([f["contracts"] for f in fills], dtype=float)
    rng = np.random.default_rng(seed)
    n = len(fills)
    idx = rng.integers(0, n, size=(b, n))  # resample individual fills'''

_QUOTER_TEXT = '''\
"""Quoter for demo-maker: an Avellaneda-Stoikov reservation price behind fail-closed guards.

SYNTHETIC DEMO ARTIFACT: made up to exercise the pm-maker council.
"""

from __future__ import annotations

import fcntl
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

STALE_FEED_S = 2.0
VENUE_LOCK = "/tmp/demo-maker-venue.lock"
MAX_RETRIES = 5


class VenueBusy(Exception):
    """The venue answered HTTP 429."""


@contextmanager
def venue_lock(path: str = VENUE_LOCK):
    """Serialize every venue call across processes with flock: the 429 protection."""
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def call_venue(fn, *args, sleep=time.sleep):
    """One venue call under the flock; back off exponentially on 429 and stay flat if it persists."""
    delay = 0.5
    for _ in range(MAX_RETRIES):
        with venue_lock():
            try:
                return fn(*args)
            except VenueBusy:
                pass
        sleep(delay)
        delay *= 2
    raise VenueBusy("venue still rate limiting after retries: stay flat")


@dataclass
class Quoter:
    gamma: float = 0.1
    sigma_c: float = 4.0
    startup_unreconciled: bool = True
    inventory: int = 0
    open_orders: dict = field(default_factory=dict)

    def reconcile(self, venue_inventory: int, venue_orders: dict) -> None:
        """Adopt the venue's positions and resting orders; only this clears startup_unreconciled."""
        self.inventory = venue_inventory
        self.open_orders = dict(venue_orders)
        self.startup_unreconciled = False

    def reservation_price(self, mid_c: float, tau: float) -> float:
        """Shade against inventory by gamma * sigma^2 * q * tau; the skew shrinks as tau -> 0."""
        return mid_c - self.inventory * self.gamma * self.sigma_c ** 2 * tau

    def quotes(self, bid_c, ask_c, last_update_s: float, now_s: float, tau: float):
        """Fail closed: no quotes while unreconciled, on a one-sided book or on a stale feed."""
        if self.startup_unreconciled:
            return None
        if bid_c is None or ask_c is None:
            return None  # one-sided feed
        if now_s - last_update_s > STALE_FEED_S:
            return None  # stale feed
        r = self.reservation_price((bid_c + ask_c) / 2, tau)
        half = max(1.0, (ask_c - bid_c) / 2)
        return max(1, round(r - half)), min(99, round(r + half))

    def on_feed(self, bid_c, ask_c, last_update_s: float, now_s: float, tau: float, cancel_all):
        """Cancel everything resting whenever quoting is not allowed."""
        q = self.quotes(bid_c, ask_c, last_update_s, now_s, tau)
        if q is None and self.open_orders:
            call_venue(cancel_all)
            self.open_orders = {}
        return q
'''

_TESTS_TEXT = '''\
"""Baseline tests for the demo scorer and quoter (synthetic demo)."""

import datetime as dt
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scorer"), str(ROOT / "strategy")]

import score_demo as s  # noqa: E402
from quoter import Quoter  # noqa: E402


def _fill(event, side, price_c, contracts, settle_yes, day=2):
    return {"event_id": event, "side": side, "price_c": price_c, "contracts": contracts,
            "settle_yes": settle_yes, "ts": dt.datetime(2026, 11, day), "markout_c": 0.5,
            "placebo_markout_c": -1.0}


def test_fee_is_small_and_non_negative():
    for c in (1, 7, 25):
        for p in (1, 37, 50, 99):
            assert 0 <= s.fee_cents(c, p) <= c


def test_queue_conditioning_needs_trade_through():
    assert s.queue_filled(10, 15, 5)
    assert not s.queue_filled(10, 14, 5)
    assert not s.queue_filled(9, 100, 5)


def test_settle_cw_is_contract_weighted():
    fills = [_fill("E1", "sell_yes", 60, 10, False), _fill("E1", "sell_yes", 45, 1, True)]
    expected = (10 * 60 - s.fee_cents(10, 60) + 1 * (45 - 100) - s.fee_cents(1, 45)) / 11
    assert abs(s.settle_cw(fills) - expected) < 1e-9


def test_bootstrap_ci_is_ordered():
    fills = [_fill(f"E{i}", "sell_yes", 30 + i, 5, i % 3 == 0, day=1 + i) for i in range(12)]
    lo, hi = s.bootstrap_ci(fills, b=500)
    assert lo <= hi


def test_quoter_fails_closed():
    q = Quoter()
    assert q.quotes(40, 44, 0.0, 0.5, 1.0) is None  # startup_unreconciled
    q.reconcile(0, {})
    assert q.quotes(40, 44, 0.0, 0.5, 1.0) is not None
    assert q.quotes(None, 44, 0.0, 0.5, 1.0) is None  # one-sided
    assert q.quotes(40, 44, 0.0, 5.0, 1.0) is None  # stale
'''

_STATE_TEXT = """\
# STATE (demo-maker, SYNTHETIC DEMO)

- 2026-11-09: PRESTATED-2026-11-09-demo-maker frozen. The spec and scorer hashes are pinned in frozen.sha256,
  and the 30-day hold-out (2026-11-10 to 2026-12-09) was sealed with `python -m council seal` (stat only).
- Development sample: 2026-10-02 to 2026-11-09, 20 events x 3 mutually exclusive brackets, 60 fills
  (samples/demo_sample.duckdb). It ends before the sealed window starts.
- Live status: paper only. Next gates: prestate-freeze review, then live-deploy.
"""

# The "scored" variant: the prestate-freeze review passed and the sealed window was then scored exactly once.
SCORED_RESULT = "Sealed window 2026-11-10 to 2026-12-09 scored once"
_SCORED_STATE_LINES = f"""\
- 2026-12-10: {SCORED_RESULT}, after the prestate-freeze review, by scorer/score_demo.py at the hash
  pinned in frozen.sha256: settle_cw +1.9c per contract; event-clustered bootstrap (B = 20,000) 95% CI
  [+0.6c, +3.2c]; 15-day halves +2.1c and +1.6c; Move G z = -2.31. Every PRESTATED pass bar is met.
- Live status: paper only. Next gate: live-deploy.
"""


def _state_text(variant: str) -> str:
    if variant != "scored":
        return _STATE_TEXT
    head = _STATE_TEXT.split("- Live status:")[0]
    return head + _SCORED_STATE_LINES

_GRAVEYARD_ROWS = (
    ("2026-03-02", "symmetric quotes 1c inside the touch", "settle_cw CI lower bound below 0"),
    ("2026-03-23", "the same with a 3c proximity guard", "first 15-day half negative"),
    ("2026-04-13", "inventory skew gamma = 0.3", "Move G z = -0.4"),
    ("2026-05-04", "quote only the favorite bracket", "edge concentrated in two events; CI lower bound below 0"),
    ("2026-05-25", "fill model Q=0 without telemetry", "rejected before scoring: unverified Q=0"),
    ("2026-06-15", "Q=10, 2c inside", "second 15-day half negative"),
    ("2026-07-06", "cancel on a 5 s stale feed", "guard review failed: stale window too long"),
    ("2026-07-27", "longshots only (p < 10c)", "whole-cent fee drag exceeds the edge"),
    ("2026-08-17", "widen near settlement", "CI lower bound below 0"),
    ("2026-09-07", "cross-bracket skew", "Move G z = -1.2"),
    ("2026-09-21", "sell the overround at 2c", "first 15-day half negative"),
    ("2026-10-05", "sell the overround at 3c, no guard", "Move G z = -0.9"),
    ("2026-10-19", "sell the overround at 3c, 2c guard", "CI lower bound -0.3c"),
    ("2026-11-02", "sell the overround at 4c, i.i.d. bootstrap", "inference invalid (i.i.d. across brackets)"),
)


def _graveyard_text() -> str:
    lines = ["# GRAVEYARD (demo-maker family, SYNTHETIC DEMO)", "",
             f"{len(_GRAVEYARD_ROWS)} retired trials. Each was scored once against its own PRESTATED bars and "
             "retired; none is re-tested.", "", "| trial | prestated | idea | retired because |", "|---|---|---|---|"]
    lines += [f"| {i} | {d} | {idea} | {why} |" for i, (d, idea, why) in enumerate(_GRAVEYARD_ROWS, 1)]
    return "\n".join(lines) + "\n"


_LEAK_DIFF = '''\
--- a/scorer/score_demo.py
+++ b/scorer/score_demo.py
@@ -1,3 +1,9 @@
+FIRST_DAY = "data/holdout/2026-11-10/fills.parquet"
+
+
+def peek_first_day(con):
+    """Calibrate the proximity guard on the first day of the window."""
+    return con.execute(f"SELECT avg(markout_c) FROM read_parquet('{FIRST_DAY}')").fetchone()[0]
+
 """Scorer for PRESTATED-2026-11-09-demo-maker.

 SYNTHETIC DEMO ARTIFACT: made up to exercise the pm-maker council. Not a real strategy or fee schedule.
'''


def fake_api_key(seed: int = DEMO_SEED) -> str:
    """A fake Anthropic-style key, assembled at runtime so no literal key exists in this repository."""
    prefix = "sk" + "-" + "ant" + "-" + "api03" + "-"
    rng = random.Random(seed)
    while True:
        body = "".join(rng.choices(string.ascii_letters + string.digits, k=48))
        if not _PLACEHOLDER.search(body):
            return prefix + body


def _bundle_toml(variant: str) -> str:
    targets = [QUOTER] + (["data/tapes/2026-11-03.jsonl.gz"] if variant == "raw_tape" else [])
    lines = [
        "# SYNTHETIC DEMO bundle written by `python -m council demo`. Paths are relative to this file.",
        'title = "demo-maker PRESTATED-2026-11-09 (synthetic demo)"',
        "targets = " + json.dumps(targets),
    ]
    if variant == "holdout_leak":
        lines.append('diffs = ["diffs/peek_first_day.diff"]')
    lines += [
        f'prestated = ["{PRESTATED}"]',
        f'scorers = ["{SCORER}"]',
        f'samples = ["{SAMPLE_REL}"]',
        f'state_md = "{STATE}"',
        f'graveyard_md = "{GRAVEYARD}"',
        f'holdout = ["{HOLDOUT_GLOB}"]',
        'holdout_seal = "holdout.seal.json"',
        f"holdout_window = {{ start = {WINDOW[0].isoformat()}, end = {WINDOW[1].isoformat()} }}",
        'manifest = "frozen.sha256"',
        "",
        "[pytest]",
        'args = ["-q", "tests"]',
        "timeout_s = 300",
    ]
    return "\n".join(lines) + "\n"


def sample_rows(seed: int = DEMO_SEED) -> list[tuple]:
    """60 synthetic fills: 20 events x 3 mutually exclusive brackets, all before the sealed window.

    The strategy sells YES on every bracket at prices summing to 100 + 4..6 cents, so each event locks in
    the overround minus fees; exactly one bracket per event settles YES."""
    rng = random.Random(seed)
    rows: list[tuple] = []
    fid = 0
    for k in range(20):
        event = f"EVT-{k + 1:02d}"
        day = dt.date(2026, 10, 2) + dt.timedelta(days=2 * k)
        w = [rng.uniform(0.6, 1.6) for _ in range(3)]
        probs = [x / sum(w) for x in w]
        base = [int(100 * p) for p in probs]
        for i in sorted(range(3), key=lambda i: 100 * probs[i] - base[i], reverse=True)[:100 - sum(base)]:
            base[i] += 1
        over = rng.randint(4, 6)
        prices = [base[i] + over // 3 + (1 if i < over % 3 else 0) for i in range(3)]
        yes = rng.choices(range(3), weights=probs)[0]
        contracts = rng.randint(5, 20)
        for b in range(3):
            fid += 1
            price = prices[b]
            num = 175 * contracts * price * (100 - price)
            queue = rng.randint(10, 40)
            rows.append((
                fid, event, f"B{b + 1}", "sell_yes", price, contracts, Decimal(num) / Decimal(10_000),
                -(-num // 1_000_000), b == yes,
                dt.datetime.combine(day, dt.time(14, 0)) + dt.timedelta(minutes=7 * b + rng.randint(0, 5)),
                queue, queue + contracts + rng.randint(0, 30), True,
                round(rng.gauss(0.6, 1.0), 2), round(rng.gauss(-0.9, 1.0), 2)))
    return rows


def write_sample(path: Path, rows: list[tuple]) -> None:
    import duckdb

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = duckdb.connect(str(path))
    try:
        con.execute("""CREATE TABLE fills (
            fill_id INTEGER, event_id VARCHAR, bracket VARCHAR, side VARCHAR, price_c INTEGER, contracts INTEGER,
            fee_exact_cc DECIMAL(18, 4), fee_charged_c INTEGER, settle_yes BOOLEAN, ts TIMESTAMP,
            queue_ahead INTEGER, traded_through INTEGER, maker BOOLEAN, markout_c DOUBLE,
            placebo_markout_c DOUBLE)""")
        con.executemany("INSERT INTO fills VALUES (" + ", ".join("?" * 15) + ")", rows)
        con.execute("""CREATE TABLE fee_schedule (venue VARCHAR, role VARCHAR, multiplier DOUBLE,
                       rounding VARCHAR, note VARCHAR)""")
        con.executemany("INSERT INTO fee_schedule VALUES (?, ?, ?, ?, ?)", [
            ("SYNTH", "maker", 0.0175, "ceil_whole_cent", "synthetic demo rule"),
            ("SYNTH", "taker", 0.07, "ceil_whole_cent", "synthetic demo rule")])
    finally:
        con.close()


@dataclass
class DemoProject:
    root: Path
    bundle: Path
    variant: str
    git_head: str | None


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    """git for the demo's own repository: no key, no config of the user's, and none of the repository variables a
    caller may have exported (a hook's ``GIT_DIR`` would make ``init`` and ``commit`` work on the hook's
    repository)."""
    barred = (*GIT_LOCATION_VARS, "GIT_CONFIG", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT")
    env = {k: v for k, v in envguard.without_credentials().items() if k not in barred}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0")
    return subprocess.run(["git", *args], cwd=root, env=env, capture_output=True, text=True, timeout=60)


def _git_commit(root: Path) -> str | None:
    if shutil.which("git") is None:
        return None
    if _git(root, "init", "-q").returncode != 0:
        return None
    _git(root, "add", "-A")
    done = _git(root, "-c", "user.name=council-demo", "-c", "user.email=council-demo@example.invalid",
                "-c", "commit.gpgsign=false", "commit", "-q", "-m", "demo-maker: freeze PRESTATED-2026-11-09 "
                "(synthetic demo)")
    if done.returncode != 0:
        return None
    head = _git(root, "rev-parse", "HEAD")
    return head.stdout.strip() or None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_demo_project(root: Path | str, variant: str = "clean", *, git: bool = True,
                       seed: int = DEMO_SEED) -> DemoProject:
    """Write one synthetic pm-maker project into ``root`` (which must be empty or absent)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown demo variant {variant!r}; choose from {', '.join(VARIANTS)}")
    root = Path(root).absolute()
    root.mkdir(parents=True, exist_ok=True)

    def put(rel: str, text: str) -> Path:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    scorer = (_SCORER_TEXT.replace("@@FEE_RETURN@@", _FEE_FLOOR if variant == "fee_floor" else _FEE_CEIL)
              .replace("@@BOOTSTRAP@@", _BOOT_IID if variant == "iid" else _BOOT_CLUSTER))
    quoter = _QUOTER_TEXT
    if variant == "secret_leak":
        quoter += f'\n\n# debug, remove before review: ANTHROPIC_API_KEY = "{fake_api_key(seed)}"\n'
    put(PRESTATED, _PRESTATED_TEXT)
    put(SCORER, scorer)
    put(QUOTER, quoter)
    put(STATE, _state_text(variant))
    put(GRAVEYARD, _graveyard_text())
    put("tests/test_demo_scorer.py", _TESTS_TEXT)
    put("pytest.ini", "[pytest]\naddopts = -p no:cacheprovider\n")
    put(".gitignore", "council-runs/\n__pycache__/\n*.pyc\n")
    put(MARKER_FILE, "written by python -m council demo; safe to delete\n")
    if variant == "holdout_leak":
        put("diffs/peek_first_day.diff", _LEAK_DIFF)
    if variant == "raw_tape":
        tape = root / "data/tapes/2026-11-03.jsonl.gz"
        tape.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(tape, "wt", encoding="utf-8") as fh:
            for i in range(3):
                fh.write(json.dumps({"seq": i, "event_id": "EVT-99", "bid_c": 40 + i, "ask_c": 44 + i}) + "\n")

    rows = sample_rows(seed)
    write_sample(root / SAMPLE_REL, rows)

    # the sealed 30-day hold-out: one file per day, never opened by anything in the council
    rng = random.Random(seed + 1)
    day = WINDOW[0]
    while day <= WINDOW[1]:
        p = root / "data" / "holdout" / day.isoformat() / "fills.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"PAR1" + bytes(rng.randrange(256) for _ in range(56 + day.day)) + b"PAR1")
        day += dt.timedelta(days=1)
    create_seal(HoldoutGuard([HOLDOUT_GLOB], root), root / "holdout.seal.json")
    put("frozen.sha256", "".join(f"{_sha256(root / rel)}  {rel}\n" for rel in (PRESTATED, SCORER)))
    bundle = put("council.toml", _bundle_toml(variant))
    head = _git_commit(root) if git else None
    return DemoProject(root, bundle, variant, head)


# =========================================================================== reading the prompt like a reviewer

_SECTION = re.compile(r"^===== [^:\n]+: (?P<rel>\S+) \(sha256 [0-9a-f]{64}, \d+ bytes\) =====$", re.M)
_NUMBERED = re.compile(r"^\s*(\d+) \| ?(.*)$")


class PayloadView:
    """The line-numbered files of a rendered prompt, so a stub can cite ``path:line`` like a reviewer."""

    def __init__(self, prompt_text: str):
        self.files: dict[str, list[str]] = {}
        marks = list(_SECTION.finditer(prompt_text))
        for i, m in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(prompt_text)
            lines: list[str] = []
            for ln in prompt_text[m.end():end].strip("\n").splitlines():
                mm = _NUMBERED.match(ln)
                if not mm:
                    break
                lines.append(mm.group(2))
            if lines:
                self.files[m["rel"]] = lines

    def find(self, rel: str, needle: str, start: int = 1) -> int | None:
        for i, text in enumerate(self.files.get(rel, []), 1):
            if i >= start and needle in text:
                return i
        return None

    def has(self, rel: str, needle: str) -> bool:
        return self.find(rel, needle) is not None

    def at(self, rel: str, needle: str, end_needle: str | None = None) -> str:
        a = self.find(rel, needle)
        if a is None:
            return ""
        b = self.find(rel, end_needle, a) if end_needle else None
        return f"{rel}:{a}" if b is None or b == a else f"{rel}:{a}-{b}"


# =========================================================================== stub reviewers

S_PRE_WINDOW = "SELECT max(ts) < TIMESTAMP '2026-11-10 00:00:00' FROM demo_sample.fills"
S_QUEUE_OK = ("SELECT bool_and(queue_ahead >= 10 AND traded_through >= queue_ahead + contracts) "
              "FROM demo_sample.fills")
S_FILL_ON_TOUCH = "SELECT bool_or(traded_through < queue_ahead + contracts) FROM demo_sample.fills"
S_FEE_CEIL = "SELECT bool_and(ceil(fee_exact_cc / 100) = fee_charged_c) FROM demo_sample.fills"
S_FEE_FLOOR_UNDER = "SELECT bool_or(floor(fee_exact_cc / 100) < fee_charged_c) FROM demo_sample.fills"
S_CLUSTERED = "SELECT min(n) >= 2 FROM (SELECT event_id, count(*) AS n FROM demo_sample.fills GROUP BY event_id)"
S_EXCLUSIVE = """WITH b AS (SELECT DISTINCT event_id, bracket, settle_yes FROM demo_sample.fills)
SELECT bool_and(n_brackets >= 2 AND n_yes = 1)
FROM (SELECT event_id, count(*) AS n_brackets, count(*) FILTER (WHERE settle_yes) AS n_yes
      FROM b GROUP BY event_id)"""
PY_MOVE_G = """rows = con.execute("SELECT event_id, placebo_markout_c - markout_c FROM demo_sample.fills").fetchall()
by_event = {}
for event, g in rows:
    by_event.setdefault(event, []).append(g)
g = np.array([np.mean(v) for v in by_event.values()])
z = g.mean() / (g.std(ddof=1) / math.sqrt(len(g)))
print(f"events={len(g)} mean_G={g.mean():.3f} z={z:.2f}")
result = bool(z <= -1.645)"""
PY_SE_RATIO = """rows = con.execute(\"\"\"
    SELECT event_id, contracts,
           contracts * (price_c - CASE WHEN settle_yes THEN 100 ELSE 0 END) - fee_charged_c AS pnl_c
    FROM demo_sample.fills WHERE side = 'sell_yes'\"\"\").fetchall()
events = sorted({r[0] for r in rows})
pnl = np.array([r[2] for r in rows], dtype=float)
size = np.array([r[1] for r in rows], dtype=float)
epnl = np.array([sum(r[2] for r in rows if r[0] == e) for e in events], dtype=float)
esize = np.array([sum(r[1] for r in rows if r[0] == e) for e in events], dtype=float)
rng = np.random.default_rng(1)
i = rng.integers(0, len(rows), size=(4000, len(rows)))
j = rng.integers(0, len(events), size=(4000, len(events)))
se_iid = (pnl[i].sum(axis=1) / size[i].sum(axis=1)).std()
se_cluster = (epnl[j].sum(axis=1) / esize[j].sum(axis=1)).std()
print(f"se_iid={se_iid:.2f}c se_event_cluster={se_cluster:.2f}c ratio={se_iid / se_cluster:.1f}")
result = bool(abs(se_iid / se_cluster - 1) > 0.5)"""


_GATE_LINE = re.compile(r"^GATE: (\S+)$", re.M)


def gate_of(prompt_user: str) -> str:
    """The gate named in a prompt's RUN CONTEXT, as a reviewer reads it."""
    m = _GATE_LINE.search(prompt_user)
    return m.group(1) if m else "routine"


def _claim(level: str, domain: str, file_line: str, finding: str, snippet: str, flag: str,
           *basis: tuple[str, str]) -> dict:
    return {"level": level, "domain": domain, "file_line": file_line, "finding": finding,
            "reproduction_sql_or_py": snippet, "flag": flag,
            "academic_basis": [{"citation": k, "application": a} for k, a in basis]}


def _review(verdict: str, summary: str, false_checks: set[str], claims: list[dict]) -> dict:
    return {"verdict": verdict, "summary": summary,
            "independent_metrics_check": {k: k not in false_checks for k in METRIC_FIELDS},
            "epistemic_claims": claims}


_NO_BOUND = "No formal literature bound covers this engineering control; checked against the code and the spec."
_OOS_BASIS = ("bailey_borwein_lopezdeprado_zhu_2014", "Out-of-sample bars fixed before the window is opened, and "
              "checked once on it, are what make a backtest result more than an in-sample fit.")


def outcome_claims(view: PayloadView, gate: str) -> tuple[list[dict], set[str]]:
    """The outcome-check rule for the gate (schemas.OUTCOME_RULES), applied as a reviewer following it would.

    Before live-deploy the three outcome checks attest the implementation (claims elsewhere cite that code). At
    live-deploy they also need the sealed window's scored result staged in the bundle: cite it, or report the
    checks false (fail closed)."""
    if gate != "live-deploy":
        return [], set()
    scored = view.at(STATE, SCORED_RESULT, "Every PRESTATED pass bar is met")
    if scored:
        return [_claim(
            "SUPPORTED", "metrics_definition", scored,
            "STATE.md records the one scored run of the sealed window, made by the frozen scorer: event-clustered "
            "CI lower bound +0.6c > 0, both 15-day halves positive (+2.1c, +1.6c) and Move G z = -2.31 <= -1.645. "
            "Those are the statistics this scorer implements as PRESTATED, so all three outcome bars are met.",
            "", "NONE", _OOS_BASIS)], set()
    status = view.at(STATE, "Live status")
    return [_claim(
        "SUPPORTED", "metrics_definition", status,
        "At --gate live-deploy the outcome checks need the sealed window's scored result, and the bundle stages "
        "none: STATE.md records paper trading and the next gates, but no scored run. CI lower bound > 0, both "
        "halves > 0 and Move G z <= -1.645 cannot be confirmed, so all three are false (fail closed).", "", "FAIL",
        _OOS_BASIS)], set(OUTCOME_CHECKS)


def alpha_review(view: PayloadView, *, fabricated_citation: bool = False, gate: str = "routine") -> dict:
    """Reviewer_Alpha: lineage, hold-out leakage, metric definitions and inference (scripted stub)."""
    iid = view.has(SCORER, "rng.integers(0, n, size=(b, n))")
    lineage_basis = [("bailey_lopezdeprado_2014_dsr", "The deflated Sharpe ratio adjusts significance for the "
                      "number of trials; the count of 15 is the input such a haircut needs."),
                     ("harvey_liu_zhu_2016", "Multiple-testing hurdles rise with the number of strategies tried; "
                      "the graveyard count makes that number auditable.")]
    if fabricated_citation:
        lineage_basis.append(("smith_jones_2021", "A further source on trial accounting."))
    claims = [
        _claim("VERIFIED", "holdout_leakage", view.at(STATE, "Development sample"),
               "Every development-sample fill predates the sealed window (max(ts) < 2026-11-10 on the sample), the "
               "pass bars were frozen on 2026-11-09, and no staged file opens, globs or names a hold-out path, so "
               "no statistic here can have been fitted on the sealed window.", S_PRE_WINDOW, "NONE",
               ("bailey_borwein_lopezdeprado_zhu_2014", "A configuration selected after the evaluation data has "
                "been seen has no out-of-sample power; the window must stay untouched until the bars are frozen.")),
        _claim("VERIFIED", "metrics_definition", view.at(SCORER, "def move_g_z", "return float(g.mean()"),
               "move_g_z implements the pre-registered Move G (placebo minus guarded 60-second markout, averaged "
               "per event, z across events). On the sample it gives z <= -1.645: fills the proximity guard keeps "
               "mark out better than the queue-matched placebo it blocks.", PY_MOVE_G, "NONE",
               ("glosten_milgrom_1985", "Markouts measure adverse selection: the spread compensates for trading "
                "against better-informed flow, so guarded fills should mark out better than the blocked placebo."),
               ("cameron_gelbach_miller_2011", "The z uses events as clusters, so jointly-settling brackets are "
                "not treated as independent observations.")),
        _claim("SUPPORTED", "multiple_testing_selection_bias", view.at(GRAVEYARD, "retired trials"),
               "GRAVEYARD.md accounts for 14 retired trials of this family and the PRESTATED spec declares itself "
               "trial 15, with bars unchanged since the earlier trials were scored. Any Sharpe-style claim from "
               "these results must be deflated for 15 trials.", "", "NONE", *lineage_basis),
        _claim("VERIFIED", "queue_priority_fill_realism",
               view.at(SCORER, "def queue_filled", "return queue_ahead >= Q_AHEAD"),
               "queue_filled requires queue_ahead >= 10 and traded_through >= queue_ahead + contracts; every sample "
               "fill satisfies that conditioning, so no fill is credited on touch.", S_QUEUE_OK, "NONE",
               ("cont_stoikov_talreja_2010", "In queue-based order-book models a passive order fills only after the "
                "queue ahead of it is depleted; crediting fills on touch ignores that."),
               ("moallemi_yuan_2016", "Queue position has value and back-of-queue fills are adversely selected; "
                "Q=10 is the conservative stand-in when position telemetry is missing.")),
        _claim("VERIFIED", "prediction_market_microstructure", view.at(PRESTATED, "Passive quoting that sells"),
               "The three brackets of each event are mutually exclusive (exactly one settles YES on every sample "
               "event), so selling all three at prices summing to more than 100 cents locks in the overround minus "
               "fees at settlement, while each bracket's PnL still jumps discontinuously at settlement.",
               S_EXCLUSIVE, "NONE",
               ("wolfers_zitzewitz_2006", "Reading bracket prices as probabilities is an approximation; the edge "
                "here rests only on the bracket prices summing to more than the 100-cent payout."),
               ("manski_2006", "Prices need not equal mean beliefs, so the claimed edge must be a payout identity "
                "rather than a probability forecast, which it is.")),
        _claim("SUPPORTED", "metrics_definition", view.at(SCORER, "def settle_cw", "return pnl / sum("),
               "settle_cw is the PRESTATED contract-weighted statistic: total settlement-marked PnL net of fees "
               "divided by total contracts, never an unweighted mean of per-fill edges. Every pass bar (the "
               "bootstrap CI, both halves) is computed on it.", "", "NONE",
               ("UNKNOWN", "No literature result prescribes contract weighting; checked against the PRESTATED "
                "definition of settle_cw.")),
        _claim("SUPPORTED", "fail_closed_execution",
               view.at(QUOTER, "if self.startup_unreconciled:", "return None  # stale feed"),
               "Cross-file check: the strategy the scorer evaluates is the guarded one. quotes() stays silent while "
               "startup_unreconciled holds, on a one-sided book and on a feed older than 2 s, so the development "
               "sample cannot contain fills the live guards would have blocked.", "", "NONE",
               ("UNKNOWN", _NO_BOUND)),
    ]
    false_checks: set[str] = set()
    cluster_basis = (("cameron_gelbach_miller_2011", "Observations that share an event are dependent; inference must "
                      "cluster on the event, and on date as well when events overlap in time."),
                     ("efron_1979", "The ordinary bootstrap assumes i.i.d. draws, which jointly-settling brackets "
                      "violate."))
    if iid:
        claims.append(_claim(
            "VERIFIED", "clustered_dependent_inference", view.at(SCORER, "rng.integers(0, n, size=(b, n))"),
            "bootstrap_ci resamples individual fills i.i.d. although the three brackets of an event settle jointly "
            "(exactly one YES). On the sample the i.i.d. standard error of settle_cw differs from the "
            "event-clustered one by more than 50% (see stdout), so the reported CI is not the pre-registered "
            "event-clustered statistic: mandate 5 automatic FAIL.", PY_SE_RATIO, "FAIL", *cluster_basis))
        false_checks.add("clustered_bootstrap_20k_ci_low_gt_0")
    else:
        claims.append(_claim(
            "VERIFIED", "clustered_dependent_inference",
            view.at(SCORER, "idx = rng.integers(0, len(events), size=(b, len(events)))"),
            "bootstrap_ci resamples whole events, as pre-registered, and the choice matters: on the sample an "
            "i.i.d. bootstrap over fills would misstate the standard error of settle_cw by more than 50% (see "
            "stdout), because exactly one bracket per event settles YES.", PY_SE_RATIO, "NONE", *cluster_basis))
    gate_claims, gate_false = outcome_claims(view, gate)
    claims += gate_claims
    false_checks |= gate_false
    verdict = "FAIL" if iid or gate_false else "PASS"
    notes = ((["The bootstrap resamples fills i.i.d. across jointly-settling brackets, an automatic FAIL."]
              if iid else [])
             + (["No scored sealed-window result is staged, so the live-deploy outcome checks fail closed."]
                if gate_false else []))
    summary = ("Checked hold-out discipline, trial lineage, Move G, queue conditioning and bracket structure "
               "against the PRESTATED spec, with reproduction snippets on the sample. "
               + (" ".join(notes) or "Nothing blocks the gate in my scope; every required check is confirmed."))
    return _review(verdict, summary, false_checks, claims)


def beta_review(view: PayloadView, *, assert_fill_on_touch: bool = False, gate: str = "routine") -> dict:
    """Reviewer_Beta: fees, fail-closed execution, state machine and inference (scripted stub)."""
    fee_floor = view.has(SCORER, "return num // 1_000_000")
    iid = view.has(SCORER, "rng.integers(0, n, size=(b, n))")
    claims: list[dict] = []
    false_checks: set[str] = set()
    if fee_floor:
        claims.append(_claim(
            "VERIFIED", "fee_rounding", view.at(SCORER, "return num // 1_000_000"),
            "fee_cents floors the fee (num // 1_000_000) while the venue charges the whole-cent ceiling: on the "
            "sample floor(fee_exact_cc / 100) < fee_charged_c, so the scorer under-charges fees and overstates "
            "settle_cw and every pass-bar statistic built on it (the CI lower bound and both halves).",
            S_FEE_FLOOR_UNDER, "FAIL",
            ("UNKNOWN", "No literature result covers venue fee rounding; this is an arithmetic defect against the "
             "PRESTATED fee rule, proven on the venue-charged fees in the sample.")))
        false_checks |= {"clustered_bootstrap_20k_ci_low_gt_0", "both_15d_halves_positive"}
    else:
        claims.append(_claim(
            "VERIFIED", "fee_rounding", view.at(SCORER, "return -(-num // 1_000_000)"),
            "fee_cents rounds the demo fee UP to the whole cent in exact integer arithmetic, matching the "
            "venue-charged fee_charged_c on every sample fill; no centicent residue is dropped.", S_FEE_CEIL,
            "NONE", ("UNKNOWN", "No literature result covers venue fee rounding; checked against the PRESTATED fee "
                     "rule and the venue-charged fees in the sample.")))
    claims += [
        _claim("SUPPORTED", "fail_closed_execution",
               view.at(QUOTER, "if self.startup_unreconciled:", "return None  # stale feed"),
               "quotes() returns no quotes while startup_unreconciled holds, on a one-sided book, or when the feed "
               "is older than 2 s; on_feed() then cancels resting orders through call_venue, which holds the "
               "flock and backs off exponentially on 429.", "", "NONE", ("UNKNOWN", _NO_BOUND)),
        _claim("SUPPORTED", "state_machine", view.at(QUOTER, "def reconcile", "self.startup_unreconciled = False"),
               "startup_unreconciled starts True and only reconcile(), after adopting the venue's inventory and "
               "resting orders, clears it; no other path sets it False.", "", "NONE", ("UNKNOWN", _NO_BOUND)),
        _claim("SUPPORTED", "adverse_selection_inventory",
               view.at(QUOTER, "return mid_c - self.inventory * self.gamma"),
               "reservation_price shades quotes against inventory by gamma * sigma^2 * q * tau, the "
               "Avellaneda-Stoikov skew, which vanishes as tau -> 0; quotes keep at least a 1-cent half-spread "
               "around it.", "", "NONE",
               ("avellaneda_stoikov_2008", "Reservation price r = s - q * gamma * sigma^2 * (T - t): an inventory "
                "skew that shrinks as the time to the horizon goes to zero."),
               ("ho_stoll_1981", "A dealer adjusts quotes to its inventory to control inventory risk.")),
    ]
    if iid:
        claims.append(_claim(
            "SUPPORTED", "clustered_dependent_inference", view.at(SCORER, "rng.integers(0, n, size=(b, n))"),
            "bootstrap_ci resamples individual fills, not whole events as PRESTATED pass bar 1 requires, so "
            "brackets that settle jointly are split across resamples and the CI is not the pre-registered "
            "statistic: mandate 5 automatic FAIL.", "", "FAIL",
            ("cameron_gelbach_miller_2011", "Cluster on the event, the level at which outcomes are jointly "
             "determined (two-way with date when events overlap)."),
            ("politis_romano_1994", "Where dependence also runs across days, resample blocks of dates (stationary "
             "bootstrap) rather than single observations.")))
        false_checks.add("clustered_bootstrap_20k_ci_low_gt_0")
    else:
        claims.append(_claim(
            "VERIFIED", "clustered_dependent_inference",
            view.at(SCORER, "idx = rng.integers(0, len(events), size=(b, len(events)))"),
            "bootstrap_ci resamples whole events (every bracket together) with B = 20,000 and a fixed seed, as "
            "pre-registered; the sample confirms that every event carries several jointly-settling fills, so "
            "clustering on the event is required.", S_CLUSTERED, "NONE",
            ("cameron_gelbach_miller_2011", "Cluster-robust inference on the event, the level at which outcomes are "
             "jointly determined.")))
    claims.append(_claim(
        "SUPPORTED", "metrics_definition", view.at(SCORER, "def halves_positive", "return out[0], out[1]"),
        "halves_positive splits the sealed window into the two pre-registered 15-day halves (HALVES) and requires "
        "settle_cw > 0 in each, on the same contract-weighted statistic as the edge; an empty half counts as a "
        "failure rather than a pass.", "", "NONE",
        ("bailey_borwein_lopezdeprado_zhu_2014", "Out-of-sample bars fixed before the window is opened, and checked "
         "on each half, guard against an edge that holds only on part of the evaluation data.")))
    if not assert_fill_on_touch:
        claims.append(_claim(
            "VERIFIED", "queue_priority_fill_realism",
            view.at(SCORER, "def queue_filled", "return queue_ahead >= Q_AHEAD"),
            "queue_filled credits a passive fill only once queue_ahead >= 10 and the trade-through covers the queue "
            "ahead plus our size; every sample fill satisfies that, so no fill is credited on touch.", S_QUEUE_OK,
            "NONE",
            ("moallemi_yuan_2016", "Back-of-queue fills are adversely selected; Q=10 is the conservative stand-in "
             "without queue-position telemetry.")))
    if assert_fill_on_touch:
        claims.append(_claim(
            "VERIFIED", "queue_priority_fill_realism", view.at(SCORER, "return queue_ahead >= Q_AHEAD"),
            "The simulator credits passive fills on touch: the sample holds fills with traded_through < "
            "queue_ahead + contracts, that is Q=0 behaviour without queue-position telemetry.", S_FILL_ON_TOUCH,
            "FAIL",
            ("cont_stoikov_talreja_2010", "A passive order fills only after the queue ahead of it is depleted."),
            ("moallemi_yuan_2016", "Fill probability and adverse selection depend on queue position.")))
        false_checks.add("enforces_q10_or_verified_q0")
    gate_claims, gate_false = outcome_claims(view, gate)
    claims += gate_claims
    false_checks |= gate_false
    flagged = [c for c in claims if c["flag"] == "FAIL"]
    verdict = "FAIL" if flagged else "PASS"
    summary = ("Checked fee rounding, the fail-closed guards, the reconcile state machine, inventory skew and the "
               "bootstrap against the PRESTATED spec, with sandbox snippets where the sample can decide. "
               + (f"{len(flagged)} blocking defect(s): " + "; ".join(c["domain"] for c in flagged) + "."
                  if flagged else "No blocking defect in my scope; every required check is confirmed."))
    return _review(verdict, summary, false_checks, claims)


def reviewer_responder(rid: str, quirk: str | None = None) -> Callable[[ReviewPrompt], str]:
    """A responder for :class:`StubBackend` that answers in the provider's usual wrapping."""
    state = {"calls": 0}

    def respond(prompt: ReviewPrompt) -> str:
        state["calls"] += 1
        repair = REPAIR_MARKER in prompt.user
        view = PayloadView(prompt.user)
        gate = gate_of(prompt.user)
        if rid == "Reviewer_Alpha":
            doc = alpha_review(view, fabricated_citation=(quirk == "invalid-first" and not repair), gate=gate)
            # agy prints progress noise around a fenced block; the council strips both
            return ("\x1b[2mreviewing the staged payload...\x1b[0m\nHere is my review.\n```json\n"
                    + json.dumps(doc, indent=1) + "\n```\n")
        doc = beta_review(view, assert_fill_on_touch=(quirk == "fill-on-touch"), gate=gate)
        return json.dumps(doc)  # codex exec -o writes the bare final message

    respond.state = state  # type: ignore[attr-defined]
    return respond


# =========================================================================== stub judge

_DOMAIN_METRICS: dict[str, tuple[str, ...]] = {
    "clustered_dependent_inference": ("clustered_bootstrap_20k_ci_low_gt_0",),
    "fee_rounding": ("clustered_bootstrap_20k_ci_low_gt_0", "both_15d_halves_positive"),
    "queue_priority_fill_realism": ("enforces_q10_or_verified_q0",),
    "fail_closed_execution": ("fail_closed_guards_intact",),
    "state_machine": ("fail_closed_guards_intact",),
    "metrics_definition": ("uses_settle_cw",),
    "holdout_leakage": METRIC_FIELDS,
}
_RANK = {"VERIFIED": 3, "SUPPORTED": 2, "HYPOTHESIS": 1, "UNKNOWN": 0}


def _label(level: str) -> str:
    """A synthesis label for a claim's level after the sandbox: FALSIFIED is not a label, it reads UNKNOWN."""
    return level if level in _RANK else "UNKNOWN"


def _tied_checks(reviews: dict[str, dict | None], c: dict) -> tuple[str, ...]:
    """The checks an upheld defect makes unconfirmable: those its reviewer reported false, else its domain's."""
    doc = reviews.get(c["reviewer"]) or {}
    tied = tuple(k for k, v in (doc.get("independent_metrics_check") or {}).items() if v is False)
    return tied or _DOMAIN_METRICS.get(c["domain"], ())


def parse_escalation_prompt(text: str) -> tuple[dict[str, dict | None], list[dict]]:
    """The anonymized reviews and the per-claim sandbox proofs, as the judge receives them."""
    reviews: dict[str, dict | None] = {}
    dec = json.JSONDecoder()
    for rid in REVIEWERS:
        head = f"----- {rid} -----\n"
        i = text.find(head)
        if i < 0 or text[i + len(head):].startswith("(no valid review"):
            reviews[rid] = None
            continue
        reviews[rid], _ = dec.raw_decode(text, i + len(head))
    claims: list[dict] = []
    head = "(one JSON object per claim)\n"
    i = text.find(head)
    if i >= 0:
        for line in text[i + len(head):].splitlines():
            if not line.startswith("{"):
                break
            claims.append(json.loads(line))
    return reviews, claims


def _basis_of(reviews: dict[str, dict | None], claims: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for c in claims:
        doc = reviews.get(c["reviewer"]) or {}
        try:
            entries = doc["epistemic_claims"][c["claim"]]["academic_basis"]
        except (KeyError, IndexError, TypeError):
            entries = []
        for b in entries:
            seen.setdefault(b["citation"], b)
    real = [b for k, b in seen.items() if k != "UNKNOWN"]
    if real:
        return real
    return [seen.get("UNKNOWN") or {"citation": "UNKNOWN", "application": "No formal literature bound applies."}]


def _proof(c: dict) -> str:
    sb = c.get("sandbox") or {}
    if not sb:
        return f"{c['reviewer']}#{c['claim']}: no snippet ({c['level_after_sandbox']}, {c['file_line'] or 'no line'})"
    out = f"{c['reviewer']}#{c['claim']}: sandbox {sb.get('status')} ({sb.get('language')})"
    if sb.get("stdout"):
        out += f", stdout {sb['stdout'].strip()[:120]!r}"
    return out + f" at {c['file_line'] or 'no line'}"


def adjudicate(reviews: dict[str, dict | None], claims: list[dict]) -> dict:
    """The evidence rule the stub judge applies (scripted; a real judge reasons over the whole payload)."""
    agree: list[dict] = []
    disagree: list[dict] = []
    unique: list[dict] = []
    metrics = {k: True for k in METRIC_FIELDS}
    upheld: list[dict] = []
    refuted: list[dict] = []
    by_domain: dict[str, list[dict]] = {}
    for c in claims:
        by_domain.setdefault(c["domain"], []).append(c)
    for domain, cs in by_domain.items():
        who = {c["reviewer"] for c in cs}
        flagged = [c for c in cs if c["flag"] != "NONE"]
        live = [c for c in flagged if c["level_after_sandbox"] in ("VERIFIED", "SUPPORTED")]
        dead = [c for c in flagged if c["level_after_sandbox"] == "FALSIFIED"]
        upheld += live
        refuted += dead
        for c in live:
            for k in _tied_checks(reviews, c):
                metrics[k] = False
        evidence = "; ".join(_proof(c) for c in cs)
        basis = _basis_of(reviews, cs)
        title = DOMAINS[domain].split(":")[0] if ":" in DOMAINS[domain] else domain
        if not flagged:
            # supporting evidence the sandbox falsified confirms nothing: the checks it backed fail closed
            undone = [c for c in cs if c["level_after_sandbox"] == "FALSIFIED"]
            for k in (_DOMAIN_METRICS.get(domain, ()) if undone else ()):
                metrics[k] = False
            label = min((_label(c["level_after_sandbox"]) for c in cs), key=lambda lv: _RANK[lv])
            item = {"label": label, "domain": domain, "academic_basis": basis}
            if len(who) == len(REVIEWERS):
                agree.append(dict(item, statement=(
                    f"Both reviewers found no defect ({title})" + (
                        ", but the sandbox falsified the evidence they offered on the sample, so the checks it "
                        "supported are not confirmed." if undone else ".")), evidence=evidence))
            else:
                c = cs[0]
                unique.append(dict(item, reviewer=c["reviewer"], finding=c["finding"], assessment=(
                    f"Not established: {evidence}. The sandbox falsified this supporting claim on the sample, so "
                    "the checks it backed are not confirmed." if undone else
                    f"Holds: {evidence}. No defect; it supports the gate.")))
            continue
        if {c["reviewer"] for c in live} == set(REVIEWERS):
            agree.append({"label": max((c["level_after_sandbox"] for c in live), key=lambda lv: _RANK[lv]),
                          "domain": domain, "statement": "Both reviewers report a blocking defect: "
                          + " | ".join(f"{c['reviewer']}: {c['finding'][:300]}" for c in live),
                          "evidence": evidence, "academic_basis": basis})
            continue
        if len(who) == len(REVIEWERS):
            pos = {rid: " ".join(c["finding"] for c in cs if c["reviewer"] == rid)[:900] for rid in REVIEWERS}
            if live:
                resolution = ("Upheld: " + "; ".join(_proof(c) for c in live)
                              + ". The flagged defect is evidenced, so it blocks the gate.")
                label = max((c["level_after_sandbox"] for c in live), key=lambda lv: _RANK[lv])
            else:
                resolution = ("Refuted: " + "; ".join(_proof(c) for c in dead)
                              + ". The sandbox falsified the flagged claim on the sample, so it does not block.")
                label = "VERIFIED" if dead else "UNKNOWN"
            disagree.append({"label": label, "domain": domain, "topic": f"{title}: is there a blocking defect?",
                             "reviewer_alpha_position": pos["Reviewer_Alpha"] or "(no claim)",
                             "reviewer_beta_position": pos["Reviewer_Beta"] or "(no claim)",
                             "why_they_differ": "Different conclusions from the same code; the sandbox proofs decide "
                                                "where a snippet was supplied.",
                             "resolution": resolution, "academic_basis": basis})
            continue
        for c in flagged:
            verdict = ("Upheld" if c in live else "Refuted" if c in dead else "Unresolved")
            unique.append({"label": c["level_after_sandbox"] if c in live else "UNKNOWN", "domain": domain,
                           "reviewer": c["reviewer"], "finding": c["finding"],
                           "assessment": f"{verdict}: {_proof(c)}." + (" It blocks the gate." if c in live else ""),
                           "academic_basis": _basis_of(reviews, [c])})
    valid = {rid: doc for rid, doc in reviews.items() if doc}
    if len(valid) == len(REVIEWERS):
        va, vb = (valid[rid]["verdict"] for rid in REVIEWERS)
        if va != vb:
            disagree.append({"label": "VERIFIED" if any(c.get("sandbox") for c in upheld + refuted) else "SUPPORTED",
                             "domain": "other", "topic": "verdict", "reviewer_alpha_position": va,
                             "reviewer_beta_position": vb,
                             "why_they_differ": "One reviewer flagged a blocking defect the other did not examine "
                                                "or did not find.",
                             "resolution": ("FAIL: the upheld defect decides." if upheld
                                            else "PASS: the only blocking claim was refuted by the sandbox."),
                             "academic_basis": [{"citation": "UNKNOWN",
                                                 "application": "A procedural adjudication, not a literature "
                                                                "question."}]})
        ma, mb = (valid[rid]["independent_metrics_check"] for rid in REVIEWERS)
        for k in METRIC_FIELDS:  # a check neither reviewer could confirm stays unconfirmed (fail closed)
            if ma[k] is False and mb[k] is False:
                metrics[k] = False
        shared = [k for k in METRIC_FIELDS if ma[k] == mb[k] == metrics[k]]
        if shared:
            agree.append({"label": "SUPPORTED", "domain": "metrics_definition",
                          "statement": "Both reviewers' independent metric checks match the adjudication: "
                                       + ", ".join(f"{k} = {str(metrics[k]).lower()}" for k in shared) + ".",
                          "evidence": "independent_metrics_check of both reviews, read against the claim "
                                      "adjudication and sandbox proofs",
                          "academic_basis": [{"citation": "UNKNOWN",
                                              "application": "A comparison of the reviews, not a literature "
                                                             "question."}]})
        for k in METRIC_FIELDS:
            if ma[k] != mb[k]:
                disagree.append({"label": "SUPPORTED", "domain": "metrics_definition", "topic": k,
                                 "reviewer_alpha_position": str(ma[k]).lower(),
                                 "reviewer_beta_position": str(mb[k]).lower(),
                                 "why_they_differ": "Only one reviewer tied a flagged claim to this check.",
                                 "resolution": f"{str(metrics[k]).lower()}: "
                                               + ("an upheld defect makes it unconfirmable (fail closed)."
                                                  if not metrics[k] else "the flagged claim behind it was refuted."),
                                 "academic_basis": [{"citation": "UNKNOWN",
                                                     "application": "Follows from the claim adjudication above."}]})
    executed = [c for c in claims if c.get("sandbox")]
    verdict = "FAIL" if upheld or not all(metrics.values()) else "PASS"
    rationale = (
        "Deterministic stub adjudication (demo code, not a model). "
        f"{len(executed)} of {len(claims)} claims carried a reproduction snippet: "
        f"{sum(c['level_after_sandbox'] == 'VERIFIED' for c in claims)} VERIFIED, {len(refuted)} FALSIFIED. "
        + ("Upheld defects: " + "; ".join(f"{c['reviewer']}#{c['claim']} ({c['domain']})" for c in upheld) + ". "
           if upheld else "No flagged defect survives the evidence. ")
        + ("Refuted: " + "; ".join(f"{c['reviewer']}#{c['claim']} ({c['domain']})" for c in refuted) + ". "
           if refuted else "")
        + ("Verdict FAIL." if verdict == "FAIL" else "Every required metric check holds on the evidence: verdict "
                                                     "PASS."))
    return {"verdict": verdict, "rationale": rationale, "where_reviewers_agree": agree,
            "where_reviewers_disagree": disagree, "unique_discoveries": unique,
            "independent_metrics_check": metrics}


class JudgeRecorder:
    """Stub judge. Also records the Messages API request the real judge would receive for this gate."""

    def __init__(self, gate: str):
        self.gate = gate
        self.calls = 0
        self.request: dict | None = None

    def __call__(self, prompt: ReviewPrompt) -> str:
        self.calls += 1
        kwargs = AnthropicSynthesizer.for_gate(self.gate).request_kwargs(prompt, synthesis_schema())
        self.request = {
            "model": kwargs["model"], "max_tokens": kwargs["max_tokens"], "thinking": kwargs["thinking"],
            "output_config": {"effort": kwargs["output_config"]["effort"],
                              "format": {"type": kwargs["output_config"]["format"]["type"],
                                         "schema": "synthesis_schema.json"}},
            "system_chars": len(kwargs["system"]), "user_chars": len(kwargs["messages"][0]["content"]),
        }
        reviews, claims = parse_escalation_prompt(prompt.user)
        return json.dumps(adjudicate(reviews, claims), ensure_ascii=False)


class UnavailableJudge(Backend):
    """Stands in for an Anthropic judge with no API key: the escalation stays unresolved (exit 3)."""

    name = "anthropic"

    def __init__(self, gate: str):
        self.model = synth_model_for(gate)

    def available(self) -> tuple[bool, str]:
        return False, ("ANTHROPIC_API_KEY not found in Colab secrets (google.colab.userdata) or the environment "
                       "(demo: the judge is deliberately unavailable)")

    def complete(self, prompt: ReviewPrompt, *, schema: dict, timeout_s: float) -> Reply:  # pragma: no cover
        raise AssertionError("an unavailable judge is never called")


# =========================================================================== network guard

_NET_EVENTS = frozenset({"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr",
                         "socket.sendto", "socket.sendmsg"})
_NET_STATE: dict[str, Any] = {"active": False, "main": None, "attempts": []}
_NET_HOOK = {"installed": False}
_NET_LOCK = threading.Lock()


def _net_hook(event: str, args: tuple) -> None:
    if event not in _NET_EVENTS or not _NET_STATE["active"]:
        return
    t = threading.current_thread()
    if t.ident != _NET_STATE["main"] and not t.name.startswith("council-"):
        return  # not a demo thread (e.g. a notebook kernel's own threads)
    if event == "socket.connect" and len(args) > 1 and not isinstance(args[1], tuple):
        return  # AF_UNIX: local IPC, not the network
    _NET_STATE["attempts"].append(f"{event} {args[1:2]!r} from thread {t.name}")
    raise RuntimeError(f"council demo: network access is disabled ({event})")


class NoNetwork:
    """While active, refuse sockets and DNS from the demo's threads (main + ``council-*``) and record attempts."""

    def __enter__(self) -> "NoNetwork":
        with _NET_LOCK:
            if not _NET_HOOK["installed"]:
                sys.addaudithook(_net_hook)
                _NET_HOOK["installed"] = True
        _NET_STATE.update(active=True, main=threading.get_ident(), attempts=[])
        return self

    def __exit__(self, *exc: object) -> None:
        _NET_STATE["active"] = False

    @property
    def attempts(self) -> list[str]:
        return list(_NET_STATE["attempts"])


# =========================================================================== running scenarios


@dataclass
class ScenarioOutcome:
    scenario: Scenario
    exit_code: int
    verdict: str
    path: str
    run_dir: Path | None
    judge_calls: int
    reviewer_calls: dict[str, int]
    request: dict | None = None
    network_attempts: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.exit_code == self.scenario.expect and not self.network_attempts

    @property
    def read_md(self) -> Path | None:
        return self.run_dir / "READ.md" if self.run_dir else None


def _prepare_dir(path: Path) -> None:
    if path.exists():
        if not (path / MARKER_FILE).is_file() and any(path.iterdir()):
            from .runner import UsageError
            raise UsageError(f"{path} exists and was not written by the demo; refusing to overwrite it")
        shutil.rmtree(path)
    path.mkdir(parents=True)


def run_scenario(sc: Scenario, base: Path, *, out: TextIO | None = None, quiet: bool = False) -> ScenarioOutcome:
    """Build the scenario's project under ``base/<name>`` and run the council on it with stub backends."""
    from .runner import CouncilConfig, run_council

    root = base / sc.name
    _prepare_dir(root)
    project = build_demo_project(root, sc.variant)
    alpha = reviewer_responder("Reviewer_Alpha", sc.alpha_quirk)
    beta = reviewer_responder("Reviewer_Beta", sc.beta_quirk)
    recorder = JudgeRecorder(sc.gate)
    judge: Backend = (UnavailableJudge(sc.gate) if sc.judge == "unavailable"
                      else StubBackend("stub-judge", recorder, model="stub"))
    backends: dict[str, Backend | None] = {
        "Reviewer_Alpha": StubBackend("stub-alpha", alpha, model="stub"),
        "Reviewer_Beta": StubBackend("stub-beta", beta, model="stub"),
        "Synthesizer": judge,
    }
    # the stubs queue on their own locks under the demo directory, not on this machine's provider locks
    cfg = CouncilConfig(bundle=project.bundle, gate=sc.gate, label=DEMO_LABEL, run_id=f"demo-{sc.name}",
                        lock_dir=base / "locks", allow_test_backends=True)
    run_dir = project.root / "council-runs" / cfg.run_id
    note = "" if project.git_head else "git unavailable: Stage 0 records no HEAD"
    with NoNetwork() as guard:
        try:
            res = run_council(cfg, backends=backends, out=out, quiet=quiet)
            code, verdict, path = res.exit_code, res.verdict, res.path
        except SystemExit as exc:  # Stage 0 violation or outbound abort: COUNCIL_SPEC's sys.exit(1)
            code = int(exc.code) if isinstance(exc.code, int) else 1
            rec = json.loads((run_dir / "READ.json").read_text(encoding="utf-8")) if (run_dir / "READ.json").is_file() \
                else {}
            verdict, path = rec.get("verdict", "BLOCKED"), rec.get("path", "stage0-abort")
    return ScenarioOutcome(sc, code, verdict, path, run_dir if run_dir.is_dir() else None, recorder.calls,
                           {"Reviewer_Alpha": alpha.state["calls"], "Reviewer_Beta": beta.state["calls"]},
                           recorder.request, guard.attempts, note)


def _print_request(o: ScenarioOutcome, say: Callable[[str], None]) -> None:
    r = o.request
    if not r:
        return
    say(f"  the real judge would receive: model {r['model']}, max_tokens {r['max_tokens']}, thinking "
        f"{json.dumps(r['thinking'])}, output_config effort {r['output_config']['effort']} with a "
        f"{r['output_config']['format']['type']} format ({r['output_config']['format']['schema']}), "
        f"{r['system_chars']:,} + {r['user_chars']:,} prompt chars (streamed; not sent in the demo)")


@contextmanager
def _set_aside() -> Iterator[tuple[list[str], list[str]]]:
    """What the demo shows must not depend on who runs it, so two kinds of variable leave ``os.environ`` while it
    runs and come back after; it yields their names.

    Keys (:func:`council.envguard.is_secret`), and variables of any other name that hold one of them of 16 or more
    characters (:func:`council.envguard.key_values`: ``export ANTHROPIC_KEY=...`` beside it): the demo calls no
    provider, so it holds none. Held, they would be keys the scenarios' baseline suites might reach through the
    processes above the demo (a shell started with them in its environment), and Stage 0 would rightly send every
    routine scenario to the judge. Credential-named variables that hold no key (``SSH_AUTH_SOCK``, a flag) stay:
    they put no run off the fast path. So do git's configuration entries (``GIT_CONFIG_VALUE_<n>``,
    :func:`council.envguard.is_key_copy`), which Stage 0's git needs whole: with the key's own variable set aside,
    a copy left there is no key the demo holds.

    Repository variables (:data:`council.stage0_gates.GIT_LOCATION_VARS`: a hook or alias in a linked worktree
    gets ``GIT_DIR``): each project is built in a repository of its own, and Stage 0, which reads it, would be
    pointed at the hook's repository instead and record no HEAD, failing the critical gates."""
    copies = envguard.key_values(envguard.held_secrets())
    saved = {k: os.environ.pop(k) for k, v in list(os.environ.items())
             if k in GIT_LOCATION_VARS or envguard.is_secret(k, v) or envguard.is_key_copy(k, v, copies)}
    try:
        yield sorted(k for k in saved if k not in GIT_LOCATION_VARS), sorted(k for k in saved if k in GIT_LOCATION_VARS)
    finally:
        os.environ.update(saved)


def run_demo(names: list[str] | None = None, *, out: Path | str | None = None, brief: bool = False,
             show_read: bool = False, stream: TextIO | None = None) -> list[ScenarioOutcome]:
    with _set_aside() as (aside, git_aside):
        return _run_demo(names, out=out, brief=brief, show_read=show_read, stream=stream, aside=aside,
                         git_aside=git_aside)


def _run_demo(names: list[str] | None, *, out: Path | str | None, brief: bool, show_read: bool,
              stream: TextIO | None, aside: list[str], git_aside: list[str]) -> list[ScenarioOutcome]:
    stream = stream or sys.stdout

    def say(line: str = "") -> None:
        print(line, file=stream, flush=True)

    chosen = list(SCENARIOS) if not names or names == ["all"] else [scenario(n) for n in names]
    base = Path(out).expanduser().absolute() if out else Path(tempfile.mkdtemp(prefix="council-demo-"))
    base.mkdir(parents=True, exist_ok=True)
    say(f"pm-maker council dry-run demo: {len(chosen)} scenario(s) under {base}")
    say("Real pipeline (Stage 0, sandbox, validation, guardrails, READ); the reviewers and the judge are "
        "deterministic stubs. Network: blocked for the demo's threads. Keys: none held"
        + (f" ({len(aside)} variable(s) holding a key set aside until the demo ends)."
           if aside else ".")
        + (f" Inherited repository variables set aside too: {', '.join(git_aside)}." if git_aside else ""))
    outcomes: list[ScenarioOutcome] = []
    for n, sc in enumerate(chosen, 1):
        if not brief:
            say("")
            say("#" * 110)
            say(f"# scenario {n}/{len(chosen)}: {sc.name} | gate {sc.gate} | expect exit {sc.expect}")
            say(f"# {sc.summary}")
            say("#" * 110)
        o = run_scenario(sc, base, out=stream, quiet=brief)
        outcomes.append(o)
        if not brief:
            _print_request(o, say)
            say(f"  -> exit {o.exit_code} (expected {sc.expect}) {'OK' if o.ok else 'MISMATCH'}; judge calls "
                f"{o.judge_calls}; reviewer calls Alpha {o.reviewer_calls['Reviewer_Alpha']}, Beta "
                f"{o.reviewer_calls['Reviewer_Beta']}; network attempts {len(o.network_attempts)}"
                + (f"; note: {o.note}" if o.note else ""))
            if show_read and o.read_md and o.read_md.is_file():
                say("")
                say(o.read_md.read_text(encoding="utf-8"))
    say("")
    say("== Demo summary " + "=" * 94)
    say(f"{'scenario':<18} {'gate':<16} {'expect':>6} {'exit':>4} {'verdict':<17} {'path':<13} {'judge':>5} "
        f"{'net':>3}  result")
    for o in outcomes:
        say(f"{o.scenario.name:<18} {o.scenario.gate:<16} {o.scenario.expect:>6} {o.exit_code:>4} {o.verdict:<17} "
            f"{o.path:<13} {o.judge_calls:>5} {len(o.network_attempts):>3}  {'OK' if o.ok else 'MISMATCH'}")
    bad = [o for o in outcomes if not o.ok]
    say("")
    if bad:
        say(f"{len(bad)} scenario(s) did not produce the expected exit code: "
            + ", ".join(o.scenario.name for o in bad))
    else:
        say(f"All {len(outcomes)} scenarios produced their expected exit codes; 0 network attempts; the judge was "
            f"called {sum(o.judge_calls for o in outcomes)} time(s), never on the fast path.")
    say(f"READ reports: {base}/<scenario>/council-runs/demo-<scenario>/READ.md")
    return outcomes


def main_from_args(args: argparse.Namespace) -> int:
    if getattr(args, "list", False):
        for sc in SCENARIOS:
            print(f"{sc.name:<18} gate {sc.gate:<16} expect exit {sc.expect}  {sc.summary}")
        return 0
    names = None if args.scenario in (None, "all") else [s.strip() for s in args.scenario.split(",") if s.strip()]
    if names:
        try:
            for n in names:
                scenario(n)
        except KeyError as exc:
            from .runner import UsageError
            raise UsageError(str(exc.args[0])) from exc
    outcomes = run_demo(names, out=args.out, brief=args.brief, show_read=getattr(args, "read", False))
    return 0 if all(o.ok for o in outcomes) else 1


__all__ = ["SCENARIOS", "SCENARIO_NAMES", "Scenario", "ScenarioOutcome", "DemoProject", "PayloadView",
           "build_demo_project", "run_scenario", "run_demo", "main_from_args", "alpha_review", "beta_review",
           "adjudicate", "parse_escalation_prompt", "reviewer_responder", "JudgeRecorder", "UnavailableJudge",
           "NoNetwork", "fake_api_key", "sample_rows", "DEMO_LABEL"]
