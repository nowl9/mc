"""The ledger: what the senate did, kept in SQLite, and the merit that follows from it.

Bills, ballots and vetoes are the facts. ``senator_scores`` is a view over them, so signing or vetoing a bill changes
every affected score at once, and a score can never drift from the record.

How a ranked ballot counts when a bill is vetoed:

* YEA: the senator ranked the bill first. NAY: it could have ranked the bill and left it off its ballot. A second or
  third choice is neither.
* A senator's own bill is on neither list, because the self-voting ban kept it from ranking that bill.
* A constitutional challenge counts when it was aimed at the vetoed bill.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from .config import Quarter, SenateError

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE cached_models (
    model_id    TEXT PRIMARY KEY,
    payload     TEXT NOT NULL,              -- the model's entry in OpenRouter's catalogue, as JSON
    fetched_at  TEXT NOT NULL
);

CREATE TABLE openrouter_usage (day TEXT PRIMARY KEY, requests INTEGER NOT NULL);

CREATE TABLE seats (
    model_id    TEXT PRIMARY KEY,
    org         TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('active', 'bench', 'unseated')),
    priority    INTEGER NOT NULL            -- 1 is the whip's first choice
);
CREATE UNIQUE INDEX one_seat_per_org ON seats (org) WHERE status = 'active';

CREATE TABLE sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    convened_at TEXT NOT NULL,
    quarter     TEXT NOT NULL,
    question    TEXT NOT NULL,
    context     TEXT NOT NULL,
    speaker     TEXT NOT NULL,
    decided_by  TEXT NOT NULL,
    ruling      TEXT NOT NULL,
    dissent     TEXT NOT NULL,
    record      TEXT NOT NULL               -- docket, tally, quorum, Court opinions and warnings, as JSON
);

CREATE TABLE bills (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES sessions (id),
    label       TEXT NOT NULL,
    author      TEXT NOT NULL,
    body        TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('defeated', 'pending', 'signed', 'vetoed')),
    enacted_at  TEXT,
    closed_at   TEXT,                       -- when it was signed or vetoed
    UNIQUE (session_id, label)
);
CREATE INDEX bills_by_status ON bills (status);

CREATE TABLE ballots (
    session_id               INTEGER NOT NULL REFERENCES sessions (id),
    senator                  TEXT NOT NULL,
    first_choice             INTEGER REFERENCES bills (id),
    second_choice            INTEGER REFERENCES bills (id),
    third_choice             INTEGER REFERENCES bills (id),
    constitutional_challenge INTEGER NOT NULL,
    challenged_bill          INTEGER REFERENCES bills (id),
    challenge_reason         TEXT NOT NULL,
    dissent_note             TEXT NOT NULL,
    barred_bill              INTEGER REFERENCES bills (id),  -- the senator's own bill
    problem                  TEXT NOT NULL,                  -- why the ballot was dropped; empty if it counted
    PRIMARY KEY (session_id, senator)
);

CREATE TABLE vetoes (
    bill_id     INTEGER PRIMARY KEY REFERENCES bills (id),
    reason      TEXT NOT NULL,
    vetoed_at   TEXT NOT NULL
);

CREATE TABLE midterm_history (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    quarter     TEXT NOT NULL,
    held_at     TEXT NOT NULL,
    swaps       TEXT NOT NULL               -- [{"unseated": ..., "score": ..., "seated": ...}], as JSON
);

-- score = surviving_authored + 2 * vindicated_dissents - 2 * vetoed_authored - 2 * vetoed_yeas
-- The last term is the penalty for voting YEA on a bill that the Executive vetoed. It is 0 for everyone else.
CREATE VIEW senator_scores AS
WITH facts (senator, cast_one, surviving, vindicated, vetoed, yea) AS (
    SELECT senator, problem = '', 0, 0, 0, 0
      FROM ballots
    UNION ALL
    SELECT author, 0, status = 'signed', 0, status = 'vetoed', 0
      FROM bills
     WHERE status IN ('signed', 'vetoed')
    UNION ALL
    SELECT ballots.senator,
           0,
           0,
           ballots.challenged_bill IS bills.id
               OR bills.id NOT IN (first_choice, ifnull(second_choice, 0), ifnull(third_choice, 0)),
           0,
           bills.id = first_choice
      FROM ballots
      JOIN bills ON bills.session_id = ballots.session_id
     WHERE bills.status = 'vetoed'
       AND ballots.problem = ''
       AND ballots.barred_bill IS NOT bills.id
)
SELECT senator,
       sum(cast_one)   AS ballots_cast,
       sum(surviving)  AS surviving_authored,
       sum(vindicated) AS vindicated_dissents,
       sum(vetoed)     AS vetoed_authored,
       sum(yea)        AS vetoed_yeas,
       sum(surviving) + 2 * sum(vindicated) - 2 * sum(vetoed) - 2 * sum(yea) AS score
  FROM facts
 GROUP BY senator;
"""


class LedgerError(SenateError):
    """The ledger cannot be opened, or refuses the request."""


@dataclass(frozen=True)
class Seat:
    model_id: str
    org: str
    status: str
    priority: int


@dataclass(frozen=True)
class Score:
    senator: str
    ballots_cast: int = 0
    surviving_authored: int = 0
    vindicated_dissents: int = 0
    vetoed_authored: int = 0
    vetoed_yeas: int = 0
    score: int = 0


@dataclass(frozen=True)
class Bill:
    label: str
    author: str
    body: str


@dataclass(frozen=True)
class Ballot:
    senator: str
    ranking: tuple[str, ...] = ()  # labels, best first, three at most
    challenged: str | None = None  # the label of the bill it holds to be constitutionally flawed
    challenge_reason: str = ""
    dissent_note: str = ""
    barred: str | None = None  # the senator's own bill
    problem: str = ""  # why the ballot was dropped; empty if it counted


@dataclass(frozen=True)
class SessionRecord:
    convened_at: datetime
    enacted_at: datetime  # when the ruling was delivered and the veto window opened
    question: str
    context: str
    speaker: str
    decided_by: str
    ruling: str
    dissent: str
    bills: Sequence[Bill]
    ballots: Sequence[Ballot]
    enacted: str | None  # the label of the winning bill
    details: Mapping[str, Any]


@dataclass(frozen=True)
class Swap:
    unseated: str
    score: int
    seated: str


@dataclass(frozen=True)
class Midterms:
    quarter: str
    held_at: str
    swaps: tuple[Swap, ...]


@dataclass(frozen=True)
class ScoreChange:
    senator: str
    before: int
    after: int
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Veto:
    bill_id: int
    author: str
    question: str
    reason: str
    changes: tuple[ScoreChange, ...]


def stamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


class Ledger:
    """One connection, one lock. Every write is a single ``BEGIN IMMEDIATE`` transaction, so a CLI call and several
    MCP servers can share the file."""

    def __init__(self, path: str | Path, *, dry_run: bool = False):
        self.path = str(path)
        self._lock = threading.RLock()
        try:
            if self.path != ":memory:":
                file = Path(self.path)
                file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                # Questions and rulings can be private: only the owner may read them.
                os.close(os.open(file, os.O_CREAT | os.O_RDWR, 0o600))
            self._db = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
        except (OSError, sqlite3.Error) as exc:
            raise LedgerError(f"cannot open the ledger {self.path}: {exc}") from exc
        try:
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA foreign_keys = ON")
            self._prepare("dry-run" if dry_run else "live")
        except (LedgerError, sqlite3.Error) as exc:
            self._db.close()
            raise LedgerError(str(exc) if isinstance(exc, LedgerError) else
                              f"cannot open the ledger {self.path}: {exc}") from exc

    def _prepare(self, kind: str) -> None:
        with self._transaction() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if db.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]:
                    raise LedgerError(f"{self.path} is an SQLite database, but not a senate ledger")
                for statement in _statements(SCHEMA):
                    db.execute(statement)
                db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                self._set_meta(db, "kind", kind)
            elif version != SCHEMA_VERSION:
                raise LedgerError(f"{self.path} has ledger version {version}; this package reads {SCHEMA_VERSION}")
            found = self._get_meta(db, "kind")
            if found != kind:
                raise LedgerError(f"{self.path} is a {found} ledger. Dry runs and live sessions must not share one: "
                                  "scripted votes would count towards real merit.")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _rows(self, sql: str, args: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    @staticmethod
    def _get_meta(db: sqlite3.Connection, key: str) -> str | None:
        row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    @staticmethod
    def _set_meta(db: sqlite3.Connection, key: str, value: str) -> None:
        db.execute("INSERT INTO meta VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                   (key, value))

    # ---------------------------------------------------------------- the model catalogue and request pacing

    def cache_models(self, models: Sequence[Mapping[str, Any]], fetched_at: datetime) -> None:
        with self._transaction() as db:
            db.execute("DELETE FROM cached_models")
            db.executemany("INSERT OR REPLACE INTO cached_models VALUES (?, ?, ?)",
                           [(model["id"], json.dumps(model), stamp(fetched_at)) for model in models])

    def cached_models(self) -> tuple[list[dict[str, Any]], datetime | None]:
        rows = self._rows("SELECT payload, fetched_at FROM cached_models")
        if not rows:
            return [], None
        return [json.loads(row["payload"]) for row in rows], datetime.fromisoformat(rows[0]["fetched_at"])

    def expire_models(self) -> None:
        """Have the next session fetch the list again. The old one stays as a fallback."""
        with self._transaction() as db:
            db.execute("UPDATE cached_models SET fetched_at = ?", (stamp(datetime.fromtimestamp(0, timezone.utc)),))

    def book_request(self, now: float, spacing: float, daily_limit: int) -> float | None:
        """Reserve the next OpenRouter slot and return its start (seconds since the epoch), or None if the day's
        requests are spent.

        The booking lives here, not in the process, because the limits belong to the account: a CLI call and the MCP
        servers of several apps all draw on them.
        """
        with self._transaction() as db:
            booked = self.booked_until()
            if booked - now > 3600:  # the clock was set back since the last booking
                booked = now
            slot = max(now, booked)
            day = datetime.fromtimestamp(slot, timezone.utc).date().isoformat()
            used = db.execute("SELECT requests FROM openrouter_usage WHERE day = ?", (day,)).fetchone()
            if used and used[0] >= daily_limit:
                return None
            self._set_meta(db, "next_request_at", repr(slot + spacing))
            db.execute("INSERT INTO openrouter_usage VALUES (?, 1) "
                       "ON CONFLICT (day) DO UPDATE SET requests = requests + 1", (day,))
        return slot

    def hold_requests(self, until: float) -> None:
        """Book nothing before ``until``: OpenRouter says the account has used up the current minute."""
        with self._transaction() as db:
            self._set_meta(db, "next_request_at", repr(max(self.booked_until(), until)))

    def booked_until(self) -> float:
        """The start of the next free slot, in seconds since the epoch."""
        with self._lock:
            return float(self._get_meta(self._db, "next_request_at") or 0)

    def requests_on(self, moment: datetime) -> int:
        day = moment.astimezone(timezone.utc).date().isoformat()
        rows = self._rows("SELECT requests FROM openrouter_usage WHERE day = ?", (day,))
        return rows[0][0] if rows else 0

    # ---------------------------------------------------------------- seats and midterms

    def seats(self) -> list[Seat]:
        return [Seat(**row) for row in self._rows("SELECT * FROM seats ORDER BY priority")]

    @staticmethod
    def _write_seats(db: sqlite3.Connection, seats: Sequence[Seat]) -> None:
        db.execute("DELETE FROM seats")
        db.executemany("INSERT INTO seats VALUES (:model_id, :org, :status, :priority)", [asdict(s) for s in seats])

    def update_seats(self, apportion: Callable[[list[Seat]], Sequence[Seat]], quarter: Quarter) -> list[Seat]:
        """Replace the roster with ``apportion(current roster)``. The first call founds the senate."""
        with self._transaction() as db:
            self._write_seats(db, apportion(self.seats()))
            if self._get_meta(db, "founded") is None:
                self._set_meta(db, "founded", str(quarter))
            return self.seats()

    def midterms_due(self, quarter: Quarter) -> bool:
        """Due once in every quarter after the one in which the senate was founded."""
        with self._lock:
            founded = self._get_meta(self._db, "founded")
        return founded is not None and Quarter.parse(founded) < quarter and not self._held_in(quarter)

    def _held_in(self, quarter: Quarter) -> bool:
        return bool(self._rows("SELECT 1 FROM midterm_history WHERE quarter = ?", (str(quarter),)))

    def hold_midterms(self, elect: Callable[[list[Seat], dict[str, Score]], tuple[Sequence[Seat], Sequence[Swap]]],
                      quarter: Quarter, now: datetime, *, again: bool = False) -> Midterms | None:
        """Run ``elect`` on the roster and the scores. Returns None if this quarter's midterms were already held, so
        two sessions that open a quarter together cannot both unseat senators."""
        with self._transaction() as db:
            if self._held_in(quarter) and not again:
                return None
            seats, swaps = elect(self.seats(), self.scores())
            self._write_seats(db, seats)
            db.execute("INSERT INTO midterm_history (quarter, held_at, swaps) VALUES (?, ?, ?)",
                       (str(quarter), stamp(now), json.dumps([asdict(swap) for swap in swaps])))
        return Midterms(str(quarter), stamp(now), tuple(swaps))

    def last_midterms(self) -> Midterms | None:
        rows = self._rows("SELECT * FROM midterm_history ORDER BY id DESC LIMIT 1")
        if not rows:
            return None
        return Midterms(rows[0]["quarter"], rows[0]["held_at"],
                        tuple(Swap(**swap) for swap in json.loads(rows[0]["swaps"])))

    # ---------------------------------------------------------------- sessions

    def record_session(self, record: SessionRecord) -> int | None:
        """Write a finished session in one transaction. Returns the enacted bill's id."""
        with self._transaction() as db:
            session = db.execute(
                "INSERT INTO sessions (convened_at, quarter, question, context, speaker, decided_by, ruling, dissent, "
                "record) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (stamp(record.convened_at), str(Quarter.of(record.convened_at)), record.question, record.context,
                 record.speaker, record.decided_by, record.ruling, record.dissent,
                 json.dumps(record.details))).lastrowid
            ids: dict[str | None, int | None] = {None: None}
            for bill in record.bills:
                won = bill.label == record.enacted
                ids[bill.label] = db.execute(
                    "INSERT INTO bills (session_id, label, author, body, status, enacted_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (session, bill.label, bill.author, bill.body, "pending" if won else "defeated",
                     stamp(record.enacted_at) if won else None)).lastrowid
            for ballot in record.ballots:
                first, second, third = (*ballot.ranking, None, None, None)[:3]
                db.execute(
                    "INSERT INTO ballots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (session, ballot.senator, ids[first], ids[second], ids[third], ballot.challenged is not None,
                     ids[ballot.challenged], ballot.challenge_reason, ballot.dissent_note, ids[ballot.barred],
                     ballot.problem))
        return ids[record.enacted]

    def recent_sessions(self, limit: int = 5) -> list[dict[str, Any]]:
        """The latest sessions, newest first, each with the bill it enacted."""
        return [dict(row) for row in self._rows(
            "SELECT sessions.id, convened_at, question, speaker, decided_by, ruling, dissent, bills.id AS bill_id, "
            "author, status, reason AS veto_reason FROM sessions "
            "LEFT JOIN bills ON bills.session_id = sessions.id AND status <> 'defeated' "
            "LEFT JOIN vetoes ON vetoes.bill_id = bills.id ORDER BY sessions.id DESC LIMIT ?", (limit,))]

    # ---------------------------------------------------------------- the Executive

    def pocket_sign(self, now: datetime, window: timedelta, *, new_query: bool = False) -> list[int]:
        """Sign every pending bill whose veto window has closed, or every pending bill when a new query arrives."""
        with self._transaction() as db:
            due = [row["id"] for row in db.execute("SELECT id, enacted_at FROM bills WHERE status = 'pending'")
                   if new_query or datetime.fromisoformat(row["enacted_at"]) + window <= now]
            db.executemany("UPDATE bills SET status = 'signed', closed_at = ? WHERE id = ?",
                           [(stamp(now), bill_id) for bill_id in due])
        return due

    def pending_bills(self) -> list[dict[str, Any]]:
        rows = self._rows("SELECT bills.id, author, enacted_at, question FROM bills "
                          "JOIN sessions ON sessions.id = session_id WHERE status = 'pending' ORDER BY bills.id")
        return [{**row, "enacted_at": datetime.fromisoformat(row["enacted_at"])} for row in rows]

    def veto(self, bill_id: int, reason: str, now: datetime) -> Veto:
        """Veto a pending bill and return every score that moved."""
        if not reason:
            raise LedgerError("a veto needs a reason")
        with self._transaction() as db:
            bill = db.execute("SELECT bills.*, question FROM bills JOIN sessions ON sessions.id = session_id "
                              "WHERE bills.id = ?", (bill_id,)).fetchone()
            if bill is None:
                raise LedgerError(f"there is no bill {bill_id}")
            if bill["status"] == "defeated":
                raise LedgerError(f"bill {bill_id} was defeated on the floor, so there is nothing to veto")
            if bill["status"] != "pending":
                raise LedgerError(f"bill {bill_id} was already {bill['status']} at {bill['closed_at']}")
            before = self.scores()
            db.execute("UPDATE bills SET status = 'vetoed', closed_at = ? WHERE id = ?", (stamp(now), bill_id))
            db.execute("INSERT INTO vetoes VALUES (?, ?, ?)", (bill_id, reason, stamp(now)))
            changes = []
            for senator, after in sorted(self.scores().items()):
                old = before.get(senator, Score(senator))
                reasons = [text for name, text in (("vetoed_authored", "wrote the bill"),
                                                   ("vetoed_yeas", "voted YEA"),
                                                   ("vindicated_dissents", "challenged it or voted NAY"))
                           if getattr(after, name) > getattr(old, name)]
                if reasons:
                    changes.append(ScoreChange(senator, old.score, after.score, tuple(reasons)))
        return Veto(bill_id, bill["author"], bill["question"], reason, tuple(changes))

    def scores(self) -> dict[str, Score]:
        """Merit by senator. A senator that has not voted yet is absent: its score is 0."""
        return {row["senator"]: Score(**row) for row in self._rows("SELECT * FROM senator_scores")}


def _statements(script: str) -> Iterator[str]:
    """Split a script so that it can run inside a transaction (``executescript`` would commit it)."""
    pending = ""
    for line in script.splitlines(keepends=True):
        pending += line
        if sqlite3.complete_statement(pending):
            yield pending
            pending = ""
