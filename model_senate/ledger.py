"""The ledger: what the senate did, kept in SQLite, and the merit that follows from it.

Bills, ballots and vetoes are the facts. ``senator_scores`` is a view over them, so signing or vetoing a bill changes
every affected score at once, and a score can never drift from the record.

How a ranked ballot counts when a bill is vetoed:

* YEA: the senator ranked the bill first, or called it the same answer as its first choice. NAY: it could have named the
  bill and left it off its ballot. A second or third choice is neither.
* A senator's own bill is on neither list, because the self-voting ban kept it from ranking that bill.
* A constitutional challenge counts when it was aimed at the vetoed bill.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import sqlite3
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from .config import Quarter, SenateError

SCHEMA_VERSION = 3

# What version 2 added. A ledger of version 1 gets it when it is opened, and then what version 3 added.
SINCE_VERSION_1 = """
ALTER TABLE cached_models ADD COLUMN host TEXT NOT NULL DEFAULT 'openrouter';

CREATE TABLE rankings (
    source      TEXT PRIMARY KEY,
    names       TEXT NOT NULL,              -- the models as they are called there, best first, as JSON
    fetched_at  TEXT NOT NULL
);

CREATE TABLE spending (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    host        TEXT NOT NULL,
    model_id    TEXT NOT NULL,
    called_at   REAL NOT NULL,              -- seconds since the epoch
    dollars     REAL NOT NULL,              -- the most that the call can cost, until its real cost is known
    settled     INTEGER NOT NULL
);
CREATE INDEX spending_by_time ON spending (host, called_at);
"""

# Only new tables, and a view with the same columns. A program with version 2 of this package may still have the ledger
# open, such as the MCP server of an app that has been running for weeks. It goes on as if nothing had happened.
SINCE_VERSION_2 = """
CREATE TABLE same_answers (                 -- the bills that a ballot calls the same answer as its first choice
    bill_id     INTEGER NOT NULL REFERENCES bills (id),
    senator     TEXT NOT NULL,
    PRIMARY KEY (bill_id, senator)
);

CREATE TABLE answers_alone (                -- what one strong model said without the senate
    session_id  INTEGER PRIMARY KEY REFERENCES sessions (id),
    leader      TEXT NOT NULL,
    model       TEXT NOT NULL,
    answer      TEXT NOT NULL,
    agrees      INTEGER,                    -- whether it came to the senate's conclusion. NULL if nobody could compare
    difference  TEXT NOT NULL,
    preferred   TEXT CHECK (preferred IN ('senate', 'alone'))   -- by the user, where the two differ
);

CREATE TABLE follow_ups (                   -- questions about a ruling. One leader answers them, without a vote
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES sessions (id),
    asked_at    TEXT NOT NULL,
    question    TEXT NOT NULL,
    leader      TEXT NOT NULL,
    model       TEXT NOT NULL,
    answer      TEXT NOT NULL
);
CREATE INDEX follow_ups_by_session ON follow_ups (session_id);

-- score = surviving_authored + 2 * vindicated_dissents - 2 * vetoed_authored - 2 * vetoed_yeas
-- The last term is the penalty for voting YEA on a bill that the Executive vetoed. It is 0 for everyone else.
-- The Court can also choose a leader's answer. No senator had it on its paper, so it moves nobody's merit. A leader is
-- told by its name: that of every other model has a slash.
DROP VIEW IF EXISTS senator_scores;
CREATE VIEW senator_scores AS
WITH facts (senator, cast_one, surviving, vindicated, vetoed, yea) AS (
    SELECT senator, problem = '', 0, 0, 0, 0
      FROM ballots
    UNION ALL
    SELECT author, 0, status = 'signed', 0, status = 'vetoed', 0
      FROM bills
     WHERE status IN ('signed', 'vetoed')
       AND author LIKE '%/%'
    UNION ALL
    SELECT ballots.senator,
           0,
           0,
           ballots.challenged_bill IS bills.id
               OR bills.id NOT IN (first_choice, ifnull(second_choice, 0), ifnull(third_choice, 0),
                                   ifnull(same_answers.bill_id, 0)),
           0,
           bills.id IN (first_choice, ifnull(same_answers.bill_id, 0))
      FROM ballots
      JOIN bills ON bills.session_id = ballots.session_id
      LEFT JOIN same_answers ON same_answers.bill_id = bills.id AND same_answers.senator = ballots.senator
     WHERE bills.status = 'vetoed'
       AND bills.author LIKE '%/%'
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

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE cached_models (
    model_id    TEXT PRIMARY KEY,
    payload     TEXT NOT NULL,              -- the model's entry in its host's catalogue, as JSON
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
    record      TEXT NOT NULL               -- docket, senators, tally, Court opinions, recusals and so on, as JSON
);

CREATE TABLE bills (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES sessions (id),
    label       TEXT NOT NULL,
    author      TEXT NOT NULL,
    body        TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('defeated', 'pending', 'signed', 'vetoed')),
    enacted_at  TEXT,
    closed_at   TEXT,                       -- when it was signed or vetoed. A recall after that does not change it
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
""" + SINCE_VERSION_1 + SINCE_VERSION_2


SESSION_IN = "session in process "  # the key of a note in ``meta``
NOBODY = 2**30  # no process has a number as high as this
SILENT = "silent model "  # as above
OPENROUTER = "openrouter"
SPENDING_DAYS = 31  # no month is longer, so a cap on any 31 days holds for every month, whenever it begins


def _of(host: str, name: str) -> str:
    """The key of a host's entry in ``meta``. OpenRouter's have no prefix, because version 1 knew no other host."""
    return name if host == OPENROUTER else f"{host} {name}"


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
    recusals: int = 0  # the sessions in which it stepped aside from the answers or from the vote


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
    same: tuple[str, ...] = ()  # the bills that it calls the same answer as its first choice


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
    alone: Mapping[str, Any] | None = None  # what one leader has answered without the senate


@dataclass(frozen=True)
class Swap:
    unseated: str
    score: int
    seated: str
    why: str = "merit"  # or "succession", if its own lab has a better model now
    standing: str = ""  # what the rankings say about the model that gained the seat


@dataclass(frozen=True)
class Midterms:
    quarter: str
    held_at: str
    swaps: tuple[Swap, ...]
    warnings: tuple[str, ...] = ()  # what could not be read for them. The ledger does not keep it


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
    recalled: bool = False  # whether the bill had been signed already


@dataclass(frozen=True)
class FollowUp:
    """A question about a ruling, and what one leader has answered. Nobody has voted on that."""

    asked_at: str
    question: str
    leader: str
    model: str
    answer: str


def stamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def alive(process: int) -> bool:
    """Whether this process still runs. One that belongs to somebody else cannot be a senate that uses this ledger."""
    try:
        os.kill(process, 0)
    except OSError:
        return False
    return True


def booted() -> float:
    """When this computer was started, in seconds since the epoch. The numbers of processes begin anew then."""
    try:
        return time.time() - time.clock_gettime(time.CLOCK_BOOTTIME)  # which goes on while the computer sleeps
    except (AttributeError, OSError):  # a Mac has no such clock, and goes on counting with this one
        return time.time() - time.monotonic()


class Ledger:
    """One connection, one lock. Every write is a single ``BEGIN IMMEDIATE`` transaction, so a CLI call and several
    MCP servers can share the file."""

    def __init__(self, path: str | Path, *, dry_run: bool = False):
        self.path = str(path)
        self.dry_run = dry_run
        self._lock = threading.RLock()
        try:
            if self.path != ":memory:":
                Path(self.path).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                # Questions and rulings can be private: only the owner may read them. A file that exists is left alone,
                # because closing it again would drop the locks that this process holds on it through another Ledger.
                with contextlib.suppress(FileExistsError):
                    os.close(os.open(os.path.realpath(self.path), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
            self._db = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
        except (OSError, sqlite3.Error) as exc:
            raise LedgerError(f"cannot use the ledger {self.path}: {exc}") from exc
        self._db.row_factory = sqlite3.Row
        try:
            self._rows("PRAGMA foreign_keys = ON")
            self._rows("PRAGMA secure_delete = ON")  # or a question that was stopped could still be read in the file
            self._prepare("dry-run" if dry_run else "live")
        except LedgerError:
            self._db.close()
            raise

    def _prepare(self, kind: str) -> None:
        with self._transaction() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if db.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]:
                    raise LedgerError(f"{self.path} is an SQLite database, but not a senate ledger")
                for statement in _statements(SCHEMA):
                    db.execute(statement)
                self._set_meta(db, "kind", kind)
            elif 0 < version < SCHEMA_VERSION:
                for statement in _statements("".join((SINCE_VERSION_1, SINCE_VERSION_2)[version - 1:])):
                    db.execute(statement)
            elif version != SCHEMA_VERSION:
                raise LedgerError(f"{self.path} has ledger version {version}; this package reads {SCHEMA_VERSION}")
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            found = self._get_meta("kind")
            if found != kind:
                raise LedgerError(f"{self.path} is a {found} ledger. Dry runs and live sessions must not share one: "
                                  "scripted votes would count towards real merit.")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextlib.contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """The database, for one thread at a time. What SQLite complains about leaves as a LedgerError."""
        with self._lock:
            try:
                yield self._db
            except (OverflowError, sqlite3.Error) as exc:  # the first for a number that is no bill's
                raise LedgerError(f"cannot use the ledger {self.path}: {exc}") from exc

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._connection() as db:
            try:  # Ctrl-C can come during the first line, too, and then the transaction has begun
                db.execute("BEGIN IMMEDIATE")
                yield db
                db.execute("COMMIT")
            except BaseException:
                if db.in_transaction:  # a COMMIT that fails leaves it open, but a full disk has ended it
                    db.execute("ROLLBACK")
                raise

    def _rows(self, sql: str, args: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._connection() as db:
            return db.execute(sql, args).fetchall()

    def _get_meta(self, key: str) -> str | None:
        rows = self._rows("SELECT value FROM meta WHERE key = ?", (key,))
        return rows[0][0] if rows else None

    @staticmethod
    def _set_meta(db: sqlite3.Connection, key: str, value: str) -> None:
        db.execute("INSERT INTO meta VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                   (key, value))

    def note(self, key: str) -> str:
        """A short note that has to outlive this process. Empty if there is none."""
        return self._get_meta(key) or ""

    def take_note(self, key: str, value: str) -> None:
        with self._transaction() as db:
            self._set_meta(db, key, value)

    # ---------------------------------------------------------------- catalogues and rankings

    def cache_models(self, models: Sequence[Mapping[str, Any]], fetched_at: datetime, host: str = OPENROUTER) -> None:
        with self._transaction() as db:
            db.execute("DELETE FROM cached_models WHERE host = ?", (host,))
            db.executemany("INSERT OR REPLACE INTO cached_models VALUES (?, ?, ?, ?)",
                           [(model["id"], json.dumps(model), stamp(fetched_at), host) for model in models])
            self._set_meta(db, _of(host, "models_outdated"), "")

    def cached_models(self, host: str = OPENROUTER) -> tuple[list[dict[str, Any]], datetime | None]:
        rows = self._rows("SELECT payload, fetched_at FROM cached_models WHERE host = ?", (host,))
        if not rows:
            return [], None
        return [json.loads(row["payload"]) for row in rows], datetime.fromisoformat(rows[0]["fetched_at"])

    def expire_models(self, host: str = OPENROUTER) -> None:
        """Have the next session fetch the list again. The old one stays as a fallback."""
        with self._transaction() as db:
            self._set_meta(db, _of(host, "models_outdated"), "yes")

    def models_outdated(self, host: str = OPENROUTER) -> bool:
        return bool(self._get_meta(_of(host, "models_outdated")))

    def cache_ranking(self, source: str, names: Sequence[str], fetched_at: datetime) -> None:
        with self._transaction() as db:
            db.execute("INSERT OR REPLACE INTO rankings VALUES (?, ?, ?)",
                       (source, json.dumps(names), stamp(fetched_at)))

    def rankings(self) -> dict[str, tuple[list[str], datetime]]:
        """The rankings as they were last read."""
        return {row["source"]: (json.loads(row["names"]), datetime.fromisoformat(row["fetched_at"]))
                for row in self._rows("SELECT * FROM rankings WHERE names <> '[]'")}

    def mark_silent(self, model_id: str, moment: datetime | None) -> None:
        """Remember when this model last failed to answer at all, or with None, that it is back."""
        with self._transaction() as db:
            db.execute("DELETE FROM meta WHERE key = ?", (SILENT + model_id,))
            if moment:
                self._set_meta(db, SILENT + model_id, stamp(moment))

    def silent_models(self, now: datetime) -> set[str]:
        """The models that did not answer their latest call, if that was in the last 24 hours."""
        return {row["key"].removeprefix(SILENT) for row in self._rows("SELECT * FROM meta WHERE key LIKE ?",
                                                                      (f"{SILENT}%",))
                if now - datetime.fromisoformat(row["value"]) < timedelta(days=1)}

    # ---------------------------------------------------------------- pace, count and cost of the calls

    # These live here, not in the process, because the limits belong to the user's accounts: a CLI call and the MCP
    # servers of several apps all draw on them. Times are in seconds since the epoch.

    def book_slot(self, now: float, spacing: float, host: str = OPENROUTER) -> float:
        """Reserve the next slot for a call to this host, and return its start."""
        with self._transaction() as db:
            booked = self.booked_until(host)
            if booked - now > 60 + 100 * spacing:  # no queue is that long: the clock was set back
                booked = now
            slot = max(now, booked)
            self._set_meta(db, _of(host, "next_request_at"), repr(slot + spacing))
        return slot

    def return_slot(self, spacing: float, host: str = OPENROUTER) -> None:
        """Give back a slot that nobody will use, so that the next free one is earlier by as much."""
        with self._transaction() as db:
            self._set_meta(db, _of(host, "next_request_at"), repr(self.booked_until(host) - spacing))

    def booked_until(self, host: str = OPENROUTER) -> float:
        """The start of the next free slot."""
        return float(self._get_meta(_of(host, "next_request_at")) or 0)

    def hold_requests(self, until: float, host: str = OPENROUTER) -> None:
        """Pause every call until then: the host says that the account has used up the current minute."""
        with self._transaction() as db:
            self._set_meta(db, _of(host, "next_request_at"), repr(max(self.booked_until(host), until)))
            self._set_meta(db, _of(host, "held_until"), repr(until))

    def held_until(self, host: str = OPENROUTER) -> float:
        """The end of the latest pause. A slot before it is void, even if it was booked before the pause began."""
        return float(self._get_meta(_of(host, "held_until")) or 0)

    def reserve(self, host: str, model_id: str, dollars: float, now: float, cap: float) -> int | None:
        """Book the most that a call can cost, before it is made. None if that could take the spending of the last
        ``SPENDING_DAYS`` days over the cap. Whatever happens to the call, and to this process, the sum stays below."""
        with self._transaction() as db:
            if not (dollars >= 0 and self.spent(host, now) + dollars <= cap):  # so "not a number" is refused as well
                return None
            return db.execute("INSERT INTO spending (host, model_id, called_at, dollars, settled) "
                              "VALUES (?, ?, ?, ?, 0)", (host, model_id, now, dollars)).lastrowid

    def settle(self, reservation: int, dollars: float) -> None:
        """Replace a reservation by what the call really cost."""
        with self._transaction() as db:
            db.execute("UPDATE spending SET dollars = ?, settled = 1 WHERE id = ?", (dollars, reservation))

    def correct(self, host: str, since: float, until: float, charged: float, counts: bool) -> tuple[bool, bool]:
        """Settle the calls between these two times whose cost has remained unknown. The host says what it has
        ``charged`` since then for all calls, so theirs is at most what the settled ones leave of it. This takes proof
        that the host's figure ``counts`` the senate's calls: it has to cover the settled ones, now or at an earlier
        look. Returns whether there is that proof, and whether no call since then is unsettled or later than ``until``.
        """
        with self._transaction() as db:
            known, booked = db.execute(
                "SELECT total(dollars * settled), total(dollars * (1 - settled)) FROM spending "
                "WHERE host = ? AND called_at >= ? AND called_at < ?", (host, since, until)).fetchone()
            counts = known * 0.9 <= charged and (counts or known > 0)
            if counts and booked:
                db.execute("UPDATE spending SET dollars = dollars * ?, settled = 1 "
                           "WHERE host = ? AND called_at >= ? AND called_at < ? AND NOT settled",
                           (min(1.0, max(0.0, charged - known) / booked), host, since, until))
            left = db.execute("SELECT 1 FROM spending WHERE host = ? AND called_at >= ? "
                              "AND (called_at >= ? OR NOT settled) LIMIT 1", (host, since, until)).fetchone()
        return counts, left is None

    def spent(self, host: str, now: float) -> float:
        """What this host's calls cost in the last ``SPENDING_DAYS`` days, with every open reservation. A call that
        seems to lie in the future counts too: the clock was set back."""
        rows = self._rows("SELECT coalesce(sum(dollars), 0) FROM spending WHERE host = ? AND called_at > ?",
                          (host, now - SPENDING_DAYS * 24 * 3600))
        return rows[0][0]

    def count_request(self, now: float, daily_limit: int) -> bool:
        """Count a call that is about to start. False if the day's requests are spent."""
        moment = datetime.fromtimestamp(now, timezone.utc)
        with self._transaction() as db:
            if self.requests_on(moment) >= daily_limit:
                return False
            db.execute("INSERT INTO openrouter_usage VALUES (?, 1) "
                       "ON CONFLICT (day) DO UPDATE SET requests = requests + 1", (moment.date().isoformat(),))
        return True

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

    def update_seats(self, apportion: Callable[[list[Seat]], Sequence[Seat]]) -> list[Seat]:
        """Replace the roster with ``apportion(current roster)``."""
        with self._transaction() as db:
            self._write_seats(db, apportion(self.seats()))
            return self.seats()

    def midterms_due(self, quarter: Quarter) -> bool:
        """Due once in every quarter after the one of the first session."""
        first = self._rows("SELECT quarter FROM sessions ORDER BY id LIMIT 1")
        return bool(first) and Quarter.parse(first[0][0]) < quarter and not self.held_in(quarter)

    def held_in(self, quarter: Quarter) -> bool:
        return bool(self._rows("SELECT 1 FROM midterm_history WHERE quarter = ?", (str(quarter),)))

    def hold_midterms(self, elect: Callable[[list[Seat], dict[str, Score]], tuple[Sequence[Seat], Sequence[Swap]]],
                      quarter: Quarter, now: datetime, *, again: bool = False) -> Midterms | None:
        """Run ``elect`` on the roster and the scores. Returns None if this quarter's midterms were already held, so
        two sessions that open a quarter together cannot both unseat senators."""
        with self._transaction() as db:
            if self.held_in(quarter) and not again:
                return None
            seats, swaps = elect(self.seats(), self.scores())
            self._write_seats(db, seats)
            db.execute("INSERT INTO midterm_history (quarter, held_at, swaps) VALUES (?, ?, ?)",
                       (str(quarter), stamp(now), json.dumps([asdict(swap) for swap in swaps])))
        return Midterms(str(quarter), stamp(now), tuple(swaps))

    def last_midterms(self) -> Midterms | None:
        """The latest midterms. If they were held more than once in their quarter, this is the sum of all rounds."""
        rows = self._rows("SELECT * FROM midterm_history WHERE quarter = "
                          "(SELECT quarter FROM midterm_history ORDER BY id DESC LIMIT 1) ORDER BY id")
        if not rows:
            return None
        return Midterms(rows[-1]["quarter"], rows[-1]["held_at"],
                        tuple(Swap(**swap) for row in rows for swap in json.loads(row["swaps"])))

    # ---------------------------------------------------------------- sessions

    def record_session(self, record: SessionRecord, *, sign: bool = False) -> int | None:
        """Write a finished session in one transaction. Returns the enacted bill's id. With ``sign``, its ruling signs
        the bills that the user could see when the question came. A session that is stopped before this signs nothing,
        and neither does one without a ruling."""
        with self._transaction() as db:
            if sign and record.enacted:
                db.execute("UPDATE bills SET status = 'signed', closed_at = ? "
                           "WHERE status = 'pending' AND enacted_at <= ?",
                           (stamp(record.enacted_at), stamp(record.convened_at)))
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
                db.executemany("INSERT INTO same_answers VALUES (?, ?)",
                               [(ids[label], ballot.senator) for label in ballot.same])
            if record.alone:
                db.execute("INSERT INTO answers_alone (session_id, leader, model, answer, agrees, difference) VALUES "
                           "(:session, :leader, :model, :answer, :agrees, :difference)",
                           {"session": session, **record.alone})
        return ids[record.enacted]

    def has_sat(self) -> bool:
        """Whether a session is on record."""
        return bool(self._rows("SELECT 1 FROM sessions LIMIT 1"))

    def have_sat(self) -> set[str]:
        """The senators who have been in a session, and in one since the latest midterms that gave them their seat."""
        since = {swap["seated"]: row["held_at"] for row in self._rows("SELECT * FROM midterm_history ORDER BY id")
                 for swap in json.loads(row["swaps"])}
        return {senator for row in self._rows("SELECT convened_at, record FROM sessions")
                for senator in json.loads(row["record"]).get("senators", ())
                if row["convened_at"] >= since.get(senator, "")}

    def have_answered(self) -> set[str]:
        """The models that have filed a bill or voted in any session. A leader whose answer was before the Court is none
        of them, and belongs to no host."""
        return {row[0] for row in self._rows("SELECT author FROM bills WHERE author LIKE '%/%' "
                                             "UNION SELECT senator FROM ballots")}

    @contextlib.contextmanager
    def in_session(self, question: str, now: datetime, context: str = "") -> Iterator[Callable[[], None]]:
        """Keep a note for as long as this process holds a session, or until somebody calls what this gives. A note
        without its process is all that is left of a session that was broken off. The next session takes it away."""
        key, mark = f"{SESSION_IN}{os.getpid()}", secrets.token_hex(8)

        def forget() -> None:  # but not the note of the next one, which the user can have begun by now
            with contextlib.suppress(LedgerError), self._transaction() as db:
                if json.loads(self._get_meta(key) or "{}").get("mark") == mark:
                    db.execute("DELETE FROM meta WHERE key = ?", (key,))

        try:
            with self._transaction() as db:
                for note in self._session_notes():
                    if not self._goes_on(note):
                        db.execute("DELETE FROM meta WHERE key = ?", (f"{SESSION_IN}{note['process']}",))
                self._set_meta(db, key, json.dumps({"convened_at": stamp(now), "question": question,
                                                    "context": context, "booted": booted(), "mark": mark}))
        except KeyboardInterrupt:  # it can be on record all the same. After an error, it is not, and the user would
            forget()  # wait for a locked ledger twice
            raise
        try:
            yield forget
        finally:
            forget()

    def add_facts(self, context: str) -> None:
        """Note what the user has added to the facts since this process's session began, so that it comes back, too."""
        key = f"{SESSION_IN}{os.getpid()}"
        with self._transaction() as db:
            if note := self._get_meta(key):
                self._set_meta(db, key, json.dumps({**json.loads(note), "context": context}))

    @staticmethod
    def _goes_on(note: Mapping[str, Any]) -> bool:
        """After a restart of the computer, another program can have the number. The clock may have been set a bit."""
        return alive(note["process"]) and abs(note.get("booted", now := booted()) - now) < 600

    def _session_notes(self) -> list[dict[str, Any]]:
        return [{"process": int(row["key"].removeprefix(SESSION_IN)), **json.loads(row["value"])}
                for row in self._rows("SELECT * FROM meta WHERE key LIKE ? ORDER BY value", (f"{SESSION_IN}%",))]

    def unfinished_sessions(self) -> list[dict[str, Any]]:
        """The sessions that have no ruling yet, and those that will never have one."""
        return [{"convened_at": note["convened_at"], "question": note["question"],
                 "state": "in session" if self._goes_on(note) else "broken off"} for note in self._session_notes()]

    def cut_off(self) -> dict[str, str]:
        """The question and the context of the latest session that was broken off, or nothing."""
        lost = [note for note in self._session_notes() if not self._goes_on(note)]
        return {"question": lost[-1]["question"], "context": lost[-1].get("context", "")} if lost else {}

    def break_off(self) -> None:
        """This file comes from another machine, so nobody here holds its sessions. By chance, a process of this machine
        can have the same number."""
        with self._transaction() as db:
            for note in self._session_notes():
                db.execute("UPDATE meta SET key = ? WHERE key = ?", (
                    f"{SESSION_IN}{NOBODY + note['process'] % NOBODY}", f"{SESSION_IN}{note['process']}"))

    def recent_sessions(self, limit: int = 5, *, pending: bool = False) -> list[dict[str, Any]]:
        """The latest sessions, newest first, each with the bill it enacted and what the user was told about it. With
        ``pending``, every session whose bill can still be vetoed is among them, however old it is."""
        def told(row: sqlite3.Row) -> dict[str, Any]:
            session = dict(row)
            record = json.loads(session.pop("record"))
            tally, enacted = record.get("tally") or {"order": ()}, session.pop("label")
            same, alone = tally.get("alike", {}).get(enacted, ()), self.alone(row["id"])
            author = dict(map(tuple, self._rows("SELECT label, author FROM bills WHERE session_id = ?", (row["id"],))))
            return {**session, "gist": record.get("gist", ""), "decision": record.get("decision", ""),
                    "warnings": record.get("warnings", []),
                    "recusals": record.get("recusals", []), "docket": record.get("docket"),
                    "framed_by": record.get("framed_by"), "follow_ups": self.follow_ups(row["id"]),
                    "asked_alone": alone and {**alone, "judged": bool((record.get("court") or {}).get("rival"))},
                    "written_by": (record.get("written_by") or {}).get("model"),
                    "floor_vote": [{"author": author[label], "votes": tally.get("votes", tally["first_choices"])[label],
                                    "first_choices": tally["first_choices"][label],
                                    "points": tally["points"][label], "same": label in same}
                                   for label in tally["order"]]}

        return [told(row) for row in self._rows(
            "SELECT sessions.id, convened_at, question, speaker, decided_by, ruling, dissent, record, "
            "bills.id AS bill_id, label, author, reason AS veto_reason, "
            "CASE WHEN vetoed_at > closed_at THEN 'recalled' ELSE status END AS status FROM sessions "
            "LEFT JOIN bills ON bills.session_id = sessions.id AND status <> 'defeated' "
            "LEFT JOIN vetoes ON vetoes.bill_id = bills.id "
            "WHERE sessions.id IN (SELECT id FROM sessions ORDER BY id DESC LIMIT ?) OR (? AND status = 'pending') "
            "ORDER BY sessions.id DESC", (limit, pending))]

    def session_of(self, bill_id: int) -> dict[str, Any]:
        """All that is on record about the session with this ruling: its row, its bills, and ``record`` as it was."""
        rows = self._rows("SELECT sessions.*, reason AS veto_reason FROM sessions "
                          "JOIN bills ON session_id = sessions.id LEFT JOIN vetoes ON bill_id = bills.id "
                          "WHERE bills.id = ? AND status <> 'defeated'", (bill_id,))
        if not rows:
            raise LedgerError(f"there is no ruling with the number {bill_id}")
        bills = self._rows("SELECT label, author, body, status <> 'defeated' AS won FROM bills WHERE session_id = ?",
                           (rows[0]["id"],))
        return {**rows[0], "record": json.loads(rows[0]["record"]), "bills": [dict(bill) for bill in bills]}

    def follow_ups(self, session: int) -> list[dict[str, Any]]:
        return [dict(row) for row in self._rows("SELECT asked_at, question, leader, model, answer FROM follow_ups "
                                                "WHERE session_id = ? ORDER BY id", (session,))]

    def alone(self, session: int) -> dict[str, Any] | None:
        """What one leader has answered to the question of this session without the senate."""
        found = [dict(row) for row in self._rows("SELECT leader, model, answer, agrees, difference, preferred "
                                                 "FROM answers_alone WHERE session_id = ?", (session,))]
        return {**found[0], "agrees": {0: False, 1: True}.get(found[0]["agrees"])} if found else None

    def prefer(self, session: int, preferred: str) -> None:
        with self._transaction() as db:
            changed = db.execute("UPDATE answers_alone SET preferred = ? WHERE session_id = ? AND agrees = 0",
                                 (preferred, session)).rowcount
        if not changed:
            raise LedgerError("there are no two answers to choose from")

    def compared(self) -> dict[str, int]:
        """How the senate stands against one strong model that was asked alone: in how many questions somebody has
        compared the two, in how many both came to the same conclusion, and where they did not, how often the Court had
        to choose between the two, how often it chose the single answer, and which one the user has found better."""
        row, = self._rows("SELECT count(agrees) AS questions, count(*) FILTER (WHERE agrees) AS same, "
                          "count(*) FILTER (WHERE EXISTS (SELECT 1 FROM bills JOIN sessions "
                          "ON sessions.id = bills.session_id WHERE bills.session_id = answers_alone.session_id "
                          "AND author = leader AND decided_by = 'court')) AS court_judged, "
                          "count(*) FILTER (WHERE EXISTS (SELECT 1 FROM bills WHERE bills.session_id = "
                          "answers_alone.session_id AND author = leader AND status <> 'defeated')) AS court_chose_it, "
                          "count(*) FILTER (WHERE preferred = 'senate') AS preferred_the_senate, "
                          "count(*) FILTER (WHERE preferred = 'alone') AS preferred_it FROM answers_alone")
        return dict(row)

    def add_follow_up(self, session: int, follow_up: FollowUp) -> None:
        with self._transaction() as db:
            db.execute("INSERT INTO follow_ups (session_id, asked_at, question, leader, model, answer) VALUES "
                       "(:session, :asked_at, :question, :leader, :model, :answer)",
                       {"session": session, **asdict(follow_up)})

    def copy_to(self, path: str | os.PathLike[str]) -> None:
        """Write a complete copy, also while somebody works with the ledger."""
        with self._connection() as db, contextlib.closing(sqlite3.connect(path)) as copy:
            db.backup(copy)
            copy.execute("PRAGMA journal_mode = DELETE")  # so that the copy is a single file

    # ---------------------------------------------------------------- the Executive

    def pocket_sign(self, now: datetime, window: timedelta) -> list[int]:
        """Sign every pending bill whose veto window has closed. It closes at its time, even if nobody looks at the
        ledger for weeks. ``record_session`` signs the others."""
        with self._transaction() as db:
            ends = {row["id"]: datetime.fromisoformat(row["enacted_at"]) + window
                    for row in db.execute("SELECT id, enacted_at FROM bills WHERE status = 'pending'")}
            due = [bill_id for bill_id, end in ends.items() if end <= now]
            db.executemany("UPDATE bills SET status = 'signed', closed_at = ? WHERE id = ?",
                           [(stamp(ends[bill_id]), bill_id) for bill_id in due])
        return due

    def pending_bills(self) -> list[dict[str, Any]]:
        rows = self._rows("SELECT bills.id, author, enacted_at, question FROM bills "
                          "JOIN sessions ON sessions.id = session_id WHERE status = 'pending' ORDER BY bills.id")
        return [{**row, "enacted_at": datetime.fromisoformat(row["enacted_at"])} for row in rows]

    def veto(self, bill_id: int, reason: str, now: datetime, *, late: bool = False) -> Veto:
        """Veto a pending bill, or with ``late`` also recall a signed one, and return every score that moved."""
        if not reason:
            raise LedgerError(f"a {'recall' if late else 'veto'} needs a reason")
        with self._transaction() as db:
            bill = db.execute("SELECT bills.*, question, vetoed_at FROM bills "
                              "JOIN sessions ON sessions.id = session_id LEFT JOIN vetoes ON bill_id = bills.id "
                              "WHERE bills.id = ?", (bill_id,)).fetchone()
            if bill is None:
                raise LedgerError(f"there is no bill {bill_id}")
            if bill["status"] == "defeated":
                raise LedgerError(f"bill {bill_id} was defeated on the floor, so there is nothing to veto")
            signed = bill["status"] == "signed"
            if bill["status"] != "pending" and not (signed and late):
                when = datetime.fromisoformat(bill["vetoed_at"] or bill["closed_at"])
                raise LedgerError(f"this ruling was already {bill['status']} on {when:%Y-%m-%d at %H:%M} UTC"
                                  + (". If it has turned out wrong, you can still recall it" if signed else ""))
            before = self.scores()
            db.execute("UPDATE bills SET status = 'vetoed', closed_at = ? WHERE id = ?",
                       (bill["closed_at"] if signed else stamp(now), bill_id))
            if signed:  # a recall is told by that. In a demo, no time passes between two clicks
                now = max(now, datetime.fromisoformat(bill["closed_at"]) + timedelta(seconds=1))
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
        return Veto(bill_id, bill["author"], bill["question"], reason, tuple(changes), signed)

    def scores(self) -> dict[str, Score]:
        """Merit by senator. One that has neither voted nor recused itself yet is absent: its score is 0. A recusal
        makes up for a missed ballot, so it counts only if there was a roll call."""
        found = {row["senator"]: Score(**row) for row in self._rows("SELECT * FROM senator_scores")}
        aside = Counter(recusal["who"] for row in self._rows(
            """SELECT record FROM sessions WHERE instr(record, '"recusals": [{')
               AND id IN (SELECT session_id FROM ballots)""")
                        for recusal in json.loads(row["record"])["recusals"] if recusal["stage"] in ("bills", "vote"))
        return {who: replace(found.get(who, Score(who)), recusals=aside[who]) for who in {**found, **aside}}


def _statements(script: str) -> Iterator[str]:
    """Split a script so that it can run inside a transaction (``executescript`` would commit it)."""
    pending = ""
    for line in script.splitlines(keepends=True):
        pending += line
        if sqlite3.complete_statement(pending):
            yield pending
            pending = ""
