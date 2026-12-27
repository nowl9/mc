"""The senate's page inside Google Colab. ``senate.ipynb`` starts it with one click.

Everything stays in the notebook: the page is the output of a cell and talks to Python through Colab's callbacks. The
machine is gone when Colab ends the session. So keys come from Colab's Secrets, and the ledger can be kept in Google
Drive.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import shutil
import tempfile
import threading
from datetime import datetime
from pathlib import Path

from .cli import DEFAULTS
from .config import DEFAULT_CONSTITUTION_PATH, ConstitutionConfig, SenateError, load_constitution, resolve_db_path
from .ledger import Ledger
from .page import HTML, Office, Setup, open_office
from .providers import one_line, run

CALLBACK = "model_senate.page"
DRIVE = Path("/content/drive")
KEPT = DRIVE / "MyDrive/model_senate"  # the folder in Google Drive

LOG = "~/.model_senate/log.txt"

office: Office | None = None  # one for each runtime, so that running the cell again loses nothing
_connected = False  # whether the ledger is kept in Google Drive
_door = threading.Lock()  # so that the copies to Google Drive are made one after the other


class ColabSetup(Setup):
    """What each part needs in Colab."""

    PARTS = {**Setup.PARTS,
             "Gemini": "Google's leader. It works at once with the Gemini that comes with Colab. For the one of your "
                       "Google AI plan, open Colab's Terminal (at the bottom) and run: agy login --no-browser"}
    ADVICE = {
        "ChatGPT": "Press Connect ChatGPT under Set up, open the link that appears, and enter the code there. The "
                   "security settings of ChatGPT must allow the device code login.",
        "Claude": "Once, on your own computer, make a token for a year with: claude setup-token. Save it in Colab's "
                  "Secrets as CLAUDE_CODE_OAUTH_TOKEN, then press Look again under Set up"}
    KEEPING = ("A key that you enter here is gone when Colab ends the session. To keep it, click the key icon at the "
               "left edge of Colab, save it there under its name, such as OPENROUTER_API_KEY, and allow this notebook "
               "to read it.")
    LOG = f"More is in {LOG}."
    CONNECTS = frozenset({"ChatGPT"})
    NOTEBOOK = ""  # this is where it leads
    # Not ANTHROPIC_API_KEY: a key that was saved for another notebook would be billed here.
    SECRETS = (*(key for key, _ in Setup.KEYS.values()), "CLAUDE_CODE_OAUTH_TOKEN")

    given: dict[str, str] = {}  # the secrets as they were when Colab last gave them

    def __init__(self) -> None:
        super().__init__()
        self._room = Path(tempfile.mkdtemp(prefix="senate-"))

    def advice(self, name: str, state: str) -> str:
        if name == "Claude" and os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
            return "Claude Code is being installed. That can take a minute" if name in self.connecting else state
        return self.ADVICE.get(name) or super().advice(name, state)

    def refresh(self) -> None:
        """Take the user's keys from Colab's Secrets. One that has changed there replaces the one in use."""
        from google.colab import userdata
        for name in self.SECRETS:
            try:
                value = (userdata.get(name) or "").strip()
            except userdata.TimeoutException:  # Colab may still be asking the user. A second request would ask again
                raise SenateError(f"Colab wants to know whether this notebook may read {name}. Choose Grant access, "
                                  "then press Look again under Set up.") from None
            except Exception:  # there is no such secret, or this notebook may not read it
                continue
            if value and value != self.given.get(name):
                self.given[name] = os.environ[name] = value

    def wanted(self) -> list[str]:
        return ["Claude"] if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") and not shutil.which("claude") else []

    def connect(self, name: str) -> None:
        program, package = {"ChatGPT": ("codex", "@openai/codex"),
                            "Claude": ("claude", "@anthropic-ai/claude-code")}[name]
        if not shutil.which(program):
            self._run(name, 10 * 60, "npm", "install", "-g", package)
        if name == "ChatGPT":
            self._run(name, 16 * 60, "codex", "login", "--device-auth")  # the code is valid for 15 minutes

    def output(self, name: str) -> str:
        try:
            text = self._log(name).read_text("utf-8", "replace")
        except OSError:
            return ""
        return re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\r", "", text).strip()[-2000:]

    def _log(self, name: str) -> Path:
        return self._room / name

    def _run(self, name: str, seconds: float, *command: str) -> None:
        """Run a command whose output the page shows while it runs."""
        code, *_ = run(["/bin/sh", "-c", 'exec "$@" >"$0" 2>&1', str(self._log(name)), *command], seconds=seconds)
        if code:
            raise SenateError(f"{' '.join(command)} failed: {one_line(self.output(name)) or f'exit code {code}'}")
        self._log(name).unlink()


# -------------------------------------------------------------------- the ledger in Google Drive


def connect_drive(wanted: bool) -> bool:
    """Whether the user's Google Drive can be used. Colab asks the user before it connects it."""
    if wanted and not KEPT.parent.is_dir():
        from google.colab import drive
        drive.mount(str(DRIVE))
    return KEPT.parent.is_dir()


def note_of(work: Path | str) -> Path:
    """The file that holds the fingerprint of Google Drive's ledger, as this machine has last read or written it."""
    return Path(f"{work}.in-drive")


def fingerprint(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def replaced(work: Path | str) -> bool:
    """Whether the ledger in Google Drive is not that one, because the user or another machine has put it there."""
    kept, note = KEPT / "senate.db", note_of(work)
    return kept.exists() and not (note.exists() and Path(work).exists() and note.read_text() == fingerprint(kept))


def deliver(ledger: Ledger, name: str) -> str:
    """Copy the ledger to the folder in Google Drive, where SQLite cannot work directly. Returns its fingerprint."""
    copy = Path(f"{ledger.path}.copy")
    try:
        ledger.copy_to(copy)
        KEPT.mkdir(exist_ok=True)  # but not the folder above it: without that one, Drive is no longer connected
        shutil.copyfile(copy, KEPT / f"{name}.new")
        os.replace(KEPT / f"{name}.new", KEPT / name)
        return fingerprint(copy)
    finally:
        copy.unlink(missing_ok=True)


def aside() -> str:
    return f"senate-{datetime.now():%Y%m%d-%H%M%S}.db"


def restore(work: Path) -> str:
    """Put the ledger from Google Drive where the senate works, unless it is the one that this machine has put there.
    What was recorded here before goes to Drive as a file of its own. Returns what the user should know."""
    if not replaced(work):
        return ""
    work.parent.mkdir(parents=True, exist_ok=True)
    found, told = Path(f"{work}.found"), ""
    try:
        shutil.copyfile(KEPT / "senate.db", found)
        mark = fingerprint(found)
        Ledger(found).close()  # it can be damaged, and then the ledger that is here stays
        if work.exists():
            ledger = Ledger(work)
            try:
                if ledger.has_sat():
                    deliver(ledger, name := aside())
                    told = f"The ledger from your Google Drive is open. What was recorded here before is in {name}."
            finally:
                ledger.close()
        os.replace(found, work)
        note_of(work).write_text(mark)
    finally:
        found.unlink(missing_ok=True)
    return told


def save(ledger: Ledger) -> None:
    """Copy the ledger to Google Drive. Another one that has appeared there since is kept under another name."""
    name = ""
    with _door:
        try:
            if replaced(ledger.path):
                os.replace(KEPT / "senate.db", KEPT / (name := aside()))
            note_of(ledger.path).write_text(deliver(ledger, "senate.db"))
        except OSError as exc:
            raise SenateError(f"The ledger could not be copied to your Google Drive: {exc}") from exc
    if name:
        raise SenateError("The ledger in your Google Drive came from somewhere else, such as a second Colab session. "
                          f"Nothing is lost: it is now called {name} there, and senate.db is the one of this page. To "
                          "open the other one, rename it to senate.db and run the cell again.")


# -------------------------------------------------------------------- the page


def start(keep_in_drive: bool = False) -> None:
    """Show the page below the cell. Another run of the cell shows the same senate again."""
    global office, _connected
    from google.colab import output
    from IPython.display import HTML as Html
    from IPython.display import JSON, display

    told, connected = "", False
    try:
        connected = connect_drive(keep_in_drive)
    except Exception as exc:  # the user has refused, or Google does not answer
        told = f"Google Drive is not connected: {one_line(exc)}. Run the cell again to try once more."
    rules = Path(DEFAULT_CONSTITUTION_PATH).expanduser()
    if connected and not os.path.lexists(rules):  # so that a constitution in the folder counts, whenever it comes
        rules.parent.mkdir(parents=True, exist_ok=True)
        rules.symlink_to(KEPT / "constitution.json")
    try:
        config = load_constitution()
    except SenateError:  # the page says what is wrong with it
        config = ConstitutionConfig()
    work = resolve_db_path(config)

    news = connected and (not _connected or replaced(work))
    if news and office and office.sitting and not office.sitting.done.is_set():
        told = "The senate is in session. When it has ruled, run the cell again to use your Google Drive."
    elif office is None or news:
        if office and office.chamber:
            office.chamber.ledger.close()
        try:
            told = restore(work) if news else told
        except (OSError, SenateError) as exc:
            told, connected = (f"The file model_senate/senate.db in your Google Drive cannot be used, so this session "
                               f"goes on without it: {one_line(exc)}"), False
        log = Path(LOG).expanduser()
        log.parent.mkdir(exist_ok=True)
        logging.basicConfig(filename=log)
        office, _connected = open_office(argparse.Namespace(**DEFAULTS), ColabSetup(), after=keep), connected
        office.look()
    if told:
        office.message = told
    office.caution = "" if _connected else ("Colab forgets this senate when the session ends. To keep it, tick "
                                            "remember_in_google_drive above and run the cell again.")
    output.register_callback(CALLBACK, lambda *args: JSON(office.call(*args)))
    page = HTML.read_text("utf-8")
    display(Html(page[page.index("<!-- page begins -->"):page.index("<!-- page ends -->")]))


def keep() -> None:
    if _connected and office and office.chamber:
        save(office.chamber.ledger)
