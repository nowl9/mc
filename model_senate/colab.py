"""The senate's page inside Google Colab. ``senate.ipynb`` starts it with one click.

Everything stays in the notebook: the page is the output of a cell and talks to Python through Colab's callbacks. The
machine is gone when Colab ends the session. So keys come from Colab's Secrets, and the ledger can be kept in Google
Drive.
"""

from __future__ import annotations

import argparse
import contextlib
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
             "Claude": "Anthropic's leader, on your Claude plan.",
             "Gemini": "Google's leader. It works at once with the Gemini that comes with Colab. For the one of your "
                       "Google AI plan, open Colab's Terminal (at the bottom) and run: agy login --no-browser"}
    ADVICE = {
        "ChatGPT": "Press Connect ChatGPT under Set up, open the link that appears, and enter the code there. The "
                   "security settings of ChatGPT must allow the device code login.",
        "Claude": "Once, on your own computer, install Claude Code (https://code.claude.com/docs/en/setup) and make a "
                  "token for a year with: claude setup-token. Save it in Colab's Secrets as CLAUDE_CODE_OAUTH_TOKEN, "
                  "then press Look again under Set up"}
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
        """Take the rules from Google Drive, and the user's keys from Colab's Secrets. A key that has changed there
        replaces the one in use, and one that this notebook may not read any more is given up."""
        from google.colab import userdata
        if _connected:
            take_rules()
        for name in self.SECRETS:
            try:
                value = (userdata.get(name) or "").strip()
            except userdata.TimeoutException:  # Colab may still be asking the user. A second request would ask again
                raise SenateError(f"Colab wants to know whether this notebook may read {name}. Choose Grant access, "
                                  "then press Look again under Set up.") from None
            except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
                value = ""
            except Exception:  # Colab has a problem, which says nothing about the secret
                continue
            last = self.given.get(name, "")
            if value and value != last:
                self.given[name] = os.environ[name] = value
            elif last and not value:
                del self.given[name]
                if os.environ.get(name) == last:  # or it was entered on the page
                    del os.environ[name]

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


# -------------------------------------------------------------------- the ledger and the rules in Google Drive


def connect_drive(wanted: bool) -> bool:
    """Whether the user's Google Drive can be used. Colab asks the user before it connects it. If the program behind
    the folder has died, that is no folder for ``os.path``, but an error for ``Path``. Mounting it again repairs it."""
    if wanted and not os.path.isdir(KEPT.parent):
        from google.colab import drive
        drive.mount(str(DRIVE))
    return os.path.isdir(KEPT.parent)


def take_rules() -> None:
    """Use the constitution that lies beside the ledger in Google Drive. It is copied, because with a link the usual
    rules would come back, or no question could be asked, as soon as Drive fails. One of this machine's own stays."""
    rules = Path(DEFAULT_CONSTITUTION_PATH).expanduser()
    mark = Path(f"{rules}.from-drive")
    with contextlib.suppress(OSError):  # then the last copy counts
        if rules.exists() and not mark.exists():
            return
        if (KEPT / "constitution.json").exists():
            rules.parent.mkdir(parents=True, exist_ok=True)
            mark.touch()
            shutil.copyfile(KEPT / "constitution.json", f"{rules}.new")
            os.replace(f"{rules}.new", rules)
        elif KEPT.is_dir():  # the user has taken it away
            rules.unlink(missing_ok=True)
            mark.unlink(missing_ok=True)


def note_of(work: Path | str) -> Path:
    """The file that holds the fingerprint of Google Drive's ledger, as this machine has last read or written it."""
    return Path(f"{work}.in-drive")


def fingerprint(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def replaced(work: Path | str) -> bool:
    """Whether the ledger in Google Drive is not that one, because the user or another machine has put it there."""
    kept, note = KEPT / "senate.db", note_of(work)
    return kept.exists() and not (note.exists() and Path(work).exists() and note.read_text() == fingerprint(kept))


def deliver(ledger: Ledger, name: str, old: str = "") -> str:
    """Copy the ledger to the folder in Google Drive, where SQLite cannot work directly. Returns its fingerprint. With
    ``old``, the one that is there keeps that name, but not before the new one is complete."""
    copy = Path(f"{ledger.path}.copy")
    try:
        ledger.copy_to(copy)
        KEPT.mkdir(exist_ok=True)  # but not the folder above it: without that one, Drive is no longer connected
        shutil.copyfile(copy, KEPT / f"{name}.new")
        if old:
            os.replace(KEPT / name, KEPT / old)
        os.replace(KEPT / f"{name}.new", KEPT / name)
        return fingerprint(copy)
    finally:
        copy.unlink(missing_ok=True)


def aside() -> str:
    """A name in that folder that no file has yet."""
    now = f"senate-{datetime.now():%Y%m%d-%H%M%S}"
    return next(name for name in (f"{now}.db", *(f"{now}-{more}.db" for more in range(2, 1000)))
                if not (KEPT / name).exists())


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
                    told = ("The ledger from your Google Drive is open. What was recorded here before is beside it, in "
                            f"{name}. To open that one instead, rename it to senate.db and run the cell again.")
            finally:
                ledger.close()
        with contextlib.closing(Ledger(found)) as ledger:  # through SQLite, because a thread of the page that was here
            ledger.break_off()  # before can still have the old one open
            ledger.copy_to(work)
        note_of(work).write_text(mark)
    finally:
        found.unlink(missing_ok=True)
    return told


def save(ledger: Ledger) -> None:
    """Copy the ledger to Google Drive. Another one that has appeared there since is kept under another name."""
    name = ""
    with _door:
        try:
            name = aside() if replaced(ledger.path) else ""
            note_of(ledger.path).write_text(deliver(ledger, "senate.db", name))
        except OSError as exc:
            raise SenateError(f"The ledger could not be copied to your Google Drive: {exc}. Tick "
                              "remember_in_google_drive above and run the cell again.") from exc
    if name:
        raise SenateError("The ledger in your Google Drive came from somewhere else, such as a second Colab session. "
                          f"Nothing is lost: it is now called {name} there, and senate.db is the one of this page. To "
                          "open the other one, rename it to senate.db and run the cell again.")


# -------------------------------------------------------------------- the page


def write_log() -> None:
    """With a handler of its own, because Colab can have one for all logs already."""
    file = Path(LOG).expanduser()
    file.parent.mkdir(exist_ok=True)
    handler = logging.FileHandler(file, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logging.getLogger("model_senate").addHandler(handler)


def start(keep_in_drive: bool = False) -> None:
    """Show the page below the cell. Another run of the cell shows the same senate, but looks at everything again: the
    user has perhaps corrected a secret or a rule, or connected Drive once more."""
    global office, _connected
    from google.colab import output
    from IPython.display import HTML as Html
    from IPython.display import JSON, display

    told, connected = "", False
    try:
        connected = connect_drive(keep_in_drive)
    except Exception as exc:  # the user has refused, or Google does not answer
        told = f"Google Drive is not connected: {one_line(exc)}. Run the cell again to try once more."
    if connected:
        take_rules()
    try:
        config = load_constitution()
    except SenateError:  # the page says what is wrong with it
        config = ConstitutionConfig()
    work = resolve_db_path(config)

    try:
        news = connected and (not _connected or replaced(work))
    except OSError:  # Drive has just failed, which the next copy will report
        news = False
    if news and office and office.at_work:
        told = "The senate is in session. When it has ruled, run the cell again to use your Google Drive."
    else:
        if office is None:
            write_log()
        if office is None or news:
            if office and office.chamber:
                office.chamber.ledger.close()
            try:
                told = restore(work) if news else told
            except (OSError, SenateError) as exc:
                told, connected = (f"The file model_senate/senate.db in your Google Drive cannot be used, so this "
                                   f"session goes on without it: {one_line(exc)}"), False
            setup = office.setup if office else ColabSetup()  # a login that has begun goes on
            office, _connected = open_office(argparse.Namespace(**DEFAULTS), setup, after=keep), connected
        office.look()
    if told:
        office.message = told
    office.caution = "" if _connected else (
        "Colab forgets this senate when the session ends. To keep what you do here, tick remember_in_google_drive "
        "above and run the cell again, best before your first question: if your Drive already holds a senate, that one "
        "opens, and this one is saved beside it.")
    output.register_callback(CALLBACK, lambda *args: JSON(office.call(*args)))
    page = HTML.read_text("utf-8")
    display(Html(page[page.index("<!-- page begins -->"):page.index("<!-- page ends -->")]))


def keep(ledger: Ledger) -> None:
    if _connected:
        save(ledger)
