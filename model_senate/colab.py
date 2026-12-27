"""The senate's page inside Google Colab. ``senate.ipynb`` starts it with one click.

Everything stays in the notebook: the page is the output of a cell and talks to Python through Colab's callbacks. The
machine is gone when Colab ends the session. So keys come from Colab's Secrets, and the ledger can be kept in Google
Drive.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from .cli import DEFAULTS
from .config import SenateError, load_constitution, resolve_db_path
from .ledger import Ledger
from .page import HTML, Office, Setup, open_office
from .providers import one_line, run

CALLBACK = "model_senate.page"
DRIVE = Path("/content/drive")
KEPT = DRIVE / "MyDrive/model_senate"  # the folder in Google Drive

LOG = "~/.model_senate/log.txt"

office: Office | None = None  # one for each runtime, so that running the cell again loses nothing
_connected = False  # whether the ledger is kept in Google Drive


class ColabSetup(Setup):
    """What each part needs in Colab."""

    PARTS = {**Setup.PARTS,
             "Claude": "Anthropic's leader, on your Claude plan.",
             "Gemini": "Google's leader. It works at once with the Gemini that comes with Colab. For the one of your "
                       "Google AI plan, open Colab's Terminal (at the bottom) and run: agy login --no-browser"}
    ADVICE = {
        "ChatGPT": "Press the button, open the link that appears, and enter the code there. The security settings of "
                   "ChatGPT must allow the device code login.",
        "Claude": "Once, on your own computer, make a token for a year with: claude setup-token. Save it in Colab's "
                  "Secrets as CLAUDE_CODE_OAUTH_TOKEN, then press Look again"}
    KEEPING = ("A key that you enter here is gone when Colab ends the session. To keep it, click the key icon at the "
               "left edge of Colab, save it there under the name in the field, and allow this notebook to read it.")
    LOG = f"More is in {LOG}."
    CONNECTS = frozenset({"ChatGPT"})
    SECRETS = (*(key for key, _ in Setup.KEYS.values()), "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY")

    def __init__(self) -> None:
        super().__init__()
        self._room = Path(tempfile.mkdtemp(prefix="senate-"))

    def advice(self, name: str, state: str) -> str:
        if name == "Claude" and (os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")):
            return state
        return self.ADVICE.get(name) or super().advice(name, state)

    def refresh(self) -> None:
        """Take the user's keys from Colab's Secrets, and install what they are for."""
        from google.colab import userdata
        for name in self.SECRETS:
            if os.environ.get(name):
                continue
            try:
                value = (userdata.get(name) or "").strip()
            except userdata.TimeoutException:  # Colab may still be asking the user. A second request would ask again
                raise SenateError(f"Colab wants to know whether this notebook may read {name}. Choose Grant access, "
                                  "then press Look again under Set up.") from None
            except Exception:  # there is no such secret, or this notebook may not read it
                continue
            if value:
                os.environ[name] = value
        if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") and not shutil.which("claude"):
            self._install("Claude", "npm", "install", "-g", "@anthropic-ai/claude-code")
        if os.environ.get("ANTHROPIC_API_KEY") and importlib.util.find_spec("anthropic") is None:
            self._install("Claude", sys.executable, "-m", "pip", "install", "-q", "anthropic")
            importlib.invalidate_caches()

    def connect(self, name: str) -> None:
        if not shutil.which("codex"):
            self._install(name, "npm", "install", "-g", "@openai/codex")
        self._run(name, ("codex", "login", "--device-auth"), 16 * 60)  # the code is valid for 15 minutes
        self._log(name).unlink()

    def output(self, name: str) -> str:
        try:
            text = self._log(name).read_text("utf-8", "replace")
        except OSError:
            return ""
        return re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\r", "", text).strip()[-2000:]

    def _log(self, name: str) -> Path:
        return self._room / name

    def _install(self, name: str, *command: str) -> None:
        self._run(name, command, 10 * 60)
        self._log(name).unlink()

    def _run(self, name: str, command: tuple[str, ...], seconds: float) -> None:
        """Run a command whose output the page shows while it runs."""
        code, *_ = run(["/bin/sh", "-c", 'exec "$@" >"$0" 2>&1', str(self._log(name)), *command], seconds=seconds)
        if code:
            raise SenateError(f"{' '.join(command)} failed: {one_line(self.output(name)) or f'exit code {code}'}")


# -------------------------------------------------------------------- the ledger in Google Drive


def connect_drive(wanted: bool) -> bool:
    """Whether the user's Google Drive can be used. Colab asks the user before it connects it."""
    if wanted and not KEPT.parent.is_dir():
        from google.colab import drive
        drive.mount(str(DRIVE))
    return KEPT.parent.is_dir()


def restore(work: Path) -> str:
    """Put the ledger from Google Drive where the senate works. What this session has recorded before goes to Drive as
    a file of its own. Returns what the user should know."""
    kept = KEPT / "senate.db"
    if not kept.exists():
        return ""
    told = ""
    if work.exists():
        aside = KEPT / f"senate-{datetime.now():%Y%m%d-%H%M%S}.db"
        ledger = Ledger(work)
        try:
            if ledger.recent_sessions(1):
                ledger.copy_to(aside)
                told = f"The ledger from your Google Drive is open. What was recorded here before is in {aside.name}."
        finally:
            ledger.close()
    work.parent.mkdir(parents=True, exist_ok=True)
    for name in (work.name, f"{work.name}-wal", f"{work.name}-shm"):
        work.with_name(name).unlink(missing_ok=True)
    shutil.copyfile(kept, work)
    return told


def save(ledger: Ledger) -> None:
    """Copy the ledger to Google Drive. SQLite cannot work there directly."""
    copy = Path(f"{ledger.path}.copy")
    try:
        ledger.copy_to(copy)
        KEPT.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(copy, KEPT / "senate.db.new")
        os.replace(KEPT / "senate.db.new", KEPT / "senate.db")
    except OSError as exc:
        raise SenateError(f"The ledger could not be copied to your Google Drive: {exc}") from exc
    finally:
        copy.unlink(missing_ok=True)


# -------------------------------------------------------------------- the page


def start(keep_in_drive: bool = False) -> None:
    """Show the page below the cell. Another run of the cell shows the same senate again."""
    global office, _connected
    from google.colab import output
    from IPython.display import HTML as Html
    from IPython.display import JSON, display

    connected = connect_drive(keep_in_drive)
    if office is None or connected and not _connected:
        if office and office.sitting and not office.sitting.done.is_set():
            raise SenateError("The senate is in session. Run this cell again when it has ruled.")
        rules = KEPT / "constitution.json"
        options = argparse.Namespace(**{**DEFAULTS, "constitution": str(rules) if connected and rules.exists()
                                        else None})
        work = resolve_db_path(load_constitution(options.constitution), None)
        if office and office.chamber:
            office.chamber.ledger.close()
        told = restore(work) if connected else ""
        file = Path(LOG).expanduser()
        file.parent.mkdir(exist_ok=True)
        logging.basicConfig(filename=file)
        office, _connected = open_office(options, ColabSetup(), after=keep), connected
        office.look()
        office.message = told
    output.register_callback(CALLBACK, lambda *args: JSON(office.call(*args)))
    page = HTML.read_text("utf-8")
    display(Html(page[page.index("<!-- page begins -->"):page.index("<!-- page ends -->")]))


def keep() -> None:
    if _connected and office and office.chamber:
        save(office.chamber.ledger)
