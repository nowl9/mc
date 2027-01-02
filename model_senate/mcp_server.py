"""The senate as an MCP server over stdio: ``python3 -m model_senate.mcp_server``.

A session takes minutes, and many MCP clients drop a tool call after one to five, whether or not it reports progress.
So every session runs in a thread of its own. A call that would wait too long returns early, and ``senate_status``
fetches the ruling.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import signal
import sys
import threading
from dataclasses import asdict
from typing import Any, Callable, Sequence, TypeVar

import anyio
import anyio.to_thread

try:  # mcp 2.x renamed FastMCP
    from mcp.server.mcpserver import Context
    from mcp.server.mcpserver import MCPServer as FastMCP
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:
    from mcp.server.fastmcp import Context, FastMCP
    from mcp.server.fastmcp.exceptions import ToolError

from .chamber import Chamber, Outcome, Sitting
from .cli import DEFAULTS, midterms_text, open_chamber, shared_options
from .config import SenateError, load_constitution
from .providers import die_with_children, one_line

T = TypeVar("T")

WAIT_SECONDS = 50.0  # the strictest clients drop a call after 60
HEARTBEAT_SECONDS = 10.0

INSTRUCTIONS = """\
The senate puts a hard question to AI models from competing labs. They answer it independently, vote on each other's \
anonymous answers, and return one ruling with the strongest dissent. A session takes minutes and uses up a daily \
quota, so consult it when being right matters. Only the human user may veto a ruling."""

BROKEN_OFF = """\
A session was broken off, because the server that held it was stopped, and there will be no ruling from it. If your \
framework starts a server for every call, do not ask again before it keeps one connection open, or starts the server \
with --wait 900."""


ASK_THE_USER = """\
Nothing has been spent on the senators yet. Take the answer from your conversation, or ask the user. Then call \
consult_senate again with the same question and ask_first=false, and put this question and its answer into the \
context. If nobody knows the answer, leave the context as it is."""


async def off_loop(work: Callable[[], T]) -> T:
    """Do blocking work in a thread. Since mcp 2.1 a client only sees the text of a ToolError."""
    try:
        return await anyio.to_thread.run_sync(work)
    except SenateError as exc:
        raise ToolError(str(exc)) from exc


def build_server(senate: Callable[[], Chamber], wait_seconds: float = WAIT_SECONDS) -> FastMCP:
    """``senate`` opens the chamber. It is called for every request, so that a client gets to see what is wrong."""
    server = FastMCP("model-senate", instructions=INSTRUCTIONS)
    latest: Sitting | None = None
    one_at_a_time = anyio.Lock()

    async def as_it_stands(outcome: Outcome) -> Outcome:
        with contextlib.suppress(ToolError):  # the ruling is worth more than the state of its bill
            return await off_loop(lambda: senate().as_it_stands(outcome))
        return outcome

    async def ruling(sitting: Sitting, ctx: Context) -> dict[str, Any]:
        """Wait for the ruling, for as long as a client can be trusted to wait."""
        question = one_line(sitting.asked[0])  # an app can hold several chats, and any of them can fetch the ruling
        started, told, told_at = anyio.current_time(), "", 0.0
        while not sitting.done.is_set():
            elapsed = anyio.current_time() - started
            if elapsed >= wait_seconds:
                return {"status": "in session", "question": question, "stage": sitting.stage,
                        "next_step": "Call senate_status. It waits for the ruling and returns it. The session ends "
                                     "if this server is stopped."}
            if sitting.stage != told or elapsed - told_at >= HEARTBEAT_SECONDS:
                told, told_at = sitting.stage, elapsed
                await ctx.report_progress(elapsed, None, told)
            await anyio.sleep(0.05)
        outcome = await as_it_stands(sitting.outcome) if sitting.outcome else None
        sitting.delivered = True
        if sitting.asks:
            return {"status": "one question first", "question": question, "asks": sitting.asks,
                    "next_step": ASK_THE_USER}
        if outcome is None:
            raise ToolError(sitting.error)
        return {"status": "decided", "question": question, **outcome.summary()}

    @server.tool()
    async def consult_senate(question: str, ctx: Context, context: str = "", ask_first: bool = True) -> dict[str, Any]:
        """Put a hard question to a senate of AI models from competing labs, and get one ruling with its dissent.

        Use it where a wrong answer is expensive: a design decision, a contested claim, the review of a plan or a
        proof. Do not use it for quick lookups: a session takes several minutes and about 15 requests of a daily quota.

        question: complete in itself, because the senators see nothing of this conversation. Ask neutrally.
        context: the facts, code or documents that they need. It reaches them as it is, so keep your own opinion out
            of it, and secrets and personal data too: the hosts of free models may store it and train on it. If you
            see that the answer depends on something that only the user knows, ask them before you call.
        ask_first: whether the senate may ask back for one such fact before it begins. Then the status is "one question
            first", and ``next_step`` says what to do.

        If the status is "in session", the ruling is not ready yet: call senate_status to get it. The ruling carries a
        bill_id. It stands unless the human user vetoes it, so tell them the id along with the ruling. By default the
        ruling on the next question signs it, so let them see it before you ask another one. Until then the same
        question gets the same ruling. Begin with ``gist``, the decision in one sentence, and ``decision``, which says
        how sure the senate is. ``asked_alone`` is what one strong model has answered without the senate: never pass it
        off as the ruling, not even if there is none. ``docket`` is the question as the Speaker has reworded it for the
        senators. If a leader recused itself from that, they saw your own words, too. ``recusals`` names the models that
        stepped aside because of their safeguards. If most do, there is no ruling: do not ask again or reword the
        question to get around that.
        """
        nonlocal latest
        asked = (question, context, ask_first)
        async with one_at_a_time:
            # A client that gave up waiting often asks again, and the server does not always hear that it has gone. That
            # must not start, and pay for, the same session twice. Nor may an app go on asking until fewer models
            # recuse themselves.
            if (latest is None or latest.asked != asked or latest.error or latest.outcome and latest.delivered
                    and not latest.outcome.declined and not (await as_it_stands(latest.outcome)).veto_until):
                if latest is not None and not latest.done.is_set():
                    raise ToolError("The senate is in session on another question. Call senate_status, which waits for "
                                    "that ruling, and then ask again.")
                if latest is not None and latest.outcome and not latest.delivered:
                    raise ToolError("The ruling on an earlier question has not been fetched yet. Call senate_status to "
                                    "get it, and then ask again.")
                latest = Sitting(senate, *asked)
            sitting = latest
        return await ruling(sitting, ctx)

    @server.tool()
    async def senate_status(ctx: Context, past: int = 5) -> dict[str, Any]:
        """Fetch the ruling of the session that consult_senate started, or else show how the senate stands.

        While a session is running this waits for its ruling and returns it. If the status is still "in session", call
        it again. Without an open session it returns the Speaker, the senators and their merit, the bills that can
        still be vetoed, the latest rulings, and which providers are ready.

        past: how many of the latest rulings to list, for instance to find one that has turned out wrong.
        """
        if latest is not None and not latest.delivered:
            return await ruling(latest, ctx)
        standing = await off_loop(lambda: senate().status(past=past))
        for session in filter(None, (standing["last_session"], *standing["earlier_sessions"])):
            del session["veto_reason"]  # the user was told that it stays in their own record
        if any(session["state"] == "broken off" for session in standing["unfinished_sessions"]):
            standing = {"note": BROKEN_OFF, **standing}
        return standing

    @server.tool()
    async def veto_bill(bill_id: int, reason: str, turned_out_wrong: bool = False) -> dict[str, Any]:
        """Veto a ruling on behalf of the human user. This power is theirs alone.

        Call it only after they have told you to veto this bill, and give their reason in their words. Never veto on
        your own judgement; tell them your objection instead. A veto is final. It costs the bill's author and those who
        voted for it merit, and rewards those who opposed it. A bill can be vetoed until its veto_until, and by default
        only until the ruling on the next question. After that, the user can still recall it if it has turned out wrong:
        then set turned_out_wrong. ``next_best`` is the best answer that comes to another conclusion: offer it to them.
        """
        return await off_loop(lambda: senate().rejected(senate().veto(bill_id, reason, late=turned_out_wrong)))

    @server.tool()
    async def run_midterms() -> dict[str, Any]:
        """Hold this quarter's midterms: the senators with the least merit lose their seats to the bench, and if a lab
        has a clearly better new model, it takes over the lab's seat. Public rankings decide which model is better.

        They take place by themselves with the first question of a quarter, and only once in each quarter. Call this
        when the human user asks for it.
        """
        held = await off_loop(lambda: senate().midterms())
        result = asdict(held) if held else None
        return {"midterms": result, "note": midterms_text(result)}

    return server


# -------------------------------------------------------------------- stdout belongs to the protocol


class ProtocolStdout(io.TextIOBase):
    """Stands in for ``sys.stdout``: text goes to stderr, and ``buffer``, which the SDK writes to, is the real one."""

    def __init__(self, wire: io.BufferedWriter):
        self.buffer = wire

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        return sys.stderr.write(text)


def reserve_stdout() -> None:
    """Keep stray output of this process and its children off the protocol's stream. mcp 1.x does not."""
    wire = os.fdopen(os.dup(1), "wb", closefd=False)
    os.dup2(2, 1)
    sys.stdout = ProtocolStdout(wire)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python3 -m model_senate.mcp_server",
                                     description="Serve the senate to an MCP client over stdin and stdout.",
                                     parents=[shared_options(**DEFAULTS)])
    parser.add_argument("--wait", type=float, default=WAIT_SECONDS, metavar="SECONDS",
                        help="how long a call may wait for a ruling (default: %(default)g). Raise it only together "
                             "with the client's own limit for tool calls")
    options = parser.parse_args(argv)
    die_with_children(signal.SIGINT)  # which the SDK would ignore until the client closes stdin
    reserve_stdout()
    chamber, rules, opening = None, None, threading.Lock()

    def senate() -> Chamber:
        """The chamber, opened again when the constitution has changed: an app can keep its server for weeks."""
        nonlocal chamber, rules
        with opening:
            found = load_constitution(options.constitution)
            if found != rules:
                chamber, rules = open_chamber(options), found
            return chamber

    build_server(senate, options.wait).run(transport="stdio")


if __name__ == "__main__":
    main()
