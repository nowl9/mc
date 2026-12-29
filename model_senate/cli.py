"""The senate on the command line.

    python3 -m model_senate.cli ask "Which of these two designs should we build?" --context-file designs.md
    python3 -m model_senate.cli veto 12 "It ignores the budget"
    python3 -m model_senate.cli recall 12 "It turned out wrong: the budget was cut"
    python3 -m model_senate.cli followup 12 "Does that also hold for a smaller team?"
    python3 -m model_senate.cli status | roster | midterms

Add ``--dry-run`` to any of them to see the procedure with scripted models.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import select
import shlex
import sys
import textwrap
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from .chamber import RECUSED_FROM, Chamber
from .config import SenateError, load_constitution, resolve_db_path
from .dryrun import NOTICE, SCENARIOS, open_dry_run
from .hosts import CLASSES, Floor
from .ledger import Ledger, stamp
from .providers import ChatGPT, Claude, Gemini, call_off, die_with_children, fetch
from .scout import CREDITS, TITLES
from .whip import CREDIT, ERRAND, Errand, Roster


def shared_options(**defaults: Any) -> argparse.ArgumentParser:
    """The options that every command takes, before or after its name. Only the main parser sets their defaults, or a
    command's default would undo what was given before its name."""
    parser = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true", help="use scripted models and a ledger of their own")
    parser.add_argument("--scenario", choices=SCENARIOS, help="what happens in a dry run (default: "
                        "consensus, and on the page the first four in turn)")
    parser.add_argument("--db", metavar="FILE", help="the ledger (default: ~/.local/share/model_senate/senate.db)")
    parser.add_argument("--constitution", metavar="FILE",
                        help="the rules (default: ~/.config/model_senate/constitution.json, if it exists)")
    parser.set_defaults(**defaults)
    return parser


DEFAULTS = {"dry_run": False, "scenario": None, "db": None, "constitution": None}


def open_chamber(options: argparse.Namespace, *, pace: float = 0.0) -> Chamber:
    """The senate that these options describe. ``pace`` is for a dry run that people want to watch."""
    if options.scenario and not options.dry_run:
        raise SenateError("--scenario needs --dry-run: a live session has no script")
    config = load_constitution(options.constitution)
    path = resolve_db_path(config, options.db)
    if options.dry_run:
        return open_dry_run(config, path if options.db else path.with_name("dry-run.db"),
                            options.scenario or "consensus", pace=pace)
    ledger = Ledger(path)
    leaders = {"chatgpt": ChatGPT(config), "claude": Claude(config, os.environ.get("ANTHROPIC_API_KEY", "")),
               "gemini": Gemini(config)}
    return Chamber(config, ledger, Floor(config, ledger, os.environ), leaders, get=fetch)


# -------------------------------------------------------------------- text for people


def moment(text: str) -> str:
    return f"{datetime.fromisoformat(text):%Y-%m-%d %H:%M} UTC"


def table(rows: Sequence[Sequence[Any]], *, right: Sequence[int] = ()) -> str:
    widths = [max(len(str(cell)) for cell in column) for column in zip(*rows, strict=True)]
    return "\n".join("  " + "  ".join(
        str(cell).rjust(width) if place in right else str(cell).ljust(width)
        for place, (cell, width) in enumerate(zip(row, widths, strict=True))).rstrip() for row in rows)


def bullets(items: Sequence[str]) -> str:
    return "\n".join(f"  {item}" for item in items) or "  none"


def ask_text(result: Mapping[str, Any], command: Sequence[str]) -> str:
    parts = []
    if result["ruling"]:
        parts += [*([f"IN SHORT\n\n{result['gist']}\n\n{result['decision']}"] if result["gist"] else []),
                  f"MAJORITY RULING\n\n{result['ruling']}", f"MINORITY DISSENT\n\n{result['dissent']}"]
    alone = result["asked_alone"]
    if alone and (not result["ruling"] or alone["agrees"] is False and result["author"] != alone["leader"]):
        parts.append(f"WHAT {alone['leader'].upper()} SAYS, ASKED ALONE\n\n{alone['answer']}\n\n"
                     f"This is one model's own view ({alone['model']}). "
                     + ("The Supreme Court did not choose it." if alone["judged"] else "Nobody has voted on it."))
    if framed := result["framed_by"]:
        too = " The senators saw your own words, too, because a leader recused itself." if (
            result["docket"]["own_words"]) else ""
        parts.append(f"THE QUESTION AS THE SENATE GOT IT\n\n{result['docket']['question']}\n\n"
                     f"Worded by {framed['leader']} ({framed['model']}).{too} The answers were judged on\n"
                     f"{bullets(result['docket']['criteria'])}"
                     + (f"\n\nYou were asked: {result['docket']['ask_first']}\nYour answer: {result['docket']['reply']}"
                        if result["docket"]["reply"] else ""))
    parts.append("HOW IT WAS DECIDED" + ("" if result["ruling"] and result["gist"] else f"\n\n{result['decision']}"))
    if result["floor_vote"]:
        votes = [(bill["author"], bill["votes"], bill["first_choices"], bill["points"])
                 for bill in result["floor_vote"]]
        parts.append(table([("Floor vote", "votes", "1st choices", "points"), *votes], right=(1, 2, 3)))
    if result["court"]:
        court = result["court"]
        models = {justice: f" ({model})" if model != justice else "" for justice, model in court["models"].items()}
        parts.append(table([("Justice", "voted for the bill of"),
                            *((justice + models[justice], author) for justice, author in court["votes"].items()),
                            *((model_id, "(recused)") for model_id in court["recused"])]))
    if result["written_by"]:
        too = f" {alone['leader']} ({alone['model']}) answered alone." if alone and alone["agrees"] is not False else ""
        parts.append(f"The Speaker who wrote this up is {result['speaker']} ({result['written_by']}).{too}")
    if result["recusals"]:
        parts.append("Who recused itself\n" + bullets([
            f"{recusal['who']}, from {RECUSED_FROM[recusal['stage']]}: {recusal['why']}"
            for recusal in result["recusals"]]))
    if result["midterms"]:
        parts.append(midterms_text(result["midterms"]))
    if result["bill_id"]:
        sooner = ", or by the ruling on your next question," if result["next_question_signs_it"] else ""
        model = f" ({alone['model']})" if alone and alone["leader"] == result["author"] else ""
        parts.append(f"This is bill {result['bill_id']}, by {result['author']}{model}. It is signed on "
                     f"{moment(result['veto_until'])}{sooner} unless you veto it:\n"
                     f"  {shlex.join([*command, 'veto', str(result['bill_id']), 'your reason'])}")
    warnings = [warning for warning in result["warnings"] if warning != result["decision"]]
    if warnings:
        parts.append(f"Warnings\n{bullets(warnings)}")
    return "\n\n".join(parts)


def times(number: int) -> str:
    return {0: "never", 1: "once", 2: "twice"}.get(number, f"{number} times")


def compared_text(numbers: Mapping[str, int], least: int = 5) -> str:
    """How the senate stands against one strong model. Empty for fewer than ``least`` questions, which prove nothing."""
    many, same = numbers["questions"], numbers["same"]
    if many < least:
        return ""
    told = [f"One strong model, asked alone, came to the same conclusion as the senate in {same} of {many} questions."]
    if many > same:
        judged, chosen, senates, its = (numbers[name] for name in (
            "court_judged", "court_chose_it", "preferred_the_senate", "preferred_it"))
        if judged:  # it does not see the single answer when it sits for another reason
            told.append(f"Where they differed, the Supreme Court had to choose between the two {times(judged)}, and "
                        + (f"chose the single answer {times(chosen)}." if chosen else "never chose the single answer."))
        if senates and its:
            told.append(f"You found the senate's answer better {times(senates)}, and the single one {times(its)}.")
        elif senates + its:
            told.append(f"You found the {'senate' if senates else 'single model'}'s answer better "
                        f"{times(senates + its)}, and never the other one.")
    return " ".join(told + ["That is still too little to judge by."] * (many < 20))


def veto_text(result: Mapping[str, Any]) -> str:
    changes = [(change["senator"], f"{change['before']} -> {change['after']}", " and ".join(change["reasons"]))
               for change in result["changes"]]
    return (f"Bill {result['bill_id']} is {'recalled' if result['recalled'] else 'vetoed'}: {result['reason']}\n\n"
            + table([("Senator", "merit", "why"), *changes])
            + (f"\n\nTHE NEXT BEST ANSWER, BY {other['author']}\n\n{other['answer']}" if (other := result["next_best"])
               else ""))


def midterms_text(held: Mapping[str, Any] | None) -> str:
    if held is None:
        return "This quarter's midterms were already held."
    told = "".join(f"\n{warning}" for warning in held.get("warnings", ()))
    if not held["swaps"]:
        return (f"Midterms of {held['quarter']}: every senator keeps its seat. A senator only loses it to a model from "
                "a lab without a seat or to a better one from its own lab (with a merit below zero, to any of its "
                "lab), and not while a newcomer has less merit.") + told
    reasons = {"merit": "least merit", "succession": "its lab has a better one"}
    rows = [("lost its seat", "merit", "why", "gained it", "its rankings"),
            *((swap["unseated"], swap["score"], reasons[swap["why"]], swap["seated"], swap["standing"])
              for swap in held["swaps"])]
    known = any(swap["standing"] for swap in held["swaps"])
    return f"Midterms of {held['quarter']}\n" + table([row if known else row[:-1] for row in rows], right=(1,)) + told


def roster_json(roster: Roster) -> dict[str, Any]:
    def listing(status: str) -> list[dict[str, Any]]:
        cards = [roster.cards[seat.model_id] for seat in roster.by_status(status)]
        return [{"model_id": card.model_id, "name": card.name, "family": card.org, "host": CLASSES[card.host].title,
                 "usd_per_1m_tokens": card.price, "on_credit": card.cost == CREDIT, "overloaded": card.overloaded,
                 "rankings": str(card.standing)}
                for card in cards]

    return {"catalogue_of": stamp(roster.fetched_at), "seated": listing("active"), "bench": listing("bench"),
            "sitting_out": listing("unseated"),
            "excluded": [{"model_id": model_id, "why": why} for model_id, why in roster.excluded],
            "rankings": {TITLES[source]: {"read_at": stamp(read_at), "knows": sum(
                source in {place[0] for place in card.standing.places} for card in roster.cards.values())}
                for source, read_at in roster.rankings.items()},
            "candidates": len(roster.cards), "warnings": list(roster.warnings)}


def roster_text(result: Mapping[str, Any]) -> str:
    def rows(seats: Sequence[Mapping[str, Any]]) -> str:
        return table([(seat["model_id"], price(seat), seat["rankings"]) for seat in seats]) if seats else "  none"

    parts = [f"Seated, one model for each family\n{rows(result['seated'])}",
             f"On the bench, in the order in which they are called\n{rows(result['bench'])}"]
    if result["sitting_out"]:
        parts.append(f"Unseated at the last midterms, out until the next\n{rows(result['sitting_out'])}")
    if result["excluded"]:
        parts.append("Candidates that may not sit\n" + table(
            [(model["model_id"], model["why"]) for model in result["excluded"]]))
    parts.append(f"From the model lists of {moment(result['catalogue_of'])}")
    if result["rankings"]:
        parts.append(f"The rankings that decide who comes first, and how many of these {result['candidates']} models "
                     "they know\n" + table([(name, moment(ranking["read_at"]), ranking["knows"], CREDITS[name])
                                            for name, ranking in result["rankings"].items()], right=(2,)))
    return "\n\n".join([*parts, *result["warnings"]])


def price(seat: Mapping[str, Any]) -> str:
    if not seat["usd_per_1m_tokens"]:
        return f"free at {seat['host']}" + (", which is overloaded" if seat["overloaded"] else "")
    return f"${seat['usd_per_1m_tokens']:.3f} per 1M tokens" + (f" of {seat['host']}'s credit" if seat["on_credit"]
                                                                else "")


def status_text(result: Mapping[str, Any]) -> str:
    parts = [f"{result['quarter']}. The Speaker is {result['speaker']}. The next quarter starts on "
             f"{moment(result['next_quarter'])}.",
             table([*result["leaders"].items(), *result["hosts"].items()])]
    if result["senators"]:
        parts.append(table(
            [("Senator", "merit", "signed", "vindicated", "vetoed", "YEA on vetoed", "ballots"),
             *((s["senator"], s["score"], s["surviving_authored"], s["vindicated_dissents"], s["vetoed_authored"],
                s["vetoed_yeas"], s["ballots_cast"]) for s in result["senators"])], right=range(1, 7)))
        parts.append(f"Bench\n{bullets(result['bench'])}")
    else:
        parts.append("No senate has been seated yet. The first question or the roster command does that.")
    if result["unfinished_sessions"]:
        parts.append("Sessions without a ruling\n" + table(
            [(moment(session["convened_at"]), session["state"], shorten(session["question"]))
             for session in result["unfinished_sessions"]]))
    if result["pending_bills"]:
        parts.append("Bills that you can still veto\n" + table(
            [(bill["bill_id"], bill["author"], f"until {moment(bill['veto_until'])}"
              + (" or the ruling on the next question" if bill["next_question_signs_it"] else ""),
              shorten(bill["question"]))
             for bill in result["pending_bills"]]))
    sessions = [session for session in (result["last_session"], *result["earlier_sessions"]) if session]
    if sessions:
        parts.append("Latest sessions\n" + table(
            [(moment(session["convened_at"]), session["decided_by"], f"bill {session['bill_id']}, {session['status']}"
              if session["bill_id"] else "no bill", shorten(session["question"])) for session in sessions]))
    if compared := compared_text(result["compared"]):
        parts.append("\n".join(textwrap.wrap(compared, 100)))
    if result["last_midterms"]:
        parts.append(midterms_text(result["last_midterms"]))
    if result["midterms_due"]:
        parts.append("This quarter's midterms are due. The next question holds them, or the midterms command.")
    return "\n\n".join([*parts, f"Ledger: {result['ledger']}"])


def shorten(text: str, limit: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


# -------------------------------------------------------------------- the commands


LINE = 1_023 if sys.platform == "darwin" else 4_095  # the bytes that a terminal takes of one line


def was_cut(text: bytes) -> bool:
    """Whether the terminal has dropped the end of a line. On Linux, it shows all of it all the same."""
    return max(map(len, text.splitlines()), default=0) >= LINE


def read_context(options: argparse.Namespace) -> str:
    if not options.context_file:
        return options.context
    try:
        text = sys.stdin.read() if options.context_file == "-" else Path(options.context_file).read_text("utf-8")
    except (AttributeError, OSError, UnicodeDecodeError) as exc:  # the first if there is no stdin at all
        raise SenateError(f"cannot read the context: {exc}") from exc
    if options.context_file == "-" and sys.stdin.isatty() and was_cut(text.encode("utf-8", "replace")):
        raise SenateError("your terminal has cut off the end of a long line. Put the facts into a file, and name it")
    return "\n\n".join(filter(None, (options.context, text)))


def tell(message: str) -> None:
    """Print to stderr. When nobody reads it any more, as after ``2>&1 | head``, the command goes on without: a session
    must not be lost along with its audience."""
    try:
        print(message, file=sys.stderr, flush=True)
    except OSError:
        sys.stderr = open(os.devnull, "w")


TERMINAL = "/dev/tty"  # and not stdin, which can hold the facts


def somebody_is_there(options: argparse.Namespace) -> bool:
    """Whether this program can ask the user something. A script that must not be asked gives it no terminal as its
    stdin. A shell has the terminal if the program runs in the background, with "&", and suspends it when it reads from
    there."""
    try:
        with open(TERMINAL) as terminal:
            return ((options.context_file == "-" or sys.stdin.isatty()) and sys.stderr.isatty()
                    and os.tcgetpgrp(terminal.fileno()) == os.getpgrp())
    except (AttributeError, OSError, ValueError):  # there is no terminal
        return False


def ask_on_terminal(question: str) -> str:
    """The user's reply. It is empty after Enter alone or Ctrl-D. A text that is pasted has several lines, and they are
    there at once. None may stay behind, or the shell would run them as commands when the session is over. And what was
    typed before the question is no answer to it."""
    import termios  # Windows has none, and no terminal of this kind
    with open(TERMINAL, "rb", buffering=0) as terminal:  # or a paste could wait in the buffer, where nobody looks
        usual = termios.tcgetattr(terminal)

        def more() -> bool:
            """Whether there is another line, or its beginning: most texts that are copied end without a line break."""
            if select.select([terminal], [], [], 0.3)[0]:
                return True
            try:  # without this mode, a line counts from its first letter on
                termios.tcsetattr(terminal, termios.TCSANOW, [*usual[:3], usual[3] & ~termios.ICANON, *usual[4:]])
                return bool(select.select([terminal], [], [], 0)[0])
            finally:
                termios.tcsetattr(terminal, termios.TCSANOW, usual)

        termios.tcflush(terminal, termios.TCIFLUSH)
        tell(f"\n{question}\nYour answer, or Enter to go on without:")
        reply = b""
        while part := os.read(terminal.fileno(), 65536):  # one line or, without the usual mode, all that is there
            reply += part
            if part[-1:] in b"\r\n" and not more():
                break
        if was_cut(reply):
            tell("Your terminal has cut off the end of a long line. To give all of it, press Ctrl-C, put it into a "
                 "file, and ask again with --context-file. Or press Enter to go on like this:")
            os.read(terminal.fileno(), 65536)
    return reply.decode(errors="replace")  # the cut can be within a letter


def execute(options: argparse.Namespace) -> tuple[dict[str, Any], str, int]:
    """Run one command. Returns its result as JSON and as text, and the exit code."""
    chamber = open_chamber(options)
    if options.command == "ask":
        started = chamber.clock()

        def report(message: str) -> None:
            seconds = int(chamber.clock() - started)
            tell(f"[{seconds // 60}:{seconds % 60:02}] {message}")

        result = chamber.consult(options.question, read_context(options), report,
                                 ask_user=ask_on_terminal if somebody_is_there(options) else None).summary()
        command = [Path(sys.executable).name, "-m", "model_senate.cli", *(["--dry-run"] if options.dry_run else []),
                   *(["--db", options.db] if options.db else []),
                   *(["--constitution", options.constitution] if options.constitution else [])]
        return result, ask_text(result, command), 0 if result["ruling"] else 1
    if options.command in ("veto", "recall"):
        result = chamber.rejected(chamber.veto(options.bill_id, options.reason, late=options.command == "recall"))
        return result, veto_text(result), 0
    if options.command == "followup":
        result = asdict(chamber.follow_up(options.bill_id, options.question, lambda message: tell(f"{message} ..."),
                                          warn=tell))
        return result, (f"{result['answer']}\n\nThis is {result['leader']}'s own view ({result['model']}). Nobody has "
                        "voted on it."), 0
    if options.command == "status":
        result = chamber.status(ask=True, past=options.past)
        return result, status_text(result), 0
    if options.command == "roster":
        result = roster_json(chamber.roster(refresh=options.refresh))
        return result, roster_text(result), 0
    held = chamber.midterms(again=options.force)
    result = asdict(held) if held else None
    note = midterms_text(result)
    if held is None or held.warnings:
        note += " Add --force to hold them again." if held is None else \
            "\nTo hold them once more when all of it can be read, add --force."
    return {"midterms": result, "note": note}, note, 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m model_senate.cli",
                                     description="Put a question to a senate of AI models from competing labs.",
                                     parents=[shared_options(json=False, **DEFAULTS)])
    output = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    output.add_argument("--json", action="store_true", help="print the result as JSON")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, help: str) -> argparse.ArgumentParser:
        return commands.add_parser(name, help=help, description=help, parents=[shared_options(), output])

    ask = command("ask", "put a question to the senate and wait for the ruling")
    ask.add_argument("question", metavar="QUESTION")
    ask.add_argument("--context", default="", metavar="TEXT", help="facts that the senators need")
    ask.add_argument("--context-file", default="", metavar="FILE", help="the same, from a file, or - for stdin")
    for name, help in (("veto", "veto a bill that is not signed yet"),
                       ("recall", "take back a ruling that has turned out wrong, also after it was signed")):
        veto = command(name, help)
        veto.add_argument("bill_id", type=int, metavar="BILL")
        veto.add_argument("reason", metavar="REASON")
    followup = command("followup", "ask one leader about a ruling. It answers from the record, without a vote")
    followup.add_argument("bill_id", type=int, metavar="BILL")
    followup.add_argument("question", metavar="QUESTION")
    status = command("status", "show the merit of the senators, open bills, latest sessions, and what is ready to use")
    status.add_argument("--past", type=int, default=5, metavar="N", help="how many sessions to list (default: 5)")
    roster = command("roster", "show who is seated, who is on the bench, and who may not sit")
    roster.add_argument("--refresh", action="store_true",
                        help="fetch the model lists and the rankings even if the copies are fresh")
    midterms = command("midterms", "replace the senators with the least merit by the bench")
    midterms.add_argument("--force", action="store_true", help="hold them again in a quarter that has had them")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if sys.stderr is None:  # it was closed, and print would send the progress to stdout instead
        sys.stderr = open(os.devnull, "w")
    options = build_parser().parse_args(argv)
    if options.dry_run:
        tell(NOTICE)
    errand = Errand()
    token = ERRAND.set(errand)
    try:
        result, text, code = execute(options)
    except SenateError as exc:
        tell(f"error: {exc}")
        return 1
    except KeyboardInterrupt:
        call_off(errand)  # the calls that wait for their turn are not made, and give it back to the next question
        tell("interrupted" if errand.called_off else "interrupted, but a ruling can be on record already: see status")
        with contextlib.suppress(KeyboardInterrupt):  # many press it twice
            time.sleep(0.5)
        return 130
    finally:
        ERRAND.reset(token)
    if hasattr(sys.stdout, "reconfigure"):  # a ruling must not be lost to a terminal that cannot show a dash
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        print(json.dumps(result, indent=2) if options.json else text, flush=True)
    except BrokenPipeError:  # as after "| head"
        sys.stdout = open(os.devnull, "w")
    return code


if __name__ == "__main__":
    die_with_children()
    sys.exit(main())
