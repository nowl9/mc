# Notes for whoever goes on with this package

For people, and for AI assistants that start without knowing what was decided before. The README says what the senate
does and why. Here is what else one has to know. Keep it up to date with every change, and put nothing private in it.

## What the owner has decided

- The package stands alone: it imports nothing from `council/`, and nothing outside `model_senate/` and
  `tests/test_senate.py` is changed for it.
- It costs nothing by default. No rule, button or fallback may spend money that the user has not allowed, and
  Vercel's credit has a hard limit.
- The hierarchy: free models of other labs are the senators. ChatGPT, Claude and Gemini are the Speaker, quarter by
  quarter, and justices otherwise. They get no seat on the floor and no vote there, whatever way they are reached.
- The page is simple and pleasing to look at, always dark, tells the models apart at a glance, and shows every ruling
  that still waits for a veto. Moving on to Google Colab takes as few steps as possible.
- A model may recuse itself from a question, without a disadvantage. If most do, there is no ruling.
- Only the human vetoes.

Agreed on 2026-12-29, after a comparison with some 40 similar projects. These change the original specification:

1. Answers with the same conclusion count together, instead of taking votes from each other.
2. With six ballots or fewer, only first choices count. There, points for second and third choices let chance decide.
3. A strong model also answers alone, blind and without a vote. If its conclusion differs from the winner's, the Supreme
   Court decides between the two, unless it has already sat for another reason. Its author does not sit, a tie leaves
   the senate's answer, and nobody's merit moves.
4. A ruling can still be recalled after its veto window: "It turned out wrong".

Left out on purpose: debates over several rounds, invented personalities, a chairman who can overrule the vote, a web
search for every model, and confidence in percent.

## Where things are

| File | What it does |
| --- | --- |
| `config.py` | Every rule with its default |
| `chamber.py` | One session from question to ruling, and the senate as its users see it (`Chamber`) |
| `prompts.py`, `replies.py` | What the models are told, and how their replies are read |
| `ledger.py` | The record in SQLite. Merit is a view over it, so it never drifts from the facts |
| `whip.py`, `scout.py` | Who gets a seat, the bench, the midterms, the rankings, and the pace of the calls |
| `providers.py`, `hosts.py` | The leaders' commands and OpenRouter; NVIDIA and Vercel with its spending cap |
| `page.py`, `page.html`, `colab.py` | The page, on the user's computer and in a notebook |
| `cli.py`, `mcp_server.py` | The command line, and the server for LLM apps |
| `threads.py` | Work side by side that holds up nobody, not even Ctrl-C |
| `dryrun.py` | Scripted models that go through the whole procedure, without a key |

## How to check a change

```bash
python3 -B -m pytest -q -p no:cacheprovider tests/test_senate.py
uv tool run ruff check --line-length 120 --target-version py312 --select F,E9,B,PLE,E501 model_senate/*.py tests
python3 -B -m model_senate.page --dry-run   # and look at the page, also at 390 pixels
python3 -B -m model_senate.cli --dry-run ask "Should we rebuild it or repair it?" --scenario challenge
```

The suite also runs with Python 3.12 and 3.14, and with `mcp` 1.x and 2.x. It must not depend on the date: run it once
under a faked clock in another quarter, with an offset such as `FAKETIME=+137d`, so that all processes share one clock.
`libfaketime` can crash Python in the middle, because it reads the environment while a test changes it. So see that all
tests have run. After a change to a rule, break the rule on a copy and see that a test fails.

## What is easy to break

- **What the user was promised about their text.** The reason of a veto stays in the ledger unless they ask again with
  it. A question that they have stopped is forgotten at once, also in the file and in the copy in Google Drive.
- **Whatever a model wrote is data.** It gets into prompts only between fences with a random key, and into the page
  only as text.
- **The reader never sees a label such as `Bill_4`,** because the ledger numbers its bills, too.
- **A call of the page returns at once.** In Colab, one that waits blocks the notebook. What takes time runs in a
  thread.
- **Every call of a model belongs to an errand** (`ERRAND` in `whip.py`), so that Stop reaches it. A thread that
  makes such calls is begun with `in_thread`. Whatever is recorded at the end comes after `settle`.
- **The leaders are coding agents.** Every tool that a call does not need is switched off, and they get no key.
- **Scripted models hide mistakes.** Whatever asks a leader what it can do is also tested with the real classes and
  stand-ins for their commands, and what models write is tested with real replies.
- **The ledger has a version.** Whoever adds to it converts older files when they are opened, in one transaction. Add
  tables, not columns: an app can keep its MCP server for weeks, and that older program must be able to go on writing
  into the ledger that a newer one has converted.
- **"First choices only" needs the count of equal answers.** Alone, it would double the Court's sittings in a small
  senate.
- **Small models misread a lot.** `replies.py` is lenient where a slip does no harm and strict where it would cost
  somebody a vote. Its rules were measured on 24,000 real replies: test a change on real text, not only on examples.
