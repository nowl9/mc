# Model Senate

A senate of AI models from competing labs answers a hard question. The models answer it independently, vote on each
other's anonymous answers, and return one ruling with the strongest dissent. Use it from the command line, or from any
LLM app that speaks MCP.

It needs Python 3.12 or newer on Linux, macOS or WSL. Run the commands below in the folder that contains
`model_senate/`.

## Try it

This needs no key and no login, and costs nothing: every model is scripted, but everything between them is the real
procedure.

```bash
python -m model_senate.cli --dry-run ask "Should we rebuild it or repair it?" --scenario challenge
python -m model_senate.cli --dry-run status
```

`--scenario` can also be `consensus` or `congestion`. Dry runs keep a ledger of their own.

## Set it up

```bash
pip install -r model_senate/requirements.txt
```

| Who | Role | What it needs | What it costs |
| --- | --- | --- | --- |
| OpenRouter's free models | Senators | `OPENROUTER_API_KEY` from <https://openrouter.ai/settings/keys> | Nothing |
| ChatGPT | Speaker in Q4 and Q1 | `npm install -g @openai/codex`, then `codex login` with your ChatGPT account | Your plan's quota, then any credits already on your account |
| Claude | Speaker in Q2 | `ANTHROPIC_API_KEY` from <https://platform.claude.com/settings/keys> | Billed to that key |
| Gemini | Speaker in Q3 | The [Antigravity CLI](https://antigravity.google/docs/cli/install), then `agy login` with your Google account | Your plan's quota |

Only the OpenRouter key is required. If a leader is not set up, the next one takes the Speaker's chair, and the Supreme
Court sits without it. `python -m model_senate.cli status` shows what is ready.

OpenRouter's free models share 1,000 requests a day if your account has ever bought about $10 of credits, and 50
otherwise. A session takes about 15. Some of these models only answer if <https://openrouter.ai/settings/privacy>
allows their hosts to store and train on prompts.

## Use it on the command line

```bash
python -m model_senate.cli ask "Which of these two designs should we build?" --context-file designs.md
python -m model_senate.cli veto 12 "It ignores the budget"
python -m model_senate.cli status      # merit, open bills, latest sessions, what is ready
python -m model_senate.cli roster      # who is seated, who is on the bench, and who may not sit
python -m model_senate.cli midterms    # replace the two senators with the least merit now
```

`--json` prints any result as JSON. A session takes a few minutes, because calls to OpenRouter start 3.5 seconds apart.

## Use it from an LLM app

The server is `python -m model_senate.mcp_server`. It offers `consult_senate`, `senate_status`, `veto_bill` and
`run_midterms`. Replace the paths below with your own; `which python` prints the second one.

**Claude Code.** Give the Anthropic key to this server only. If you export it in your shell, Claude Code itself uses it
instead of your subscription.

```bash
claude mcp add --scope user --transport stdio senate \
  --env PYTHONPATH=/path/to/mc --env OPENROUTER_API_KEY=... --env ANTHROPIC_API_KEY=... \
  -- /path/to/python -m model_senate.mcp_server
```

**Codex**, in `~/.codex/config.toml`:

```toml
[mcp_servers.senate]
command = "/path/to/python"
args = ["-m", "model_senate.mcp_server"]
cwd = "/path/to/mc"
env_vars = ["OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"]  # passed on from your shell
```

**Claude Desktop**, in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "senate": {
      "command": "/path/to/python",
      "args": ["-m", "model_senate.mcp_server"],
      "env": {
        "PYTHONPATH": "/path/to/mc",
        "PATH": "/folders/that/contain/codex/and/agy:/usr/bin:/bin",
        "OPENROUTER_API_KEY": "...",
        "ANTHROPIC_API_KEY": "..."
      }
    }
  }
}
```

Many apps cut a tool call off after one to five minutes, so `consult_senate` answers "in session" after 50 seconds, and
`senate_status` then waits for the ruling and returns it. To wait longer in one call, start the server with
`--wait SECONDS` and raise the app's own limit too (in Codex, `tool_timeout_sec`).

## What happens to a question

1. **Docket.** The Speaker rewords the question neutrally and sets two or three criteria.
2. **Blind proposals.** Every senator answers on its own. An answer is a bill.
3. **Roll call.** The bills lose their authors' names and get random labels. Each senator ranks its best three, and may
   challenge a bill that contains a specific error. Nobody can vote for their own bill: such a ballot goes back once and
   is then dropped.
4. **Decision.** A bill passes with 60% of the first choices, or 60% of the ranked-choice points, if at least 60% of the
   seats took part and nobody raised a challenge. Otherwise the Supreme Court chooses between the top two: the three
   senators with the most merit, and the leaders who are not Speaker. A senator whose own bill is before the Court is
   recused, and the next in merit sits instead.
5. **Ruling.** The Speaker writes up the majority ruling and the minority dissent.

If a senator does not answer, the bench stands in for it during that session.

**You are the Executive.** A ruling is signed after 24 hours, or when the next question is asked. Until then you can
veto it, which settles the merit of everyone involved:

| Event | Merit |
| --- | --- |
| A senator's bill is signed | +1 |
| Its bill is vetoed | -2 |
| It ranked a vetoed bill first | -2 |
| It challenged a vetoed bill, or left it off its ballot | +2 |

With the first question of a quarter, the two senators with the least merit lose their seats to the bench.

## Change the rules

Put a `constitution.json` in `~/.config/model_senate/`, or name one with `--constitution`. It only needs the rules that
you want to change. [`config.py`](config.py) lists them all; a misspelt one is an error.

```json
{
  "speaker_rotation": {"Q1": "claude"},
  "allow_micro_budget_seats": true,
  "max_cost_per_1m_tokens": 0.10,
  "quorum": 0.6,
  "pocket_sign_hours": 72,
  "pocket_sign_on_next_query": false
}
```

`allow_micro_budget_seats` seats `tencent/hy4-flash` (about $0.09 per million tokens) from your OpenRouter credits. It
is off by default, and then no request can go to a paid model. `amazon/ergo-1.0` is on the list too, but costs $2.00 and
so stays above the cap.

## Where the specification left room

- **A YEA on a vetoed bill costs 2 points**, as the text says. The score formula has no term for it, so it got one.
- **NAY** means that a senator could have ranked the bill and left it off its ballot. A second or third choice is
  neither YEA nor NAY.
- **A challenge is only rewarded if it was aimed at the bill that is vetoed**, and it needs a reason. One without a
  reason is ignored, and the vote still counts.
- **Recusal covers the authors of both bills under review** as well as the author of the challenged bill.
- **A tie in the Court** leaves the bill that led on the floor.
- **A family never gets two seats**, so a senator can survive the midterms if no bench model may legally replace it.
- **The cost cap applies to the average** of a model's input and output price.
- **Quarters are in UTC**, and the first midterms come in the quarter after the senate first sat.

## What leaves your machine

- Your question and context go to the Speaker, and the framed question and the context go to every senator, whose hosts
  may store them and train on them. Leave out secrets and personal data.
- Questions, bills, ballots and rulings are kept in `~/.local/share/model_senate/senate.db`, which only you can read.
  Delete the file to start over, or move it with `--db` or `MODEL_SENATE_DB`. `agy` also keeps its own copy of each
  prompt under `~/.gemini/antigravity-cli`.
- ChatGPT and Gemini run through coding agents. They start in an empty folder, with their tools switched off and
  without your API keys.
- Google and OpenAI allow their command-line tools to run without a person at the keyboard, but have rules on how. Read
  their terms before you use the senate for more than your own questions.

## Tests

```bash
pip install pytest
pytest tests/test_senate.py
```

They need no key and no network.
