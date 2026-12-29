# Model Senate

A senate of AI models from competing labs answers a hard question. The models answer it independently, vote on each
other's anonymous answers, and return one ruling with the strongest dissent. You can veto it. Use it as a page in your
browser, in Google Colab, on the command line, or from any LLM app that speaks MCP.

![The page after a demo session: your desk with an open decision, the ruling with its decision in one sentence, the
senate in a half circle, the Speaker in front of it, and the Supreme Court](page.png)

## Open it in Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nowl9/mc/blob/main/model_senate/senate.ipynb)

1. Press the play button. Google points out that the notebook is not one of its own: choose **Run anyway**.
2. The first time, get a free key from OpenRouter and paste it into the page that opens. **Watch a demo** works without
   a key.
3. Ask your question.

Nothing has to be installed, and Gemini takes part at once. ChatGPT joins when you press **Connect ChatGPT** and enter a
code. For Claude, [install Claude Code](https://code.claude.com/docs/en/setup) on your own computer, run
`claude setup-token` there once, and save the token in Colab's Secrets as `CLAUDE_CODE_OAUTH_TOKEN`.

Colab forgets everything when a session ends. To go on where you stopped:

- Tick `remember_in_google_drive`, press **Copy to Drive** at the top, and open that copy from then on. The senate keeps
  its rulings and merit points in the folder `model_senate` in your Drive. A `constitution.json` in that folder
  [changes the rules](#change-the-rules) when you next press the play button, or **Look again** under **Set up**.
- Save your keys in Colab's Secrets (the key icon on the left) under the names that the page shows, and allow the copy
  to read them.

Google still asks for your Drive in every new session, and ChatGPT for a new code.

**To move a senate from your computer to Colab,** open **Move to Google Colab** at the bottom of its page. Three steps
take its rulings and merit points along. If you have changed the rules, your `constitution.json` has to come along, too.

## Open it on your own computer

It needs Git and Python 3.12 or newer on Linux, macOS or WSL. On Windows without WSL, use Google Colab. If a Mac wants
to install its developer tools for `git`, let it, and then repeat the command. On Ubuntu, `sudo apt install git curl`
brings Git, and `curl` for the leaders' installers. From 24.04 on, its Python is new enough. `python3 --version` tells
which one you have. A Mac's own is older, so get one from <https://www.python.org/downloads/>, and finish its installer
with a double click on `Install
Certificates.command`. Without that, no host can be reached.

```bash
git clone https://github.com/nowl9/mc && cd mc
python3 -m model_senate.page
```

This opens the page in your browser. For a demo with scripted models, without a key and at no cost, add `--dry-run`. Run
every command below in the folder `mc`, too.

The page needs no further packages. It shows what is still missing and how to get it, and only this computer can reach
it. **Your desk** lists every ruling that you can still veto, also those that you asked for on the command line or from
an LLM app.

For the MCP server, and for Claude with an API key, install two packages. Do so in a virtual environment, because the
Python that comes with the system often accepts none. On Ubuntu, `sudo apt install python3-venv` comes first.

```bash
python3 -m venv ~/senate-venv
. ~/senate-venv/bin/activate
pip install -r model_senate/requirements.txt
```

The second line is needed again in every new terminal.

## What it needs

The senators come from three hosts. **One key is enough:** OpenRouter alone has free models from about six labs. Each
further key brings more and better ones, for up to twelve seats.

| Host | Key | What it costs |
| --- | --- | --- |
| OpenRouter's free models | `OPENROUTER_API_KEY` from <https://openrouter.ai/settings/keys> | Nothing |
| NVIDIA's free endpoints | `NVIDIA_API_KEY` from <https://build.nvidia.com/settings/api-keys> | Nothing, for tests only |
| Vercel's AI Gateway | `AI_GATEWAY_API_KEY` from <https://vercel.com/dashboard/ai-gateway/api-keys> | The free credit of $5 a month, and at most $5 in 31 days |

You can enter a key on the page, which then uses it until the program ends. To have it everywhere, add a line such as
`export OPENROUTER_API_KEY=...` to `~/.bashrc` (on a Mac, `~/.zshrc`) and open a new terminal.

The leaders use your own plans. They are optional: if one is not set up, the next one takes the Speaker's chair, and the
Supreme Court sits without it. Without any leader, the ruling is the winning answer as it was written: nobody asks you
back, puts the decision into one sentence, answers alone for comparison, looks something up or answers your questions.

| Leader | Speaker in | What it needs | What it costs |
| --- | --- | --- | --- |
| ChatGPT | Q4 and Q1 | `curl -fsSL https://chatgpt.com/codex/install.sh \| sh`, then `~/.local/bin/codex login` with your ChatGPT account | Your plan's quota, then any credits already on your account |
| Claude | Q2 | `curl -fsSL https://claude.ai/install.sh \| bash`, then `~/.local/bin/claude auth login` with your Claude account. Or `ANTHROPIC_API_KEY` | Your plan's quota, then usage credits if you have switched them on. The key is billed |
| Gemini | Q3 | The [Antigravity CLI](https://antigravity.google/docs/cli/install), then `agy login` with your Google account. Nothing in Colab | Your plan's quota |

The page and `python3 -m model_senate.cli status` show what is ready.

- **OpenRouter** grants 1,000 free requests a day if your account has ever bought about $10 of credits, and 50
  otherwise. With OpenRouter alone, a session takes about 15. Some free models only answer if
  <https://openrouter.ai/settings/privacy> allows their hosts to store and train on prompts.
- **NVIDIA** offers its endpoints for testing and evaluation, may use what you send to improve its products, and forbids
  personal and confidential data. It checks your phone number, and a key expires after six months. Popular models are
  often overloaded there. The senate then prefers others, and gives up on a model that stays silent for two minutes.
- **Vercel** wants a payment card on file before it grants the credit. The senate books the most that a call can cost
  before it makes the call, and stops at $5 in any 31 days. The rule `vercel_cap_dollars` can lower that limit, and
  nothing can raise it. A call that fails stays booked until Vercel's own count shows what it did cost. The senate
  counts in its own ledger, so a new ledger starts a new count, as in a Colab session without your Drive. Vercel's own
  balance ends the free credit then. For a second lock, give the key a budget of $5 a month at Vercel.
- **Never buy credits at Vercel,** and leave auto-reload off, because that ends the free ones. Use an account that has
  never bought any. The senate stops using one that it has seen with more than $5, but a smaller rest of bought credit
  looks like the free one and is spent.
- **Claude** answers through Claude Code on your plan. If that is not set up or gives no answer, and there is a key,
  then the key is used and billed, and the ruling says so. If Claude recuses itself, the key is not tried. The rule
  `claude_route` can be `login` or `api` to allow only one of the two. In Colab, a key among your Secrets is not used.
- Every ruling names the exact models of its leaders, and says so if Gemini had to answer with the smaller model that
  comes with Colab.

## Use it on the command line

```bash
export OPENROUTER_API_KEY=...
python3 -m model_senate.cli ask "Which of these two designs should we build?" --context-file designs.md
python3 -m model_senate.cli veto 12 "It ignores the budget"
python3 -m model_senate.cli recall 9 "The part does not fit"
python3 -m model_senate.cli followup 12 "Does that also hold for a smaller team?"
python3 -m model_senate.cli status
python3 -m model_senate.cli roster
python3 -m model_senate.cli midterms
```

Instead of the first key, or next to it, you can set `NVIDIA_API_KEY` and `AI_GATEWAY_API_KEY`. `recall` takes back a
ruling that was signed already, and `status --past 50` finds its number. `status` shows merit, open bills, the latest
sessions and what is ready, `roster` who is seated, who is on the bench and who may not sit. `midterms` replaces the two
senators with the least merit now.

`--json` prints any result as JSON. A session takes a few minutes, because calls to OpenRouter start 3.5 seconds apart.
With `--dry-run` before the command, every model is scripted, and `--scenario` shows a `consensus`, a `challenge`, a
`disagreement` with the leader who was asked alone, a `recusal` or a `congestion`:

```bash
python3 -m model_senate.cli --dry-run ask "Should we rebuild it or repair it?" --scenario challenge
```

## Use it from an LLM app

The server is `python3 -m model_senate.mcp_server`. It offers `consult_senate`, `senate_status`, `veto_bill` and
`run_midterms`. Replace the paths below with your own; `which python3` prints the second one.

Name the keys that you have: `OPENROUTER_API_KEY`, `NVIDIA_API_KEY` and `AI_GATEWAY_API_KEY`.

**Claude Code.** `-P` keeps Python from loading files of the project that is open. If you want Claude to answer with an
`ANTHROPIC_API_KEY`, give it to this server only: if you export it in your shell, Claude Code itself uses it instead of
your subscription.

```bash
claude mcp add --scope user --transport stdio senate \
  --env PYTHONPATH=/path/to/mc --env OPENROUTER_API_KEY=... --env NVIDIA_API_KEY=... \
  -- /path/to/python -P -m model_senate.mcp_server
```

**Codex**, in `~/.codex/config.toml`:

```toml
[mcp_servers.senate]
command = "/path/to/python"
args = ["-m", "model_senate.mcp_server"]
cwd = "/path/to/mc"
env_vars = ["OPENROUTER_API_KEY", "NVIDIA_API_KEY", "AI_GATEWAY_API_KEY"]  # passed on from your shell
```

**Claude Desktop**, in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "senate": {
      "command": "/path/to/python",
      "args": ["-P", "-m", "model_senate.mcp_server"],
      "env": {
        "PYTHONPATH": "/path/to/mc",
        "PATH": "/folders/that/contain/codex/claude/and/agy:/usr/bin:/bin",
        "OPENROUTER_API_KEY": "...",
        "NVIDIA_API_KEY": "..."
      }
    }
  }
}
```

Many apps cut a tool call off after one to five minutes, so `consult_senate` answers "in session" after 50 seconds, and
`senate_status` then waits for the ruling and returns it. To wait longer in one call, start the server with
`--wait SECONDS` and raise the app's own limit too (in Codex, `tool_timeout_sec`). Until its ruling is signed, the same
question gets the same ruling, so asking again costs nothing. If there is no ruling because most models recused
themselves, it gets that answer until another question comes.

A session ends with its server. Some frameworks start the server anew for every call: there, use `--wait 900`, or keep
one connection open (in LangChain, with `async with client.session("senate") as session`).

## What happens to a question

1. **Docket.** The Speaker rewords the question neutrally and sets two or three criteria. The ruling comes with both, so
   that you can check them. If a leader recuses itself from this, the next one does it, and the senators see your own
   words, too. Otherwise, neutral words could hide what is wrong with a question. If the best answer depends on a fact
   that only you can know, the Speaker asks you for it first. The senate waits for you, and you can also go on without
   an answer: no free request is used before that. An app gets that question as the result, and calls again with the
   answer. The rule `ask_first` switches it off.
2. **Blind proposals.** Every senator answers on its own. An answer is a bill. The page shows them when all are in.
   Meanwhile, one leader answers alone as well: the next one after the Speaker. No senator hears of its answer before
   the vote is over, and it does not take part in the vote.
3. **Roll call.** The bills lose their authors' names and get random labels. Each senator puts the answer of every bill
   into a few words, ranks its best three, and may challenge a bill that contains a specific error. Nobody can vote for
   their own bill: such a ballot goes back once and is then dropped.
4. **Decision.** Each senator has one vote. It counts for its first choice, and for every other bill whose answer it has
   put into the same words, if most of those who vote for one of the two did so. So good answers do not take votes from
   each other. Of letters, plans and code, no two are the same, and every vote counts for one bill only. A bill passes
   with 60% of the votes, if at least 60% of the seats took part and nobody raised a challenge. If several have that
   many, the one that most senators ranked first wins. From seven votes on, a bill also passes if it alone leads with
   60% of the points that a bill can have: 3 for each first choice, 2 for a second and 1 for a third. Otherwise the
   Supreme Court chooses between the bill with the most votes and the next one that comes to another conclusion: the
   three senators with the most merit, and the leaders who are not Speaker. A senator whose own bill is before the Court
   is recused, and the next in merit sits instead.
5. **Comparison.** The Speaker compares the winner with what the leader said who was asked alone. If that is another
   choice, number or verdict, the Supreme Court decides between the two, unless it has sat already for another reason:
   then the ruling stands, and you are told what the leader says. The Court does not hear where the other answer comes
   from, and its author does not sit. So a ruling can be a leader's answer, but only if the Court chooses it, and nobody
   gains or loses merit for that.
6. **Ruling.** The Speaker puts the decision into one sentence, unless it is a letter, a plan or code, and writes up the
   majority ruling and the minority dissent, which begins with the strongest objection.

**Is the senate worth it?** Where the two answers differ, the page asks which one you find better. From the fifth
comparison on, it tells above your past rulings how often one strong model alone came to the same conclusion, how often
the Court chose its answer, and how often you did. The single answer is one more call to a leader for each question, and
comes from your plan, never from a key that is billed. If the Court has to sit because of it, up to two more calls to
leaders and three more requests to senators come on top. Those belong to the ruling: if Claude only has an
`ANTHROPIC_API_KEY`, its part in them is billed. `"answer_alone": false` switches all of this off. There is no single
answer to a letter, a plan or code, and none without a second leader. The small Gemini that comes with Colab is not
asked for one: with ChatGPT as the only other leader, nobody answers alone in Q4 and Q1.

**Stop**, or Ctrl-C on the command line, ends a session at any moment before its ruling is on record. No further call is
made, there is no ruling, nothing is signed, and the question is forgotten. Only the midterms stay, if it was the first
question of a quarter, and the next ruling tells of them. What a host has begun cannot be taken back. If the program
itself ends in the middle of a session, or Colab does while your Drive is connected, the page offers to put the question
and its facts back into the box.

If a senator does not answer, a model from the bench stands in for it during that session, provided that its family
holds no other seat. Otherwise the senator is asked once more. The bench also speaks for a senator that has been silent
within the last day, and the ruling says so.

**Models can recuse themselves.** If a model's safeguards do not allow a question, it steps aside instead of giving half
an answer. So does a leader if its provider would have a smaller model answer in its place. Nobody presses it, and it
loses neither merit nor rank. The bench speaks for a senator's seat, but not with a smaller model of the same lab, and
after two recusals in a round the seat stays empty. The next leader takes the Speaker's chair, and the next in merit
sits on the Court. The ruling names every model that recused itself, from what, and why. If more models recuse
themselves from the answers or from the vote than take part, there is no ruling: the senate does not search for the one
model that has nothing against a question.

**You are the Executive.** A ruling is signed after 24 hours, or by the ruling on your next question. Until then you can
veto it. If a signed one turns out wrong, even after weeks, you can still recall it: press **It turned out wrong**. Both
settle the merit of everyone involved:

| Event | Merit |
| --- | --- |
| A senator's bill is signed | +1 |
| Its bill is vetoed or recalled | -2, instead of the +1 |
| It ranked a vetoed bill first, or called it the same answer as its first choice | -2 |
| It challenged a vetoed bill, or its ballot does not name it at all | +2 |

A veto does not leave you without an answer: the best one that came to another conclusion follows, on the page, on the
command line and in an app. On the page, **Ask again** puts the question back into its field, with your reason among the
facts.

**Current facts.** No model knows what has happened since its training, and the senators cannot search the web. The page
can have it looked up for them: open **Add facts, or have them looked up** and press **Look it up for me**. ChatGPT or
Claude searches the web with your question and writes down what it finds, with the date and the address of every fact.
You check the notes, change them if necessary, and only then does the senate get them, like everything else that you
write there. Pages can be wrong, or try to mislead a model, and every senator will rely on what the notes say. A search
takes a few minutes and comes from your plan, never from a key that is billed. If usage credits pay for it because the
plan's limit is reached, Claude tells, and the page says so. Gemini cannot do it here.

**You can ask back about a ruling.** One leader answers from the record, in its own name: the one who wrote the ruling
up, or the next. That is no vote. It changes nothing about the ruling, and signs nothing. A key that is billed is never
used for it, and if Claude's usage credits pay, the page says so.

## Who gets a seat

Every lab except OpenAI, Google and Anthropic gets at most one seat, and there are twelve. A lab is represented by its
best free model or, if it has none, by its best model on Vercel's credit. The best labs' models sit, and the others wait
on the bench. A model that its host calls overloaded comes after all others. One at NVIDIA or Vercel that neither
OpenRouter nor Arena lists is left out, because it may be made for something else than answering questions.

Four public rankings decide which model is better:

| Ranking | What it measures | Weight |
| --- | --- | --- |
| [Arena](https://arena.ai) | Which of two anonymous answers people prefer | 1 |
| [Epoch AI](https://epoch.ai/eci) | Results of more than 50 benchmarks, put on one scale | 1 |
| [OpenRouter](https://openrouter.ai/rankings) | How much a model was used in the last week | 0.5 |
| [METR](https://metr.org/time-horizons) | How long a task can be that the model still completes | 1 |

A model gets a share from each ranking that knows it, and one neutral vote, so that a single good place proves less than
two. METR has added no models since May 2026, so for now it knows none of the candidates and decides nothing.

**Midterms** come with the first question of a quarter, or when you ask for them. The model lists and the rankings are
read again. The two senators with the least merit lose their seats to the best models on the bench, and if a lab has a
clearly better new model, that one takes over the lab's seat. It starts without merit, like every new senator. The other
way round, a lab's weaker model only replaces a senator whose merit is below zero.
`python3 -m model_senate.cli roster` shows the places of every candidate, and why a model may not sit.

**A new key** brings its host's models in at once: only merit protects a seat from them, or a ruling that you can still
veto. If a program lacks the key of a host whose models have taken part, others sit in for them there, and the senate
itself stays as it is.

## Change the rules

Put a `constitution.json` in `~/.config/model_senate/`, or name one with `--constitution`. It only needs the rules that
you want to change. [`config.py`](config.py) lists them all; a misspelt one is an error.

```json
{
  "speaker_rotation": {"Q1": "claude"},
  "hosts": ["openrouter", "nvidia"],
  "vercel_cap_dollars": 2.0,
  "arena_weight": 1.0,
  "midterm_successions": false,
  "claude_route": "login",
  "answer_alone": false,
  "quorum": 0.6,
  "pocket_sign_hours": 72,
  "pocket_sign_on_next_query": false
}
```

`"allow_micro_budget_seats": true` also seats `tencent/hy4-flash` (about $0.09 per million tokens) from your OpenRouter
credits. It is off by default, and then no request to OpenRouter can go to a paid model. `max_cost_per_1m_tokens` is its
price cap. `"allow_bought_credit": true` lets the senate use a Vercel account that has held more than the free credit,
up to the same limit of $5.

## Where the specification left room

- **Three hosts, the rankings, the succession of a lab's better model and the seats for a new host's models** are
  additions. They only decide which models sit.
- **The quorum counts the seats that can be asked.** Those of a host that cannot be used at all do not count, for
  example when Vercel's credit is used up and the bench has nobody. Nor does a seat that is empty because its models
  have recused themselves. A seat that is only rate-limited does.
- **Only the question is reworded.** The context goes to the models as it is, so that no evidence is lost. Keep your
  own opinion out of it.
- **The labels are `Bill_1` to `Bill_N`,** unless the question or an answer speaks of bills itself. Then they have
  higher numbers, so that nobody takes a law or an invoice for an answer.
- **Whoever words a question or answers it is told nothing of a senate.** Small models took it for a parliament and
  wrote laws.
- **A YEA on a vetoed bill costs 2 points**, as the text says. The score formula has no term for it, so it got one.
- **NAY** means that a senator could have named the bill and left it off its ballot. A second or third choice is
  neither YEA nor NAY.
- **Answers that come to the same conclusion count together,** and with fewer than seven votes only first choices
  count. Both change the specification. Otherwise, twelve senators who all agree would spread their votes over their
  different texts, so that none of them wins. And in a small senate, second and third choices could let an answer pass
  that hardly anybody puts first.
- **A challenge is only rewarded if it was aimed at the bill that is vetoed**, and it needs a reason. One without a
  reason is ignored, and the vote still counts.
- **Recusal covers the authors of both bills under review** as well as the author of the challenged bill.
- **No model searches the web by itself.** If each of them did, they would argue from different facts, and nobody could
  check them. So one leader searches, if you ask it to, and you decide what all of them get.
- **One strong model also answers alone,** which changes the specification: the Supreme Court also sits if that model
  disagrees with the winner. Few similar projects check whether asking many models was better than asking the best one.
- **Recusal because of safeguards** is an addition as well, and changes how the senate works. It rests on what a model
  says, or its provider. Models are told how to recuse themselves, and a refusal in the usual English words counts, too.
  Claude could pass such a question on to a smaller model, and the senate switches that off. Codex tells when OpenAI has
  another model answer instead of ChatGPT, or has a filter stop the answer, and what comes then is not used. What a
  provider does without a word, the senate cannot see.
- **A tie in the Court** leaves the bill that led on the floor.
- **A family never gets two seats**, so a senator can survive the midterms if no bench model may legally replace it.
- **Only negative merit makes room for a lab's weaker model.** Otherwise the midterms would trade the best models for
  the second best. With OpenRouter's key alone, where the bench holds no other labs, few senators lose their seats.
- **Midterms do not judge a senator that has not been in a session yet**, because there is nothing to judge it by. As
  long as one of these newcomers has less merit, a senator is not among those with the least.
- **Whoever loses a seat for lack of merit** sits out for the rest of the quarter.
- **The price caps apply to the average** of a model's input and output price.
- **Quarters are in UTC**, and the first midterms come in the quarter after the senate first sat.

## What leaves your machine

- Your question and context go to the Speaker. The framed question and the context go to every senator, whose hosts may
  store them and train on them, to the leader who answers alone, and in a Supreme Court case to the third one as well.
  If a leader recuses itself from the framing, your own words go with them. What you answer to a question of the Speaker
  goes to all of them, and so does the reason of a veto, but only if you ask again with it. What you ask about a ruling
  goes to one leader, or to the next if that one fails, with the record of the session. An app that uses the senate can
  read its latest questions and rulings and what you have asked about them, also on the page, and so can the provider of
  that app. **Look it up for me** hands your question and facts to one leader, or to the next if that one finds nothing.
  Whoever searches sends what it searches for to OpenAI's or Anthropic's web search. Leave out secrets and personal
  data. On Vercel, the senate uses providers that promise not to train on prompts, if a model has any.
- Google lets people read prompts to Colab's AI and to `agy`. Vercel's terms allow it to train on what a free account
  sends until you opt out in the team settings.
- The model lists and rankings come from the hosts, huggingface.co, epoch.ai and metr.org. These requests say nothing
  about you.
- Questions, their context, bills, ballots, rulings, what you ask about them and why you reject them are kept in
  `~/.local/share/model_senate/senate.db`, which only you can read. To start over, quit the apps that use the senate and
  delete the file. `--db` or `MODEL_SENATE_DB` puts it elsewhere. In Colab, the file is on Google's machine, and in your
  Drive if you wish.
- Keys are never written to a file. One that you enter on the page is used until the program ends. The ledger keeps a
  fingerprint of Vercel's key, which does not give the key away.
- The page's address holds its password, and other users of the same machine may see it in the list of processes. If
  that matters, start the page with `--no-browser` and open the address yourself.
- The leaders run through coding agents. They start in an empty folder, without your API keys and with their tools
  switched off, except for one in Codex: it cannot write, but it can tell whether a guessed line is in a file. For
  **Look it up for me** they also get their web search, and nothing else.
- ChatGPT also reads your global `~/.codex/AGENTS.md`, and every Codex skill that a text names as `$name`. To keep them
  out, start the senate with a `CODEX_HOME` of its own and log in there with `codex login`. Skills in `~/.agents/skills`
  are still read.
- `agy` keeps a copy of each prompt under `~/.gemini/antigravity-cli`. While it works, other users of the same machine
  can see the prompt in the list of processes.
- Anthropic, Google and OpenAI allow their command-line tools to run without a person at the keyboard, but have rules on
  how. Read their terms before you use the senate for more than your own questions.

## Tests

```bash
pip install pytest -r model_senate/requirements.txt
pytest tests/test_senate.py
```

They need no key and no network. Those of the page's script need Node.js, and are skipped without it.
