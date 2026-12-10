# Research agent: autonomous research and research chat

A research and analysis agent built on the
[Claude Agent SDK for Python](https://code.claude.com/docs/en/agent-sdk/python).
It has two ways of working, from the command line or a web interface (step 5):

- **Autonomous research** (step 4): you write a research brief on a topic from
  any field, and the agent plans, searches, downloads and reads papers, and
  writes the report on its own, without asking you anything.
- **Research chat** (steps 2-3): a conversation with memory, on the same tools.

Every request gets a folder of its own in `research_runs/` holding the papers
it downloaded: one folder per research run, and one per chat question. The web
interface shows these folders in its left panel and opens the papers in a
built-in PDF viewer.

Step 1 called `query()` once per question, so every question started a new
session with no memory. Step 2 replaces that with `ClaudeSDKClient`:

- **one conversation, one session:** every question in a conversation goes to
  the same session, so follow-ups like "which of those matters most for her?" work
- **memory across runs:** conversations are saved, so you can continue one later
  (`--resume`) or branch it into a new one (`--fork`)
- **web research tools** (step 3), in `research_tools.py`:
  - `web_search`: Tavily search limited to about 90 credible sources across fields:
    journals and publishers, literature databases, preprint servers (arXiv, medRxiv,
    SSRN) and agencies (WHO, NIH, OECD, IEA, IPCC...). Each result is labelled PDF or
    Article, and the tool also finds the PDF behind an article page where it can.
  - `download_pdfs`: saves the PDFs `web_search` found into the request's folder
  - `read_pdf`: extracts a saved paper's text, page by page, so Claude can read it
- streams each answer and reports time, per-turn cost and tokens, including cached input

The examples are about **how a woman's body absorbs iron**: six single questions,
and three scripted multi-turn conversations whose later turns only make sense
with memory.

| File | What it holds |
|---|---|
| `app.py` | The web interface (Streamlit): research form, live progress, chat, library, PDF viewer |
| `run_manager.py` | Runs research runs and chat questions for the web interface in background threads |
| `research_library.py` | The per-request folders: creating them, recording chat questions, reading them back |
| `autonomous_agent.py` | The autonomous agent: its system prompt, the `update_plan` and `submit_report` tools, and the run loop |
| `research_briefs.py` | Research briefs: the format, depth presets, defaults and four example briefs |
| `research_agent.py` | The chat agent: system prompt, `build_options()`, `ResearchConversation` and `saved_conversations()` |
| `research_tools.py` | The research tools and the in-process MCP server that serves them |
| `health_examples.py` | Single questions (`EXAMPLES`) and multi-turn conversations (`CONVERSATIONS`) |
| `main.py` | Command-line entry point: the step-one intake form, autonomous runs, chat, resume and fork |

## Web interface (step 5)

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt   # adds Streamlit and its PDF viewer
streamlit run app.py                         # opens http://localhost:8501
```

- **Research**: fill in a topic and a goal (or start from one of the example
  briefs), pick a depth, and press **Start research**. "More options" holds the
  rest of the brief (questions, audience, scope, deliverable, success criteria,
  minimum sources), the effort and a budget cap, and "Preview what the agent
  receives" shows the exact brief. The run continues in the background: its
  page shows the plan, each search, download and paper read, and the agent's
  notes as they happen, with a **Stop** button. When it finishes you get the
  report, the papers, the plan, the brief and the run details (cost, the
  agent's check of each success criterion).
- **Chat**: a conversation with memory, as in `--chat`. Each answer links to
  its folder and papers. A chat question's folder has **Continue this
  conversation** to pick the conversation up again later.
- **Library** (left panel): every request folder, newest first, grouped by day,
  with its papers. Click a paper to read it in the PDF viewer (with download,
  a link to the source and previous/next), or filter by title. PDFs downloaded
  before this step are under "Earlier downloads".

Runs keep going if you click around or reload the page, for as long as the
`streamlit` process runs. Runs and questions started from the command line show
up in the library as well, marked as running until they finish. Up to two research runs can run at once. Runs are
billed exactly as from the command line.

### Deploying the web interface

`.streamlit/config.toml` makes the app listen on `localhost` only, because
anyone who can open it can spend your Claude and Tavily credits. To serve it to
others, set `server.address` and put it behind your own sign-in (a reverse
proxy with authentication, or a VPN). As a minimum, set `APP_PASSWORD` in
`.env`: the app then asks for it once per browser session.

## Where results are saved

```
research_runs/
  2026-12-09_131854-evaluating-rag-systems/        a research run
    brief.json  prompt.md  plan.md  report.md  run.json
    papers/  *.pdf  index.json
  2026-12-09_140210-why-is-iron-deficiency-more/   a chat question
    query.json  answer.md
    papers/  *.pdf  index.json
```

`papers/index.json` gives each paper's title, source URL and the search that
found it. Folders are created the same way from the command line and the web
interface. `papers/` in the project folder holds what was downloaded before
requests had folders of their own; nothing new is saved there.

## Autonomous research

### Step one: the research brief

The agent asks nothing once it starts, so everything it needs goes into the
brief up front:

| Field | What to give | If left blank |
|---|---|---|
| Topic | What to research (required) | |
| Goal | What the research must achieve, decide or recommend (required) | |
| Research questions | The questions the report must answer | the agent works them out |
| Audience | Who will read the report | an educated non-specialist |
| Scope | Time window, places, what to include or exclude | about the last five years, any country |
| Deliverable | Format, length, sections | a 1,500-3,000 word Markdown report |
| Success criteria | How to judge that the goal was met | four general criteria |
| Minimum sources | Distinct sources to cite | from the depth |
| Depth | `quick`, `standard` or `deep` | `standard` |

The brief tells the agent which fields got defaults, and the agent lists them
as assumptions in the report. There are three ways to give a brief:

```powershell
python main.py --research                    # a form asks for each field, then shows the brief
python main.py --brief 2                     # one of four complete example briefs (see --list)
python main.py --brief-file my_brief.json    # a brief saved as JSON (same field names)
```

Add `--dry-run` to any of them to see exactly what the agent will receive,
without running it (free). Every run saves its brief as `brief.json`, so
`--brief-file research_runs/<run>/brief.json` runs it again.

The example briefs come from four fields: health (treating iron deficiency),
AI (evaluating RAG systems), energy (sodium-ion vs LFP batteries) and economics
(four-day work week trials).

### Depth and cost

| Depth | Searches | Papers read | Min. sources | Budget cap |
|---|---|---|---|---|
| `quick` | 6 | 2 | 4 | $2 |
| `standard` | 12 | 5 | 6 | $5 |
| `deep` | 25 | 10 | 10 | $10 |

The tools enforce the search and reading limits: past a limit they tell the
agent to work with what it has. The budget is a hard cap on the Claude cost
(override it with `--budget`). Tavily searches are billed separately by Tavily.

### How it finishes without asking questions

- Claude Code's built-in tools, including its "ask the user" tool, are off, and
  the system prompt says no one can answer during the run.
- The agent records its plan with `update_plan`, which prints a checklist as it
  goes and saves `plan.md`.
- The run is finished only when `submit_report` accepts the report. The tool
  rejects a report, saying what to fix, if it cites a URL no tool returned
  during the run, leaves plan steps open, marks a success criterion unmet while
  claiming to be complete, or cites fewer sources than required. A report with
  status `incomplete` and reasons is accepted, so an unreachable goal still
  ends in an honest report.
- If a turn ends without an accepted report, the run sends up to two messages
  saying no one will answer and to keep going, then one telling it to wrap up.

### What a run produces

Each run gets a folder `research_runs/<date>-<topic>/`:

| File | Contents |
|---|---|
| `brief.json` | The brief, reusable with `--brief-file` |
| `prompt.md` | The brief exactly as the agent received it |
| `plan.md` | The latest plan and how much of the limits was used |
| `report.md` | The accepted report, plus run details (date, depth, PDFs saved) |
| `run.json` | Status, cost, time, searches, papers read, PDFs, the agent's criteria check, errors |
| `papers/` | The PDFs downloaded during the run, and `index.json` describing them |

The terminal shows the plan, each search, download and read, then the report
and a summary.

## Setup (Windows PowerShell)

Python 3.10 or newer is required. Here it is the Microsoft Store Python, which
is not on `PATH`, so the first command calls it by its full path.

```powershell
# 1. Create the virtual environment (already done once in this folder)
& "$env:LOCALAPPDATA\Microsoft\WindowsApps\python3.10.exe" -m venv .venv

# 2. Activate it. If PowerShell blocks the script, run this first:
#    Set-ExecutionPolicy -Scope Process RemoteSigned
.venv\Scripts\Activate.ps1

# 3. Install the dependencies
python -m pip install -r requirements.txt

# 4. Add your API keys: ANTHROPIC_API_KEY (https://platform.claude.com/) and
#    TAVILY_API_KEY (https://app.tavily.com). Without a Tavily key, web_search
#    uses Tavily's rate-limited keyless mode.
Copy-Item .env.example .env
notepad .env
```

The SDK reads `ANTHROPIC_API_KEY` from the environment. `main.py` loads it from
`.env`, which is gitignored.

## Run the chat

```powershell
python main.py --list                      # examples and conversations (no API call, free)
python main.py --chat                      # talk to the agent; it remembers the conversation
python main.py --conversation 2            # run a scripted 4-turn conversation
python main.py --demo-memory               # two questions in one session: the second sees the first
python main.py --example 1                 # one question, in a new conversation
python main.py --all                       # all six questions, one conversation each
python main.py "Why is iron deficiency more common in women than in men?"
```

Continue or branch a saved conversation:

```powershell
python main.py --sessions                           # list saved conversations (free)
python main.py --resume SESSION_ID --chat           # pick up where you left off
python main.py --resume SESSION_ID "a follow-up"    # one more question, then exit
python main.py --resume SESSION_ID --fork --chat    # branch: the original stays unchanged
```

In `--chat`, type `/context` to see how much of the context window the
conversation fills, `/cost`, `/session`, `/help` or `/exit`.

Each question gets its own folder in `research_runs/` with its answer
(`answer.md`, `query.json`) and the papers downloaded while answering it. The
CLI prints the folder after each answer.

Options:

| Option | Effect |
|---|---|
| `--effort low\|medium\|high\|xhigh\|max` | How hard Claude thinks (default `high`; `low` for `--demo-memory`) |
| `--budget USD` | Stop a conversation once its estimated cost reaches this (default `2.00`) |
| `--show-thinking` | Also print a summary of Claude's reasoning |
| `--no-stream` | Print each answer only once it is complete |

The model is `claude-opus-5-5`. To change it, edit `MODEL` in `research_agent.py`.

> The answers are educational and are not medical advice.

## How it works

`ResearchConversation` in `research_agent.py` wraps one `ClaudeSDKClient`:

```python
async with ResearchConversation() as convo:        # connect(): opens one session
    await convo.ask("How is non-heme iron absorbed?")
    await convo.ask("Which of those steps does vitamin C help with?")  # sees turn 1
```

Each `ask()` calls `client.query(question)` and reads `client.receive_response()`
until the `ResultMessage`. Because the client stays connected, the session and
its history carry over from one `ask()` to the next.

The research tools are plain async Python functions decorated with `@tool` and
served by `create_sdk_mcp_server()`, so they run inside this process. Claude
sees them as `mcp__research__web_search`, `mcp__research__download_pdfs` and
`mcp__research__read_pdf`.

How PDFs are found: Tavily mostly returns article pages, so `web_search` also
runs a second search with `filetype:pdf`, then looks up each article's PDF.
- PMC papers come from NCBI's open-access dataset on AWS
  (`pmc-oa-opendata`), because PMC's own PDF links answer scripts with a bot check.
- For other journals, the PDF link comes from the page's `citation_pdf_url` meta tag.
- Publishers that refuse automated requests (e.g. ScienceDirect, Wiley) give
  no PDF; those results still have their excerpt.

`download_pdfs` only downloads PDFs that `web_search` found in the current
conversation, into the current request's `papers/` folder. It checks that the
file really is a PDF and caps the size at 40 MB. Called with no URLs it fetches
the PDFs not tried yet, so a chat follow-up doesn't copy earlier questions'
papers into its own folder; `read_pdf` still finds those.

The key settings in `build_options()`:

- `resume=SESSION_ID` reloads a saved conversation; `fork_session=True` copies it into a new session.
- `cwd` is the `.agent_sessions/` folder, so the agent's saved sessions are kept apart
  from Claude Code's own sessions in this project. `--sessions` lists them with `list_sessions()`.
- `tools=[]` turns off Claude Code's built-in tools (shell, files, its own web search),
  so `web_search` is the only way the agent reaches the web.
- `mcp_servers` adds the research tools; `allowed_tools` pre-approves them, and
  `permission_mode="dontAsk"` denies anything else instead of prompting.
- `setting_sources=[]` stops it loading CLAUDE.md or user/project settings.
- `system_prompt` holds the research-analyst instructions, now with rules for
  building on earlier turns and remembering the details of a case.
- `max_budget_usd` caps the whole conversation, searches and paper reading included: the session's cost is a running
  total, so `ask()` reports each turn's cost as the increase since the last turn.

If a turn ends in an error (budget reached, refusal, API error), the
`ResultMessage` has `is_error=True` and the conversation stops; if the Claude
Code process itself ends with an error, the SDK raises `ResultError`. `main.py`
explains either case and always prints the session ID so you can resume.

## Next steps

- **Resumed conversations:** `download_pdfs` only knows the PDFs found in the
  current run, so after `--resume` the agent has to search again before downloading.
