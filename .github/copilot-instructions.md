# Copilot instructions

## Project shape

This is a Python command-line research agent using the Claude Agent SDK:

- `main.py` is the CLI: it loads `.env`, validates credentials and arguments, calls the agent, and reports errors, usage, and cost.
- `research_agent.py` defines `build_options()` and `ResearchConversation`, an async context manager around one `ClaudeSDKClient`. Every `ask()` in a conversation goes to the same session, so Claude remembers earlier turns. Saved sessions can be resumed (`resume`) or branched (`fork_session`) in later runs.
- `health_examples.py` provides single-question prompts (`EXAMPLES`, via `get_example()`) and scripted multi-turn conversations (`CONVERSATIONS`, via `get_conversation()`).

Claude Code's built-in tools are off (`tools=[]`): the agent cannot use a shell or files. It reaches the web only through the custom tools in `research_tools.py`: `web_search` (Tavily, credible sources only), `download_pdfs` (only PDFs that web_search found, saved to the current request's folder) and `read_pdf`. They are served in-process by `create_sdk_mcp_server` and pre-approved with `allowed_tools`. Its health-research system prompt asks for evidence-aware explanations, avoids invented citations, and frames personal health guidance as educational rather than medical advice. Preserve these boundaries unless the project scope explicitly changes.

Autonomous mode (step 4): `research_briefs.py` defines the step-one `ResearchBrief`, the depth presets and the example briefs. `autonomous_agent.py` runs a brief without asking the user anything. It reuses `ResearchConversation` and adds `update_plan` and `submit_report` tools. `submit_report` is the goal gate: it rejects reports that cite URLs no tool returned, leave plan steps open, mark criteria unmet while claiming "complete", or cite too few sources. Keep that check, the bounded continuation loop, and `tools=[]` (no `AskUserQuestion`).

Step 5 adds a Streamlit web interface and a folder per request. Each research run and each chat question gets `research_runs/<date>_<time>-<slug>/`, with its own `papers/` (PDFs plus `index.json`); `research_library.py` creates and reads these folders. `app.py` is the page: research form, live progress, chat, a library of folders in the sidebar, and a PDF viewer. `run_manager.py` runs the agent in background threads (one event loop per job, a proactor loop on Windows), and the page only reads `job.snapshot()`. Keep the agent out of the Streamlit script, and keep jobs from calling `st.*`.

## Setup and commands

Python 3.10 or newer is required. Run commands from the repository root in PowerShell and use the project virtual environment:

```powershell
& "$env:LOCALAPPDATA\Microsoft\WindowsApps\python3.10.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create `.env` from `.env.example` and set `ANTHROPIC_API_KEY`; `main.py` loads it with `python-dotenv`. `.env` is gitignored. Do not expose or commit credentials.

```powershell
python main.py --list
python main.py --research          # step-one brief form, then an autonomous run
python main.py --brief 2 --dry-run  # show an example brief without running it
python main.py --chat
python main.py --conversation 1
python main.py --demo-memory
python main.py --example 1
python main.py --sessions
python main.py --resume SESSION_ID --chat
```

Web interface: `streamlit run app.py` (localhost only, see `.streamlit/config.toml`). Streamlit 1.66+ needs Python 3.11, so a 3.10 venv gets 1.65.

`--list` and `--sessions` make no API call. The other commands make billable requests; `--conversation N` sends four turns and `--all` runs six conversations. `--budget USD` caps each conversation (default `$2.00`).

There is no configured test or lint runner. For a syntax check and a no-API CLI smoke check:

```powershell
python -m py_compile main.py health_examples.py research_agent.py research_tools.py research_briefs.py autonomous_agent.py research_library.py run_manager.py app.py
python main.py --list
python main.py --sessions
```

## Implementation conventions

- Keep one conversation in one `ClaudeSDKClient` session, and use it only inside the async context that connected it.
- The agent's `cwd` is `.agent_sessions/` so its saved sessions stay separate from Claude Code's own; `--sessions` and `--resume` depend on it.
- `ResultMessage.total_cost_usd` is a running total for the session; per-turn cost is the difference between turns.
- `build_options()` centralizes model, effort, budget, tool, permission, and settings choices. Keep changes there rather than duplicating SDK options at CLI call sites.
- Keep health prompts and example metadata in `health_examples.py`; the CLI refers to them through `get_example()` and `get_conversation()`.
- Preserve the order of exception handling in `main.run_conversation()`: `ResultError` is caught before `ProcessError` because it is a subclass.
- Keep API-key loading and credential checks in `main.py`; the SDK itself does not load `.env` files.
