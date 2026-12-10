# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Python CLI research agent built on the Claude Agent SDK (`claude-agent-sdk`). The project is built in steps. Step 1 asked each question with its own `query()` call, with no memory between them. Step 2 made it **conversational with memory**: a conversation is one `ClaudeSDKClient` session, and saved sessions can be resumed or forked across runs. Step 3 added **web research tools** in `research_tools.py`:
- `web_search` (Tavily, limited to credible sources)
- `download_pdfs` (saves the PDFs `web_search` found into the request's folder)
- `read_pdf` (pypdf text extraction)

Claude Code's built-in tools stay off (`tools=[]`), so `web_search` is the only way the agent reaches the web.

Step 4 added an **autonomous research mode** (`autonomous_agent.py`, `research_briefs.py`). The user gives a complete research brief at step one, on a topic from any field. The agent then plans, searches, reads and writes a report **without asking anything**, until `submit_report` accepts the report. The chat mode (steps 2-3, health examples in `health_examples.py`) still exists.

Step 5, the current code, adds a **Streamlit web interface** (`app.py`, `run_manager.py`) for both modes, and **a folder per request**. Each research run and each chat question gets `research_runs/<date>_<time>-<slug>/`, holding its own `papers/` (PDFs plus `index.json`) next to its record files (`research_library.py`). The web interface's left panel shows these folders, and a built-in PDF viewer (`st.pdf`) opens the papers. The old shared `papers/` folder is no longer written; the UI shows it as "Earlier downloads".

## Commands (Windows PowerShell, from repo root)

```powershell
.\.venv\Scripts\Activate.ps1                 # venv already exists; Python 3.10 (Microsoft Store, not on PATH)
python -m pip install -r requirements.txt
```

Web interface: `streamlit run app.py` (http://localhost:8501; `.streamlit/config.toml` binds it to localhost and sets the theme). Streamlit 1.66+ needs Python 3.11, so this 3.10 venv gets 1.65; `streamlit[pdf]` adds the PDF viewer component.

`.env` (gitignored) must set `ANTHROPIC_API_KEY` and should set `TAVILY_API_KEY` (without it Tavily runs in a rate-limited keyless mode); copy from `.env.example`. `main.py` loads it via `python-dotenv` — the SDK does not read `.env` itself.

There is no test or lint runner. Verify changes with the free checks:

```powershell
python -m py_compile main.py health_examples.py research_agent.py research_tools.py research_briefs.py autonomous_agent.py research_library.py run_manager.py app.py
python main.py --list                  # no API call
python main.py --sessions              # no API call
python main.py --brief 2 --dry-run     # prints the brief the agent would get; no API call
```

The web interface can be checked for free with Streamlit's AppTest. Use `streamlit.testing.v1.AppTest.from_file(<absolute path to app.py>)`. Set `session_state` `view`/`folder`/`paper` (views: `research`, `chat`, `folder`, `paper`), then `.run()` and check `.exception`. `research_library.list_folders()` lists what the UI will show.

Feeding answers into the intake form also works: `printf 'topic\ngoal\n...' | python main.py --research --dry-run`. Tool handlers can be called directly (see below). That includes `autonomous_agent._make_submit_report(run).handler(...)` with a run from `prepare_run(...)`, to test the goal gate without Claude; delete the test run folder afterwards.

The research tools can be tested without Claude by calling a tool's `.handler` directly (e.g. `research_tools._make_web_search(ResearchState()).handler({"query": ...})`); this spends Tavily credits only. The cheapest live check of the agent is `python main.py --demo-memory --budget 0.50` (low effort, two short turns, about $0.02). Every other run mode makes **billable** calls, and so does starting a research or chat question in the web interface. Autonomous runs cost the most: up to the depth's budget, $2/$5/$10 for quick/standard/deep. The others are `--chat`, `--conversation N` (4 turns), `--example N`, `--all` (6 conversations), a free-text question, and `--resume ID` with a question or `--chat`. Flags: `--effort` (default `high`), `--budget USD` (default: the depth's budget per autonomous run, 2.00 per conversation), `--depth`, `--dry-run`, `--fork` (with `--resume`), `--show-thinking`, `--no-stream`.

## Architecture

- `research_agent.py`
  - `build_options()` is the single place for SDK configuration: model `claude-opus-5-5`, effort, `tools=[]`, `permission_mode="dontAsk"`, `setting_sources=[]`, `resume`/`fork_session`, budget, streaming.
  - `ResearchConversation` is an async context manager around one `ClaudeSDKClient`. Each `ask()` does `client.query()` and then reads `receive_response()` until the `ResultMessage`, and returns a `TurnResult`. Error results come back as `is_error=True` and are not raised; SDK exceptions are left to the caller.
  - The answer streams to stdout; `on_text(kind, text)` also receives it (kinds `text`, `thinking`, and `break` at each new text block), and `echo=False` stops the printing. The web UI uses both.
  - `SYSTEM_PROMPT` holds the multi-turn rules and the health limits (evidence strength, no invented citations, "not medical advice"). Keep these limits.
- `research_tools.py`
  - The tools are `@tool` functions served by `create_sdk_mcp_server` (in-process MCP). `TOOL_NAMES` (`mcp__research__*`) is passed to `allowed_tools`, so they run under `permission_mode="dontAsk"` without prompts.
  - A `ResearchState` per conversation records the PDFs `web_search` found; `download_pdfs` downloads only those URLs, never arbitrary ones. Keep that restriction.
  - `ResearchState.papers_dir` is where `download_pdfs` saves: the current request's `papers/`. Chat moves it to a new folder for every question.
    - Each call writes `papers/index.json` (file, title, url, the search query).
    - With no URLs, it fetches only the found PDFs that are neither saved nor failed, so a follow-up doesn't copy earlier questions' papers.
    - `paper_title()` cleans the index title: it drops an `[arXiv id]` prefix and replaces a file-name title with the PDF's metadata title when there is one.
    - `read_pdf` resolves a name through `saved_file()`, which also finds papers saved in earlier folders.
  - Tool activity goes through `state.log(message, kind)`. It prints a `[...]` line when `echo` is on and calls the optional `listener(kind, message)`, which is how the web UI sees searches, downloads and reads. `notify()` calls only the listener.
  - `ResearchState` also records every URL and DOI that appears in tool output (`seen_urls`/`seen_dois`), for the citation check. `normalize_url()` treats arXiv abs/pdf/version links and old and new PMC article addresses as the same paper.
  - Optional limits `max_searches`/`max_paper_reads` are set by autonomous runs and left as `None` (no limit) in chat. When a limit is reached, the tool returns an error result instead of running.
  - `CREDIBLE_DOMAINS` is grouped by field and passed to Tavily as `include_domains` (maximum 300). `PREPRINT_DOMAINS` results are flagged as not peer reviewed.
  - PDF discovery: `web_search` runs a second search with `filetype:pdf`. It then looks up the PDF behind each article page: PMC papers via NCBI's AWS open-data bucket (`pmc-oa-opendata`), since PMC's own PDF links are behind a bot check; other journals via the page's `citation_pdf_url` meta tag. Don't add workarounds for publishers that block automated requests.
- `research_briefs.py`
  - `ResearchBrief`, the step-one input, has `topic` and `goal` (required), plus questions, audience, scope, deliverable, success_criteria, min_sources and depth.
  - `DEPTHS` holds the depth presets: search limit, paper-read limit, minimum sources, budget.
  - `DEFAULTS` fills blank fields. `render_brief()` turns a brief into the agent's first prompt; it includes today's date and says which fields got defaults.
  - JSON loading is `load_brief()`/`brief_from_dict()`, raising `BriefError`.
  - `EXAMPLE_BRIEFS` holds four complete briefs from different fields.
- `autonomous_agent.py`
  - `AUTONOMOUS_SYSTEM_PROMPT` works for any field, and covers never asking questions, the research workflow and the citation rules.
  - Two tools run on the `autonomy` MCP server: `update_plan` (prints a checklist, writes `plan.md`) and `submit_report`.
  - `submit_report` is the goal gate, via `check_report()`. It rejects a report that cites URLs that never appeared in tool output (`ResearchState.has_seen`), leaves plan steps open, has unmet criteria under status "complete", or cites fewer than `min_sources`.
  - `prepare_run()` creates `research_runs/<date>-<slug>/` and the limited `ResearchState`. `execute_run()` reuses `ResearchConversation` with the autonomous prompt and extra tools.
  - The run loop sends the brief, then up to `MAX_CONTINUATIONS` messages if no report has been accepted; the last one is the wrap-up message. Each run writes `run.json`.
  - `prepare_run(..., listener, echo)` creates the folder through `research_library.new_folder()` and points `papers_dir` at its `papers/`. `execute_run(..., on_text)` passes the streamed text on.
  - Cancellation (Ctrl+C or Stop in the web UI) records `stopped_reason = "stopped by the user"`. Other exceptions record `"stopped by an error (...)"`. Both are re-raised.
- `research_library.py`: the per-request folders, with no Streamlit imports.
  - `new_folder()`, plus the chat side: `start_chat_folder()`, `finish_chat_folder()` (`query.json` + `answer.md`) and `ask_in_folder(convo, question)`. The CLI chat and the web chat both ask through `ask_in_folder`.
  - Reading back: `list_folders()`, `get_folder()`, `get_paper()`, `conversation_folders()` and `delete_folder()`. They accept only names matching `FOLDER_NAME` directly under `research_runs/` (or `LEGACY_FOLDER`) and only listed PDFs.
  - Running requests: `execute_run` writes `owner.json` (PID, start time) through `claim_folder()` and removes it in its `finally`; a chat question's `query.json` holds its PID. A folder with no result counts as `running` while that process is alive (`_process_alive()` uses `OpenProcess` on Windows, where `os.kill(pid, 0)` would end the process), and `unfinished` after. `delete_folder()` refuses running folders, so a run from the CLI or another server can't be deleted under it.
- `run_manager.py`: background jobs for the web UI.
  - `ResearchJob` runs `execute_run`. `ChatJob` runs one question, resuming the conversation's session.
  - Each job is a daemon thread with its own event loop: `ProactorEventLoop` on Windows, needed for the SDK's subprocess. The worker updates the job under a lock through the listener and `on_text` callbacks. The page reads immutable `JobSnapshot`s.
  - `get_manager()` is a process-wide singleton (not `st.cache_resource`), so tests can share it. It is kept in a source-less module in `sys.modules`, because Streamlit unloads every project module when any project file changes; a manager stored in `run_manager` itself would be replaced and the page would lose runs in progress. `MAX_ACTIVE_RESEARCH = 2`.
- `app.py`: the Streamlit page, with a session-state router: `view`, `folder` and `paper`, mirrored to `st.query_params` and validated through `research_library`.
  - The sidebar library is an `st.fragment` that auto-refreshes only while jobs run. The live research panel and the live chat answer are fragments polling snapshots every second.
  - Form widgets use `persist_state="session"`, so a draft survives view changes. Set their values only in callbacks (examples, "Run again").
- `health_examples.py`: `EXAMPLES` are single questions, looked up with `get_example()`. `CONVERSATIONS` are scripted multi-turn conversations, looked up with `get_conversation()`; their later turns only make sense with memory.
- `main.py`
  - Parses the arguments; with no mode given it runs `--list`.
  - Checks credentials. `load_environment()` (UTF-8 output and `.env`) and `describe_sdk_error()` are shared with the web interface.
  - Chat asks every question through `research_library.ask_in_folder()` and prints the folder.
  - Autonomous modes (`--research`, `--brief`, `--brief-file`) go to `research_main()`. It gets the brief (`intake_brief()` is the step-one form; it's the only place the user is asked anything), prints it, then calls `run_research()`.
  - `run_conversation()` opens one conversation and runs it as a chat loop (`chat_loop()`) or as scripted turns (`run_scripted()`). It maps SDK errors to messages and always prints the session ID so the conversation can be resumed.

## Things that are easy to get wrong

- **Session storage:** the agent's `cwd` is `.agent_sessions/` (gitignored). Claude Code saves sessions per working directory, so this keeps the agent's sessions separate from Claude Code's own sessions in this repo. `--sessions` and `--resume` depend on it, so don't change `cwd` without migrating.
- **Cost:** `ResultMessage.total_cost_usd` is a running total for the session. `ask()` takes the difference from the previous turn to get each turn's cost. The budget caps the whole conversation.
- **Async context:** a `ClaudeSDKClient` must be used entirely inside the async context that connected it. Don't share one across tasks or `asyncio.run()` calls.
- **Tool output:** tools print short `[...]` progress lines to stdout with `_log()`. Results go back to Claude as `{"content": [{"type": "text", ...}], "is_error": ...}`; tools should return errors this way rather than raise.
- **Exception order:** `main.report_sdk_error()` handles SDK exceptions for both modes; it checks `ResultError` before `ProcessError` (it is a subclass). `ResultError` needs `claude-agent-sdk>=0.2.140`. A bad `--resume` ID shows up as a `ResultError` when connecting.
- **Web interface threads:** jobs never call `st.*`, and the page never touches objects the worker mutates; it reads `job.snapshot()`. Keep the agent out of the Streamlit script: a rerun (any click) would cut it off.
- **Markdown in the UI:** Streamlit treats `$...$` as LaTeX. Pass reports and answers through `body()`/`md()`, and titles and labels through `plain()`.
- **Autonomy guarantees:** don't enable built-in tools (that would bring back `AskUserQuestion`). Don't weaken `check_report()`'s URL check, which is what stops invented citations. Keep the continuation loop bounded.
- **Where code lives:** add SDK options in `build_options()`, not at CLI call sites. Keep `.env` loading and credential checks in `main.py`.
