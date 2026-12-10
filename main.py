"""Command-line entry point for the research agent: chat (steps 2-3) and autonomous research (step 4).

Run from the project folder with the virtual environment active.

Autonomous research (the agent works through a brief alone and asks nothing):

    python main.py --research               # step one: fill in a research brief, then run
    python main.py --brief 2                # run example brief 2
    python main.py --brief 2 --dry-run      # show the brief the agent would get (no API call)
    python main.py --brief-file brief.json --depth deep

Chat:

    python main.py --list                   # show examples and conversations (no API call)
    python main.py --chat                   # talk to the agent; it remembers the conversation
    python main.py --conversation 2         # run a scripted multi-turn conversation
    python main.py --demo-memory            # show that a follow-up can see the earlier turn
    python main.py --example 1              # one research question (a new conversation)
    python main.py "Why is iron deficiency more common in women than in men?"
    python main.py --sessions               # list saved conversations (no API call)
    python main.py --resume ID "follow-up"  # continue a saved conversation
    python main.py --resume ID --fork --chat  # branch a saved conversation

Every request gets a folder of its own in research_runs/ with the papers it
downloaded: one per research run, and one per chat question. The web interface
(streamlit run app.py) shows these folders.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import textwrap
from datetime import datetime
from pathlib import Path

from claude_agent_sdk import (
    ClaudeSDKError,
    CLIJSONDecodeError,
    CLINotFoundError,
    ProcessError,
    ResultError,
)
from dotenv import load_dotenv

from health_examples import (
    CONVERSATIONS,
    EXAMPLES,
    TOPIC,
    get_conversation,
    get_example,
)
from autonomous_agent import AutonomousRun, RunOutcome, execute_run, prepare_run
from research_agent import (
    DEFAULT_EFFORT,
    DEFAULT_MAX_BUDGET_USD,
    MODEL,
    ResearchConversation,
    TurnResult,
    saved_conversations,
)
from research_library import ask_in_folder
from research_briefs import (
    DEFAULT_DEPTH,
    DEFAULTS,
    DEPTHS,
    EXAMPLE_BRIEFS,
    BriefError,
    ResearchBrief,
    get_brief,
    load_brief,
    render_brief,
)

EFFORT_CHOICES = ["low", "medium", "high", "xhigh", "max"]
PLACEHOLDER_KEY = "your-api-key-here"
PROVIDER_FLAGS = (
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_ANTHROPIC_AWS",
)
# The same two questions step 1 asked in separate sessions. Now they share one,
# so the second can answer.
MEMORY_DEMO = (
    "In two sentences, what does hepcidin do in iron absorption?",
    "What did I ask you in my previous message, and how would you summarize "
    "your answer in five words?",
)
CHAT_HELP = """\
Type a question and press Enter. Claude remembers everything said so far.
Commands:
  /context   how much of the context window the conversation uses
  /cost      cost so far in this run
  /session   the session ID, for resuming later
  /help      this help
  /exit      end the conversation (or press Ctrl+Z then Enter, or Ctrl+C)"""
WIDTH = 78

CREDENTIALS_HELP = """\
No Claude credentials found.

1. Get an API key from the Claude Console: https://platform.claude.com/
2. Copy .env.example to .env and set ANTHROPIC_API_KEY to your key:
       Copy-Item .env.example .env
3. Run this command again.

Or set the key for the current PowerShell session only:
       $env:ANTHROPIC_API_KEY = "your-api-key"
"""


def parse_args(argv: list[str] | None = None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(
        description=(
            "Research agent (Claude Agent SDK): autonomous research from a brief, or a "
            "research chat with memory. Both use web search and PDF tools."
        ),
    )
    parser.add_argument("question", nargs="?", help="ask a research question (chat)")

    research = parser.add_argument_group(
        "autonomous research (the agent works alone and asks no questions)"
    )
    research.add_argument(
        "--research", action="store_true", help="step one: fill in a research brief, then run it"
    )
    research.add_argument(
        "--brief", type=int, metavar="N", help=f"run example brief N (1-{len(EXAMPLE_BRIEFS)})"
    )
    research.add_argument("--brief-file", metavar="PATH", help="run a research brief saved as JSON")
    research.add_argument(
        "--depth",
        choices=list(DEPTHS),
        help="override the brief's depth: search and reading limits, default budget",
    )
    research.add_argument(
        "--dry-run",
        action="store_true",
        help="print the brief the agent would receive, and its limits, without running it",
    )

    modes = parser.add_argument_group("chat (choose one)")
    modes.add_argument("--chat", action="store_true", help="interactive conversation with memory")
    modes.add_argument(
        "--conversation",
        type=int,
        metavar="N",
        help=f"run scripted multi-turn conversation N (1-{len(CONVERSATIONS)})",
    )
    modes.add_argument(
        "--example", type=int, metavar="N", help=f"ask single-question example N (1-{len(EXAMPLES)})"
    )
    modes.add_argument(
        "--all", action="store_true", help="ask every single-question example, one conversation each"
    )
    modes.add_argument(
        "--demo-memory",
        action="store_true",
        help="ask two questions in one conversation to show that the agent remembers",
    )
    modes.add_argument("--list", action="store_true", help="list the example briefs and chat examples, and exit")
    modes.add_argument(
        "--sessions", action="store_true", help="list saved conversations you can resume, and exit"
    )

    memory = parser.add_argument_group("continuing a saved conversation")
    memory.add_argument(
        "--resume",
        metavar="SESSION_ID",
        help="continue a saved conversation (use with a question, --chat or --conversation)",
    )
    memory.add_argument(
        "--fork",
        action="store_true",
        help="with --resume: branch into a new conversation, leaving the original unchanged",
    )

    tuning = parser.add_argument_group("tuning")
    tuning.add_argument(
        "--effort",
        choices=EFFORT_CHOICES,
        help=f"how hard Claude thinks (default: {DEFAULT_EFFORT}; low for --demo-memory)",
    )
    tuning.add_argument(
        "--budget",
        type=float,
        metavar="USD",
        help=(
            "hard cost cap: per research run (default: the depth's budget) or per "
            f"conversation (default: {DEFAULT_MAX_BUDGET_USD:.2f})"
        ),
    )
    tuning.add_argument(
        "--show-thinking", action="store_true", help="also print a summary of Claude's thinking"
    )
    tuning.add_argument(
        "--no-stream", action="store_true", help="print each answer only once it is complete"
    )
    return parser, parser.parse_args(argv)


def load_environment() -> None:
    """Make the output UTF-8 and load .env. The web interface calls this too."""
    # Windows consoles and redirected output may not be UTF-8; don't crash on µg or ≥.
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    # The SDK doesn't read .env files itself. A key already set in the shell wins.
    load_dotenv(Path(__file__).with_name(".env"))


def has_credentials() -> bool:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key and key != PLACEHOLDER_KEY:
        return True
    return any(os.environ.get(flag) for flag in PROVIDER_FLAGS)


# --- Output -----------------------------------------------------------------


def print_examples() -> None:
    print("Autonomous research: example briefs (complete step-one inputs)")
    for i, brief in enumerate(EXAMPLE_BRIEFS, 1):
        print(f"  {i}. [{brief.field}] {brief.display_title} ({brief.depth})")
    print("\nDepths:")
    for preset in DEPTHS.values():
        print(
            f"  {preset.name:<9} up to {preset.max_searches} searches, {preset.max_paper_reads} "
            f"papers read, {preset.min_sources}+ sources, ${preset.budget_usd:.2f} budget"
        )
    print("\nWrite your own brief:   python main.py --research")
    print("Run an example brief:   python main.py --brief 2   (add --dry-run to just see it)")
    print("\n" + "-" * WIDTH)
    print(f"\nChat examples. Topic: {TOPIC}\n")
    print("Multi-turn conversations (one session, with memory):")
    for convo in CONVERSATIONS:
        print(f"  {convo.id}. {convo.title} ({len(convo.turns)} turns)")
        print(textwrap.fill(convo.illustrates, WIDTH, initial_indent=" " * 6, subsequent_indent=" " * 6))
    print("\nSingle questions (each starts a new conversation):")
    for example in EXAMPLES:
        print(f"  {example.id}. [{example.kind}] {example.title}")
    print("\nTalk to the agent:        python main.py --chat")
    print("Run a conversation:       python main.py --conversation 1")
    print("Ask one question:         python main.py \"your question\"")
    print("Continue a conversation:  python main.py --sessions, then --resume ID")


def print_sessions() -> None:
    sessions = saved_conversations()
    if not sessions:
        print("No saved conversations yet. Start one with: python main.py --chat")
        return
    print("Saved conversations, newest first:\n")
    for s in sessions:
        when = datetime.fromtimestamp(s.last_modified / 1000).strftime("%Y-%m-%d %H:%M")
        summary = textwrap.shorten(s.summary or s.first_prompt or "(no summary)", WIDTH - 6)
        print(f"  {s.session_id}  {when}")
        print(f"      {summary}")
    print("\nContinue one:  python main.py --resume SESSION_ID --chat")
    print("Branch one:    python main.py --resume SESSION_ID --fork --chat")


def print_banner(convo: ResearchConversation, *, title: str | None, effort: str, budget: float) -> None:
    print("=" * WIDTH)
    if title:
        print(title)
    if convo.resumed_from:
        action = "branching from" if convo.forked else "continuing"
        print(f"Memory: {action} saved conversation {convo.resumed_from}")
    else:
        print("Memory: new conversation")
    print(f"Model: {MODEL} | effort: {effort} | budget: ${budget:.2f} per conversation")
    print(
        "Tools: web_search (Tavily, credible sources) | download_pdfs | read_pdf\n"
        "Each question gets its own folder in research_runs/ for its answer and papers."
    )
    print("=" * WIDTH)


def print_question(question: str, *, label: str) -> None:
    print(textwrap.fill(question, WIDTH, initial_indent=f"{label}: ", subsequent_indent=" " * (len(label) + 2)))
    print("-" * WIDTH)


def print_turn_footer(result: TurnResult) -> None:
    usage = result.usage or {}
    turn = f"${result.turn_cost_usd:.4f}" if result.turn_cost_usd is not None else "n/a"
    print("-" * WIDTH)
    print(
        f"Turn done: {result.subtype} | time: {result.duration_ms / 1000:.1f}s | "
        f"cost: {turn} | tokens in/out: "
        f"{usage.get('input_tokens', '?')}/{usage.get('output_tokens', '?')} "
        f"(cache read: {usage.get('cache_read_input_tokens', 0)})"
    )
    print()


def print_session_summary(convo: ResearchConversation) -> None:
    if not convo.session_id:
        return
    print("=" * WIDTH)
    print(
        f"Asked {len(convo.turns)} question(s) in this run | "
        f"cost this run: ${convo.total_cost_usd:.4f}"
    )
    print(f"Session ID: {convo.session_id}")
    print(f"Continue it later:  python main.py --resume {convo.session_id} --chat")
    print("=" * WIDTH)


def print_error(message: str) -> None:
    print(f"\n[error] {message}\n", file=sys.stderr)


def explain_failure(
    *,
    subtype: str | None,
    stop_reason: str | None,
    terminal_reason: str | None,
    api_error_status: int | None,
    detail: str,
    budget: float,
    budget_hint: str = "Continue with --resume and a higher --budget.",
) -> str:
    """Turn an error result (from a ResultMessage or a ResultError) into advice."""
    if stop_reason == "refusal":
        return f"Claude declined to answer this question. {detail}"
    if terminal_reason == "api_error" or api_error_status:
        status = f" (HTTP {api_error_status})" if api_error_status else ""
        return f"The API request failed{status}: {detail}"
    if subtype == "error_max_budget_usd":
        return f"Stopped at the ${budget:.2f} budget. {budget_hint}"
    if subtype == "error_max_turns":
        return f"Stopped at the turn limit: {detail}"
    return f"The turn ended with an error ({terminal_reason or subtype}): {detail}"


def report_error_result(result: TurnResult, budget: float, **hint: str) -> None:
    print_error(
        explain_failure(
            subtype=result.subtype,
            stop_reason=result.stop_reason,
            terminal_reason=result.terminal_reason,
            api_error_status=result.api_error_status,
            detail=result.answer,
            budget=budget,
            **hint,
        )
    )


def describe_sdk_error(e: ClaudeSDKError, *, budget: float, **hint: str) -> str:
    """Explain an exception raised by the Agent SDK (used by the CLI and the web app)."""
    if isinstance(e, CLINotFoundError):
        return (
            "Claude Code was not found. Reinstall the SDK with: "
            "pip install --force-reinstall claude-agent-sdk"
        )
    # ResultError subclasses ProcessError, so it must be checked first.
    if isinstance(e, ResultError):
        data = e.data or {}
        return explain_failure(
            subtype=e.subtype,
            stop_reason=data.get("stop_reason"),
            terminal_reason=e.terminal_reason,
            api_error_status=e.api_error_status,
            detail=str(e),
            budget=budget,
            **hint,
        )
    if isinstance(e, ProcessError):
        detail = f"\n{e.stderr}" if e.stderr else ""
        return f"The Claude Code process failed (exit code {e.exit_code}).{detail}"
    if isinstance(e, CLIJSONDecodeError):
        return f"Could not read a message from Claude Code: {e}"
    return f"Agent SDK error: {e}"


def report_sdk_error(
    e: ClaudeSDKError, *, budget: float, resume: str | None = None, **hint: str
) -> None:
    """Print an explanation of an exception raised by the Agent SDK."""
    print_error(describe_sdk_error(e, budget=budget, **hint))
    if resume and isinstance(e, ResultError):
        print("Check the session ID with: python main.py --sessions", file=sys.stderr)


# --- Running conversations --------------------------------------------------


def print_saved_folder(folder: Path) -> None:
    papers = sorted((folder / "papers").glob("*.pdf"))
    print(f"Saved to {_rel(folder)}/ (answer.md, {len(papers)} paper(s))")
    for pdf in papers:
        print(f"  - {pdf.name}")
    print()


async def chat_loop(convo: ResearchConversation, args: argparse.Namespace, opener: str | None) -> int:
    """Read questions from the keyboard and send each into the same conversation."""
    print(CHAT_HELP)
    print()
    pending = opener
    while True:
        if pending is None:
            try:
                line = await asyncio.to_thread(input, "You> ")
            except EOFError:
                print()
                return 0
            pending = line.strip()
        question, pending = pending, None
        if not question:
            continue
        command = question.lower()
        if command in ("/exit", "/quit"):
            return 0
        if command == "/help":
            print(CHAT_HELP)
            continue
        if command == "/session":
            print(f"Session ID: {convo.session_id or '(assigned after the first answer)'}")
            continue
        if command == "/cost":
            print(f"Cost this run: ${convo.total_cost_usd:.4f} over {len(convo.turns)} question(s)")
            continue
        if command == "/context":
            usage = await convo.context_usage()
            print(
                f"Context in use: {usage.get('totalTokens', '?')} of "
                f"{usage.get('maxTokens', '?')} tokens ({usage.get('percentage', 0):.1f}%)"
            )
            continue
        if command.startswith("/"):
            print("Unknown command. Type /help for the list.")
            continue

        print("\nClaude>")
        result, folder = await ask_in_folder(convo, question)
        print_turn_footer(result)
        print_saved_folder(folder)
        if result.is_error:
            report_error_result(result, args.budget)
            return 1


async def run_scripted(convo: ResearchConversation, turns: list[str], args: argparse.Namespace) -> int:
    """Send each turn in order into the same conversation."""
    for i, question in enumerate(turns, 1):
        label = f"Turn {i} of {len(turns)}" if len(turns) > 1 else "Question"
        print_question(question, label=label)
        result, folder = await ask_in_folder(convo, question)
        print_turn_footer(result)
        print_saved_folder(folder)
        if result.is_error:
            report_error_result(result, args.budget)
            return 1
    return 0


async def run_conversation(
    args: argparse.Namespace,
    effort: str,
    *,
    turns: list[str],
    title: str | None,
    interactive: bool = False,
    resume: str | None = None,
) -> tuple[int, float]:
    """Open one conversation, run it, and report what happened.

    Returns the exit code and the cost of this run.
    """
    convo = ResearchConversation(
        effort=effort,
        max_budget_usd=args.budget,
        stream=not args.no_stream,
        show_thinking=args.show_thinking,
        resume=resume,
        fork=args.fork,
    )
    print_banner(convo, title=title, effort=effort, budget=args.budget)
    code = 1
    try:
        async with convo:
            if interactive:
                code = await chat_loop(convo, args, opener=turns[0] if turns else None)
            else:
                code = await run_scripted(convo, turns, args)
    except ClaudeSDKError as e:
        report_sdk_error(e, budget=args.budget, resume=resume)
    finally:
        print_session_summary(convo)
    return code, convo.total_cost_usd


async def run_many(args: argparse.Namespace, effort: str, jobs: list[tuple[str, list[str]]]) -> int:
    """Run several conversations one after another, each with its own memory."""
    codes, total = [], 0.0
    for title, turns in jobs:
        code, cost = await run_conversation(args, effort, turns=turns, title=title)
        codes.append(code)
        total += cost
        print()
    if len(jobs) > 1:
        done = sum(1 for c in codes if c == 0)
        print(f"Finished {done} of {len(jobs)} conversations. Total cost: ${total:.4f}")
    return 0 if all(c == 0 for c in codes) else 1


# --- Autonomous research ----------------------------------------------------

INTAKE_INTRO = """\
STEP ONE: the research brief

The agent works through this brief on its own and asks you nothing during the
run. Only Topic and Goal are required:
  Topic: a focused subject to investigate.
  Goal: what you want the research to explain, decide or produce.

Example:
  Topic: How the body absorbs oral iron supplements, especially in women.
  Goal: Explain what affects absorption and summarize the evidence for a
        non-specialist reader.

Research questions are optional; the agent can derive them from the goal.
Other blank fields use the defaults shown in [brackets]."""


class IntakeAborted(Exception):
    """The intake form was ended before a required answer was given."""


def _ask(prompt: str, *, default: str = "", required: bool = False) -> str:
    """One line of input. Blank keeps the default (returned as "", so the brief records it)."""
    hint = f"\n  [{textwrap.shorten(default, WIDTH - 4)}]" if default else ""
    while True:
        try:
            value = input(f"\n{prompt}{hint}\n> ").strip()
        except EOFError:
            value = ""
            if required:
                raise IntakeAborted(f"No answer for: {prompt}") from None
            return ""
        if value or not required:
            return value
        print("  This one is required.")


def _ask_list(prompt: str, *, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Several lines of input, ended by an empty line."""
    print(f"\n{prompt}\n  One per line; press Enter on an empty line to finish.")
    if default:
        print("  [Default if you enter none:]")
        for item in default:
            print(textwrap.fill(item, WIDTH, initial_indent="   - ", subsequent_indent="     "))
    items = []
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            break
        items.append(line)
    return tuple(items)


def intake_brief(depth_override: str | None) -> ResearchBrief:
    """Step one: collect a complete research brief before the agent starts."""
    print(INTAKE_INTRO)
    topic = _ask("1. Topic: what should be researched?", required=True)
    goal = _ask(
        "2. Goal: what should the research achieve, decide or recommend?", required=True
    )
    questions = _ask_list(
        "3. Research questions the report must answer (optional; the agent derives them if blank)"
    )
    audience = _ask("4. Audience: who will read the report?", default=DEFAULTS["audience"])
    scope = _ask(
        "5. Scope: time window, places, what to include or exclude?", default=DEFAULTS["scope"]
    )
    deliverable = _ask(
        "6. Deliverable: format, length and sections?", default=DEFAULTS["deliverable"]
    )
    criteria = _ask_list(
        "7. Success criteria: how will you judge that the goal was met?",
        default=DEFAULTS["success_criteria"],
    )
    depth = depth_override
    if depth is None:
        while True:
            options = ", ".join(
                f"{p.name} ({p.max_searches} searches, ${p.budget_usd:.0f})" for p in DEPTHS.values()
            )
            depth = _ask(f"8. Depth: {options}", default=DEFAULT_DEPTH) or DEFAULT_DEPTH
            if depth in DEPTHS:
                break
            print(f"  Choose one of: {', '.join(DEPTHS)}.")
    preset = DEPTHS[depth]
    while True:
        answer = _ask(
            "9. Minimum number of distinct sources to cite", default=str(preset.min_sources)
        )
        if not answer:
            min_sources = None
            break
        if answer.isdigit() and int(answer) > 0:
            min_sources = int(answer)
            break
        print("  Enter a whole number above 0, or press Enter for the default.")
    return ResearchBrief(
        topic=topic,
        goal=goal,
        questions=questions,
        audience=audience,
        scope=scope,
        deliverable=deliverable,
        success_criteria=criteria,
        min_sources=min_sources,
        depth=depth,
        title=textwrap.shorten(topic, 70, placeholder="..."),
    )


def confirm(prompt: str) -> bool:
    try:
        return input(f"{prompt} [Y/n] ").strip().lower() in ("", "y", "yes")
    except EOFError:
        return False


def print_brief_preview(brief: ResearchBrief, args: argparse.Namespace) -> None:
    preset = brief.preset(args.depth)
    budget = args.budget or preset.budget_usd
    print("=" * WIDTH)
    print(f"Research brief: {brief.display_title}")
    print(
        f"Depth: {preset.name} | budget: ${budget:.2f} | model: {MODEL} | "
        f"effort: {args.effort or DEFAULT_EFFORT}"
    )
    print("This is exactly what the agent receives at the start of the run:")
    print("=" * WIDTH)
    print(render_brief(brief, preset))
    print("=" * WIDTH)


def print_research_banner(run: AutonomousRun, effort: str) -> None:
    preset = run.preset
    print("=" * WIDTH)
    print(f"Autonomous research: {run.brief.display_title}")
    if run.brief.field:
        print(f"Field: {run.brief.field}")
    print(
        f"Depth: {preset.name}: up to {preset.max_searches} searches and "
        f"{preset.max_paper_reads} papers read; at least {run.min_sources} sources"
    )
    print(f"Budget: ${run.budget_usd:.2f} | model: {MODEL} | effort: {effort}")
    print("The agent works on its own and asks no questions. Press Ctrl+C to stop it.")
    print(f"Run folder: {_rel(run.run_dir)}  (downloaded papers go to its papers/)")
    print("=" * WIDTH)


def _rel(path: Path) -> str:
    try:
        return path.relative_to(Path(__file__).resolve().parent).as_posix()
    except ValueError:
        return str(path)


def print_research_summary(outcome: RunOutcome) -> None:
    run = outcome.run
    if run.report_path and run.report_path.exists():
        print("\n" + "=" * WIDTH)
        print("REPORT")
        print("=" * WIDTH)
        print(run.report_path.read_text(encoding="utf-8"))
    if outcome.error:
        report_error_result(
            outcome.error,
            run.budget_usd,
            budget_hint="Raise it with --budget, or choose a lighter --depth.",
        )
    met = sum(1 for c in run.criteria if c.get("met"))
    minutes, seconds = divmod(int(outcome.duration_s), 60)
    print("=" * WIDTH)
    if run.submitted:
        print(f"Research run finished: report accepted, status {run.status}")
        print(f"Report: {_rel(run.report_path)}")
        print(f"Success criteria met (agent's check): {met} of {len(run.criteria)}")
    else:
        print(f"Research run ended without an accepted report: {outcome.stopped_reason}")
        print("The agent's last message is saved in run.json (final_message).")
    print(
        f"Sources cited: {run.cited_sources} | searches: {run.research.searches}/"
        f"{run.preset.max_searches} | papers read: {len(run.research.papers_read)}/"
        f"{run.preset.max_paper_reads} | PDFs saved: {len(run.research.saved_pdfs)}"
    )
    print(
        f"Rounds: {len(outcome.turns)} (continuation messages: {run.continuations}) | "
        f"time: {minutes}m {seconds:02d}s | cost: ${outcome.cost_usd:.2f} of ${run.budget_usd:.2f}"
    )
    print(
        f"Run folder: {_rel(run.run_dir)}  (brief.json, prompt.md, plan.md, report.md, "
        "run.json, papers/)"
    )
    print(f"Run this brief again:  python main.py --brief-file {_rel(run.run_dir / 'brief.json')}")
    print("=" * WIDTH)


async def run_research(args: argparse.Namespace, brief: ResearchBrief) -> int:
    """Run the autonomous agent on a brief and report the outcome."""
    effort = args.effort or DEFAULT_EFFORT
    run = prepare_run(brief, depth=args.depth, budget_usd=args.budget)
    print_research_banner(run, effort)
    try:
        outcome = await execute_run(
            run, effort=effort, stream=not args.no_stream, show_thinking=args.show_thinking
        )
    except ClaudeSDKError as e:
        report_sdk_error(
            e,
            budget=run.budget_usd,
            budget_hint="Raise it with --budget, or choose a lighter --depth.",
        )
        print(f"Run folder (plan and run.json): {_rel(run.run_dir)}", file=sys.stderr)
        return 1
    print_research_summary(outcome)
    return 0 if run.submitted and run.status == "complete" else 1


def research_main(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Autonomous research: get the brief (step one), then run it unattended."""
    try:
        if args.research:
            brief = intake_brief(args.depth)
        elif args.brief is not None:
            brief = get_brief(args.brief)
        else:
            brief = load_brief(args.brief_file)
    except KeyError as e:
        parser.error(str(e.args[0]))
    except (BriefError, IntakeAborted) as e:
        print_error(str(e))
        return 2

    print_brief_preview(brief, args)
    if args.dry_run:
        print("Dry run: nothing was sent to Claude.")
        return 0
    if not has_credentials():
        print(CREDENTIALS_HELP, file=sys.stderr)
        return 2
    if not os.environ.get("TAVILY_API_KEY", "").strip():
        print(
            "[note] TAVILY_API_KEY is not set: web_search will use Tavily's keyless mode, "
            "whose rate limit an autonomous run will probably exceed.",
            file=sys.stderr,
        )
    if args.research and not confirm("\nStart the autonomous run?"):
        print("Not started.")
        return 0
    try:
        return asyncio.run(run_research(args, brief))
    except KeyboardInterrupt:
        print("\nInterrupted. The plan so far is in the run folder.", file=sys.stderr)
        return 130


def main(argv: list[str] | None = None) -> int:
    load_environment()

    parser, args = parse_args(argv)
    research_modes = [args.research, args.brief is not None, args.brief_file is not None]
    if any(research_modes):
        chat_options = [
            args.chat, args.conversation is not None, args.example is not None, args.all,
            args.demo_memory, args.list, args.sessions, args.question is not None,
            args.resume is not None, args.fork,
        ]
        if sum(research_modes) > 1 or any(chat_options):
            parser.error("choose one of --research, --brief or --brief-file, without chat options")
        return research_main(parser, args)
    if args.depth or args.dry_run:
        parser.error("--depth and --dry-run work with --research, --brief or --brief-file")
    args.budget = args.budget or DEFAULT_MAX_BUDGET_USD

    modes = [
        args.chat,
        args.conversation is not None,
        args.example is not None,
        args.all,
        args.demo_memory,
        args.list,
        args.sessions,
    ]
    if sum(modes) > 1:
        parser.error(
            "choose one of: --chat, --conversation, --example, --all, --demo-memory, "
            "--list or --sessions"
        )
    if args.question is not None and any(modes) and not args.chat:
        parser.error("a question can only be combined with --chat (as its first message)")
    if args.fork and not args.resume:
        parser.error("--fork needs --resume SESSION_ID")
    if args.resume and (args.example is not None or args.all or args.demo_memory):
        parser.error("--resume works with a question, --chat or --conversation")

    if args.sessions:
        print_sessions()
        return 0
    if args.list or not (any(modes) or args.question is not None or args.resume):
        print_examples()
        return 0

    if not has_credentials():
        print(CREDENTIALS_HELP, file=sys.stderr)
        return 2
    if not os.environ.get("TAVILY_API_KEY", "").strip():
        print(
            "[note] TAVILY_API_KEY is not set, so web_search uses Tavily's rate-limited\n"
            "       keyless mode. Add a key to .env (https://app.tavily.com) for regular use.\n",
            file=sys.stderr,
        )

    effort = args.effort or DEFAULT_EFFORT
    opener = [args.question] if args.question is not None else []

    try:
        if args.chat or (args.resume and not opener and args.conversation is None):
            coro = run_conversation(
                args, effort, turns=opener, title="Research chat", interactive=True, resume=args.resume
            )
            exit_code = asyncio.run(coro)[0]
        elif args.conversation is not None:
            try:
                convo = get_conversation(args.conversation)
            except KeyError as e:
                parser.error(str(e.args[0]))
            title = f"Conversation {convo.id}: {convo.title}"
            exit_code = asyncio.run(
                run_conversation(args, effort, turns=list(convo.turns), title=title, resume=args.resume)
            )[0]
        elif args.demo_memory:
            effort = args.effort or "low"
            print(
                "Memory demo: two questions sent through one ClaudeSDKClient, so they share\n"
                "a session and the second can see the first.\n"
            )
            exit_code = asyncio.run(
                run_conversation(args, effort, turns=list(MEMORY_DEMO), title="Memory demo")
            )[0]
            print(
                "Both questions went into the same session, so Claude could answer the second.\n"
                "In step 1 (one query() per question) it could not."
            )
        elif args.example is not None:
            try:
                example = get_example(args.example)
            except KeyError as e:
                parser.error(str(e.args[0]))
            title = f"Example {example.id} [{example.kind}]: {example.title}"
            exit_code = asyncio.run(run_many(args, effort, [(title, [example.prompt])]))
        elif args.all:
            jobs = [
                (f"Example {ex.id} of {len(EXAMPLES)} [{ex.kind}]: {ex.title}", [ex.prompt])
                for ex in EXAMPLES
            ]
            exit_code = asyncio.run(run_many(args, effort, jobs))
        else:
            exit_code = asyncio.run(
                run_conversation(args, effort, turns=opener, title=None, resume=args.resume)
            )[0]
    except KeyboardInterrupt:
        print("\nInterrupted. Run python main.py --sessions to find and resume the conversation.", file=sys.stderr)
        return 130
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
