"""
Step 4: the autonomous research agent.

It takes a research brief (research_briefs.py) on a topic from any field and
works through it alone: it plans, searches, downloads and reads papers, and
writes the report the brief asks for, without asking the user anything.

How it gets to the goal without asking questions:

1. No way to ask. Claude Code's built-in tools (AskUserQuestion included) stay
   off, and the system prompt says no one can answer during the run.
2. An explicit finish line. A run is finished only when the ``submit_report``
   tool accepts a report.
3. A continuation loop. If a turn ends without an accepted report, the run
   sends a message saying no one will answer and to keep going, a set number of
   times, with the last one telling it to wrap up.
4. A goal check. ``submit_report`` rejects a report that cites URLs the tools
   never returned, leaves plan steps open, marks a success criterion unmet or
   cites too few sources, and the agent fixes it and resubmits. A report with
   status "incomplete" and reasons is accepted, so an unreachable goal still
   ends in an honest report.
5. Limits. The depth preset caps searches and paper reads (the tools enforce
   them), and the run has a hard cost budget and a turn cap.

Each run gets its own folder, research_runs/<date>-<topic>/ (see
research_library.py): brief.json, prompt.md, plan.md, report.md and run.json,
and papers/ with the PDFs downloaded during the run.

Progress is printed to the terminal. The web interface instead passes a
listener (tool activity, plan updates) and ``on_text`` (the agent's text) and
turns printing off with ``echo=False``.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from claude_agent_sdk import ToolAnnotations, create_sdk_mcp_server, tool

from research_agent import DEFAULT_EFFORT, Effort, ResearchConversation, TextSink, TurnResult
from research_briefs import DepthPreset, ResearchBrief, brief_to_dict, render_brief
from research_library import LIBRARY_DIR, claim_folder, new_folder, release_folder
from research_tools import (
    PROJECT_DIR,
    EventListener,
    ResearchState,
    _text,
    find_urls,
    normalize_url,
)

RUNS_DIR = LIBRARY_DIR
AUTONOMY_SERVER = "autonomy"
AUTONOMY_TOOL_NAMES = [f"mcp__{AUTONOMY_SERVER}__{n}" for n in ("update_plan", "submit_report")]
# Safety cap on model turns (tool-use rounds); the depth limits and the budget
# normally end a run long before this.
MAX_AGENT_TURNS = 120
# Messages sent when a turn ends without an accepted report; the last one asks
# the agent to wrap up.
MAX_CONTINUATIONS = 3

AUTONOMOUS_SYSTEM_PROMPT = """\
You are an autonomous research analyst. You receive a research brief on a topic
from any field, and you carry out the whole research project on your own: plan
it, find and read the evidence, and deliver the report the brief asks for.

Working autonomously
- No one is available to answer questions during the run. Never ask the user
  anything and never wait for confirmation. When something is ambiguous, choose
  the most reasonable interpretation, carry on, and list the choice in the
  report's "Assumptions" section.
- Keep working until submit_report accepts your report. Do not stop to give
  progress updates or to offer options.
- The run has limits on searches and paper reads, and a cost budget. Spend them
  where they matter most, and leave room to write the report.

How to work
1. Plan. Read the brief, then call update_plan with 3-8 steps: one per research
   question (work out the questions if the brief gives none), plus a final step
   for writing the report.
2. Search. Use web_search with focused, varied queries: different terms, the
   names of methods, authors or organizations you discover, and the brief's
   time window. Look for systematic reviews, meta-analyses, surveys, official
   statistics and landmark studies, then recent primary work.
3. Collect papers. Whenever a search reports PDFs, call download_pdfs (with no
   arguments it saves every PDF found so far) before you move on: the user
   keeps these papers in this run's folder. Then use read_pdf on the most important papers, up to the
   run's reading limit, whenever the excerpts don't give the methods, numbers or
   caveats you need. Read only the pages you need (abstract, results,
   discussion).
4. Weigh the evidence. Cross-check key claims across sources. Note the kind and
   strength of each source (guideline, systematic review, trial, observational
   study, preprint, agency report, industry data) and where sources disagree.
5. Track progress. Call update_plan as steps are done. Drop a step only with a
   reason, such as no credible evidence existing.
6. Stop researching when every question is answered with adequate evidence, or
   when further searching stops adding anything new.
7. Write the report in the format the brief's Deliverable asks for, for the
   brief's audience. Always include: the bottom line first; findings for each
   research question; how strong the evidence is; disagreements and open
   questions; Assumptions; Limitations; and a numbered list of sources with
   their URLs.
8. Check the report against every success criterion, then call submit_report.
   If it is rejected, fix what it lists and submit again. Once it is accepted,
   end with a two- or three-sentence summary of the findings.

Evidence and citations
- Cite only URLs that appeared in tool results during this run, written as the
  tools gave them. submit_report rejects any other URL.
- Never invent sources, titles, authors, numbers or quotes. Give a number only
  with its source, its year and the group or setting it applies to.
- Flag preprints and other sources that are not peer reviewed.
- If a tool fails or a limit is reached, continue with what you have, and say in
  the Limitations section what that left uncertain.
- For medical, legal or financial topics, say that the report is information,
  not professional advice.
"""

CONTINUE_PROMPT = """\
No report has been accepted yet, so the research run is not finished. No one
can answer questions during the run: if you stopped to ask something or to offer
options, choose the most reasonable option yourself, note it under Assumptions,
and keep going. Continue from where you are in your plan, then write the report
and call submit_report."""

WRAP_UP_PROMPT = """\
This is the last round of the run. Stop researching now. Write the best report
you can from the evidence you have already gathered and call submit_report. If
some goals could not be met, submit it with status "incomplete" and say why."""

PLAN_STATUSES = ("pending", "in_progress", "done", "dropped")
_MARKS = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]", "dropped": "[-]"}


@dataclass
class PlanStep:
    step: str
    status: str
    note: str = ""


@dataclass
class AutonomousRun:
    """Everything about one run: its brief, limits, plan and report."""

    brief: ResearchBrief
    preset: DepthPreset
    budget_usd: float
    run_dir: Path
    research: ResearchState
    min_sources: int
    plan: list[PlanStep] = field(default_factory=list)
    submitted: bool = False
    status: str = "not submitted"
    title: str | None = None
    report_path: Path | None = None
    criteria: list[dict[str, Any]] = field(default_factory=list)
    cited_sources: int = 0
    submissions: int = 0
    rejections: int = 0
    continuations: int = 0


@dataclass
class RunOutcome:
    run: AutonomousRun
    stopped_reason: str = ""
    session_id: str | None = None
    turns: list[TurnResult] = field(default_factory=list)
    cost_usd: float = 0.0
    duration_s: float = 0.0
    error: TurnResult | None = None


def _rel(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return str(path)


# --- update_plan --------------------------------------------------------------

UPDATE_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "minItems": 1,
            "maxItems": 12,
            "description": "The whole plan, in order. Each call replaces the previous plan.",
            "items": {
                "type": "object",
                "properties": {
                    "step": {"type": "string", "description": "What this step finds out or produces."},
                    "status": {"type": "string", "enum": list(PLAN_STATUSES)},
                    "note": {
                        "type": "string",
                        "description": "Optional: progress so far, or why the step was dropped.",
                    },
                },
                "required": ["step", "status"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["steps"],
    "additionalProperties": False,
}


def _plan_markdown(run: AutonomousRun) -> str:
    lines = [f"# Plan: {run.brief.display_title}", ""]
    for s in run.plan:
        note = f" - {s.note}" if s.note else ""
        lines.append(f"- {_MARKS[s.status]} {s.step}{note}")
    lines += ["", f"Limits used: {run.research.usage()}."]
    return "\n".join(lines) + "\n"


def _print_plan(run: AutonomousRun) -> None:
    done = sum(1 for s in run.plan if s.status in ("done", "dropped"))
    out = [f"\n  [plan: {done} of {len(run.plan)} steps finished | {run.research.usage()}]"]
    out += [f"    {_MARKS[s.status]} {s.step}" for s in run.plan]
    sys.stdout.write("\n".join(out) + "\n")
    sys.stdout.flush()


def _make_update_plan(run: AutonomousRun):
    @tool(
        "update_plan",
        "Record or update the research plan: the steps (usually one per research question, "
        "plus writing the report) and the status of each. Call it at the start and whenever "
        "a step's status changes. Returns progress and how much of the run's limits is used.",
        UPDATE_PLAN_SCHEMA,
    )
    async def update_plan(args: dict[str, Any]) -> dict[str, Any]:
        run.plan = [
            PlanStep(
                step=s["step"].strip(),
                status=s["status"],
                note=(s.get("note") or "").strip(),
            )
            for s in args["steps"]
        ]
        (run.run_dir / "plan.md").write_text(_plan_markdown(run), encoding="utf-8")
        if run.research.echo:
            _print_plan(run)
        counts = {status: sum(1 for s in run.plan if s.status == status) for status in PLAN_STATUSES}
        finished = counts["done"] + counts["dropped"]
        run.research.notify("plan", f"plan updated: {finished} of {len(run.plan)} steps finished")
        return _text(
            f"Plan saved: {counts['done']} done, {counts['in_progress']} in progress, "
            f"{counts['pending']} pending, {counts['dropped']} dropped. "
            f"Limits used: {run.research.usage()}."
        )

    return update_plan


# --- submit_report ------------------------------------------------------------

SUBMIT_REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "description": "The report's title."},
        "report_markdown": {
            "type": "string",
            "description": "The complete report in Markdown, including the numbered sources.",
        },
        "status": {
            "type": "string",
            "enum": ["complete", "incomplete"],
            "description": (
                "'complete' if the goal and every success criterion are met; 'incomplete' if "
                "some could not be met, explained in the report."
            ),
        },
        "criteria": {
            "type": "array",
            "minItems": 1,
            "description": "Your check of each success criterion in the brief.",
            "items": {
                "type": "object",
                "properties": {
                    "criterion": {"type": "string"},
                    "met": {"type": "boolean"},
                    "how": {
                        "type": "string",
                        "description": "Where the report meets it, or why it could not be met.",
                    },
                },
                "required": ["criterion", "met", "how"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["title", "report_markdown", "status", "criteria"],
    "additionalProperties": False,
}


def check_report(run: AutonomousRun, report: str, status: str, criteria: list[dict[str, Any]]) -> tuple[list[str], int]:
    """The goal check. Returns the problems found and the number of distinct sources cited."""
    problems: list[str] = []
    cited: dict[str, str] = {}
    for url in find_urls(report):
        cited.setdefault(normalize_url(url), url)
    unseen = [url for url in cited.values() if not run.research.has_seen(url)]
    sources = len(cited) - len(unseen)
    if unseen:
        problems.append(
            "These URLs did not appear in any tool result during this run, so they can't be "
            "verified. Replace each with the URL a tool returned for that source, or remove it:\n"
            + "\n".join(f"    {u}" for u in unseen)
        )
    if status == "complete":
        open_steps = [s.step for s in run.plan if s.status in ("pending", "in_progress")]
        if open_steps:
            problems.append(
                "These plan steps are not finished. Finish them, or call update_plan to mark "
                "them dropped with a reason:\n" + "\n".join(f"    {s}" for s in open_steps)
            )
        unmet = [c["criterion"] for c in criteria if not c.get("met")]
        if unmet:
            problems.append(
                "The status is 'complete' but these success criteria are marked unmet. Meet "
                "them, or submit with status 'incomplete' and explain why:\n"
                + "\n".join(f"    {c}" for c in unmet)
            )
        if sources < run.min_sources:
            problems.append(
                f"The report cites {sources} distinct source(s) found in this run; the brief "
                f"requires at least {run.min_sources}. Find and cite more, or submit with status "
                "'incomplete' and explain why."
            )
    return problems, sources


def _run_details(run: AutonomousRun, status: str) -> str:
    preset = run.preset
    lines = [
        "",
        "---",
        "",
        "## Run details",
        "",
        "_Added automatically by the research run, not written by the agent._",
        "",
        f"- Date: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Status: {status}",
        f"- Depth: {preset.name} (limits: {preset.max_searches} searches, "
        f"{preset.max_paper_reads} papers read)",
        f"- Used: {run.research.usage()}",
    ]
    saved = run.research.saved_pdfs
    if saved:
        lines.append(f"- PDFs saved to `{_rel(run.research.papers_dir)}/`:")
        lines += [f"  - `{p.saved_as.name}` from {p.url}" for p in saved if p.saved_as]
    return "\n".join(lines) + "\n"


def _make_submit_report(run: AutonomousRun):
    @tool(
        "submit_report",
        "Submit the finished report. This is the only way to finish the run. The report is "
        "checked first: every URL it cites must have appeared in a tool result during this "
        "run, and with status 'complete' all plan steps must be done or dropped, every success "
        "criterion met, and enough distinct sources cited. If the check fails, nothing is "
        "saved and the problems are listed: fix them and submit again.",
        SUBMIT_REPORT_SCHEMA,
    )
    async def submit_report(args: dict[str, Any]) -> dict[str, Any]:
        report = args["report_markdown"].strip()
        status = args["status"]
        criteria = args["criteria"]
        run.submissions += 1
        problems, sources = check_report(run, report, status, criteria)
        if problems:
            run.rejections += 1
            run.research.log(f"report not accepted: {len(problems)} problem(s) to fix", "warning")
            return _text(
                "The report was not accepted:\n- "
                + "\n- ".join(problems)
                + "\nFix these and call submit_report again.",
                error=True,
            )

        path = run.run_dir / "report.md"
        path.write_text(report + "\n" + _run_details(run, status), encoding="utf-8")
        run.submitted = True
        run.status = status
        run.title = args["title"].strip()
        run.report_path = path
        run.criteria = criteria
        run.cited_sources = sources
        run.research.log(f"report accepted ({status}, {sources} sources): {_rel(path)}", "report")
        return _text(
            f"Report accepted and saved to {_rel(path)}. The run is finished: end with a two- "
            "or three-sentence summary of the findings."
        )

    return submit_report


def build_autonomy_server(run: AutonomousRun):
    return create_sdk_mcp_server(
        name=AUTONOMY_SERVER,
        version="1.0.0",
        tools=[_make_update_plan(run), _make_submit_report(run)],
    )


# --- Running ------------------------------------------------------------------


def prepare_run(
    brief: ResearchBrief,
    *,
    depth: str | None = None,
    budget_usd: float | None = None,
    listener: EventListener | None = None,
    echo: bool = True,
) -> AutonomousRun:
    """Create the run folder, save the brief and set up the run's limits.

    The run's PDFs go to the folder's papers/. ``listener`` receives the tool
    activity; ``echo=False`` stops the run printing to the terminal.
    """
    preset = brief.preset(depth)
    brief = replace(brief, depth=preset.name)  # record the depth actually used
    run_dir = new_folder(brief.display_title)
    (run_dir / "brief.json").write_text(
        json.dumps(brief_to_dict(brief), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return AutonomousRun(
        brief=brief,
        preset=preset,
        budget_usd=budget_usd or preset.budget_usd,
        run_dir=run_dir,
        research=ResearchState(
            max_searches=preset.max_searches,
            max_paper_reads=preset.max_paper_reads,
            papers_dir=run_dir / "papers",
            listener=listener,
            echo=echo,
        ),
        min_sources=brief.required_sources(preset),
    )


def _write_run_record(outcome: RunOutcome) -> None:
    run = outcome.run
    error = outcome.error
    record = {
        "title": run.title or run.brief.display_title,
        "status": run.status,
        "stopped_reason": outcome.stopped_reason,
        "report": run.report_path.name if run.report_path else None,
        "session_id": outcome.session_id,
        "depth": run.preset.name,
        "limits": {
            "max_searches": run.preset.max_searches,
            "max_paper_reads": run.preset.max_paper_reads,
            "min_sources": run.min_sources,
            "budget_usd": run.budget_usd,
        },
        "cost_usd": round(outcome.cost_usd, 4),
        "duration_s": round(outcome.duration_s, 1),
        "rounds": [
            {"num_turns": t.num_turns, "subtype": t.subtype, "cost_usd": t.turn_cost_usd}
            for t in outcome.turns
        ],
        "continuations": run.continuations,
        "searches": run.research.searches,
        "papers_read": sorted(run.research.papers_read),
        "papers_dir": _rel(run.research.papers_dir),
        "pdfs_saved": [
            {"file": p.saved_as.name, "title": p.title, "url": p.url}
            for p in run.research.saved_pdfs
            if p.saved_as
        ],
        "submissions": run.submissions,
        "rejections": run.rejections,
        "cited_sources": run.cited_sources,
        "criteria": run.criteria,
        "final_message": outcome.turns[-1].answer if outcome.turns else None,
        "error": (
            {"subtype": error.subtype, "terminal_reason": error.terminal_reason, "detail": error.answer}
            if error
            else None
        ),
    }
    (run.run_dir / "run.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


async def execute_run(
    run: AutonomousRun,
    *,
    effort: Effort = DEFAULT_EFFORT,
    stream: bool = True,
    show_thinking: bool = False,
    on_text: TextSink | None = None,
) -> RunOutcome:
    """Run the agent on the brief until a report is accepted or the run must stop.

    SDK exceptions propagate to the caller, and so does cancellation (Ctrl+C,
    or Stop in the web interface); run.json is written either way.
    """
    prompt = render_brief(run.brief, run.preset)
    (run.run_dir / "prompt.md").write_text(prompt + "\n", encoding="utf-8")
    convo = ResearchConversation(
        effort=effort,
        max_budget_usd=run.budget_usd,
        stream=stream,
        show_thinking=show_thinking,
        research_state=run.research,
        system_prompt=AUTONOMOUS_SYSTEM_PROMPT,
        extra_servers={AUTONOMY_SERVER: build_autonomy_server(run)},
        extra_allowed_tools=AUTONOMY_TOOL_NAMES,
        max_turns=MAX_AGENT_TURNS,
        on_text=on_text,
        echo=run.research.echo,
    )
    outcome = RunOutcome(run=run)
    started = time.monotonic()
    claim_folder(run.run_dir)  # marks the run as running for the library (and other processes)
    try:
        async with convo:
            message = prompt
            for round_no in range(MAX_CONTINUATIONS + 1):
                if round_no:
                    run.continuations += 1
                    kind = "wrap-up" if round_no == MAX_CONTINUATIONS else "continue"
                    run.research.log(
                        f"no report yet: sending {kind} message "
                        f"({round_no} of {MAX_CONTINUATIONS})",
                        "round",
                    )
                result = await convo.ask(message)
                outcome.turns.append(result)
                cost = f"${result.turn_cost_usd:.2f}" if result.turn_cost_usd is not None else "n/a"
                run.research.log(
                    f"round {round_no + 1} ended: {result.num_turns} model turns, "
                    f"{result.duration_ms / 1000:.0f}s, {cost}",
                    "round",
                )
                if result.is_error:
                    outcome.error = result
                    outcome.stopped_reason = f"stopped by an error ({result.subtype})"
                    break
                if run.submitted:
                    outcome.stopped_reason = "report accepted"
                    break
                message = WRAP_UP_PROMPT if round_no + 1 == MAX_CONTINUATIONS else CONTINUE_PROMPT
            else:
                outcome.stopped_reason = (
                    f"no report accepted after {MAX_CONTINUATIONS} continuation messages"
                )
    except asyncio.CancelledError:
        outcome.stopped_reason = "stopped by the user"
        raise
    except Exception as e:
        outcome.stopped_reason = f"stopped by an error ({type(e).__name__}): {e}"
        raise
    finally:
        outcome.session_id = convo.session_id
        outcome.cost_usd = convo.total_cost_usd
        outcome.duration_s = time.monotonic() - started
        if not outcome.stopped_reason:
            outcome.stopped_reason = "stopped early (interrupted, or an SDK error)"
        try:
            _write_run_record(outcome)
        finally:
            release_folder(run.run_dir)
    return outcome
