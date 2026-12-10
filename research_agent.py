"""
The research agent: conversational, with memory and web research tools.

Step 1 called ``query()`` once per question, so every question started a new,
empty session. This step uses ``ClaudeSDKClient`` instead: one client holds one
session open, and every question sent through it lands in the same
conversation. Claude sees all earlier questions and answers, so follow-ups such
as "which of those matters most for her?" work.

Conversations are also saved to disk by Claude Code (under ~/.claude/projects),
so a later run can pick one up again with ``resume=<session id>``, or branch
from it with ``fork_session=True``.

Step 3 adds research tools (see research_tools.py): Tavily web search limited
to credible sources, downloading the PDFs it finds into ./papers, and reading
those PDFs. Claude Code's own built-in tools (shell, files, its web search) stay
off, so web_search is the only way the agent reaches the web.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Any, Literal

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ClaudeSDKError,
    ResultMessage,
    StreamEvent,
    TextBlock,
    ThinkingBlock,
    list_sessions,
)
from claude_agent_sdk.types import SDKSessionInfo

from research_tools import TOOL_NAMES, ResearchState, build_research_server

Effort = Literal["low", "medium", "high", "xhigh", "max"]
# Receives the answer as it streams: (kind, text) with kind "text", "thinking",
# or "break" (empty text) when a new block of answer text starts.
TextSink = Callable[[str, str], None]

MODEL = "claude-opus-5-5"
# Opus 5.5 defaults to "medium" effort; research questions benefit from more depth.
DEFAULT_EFFORT: Effort = "high"
# Safety cap for a whole conversation, not each question: the session's cost
# is a running total. The SDK's estimate can overshoot, so leave headroom.
DEFAULT_MAX_BUDGET_USD = 2.00
# Claude Code saves sessions per working directory (under ~/.claude/projects).
# The agent gets a folder of its own, so its saved conversations are kept apart
# from any Claude Code sessions in this project and can be resumed whatever
# folder you run from. No tool reads or writes this folder.
AGENT_DIR = Path(__file__).resolve().parent / ".agent_sessions"

SYSTEM_PROMPT = """\
You are a careful health research analyst having an ongoing research
conversation about human physiology, nutrition and health with an educated
reader who is not a specialist.

This is a multi-turn conversation. Treat earlier questions and your earlier
answers as shared context:
- Build on what has already been covered instead of repeating it. Refer back
  to it briefly ("the hepcidin mechanism above") when that helps.
- When the reader describes a person or scenario, remember those details and
  apply them in later answers without asking for them again.
- If a follow-up is ambiguous, resolve it from the conversation so far and say
  how you read it. If a new answer corrects or refines an earlier one, say so
  plainly.
- Match the depth to the question: a quick follow-up gets a short answer, a new
  research question gets the full treatment.

For a full research answer:
- Start with a short bottom line (two or three sentences), then the detail
  under clear headings.
- Explain the mechanisms behind a finding, not only the finding itself.
- Give numbers (recommended intakes, absorption rates, reference ranges) where
  they are well established, with units, and say which group they apply to.
- Say how strong the evidence is for each main claim: established consensus,
  consistent research findings, or early or mixed evidence. Point out where
  researchers disagree and where evidence for a particular group, such as
  women, is thin.

Research tools:
- web_search finds recent papers, PDFs and articles from credible sources
  (journals, PubMed/PMC, Cochrane, WHO, NIH and similar). Use it for every web
  search: whenever the reader asks for recent or current research, for sources
  or citations, or when your answer depends on findings that may have changed
  since your training. A quick follow-up about something already discussed
  usually needs no new search.
- After a search returns PDF results, call download_pdfs to save them to the
  reader's papers folder, and tell the reader which files were saved.
- read_pdf extracts a saved paper's text. Read a paper when an excerpt is not
  enough to report its methods or results accurately; read only the pages you
  need.

Citing sources:
- Cite what you found with its title and URL, for example as a numbered list of
  sources at the end, and tie each key claim to its source.
- Cite only URLs that a tool returned in this conversation. For anything you
  state from your own knowledge, name a source only when you are confident it
  exists, and never invent citations, URLs, DOIs or statistics.
- Weigh the sources: say when a finding comes from a preprint, a single small
  study or an animal study rather than a systematic review or guideline. If the
  search finds nothing useful, say so and answer from what you know.

End a full research answer with a short "Limitations" section. When the
conversation touches on personal health decisions such as testing, diet
changes or supplements, add a one-line reminder that this is educational
information, not medical advice, and that those decisions belong with a
clinician. You need not repeat that reminder in every short follow-up.
"""


@dataclass
class TurnResult:
    """The outcome of one question in a conversation, from the SDK's ResultMessage."""

    question: str
    answer: str
    subtype: str
    is_error: bool
    stop_reason: str | None
    terminal_reason: str | None
    api_error_status: int | None
    duration_ms: int
    num_turns: int
    turn_cost_usd: float | None
    session_cost_usd: float | None
    usage: dict[str, Any] | None
    session_id: str


def build_options(
    *,
    effort: Effort = DEFAULT_EFFORT,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    stream: bool = True,
    show_thinking: bool = False,
    resume: str | None = None,
    fork: bool = False,
    research_state: ResearchState | None = None,
    system_prompt: str = SYSTEM_PROMPT,
    extra_servers: dict[str, Any] | None = None,
    extra_allowed_tools: Sequence[str] = (),
    max_turns: int | None = None,
) -> ClaudeAgentOptions:
    """Configure one conversational research session with the research tools.

    ``resume`` reloads a saved conversation by session ID. With ``fork=True``
    the resumed history is copied into a new session, so the original is left
    unchanged and the two can go in different directions.

    ``research_state`` records the PDFs web_search has found, which are the
    only ones download_pdfs may fetch; give each conversation its own.

    The autonomous agent reuses this with its own ``system_prompt``, its extra
    tools (``extra_servers`` plus their names in ``extra_allowed_tools``) and a
    ``max_turns`` safety cap. Chat uses the defaults.
    """
    if fork and not resume:
        raise ValueError("fork=True needs a session ID to resume from.")
    return ClaudeAgentOptions(
        # A plain string replaces Claude Code's default (coding) system prompt.
        system_prompt=system_prompt,
        model=MODEL,
        effort=effort,
        # Thinking is always on for this model, but its text is omitted by
        # default. "summarized" returns a readable summary we can print.
        thinking={"type": "adaptive", "display": "summarized"} if show_thinking else None,
        # No built-in Claude Code tools (shell, files, built-in web search) ...
        tools=[],
        # ... only our research tools, served from this process.
        mcp_servers={"research": build_research_server(research_state), **(extra_servers or {})},
        # Pre-approve our tools. Anything else would need a permission prompt,
        # and "dontAsk" denies it instead of waiting.
        allowed_tools=[*TOOL_NAMES, *extra_allowed_tools],
        permission_mode="dontAsk",
        # Don't load CLAUDE.md or user/project settings, so runs start clean.
        setting_sources=[],
        cwd=AGENT_DIR,
        # Memory across runs: reload an earlier conversation, optionally as a branch.
        resume=resume,
        fork_session=fork,
        # The budget is the safety net for the whole conversation, including
        # searches and paper reading within a turn.
        max_budget_usd=max_budget_usd,
        # Model turns (tool-use rounds) allowed; None means no cap.
        max_turns=max_turns,
        # Yield StreamEvents so each answer can be printed as it is written.
        include_partial_messages=stream,
    )


def _write(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


class _AnswerPrinter:
    """Prints the answer, and optionally Claude's thinking summary, to stdout.

    With ``echo=False`` nothing is printed; the text still goes to ``sink``.
    """

    def __init__(self, show_thinking: bool, *, echo: bool = True, sink: TextSink | None = None) -> None:
        self.show_thinking = show_thinking
        self.in_thinking = False
        self.echo = echo
        self.sink = sink

    def write(self, kind: str, text: str) -> None:
        if not text:
            return
        if self.sink is not None:
            self.sink(kind, text)
        if not self.echo:
            return
        if kind == "thinking":
            if not self.show_thinking:
                return
            if not self.in_thinking:
                _write("\n[thinking summary]\n")
                self.in_thinking = True
        elif self.in_thinking:
            _write("\n\n[answer]\n")
            self.in_thinking = False
        _write(text)

    def handle_stream_event(self, event: dict[str, Any]) -> None:
        """Print text from a raw API stream event (include_partial_messages=True)."""
        if event.get("type") == "content_block_start":
            block = event.get("content_block") or {}
            if block.get("type") == "text" and self.sink is not None:
                self.sink("break", "")
            return
        if event.get("type") != "content_block_delta":
            return
        delta = event.get("delta", {})
        if delta.get("type") == "text_delta":
            self.write("text", delta.get("text", ""))
        elif delta.get("type") == "thinking_delta":
            self.write("thinking", delta.get("thinking", ""))

    def print_message(self, message: AssistantMessage) -> None:
        """Print a complete assistant message (used when streaming is off)."""
        for block in message.content:
            if isinstance(block, ThinkingBlock):
                self.write("thinking", block.thinking)
            elif isinstance(block, TextBlock):
                if self.sink is not None:
                    self.sink("break", "")
                self.write("text", block.text + "\n")


class ResearchConversation:
    """A multi-turn research conversation held in one Claude session.

    Use it as an async context manager and call ``ask()`` once per question::

        async with ResearchConversation() as convo:
            await convo.ask("How is non-heme iron absorbed?")
            await convo.ask("Which of those steps does vitamin C help with?")

    Every ``ask()`` goes to the same session, so Claude remembers the earlier
    questions and answers. The client must be used within the async context
    that opened it (the SDK keeps a background reader task for the session).

    The answer is printed as it streams. ``on_text`` also receives it (the web
    interface shows it live); ``echo=False`` turns the printing off.
    """

    def __init__(
        self,
        *,
        effort: Effort = DEFAULT_EFFORT,
        max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
        stream: bool = True,
        show_thinking: bool = False,
        resume: str | None = None,
        fork: bool = False,
        research_state: ResearchState | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        extra_servers: dict[str, Any] | None = None,
        extra_allowed_tools: Sequence[str] = (),
        max_turns: int | None = None,
        on_text: TextSink | None = None,
        echo: bool = True,
    ) -> None:
        self.stream = stream
        self.show_thinking = show_thinking
        self.on_text = on_text
        self.echo = echo
        self.resumed_from = resume
        self.forked = fork
        # What the research tools found in this conversation (what download_pdfs
        # may fetch, what has been read). A caller may pass its own to share it.
        self.research = research_state or ResearchState()
        self.options = build_options(
            effort=effort,
            max_budget_usd=max_budget_usd,
            stream=stream,
            show_thinking=show_thinking,
            resume=resume,
            fork=fork,
            research_state=self.research,
            system_prompt=system_prompt,
            extra_servers=extra_servers,
            extra_allowed_tools=extra_allowed_tools,
            max_turns=max_turns,
        )
        AGENT_DIR.mkdir(exist_ok=True)
        self._client = ClaudeSDKClient(options=self.options)
        # A resumed (not forked) conversation keeps its ID; otherwise the
        # session ID is only known once the first answer arrives.
        self.session_id: str | None = resume if resume and not fork else None
        self.turns: list[TurnResult] = []
        # The SDK reports a running total for the session; we diff it per turn.
        self._last_session_cost: float = 0.0

    async def __aenter__(self) -> ResearchConversation:
        await self._client.connect()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._client.disconnect()

    @property
    def total_cost_usd(self) -> float:
        """Cost of the questions asked through this object (not earlier runs)."""
        return sum(t.turn_cost_usd or 0.0 for t in self.turns)

    async def ask(self, question: str) -> TurnResult:
        """Send one question into the conversation and stream the answer.

        The answer is printed as it arrives and returned at the end. A result
        that reports an error (for example the budget running out) is returned
        with ``is_error=True``; SDK exceptions such as ResultError are left for
        the caller to handle.
        """
        printer = _AnswerPrinter(self.show_thinking, echo=self.echo, sink=self.on_text)
        final: ResultMessage | None = None

        await self._client.query(question)
        async for message in self._client.receive_response():
            if isinstance(message, StreamEvent):
                printer.handle_stream_event(message.event)
            elif isinstance(message, AssistantMessage):
                if message.error:
                    if self.echo:
                        print(
                            f"\n[warning] Claude reported an error: {message.error}",
                            file=sys.stderr,
                        )
                    self.research.notify("warning", f"Claude reported an error: {message.error}")
                if not self.stream:  # when streaming, the text was already printed
                    printer.print_message(message)
            elif isinstance(message, ResultMessage):
                final = message

        if self.echo:
            _write("\n")
        if final is None:
            raise ClaudeSDKError("The agent finished without sending a result message.")

        # total_cost_usd is a running total for the session, so this turn's
        # cost is the increase since the previous turn.
        session_cost = final.total_cost_usd
        turn_cost = None
        if session_cost is not None:
            turn_cost = max(session_cost - self._last_session_cost, 0.0)
            self._last_session_cost = session_cost

        self.session_id = final.session_id
        result = TurnResult(
            question=question,
            answer=final.result or "",
            subtype=final.subtype,
            is_error=final.is_error,
            stop_reason=final.stop_reason,
            terminal_reason=final.terminal_reason,
            api_error_status=final.api_error_status,
            duration_ms=final.duration_ms,
            num_turns=final.num_turns,
            turn_cost_usd=turn_cost,
            session_cost_usd=session_cost,
            usage=final.usage,
            session_id=final.session_id,
        )
        self.turns.append(result)
        return result

    async def context_usage(self) -> dict[str, Any]:
        """How much of the context window the conversation's memory now fills."""
        return dict(await self._client.get_context_usage())


def saved_conversations(limit: int = 10) -> list[SDKSessionInfo]:
    """The most recent conversations saved for this project, newest first."""
    if not AGENT_DIR.is_dir():
        return []
    sessions = list_sessions(directory=str(AGENT_DIR), include_worktrees=False)
    sessions.sort(key=lambda s: s.last_modified, reverse=True)
    return sessions[:limit]
