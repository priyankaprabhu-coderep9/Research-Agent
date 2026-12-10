"""Background jobs for the web interface: research runs and chat questions.

Streamlit reruns its script on every click, which would cut a long agent run
short, so the agent never runs inside the script. Each job (one research run,
or one chat question) runs in a daemon thread with an event loop of its own,
and the whole ``ClaudeSDKClient`` session lives inside that loop.

The page polls ``Job.snapshot()``: an immutable copy of the job's progress made
under the job's lock. The worker thread fills it in through the research
tools' listener (tool activity, plan updates) and ``on_text`` (the agent's
streamed text). Jobs never call Streamlit, and the page never touches the
objects the worker is mutating.

The manager is a module-level singleton, so jobs survive script reruns and
browser refreshes for as long as the Streamlit server runs.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from claude_agent_sdk import ClaudeSDKError

from autonomous_agent import AutonomousRun, PlanStep, RunOutcome, execute_run, prepare_run
from main import describe_sdk_error, explain_failure
from research_agent import (
    DEFAULT_EFFORT,
    DEFAULT_MAX_BUDGET_USD,
    Effort,
    ResearchConversation,
    TurnResult,
)
from research_briefs import ResearchBrief
from research_library import (
    QUERY_FILE,
    _read_json,
    ask_in_folder,
    finish_chat_folder,
    start_chat_folder,
)
from research_tools import ResearchState

logger = logging.getLogger(__name__)

# Research runs cost the most, so only a few run at once.
MAX_ACTIVE_RESEARCH = 2
MAX_ACTIVE_JOBS = 4
MAX_EVENTS = 200
# A research run's notes can be long; the page shows only the latest part.
MAX_NOTES_CHARS = 6_000
# Finished jobs kept in memory (for their error messages); older ones are dropped.
MAX_FINISHED_JOBS = 50

DONE_STATUSES = ("finished", "stopped", "failed")


class CapacityError(RuntimeError):
    """Too many jobs are running to start another one."""


@dataclass(frozen=True)
class Event:
    at: float  # time.time()
    kind: str  # search, pdf, read, plan, report, round, warning, info
    message: str


@dataclass(frozen=True)
class JobSnapshot:
    """A consistent copy of a job's progress, safe to read from the page."""

    kind: str  # research or chat
    folder: str
    title: str
    status: str  # starting, running, stopping, finished, stopped, failed
    started_at: float
    finished_at: float | None
    events: tuple[Event, ...]
    text: str
    error: str | None
    budget_usd: float
    # Research runs
    plan: tuple[PlanStep, ...] = ()
    searches: int = 0
    max_searches: int | None = None
    papers_read: int = 0
    max_paper_reads: int | None = None
    pdfs_saved: int = 0
    submitted: bool = False
    # Chat questions
    answer: str = ""
    session_id: str | None = None
    cost_usd: float | None = None

    @property
    def done(self) -> bool:
        return self.status in DONE_STATUSES

    @property
    def elapsed_s(self) -> float:
        return (self.finished_at or time.time()) - self.started_at

    @property
    def last_event(self) -> Event | None:
        return self.events[-1] if self.events else None


def _new_event_loop() -> asyncio.AbstractEventLoop:
    # The SDK starts Claude Code as a subprocess. On Windows only the proactor
    # loop supports subprocesses, so don't rely on the thread's default policy.
    if sys.platform == "win32":
        return asyncio.ProactorEventLoop()
    return asyncio.new_event_loop()


def _close_loop(loop: asyncio.AbstractEventLoop) -> None:
    try:
        pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.run_until_complete(loop.shutdown_default_executor())
    except Exception:  # noqa: BLE001 - closing must not hide the job's result
        logger.exception("error while closing a job's event loop")
    finally:
        asyncio.set_event_loop(None)
        loop.close()


class Job:
    """One agent task in a background thread. Subclasses implement ``_main``."""

    kind = "job"

    def __init__(self, folder: Path, title: str, budget_usd: float) -> None:
        self.folder = folder
        self.name = folder.name
        self.title = title
        self.budget_usd = budget_usd
        self._lock = threading.Lock()
        self._status = "starting"
        self._events: list[Event] = []
        self._text = ""
        self._error: str | None = None
        self._started = time.time()
        self._finished: float | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task[Any] | None = None
        self._stop_requested = False
        self._thread = threading.Thread(
            target=self._thread_main, name=f"{self.kind}:{self.name}", daemon=True
        )

    # --- Called from the page -------------------------------------------

    def start(self) -> None:
        self._thread.start()

    def snapshot(self) -> JobSnapshot:
        with self._lock:
            return JobSnapshot(
                kind=self.kind,
                folder=self.name,
                title=self.title,
                status=self._status,
                started_at=self._started,
                finished_at=self._finished,
                events=tuple(self._events),
                text=self._text,
                error=self._error,
                budget_usd=self.budget_usd,
                **self._snapshot_extra(),
            )

    @property
    def done(self) -> bool:
        with self._lock:
            return self._status in DONE_STATUSES

    def stop(self) -> None:
        """Ask the job to stop. It cancels the agent, which records the stop."""
        with self._lock:
            if self._status in DONE_STATUSES or self._stop_requested:
                return
            self._stop_requested = True
            self._status = "stopping"
            loop, task = self._loop, self._task
        if loop is not None and task is not None and not loop.is_closed():
            loop.call_soon_threadsafe(task.cancel)

    # --- Called from the worker thread -----------------------------------

    def on_event(self, kind: str, message: str) -> None:
        with self._lock:
            self._events.append(Event(time.time(), kind, message))
            del self._events[:-MAX_EVENTS]
            self._refresh()

    def on_text(self, kind: str, text: str) -> None:
        if kind == "thinking":
            return
        with self._lock:
            if kind == "break":
                if self._text.strip() and not self._text.endswith("\n\n"):
                    self._text = self._text.rstrip("\n") + "\n\n"
            else:
                self._text += text
            self._trim_text()

    def _refresh(self) -> None:
        """Copy progress from the agent's objects (lock held, worker thread)."""

    def _trim_text(self) -> None:
        """Bound the streamed text kept in memory (lock held)."""

    def _snapshot_extra(self) -> dict[str, Any]:
        return {}

    async def _main(self) -> None:
        raise NotImplementedError

    def _describe(self, e: ClaudeSDKError) -> str:
        return describe_sdk_error(e, budget=self.budget_usd)

    def _end(self, status: str, error: str | None = None) -> None:
        with self._lock:
            self._status = status
            if error:
                self._error = error
            self._finished = time.time()
        logger.info("%s %s ended: %s", self.kind, self.name, status)

    def _thread_main(self) -> None:
        loop = _new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            with self._lock:
                if self._stop_requested:
                    self._status = "stopped"
                    self._finished = time.time()
                    return
                self._loop = loop
                self._task = loop.create_task(self._main())
                self._status = "running"
            logger.info("%s %s started", self.kind, self.name)
            loop.run_until_complete(self._task)
            self._end("finished")
        except asyncio.CancelledError:
            self._end("stopped")
        except ClaudeSDKError as e:
            self._end("failed", self._describe(e))
        except Exception as e:  # noqa: BLE001 - report it on the page, log the traceback
            logger.exception("%s %s failed", self.kind, self.name)
            self._end("failed", f"Unexpected error ({type(e).__name__}): {e}")
        finally:
            _close_loop(loop)


class ResearchJob(Job):
    """An autonomous research run (autonomous_agent.execute_run)."""

    kind = "research"

    def __init__(self, run: AutonomousRun, effort: Effort) -> None:
        super().__init__(run.run_dir, run.brief.display_title, run.budget_usd)
        self.run = run
        self.effort = effort
        self.outcome: RunOutcome | None = None
        self._plan: tuple[PlanStep, ...] = ()
        self._searches = 0
        self._papers_read = 0
        self._pdfs_saved = 0
        self._submitted = False
        run.research.listener = self.on_event
        run.research.echo = False

    def _describe(self, e: ClaudeSDKError) -> str:
        return describe_sdk_error(
            e, budget=self.budget_usd, budget_hint="Raise the budget, or choose a lighter depth."
        )

    def _refresh(self) -> None:
        research = self.run.research
        self._plan = tuple(self.run.plan)
        self._searches = research.searches
        self._papers_read = len(research.papers_read)
        self._pdfs_saved = len(research.saved_pdfs)
        self._submitted = self.run.submitted

    def _trim_text(self) -> None:
        if len(self._text) > MAX_NOTES_CHARS:
            self._text = "…" + self._text[-MAX_NOTES_CHARS:]

    def _snapshot_extra(self) -> dict[str, Any]:
        return {
            "plan": self._plan,
            "searches": self._searches,
            "max_searches": self.run.preset.max_searches,
            "papers_read": self._papers_read,
            "max_paper_reads": self.run.preset.max_paper_reads,
            "pdfs_saved": self._pdfs_saved,
            "submitted": self._submitted,
            "cost_usd": self.outcome.cost_usd if self.outcome else None,
        }

    async def _main(self) -> None:
        self.outcome = await execute_run(
            self.run, effort=self.effort, stream=True, on_text=self.on_text
        )
        with self._lock:
            self._refresh()
            error = self.outcome.error
            if error is not None:
                self._error = explain_failure(
                    subtype=error.subtype,
                    stop_reason=error.stop_reason,
                    terminal_reason=error.terminal_reason,
                    api_error_status=error.api_error_status,
                    detail=error.answer,
                    budget=self.budget_usd,
                    budget_hint="Raise the budget, or choose a lighter depth.",
                )


class ChatJob(Job):
    """One chat question, in its own folder, continuing a conversation if given one.

    Each question opens a client that resumes the conversation's session, so
    the client lives entirely inside this job's event loop. The conversation's
    ``ResearchState`` is shared between its questions, so PDFs found earlier
    can still be downloaded and read.
    """

    kind = "chat"

    def __init__(
        self,
        folder: Path,
        question: str,
        *,
        research: ResearchState,
        resume: str | None,
        effort: Effort,
        budget_usd: float,
    ) -> None:
        super().__init__(folder, question, budget_usd)
        self.question = question
        self.research = research
        self.resume = resume
        self.effort = effort
        self.result: TurnResult | None = None
        self._session_id = resume
        self._answer = ""
        self._cost: float | None = None
        research.listener = self.on_event
        research.echo = False

    def _snapshot_extra(self) -> dict[str, Any]:
        return {"answer": self._answer, "session_id": self._session_id, "cost_usd": self._cost}

    def _record_if_open(self, status: str, error: dict[str, Any] | None) -> None:
        """Record a failure that happened outside the question itself (e.g. connecting)."""
        record = _read_json(self.folder / QUERY_FILE) or {}
        if record.get("status") == "running":
            finish_chat_folder(
                self.folder,
                question=self.question,
                status=status,
                session_id=self._session_id,
                error=error,
            )

    async def _main(self) -> None:
        convo = ResearchConversation(
            effort=self.effort,
            max_budget_usd=self.budget_usd,
            stream=True,
            resume=self.resume,
            research_state=self.research,
            on_text=self.on_text,
            echo=False,
        )
        try:
            async with convo:
                result, _ = await ask_in_folder(convo, self.question, folder=self.folder)
        except asyncio.CancelledError:
            self._record_if_open("stopped", None)
            raise
        except Exception as e:
            self._record_if_open("failed", {"exception": type(e).__name__, "detail": str(e)})
            raise
        finally:
            with self._lock:
                self._session_id = convo.session_id or self._session_id
        with self._lock:
            self.result = result
            self._answer = result.answer
            self._cost = result.turn_cost_usd
            if result.is_error:
                self._error = explain_failure(
                    subtype=result.subtype,
                    stop_reason=result.stop_reason,
                    terminal_reason=result.terminal_reason,
                    api_error_status=result.api_error_status,
                    detail=result.answer,
                    budget=self.budget_usd,
                    budget_hint="Raise the budget per question in the chat settings.",
                )


class RunManager:
    """Starts jobs and finds them by folder name."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def get(self, folder_name: str | None) -> Job | None:
        with self._lock:
            return self._jobs.get(folder_name) if folder_name else None

    def active(self, kind: str | None = None) -> list[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        return [j for j in jobs if not j.done and (kind is None or j.kind == kind)]

    def can_start(self, kind: str) -> str | None:
        """Why a job of this kind can't start now, or None if it can."""
        with self._lock:
            return self._can_start_locked(kind)

    def _add(self, job: Job) -> None:
        self._jobs[job.name] = job
        finished = [n for n, j in self._jobs.items() if j.done]
        for name in finished[:-MAX_FINISHED_JOBS]:
            del self._jobs[name]

    def start_research(
        self,
        brief: ResearchBrief,
        *,
        depth: str | None = None,
        budget_usd: float | None = None,
        effort: Effort = DEFAULT_EFFORT,
    ) -> ResearchJob:
        """Create the run's folder and start the run in the background."""
        with self._lock:
            reason = self._can_start_locked("research")
            if reason:
                raise CapacityError(reason)
            run = prepare_run(brief, depth=depth, budget_usd=budget_usd, echo=False)
            job = ResearchJob(run, effort)
            self._add(job)
        job.start()
        return job

    def start_chat(
        self,
        question: str,
        *,
        research: ResearchState,
        resume: str | None,
        effort: Effort = DEFAULT_EFFORT,
        budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    ) -> ChatJob:
        """Create the question's folder and answer it in the background."""
        with self._lock:
            reason = self._can_start_locked("chat")
            busy = any(
                isinstance(j, ChatJob) and j.research is research and not j.done
                for j in self._jobs.values()
            )
            if busy:
                reason = "This conversation is still answering the previous question."
            if reason:
                raise CapacityError(reason)
            folder = start_chat_folder(question, resume)
            job = ChatJob(
                folder, question, research=research, resume=resume, effort=effort,
                budget_usd=budget_usd,
            )
            self._add(job)
        job.start()
        return job

    def _can_start_locked(self, kind: str) -> str | None:
        active = [j for j in self._jobs.values() if not j.done]
        if len(active) >= MAX_ACTIVE_JOBS:
            return f"{len(active)} jobs are already running. Wait for one to finish."
        if kind == "research":
            running = sum(1 for j in active if j.kind == "research")
            if running >= MAX_ACTIVE_RESEARCH:
                return (
                    f"{running} research runs are already in progress (the limit is "
                    f"{MAX_ACTIVE_RESEARCH}). Wait for one to finish, or stop it."
                )
        return None


# When a project file changes on disk, Streamlit unloads every project module and
# imports them again on the next rerun. A manager stored in this module would be
# replaced by an empty one, and the page would lose track of the runs in progress
# (they would go on in their threads, unseen). So the manager lives in a module
# object with no source file, which Streamlit never unloads.
_HOLDER_NAME = "_research_agent_run_manager"
_holder = sys.modules.setdefault(_HOLDER_NAME, types.ModuleType(_HOLDER_NAME))
if not hasattr(_holder, "lock"):
    _holder.lock = threading.Lock()


def get_manager() -> RunManager:
    """The process-wide job manager. It survives Streamlit's module reloads."""
    with _holder.lock:
        manager = getattr(_holder, "manager", None)
        if manager is None:
            manager = _holder.manager = RunManager()
        return manager
