"""The research library: one folder per user request, and reading them back.

Every request gets its own folder under research_runs/, named
``<date>_<time>-<slug>``:

- an autonomous research run (``autonomous_agent.prepare_run``): brief.json,
  prompt.md, plan.md, report.md and run.json
- one chat question (``ask_in_folder``): query.json and answer.md

Both kinds keep the PDFs downloaded for that request in their own ``papers/``
subfolder, with ``papers/index.json`` giving each paper's title, source URL and
the search that found it (written by research_tools.download_pdfs).

The second half of this module reads the folders back for the web interface
(app.py), which shows them as its library. PDFs saved to the shared ``papers/``
folder before requests had folders of their own appear as the read-only
"Earlier downloads" folder. Nothing here imports Streamlit.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import stat
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from research_tools import ARXIV_ID_PREFIX, PAPER_INDEX, PAPERS_DIR, PROJECT_DIR

if TYPE_CHECKING:
    from research_agent import ResearchConversation, TurnResult

LIBRARY_DIR = PROJECT_DIR / "research_runs"
# The name the web interface uses for the shared papers/ folder of earlier downloads.
LEGACY_FOLDER = "earlier-downloads"
# <date>_<time>-<slug>, optionally with -2, -3... when two requests share a second.
FOLDER_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{6}-[a-z0-9][a-z0-9-]*$")

RESEARCH, CHAT, LEGACY = "research", "chat", "legacy"
QUERY_FILE = "query.json"
ANSWER_FILE = "answer.md"
RUN_FILE = "run.json"
BRIEF_FILE = "brief.json"


def slugify(text: str, limit: int = 50, *, fallback: str = "research") -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:limit].rstrip("-") or fallback


def new_folder(title: str, *, fallback: str = "research") -> Path:
    """Create the folder for a new request: research_runs/<date>_<time>-<slug>."""
    base = f"{datetime.now():%Y-%m-%d_%H%M%S}-{slugify(title, fallback=fallback)}"
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    for n in range(1, 100):
        path = LIBRARY_DIR / (base if n == 1 else f"{base}-{n}")
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path
    raise FileExistsError(f"Could not create a new folder named like {base}")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# --- Which process is running a request --------------------------------------
#
# A request whose run is still going has no result file yet, and neither does
# one whose app or terminal was closed mid-run. To tell them apart, the running
# process records its ID: in OWNER_FILE for a research run (removed when the run
# ends), and in query.json for a chat question. A request counts as running
# while that process is alive. Windows reuses process IDs, so a record older
# than MAX_RUN_AGE_S no longer counts.

OWNER_FILE = "owner.json"
MAX_RUN_AGE_S = 12 * 3600


def claim_folder(folder: Path) -> None:
    """Record that this process is running the research run in folder."""
    _write_json(folder / OWNER_FILE, {"pid": os.getpid(), "started": _now()})


def release_folder(folder: Path) -> None:
    """Undo claim_folder when the run ends, however it ends."""
    try:
        (folder / OWNER_FILE).unlink(missing_ok=True)
    except OSError:
        pass  # at worst the folder shows as running until this process exits


def _process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        # os.kill(pid, 0) would end the process on Windows; ask the kernel instead.
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: it exists, owned by someone else
        try:
            code = wintypes.DWORD()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel32.CloseHandle(handle)  # 259 above is STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _run_alive(pid: Any, started: Any) -> bool:
    """Whether the process that recorded (pid, started) is still running the request."""
    if not isinstance(pid, int) or not isinstance(started, str):
        return False
    try:
        age = (datetime.now() - datetime.fromisoformat(started)).total_seconds()
    except ValueError:
        return False
    return age < MAX_RUN_AGE_S and _process_alive(pid)


def _read_json(path: Path) -> dict[str, Any] | None:
    """A JSON object from disk, or None if missing, unreadable or half-written."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Replace a JSON file in one step, so readers never see half of it."""
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for attempt in range(5):
        try:
            tmp.replace(path)
            return
        except PermissionError:  # Windows: a reader has the file open
            if attempt == 4:
                raise
            time.sleep(0.05)


# --- Chat questions ---------------------------------------------------------


def start_chat_folder(question: str, session_id: str | None) -> Path:
    """Create the folder for one chat question and record the question."""
    folder = new_folder(question, fallback="question")
    _write_json(
        folder / QUERY_FILE,
        {
            "kind": CHAT,
            "question": question,
            "status": "running",
            "created": _now(),
            "session_id": session_id,
            "pid": os.getpid(),  # see _run_alive
        },
    )
    return folder


def finish_chat_folder(
    folder: Path,
    *,
    question: str,
    status: str,
    session_id: str | None,
    answer: str = "",
    cost_usd: float | None = None,
    duration_s: float | None = None,
    error: dict[str, Any] | None = None,
) -> None:
    """Record how a chat question ended: query.json for tools, answer.md to read."""
    record = _read_json(folder / QUERY_FILE) or {"kind": CHAT, "question": question, "created": _now()}
    papers = sorted(p.name for p in (folder / "papers").glob("*.pdf"))
    record.update(
        status=status,
        session_id=session_id,
        answer=answer,
        cost_usd=round(cost_usd, 4) if cost_usd is not None else None,
        duration_s=round(duration_s, 1) if duration_s is not None else None,
        error=error,
        papers=papers,
        finished=_now(),
    )
    _write_json(folder / QUERY_FILE, record)

    body = answer.strip() or f"_No answer ({status})._"
    if error and error.get("detail"):
        body += f"\n\n> Error: {error['detail']}"
    footer = [f"Asked {record.get('created', '')}", f"status: {status}"]
    if session_id:
        footer.append(f"session: {session_id}")
    footer.append(f"{len(papers)} paper(s) in papers/")
    (folder / ANSWER_FILE).write_text(
        f"# {question}\n\n{body}\n\n---\n\n_{' | '.join(footer)}_\n", encoding="utf-8"
    )


async def ask_in_folder(
    convo: ResearchConversation, question: str, *, folder: Path | None = None
) -> tuple[TurnResult, Path]:
    """Ask one question in a folder of its own.

    The papers the agent downloads while answering go to the folder's papers/,
    and the question and answer are saved there. A question that is stopped or
    fails is recorded as such before the exception is passed on.
    """
    folder = folder or start_chat_folder(question, convo.session_id)
    convo.research.papers_dir = folder / "papers"
    started = time.monotonic()

    def finish(status: str, **details: Any) -> None:
        finish_chat_folder(
            folder,
            question=question,
            status=status,
            duration_s=time.monotonic() - started,
            **details,
        )

    try:
        result = await convo.ask(question)
    except asyncio.CancelledError:
        finish("stopped", session_id=convo.session_id)
        raise
    except Exception as e:
        finish(
            "failed",
            session_id=convo.session_id,
            error={"exception": type(e).__name__, "detail": str(e)},
        )
        raise
    if result.is_error:
        finish(
            "failed",
            session_id=result.session_id,
            cost_usd=result.turn_cost_usd,
            error={
                "subtype": result.subtype,
                "stop_reason": result.stop_reason,
                "terminal_reason": result.terminal_reason,
                "api_error_status": result.api_error_status,
                "detail": result.answer,
            },
        )
    else:
        finish(
            "answered",
            session_id=result.session_id,
            answer=result.answer,
            cost_usd=result.turn_cost_usd,
        )
    return result, folder


# --- Reading the library ----------------------------------------------------


def display_title(title: Any, file: str) -> str:
    """The index title without an arXiv ID prefix, or one made from the file name."""
    text = ARXIV_ID_PREFIX.sub("", str(title or "").strip())
    return text or title_from_filename(file)


def title_from_filename(name: str) -> str:
    """'ragas-automated-evaluation-6fea5625.pdf' -> 'Ragas automated evaluation'."""
    stem = re.sub(r"-[0-9a-f]{8}$", "", Path(name).stem)
    words = stem.replace("-", " ").replace("_", " ").strip()
    return (words[:1].upper() + words[1:]) if words else name


@dataclass(frozen=True)
class Paper:
    folder: str  # the QueryFolder name it is listed under
    path: Path
    title: str
    url: str = ""
    query: str = ""  # the search that found it

    @property
    def file(self) -> str:
        return self.path.name

    @property
    def size(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    @property
    def source(self) -> str:
        return (urlparse(self.url).hostname or "").removeprefix("www.") if self.url else ""


@dataclass
class QueryFolder:
    """One request's folder as the web interface shows it."""

    name: str
    path: Path
    kind: str  # research, chat or legacy
    title: str
    status: str
    created: datetime | None
    papers: list[Paper] = field(default_factory=list)
    record: dict[str, Any] = field(default_factory=dict)  # run.json or query.json
    brief: dict[str, Any] | None = None

    def file(self, name: str) -> Path | None:
        path = self.path / name
        return path if self.kind != LEGACY and path.is_file() else None

    def paper(self, file_name: str) -> Paper | None:
        return next((p for p in self.papers if p.file == file_name), None)

    @property
    def session_id(self) -> str | None:
        return self.record.get("session_id")


def _papers_in(folder_name: str, papers_dir: Path) -> list[Paper]:
    if not papers_dir.is_dir():
        return []
    index = (_read_json(papers_dir / PAPER_INDEX) or {}).get("papers") or []
    meta = {e["file"]: e for e in index if isinstance(e, dict) and isinstance(e.get("file"), str)}
    papers = []
    for pdf in papers_dir.glob("*.pdf"):
        if not pdf.is_file():
            continue
        entry = meta.get(pdf.name, {})
        papers.append(
            Paper(
                folder=folder_name,
                path=pdf,
                title=display_title(entry.get("title"), pdf.name),
                url=str(entry.get("url") or ""),
                query=str(entry.get("query") or ""),
            )
        )
    papers.sort(key=lambda p: p.title.lower())
    return papers


def _legacy_run_papers(folder_name: str, record: dict[str, Any]) -> list[Paper]:
    """Papers of a run made before runs had a papers/ folder: they are in papers/."""
    papers = []
    for entry in record.get("pdfs_saved") or []:
        name = Path(str(entry.get("file") or "")).name if isinstance(entry, dict) else ""
        path = PAPERS_DIR / name if name else None
        if path and path.is_file():
            papers.append(
                Paper(
                    folder=folder_name,
                    path=path,
                    title=display_title(entry.get("title"), name),
                    url=str(entry.get("url") or ""),
                )
            )
    return papers


def _created(name: str) -> datetime | None:
    try:
        return datetime.strptime(name[:17], "%Y-%m-%d_%H%M%S")
    except ValueError:
        return None


def _research_status(record: dict[str, Any] | None) -> str:
    if record is None:
        return "unfinished"
    if record.get("status") in ("complete", "incomplete"):
        return record["status"]
    reason = str(record.get("stopped_reason") or "")
    if reason.startswith("stopped by the user"):
        return "stopped"
    if record.get("error") or reason.startswith("stopped by an error"):
        return "failed"
    return "no report"


def _load(path: Path) -> QueryFolder | None:
    name = path.name
    query = _read_json(path / QUERY_FILE)
    if query is not None or (path / ANSWER_FILE).exists():
        query = query or {}
        status = str(query.get("status") or "unfinished")
        if status == "running" and not _run_alive(query.get("pid"), query.get("created")):
            status = "unfinished"
        return QueryFolder(
            name=name,
            path=path,
            kind=CHAT,
            title=str(query.get("question") or "").strip() or name,
            status=status,
            created=_created(name),
            papers=_papers_in(name, path / "papers"),
            record=query,
        )
    brief = _read_json(path / BRIEF_FILE)
    record = _read_json(path / RUN_FILE)
    if brief is None and record is None and not (path / "prompt.md").exists():
        return None  # being created, or not a request folder
    title = (
        str((record or {}).get("title") or "").strip()
        or str((brief or {}).get("title") or "").strip()
        or str((brief or {}).get("topic") or "").strip()
        or name
    )
    status = _research_status(record)
    if record is None:
        owner = _read_json(path / OWNER_FILE) or {}
        if _run_alive(owner.get("pid"), owner.get("started")):
            status = "running"
    papers = _papers_in(name, path / "papers")
    if not papers and record and not (path / "papers").exists():
        papers = _legacy_run_papers(name, record)
    return QueryFolder(
        name=name,
        path=path,
        kind=RESEARCH,
        title=title,
        status=status,
        created=_created(name),
        papers=papers,
        record=record or {},
        brief=brief,
    )


def _legacy_folder() -> QueryFolder | None:
    papers = _papers_in(LEGACY_FOLDER, PAPERS_DIR)
    if not papers:
        return None
    return QueryFolder(
        name=LEGACY_FOLDER,
        path=PAPERS_DIR,
        kind=LEGACY,
        title="Earlier downloads",
        status="archive",
        created=None,
        papers=papers,
    )


def list_folders(*, include_legacy: bool = True) -> list[QueryFolder]:
    """Every request folder, newest first, then the earlier downloads if any."""
    folders: list[QueryFolder] = []
    if LIBRARY_DIR.is_dir():
        for path in LIBRARY_DIR.iterdir():
            if path.is_dir() and FOLDER_NAME.match(path.name):
                loaded = _load(path)
                if loaded is not None:
                    folders.append(loaded)
    folders.sort(key=lambda f: f.name, reverse=True)
    if include_legacy and (legacy := _legacy_folder()) is not None:
        folders.append(legacy)
    return folders


def get_folder(name: str | None) -> QueryFolder | None:
    """A folder by name. Only names of folders directly in the library are accepted."""
    if not isinstance(name, str):
        return None
    if name == LEGACY_FOLDER:
        return _legacy_folder()
    if not FOLDER_NAME.match(name):
        return None
    path = LIBRARY_DIR / name
    return _load(path) if path.is_dir() else None


def get_paper(folder_name: str | None, file_name: str | None) -> tuple[QueryFolder, Paper] | None:
    """A paper listed in a folder (so never a file outside the library)."""
    folder = get_folder(folder_name)
    if folder is None or not isinstance(file_name, str):
        return None
    paper = folder.paper(file_name)
    return (folder, paper) if paper else None


def conversation_folders(session_id: str) -> list[QueryFolder]:
    """The chat questions of one conversation, oldest first."""
    found = [
        f for f in list_folders(include_legacy=False)
        if f.kind == CHAT and f.session_id == session_id
    ]
    return sorted(found, key=lambda f: f.name)


def _clear_readonly(func: Any, path: str, _exc: Any) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def delete_folder(name: str) -> None:
    """Delete one request folder and everything in it (not the earlier downloads)."""
    if not isinstance(name, str) or not FOLDER_NAME.match(name):
        raise ValueError(f"Not a request folder: {name!r}")
    path = LIBRARY_DIR / name
    if not path.is_dir() or path.resolve().parent != LIBRARY_DIR.resolve():
        raise ValueError(f"No request folder named {name!r}")
    folder = _load(path)
    if folder is not None and folder.status == "running":
        raise ValueError("It is still running. Stop it first, or wait for it to finish.")
    shutil.rmtree(path, onerror=_clear_readonly)
