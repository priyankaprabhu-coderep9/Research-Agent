"""Web interface for the research agent (step 5).

Run it from the project folder with the virtual environment active:

    streamlit run app.py

- Research: write a brief (a topic and a goal; the rest is optional) and the
  autonomous agent plans, searches, downloads and reads papers, and writes a
  cited report on its own, while the page shows its progress live.
- Chat: a research conversation with memory.

Every request gets a folder of its own in research_runs/ with the papers it
downloaded. The left panel shows these folders; click a paper to read it in the
built-in PDF viewer.

The agent runs in background threads (run_manager.py), so Streamlit's reruns
never interrupt it; the page polls the jobs' progress. Folders are read with
research_library.py.
"""

from __future__ import annotations

import hmac
import logging
import os
import re
import textwrap
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import streamlit as st
from pypdf import PdfReader

from health_examples import EXAMPLES
from main import EFFORT_CHOICES, explain_failure, has_credentials, load_environment
from research_agent import DEFAULT_EFFORT, DEFAULT_MAX_BUDGET_USD, MODEL
from research_briefs import (
    DEFAULT_DEPTH,
    DEFAULTS,
    DEPTHS,
    EXAMPLE_BRIEFS,
    BriefError,
    ResearchBrief,
    brief_from_dict,
    render_brief,
)
from research_library import (
    CHAT,
    LEGACY,
    RESEARCH,
    Paper,
    QueryFolder,
    conversation_folders,
    delete_folder,
    get_folder,
    get_paper,
    list_folders,
)
from research_tools import ResearchState, display_path
from run_manager import CapacityError, Event, JobSnapshot, get_manager

APP_TITLE = "Research Agent"
MAX_SIDEBAR_PAPERS = 30
SIDEBAR_TITLE_CHARS = 46
LIVE_REFRESH_S = 1.0
SIDEBAR_REFRESH_S = 3.0
PDF_HEIGHT = 900

KIND_ICON = {RESEARCH: ":material/folder:", CHAT: ":material/forum:", LEGACY: ":material/inventory_2:"}
KIND_LABEL = {RESEARCH: "Research", CHAT: "Chat question", LEGACY: "Archive"}
# status -> (label, badge colour, icon)
STATUS = {
    "running": ("Running", "blue", ":material/progress_activity:"),
    "stopping": ("Stopping", "orange", ":material/hourglass_top:"),
    "complete": ("Complete", "green", ":material/check_circle:"),
    "incomplete": ("Incomplete", "orange", ":material/rule:"),
    "answered": ("Answered", "green", ":material/check_circle:"),
    "stopped": ("Stopped", "gray", ":material/stop_circle:"),
    "failed": ("Failed", "red", ":material/error:"),
    "no report": ("No report", "orange", ":material/report:"),
    "unfinished": ("Unfinished", "gray", ":material/hourglass_disabled:"),
    "archive": ("Archive", "gray", ":material/inventory_2:"),
}
EVENT_ICON = {
    "search": ":blue[:material/search:]",
    "pdf": ":violet[:material/download:]",
    "read": ":green[:material/menu_book:]",
    "plan": ":blue[:material/checklist:]",
    "report": ":green[:material/task:]",
    "round": ":gray[:material/replay:]",
    "warning": ":orange[:material/warning:]",
    "info": ":gray[:material/info:]",
}
PLAN_ICON = {
    "done": ":green[:material/check_circle:]",
    "in_progress": ":blue[:material/clock_loader_40:]",
    "pending": ":gray[:material/radio_button_unchecked:]",
    "dropped": ":gray[:material/block:]",
}
PLAN_MARK = {"x": "done", "~": "in_progress", " ": "pending", "-": "dropped"}
PLAN_LINE = re.compile(r"^- \[(.)\] (.*)$")
FORM_DEFAULTS: dict[str, Any] = {
    "f_topic": "",
    "f_goal": "",
    "f_questions": "",
    "f_audience": "",
    "f_scope": "",
    "f_deliverable": "",
    "f_criteria": "",
    "f_min_sources": None,
    "f_budget": None,
}
LIST_MARKER = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
CSS = """
<style>
[data-testid="stMainBlockContainer"] { max-width: 1200px; padding-top: 4rem; }
[data-testid="stSidebarHeader"] { height: 2.25rem; min-height: 2.25rem; margin-bottom: 0; }
[data-testid="stSidebarUserContent"] { padding-top: 0.25rem; }
[data-testid="stSidebar"] [data-testid="stExpander"] details { border-color: transparent; }
[data-testid="stSidebar"] [data-testid="stExpander"] details:hover { border-color: rgba(49, 51, 63, 0.12); }
[data-testid="stSidebar"] [data-testid="stExpander"] summary { padding: 0.3rem 0.5rem; }
[data-testid="stSidebar"] [data-testid="stExpanderDetails"] { padding: 0 0.5rem 0.4rem 0.9rem; gap: 0.1rem; }
[data-testid="stSidebar"] button[data-testid="stBaseButton-tertiary"] {
    justify-content: flex-start; text-align: left; min-height: 1.6rem; padding: 0.1rem 0.2rem;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-tertiary"] p { text-align: left; font-size: 0.875rem; }
</style>
"""


# --- Setup ------------------------------------------------------------------


@st.cache_resource
def _setup_process() -> bool:
    """Once per server process: UTF-8 output, .env, logging."""
    load_environment()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    return True


manager = get_manager()


# --- Text helpers -----------------------------------------------------------

_MD_SPECIAL = re.compile(r"([\\`*_\[\]$<>#|~])")


def md(text: Any) -> str:
    """Markdown body text: keep the formatting, but '$' must not start LaTeX."""
    return str(text).replace("$", "\\$")


def plain(text: Any) -> str:
    """Short text shown literally inside markdown (titles, labels, queries)."""
    return _MD_SPECIAL.sub(r"\\\1", " ".join(str(text).split()))


def short(text: Any, width: int) -> str:
    return textwrap.shorten(" ".join(str(text).split()), width, placeholder="…")


def money(value: float | None) -> str:
    return f"${value:,.2f}" if value is not None else "n/a"


def size_label(n: int) -> str:
    return f"{n / 2**20:.1f} MB" if n >= 2**20 else f"{max(n, 1) // 1024} KB"


def duration_label(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}h {s % 3600 // 60:02d}m"
    if s >= 60:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s}s"


def when_label(d: datetime | None) -> str:
    return f"{d.day} {d:%b %Y, %H:%M}" if d else ""


def day_label(d: datetime | None) -> str:
    if d is None:
        return "Archive"
    today = date.today()
    if d.date() == today:
        return "Today"
    if d.date() == today - timedelta(days=1):
        return "Yesterday"
    if (today - d.date()).days < 7:
        return f"{d:%A}"
    return f"{d.day} {d:%B %Y}"


def demote_headings(text: str) -> str:
    """One heading level down (# -> ##), so reports and answers fit under the page title."""
    lines, in_code = [], False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
        elif not in_code and re.match(r"#{1,5}\s", line):
            line = "#" + line
        lines.append(line)
    return "\n".join(lines)


def body(text: str) -> str:
    """A report or answer, ready for st.markdown."""
    return md(demote_headings(text))


def strip_title(text: str) -> str:
    """Drop a leading '# Title' line; the page shows the title already."""
    lines = text.lstrip().splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(lines).strip()


def read_text(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


@st.cache_data(max_entries=1024, show_spinner=False)
def page_count(path: str, mtime: float) -> int | None:
    try:
        return len(PdfReader(path).pages)
    except Exception:  # noqa: BLE001 - a broken PDF just has no page count
        return None


# --- Navigation ---------------------------------------------------------------


def go(view: str, folder: str | None = None, paper: str | None = None, *, rerun: bool = True) -> None:
    """Show a view, and mirror it in the URL so refresh and links work."""
    st.session_state.view = view
    st.session_state.folder = folder
    st.session_state.paper = paper
    params = {"view": view}
    if folder:
        params["folder"] = folder
    if paper:
        params["paper"] = paper
    st.query_params.from_dict(params)
    if rerun:
        st.rerun()


def init_navigation() -> None:
    """On a new session, open the view named in the URL if it is valid."""
    if "view" in st.session_state:
        return
    params = st.query_params
    view, folder, paper = params.get("view"), params.get("folder"), params.get("paper")
    if view == "paper" and get_paper(folder, paper):
        go("paper", folder, paper, rerun=False)
    elif view == "folder" and get_folder(folder):
        go("folder", folder, rerun=False)
    elif view == "chat":
        go("chat", rerun=False)
    else:
        go("research", rerun=False)


def queue_toast(message: str, icon: str) -> None:
    st.session_state["_toast"] = (message, icon)


def show_queued_toast() -> None:
    toast = st.session_state.pop("_toast", None)
    if toast:
        st.toast(toast[0], icon=toast[1])


# --- Access -----------------------------------------------------------------


def require_password() -> None:
    """If APP_PASSWORD is set, ask for it once per browser session."""
    expected = os.environ.get("APP_PASSWORD", "")
    if not expected or st.session_state.get("authenticated"):
        return
    _, middle, _ = st.columns([1, 1.2, 1])
    with middle:
        st.markdown(f"### :material/lock: {APP_TITLE}")
        with st.form("login"):
            entered = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", type="primary", width="stretch"):
                if hmac.compare_digest(entered.encode(), expected.encode()):
                    st.session_state.authenticated = True
                    st.rerun()
                st.error("That password is not right.")
    st.stop()


# --- Shared pieces ------------------------------------------------------------


def status_badge(status: str) -> None:
    label, color, icon = STATUS.get(status, (status.capitalize(), "gray", None))
    st.badge(label, icon=icon, color=color)


def live_status(folder: QueryFolder) -> str:
    job = manager.get(folder.name)
    if job is not None and not job.done:
        return "stopping" if job.snapshot().status == "stopping" else "running"
    return folder.status


def folder_header(folder: QueryFolder, status: str, meta: list[str]) -> None:
    crumbs = f":material/{'inventory_2' if folder.kind == LEGACY else 'folder_open'}: Library / {KIND_LABEL[folder.kind]}"
    st.caption(crumbs)
    st.markdown(f"### {plain(folder.title)}")
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        status_badge(status)
        st.caption(" · ".join(plain(m) for m in meta if m))


def render_plan(steps: list[tuple[str, str]]) -> None:
    """steps: (status, text) pairs."""
    lines = [f"{PLAN_ICON.get(status, PLAN_ICON['pending'])} {plain(text)}" for status, text in steps]
    st.markdown("  \n".join(lines))


def plan_from_markdown(text: str) -> tuple[list[tuple[str, str]], str]:
    steps, footer = [], ""
    for line in text.splitlines():
        match = PLAN_LINE.match(line)
        if match:
            steps.append((PLAN_MARK.get(match.group(1), "pending"), match.group(2)))
        elif line.startswith("Limits used:"):
            footer = line
    return steps, footer


def activity_feed(events: tuple[Event, ...], limit: int = 12) -> None:
    if not events:
        st.caption("Waiting for the first step…")
        return
    now = datetime.now().timestamp()
    lines = []
    for event in reversed(events[-limit:]):
        ago = duration_label(now - event.at)
        icon = EVENT_ICON.get(event.kind, EVENT_ICON["info"])
        lines.append(f"{icon} {plain(short(event.message, 140))} :gray[· {ago} ago]")
    st.markdown("  \n".join(lines))


def paper_cards(papers: list[Paper], key: str) -> None:
    if not papers:
        st.caption(
            "No papers were downloaded for this request. Sources the agent read "
            "only as web pages are cited in the report or answer."
        )
        return
    for i, paper in enumerate(papers):
        with st.container(border=True):
            text, read, source = st.columns([7, 1.2, 1.2], vertical_alignment="center")
            with text:
                st.markdown(f"**{plain(paper.title)}**")
                details = [paper.source, size_label(paper.size)]
                if paper.query:
                    details.append(f"found by the search “{short(paper.query, 80)}”")
                st.caption(" · ".join(plain(d) for d in details if d))
            with read:
                if st.button("Read", key=f"{key}-read-{i}", icon=":material/menu_book:", width="stretch"):
                    go("paper", paper.folder, paper.file)
            with source:
                if paper.url:
                    st.link_button("Source", paper.url, icon=":material/open_in_new:", width="stretch")


def explain_record_error(error: Any, budget: float, hint: str) -> str:
    if not isinstance(error, dict):
        return str(error)
    if error.get("subtype"):
        return explain_failure(
            subtype=error.get("subtype"),
            stop_reason=error.get("stop_reason"),
            terminal_reason=error.get("terminal_reason"),
            api_error_status=error.get("api_error_status"),
            detail=str(error.get("detail") or ""),
            budget=budget,
            budget_hint=hint,
        )
    return f"{error.get('exception', 'Error')}: {error.get('detail', '')}"


@st.dialog("Delete this folder?")
def confirm_delete(name: str, title: str) -> None:
    st.markdown(
        f"**{plain(title)}** and everything in it (report or answer, plan, papers) "
        "will be deleted from disk. This can't be undone."
    )
    delete, cancel = st.columns(2)
    if delete.button("Delete", type="primary", icon=":material/delete:", width="stretch"):
        try:
            delete_folder(name)
        except (OSError, ValueError) as e:
            st.error(f"Could not delete the folder: {e}")
            return
        queue_toast("Folder deleted", ":material/delete:")
        go("research")
    if cancel.button("Cancel", width="stretch"):
        st.rerun()


# --- Sidebar: the library -----------------------------------------------------


def _matches(folder: QueryFolder, query: str) -> tuple[bool, list[Paper]]:
    """Whether a folder matches the filter, and which of its papers to list."""
    if query in folder.title.lower():
        return True, folder.papers
    papers = [p for p in folder.papers if query in p.title.lower() or query in p.file.lower()]
    return bool(papers), papers


def _folder_node(folder: QueryFolder, papers: list[Paper], *, running: bool, filtering: bool) -> None:
    selected = st.session_state.get("folder") == folder.name
    icon = ":material/progress_activity:" if running else KIND_ICON[folder.kind]
    with st.expander(plain(short(folder.title, 48)), expanded=selected or running or filtering, icon=icon):
        status = "running" if running else folder.status
        meta = [KIND_LABEL[folder.kind], f"{len(folder.papers)} papers"]
        if folder.kind != LEGACY:
            meta.insert(1, STATUS.get(status, (status,))[0])
        st.caption(" · ".join(meta))
        overview = {RESEARCH: "Report and details", CHAT: "Answer", LEGACY: "All papers"}[folder.kind]
        on_overview = selected and st.session_state.get("view") == "folder"
        if st.button(
            f"**{overview}**" if on_overview else overview,
            key=f"lib-{folder.name}",
            icon=":material/description:" if folder.kind != LEGACY else ":material/list:",
            type="tertiary",
        ):
            go("folder", folder.name)
        current = st.session_state.get("paper") if selected else None
        for paper in papers[:MAX_SIDEBAR_PAPERS]:
            label = plain(short(paper.title, SIDEBAR_TITLE_CHARS))
            if st.button(
                f"**{label}**" if paper.file == current else label,
                key=f"lib-{folder.name}-{paper.file}",
                icon=":material/picture_as_pdf:",
                type="tertiary",
                help=paper.title if len(paper.title) > SIDEBAR_TITLE_CHARS else None,
            ):
                go("paper", folder.name, paper.file)
        if len(papers) > MAX_SIDEBAR_PAPERS:
            st.caption(f"+{len(papers) - MAX_SIDEBAR_PAPERS} more in the folder")


def library_tree(live: bool) -> None:
    """The request folders and their papers. Refreshes itself while jobs run."""
    if live and not manager.active():
        st.rerun()  # the last job just finished: refresh the whole page once
    folders = list_folders()
    running = {job.name for job in manager.active()}
    query = (st.session_state.get("lib_filter") or "").strip().lower()
    shown = []
    for folder in folders:
        ok, papers = _matches(folder, query) if query else (True, folder.papers)
        if ok:
            shown.append((folder, papers))
    count = sum(1 for f in folders if f.kind != LEGACY)
    st.markdown(f"**Library** :gray[· {count} folder{'s' if count != 1 else ''}]")
    if not folders:
        st.caption("Your research folders will appear here, one per request, with their papers.")
        return
    if not shown:
        st.caption("Nothing matches the filter.")
        return
    group = None
    for folder, papers in shown:
        label = day_label(folder.created)
        if label != group:
            st.caption(label)
            group = label
        _folder_node(
            folder, papers, running=folder.name in running or folder.status == "running",
            filtering=bool(query),
        )


def sidebar() -> None:
    view = st.session_state.get("view")
    with st.sidebar:
        st.markdown(f"### :material/travel_explore: {APP_TITLE}")
        st.caption("Autonomous literature research with Claude")
        new, chat = st.columns(2)
        if new.button(
            "Research", icon=":material/add:", width="stretch",
            type="primary" if view == "research" else "secondary",
        ):
            go("research")
        if chat.button(
            "Chat", icon=":material/forum:", width="stretch",
            type="primary" if view == "chat" else "secondary",
        ):
            go("chat")
        st.text_input(
            "Filter the library",
            key="lib_filter",
            type="search",
            live=True,
            placeholder="Filter folders and papers",
            label_visibility="collapsed",
            icon=":material/search:",
        )
        live = bool(manager.active())
        st.fragment(library_tree, run_every=SIDEBAR_REFRESH_S if live else None)(live)
        st.divider()
        claude = ":green[:material/check_circle:]" if has_credentials() else ":red[:material/cancel:]"
        tavily_key = bool(os.environ.get("TAVILY_API_KEY", "").strip())
        tavily = ":green[:material/check_circle:]" if tavily_key else ":orange[:material/warning:]"
        st.caption(f"{claude} Claude API key · {tavily} Tavily key  \nModel: {MODEL}")


# --- Research: the brief form ---------------------------------------------------


def _lines(key: str) -> tuple[str, ...]:
    text = st.session_state.get(key) or ""
    items = (LIST_MARKER.sub("", line).strip() for line in text.splitlines())
    return tuple(item for item in items if item)


def form_brief() -> ResearchBrief | None:
    s = st.session_state
    topic = (s.get("f_topic") or "").strip()
    goal = (s.get("f_goal") or "").strip()
    if not topic or not goal:
        return None
    min_sources = s.get("f_min_sources")
    return ResearchBrief(
        topic=topic,
        goal=goal,
        questions=_lines("f_questions"),
        audience=(s.get("f_audience") or "").strip(),
        scope=(s.get("f_scope") or "").strip(),
        deliverable=(s.get("f_deliverable") or "").strip(),
        success_criteria=_lines("f_criteria"),
        min_sources=int(min_sources) if min_sources else None,
        depth=s.get("f_depth") or DEFAULT_DEPTH,
        title=textwrap.shorten(topic, 70, placeholder="..."),
    )


def fill_form(brief: ResearchBrief) -> None:
    s = st.session_state
    s.f_topic = brief.topic
    s.f_goal = brief.goal
    s.f_questions = "\n".join(brief.questions)
    s.f_audience = brief.audience
    s.f_scope = brief.scope
    s.f_deliverable = brief.deliverable
    s.f_criteria = "\n".join(brief.success_criteria)
    s.f_min_sources = brief.min_sources
    s.f_depth = brief.depth


def clear_form() -> None:
    for key, value in FORM_DEFAULTS.items():
        st.session_state[key] = value


def _use_example() -> None:
    title = st.session_state.get("example_pick")
    brief = next((b for b in EXAMPLE_BRIEFS if b.display_title == title), None)
    if brief is not None:
        fill_form(brief)
    st.session_state.example_pick = None


def _run_again(brief_data: dict[str, Any]) -> None:
    try:
        fill_form(brief_from_dict(brief_data))
    except BriefError as e:
        queue_toast(f"Could not load the brief: {e}", ":material/error:")
        return
    go("research", rerun=False)


def _start_research() -> None:
    brief = form_brief()
    if brief is None:
        st.session_state.form_error = "Give the research a topic and a goal to start."
        return
    budget = st.session_state.get("f_budget")
    try:
        job = manager.start_research(
            brief,
            depth=brief.depth,
            budget_usd=float(budget) if budget else None,
            effort=st.session_state.get("f_effort") or DEFAULT_EFFORT,
        )
    except CapacityError as e:
        st.session_state.form_error = str(e)
        return
    except OSError as e:
        st.session_state.form_error = f"Could not create the research folder: {e}"
        return
    clear_form()
    queue_toast("Research started. It runs in the background.", ":material/rocket_launch:")
    go("folder", job.name, rerun=False)


def research_view() -> None:
    for job in manager.active("research"):
        with st.container(border=True, horizontal=True, vertical_alignment="center"):
            st.markdown(f":blue[:material/progress_activity:] In progress: **{plain(short(job.title, 90))}**")
            if st.button("Open", key=f"open-{job.name}", icon=":material/arrow_forward:"):
                go("folder", job.name)

    st.markdown("## What do you want to research?")
    st.caption(
        "Give a topic and a goal. The agent plans the work, searches credible sources, "
        "downloads and reads papers, and writes a cited report on its own, without asking "
        "you anything along the way. Each research gets its own folder in the library."
    )
    st.pills(
        "Start from an example",
        [b.display_title for b in EXAMPLE_BRIEFS],
        key="example_pick",
        on_change=_use_example,
    )
    st.text_area(
        "Topic",
        key="f_topic",
        height=90,
        max_chars=2000,
        persist_state="session",
        placeholder="What should be researched? e.g. Sodium-ion compared with LFP batteries "
        "for grid-scale energy storage",
    )
    st.text_area(
        "Goal",
        key="f_goal",
        height=90,
        max_chars=2000,
        persist_state="session",
        placeholder="What should the research achieve, decide or recommend? e.g. Assess "
        "whether sodium-ion is a credible alternative for projects starting in the next "
        "five years",
    )
    st.radio(
        "Depth",
        list(DEPTHS),
        key="f_depth",
        horizontal=True,
        persist_state="session",
        format_func=lambda d: d.capitalize(),
        captions=[
            f"{p.max_searches} searches · {p.max_paper_reads} papers read · up to \\${p.budget_usd:.0f}"
            for p in DEPTHS.values()
        ],
    )
    preset = DEPTHS[st.session_state.get("f_depth") or DEFAULT_DEPTH]
    with st.expander("More options", icon=":material/tune:"):
        st.text_area(
            "Research questions",
            key="f_questions",
            height=110,
            persist_state="session",
            placeholder="One per line. Leave blank and the agent works out the questions itself.",
        )
        left, right = st.columns(2)
        with left:
            st.text_area(
                "Audience", key="f_audience", height=80, persist_state="session",
                placeholder=f"Default: {DEFAULTS['audience']}",
            )
        with right:
            st.text_area(
                "Scope", key="f_scope", height=80, persist_state="session",
                placeholder=f"Default: {DEFAULTS['scope']}",
            )
        st.text_area(
            "Deliverable", key="f_deliverable", height=80, persist_state="session",
            placeholder=f"Default: {DEFAULTS['deliverable']}",
        )
        st.text_area(
            "Success criteria",
            key="f_criteria",
            height=100,
            persist_state="session",
            placeholder="One per line. Default: every question answered; key claims tied to "
            "cited sources; recent work included and evidence strength stated; "
            "disagreements and open questions reported.",
        )
        sources, effort, budget = st.columns(3)
        with sources:
            st.number_input(
                "Minimum sources", key="f_min_sources", value=None, min_value=1, max_value=100,
                step=1, persist_state="session", placeholder=f"Default: {preset.min_sources}",
            )
        with effort:
            st.selectbox(
                "Effort", EFFORT_CHOICES, key="f_effort", index=EFFORT_CHOICES.index(DEFAULT_EFFORT),
                persist_state="session", help="How hard Claude thinks at each step.",
            )
        with budget:
            st.number_input(
                "Budget cap (USD)", key="f_budget", value=None, min_value=0.25, max_value=100.0,
                step=0.5, format="%.2f", persist_state="session",
                placeholder=f"Default: {preset.budget_usd:.2f}",
                help="The run stops once its Claude cost reaches this.",
            )

    brief = form_brief()
    with st.expander("Preview what the agent receives", icon=":material/visibility:"):
        if brief is None:
            st.caption("Fill in the topic and the goal to see the brief.")
        else:
            st.code(render_brief(brief, DEPTHS[brief.depth]), language="markdown", wrap_lines=True)

    error = st.session_state.pop("form_error", None)
    if error:
        st.error(error, icon=":material/error:")
    blocked = None if has_credentials() else "missing-key"
    capacity = manager.can_start("research")
    budget_usd = st.session_state.get("f_budget") or preset.budget_usd
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button(
            "Start research",
            type="primary",
            icon=":material/rocket_launch:",
            on_click=_start_research,
            disabled=bool(blocked or capacity),
        )
        st.caption(
            f"Billed to your Anthropic and Tavily accounts. This run stops at "
            f"\\${float(budget_usd):.2f}."
        )
    if blocked:
        st.warning(
            "No Claude API key found. Copy `.env.example` to `.env`, set `ANTHROPIC_API_KEY`, "
            "and restart the app. You can still browse the library.",
            icon=":material/key:",
        )
    elif capacity:
        st.info(capacity, icon=":material/hourglass_top:")
    if not os.environ.get("TAVILY_API_KEY", "").strip():
        st.caption(
            ":orange[:material/warning:] TAVILY_API_KEY is not set, so searches use Tavily's "
            "rate-limited keyless mode, which a research run will probably exceed."
        )


# --- Research folder ------------------------------------------------------------


@st.fragment(run_every=LIVE_REFRESH_S)
def live_research_panel(name: str) -> None:
    job = manager.get(name)
    if job is None:
        return
    snap = job.snapshot()
    if snap.done:
        st.rerun()  # show the finished run
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            label = "Stopping…" if snap.status == "stopping" else "Researching"
            st.markdown(
                f":blue[:material/progress_activity:] **{label}** "
                f":gray[· {duration_label(snap.elapsed_s)} elapsed]"
            )
            if st.button(
                "Stop", key=f"stop-{name}", icon=":material/stop_circle:",
                disabled=snap.status == "stopping",
                help="Stop the run. The plan and the papers so far are kept.",
            ):
                job.stop()
                st.rerun(scope="fragment")
        finished = sum(1 for s in snap.plan if s.status in ("done", "dropped"))
        if snap.plan:
            st.progress(
                finished / len(snap.plan), text=f"Plan: {finished} of {len(snap.plan)} steps finished"
            )
        else:
            st.progress(0.0, text="Planning…")
        searches, reads, pdfs, budget = st.columns(4)
        searches.metric("Searches", f"{snap.searches} / {snap.max_searches}")
        reads.metric("Papers read", f"{snap.papers_read} / {snap.max_paper_reads}")
        pdfs.metric("PDFs saved", snap.pdfs_saved)
        budget.metric("Budget cap", money(snap.budget_usd))
        plan_col, activity_col = st.columns(2, gap="large")
        with plan_col:
            st.markdown("**Plan**")
            if snap.plan:
                render_plan([(s.status, s.step) for s in snap.plan])
            else:
                st.caption("The agent is drafting its plan…")
        with activity_col:
            st.markdown("**Activity**")
            activity_feed(snap.events)
        if snap.text.strip():
            with st.expander("Agent's notes", icon=":material/notes:", key=f"notes-{name}"):
                st.markdown(md(snap.text))
    folder = get_folder(name)
    if folder and folder.papers:
        st.markdown(f"**Papers so far** :gray[· {len(folder.papers)}]")
        for paper in folder.papers:
            if st.button(
                plain(short(paper.title, 110)), key=f"live-{name}-{paper.file}",
                icon=":material/picture_as_pdf:", type="tertiary",
            ):
                go("paper", name, paper.file)


def _no_report_message(folder: QueryFolder, job_error: str | None) -> None:
    record = folder.record
    reason = str(record.get("stopped_reason") or "")
    budget = float((record.get("limits") or {}).get("budget_usd") or 0)
    hint = "Run it again with a higher budget, or choose a lighter depth."
    if folder.status == "running":
        st.info(
            "This run is going on in another window or terminal, so its progress isn't shown "
            "here. Its report appears in this folder when it finishes.",
            icon=":material/progress_activity:",
        )
        st.button("Refresh", icon=":material/refresh:", key="refresh-running")
    elif folder.status == "unfinished":
        st.info(
            "This run didn't finish: the app or terminal running it was closed before it "
            "ended. Its plan and brief are kept below; use **Run again** to start over.",
            icon=":material/hourglass_disabled:",
        )
    elif folder.status == "stopped":
        st.info("This run was stopped before it submitted a report.", icon=":material/stop_circle:")
    elif folder.status == "failed":
        message = job_error or (
            explain_record_error(record["error"], budget, hint) if record.get("error") else reason
        )
        st.error(f"The run stopped with an error. {md(message)}", icon=":material/error:")
    else:
        st.warning(f"The run ended without an accepted report: {md(reason)}.", icon=":material/report:")
    final = record.get("final_message")
    if final:
        with st.expander("The agent's last message", icon=":material/chat:"):
            st.markdown(md(final))


def research_folder_view(folder: QueryFolder) -> None:
    job = manager.get(folder.name)
    live = job is not None and not job.done
    record = folder.record
    depth = record.get("depth") or (folder.brief or {}).get("depth")
    meta = [
        when_label(folder.created),
        f"{depth} depth" if depth else "",
        money(record.get("cost_usd")) if record.get("cost_usd") is not None else "",
        duration_label(record.get("duration_s")) if record.get("duration_s") else "",
        f"{len(folder.papers)} papers",
    ]
    folder_header(folder, live_status(folder), meta)

    if live:
        live_research_panel(folder.name)
        prompt = read_text(folder.file("prompt.md"))
        if prompt:
            with st.expander("The brief", icon=":material/assignment:"):
                st.code(prompt, language="markdown", wrap_lines=True)
        return

    with st.container(horizontal=True):
        if folder.brief:
            st.button(
                "Run again", icon=":material/replay:", on_click=_run_again, args=(folder.brief,),
                help="Open this brief in the research form",
            )
        if folder.status != "running" and st.button("Delete", icon=":material/delete:", type="tertiary"):
            confirm_delete(folder.name, folder.title)

    report_text = read_text(folder.file("report.md"))
    tabs = st.tabs(["Report", f"Papers ({len(folder.papers)})", "Plan", "Brief", "Details"])
    with tabs[0]:
        if report_text:
            st.download_button(
                "Download report", report_text, file_name=f"{folder.name}.md",
                mime="text/markdown", icon=":material/download:", on_click="ignore",
            )
            st.markdown(body(strip_title(report_text)))
        else:
            _no_report_message(folder, job.snapshot().error if job else None)
    with tabs[1]:
        paper_cards(folder.papers, key=f"papers-{folder.name}")
    with tabs[2]:
        steps, footer = plan_from_markdown(read_text(folder.file("plan.md")))
        if steps:
            render_plan(steps)
            if footer:
                st.caption(plain(footer))
        else:
            st.caption("No plan was recorded.")
    with tabs[3]:
        prompt = read_text(folder.file("prompt.md"))
        if prompt:
            st.caption("Exactly what the agent received at the start of the run:")
            st.code(prompt, language="markdown", wrap_lines=True)
        else:
            st.caption("No brief was recorded.")
    with tabs[4]:
        _research_details(folder)


def _research_details(folder: QueryFolder) -> None:
    record = folder.record
    if not record:
        st.caption("No run record (run.json) was written: the run did not finish.")
        st.caption(f"Folder: `{display_path(folder.path)}`")
        return
    limits = record.get("limits") or {}
    searches, reads, sources, submissions = st.columns(4)
    searches.metric("Searches", f"{record.get('searches', 0)} / {limits.get('max_searches', '?')}")
    reads.metric(
        "Papers read", f"{len(record.get('papers_read') or [])} / {limits.get('max_paper_reads', '?')}"
    )
    sources.metric("Sources cited", f"{record.get('cited_sources', 0)} (min {limits.get('min_sources', '?')})")
    submissions.metric(
        "Report submissions", record.get("submissions", 0),
        help=f"{record.get('rejections', 0)} rejected by the goal check",
    )
    criteria = record.get("criteria") or []
    if criteria:
        st.markdown("**Success criteria** :gray[(the agent's own check)]")
        st.dataframe(
            [
                {"Criterion": c.get("criterion", ""), "Met": bool(c.get("met")), "How": c.get("how", "")}
                for c in criteria
            ],
            hide_index=True,
            column_config={"Met": st.column_config.CheckboxColumn(width="small")},
        )
    lines = [
        f"- Ended: {plain(record.get('stopped_reason') or 'n/a')}",
        f"- Cost: {money(record.get('cost_usd'))} of a {money(limits.get('budget_usd'))} cap, "
        f"in {duration_label(record.get('duration_s'))}",
        f"- Continuation messages sent: {record.get('continuations', 0)}",
        f"- Folder: `{display_path(folder.path)}`",
    ]
    st.markdown("\n".join(lines).replace("$", "\\$"))
    if record.get("session_id"):
        st.caption("Session ID (continue it in the terminal with `python main.py --resume ID --chat`):")
        st.code(record["session_id"], language=None)


# --- Chat -----------------------------------------------------------------------


def new_chat() -> dict[str, Any]:
    return {"session_id": None, "research": ResearchState(echo=False), "turns": []}


def _turn_from_folder(folder: QueryFolder) -> dict[str, Any]:
    job = manager.get(folder.name)
    running = job is not None and not job.done
    return {
        "question": str(folder.record.get("question") or folder.title),
        "folder": folder.name,
        "status": "running" if running else folder.status,
        "answer": str(folder.record.get("answer") or ""),
        "error": explain_record_error(folder.record["error"], DEFAULT_MAX_BUDGET_USD, "")
        if folder.record.get("error")
        else None,
        "cost_usd": folder.record.get("cost_usd"),
    }


def continue_conversation(session_id: str) -> None:
    turns = [_turn_from_folder(f) for f in conversation_folders(session_id)]
    st.session_state.chat = {
        "session_id": session_id,
        "research": ResearchState(echo=False),
        "turns": turns,
    }
    go("chat", rerun=False)


def sync_chat(chat: dict[str, Any]) -> None:
    """Bring finished questions in from their jobs (or folders, after a restart)."""
    for turn in chat["turns"]:
        if turn["status"] != "running":
            continue
        job = manager.get(turn["folder"])
        if job is not None and not job.done:
            continue
        folder = get_folder(turn["folder"])
        snap = job.snapshot() if job is not None else None
        turn["status"] = folder.status if folder else (snap.status if snap else "unfinished")
        turn["answer"] = (snap.answer if snap else "") or (str(folder.record.get("answer") or "") if folder else "")
        turn["error"] = snap.error if snap else None
        turn["cost_usd"] = snap.cost_usd if snap else (folder.record.get("cost_usd") if folder else None)
        if snap and snap.session_id:
            chat["session_id"] = snap.session_id


def ask_chat(question: str) -> None:
    question = question.strip()
    if not question:
        return
    chat = st.session_state.chat
    try:
        job = manager.start_chat(
            question,
            research=chat["research"],
            resume=chat["session_id"],
            effort=st.session_state.get("chat_effort") or DEFAULT_EFFORT,
            budget_usd=float(st.session_state.get("chat_budget") or DEFAULT_MAX_BUDGET_USD),
        )
    except CapacityError as e:
        st.session_state.chat_error = str(e)
        return
    except OSError as e:
        st.session_state.chat_error = f"Could not create the folder for this question: {e}"
        return
    chat["turns"].append(
        {"question": question, "folder": job.name, "status": "running", "answer": "", "error": None,
         "cost_usd": None}
    )


def _use_starter() -> None:
    title = st.session_state.get("starter_pick")
    example = next((e for e in EXAMPLES if e.title == title), None)
    st.session_state.starter_pick = None
    if example is not None:
        ask_chat(example.prompt)


@st.fragment(run_every=0.8)
def live_chat_turn(name: str) -> None:
    job = manager.get(name)
    if job is None:
        return
    snap: JobSnapshot = job.snapshot()
    if snap.done:
        st.rerun()  # show the finished answer
    event = snap.last_event
    status = (
        "Stopping…" if snap.status == "stopping"
        else f"{EVENT_ICON.get(event.kind, '')} {plain(short(event.message, 110))}" if event
        else "Thinking…"
    )
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f"{status} :gray[· {duration_label(snap.elapsed_s)}]")
        if st.button(
            "Stop", key=f"stop-{name}", icon=":material/stop_circle:", type="tertiary",
            disabled=snap.status == "stopping",
        ):
            job.stop()
            st.rerun(scope="fragment")
    if snap.text.strip():
        st.markdown(body(snap.text) + " ▍")


def _turn_footer(turn: dict[str, Any]) -> None:
    folder = get_folder(turn["folder"])
    if folder is None:
        return
    parts = [f":material/folder: {len(folder.papers)} paper(s)"]
    if turn.get("cost_usd") is not None:
        parts.append(money(turn["cost_usd"]).replace("$", "\\$"))
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.caption(" · ".join(parts))
        if st.button("Open folder", key=f"turn-{folder.name}", icon=":material/folder_open:", type="tertiary"):
            go("folder", folder.name)
        for paper in folder.papers[:6]:
            if st.button(
                plain(short(paper.title, 40)), key=f"turn-{folder.name}-{paper.file}",
                icon=":material/picture_as_pdf:", type="tertiary", help=paper.title,
            ):
                go("paper", folder.name, paper.file)


def render_turn(turn: dict[str, Any]) -> None:
    with st.chat_message("user"):
        st.markdown(md(turn["question"]))
    with st.chat_message("assistant"):
        if turn["status"] == "running":
            live_chat_turn(turn["folder"])
            return
        if turn["answer"]:
            st.markdown(body(turn["answer"]))
        elif turn["status"] == "stopped":
            st.caption(":material/stop_circle: Stopped before answering.")
        elif turn["status"] == "unfinished":
            st.caption(":material/hourglass_disabled: Not answered: the app was closed while it ran.")
        if turn.get("error"):
            st.error(md(turn["error"]), icon=":material/error:")
        _turn_footer(turn)


def chat_view() -> None:
    chat = st.session_state.setdefault("chat", new_chat())
    sync_chat(chat)
    busy = any(t["status"] == "running" for t in chat["turns"])

    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("## Research chat")
        st.space("stretch")
        if st.button("New conversation", icon=":material/add_comment:", disabled=busy):
            st.session_state.chat = new_chat()
            st.rerun()
        with st.popover("Settings", icon=":material/tune:"):
            st.selectbox(
                "Effort", EFFORT_CHOICES, key="chat_effort", index=EFFORT_CHOICES.index(DEFAULT_EFFORT),
                persist_state="session", help="How hard Claude thinks. Lower is faster and cheaper.",
            )
            st.number_input(
                "Budget per question (USD)", key="chat_budget", value=DEFAULT_MAX_BUDGET_USD,
                min_value=0.1, max_value=20.0, step=0.5, format="%.2f", persist_state="session",
            )
    st.caption(
        "A conversation with memory, tuned for health and physiology questions. Each question "
        "gets its own folder in the library with the papers found for it. For other fields, or "
        "a full report, use Research."
    )
    if chat["session_id"]:
        st.caption(f"Session `{chat['session_id']}`")

    if not chat["turns"]:
        st.pills(
            "Try a question",
            [e.title for e in EXAMPLES],
            key="starter_pick",
            on_change=_use_starter,
            disabled=not has_credentials(),
        )
    for turn in chat["turns"]:
        render_turn(turn)

    error = st.session_state.pop("chat_error", None)
    if error:
        st.error(error, icon=":material/error:")
    if not has_credentials():
        st.warning(
            "No Claude API key found. Set `ANTHROPIC_API_KEY` in `.env` and restart the app.",
            icon=":material/key:",
        )
    question = st.chat_input(
        "Answering…" if busy else "Ask a research question",
        key="chat_question",
        max_chars=4000,
        disabled=busy or not has_credentials(),
    )
    if question:
        ask_chat(question)
        st.rerun()


# --- Chat folder, earlier downloads, paper ---------------------------------------


def chat_folder_view(folder: QueryFolder) -> None:
    job = manager.get(folder.name)
    live = job is not None and not job.done
    record = folder.record
    meta = [
        when_label(folder.created),
        money(record.get("cost_usd")) if record.get("cost_usd") is not None else "",
        duration_label(record.get("duration_s")) if record.get("duration_s") else "",
        f"{len(folder.papers)} papers",
    ]
    folder_header(folder, live_status(folder), meta)
    with st.container(horizontal=True):
        if folder.session_id:
            st.button(
                "Continue this conversation", icon=":material/forum:",
                on_click=continue_conversation, args=(folder.session_id,),
                help="Open the conversation in the chat with all its questions",
            )
        if not live and folder.status != "running" and st.button(
            "Delete", icon=":material/delete:", type="tertiary"
        ):
            confirm_delete(folder.name, folder.title)

    st.markdown("#### Answer")
    if live:
        live_chat_turn(folder.name)
    elif record.get("answer"):
        st.markdown(body(record["answer"]))
    elif folder.status == "running":
        st.info(
            "This question is being answered in another window or terminal. The answer "
            "appears here when it's done.",
            icon=":material/progress_activity:",
        )
        st.button("Refresh", icon=":material/refresh:", key="refresh-running")
    elif record.get("error"):
        st.error(
            md(explain_record_error(record["error"], DEFAULT_MAX_BUDGET_USD, "Raise the budget per question.")),
            icon=":material/error:",
        )
    else:
        st.caption("No answer was saved.")
    st.markdown(f"#### Papers :gray[· {len(folder.papers)}]")
    paper_cards(folder.papers, key=f"papers-{folder.name}")


def legacy_folder_view(folder: QueryFolder) -> None:
    folder_header(folder, "archive", [f"{len(folder.papers)} papers", display_path(folder.path)])
    st.caption(
        "Papers downloaded before each request got a folder of its own. New papers go into "
        "the folder of the research or question that found them."
    )
    paper_cards(folder.papers, key="papers-legacy")


def folder_view(name: str | None) -> None:
    folder = get_folder(name)
    if folder is None:
        st.warning("This folder no longer exists.", icon=":material/folder_off:")
        if st.button("Start a new research", icon=":material/add:"):
            go("research")
        return
    if folder.kind == LEGACY:
        legacy_folder_view(folder)
    elif folder.kind == CHAT:
        chat_folder_view(folder)
    else:
        research_folder_view(folder)


def paper_view(folder_name: str | None, file_name: str | None) -> None:
    found = get_paper(folder_name, file_name)
    if found is None:
        st.warning("This paper is no longer available.", icon=":material/description:")
        if st.button("Back to the library", icon=":material/arrow_back:"):
            go("folder", folder_name) if get_folder(folder_name) else go("research")
        return
    folder, paper = found
    index = folder.papers.index(paper)
    with st.container(horizontal=True, vertical_alignment="center"):
        if st.button(plain(short(folder.title, 60)), icon=":material/arrow_back:", type="tertiary"):
            go("folder", folder.name)
        st.space("stretch")
        st.caption(f"Paper {index + 1} of {len(folder.papers)}")
        previous = folder.papers[index - 1] if index > 0 else None
        following = folder.papers[index + 1] if index + 1 < len(folder.papers) else None
        if st.button("Previous", icon=":material/chevron_left:", disabled=previous is None):
            go("paper", folder.name, previous.file)
        if st.button("Next", icon=":material/chevron_right:", icon_position="right", disabled=following is None):
            go("paper", folder.name, following.file)

    st.markdown(f"### {plain(paper.title)}")
    try:
        mtime = paper.path.stat().st_mtime
        data = paper.path.read_bytes()
    except OSError as e:
        st.error(f"Could not open the file: {e}", icon=":material/error:")
        return
    pages = page_count(str(paper.path), mtime)
    details = [paper.source, f"{pages} pages" if pages else "", size_label(len(data)), paper.file]
    st.caption(" · ".join(plain(d) for d in details if d))
    if paper.query:
        st.caption(f":material/search: Found by the search “{plain(paper.query)}”")
    with st.container(horizontal=True):
        st.download_button(
            "Download PDF", data, file_name=paper.file, mime="application/pdf",
            icon=":material/download:", on_click="ignore",
        )
        if paper.url:
            st.link_button("Open the source", paper.url, icon=":material/open_in_new:")
    try:
        st.pdf(data, height=PDF_HEIGHT, key=f"pdf-{folder.name}-{paper.file}")
    except Exception as e:  # noqa: BLE001 - e.g. the streamlit-pdf component is missing
        st.info(
            f"The built-in PDF viewer isn't available ({e}). Install it with "
            "`pip install streamlit[pdf]`, or download the PDF to read it.",
            icon=":material/picture_as_pdf:",
        )


# --- Page -----------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=":material/travel_explore:",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={"About": "Research agent built on the Claude Agent SDK."},
    )
    _setup_process()
    st.html(CSS)
    require_password()
    st.session_state.setdefault("f_depth", DEFAULT_DEPTH)
    init_navigation()
    show_queued_toast()
    sidebar()

    view = st.session_state.get("view")
    if view == "chat":
        chat_view()
    elif view == "folder":
        folder_view(st.session_state.get("folder"))
    elif view == "paper":
        paper_view(st.session_state.get("folder"), st.session_state.get("paper"))
    else:
        research_view()


main()
