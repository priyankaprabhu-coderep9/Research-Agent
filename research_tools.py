"""
Step 3 tools: web research and PDF handling for the research agent.

Three custom tools, served to Claude from this process by an in-process MCP
server (``create_sdk_mcp_server``):

- ``web_search``    searches the web with Tavily, limited to credible research
                    sources, and labels each result as a PDF or an article
- ``download_pdfs`` saves the PDFs that web_search found into the papers folder
                    of the current request (``ResearchState.papers_dir``)
- ``read_pdf``      extracts the text of a downloaded PDF so Claude can read it

Claude sees them as ``mcp__research__web_search`` and so on (``TOOL_NAMES``).

download_pdfs only fetches URLs that web_search returned in this run, so Claude
cannot be steered into downloading from arbitrary addresses.

Every user request (a research run, or one chat question) has its own folder
under research_runs/ (see research_library.py), and its PDFs go into that
folder's papers/ subfolder, with an index.json listing each paper's title,
source URL and the search that found it. ``PAPERS_DIR`` is only the default for
a ``ResearchState`` created without a folder (and where PDFs went before).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import httpx
from claude_agent_sdk import ToolAnnotations, create_sdk_mcp_server, tool
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from tavily import AsyncTavilyClient
from tavily.errors import (
    BadRequestError,
    ForbiddenError,
    InvalidAPIKeyError,
    UsageLimitExceededError,
)
from tavily.errors import TimeoutError as TavilyTimeoutError

# pypdf logs a warning for every font it cannot fully decode; the text still comes
# through, and the warnings would bury the agent's output.
logging.getLogger("pypdf").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)

SERVER_NAME = "research"
PROJECT_DIR = Path(__file__).resolve().parent
# The shared folder PDFs went to before each request got a folder of its own.
PAPERS_DIR = PROJECT_DIR / "papers"
# Written next to the PDFs in each papers folder: title, URL and search per file.
PAPER_INDEX = "index.json"

# Credible sources, grouped by field. web_search results are restricted to
# these domains and their subdomains (Tavily accepts up to 300).
_MULTIDISCIPLINARY = (
    "nature.com", "science.org", "pnas.org", "cell.com", "sciencedirect.com",
    "link.springer.com", "onlinelibrary.wiley.com", "academic.oup.com", "tandfonline.com",
    "journals.sagepub.com", "cambridge.org", "journals.plos.org", "frontiersin.org",
    "royalsocietypublishing.org", "annualreviews.org", "jstor.org", "semanticscholar.org",
    "europepmc.org",
)
_HEALTH_LIFE_SCIENCES = (
    "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov", "cochranelibrary.com", "thelancet.com",
    "bmj.com", "nejm.org", "jamanetwork.com", "annals.org", "ashpublications.org",
    "ajcn.nutrition.org", "karger.com", "elifesciences.org", "who.int", "nih.gov", "cdc.gov",
    "nice.org.uk", "efsa.europa.eu", "ema.europa.eu", "fda.gov", "nhs.uk", "acog.org",
)
_COMPUTING_ENGINEERING = (
    "arxiv.org", "openreview.net", "aclanthology.org", "dl.acm.org", "ieeexplore.ieee.org",
    "proceedings.neurips.cc", "papers.nips.cc", "proceedings.mlr.press", "jmlr.org",
    "usenix.org", "nist.gov",
)
_PHYSICAL_SCIENCES = (
    "journals.aps.org", "iopscience.iop.org", "pubs.acs.org", "pubs.rsc.org", "pubs.aip.org",
)
_ENERGY_CLIMATE_ENVIRONMENT = (
    "iea.org", "irena.org", "nrel.gov", "energy.gov", "eia.gov", "ipcc.ch", "noaa.gov",
    "nasa.gov", "unep.org", "copernicus.eu", "eea.europa.eu", "epa.gov", "ourworldindata.org",
)
_ECONOMICS_SOCIAL_POLICY = (
    "nber.org", "ssrn.com", "aeaweb.org", "oecd.org", "imf.org", "worldbank.org", "ilo.org",
    "bis.org", "federalreserve.gov", "bls.gov", "census.gov", "ons.gov.uk", "ec.europa.eu",
    "brookings.edu", "cepr.org", "rand.org", "pewresearch.org", "un.org", "apa.org",
)
# Preprint servers: findings there are not (yet) peer reviewed.
PREPRINT_DOMAINS: tuple[str, ...] = (
    "arxiv.org", "medrxiv.org", "biorxiv.org", "chemrxiv.org", "ssrn.com", "osf.io",
    "researchsquare.com", "preprints.org",
)
CREDIBLE_DOMAINS: tuple[str, ...] = tuple(
    dict.fromkeys(
        _MULTIDISCIPLINARY
        + _HEALTH_LIFE_SCIENCES
        + _COMPUTING_ENGINEERING
        + _PHYSICAL_SCIENCES
        + _ENERGY_CLIMATE_ENVIRONMENT
        + _ECONOMICS_SOCIAL_POLICY
        + PREPRINT_DOMAINS
    )
)

MAX_RESULTS_LIMIT = 15
MAX_PDF_BYTES = 40 * 1024 * 1024
DOWNLOAD_TIMEOUT_S = 60.0
PARALLEL_DOWNLOADS = 4
# Many publishers refuse requests that don't look like a browser.
DOWNLOAD_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*;q=0.8",
}
READ_CHARS_LIMIT = 60_000


def _log(message: str) -> None:
    """Show tool activity in the terminal, between Claude's streamed text."""
    sys.stdout.write(f"\n  [{message}]\n")
    sys.stdout.flush()


def _text(text: str, *, error: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if error:
        result["is_error"] = True
    return result


def is_pdf_url(url: str) -> bool:
    """Whether a URL points at a PDF file rather than a web page."""
    path = urlparse(url).path.lower().rstrip("/")
    return (
        path.endswith(".pdf")
        or "/pdf/" in path + "/"  # PMC (/pdf/), arXiv-style (/pdf/<id>), etc.
        or path.endswith("/pdf")
        or "/pdfdirect/" in path
        or "/epdf/" in path
    )


def _domain(url: str) -> str:
    host = urlparse(url).hostname or ""
    return host.removeprefix("www.")


def display_path(path: Path) -> str:
    """A path relative to the project folder, for messages."""
    try:
        return path.resolve().relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return str(path)


@dataclass
class FoundPdf:
    url: str
    title: str
    query: str = ""  # the web_search query that found it
    saved_as: Path | None = None
    failed: bool = False  # the last download attempt failed


URL_PATTERN = re.compile(r"""https?://[^\s<>"'`]+""")
DOI_PATTERN = re.compile(r"""\b(10\.\d{4,9}/[^\s"'<>]+)""")
DOI_HOSTS = ("doi.org", "dx.doi.org")
_TRAILING = ".,;:!?*_'\""


def _trim(token: str) -> str:
    """Drop punctuation that ends a sentence or a Markdown link, not the URL."""
    while token:
        if token[-1] in _TRAILING:
            token = token[:-1]
        elif token[-1] == ")" and token.count("(") < token.count(")"):
            token = token[:-1]
        elif token[-1] == "]" and token.count("[") < token.count("]"):
            token = token[:-1]
        else:
            break
    return token


def find_urls(text: str) -> list[str]:
    """The http(s) URLs in a piece of text or Markdown, in order."""
    return [u for u in (_trim(m) for m in URL_PATTERN.findall(text)) if u]


def find_dois(text: str) -> set[str]:
    return {_trim(d).lower() for d in DOI_PATTERN.findall(text)}


ARXIV_ID = re.compile(r"^/(?:abs|pdf|html)/(.+?)(?:v\d+)?(?:\.pdf)?$")
PMC_ARTICLE = re.compile(r"/(?:pmc/)?articles/(PMC\d+)")


def normalize_url(url: str) -> str:
    """A comparable form of a URL: no scheme, www., fragment or trailing slash.

    Different addresses for the same paper compare equal: arXiv abstract, PDF
    and versioned links, and the old and new PMC article addresses.
    """
    parts = urlparse(url.strip())
    host = (parts.hostname or "").lower().removeprefix("www.")
    path = unquote(parts.path).rstrip("/")
    if host == "arxiv.org" and (m := ARXIV_ID.match(path)):
        return f"arxiv.org/abs/{m.group(1)}"
    if host.endswith("ncbi.nlm.nih.gov") and (m := PMC_ARTICLE.search(path)):
        return f"pmc/{m.group(1)}"
    return f"{host}{path}" + (f"?{parts.query}" if parts.query else "")


# Receives tool activity: (kind, message). Kinds: search, pdf, read, warning,
# and from the autonomous agent plan, report and round.
EventListener = Callable[[str, str], None]


class ResearchState:
    """What the tools have found, saved and read in this run, shared by the tools.

    ``papers_dir`` is where download_pdfs saves PDFs: the papers folder of the
    current request. Chat points it at a new folder for every question, so a
    state that lives for a whole conversation can hold papers saved in several
    folders.

    ``max_searches`` and ``max_paper_reads`` are optional limits for autonomous
    runs; when one is reached the tool says so instead of running. Chat leaves
    them unset. ``seen_urls`` and ``seen_dois`` hold every URL and DOI that
    appeared in tool output, so a report's citations can be checked against
    what was actually found.

    Tool activity is printed as ``[...]`` lines when ``echo`` is on (the CLI)
    and passed to ``listener`` if one is set (the web interface).
    """

    def __init__(
        self,
        *,
        max_searches: int | None = None,
        max_paper_reads: int | None = None,
        papers_dir: Path = PAPERS_DIR,
        listener: EventListener | None = None,
        echo: bool = True,
    ) -> None:
        self.pdfs: dict[str, FoundPdf] = {}  # keyed by URL, in the order found
        self.max_searches = max_searches
        self.max_paper_reads = max_paper_reads
        self.papers_dir = papers_dir
        self.listener = listener
        self.echo = echo
        self.searches = 0
        self.papers_read: set[str] = set()
        self.seen_urls: set[str] = set()
        self.seen_dois: set[str] = set()

    def log(self, message: str, kind: str = "info") -> None:
        """Report tool activity: print it (if echo is on) and tell the listener."""
        if self.echo:
            _log(message)
        self.notify(kind, message)

    def notify(self, kind: str, message: str) -> None:
        """Tell the listener only. A failing listener never stops the research."""
        if self.listener is None:
            return
        try:
            self.listener(kind, message)
        except Exception:  # noqa: BLE001 - a display problem must not end a run
            logger.exception("research event listener failed")

    def saved_file(self, name: str) -> Path | None:
        """The saved PDF with this file name: in the current papers folder, or
        saved earlier in this conversation into another request's folder."""
        name = Path(name).name  # never leave the papers folders
        if not name:
            return None
        path = self.papers_dir / name
        if path.is_file():
            return path
        for pdf in self.pdfs.values():
            if pdf.saved_as is not None and pdf.saved_as.name == name and pdf.saved_as.is_file():
                return pdf.saved_as
        return None

    def record_seen(self, text: str) -> None:
        self.seen_urls.update(normalize_url(u) for u in find_urls(text))
        self.seen_dois.update(find_dois(text))

    def has_seen(self, url: str) -> bool:
        """Whether a URL (or the DOI behind a doi.org link) appeared in tool output."""
        if normalize_url(url) in self.seen_urls:
            return True
        parts = urlparse(url)
        if (parts.hostname or "").lower().removeprefix("www.") in DOI_HOSTS:
            return unquote(parts.path).strip("/").lower() in self.seen_dois
        return False

    @property
    def saved_pdfs(self) -> list[FoundPdf]:
        return [p for p in self.pdfs.values() if p.saved_as is not None]

    def usage(self) -> str:
        """How much of the run's limits has been used, e.g. 'searches 3/12'."""
        parts = [f"searches {self.searches}/{self.max_searches or 'no limit'}"]
        parts.append(f"papers read {len(self.papers_read)}/{self.max_paper_reads or 'no limit'}")
        return ", ".join(parts)


# --- web_search -------------------------------------------------------------

WEB_SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": (
                "What to search for, written as a focused research query, for example "
                "'alternate-day oral iron supplementation women randomized trial'."
            ),
        },
        "max_results": {
            "type": "integer",
            "minimum": 1,
            "maximum": MAX_RESULTS_LIMIT,
            "description": "How many results to return (default 8).",
        },
        "time_range": {
            "type": "string",
            "enum": ["month", "year"],
            "description": "Only return results published in the last month or year.",
        },
        "start_date": {
            "type": "string",
            "description": "Only return results published after this date (YYYY-MM-DD).",
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}


# PMC answers automated requests for its PDF links with a bot check. NCBI
# publishes the open-access PMC papers, PDFs included, as an AWS Open Data
# bucket intended for programmatic access, so PMC PDFs are fetched from there.
PMC_OPEN_DATA = "https://pmc-oa-opendata.s3.amazonaws.com"
PMC_ID = re.compile(r"/(PMC\d+)")
PMC_PDF_KEY = re.compile(r"<Key>((PMC\d+)\.(\d+)/\2\.\3\.pdf)</Key>")
# Article pages whose PDF can't be looked up (PubMed has abstracts only; Europe
# PMC blocks automated requests).
NO_PDF_LOOKUP_DOMAINS = ("pubmed.ncbi.nlm.nih.gov", "europepmc.org")
PDF_META = re.compile(
    r"""<meta[^>]+name=["']citation_pdf_url["'][^>]+content=["']([^"']+)["']""", re.I
)
PAGE_LOOKUP_TIMEOUT_S = 10.0
PAGE_LOOKUP_BYTES = 400_000


def _in_domains(url: str, domains: tuple[str, ...]) -> bool:
    host = _domain(url)
    return any(host == d or host.endswith("." + d) for d in domains)


async def _pmc_pdf_link(client: httpx.AsyncClient, pmcid: str) -> str | None:
    """The PDF of the latest version of an open-access PMC paper, if there is one."""
    try:
        response = await client.get(
            f"{PMC_OPEN_DATA}/", params={"list-type": "2", "prefix": f"{pmcid}."}
        )
    except httpx.HTTPError:
        return None
    if response.status_code != 200:
        return None
    versions = [(int(m.group(3)), m.group(1)) for m in PMC_PDF_KEY.finditer(response.text)]
    return f"{PMC_OPEN_DATA}/{max(versions)[1]}" if versions else None


async def _find_pdf_link(client: httpx.AsyncClient, page_url: str) -> str | None:
    """The PDF behind an article page, if one can be found.

    PMC papers come from NCBI's open-data bucket. For other journals the page's
    ``citation_pdf_url`` meta tag (the tag Google Scholar reads) is used; only
    the start of the page is fetched. Some publishers refuse automated requests,
    and then no PDF is found.
    """
    if _in_domains(page_url, NO_PDF_LOOKUP_DOMAINS):
        return None
    if _in_domains(page_url, ("ncbi.nlm.nih.gov",)):
        match = PMC_ID.search(urlparse(page_url).path)
        return await _pmc_pdf_link(client, match.group(1)) if match else None
    try:
        async with client.stream("GET", page_url) as response:
            if response.status_code != 200:
                return None
            html = bytearray()
            async for chunk in response.aiter_bytes():
                html.extend(chunk)
                if len(html) >= PAGE_LOOKUP_BYTES or b"</head>" in html:
                    break
    except httpx.HTTPError:
        return None
    match = PDF_META.search(html.decode("utf-8", errors="replace"))
    if not match:
        return None
    pdf_url = match.group(1).replace("&amp;", "&")
    return pdf_url if pdf_url.startswith(("http://", "https://")) else None


def _format_results(query: str, results: list[dict[str, Any]], pdf_links: dict[str, str]) -> str:
    if not results:
        return (
            f"No results from credible research sources for: {query}\n"
            "Try a broader or differently worded query."
        )
    lines = [f"Search results for: {query}", ""]
    for i, r in enumerate(results, 1):
        url = r["url"]
        title = (r.get("title") or "(untitled)").strip()
        notes = []
        if _in_domains(url, PREPRINT_DOMAINS):
            notes.append("preprint, not peer reviewed")
        if r.get("published_date"):
            notes.append(f"published {r['published_date']}")
        note = f" ({'; '.join(notes)})" if notes else ""
        snippet = " ".join((r.get("content") or "").split())
        lines += [f"[{i}] {'PDF' if is_pdf_url(url) else 'Article'}: {title}", f"    URL: {url}"]
        if url in pdf_links:
            lines.append(f"    PDF: {pdf_links[url]}")
        lines += [
            f"    Source: {_domain(url)}{note} | relevance {r.get('score', 0):.2f}",
            f"    Excerpt: {snippet}",
            "",
        ]
    pdf_count = sum(1 for r in results if is_pdf_url(r["url"])) + len(pdf_links)
    lines.append(
        f"{pdf_count} PDF(s) found. "
        + ("Call download_pdfs to save them to the papers folder." if pdf_count else "")
    )
    return "\n".join(lines).rstrip()


def _make_web_search(state: ResearchState):
    @tool(
        "web_search",
        "Search the web for recent research papers, PDFs and articles from credible "
        "sources in any field: journals and publishers, literature databases (PubMed, "
        "Semantic Scholar, ACM, IEEE), preprint servers (arXiv, medRxiv, SSRN) and "
        "government and intergovernmental agencies (WHO, NIH, OECD, IEA, IPCC, World "
        "Bank). Use this for every web search. Each result is labelled PDF or Article and comes with "
        "its URL, source and an excerpt; an article whose full text is available as a "
        "PDF also gets a 'PDF:' link.",
        WEB_SEARCH_SCHEMA,
        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
    )
    async def web_search(args: dict[str, Any]) -> dict[str, Any]:
        query = args["query"].strip()
        max_results = min(int(args.get("max_results") or 8), MAX_RESULTS_LIMIT)
        if state.max_searches is not None and state.searches >= state.max_searches:
            state.log("search limit reached", "warning")
            return _text(
                f"The search limit for this run ({state.max_searches} searches) has been "
                "reached, so no search was run. Stop searching and work with the evidence "
                "you already have.",
                error=True,
            )
        state.log(f"web search: {query}", "search")
        # With no TAVILY_API_KEY the client runs in Tavily's rate-limited keyless mode.
        client = AsyncTavilyClient(api_key=os.environ.get("TAVILY_API_KEY") or None)
        common = dict(
            search_depth="advanced",
            topic="general",
            include_domains=list(CREDIBLE_DOMAINS),
            include_domains_mode="restrict",
            time_range=args.get("time_range"),
            start_date=args.get("start_date"),
        )
        try:
            # The plain search finds the best articles; a second one asking for
            # PDF files surfaces full papers that the first one rarely returns.
            main, pdf_only = await asyncio.gather(
                client.search(query, max_results=max_results, **common),
                client.search(f"{query} filetype:pdf", max_results=5, **common),
            )
        except UsageLimitExceededError as e:
            hint = (
                "" if os.environ.get("TAVILY_API_KEY")
                else " Add TAVILY_API_KEY to .env for a higher limit."
            )
            return _text(f"Tavily usage limit reached: {e}.{hint}", error=True)
        except (InvalidAPIKeyError, ForbiddenError) as e:
            return _text(f"Tavily rejected the API key: {e}", error=True)
        except BadRequestError as e:
            return _text(f"Tavily rejected the search: {e}", error=True)
        except (httpx.HTTPError, TavilyTimeoutError, asyncio.TimeoutError) as e:
            return _text(f"The search request failed: {e}", error=True)

        results = [r for r in main.get("results", []) if r.get("url")]
        seen = {r["url"] for r in results}
        for r in pdf_only.get("results", []):
            if r.get("url") and is_pdf_url(r["url"]) and r["url"] not in seen:
                results.append(r)
                seen.add(r["url"])

        # Look up the PDF behind each article page, in parallel.
        articles = [r["url"] for r in results if not is_pdf_url(r["url"])]
        async with httpx.AsyncClient(
            headers={**DOWNLOAD_HEADERS, "Accept": "text/html,*/*;q=0.8"},
            follow_redirects=True,
            timeout=PAGE_LOOKUP_TIMEOUT_S,
        ) as http:
            found = await asyncio.gather(*(_find_pdf_link(http, u) for u in articles))
        pdf_links = {page: pdf for page, pdf in zip(articles, found) if pdf}

        # Remember every PDF so download_pdfs may fetch it.
        for r in results:
            title = (r.get("title") or "").strip()
            pdf_url = r["url"] if is_pdf_url(r["url"]) else pdf_links.get(r["url"])
            if pdf_url:
                state.pdfs.setdefault(pdf_url, FoundPdf(url=pdf_url, title=title, query=query))

        state.searches += 1
        output = _format_results(query, results, pdf_links)
        state.record_seen(output)
        if state.max_searches is not None:
            output += f"\nSearches used in this run: {state.searches} of {state.max_searches}."
        pdfs = sum(1 for r in results if is_pdf_url(r["url"])) + len(pdf_links)
        state.log(f"found {len(results)} results, {pdfs} with a PDF", "search")
        return _text(output)

    return web_search


# --- download_pdfs ----------------------------------------------------------

DOWNLOAD_SCHEMA = {
    "type": "object",
    "properties": {
        "urls": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "PDF URLs from web_search results to download. Leave out to download "
                "every PDF that web_search has found so far and that isn't saved yet."
            ),
        },
    },
    "additionalProperties": False,
}


def _filename_for(pdf: FoundPdf) -> str:
    """A readable, stable file name: title words plus a short hash of the URL."""
    base = pdf.title or Path(unquote(urlparse(pdf.url).path)).stem or "paper"
    slug = re.sub(r"[^A-Za-z0-9]+", "-", base).strip("-").lower()[:70].rstrip("-") or "paper"
    digest = hashlib.sha1(pdf.url.encode()).hexdigest()[:8]
    return f"{slug}-{digest}.pdf"


async def _download_one(client: httpx.AsyncClient, pdf: FoundPdf, folder: Path) -> str:
    target = folder / _filename_for(pdf)
    if target.exists():
        pdf.saved_as = target
        return f"already saved: {target.name}"

    async with client.stream("GET", pdf.url) as response:
        if response.status_code != 200:
            return f"failed (HTTP {response.status_code}): {pdf.url}"
        declared = int(response.headers.get("content-length") or 0)
        if declared > MAX_PDF_BYTES:
            return f"skipped (larger than {MAX_PDF_BYTES // 2**20} MB): {pdf.url}"
        data = bytearray()
        async for chunk in response.aiter_bytes():
            data.extend(chunk)
            if len(data) > MAX_PDF_BYTES:
                return f"skipped (larger than {MAX_PDF_BYTES // 2**20} MB): {pdf.url}"

    # Publishers often answer a PDF link with an HTML login or cookie page.
    if not bytes(data[:1024]).lstrip().startswith(b"%PDF"):
        return f"failed (the server returned a web page, not a PDF; it may need a login or block automated downloads): {pdf.url}"

    tmp = target.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(target)
    pdf.saved_as = target
    return f"saved: {target.name} ({len(data) / 1024:.0f} KB)"


ARXIV_ID_PREFIX = re.compile(r"^\[\d{4}\.\d{4,5}(?:v\d+)?\]\s*")
FILE_LIKE_TITLE = re.compile(r"^[\w.\-]+$")  # '2025.emnlp-main.986.pdf', 'download'


def paper_title(title: str, path: Path) -> str:
    """A readable title for the paper index.

    Search results sometimes name a PDF by its file name ('2025.emnlp-main.986.pdf')
    or prefix the arXiv ID ('[2408.11049v2] MagicDec: ...'). The prefix is dropped,
    and a file-name title is replaced by the title stored in the PDF when it has a
    real one. Only the PDF's metadata is read, not its pages.
    """
    title = ARXIV_ID_PREFIX.sub("", title.strip())
    if title and not FILE_LIKE_TITLE.match(title):
        return title
    try:
        meta = PdfReader(path).metadata
        stored = " ".join(str(meta.title or "").split()) if meta else ""
    except Exception:  # pypdf raises many kinds of errors on damaged files
        stored = ""
    if len(stored.split()) >= 3 and not FILE_LIKE_TITLE.match(stored):
        return stored
    return title or path.stem


def write_paper_index(folder: Path, pdfs: list[FoundPdf]) -> None:
    """Record the title, URL and search of each PDF in folder/index.json.

    Entries already there are kept, so the index covers every PDF saved in the
    folder. The file is replaced in one step; failing to write it only costs
    the web interface some titles, so it is logged rather than raised.
    """
    path = folder / PAPER_INDEX
    try:
        existing = json.loads(path.read_text(encoding="utf-8")).get("papers", [])
    except (OSError, ValueError, AttributeError):
        existing = []
    entries = {e["file"]: e for e in existing if isinstance(e, dict) and e.get("file")}
    now = datetime.now().isoformat(timespec="seconds")
    for pdf in pdfs:
        if pdf.saved_as is None or pdf.saved_as.parent != folder:
            continue
        entries.setdefault(pdf.saved_as.name, {"saved_at": now})
        entries[pdf.saved_as.name].update(
            file=pdf.saved_as.name,
            title=paper_title(pdf.title, pdf.saved_as),
            url=pdf.url,
            query=pdf.query,
        )
    try:
        tmp = path.with_suffix(".json.part")
        tmp.write_text(
            json.dumps({"papers": list(entries.values())}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)
    except OSError:
        logger.exception("could not write %s", path)


def _make_download_pdfs(state: ResearchState):
    @tool(
        "download_pdfs",
        "Download PDFs found by web_search into the papers folder of this research "
        "request. With no arguments it downloads every PDF found so far in this "
        "conversation that isn't saved yet. Only URLs returned by web_search can be "
        "downloaded. Reports the saved file name for each PDF, which read_pdf accepts.",
        DOWNLOAD_SCHEMA,
        annotations=ToolAnnotations(openWorldHint=True),
    )
    async def download_pdfs(args: dict[str, Any]) -> dict[str, Any]:
        requested = args.get("urls")
        if requested:
            unknown = [u for u in requested if u not in state.pdfs]
            targets = [state.pdfs[u] for u in requested if u in state.pdfs]
        else:
            # Not the ones already saved (maybe in an earlier question's folder), nor
            # the ones that failed before: ask for those by URL to try again.
            unknown = []
            targets = [p for p in state.pdfs.values() if p.saved_as is None and not p.failed]

        lines: list[str] = []
        if unknown:
            lines.append("Not downloaded, because web_search did not return them as PDFs:")
            lines += [f"  - {u}" for u in unknown]
        if not targets:
            if not requested and state.pdfs:
                saved = state.saved_pdfs
                failed = sum(1 for p in state.pdfs.values() if p.failed)
                lines.append(
                    f"Every PDF found so far has been tried: {len(saved)} saved, {failed} could "
                    "not be downloaded. Search again to find more."
                )
                lines += [f"  - {p.saved_as.name}" for p in saved if p.saved_as]
                return _text("\n".join(lines))
            lines.append("There are no PDFs from web_search to download yet. Search first.")
            return _text("\n".join(lines), error=bool(unknown))

        folder = state.papers_dir
        state.log(f"downloading {len(targets)} PDF(s) to {display_path(folder)}/", "pdf")
        folder.mkdir(parents=True, exist_ok=True)
        limit = asyncio.Semaphore(PARALLEL_DOWNLOADS)

        async def guarded(client: httpx.AsyncClient, pdf: FoundPdf) -> str:
            async with limit:
                try:
                    outcome = await _download_one(client, pdf, folder)
                except httpx.HTTPError as e:
                    outcome = f"failed ({type(e).__name__}): {pdf.url}"
                pdf.failed = pdf.saved_as is None
                return outcome

        async with httpx.AsyncClient(
            headers=DOWNLOAD_HEADERS, follow_redirects=True, timeout=DOWNLOAD_TIMEOUT_S
        ) as client:
            outcomes = await asyncio.gather(*(guarded(client, p) for p in targets))

        write_paper_index(folder, targets)
        saved = sum(1 for o in outcomes if o.startswith(("saved", "already")))
        state.log(f"{saved} of {len(targets)} PDF(s) saved in {display_path(folder)}/", "pdf")
        lines.insert(0, f"{saved} of {len(targets)} PDFs are in the papers folder.")
        lines += [f"  - {o}" for o in outcomes]
        return _text("\n".join(lines))

    return download_pdfs


# --- read_pdf ---------------------------------------------------------------

READ_SCHEMA = {
    "type": "object",
    "properties": {
        "filename": {
            "type": "string",
            "description": "The file name download_pdfs reported for the paper.",
        },
        "start_page": {
            "type": "integer",
            "minimum": 1,
            "description": "First page to read (default 1).",
        },
        "end_page": {
            "type": "integer",
            "minimum": 1,
            "description": "Last page to read (default: as many as fit the size limit).",
        },
    },
    "required": ["filename"],
    "additionalProperties": False,
}


def _saved_papers(state: ResearchState) -> list[str]:
    names = {p.name for p in state.papers_dir.glob("*.pdf")} if state.papers_dir.is_dir() else set()
    names.update(p.saved_as.name for p in state.saved_pdfs if p.saved_as and p.saved_as.is_file())
    return sorted(names)


def _extract_text(path: Path, start: int, end: int | None) -> tuple[str, int, int, int]:
    """Return (text, first page read, last page read, total pages). Blocking."""
    reader = PdfReader(path)
    total = len(reader.pages)
    last = min(end or total, total)
    parts, size, page_no = [], 0, start - 1
    for page_no in range(start, last + 1):
        text = reader.pages[page_no - 1].extract_text() or ""
        chunk = f"\n--- page {page_no} ---\n{text.strip()}\n"
        if parts and size + len(chunk) > READ_CHARS_LIMIT:
            page_no -= 1
            break
        parts.append(chunk[:READ_CHARS_LIMIT])
        size += len(chunk)
    return "".join(parts), start, page_no, total


def _make_read_pdf(state: ResearchState):
    @tool(
        "read_pdf",
        "Extract the text of a PDF saved by download_pdfs, page by page, to read "
        "its methods, results and conclusions. Long papers are returned in parts: "
        "use start_page and end_page to read on. Scanned PDFs without a text layer "
        "return little or no text.",
        READ_SCHEMA,
        annotations=ToolAnnotations(readOnlyHint=True, maxResultSizeChars=READ_CHARS_LIMIT + 2_000),
    )
    async def read_pdf(args: dict[str, Any]) -> dict[str, Any]:
        name = Path(args["filename"]).name  # never leave the papers folders
        path = state.saved_file(name)
        if path is None:
            available = _saved_papers(state)
            listing = "\n".join(f"  - {n}" for n in available) or "  (none yet)"
            return _text(f"No saved paper named {name}. Saved papers:\n{listing}", error=True)

        limit = state.max_paper_reads
        if limit is not None and name not in state.papers_read and len(state.papers_read) >= limit:
            already = ", ".join(sorted(state.papers_read))
            return _text(
                f"The paper-reading limit for this run ({limit} papers) has been reached. "
                f"You can still read more pages of the papers already opened: {already}",
                error=True,
            )
        start = int(args.get("start_page") or 1)
        end = args.get("end_page")
        state.log(f"reading {name}" + (f" from page {start}" if start > 1 else ""), "read")
        try:
            text, first, last, total = await asyncio.to_thread(
                _extract_text, path, start, int(end) if end else None
            )
        except (PdfReadError, ValueError, OSError) as e:
            return _text(f"Could not read {name}: {e}", error=True)

        if start > total:
            return _text(f"{name} has only {total} pages.", error=True)
        if not text.strip():
            return _text(
                f"{name} pages {first}-{last} of {total} contain no extractable text "
                "(it may be a scanned image)."
            )
        state.papers_read.add(name)
        state.record_seen(text)
        more = f" Pages {last + 1}-{total} remain: call again with start_page={last + 1}." if last < total else ""
        return _text(f"{name}: pages {first}-{last} of {total}.{more}\n{text}")

    return read_pdf


# --- Server -----------------------------------------------------------------

TOOL_NAMES = [
    f"mcp__{SERVER_NAME}__{name}" for name in ("web_search", "download_pdfs", "read_pdf")
]


def build_research_server(state: ResearchState | None = None):
    """An in-process MCP server with the three research tools.

    Each conversation should get its own ``ResearchState`` so the PDFs that
    download_pdfs may fetch are the ones found in that conversation.
    """
    state = state or ResearchState()
    return create_sdk_mcp_server(
        name=SERVER_NAME,
        version="1.0.0",
        tools=[_make_web_search(state), _make_download_pdfs(state), _make_read_pdf(state)],
    )
