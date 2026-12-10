"""Research briefs: the step-one input for the autonomous research agent.

The autonomous agent never asks questions while it works, so everything it
needs has to be in the brief it starts from: the topic, what the research must
achieve, the questions to answer, who it is for, the scope, what to deliver and
how to tell the goal has been met. Fields left blank get documented defaults,
and the rendered brief tells the agent which ones were filled in for it.

A brief comes from the intake form (``python main.py --research``), from one of
the examples below (``--brief N``), or from a JSON file (``--brief-file``) with
the same keys as ``ResearchBrief``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from datetime import date
from pathlib import Path
from typing import Any, Literal

Depth = Literal["quick", "standard", "deep"]


@dataclass(frozen=True)
class DepthPreset:
    """How much work a run may do. The limits are enforced by the tools."""

    name: str
    max_searches: int
    max_paper_reads: int
    min_sources: int
    budget_usd: float
    description: str


DEPTHS: dict[str, DepthPreset] = {
    "quick": DepthPreset("quick", 6, 2, 4, 2.00, "a fast overview from a handful of key sources"),
    "standard": DepthPreset("standard", 12, 5, 6, 5.00, "a solid review of the main evidence"),
    "deep": DepthPreset(
        "deep", 25, 10, 10, 10.00, "a thorough review that follows leads and reads more papers"
    ),
}
DEFAULT_DEPTH: Depth = "standard"

# Used for optional fields the user leaves blank.
DEFAULTS: dict[str, Any] = {
    "audience": "An educated reader who is not a specialist in the field.",
    "scope": (
        "The most recent credible evidence (roughly the last five years), plus earlier "
        "landmark work where it is still the main evidence. Any country."
    ),
    "deliverable": (
        "A structured Markdown report of about 1,500-3,000 words: the bottom line first, "
        "findings organized by research question, a summary table where it helps, the "
        "strength of the evidence, open questions, and a numbered list of sources with URLs."
    ),
    "success_criteria": (
        "Every research question is answered, or the report says clearly why it could not be.",
        "Each key claim is tied to a cited source found during the run.",
        "Recent work is included where it exists, and the strength of the evidence is stated.",
        "Disagreements between sources and the main open questions are reported.",
    ),
}


class BriefError(ValueError):
    """A brief is missing something it needs, or has something it shouldn't."""


@dataclass(frozen=True)
class ResearchBrief:
    topic: str
    goal: str
    questions: tuple[str, ...] = ()
    audience: str = ""
    scope: str = ""
    deliverable: str = ""
    success_criteria: tuple[str, ...] = ()
    # None: use the depth preset's minimum.
    min_sources: int | None = None
    depth: Depth = DEFAULT_DEPTH
    # For listings and file names only.
    title: str = ""
    field: str = ""

    @property
    def display_title(self) -> str:
        return self.title or self.topic

    def preset(self, depth: str | None = None) -> DepthPreset:
        return DEPTHS[depth or self.depth]

    def required_sources(self, preset: DepthPreset) -> int:
        return self.min_sources or preset.min_sources

    def defaults_used(self) -> list[str]:
        """The optional fields that were left blank and get a default."""
        used = [name for name in ("audience", "scope", "deliverable") if not getattr(self, name)]
        if not self.success_criteria:
            used.append("success_criteria")
        return used


def render_brief(brief: ResearchBrief, preset: DepthPreset, *, today: date | None = None) -> str:
    """The step-one prompt the autonomous agent starts from."""
    today = today or date.today()

    def section(title: str, body: str) -> str:
        return f"## {title}\n{body.strip()}\n"

    def bullets(items: tuple[str, ...] | list[str]) -> str:
        return "\n".join(f"- {item}" for item in items)

    questions = (
        "\n".join(f"{i}. {q}" for i, q in enumerate(brief.questions, 1))
        if brief.questions
        else "None given. Work out the 3-6 questions that best serve the goal and put "
        "them in your plan."
    )
    criteria = list(brief.success_criteria or DEFAULTS["success_criteria"])
    criteria.append(
        f"Cite at least {brief.required_sources(preset)} distinct sources found with "
        "web_search during this run."
    )
    parts = [
        "# Research brief",
        "",
        "Start an autonomous research run on the brief below. No one is available to "
        "answer questions until the run is over, so work from this brief alone.",
        f"Today's date: {today.isoformat()}.",
        "",
        section("Topic", brief.topic),
        section("Goal", brief.goal),
        section("Research questions", questions),
        section("Audience", brief.audience or DEFAULTS["audience"]),
        section("Scope", brief.scope or DEFAULTS["scope"]),
        section("Deliverable", brief.deliverable or DEFAULTS["deliverable"]),
        section("Success criteria", bullets(criteria)),
        section(
            "Run limits",
            bullets(
                [
                    f"Depth: {preset.name} ({preset.description}).",
                    f"Up to {preset.max_searches} web searches.",
                    f"Up to {preset.max_paper_reads} papers read with read_pdf.",
                    "The run also has a hard cost budget: leave room to write the report.",
                ]
            ),
        ),
    ]
    used = brief.defaults_used()
    if used:
        names = ", ".join(name.replace("_", " ") for name in used)
        parts.append(
            section(
                "Filled in by default",
                f"The user left these blank, so the defaults above were used: {names}. "
                "Treat them as assumptions and list them in the report's Assumptions section.",
            )
        )
    parts.append("Begin by calling update_plan with your research plan.")
    return "\n".join(parts)


# --- JSON ---------------------------------------------------------------------

_FIELD_NAMES = {f.name for f in fields(ResearchBrief)}


def brief_to_dict(brief: ResearchBrief) -> dict[str, Any]:
    data = asdict(brief)
    data["questions"] = list(brief.questions)
    data["success_criteria"] = list(brief.success_criteria)
    return data


def _text_list(data: dict[str, Any], key: str) -> tuple[str, ...]:
    value = data.get(key) or []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise BriefError(f'"{key}" must be a list of strings.')
    return tuple(v.strip() for v in value if v.strip())


def brief_from_dict(data: Any) -> ResearchBrief:
    if not isinstance(data, dict):
        raise BriefError("A brief must be a JSON object.")
    unknown = sorted(set(data) - _FIELD_NAMES)
    if unknown:
        raise BriefError(
            f"Unknown field(s): {', '.join(unknown)}. Allowed: {', '.join(sorted(_FIELD_NAMES))}."
        )
    for key in ("topic", "goal"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise BriefError(f'"{key}" is required and must be a non-empty string.')
    for key in ("audience", "scope", "deliverable", "title", "field"):
        if data.get(key) is not None and not isinstance(data[key], str):
            raise BriefError(f'"{key}" must be a string.')
    min_sources = data.get("min_sources")
    if min_sources is not None and (
        not isinstance(min_sources, int) or isinstance(min_sources, bool) or min_sources < 1
    ):
        raise BriefError('"min_sources" must be a positive whole number or null.')
    depth = data.get("depth") or DEFAULT_DEPTH
    if depth not in DEPTHS:
        raise BriefError(f'"depth" must be one of: {", ".join(DEPTHS)}.')
    return ResearchBrief(
        topic=data["topic"].strip(),
        goal=data["goal"].strip(),
        questions=_text_list(data, "questions"),
        audience=(data.get("audience") or "").strip(),
        scope=(data.get("scope") or "").strip(),
        deliverable=(data.get("deliverable") or "").strip(),
        success_criteria=_text_list(data, "success_criteria"),
        min_sources=min_sources,
        depth=depth,
        title=(data.get("title") or "").strip(),
        field=(data.get("field") or "").strip(),
    )


def load_brief(path: str | Path) -> ResearchBrief:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise BriefError(f"No brief file at {path}.") from None
    except json.JSONDecodeError as e:
        raise BriefError(f"{path} is not valid JSON (line {e.lineno}): {e.msg}.") from None
    return brief_from_dict(data)


# --- Examples -----------------------------------------------------------------
#
# Each example is a complete step-one input: a clear goal, concrete questions,
# a named audience, a bounded scope, the exact deliverable and checkable success
# criteria. That is what lets the agent finish without asking anything.

EXAMPLE_BRIEFS: tuple[ResearchBrief, ...] = (
    ResearchBrief(
        title="Treating iron deficiency in women of reproductive age",
        field="Health and medicine",
        topic=(
            "Diagnosis and treatment of iron deficiency, with or without anaemia, in "
            "non-pregnant women of reproductive age"
        ),
        goal=(
            "Produce an evidence summary a general practitioner can use to write patient "
            "guidance on diagnosing and treating iron deficiency in women, including when to "
            "choose oral or intravenous iron."
        ),
        questions=(
            "Which ferritin and transferrin-saturation thresholds do current guidelines and "
            "recent studies use to diagnose iron deficiency in women, and why are they debated?",
            "How do daily, alternate-day and lower-dose oral iron regimens compare for "
            "absorption, effectiveness and side effects?",
            "When is intravenous iron preferred, and what do recent trials show about its "
            "benefits and risks, including hypophosphataemia?",
            "How should heavy menstrual bleeding and diet be addressed alongside iron treatment?",
        ),
        audience="A general practitioner who will turn the findings into patient guidance.",
        scope=(
            "Non-pregnant women aged 15-50. Prioritize clinical guidelines, systematic reviews "
            "and randomized trials from 2019 onward; include older landmark studies only where "
            "they remain the key evidence. Exclude pregnancy and chronic kidney disease."
        ),
        deliverable=(
            "A Markdown report of 1,500-2,500 words: the bottom line first; findings for each "
            "question; a table comparing treatment options (dose, schedule, expected response, "
            "side effects, evidence strength); practical points for patient guidance; open "
            "questions; numbered sources."
        ),
        success_criteria=(
            "Each research question is answered with cited evidence.",
            "Diagnostic thresholds are reported with their source and the population they apply to.",
            "The treatment comparison table is complete.",
            "At least two clinical guidelines or systematic reviews are among the sources.",
        ),
        min_sources=8,
        depth="standard",
    ),
    ResearchBrief(
        title="How to evaluate retrieval-augmented generation (RAG) systems",
        field="Computer science and AI",
        topic=(
            "Evaluation methods, metrics and benchmarks for retrieval-augmented generation (RAG) "
            "systems built on large language models"
        ),
        goal=(
            "Recommend an evaluation approach that an ML team can adopt for its RAG "
            "question-answering product, grounded in what recent research shows works."
        ),
        questions=(
            "What do recent surveys and papers identify as the main dimensions of RAG quality "
            "(for example retrieval relevance, faithfulness to the retrieved context, answer "
            "correctness)?",
            "Which automatic metrics and frameworks (for example RAGAS, ARES, LLM-as-a-judge) "
            "are used, and how well do they agree with human judgement?",
            "Which public benchmarks are most used for RAG, and what are their limitations?",
            "What are the known pitfalls of LLM-as-a-judge evaluation, and how can they be reduced?",
        ),
        audience=(
            "A machine-learning engineering team that builds a RAG product and has to choose "
            "an evaluation setup."
        ),
        scope=(
            "Papers and technical reports from 2023 onward: peer-reviewed venues (ACL, EMNLP, "
            "NAACL, NeurIPS, ICLR) and arXiv preprints. Prefer surveys and papers that report "
            "agreement with human judgement. Exclude vendor marketing material."
        ),
        deliverable=(
            "A Markdown report of 1,500-2,500 words: the recommendation first; findings for "
            "each question; a table of metrics and frameworks (what each measures, whether it "
            "needs reference answers, evidence of agreement with humans); a step-by-step "
            "evaluation plan; open problems; numbered sources."
        ),
        success_criteria=(
            "Each research question is answered with cited papers.",
            "The metrics table covers at least five metrics or frameworks.",
            "The recommended evaluation plan follows from the evidence and states its trade-offs.",
            "Preprints are flagged as not peer reviewed.",
        ),
        min_sources=6,
        depth="standard",
    ),
    ResearchBrief(
        title="Sodium-ion vs LFP batteries for grid-scale storage",
        field="Energy and engineering",
        topic=(
            "Sodium-ion batteries compared with lithium iron phosphate (LFP) batteries for "
            "stationary, grid-scale energy storage"
        ),
        goal=(
            "Assess whether sodium-ion batteries are a credible alternative to LFP for "
            "utility-scale storage projects starting in the next five years."
        ),
        questions=(
            "How do sodium-ion and LFP cells compare on energy density, cycle life, round-trip "
            "efficiency, safety and low-temperature performance?",
            "What are current and projected costs per kWh for each chemistry, and what drives them?",
            "How do their raw-material supply chains and supply risks differ?",
            "What is the commercial status of sodium-ion: manufacturers, and deployed or "
            "announced grid projects?",
        ),
        audience="Planners at an electricity utility evaluating storage technologies.",
        scope=(
            "Evidence from 2022 onward: peer-reviewed studies, agency reports (IEA, NREL, IRENA, "
            "US DOE) and well-sourced industry data. Global, with attention to the US, Europe "
            "and China. Exclude analysis that only concerns electric vehicles unless it informs "
            "stationary storage."
        ),
        deliverable=(
            "A Markdown report of 1,500-2,500 words: the verdict first; a comparison table of "
            "the key metrics with sources and dates; the cost outlook; supply-chain risks; "
            "commercial readiness; what to watch over the next five years; numbered sources."
        ),
        success_criteria=(
            "The comparison table gives a value or range, with a source, for every metric in "
            "question 1.",
            "Cost figures include the year and the source's main assumptions.",
            "The verdict states the conditions under which sodium-ion would be the better choice.",
        ),
        min_sources=8,
        depth="standard",
    ),
    ResearchBrief(
        title="What four-day work week trials show",
        field="Economics and work",
        topic=(
            "Outcomes of four-day work week trials (reduced hours at the same pay) in companies "
            "and public-sector organizations"
        ),
        goal=(
            "Give an HR leadership team a balanced view of the evidence on productivity, "
            "wellbeing and retention, to help it decide whether to run a pilot."
        ),
        questions=(
            "Which trials have been run since 2019, and with what designs, sizes and sectors?",
            "What do they show about productivity or performance, employee wellbeing and "
            "burnout, and retention and recruitment?",
            "How strong is the evidence (self-selection, self-reported outcomes, missing "
            "control groups), and what do critics argue?",
            "Which implementation factors separated successful pilots from abandoned ones?",
        ),
        audience="The HR leadership team of a 500-person professional-services firm.",
        scope=(
            "Trials and studies from 2019 onward in any country: academic studies, government "
            "evaluations and well-documented organizational pilots. Note where results come "
            "from advocacy organizations."
        ),
        deliverable=(
            "A Markdown report of 1,500-2,500 words: a summary for decision makers first; a "
            "table of the major trials (country, sector, size, design, main outcomes, source); "
            "findings for each question; an assessment of the evidence quality; "
            "recommendations for designing a pilot; numbered sources."
        ),
        success_criteria=(
            "The trials table includes at least five trials, each with its source.",
            "The limitations of the evidence are discussed explicitly.",
            "Findings from advocacy organizations are distinguished from independent evaluations.",
        ),
        min_sources=8,
        depth="standard",
    ),
)


def get_brief(brief_id: int) -> ResearchBrief:
    if 1 <= brief_id <= len(EXAMPLE_BRIEFS):
        return EXAMPLE_BRIEFS[brief_id - 1]
    raise KeyError(f"No example brief {brief_id}; choose 1-{len(EXAMPLE_BRIEFS)}.")
