"""Health research examples: how a woman's body absorbs iron.

Single-question examples (EXAMPLES) are self-contained: "research" ones ask
the agent to explain what is known, "analysis" ones to compare, rank or apply it.
Multi-turn conversations (CONVERSATIONS) run in one session with memory, and
their later turns depend on what was said earlier.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TOPIC = "How a woman's body absorbs iron"


@dataclass(frozen=True)
class ResearchExample:
    id: int
    title: str
    kind: Literal["research", "analysis"]
    prompt: str


EXAMPLES: tuple[ResearchExample, ...] = (
    ResearchExample(
        id=1,
        title="How dietary iron is absorbed",
        kind="research",
        prompt=(
            "Explain step by step how dietary iron gets from food into the bloodstream: "
            "the difference between heme and non-heme iron, the role of stomach acid, "
            "duodenal cytochrome b (Dcytb), DMT1, ferroportin, and the hormone hepcidin. "
            "Then explain what is different about iron absorption and iron balance in "
            "women compared with men, and why."
        ),
    ),
    ResearchExample(
        id=2,
        title="Iron needs across a woman's life",
        kind="analysis",
        prompt=(
            "Analyze how a woman's iron needs and the efficiency of iron absorption change "
            "across her life: adolescence and the start of menstruation, the reproductive "
            "years, each trimester of pregnancy, breastfeeding, and after menopause. For "
            "each stage, give the recommended daily iron intake where one is established "
            "and explain the physiology behind the change."
        ),
    ),
    ResearchExample(
        id=3,
        title="What helps and what blocks non-heme iron absorption",
        kind="analysis",
        prompt=(
            "Compare the dietary factors that increase or decrease absorption of non-heme "
            "iron: vitamin C, meat, fish and poultry, phytates, polyphenols in tea and "
            "coffee, calcium, and soy protein. Rank them by how large their effect is and "
            "by how strong the evidence is, then explain what this means in practice for "
            "planning the meals of a vegetarian woman with low iron stores."
        ),
    ),
    ResearchExample(
        id=4,
        title="Daily vs alternate-day iron supplements",
        kind="research",
        prompt=(
            "What does the research show about taking oral iron supplements every day "
            "versus every other day in women with iron deficiency? Explain how the hormone "
            "hepcidin accounts for the findings, and summarize what this means for the "
            "amount of iron absorbed and for side effects."
        ),
    ),
    ResearchExample(
        id=5,
        title="Conditions that disrupt iron balance in women",
        kind="analysis",
        prompt=(
            "How do heavy menstrual bleeding, celiac disease, Helicobacter pylori infection "
            "and bariatric surgery affect iron absorption or iron balance in women? For "
            "each one, explain the mechanism and what it means for how iron status is "
            "tested and how deficiency is treated."
        ),
    ),
    ResearchExample(
        id=6,
        title="Iron in female endurance athletes",
        kind="research",
        prompt=(
            "Why are female endurance athletes at higher risk of iron deficiency? Explain "
            "how exercise raises hepcidin, what that implies for timing iron intake around "
            "training, and how ferritin, transferrin saturation and hemoglobin are used "
            "together to assess iron status."
        ),
    ),
)


def get_example(example_id: int) -> ResearchExample:
    for example in EXAMPLES:
        if example.id == example_id:
            return example
    raise KeyError(f"No example with id {example_id}; choose 1-{len(EXAMPLES)}.")


# --- Step 2: multi-turn conversations -------------------------------------
#
# Each conversation runs in ONE session, turn by turn. The later turns are
# written so they only make sense with memory: they say "those", "her", "the
# table above" and never repeat the context. Run the same turns without memory
# and Claude would have to ask what they refer to.


@dataclass(frozen=True)
class ConversationExample:
    id: int
    title: str
    # What the conversation shows about conversational research.
    illustrates: str
    turns: tuple[str, ...]


CONVERSATIONS: tuple[ConversationExample, ...] = (
    ConversationExample(
        id=1,
        title="Drilling down: from the big picture to one mechanism",
        illustrates=(
            "Follow-ups narrow a broad answer step by step, each one pointing at "
            "something said in the turn before."
        ),
        turns=(
            "Give me a concise overview of how dietary iron is absorbed: heme versus "
            "non-heme iron, and the main proteins involved from the gut to the blood.",
            "Of the proteins you just described, which one is the main control point "
            "for how much iron a woman absorbs, and why that one?",
            "Go deeper on that control point: what raises and lowers it, and how does "
            "menstruation feed into it?",
            "Now pull the thread together: in five bullet points, explain why women of "
            "reproductive age absorb a larger share of dietary iron than men, linking "
            "each point back to the mechanisms we've discussed.",
        ),
    ),
    ConversationExample(
        id=2,
        title="Case analysis: building up one woman's situation",
        illustrates=(
            "Details given in early turns are remembered and applied later, so the "
            "analysis gets more specific without restating the case."
        ),
        turns=(
            "I'd like to work through a hypothetical case with you. A 32-year-old woman "
            "is vegetarian and runs about 40 km a week. What are the main factors that "
            "would affect her iron absorption and iron balance?",
            "Add two details: she has heavy periods, and she drinks two cups of coffee "
            "with breakfast, which is also when she eats her most iron-rich meal. How "
            "does that change your analysis?",
            "Her blood test shows ferritin of 14 µg/L and normal hemoglobin. How would "
            "you interpret that, given everything we know about her?",
            "Based on the whole case, rank the three changes most likely to improve her "
            "iron status, and say how strong the evidence is for each.",
        ),
    ),
    ConversationExample(
        id=3,
        title="Refining an analysis: compare, revise, then summarize",
        illustrates=(
            "The same piece of work is revised over several turns: a comparison is "
            "built, adapted to a new group, corrected for a new constraint, and "
            "condensed."
        ),
        turns=(
            "Compare three ways to take oral iron supplements for a non-pregnant woman "
            "with iron deficiency: daily, alternate-day, and twice daily. Put it in a "
            "table covering fractional absorption, total iron absorbed, side effects, "
            "and strength of evidence.",
            "Redo that table for the second and third trimesters of pregnancy. Mark "
            "which cells change and explain why.",
            "Suppose she also takes a calcium supplement and has a sensitive stomach. "
            "Which option from your pregnancy table would you favor now, and how should "
            "the doses be timed across the day?",
            "Summarize the whole discussion as a one-paragraph note a reader could "
            "take to their clinician to start the conversation.",
        ),
    ),
)


def get_conversation(conversation_id: int) -> ConversationExample:
    for conversation in CONVERSATIONS:
        if conversation.id == conversation_id:
            return conversation
    raise KeyError(
        f"No conversation with id {conversation_id}; choose 1-{len(CONVERSATIONS)}."
    )
