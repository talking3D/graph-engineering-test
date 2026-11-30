import os
import re
import sys
from pathlib import Path
from typing import Literal, TypedDict

from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

model_name = os.environ.get("model_name", "Qwen3.8-27B")

model = init_chat_model(model_name, model_provider="openai", base_url="http://localhost:18083/v1", api_key="non-existent")


def text_of(response) -> str:
    """Return plain text from a chat response, dropping <think> blocks."""
    content = response.content
    if isinstance(content, list):
        content = "".join(
            part if isinstance(part, str) else part.get("text", "")
            for part in content
        )
    return re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()


class ResearchState(TypedDict, total=False):
    topic: str
    plan: str
    evidence: str
    draft: str
    feedback: str
    human_feedback: str
    evaluator_approved: bool
    human_approved: bool
    revision_count: int


class ReviewResult(BaseModel):
    approved: bool = Field(
        description="Whether the draft is accurate and well grounded."
    )
    feedback: str = Field(
        description="Specific corrections required before approval."
    )


review_model = model.with_structured_output(ReviewResult, method="json_schema")

def planner_node(state: ResearchState) -> ResearchState:
    response = model.invoke(
        f"""
        Create a concise research plan for the following topic:

        {state['topic']}

        Include the questions that must be answered and the evidence needed.
        """
    )

    return {
        "plan": text_of(response),
        "revision_count": 0,
    }


def researcher_node(state: ResearchState) -> ResearchState:
    response = model.invoke(
        f"""
        Produce a grounded research brief for this topic:

        {state['topic']}

        Follow this plan:

        {state['plan']}

        Clearly separate verified information, assumptions, and open questions.
        """
    )

    return {"evidence": text_of(response)}


def writer_node(state: ResearchState) -> ResearchState:
    response = model.invoke(
        f"""
        Write a professional technical article using only the evidence below.

        Topic:
        {state['topic']}

        Evidence:
        {state['evidence']}

        Include an introduction, architecture explanation, implementation
        considerations, limitations, and conclusion.
        """
    )

    return {"draft": text_of(response)}


def evaluator_node(state: ResearchState) -> ResearchState:
    review = review_model.invoke(
        f"""
        Evaluate the draft against the available evidence.

        Evidence:
        {state['evidence']}

        Draft:
        {state['draft']}

        Check technical accuracy, grounding, completeness, and clarity.
        """
    )

    if review is None:  # backend ignored the schema
        return {
            "evaluator_approved": False,
            "feedback": "Automated review failed to produce structured output.",
        }

    return {
        "evaluator_approved": review.approved,
        "feedback": review.feedback,
    }


def revision_node(state: ResearchState) -> ResearchState:
    response = model.invoke(
        f"""
        Revise the following technical article.

        Draft:
        {state['draft']}

        Automated reviewer feedback:
        {state.get('feedback', '')}

        Human reviewer feedback (takes priority):
        {state.get('human_feedback', '')}

        Preserve correct sections and fix only the identified weaknesses.
        """
    )

    return {
        "draft": text_of(response),
        "revision_count": state.get("revision_count", 0) + 1,
    }


def human_review_node(state: ResearchState) -> ResearchState:
    decision = interrupt(
        {
            "message": "Review this article before finalization.",
            "draft": state["draft"],
            "automated_feedback": state.get("feedback", ""),
            "evaluator_approved": state.get("evaluator_approved", False),
            "allowed_actions": ["approve", "reject"],
        }
    )

    return {
        "human_approved": decision.get("action") == "approve",
        "human_feedback": decision.get("feedback", ""),
    }


def route_after_evaluation(
    state: ResearchState,
) -> Literal["revise", "human_review"]:
    if state.get("evaluator_approved"):
        return "human_review"

    if state.get("revision_count", 0) >= 2:
        return "human_review"

    return "revise"


def route_after_human_review(
    state: ResearchState,
) -> Literal["end", "revise"]:
    if state.get("human_approved"):
        return "end"

    return "revise"


def route_after_revision(
    state: ResearchState,
) -> Literal["evaluator", "human_review"]:
    # A human rejection goes straight back to the human, not through
    # extra automated revision rounds.
    if state.get("human_approved") is False:
        return "human_review"

    return "evaluator"



builder = StateGraph(ResearchState)

builder.add_node("planner", planner_node)
builder.add_node("researcher", researcher_node)
builder.add_node("writer", writer_node)
builder.add_node("evaluator", evaluator_node)
builder.add_node("revise", revision_node)
builder.add_node("human_review", human_review_node)

builder.add_edge(START, "planner")
builder.add_edge("planner", "researcher")
builder.add_edge("researcher", "writer")
builder.add_edge("writer", "evaluator")

builder.add_conditional_edges(
    "evaluator",
    route_after_evaluation,
    {
        "revise": "revise",
        "human_review": "human_review",
    },
)

builder.add_conditional_edges(
    "revise",
    route_after_revision,
    {
        "evaluator": "evaluator",
        "human_review": "human_review",
    },
)

builder.add_conditional_edges(
    "human_review",
    route_after_human_review,
    {
        "end": END,
        "revise": "revise",
    },
)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)


def main() -> None:
    config = {"configurable": {"thread_id": "graph-engineering-article-001"}}

    result = graph.invoke(
        {"topic": "Graph engineering for reliable AI agents", "revision_count": 0},
        config=config,
    )

    while "__interrupt__" in result:
        request = result["__interrupt__"][0].value
        print(request["draft"])
        if not request["evaluator_approved"]:
            print("\n[!] Automated review did NOT approve this draft:")
            print(request["automated_feedback"])

        action = input("\napprove / reject? ").strip().lower()
        if action not in ("approve", "reject"):
            print("Please type 'approve' or 'reject'.")
            continue
        feedback = "" if action == "approve" else input("Feedback: ")

        result = graph.invoke(
            Command(resume={"action": action, "feedback": feedback}),
            config=config,
        )

    print(result["draft"])

    output_path = Path(__file__).with_name("article.md")
    output_path.write_text(result["draft"] + "\n", encoding="utf-8")
    print(f"\nSaved article to {output_path}")


if __name__ == "__main__":
    sys.exit(main())
