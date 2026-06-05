"""
LangGraph state machine wiring all FinMind agents together.

Flow:
  user_query → analyzer → advisor → (optional: goal_tracker | budget_planner) → response
"""

from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
from agents.analyzer_agent import run_analyzer
from agents.advisor_agent import run_advisor
from agents.goal_tracker_agent import run_goal_tracker
from agents.budget_planner_agent import run_budget_planner


class FinMindState(TypedDict):
    user_id: str
    query: str
    intent: str           # "advice" | "goal" | "budget"
    analysis: dict
    response: str
    messages: Annotated[Sequence[dict], "append"]


def route_intent(state: FinMindState) -> str:
    intent = state.get("intent", "advice")
    if intent == "goal":
        return "goal_tracker"
    if intent == "budget":
        return "budget_planner"
    return "advisor"


def build_graph() -> StateGraph:
    graph = StateGraph(FinMindState)

    graph.add_node("analyzer",       run_analyzer)
    graph.add_node("advisor",        run_advisor)
    graph.add_node("goal_tracker",   run_goal_tracker)
    graph.add_node("budget_planner", run_budget_planner)

    graph.set_entry_point("analyzer")
    graph.add_conditional_edges("analyzer", route_intent, {
        "advisor":        "advisor",
        "goal_tracker":   "goal_tracker",
        "budget_planner": "budget_planner",
    })
    graph.add_edge("advisor",        END)
    graph.add_edge("goal_tracker",   END)
    graph.add_edge("budget_planner", END)

    return graph.compile()


finmind_graph = build_graph()
