"""
Unit tests for the LangGraph agent graph.
Uses mocked LLM calls to avoid API costs in CI.
"""

import pytest
from unittest.mock import patch, MagicMock


MOCK_SPENDING = {
    "monthly_avg_spend": 32000,
    "top_categories": ["Food", "Transport"],
    "savings_rate": 0.18,
    "last_month_spend": 34500,
}


@pytest.fixture
def base_state():
    return {
        "user_id": "test_user",
        "query": "Can I afford a ₹15,000 trip next month?",
        "messages": [],
    }


def test_analyzer_sets_intent(base_state):
    mock_llm_response = {"intent": "advice", "summary": "User wants affordability check."}

    with (
        patch("agents.analyzer_agent.ChatOpenAI") as MockLLM,
        patch("agents.analyzer_agent.fetch_user_spending", return_value=MOCK_SPENDING),
    ):
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = mock_llm_response
        MockLLM.return_value.__or__ = MagicMock(return_value=mock_chain)

        from agents.analyzer_agent import run_analyzer
        result = run_analyzer(base_state)

    assert result["intent"] == "advice"
    assert "spending" in result["analysis"]


def test_advisor_sets_response(base_state):
    state_with_analysis = {
        **base_state,
        "intent": "advice",
        "analysis": {"intent_summary": "Affordability check", "spending": MOCK_SPENDING},
    }

    with (
        patch("agents.advisor_agent.ChatOpenAI") as MockLLM,
        patch("agents.advisor_agent.retrieve_context", return_value="No relevant context found."),
    ):
        mock_response = MagicMock()
        mock_response.content = "Based on your data, you can afford the trip."
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = mock_response
        MockLLM.return_value.__or__ = MagicMock(return_value=mock_chain)

        from agents.advisor_agent import run_advisor
        result = run_advisor(state_with_analysis)

    assert "response" in result
    assert len(result["response"]) > 0
