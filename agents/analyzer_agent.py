"""
Analyzer agent: classifies user intent and enriches state with spending summary
retrieved from the feature store.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_community.chat_models import ChatOpenAI  # swap for local LLM


INTENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a financial intent classifier. "
     "Given a user query return a JSON object with keys: "
     "'intent' (one of: advice, goal, budget) and 'summary' (one sentence restatement)."),
    ("human", "{query}"),
])


def fetch_user_spending(user_id: str) -> dict:
    """Stub: replace with actual feature store / DB call."""
    return {
        "monthly_avg_spend": 32000,
        "top_categories": ["Food", "Transport", "Entertainment"],
        "savings_rate": 0.18,
        "last_month_spend": 34500,
    }


def run_analyzer(state: dict) -> dict:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = INTENT_PROMPT | llm | JsonOutputParser()

    result = chain.invoke({"query": state["query"]})
    spending = fetch_user_spending(state["user_id"])

    return {
        **state,
        "intent": result.get("intent", "advice"),
        "analysis": {
            "intent_summary": result.get("summary", ""),
            "spending": spending,
        },
        "messages": state.get("messages", []) + [{"role": "analyzer", "content": result}],
    }
