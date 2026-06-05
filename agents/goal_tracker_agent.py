"""
Goal tracker agent: evaluates progress toward a savings goal and produces
a corrective re-plan if the user is off-track.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatOpenAI


GOAL_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are FinMind's goal tracking module. "
     "Given the user's goal and current savings rate, report progress and suggest adjustments. "
     "Be specific: state exact amounts and timelines.\n\n"
     "Spending data: {spending}"),
    ("human", "{query}"),
])


def run_goal_tracker(state: dict) -> dict:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
    chain = GOAL_PROMPT | llm

    response = chain.invoke({
        "query": state["query"],
        "spending": state["analysis"]["spending"],
    })

    return {
        **state,
        "response": response.content,
        "messages": state.get("messages", []) + [{"role": "goal_tracker", "content": response.content}],
    }
