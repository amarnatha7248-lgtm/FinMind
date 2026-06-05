"""
Budget planner agent: generates a personalised next-month category-wise budget
derived from the user's historical spending patterns.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatOpenAI


BUDGET_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are FinMind's budget planner. "
     "Generate a realistic, category-wise monthly budget in INR based on the user's spending history. "
     "Output as a markdown table with columns: Category | Last Month (₹) | Suggested Budget (₹) | Change.\n\n"
     "Spending data: {spending}"),
    ("human", "{query}"),
])


def run_budget_planner(state: dict) -> dict:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    chain = BUDGET_PROMPT | llm

    response = chain.invoke({
        "query": state["query"],
        "spending": state["analysis"]["spending"],
    })

    return {
        **state,
        "response": response.content,
        "messages": state.get("messages", []) + [{"role": "budget_planner", "content": response.content}],
    }
