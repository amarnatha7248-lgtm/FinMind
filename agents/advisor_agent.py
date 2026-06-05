"""
Advisor agent: generates a concrete, data-grounded financial answer using
RAG-retrieved context + the user's spending analysis.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatOpenAI
from rag.retriever import retrieve_context


ADVISOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are FinMind, a personal AI financial advisor. "
     "Use ONLY the user's actual financial data and the retrieved policy context below. "
     "Be specific with numbers. End every response with a one-line disclaimer.\n\n"
     "User spending data:\n{spending}\n\n"
     "Relevant context:\n{context}"),
    ("human", "{query}"),
])


def run_advisor(state: dict) -> dict:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    context = retrieve_context(state["query"])

    chain = ADVISOR_PROMPT | llm

    response = chain.invoke({
        "query": state["query"],
        "spending": state["analysis"]["spending"],
        "context": context,
    })

    return {
        **state,
        "response": response.content,
        "messages": state.get("messages", []) + [{"role": "advisor", "content": response.content}],
    }
