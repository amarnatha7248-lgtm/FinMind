"""
/budget endpoints — directly invoke the budget planner agent.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from agents.graph import finmind_graph

router = APIRouter()


class BudgetRequest(BaseModel):
    user_id: str
    query: str = "Generate my personalised budget plan for next month."


class BudgetResponse(BaseModel):
    user_id: str
    budget_plan: str


@router.post("/", response_model=BudgetResponse)
async def get_budget_plan(req: BudgetRequest):
    try:
        result = finmind_graph.invoke({
            "user_id": req.user_id,
            "query": req.query,
            "intent": "budget",  # force budget intent
            "messages": [],
        })
        return BudgetResponse(user_id=req.user_id, budget_plan=result["response"])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
