"""
/advice endpoints — invoke the full LangGraph agent pipeline.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from agents.graph import finmind_graph

router = APIRouter()


class AdviceRequest(BaseModel):
    user_id: str
    query: str


class AdviceResponse(BaseModel):
    user_id: str
    response: str
    intent: str


@router.post("/", response_model=AdviceResponse)
async def get_advice(req: AdviceRequest):
    try:
        result = finmind_graph.invoke({
            "user_id": req.user_id,
            "query": req.query,
            "messages": [],
        })
        return AdviceResponse(
            user_id=req.user_id,
            response=result["response"],
            intent=result.get("intent", "advice"),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
