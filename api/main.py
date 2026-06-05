"""
FastAPI application entry point.
"""

from fastapi import FastAPI
from api.routers import advice, budget

app = FastAPI(
    title="FinMind API",
    description="Personal AI Financial Advisor — agent endpoints",
    version="0.1.0",
)

app.include_router(advice.router, prefix="/advice",  tags=["advice"])
app.include_router(budget.router, prefix="/budget",  tags=["budget"])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/internal/refresh-vectorstore")
async def refresh_vectorstore():
    """Called by Airflow nightly DAG after feature refresh."""
    # TODO: re-index updated knowledge base documents
    return {"status": "triggered"}
