from typing import Literal

from pydantic import BaseModel, Field, field_validator


# ---------- API ----------
class ResearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=4000)

    @field_validator("query")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("query must contain at least 3 characters")
        return v


class DocumentOut(BaseModel):
    id: str
    filename: str
    kind: Literal["text", "data"]
    created_at: str
    summary: dict


# ---------- Planner ----------
class PlanTask(BaseModel):
    id: str = ""
    agent: Literal["web", "rag", "data"]
    question: str = Field(description="A self-contained question/instruction for the worker agent")
    rationale: str = ""


class Plan(BaseModel):
    objective: str = Field(description="One-sentence restatement of what the user wants")
    # No max_length here: if the model returns 7 tasks we truncate to 6 in the planner
    # instead of failing validation and falling back to a useless plan.
    tasks: list[PlanTask] = Field(min_length=1, description="1 to 6 tasks")


# ---------- Data agent ----------
class DataOp(BaseModel):
    table: str = Field(description="Exact table name from the provided schema")
    op: Literal["describe", "value_counts", "groupby_agg", "top_n", "correlation", "time_trend"]
    column: str | None = Field(default=None, description="Target column")
    group_by: str | None = Field(default=None, description="Grouping column (groupby_agg)")
    date_column: str | None = Field(default=None, description="Date column (time_trend)")
    # mean, not sum: a forgotten agg must not silently add up percentages or rates.
    agg: Literal["sum", "mean", "count", "min", "max", "median"] = "mean"
    freq: Literal["D", "W", "M", "Q", "Y"] = "M"
    n: int = 10
    ascending: bool = False


class DataPlan(BaseModel):
    # The prompt allows up to 8 operations; the agent truncates, validation must not reject.
    operations: list[DataOp] = Field(default_factory=list)


# ---------- Fact checker ----------
class ClaimCheck(BaseModel):
    claim: str
    verdict: Literal["supported", "partial", "unsupported"]
    evidence_ids: list[str] = Field(default_factory=list)
    note: str = ""


class FactCheckResult(BaseModel):
    claims: list[ClaimCheck]
    corrected_draft: str = Field(
        description="The draft with unsupported claims removed, partial claims qualified, valid citations kept"
    )
    confidence: float = Field(ge=0.0, le=1.0)