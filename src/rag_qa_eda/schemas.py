from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class Info(BaseModel):
    purpose: str = "Поиск абзацев SberQuAD по вопросу на русском языке"
    model: str = "TF-IDF (50 кандидатов) + MLP (seed 42)"
    passages: int


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=500, pattern=r"^[^\x00]+$"
        ),
    ] = Field(examples=["Какова была ширина римских дорог?"])
    top_k: int = Field(default=5, ge=1, le=5, strict=True)


class Passage(BaseModel):
    canonical_id: int
    text: str


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime
    question: str
    passage_ids: list[int]
    latency_ms: float


class Stats(BaseModel):
    count: int
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
