import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from secrets import compare_digest
from time import perf_counter
from typing import Annotated

import jwt
import numpy as np
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from .db import Prediction, get_session
from .schemas import Health, HistoryItem, Info, Passage, Question, Stats, Token
from .search import Retriever


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if len(os.environ["JWT_SECRET"]) < 32 or not os.environ["ADMIN_PASSWORD"]:
        raise ValueError("Задайте JWT_SECRET от 32 символов и ADMIN_PASSWORD")
    app.state.retriever = Retriever()
    yield


app = FastAPI(
    title="Поиск по SberQuAD",
    description="Для доступа к истории нажмите Authorize и введите admin и пароль из ADMIN_PASSWORD.",
    lifespan=lifespan,
)
Database = Annotated[Session, Depends(get_session)]
oauth = OAuth2PasswordBearer(tokenUrl="token")


def require_admin(token: Annotated[str, Depends(oauth)]) -> None:
    try:
        claims = jwt.decode(
            token,
            os.environ["JWT_SECRET"],
            algorithms=["HS256"],
            options={"require": ["exp", "sub"]},
        )
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            401, "Недействительный токен", headers={"WWW-Authenticate": "Bearer"}
        ) from exc
    if claims["sub"] != "admin":
        raise HTTPException(403, "Доступ только для администратора")


@app.post(
    "/token", summary="Получить JWT на 30 минут", responses={401: {"description": "Ошибка входа"}}
)
def issue_token(form: Annotated[OAuth2PasswordRequestForm, Depends()]) -> Token:
    if form.username != "admin" or not compare_digest(
        form.password.encode(), os.environ["ADMIN_PASSWORD"].encode()
    ):
        raise HTTPException(
            401, "Неверный логин или пароль", headers={"WWW-Authenticate": "Bearer"}
        )
    expires = datetime.now(UTC) + timedelta(minutes=30)
    token = jwt.encode(
        {"sub": "admin", "exp": expires}, os.environ["JWT_SECRET"], algorithm="HS256"
    )
    return Token(access_token=token)


@app.get("/info", summary="Назначение сервиса, модель и размер корпуса")
def info() -> Info:
    return Info(passages=len(app.state.retriever.passages))


@app.get(
    "/health",
    summary="Готовность модели и базы",
    responses={503: {"description": "База недоступна"}},
)
def health(db: Database) -> Health:
    try:
        db.execute(select(Prediction.id).limit(1))
    except SQLAlchemyError as exc:
        raise HTTPException(503, "База недоступна") from exc
    return Health()


@app.post(
    "/forward",
    summary="Найти абзацы по убыванию релевантности",
    responses={404: {"description": "Нет общих слов с корпусом"}},
)
def forward(query: Question, db: Database) -> list[Passage]:
    start = perf_counter()
    passages = app.state.retriever.search(query.question, query.top_k)
    if not passages:
        raise HTTPException(404, "Вопрос не содержит слов из индекса")
    public_demo = os.getenv("PUBLIC_DEMO") == "1"
    with db.begin():
        row = Prediction(
            question="[скрыто]" if public_demo else query.question,
            passage_ids=[p.canonical_id for p in passages],
            latency_ms=0,
        )
        db.add(row)
        db.flush()
        if public_demo and row.id > 10_000:
            db.execute(delete(Prediction).where(Prediction.id <= row.id - 10_000))
        row.latency_ms = (perf_counter() - start) * 1000
    return passages


@app.get("/stats", summary="Число успешных запросов /forward и квантили времени обработки в мс")
def stats(db: Database) -> Stats:
    """Время от начала поиска до записи результата в БД. После очистки истории отсчёт начинается заново."""
    times = db.scalars(select(Prediction.latency_ms)).all()
    if not times:
        return Stats(count=0)
    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    return Stats(count=len(times), p50_ms=p50, p95_ms=p95, p99_ms=p99)


admin = APIRouter(
    dependencies=[Depends(require_admin)],
    responses={
        401: {"description": "Нужен действующий JWT"},
        403: {"description": "Нужны права администратора"},
    },
)


@admin.get("/history", summary="История, начиная с последнего запроса")
def history(
    db: Database,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[HistoryItem]:
    rows = db.scalars(select(Prediction).order_by(Prediction.id.desc()).offset(offset).limit(limit))
    return [HistoryItem.model_validate(row) for row in rows]


@admin.delete("/history", status_code=204, summary="Очистить историю и статистику")
def clear_history(db: Database) -> None:
    db.execute(delete(Prediction))
    db.commit()


app.include_router(admin)
