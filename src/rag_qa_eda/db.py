import os
from collections.abc import Iterator
from datetime import datetime
from functools import cache

from sqlalchemy import JSON, DateTime, Engine, create_engine, func
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    question: Mapped[str]
    passage_ids: Mapped[list[int]] = mapped_column(JSON)
    latency_ms: Mapped[float]


@cache
def engine() -> Engine:
    return create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)


def get_session() -> Iterator[Session]:
    with Session(engine()) as session:
        yield session
