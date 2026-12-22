import os
from collections.abc import Iterator
from pathlib import Path
from secrets import token_hex

import jwt
import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from rag_qa_eda import search
from rag_qa_eda.api import app
from rag_qa_eda.db import engine
from rag_qa_eda.paths import ROOT

QUESTION = "Какова была ширина римских дорог?"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.delenv("PUBLIC_DEMO", raising=False)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
    monkeypatch.setenv("ADMIN_PASSWORD", token_hex(16))
    monkeypatch.setenv("JWT_SECRET", token_hex(32))
    # Корпус маленький, веса MLP настоящие. Сетевые запросы для тестов не нужны.
    texts = [
        "Ширина римских дорог составляла около 3,5 метра.",
        "Ширина тропы у ворот",
        "В Риме было много дорог",
        "История римских войск",
    ] + [f"В городе была библиотека, в которой читатели могли взять книги. {i}" for i in range(50)]
    corpus = pd.DataFrame({"corpus_id": range(len(texts)), "context": texts})
    monkeypatch.setattr(search, "load_corpus", lambda: corpus)
    engine.cache_clear()
    command.upgrade(Config(toml_file=ROOT / "pyproject.toml"), "head")
    with TestClient(app) as test_client:
        yield test_client
    engine().dispose()
    engine.cache_clear()


def test_info_and_validation(client: TestClient) -> None:
    assert client.get("/info").json()["passages"] == 54
    assert client.get("/health").status_code == 200
    assert client.get("/docs").status_code == 200
    for data in ({"question": "  "}, {"question": QUESTION, "top_k": 6}, {"question": 42}):
        assert client.post("/forward", json=data).status_code == 422
    assert client.post("/forward", json={"question": "ыыыыыыы"}).status_code == 404
    assert client.get("/stats").json()["count"] == 0


def test_protected_history(client: TestClient) -> None:
    assert client.get("/history").status_code == 401
    assert client.delete("/history").status_code == 401
    assert client.delete("/history", headers={"Authorization": "Bearer invalid"}).status_code == 401
    for user, expires, status in (("admin", 0, 401), ("guest", 4102444800, 403)):
        token = jwt.encode(
            {"sub": user, "exp": expires}, os.environ["JWT_SECRET"], algorithm="HS256"
        )
        response = client.delete("/history", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == status
    assert client.post("/token", data={"username": "admin", "password": "wrong"}).status_code == 401


def test_forward_history_and_stats(client: TestClient) -> None:
    response = client.post("/forward", json={"question": QUESTION, "top_k": 1})
    assert response.status_code == 200
    assert response.json() == [
        {"canonical_id": 0, "text": "Ширина римских дорог составляла около 3,5 метра."}
    ]
    assert len(client.post("/forward", json={"question": QUESTION}).json()) == 5
    stats = client.get("/stats").json()
    assert stats["count"] == 2
    assert 0 < stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"]

    form = {"username": "admin", "password": os.environ["ADMIN_PASSWORD"]}
    token = client.post("/token", data=form).json()["access_token"]
    client.headers["Authorization"] = f"Bearer {token}"
    page = client.get("/history?limit=1&offset=1").json()
    assert len(page) == 1
    assert page[0]["question"] == QUESTION
    assert page[0]["passage_ids"] == [0]
    assert client.delete("/history").status_code == 204
    assert client.get("/history").json() == []
    assert client.get("/stats").json()["p95_ms"] is None


def test_public_demo_hides_question(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PUBLIC_DEMO", "1")
    assert client.post("/forward", json={"question": QUESTION}).status_code == 200
    form = {"username": "admin", "password": os.environ["ADMIN_PASSWORD"]}
    token = client.post("/token", data=form).json()["access_token"]
    row = client.get("/history", headers={"Authorization": f"Bearer {token}"}).json()[0]
    assert row["question"] == "[скрыто]"
    assert row["passage_ids"][0] == 0
