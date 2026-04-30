"""API 集成测试（需要环境变量配置好 API Key）

运行：
    cd llmapi
    python -m pytest tests/test_api.py -v
"""
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from api.server import create_app
    app = create_app()
    return TestClient(app)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_chat_completions_bad_provider(client):
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "invalid_provider/model",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert resp.status_code == 400


def test_embeddings_bad_provider(client):
    resp = client.post(
        "/v1/embeddings",
        json={"model": "nonexistent/model", "input": ["hello"]},
    )
    assert resp.status_code in (400, 500)
