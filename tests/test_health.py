"""Tests for the service health endpoint."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_health_works_without_database_or_llm_configuration() -> None:
    settings = Settings(_env_file=None)
    client = TestClient(create_app(settings))

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_application_metadata_comes_from_settings() -> None:
    client = TestClient(create_app(Settings(app_name="Test Service", _env_file=None)))

    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["title"] == "Test Service"


def test_ready_reports_not_ready_when_database_is_unconfigured(monkeypatch) -> None:
    monkeypatch.delenv("HR_DATABASE_URL", raising=False)
    app = create_app(Settings(_env_file=None))
    app.state.rag_service = SimpleNamespace(
        store=SimpleNamespace(collection=SimpleNamespace(count=lambda: 62))
    )
    response = TestClient(app).get("/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


def test_ready_uses_configured_rag_factory(monkeypatch):
    monkeypatch.delenv("HR_DATABASE_URL", raising=False)
    app = create_app(Settings(_env_file=None))

    class FakeRAG:
        llm = object()

        class Store:
            class Collection:
                @staticmethod
                def count():
                    return 62

            collection = Collection()

        store = Store()

    async def fake_get_rag_service(request):
        request.app.state.rag_service = FakeRAG()
        return request.app.state.rag_service

    monkeypatch.setattr(
        "app.api.routes.health.get_rag_service",
        fake_get_rag_service,
    )
    response = TestClient(app).get("/health/ready")

    assert response.status_code == 503
