import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException

from backend import config, main

SRC = Path(__file__).parent.parent / "frontend" / "src"
CATALOG = [
    {
        "id": "provider/live-model",
        "name": "Live Model",
        "provider": "provider",
        "pricing": {"prompt": 0.000001, "completion": 0.000002},
        "context_window": 8192,
    }
]


@pytest.fixture(autouse=True)
def empty_catalog_cache(monkeypatch):
    monkeypatch.setattr(config, "_models_cache", None)
    monkeypatch.setattr(config, "_models_cache_time", None)


@pytest.fixture
def openrouter_down(monkeypatch):
    def failing_session(*args, **kwargs):
        raise RuntimeError("OpenRouter is down")

    monkeypatch.setattr(config.aiohttp, "ClientSession", failing_session)


def seed_stale_catalog(monkeypatch):
    stale = datetime.now(timezone.utc) - timedelta(seconds=config.MODELS_CACHE_TTL * 2)
    monkeypatch.setattr(config, "_models_cache", CATALOG)
    monkeypatch.setattr(config, "_models_cache_time", stale)


def test_outage_without_cache_offers_no_hardcoded_models(openrouter_down):
    assert asyncio.run(config.get_models_async()) == []
    assert asyncio.run(config.get_available_models_async()) == []
    assert config.get_available_models() == []
    assert not hasattr(config, "DEFAULT_MODELS")


def test_outage_serves_last_successful_catalog_even_when_stale(openrouter_down, monkeypatch):
    seed_stale_catalog(monkeypatch)

    models = asyncio.run(config.get_available_models_async())

    assert [model["id"] for model in models] == ["provider/live-model"]
    assert config.get_model_config("provider/live-model")["name"] == "Live Model"


def test_model_config_distinguishes_unavailable_from_unknown(openrouter_down, monkeypatch):
    with pytest.raises(ValueError, match="unavailable"):
        config.get_model_config("provider/live-model")

    seed_stale_catalog(monkeypatch)
    with pytest.raises(ValueError, match="not found"):
        config.get_model_config("provider/unknown")


def test_models_endpoint_reports_unavailable_state_during_outage(openrouter_down, monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")

    async def fetch_models():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/config/models")

    body = asyncio.run(fetch_models()).json()

    assert body["available"] is True
    assert body["models"] == []
    assert body["catalog_unavailable"] is True
    assert "try again" in body["message"]


def test_validation_fails_with_503_instead_of_guessing_models(openrouter_down, monkeypatch):
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(main.get_model_catalog_or_503())

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == main.ERR_MODEL_CATALOG_UNAVAILABLE

    seed_stale_catalog(monkeypatch)
    models = asyncio.run(main.get_model_catalog_or_503())
    assert [model["id"] for model in models] == ["provider/live-model"]


def test_frontend_does_not_hardcode_model_recommendations():
    components = (SRC / "components.jsx").read_text()
    app = (SRC / "App.jsx").read_text()
    catalog = (SRC / "modelCatalog.js").read_text()

    assert "fallbackTopIds" not in components
    assert "openai/gpt-4o" not in components + app + catalog
    assert "'gpt-4o'" not in app
