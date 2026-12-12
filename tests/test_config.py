from pathlib import Path

from backend.config import (
    DEFAULT_MODELS,
    _normalize_available_models,
    _parse_model_from_openrouter,
    get_model_config,
)

RETIRED_MODEL_IDS = {
    "openai/gpt-4-turbo",
    "anthropic/claude-3.5-sonnet",
    "anthropic/claude-3-opus",
}


def test_fallback_models_exclude_retired_entries():
    ids = {model["id"] for model in DEFAULT_MODELS.values()}

    assert not ids & RETIRED_MODEL_IDS
    assert {"anthropic/claude-sonnet-4.5", "anthropic/claude-opus-4.5"} <= ids
    assert get_model_config("openai/gpt-5.1")["provider"] == "openai"


def test_frontend_pinned_fallback_ids_exclude_retired_entries():
    source = (Path(__file__).parent.parent / "frontend/src/components.jsx").read_text()

    for model_id in RETIRED_MODEL_IDS:
        assert model_id not in source


def test_openrouter_variable_pricing_is_not_exposed_as_negative_cost():
    model = _parse_model_from_openrouter(
        {
            "id": "openrouter/auto",
            "pricing": {"prompt": "-1", "completion": "-1"},
            "architecture": {"output_modalities": ["text"]},
        }
    )

    assert model["pricing"] == {"prompt": 0.0, "completion": 0.0}
    assert model["pricing_unknown"] is True


def test_non_text_output_models_are_not_offered_for_deliberation():
    models = _normalize_available_models(
        [
            {
                "id": "provider/audio-only",
                "pricing": {"prompt": 0, "completion": 0},
                "output_modalities": ["audio"],
            },
            {
                "id": "provider/text",
                "pricing": {"prompt": 0, "completion": 0},
                "output_modalities": ["text"],
            },
        ]
    )

    assert [model["id"] for model in models] == ["provider/text"]
