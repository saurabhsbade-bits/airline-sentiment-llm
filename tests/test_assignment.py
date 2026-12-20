import sys
import os
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analyzer import validate_post_result
from src.llm_client import LLMClient
from src.preprocessing import clean_text
from src.reporting import aggregate


def test_clean_text_preserves_meaningful_markers():
    text = "  Wow!!! @United https://t.co/abc #HelpNeeded 😡  "
    cleaned = clean_text(text)
    assert "https://" not in cleaned
    assert "@United" not in cleaned
    assert "#HelpNeeded" in cleaned
    assert "😡" in cleaned
    assert "Wow!!" in cleaned


def test_validate_post_result():
    result = validate_post_result({
        "post_id": "wrong",
        "sentiment": "Positive",
        "emotion": "joy",
        "topic": "service",
        "evidence": "Thank you",
        "confidence": 0.92,
    }, "123")
    assert result["post_id"] == "123"
    assert result["confidence"] == 0.92


def test_rejects_invalid_confidence():
    try:
        validate_post_result({
            "post_id": "1",
            "sentiment": "Neutral",
            "emotion": "uncertainty",
            "topic": "delay",
            "evidence": "Maybe",
            "confidence": 1.2,
        }, "1")
    except ValueError:
        return
    raise AssertionError("Expected invalid confidence to raise ValueError")


def test_aggregate_percentages():
    report = aggregate([
        {"sentiment": "Positive", "emotion": "joy", "topic": "crew"},
        {"sentiment": "Negative", "emotion": "anger", "topic": "delay"},
        {"sentiment": "Neutral", "emotion": "uncertainty", "topic": "booking"},
        {"sentiment": "Negative", "emotion": "frustration", "topic": "delay"},
    ], {}, {"selected_count": 4})
    assert report["sentiment_percentages"]["Positive"] == 25.0
    assert report["sentiment_percentages"]["Negative"] == 50.0
    assert report["sentiment_counts"]["Negative"] == 2


def test_ollama_cloud_uses_api_key_and_cloud_endpoint():
    client = LLMClient(provider="ollama-cloud", model="test-model")
    response = {"message": {"content": '{"ok": true}'}}
    with patch.dict(os.environ, {"OLLAMA_API_KEY": "test-secret"}, clear=False):
        with patch.object(client, "_post", return_value=response) as post:
            assert client.complete_json("system", "user") == {"ok": True}

    args, kwargs = post.call_args
    assert args[0] == "https://ollama.com/api/chat"
    assert args[2]["Authorization"] == "Bearer test-secret"
    assert args[1]["model"] == "test-model"


def test_ollama_cloud_requires_api_key():
    client = LLMClient(provider="ollama-cloud")
    with patch.dict(os.environ, {}, clear=True):
        try:
            client.complete_json("system", "user")
        except RuntimeError as error:
            assert "OLLAMA_API_KEY" in str(error)
        else:
            raise AssertionError("Expected missing Ollama API key to raise RuntimeError")
