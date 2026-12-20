import sys
import os
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analyzer import CHALLENGE_PROMPT, CHALLENGE_TEXT, analyze_challenge, validate_post_result
from src.data_loader import load_dataset
from src.llm_client import LLMClient
from src.preprocessing import clean_text, preprocess
from src.reporting import aggregate, normalize_theme, sentiment_distribution_data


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


def test_airline_sampling_is_stratified_random_and_reproducible():
    rows = []
    for airline in ("Virgin America", "Delta"):
        for sentiment in ("positive", "neutral", "negative"):
            for index in range(8):
                rows.append({
                    "tweet_id": f"5.70306E+{index}",
                    "airline": airline,
                    "airline_sentiment": sentiment,
                    "text": f"{airline} {sentiment} post {index}",
                })
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "tweets.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        first, summary = load_dataset(path, 9, airline="Virgin America", seed=17)
        second, _ = load_dataset(path, 9, airline="virgin america", seed=17)

    assert first["text"].tolist() == second["text"].tolist()
    assert first["airline"].eq("Virgin America").all()
    assert first["airline_sentiment"].value_counts().to_dict() == {
        "positive": 3,
        "neutral": 3,
        "negative": 3,
    }
    assert summary["sampling_strategy"] == "random stratified by source sentiment"
    assert "tweet_id" not in first.columns


def test_preprocess_assigns_unique_post_ids():
    frame = pd.DataFrame({"text": ["First post", "Second post", "First post"]})
    processed = preprocess(frame)
    assert processed["post_id"].tolist() == ["P001", "P002"]
    assert processed["post_id"].is_unique


def test_topic_labels_normalize_to_broad_categories():
    assert normalize_theme("in-flight music earworm") == "In-flight experience"
    assert normalize_theme("added commercials", "commercials during the flight") == "In-flight experience"
    assert normalize_theme("unrelated ambiguous wording") == "Other / unclear"


def test_sentiment_chart_uses_explicit_label_and_color_mapping():
    plotted = sentiment_distribution_data({
        "Neutral": 30,
        "Negative": 58,
        "Positive": 59,
    })
    assert plotted == [
        ("Positive", 59, "#4CAF50"),
        ("Neutral", 30, "#9E9E9E"),
        ("Negative", 58, "#F44336"),
    ]


def test_challenge_prompt_does_not_lead_the_model():
    prompt = CHALLENGE_PROMPT.format(challenge_text=CHALLENGE_TEXT)
    assert '"sentiment": "Negative"' not in prompt
    assert '"topic": "interface/update"' not in prompt
    assert "decide based only on the text" in prompt.lower()


def test_challenge_accepts_model_decided_mixed_sentiment():
    response = {
        "post_id": "challenge-post",
        "sentiment": "Mixed",
        "emotions": ["excitement", "frustration"],
        "aspects": [{
            "topic": "payment",
            "sentiment": "Negative",
            "evidence": "Payment fails",
            "confidence": 0.8,
        }],
        "evidence": "Mixed aspects",
        "confidence": 0.8,
        "justification": "Positive and negative aspects are present.",
    }

    class FakeClient:
        def complete_json(self, system, prompt):
            assert "Do not assume its" in prompt
            return json.loads(json.dumps(response))

    assert analyze_challenge(FakeClient())["sentiment"] == "Mixed"


def test_ollama_cloud_uses_api_key_and_cloud_endpoint():
    client = LLMClient(provider="ollama-cloud", model="test-model")
    response = {"choices": [{"message": {"content": '{"ok": true}'}}]}
    with patch.dict(os.environ, {"OLLAMA_API_KEY": "test-secret"}, clear=False):
        with patch.object(client, "_post", return_value=response) as post:
            assert client.complete_json("system", "user") == {"ok": True}

    args, kwargs = post.call_args
    assert args[0] == "https://ollama.com/v1/chat/completions"
    assert args[2]["Authorization"] == "Bearer test-secret"
    assert args[1]["model"] == "test-model"
    assert args[1]["response_format"] == {"type": "json_object"}


def test_ollama_cloud_requires_api_key():
    client = LLMClient(provider="ollama-cloud")
    with patch.dict(os.environ, {}, clear=True):
        try:
            client.complete_json("system", "user")
        except RuntimeError as error:
            assert "OLLAMA_API_KEY" in str(error)
        else:
            raise AssertionError("Expected missing Ollama API key to raise RuntimeError")


def test_ollama_cloud_retries_empty_response_then_parses_json():
    client = LLMClient(provider="ollama-cloud", model="test-model")
    responses = [
        {"choices": [{"message": {"content": ""}}], "done_reason": "stop"},
        {"choices": [{"message": {"content": '{"ok": true}'}}]},
    ]
    with patch.dict(os.environ, {"OLLAMA_API_KEY": "test-secret"}, clear=False):
        with patch.object(client, "_post", side_effect=responses) as post:
            with patch("src.llm_client.time.sleep"):
                assert client.complete_json("system", "user") == {"ok": True}

    assert post.call_count == 2
    assert post.call_args_list[0].args[0] == "https://ollama.com/v1/chat/completions"


def test_ollama_cloud_reports_repeated_empty_response():
    client = LLMClient(provider="ollama-cloud", model="test-model")
    empty_response = {"choices": [{"message": {"content": ""}}], "done_reason": "stop"}
    with patch.dict(os.environ, {"OLLAMA_API_KEY": "test-secret"}, clear=False):
        with patch.object(client, "_post", return_value=empty_response) as post:
            with patch("src.llm_client.time.sleep"):
                try:
                    client.complete_json("system", "user")
                except RuntimeError as error:
                    assert "empty response content" in str(error)
                    assert "3 attempts" in str(error)
                else:
                    raise AssertionError("Expected empty model output to raise RuntimeError")

    assert post.call_count == 3
