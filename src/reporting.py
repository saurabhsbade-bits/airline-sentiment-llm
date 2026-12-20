import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt


THEME_KEYWORDS = {
    "Delays and cancellations": (
        "delay", "delayed", "late", "cancell", "cancelled", "rescheduled",
        "missed connection", "arrived early", "early arrival", "on time",
    ),
    "Customer service": (
        "customer service", "support", "representative", "call center", "agent",
        "responded", "response", "reply", "unanswered",
    ),
    "Baggage": ("baggage", "luggage", "suitcase", "checked bag", "lost bag"),
    "In-flight experience": (
        "in-flight", "inflight", "entertainment", "commercial", "commercials", "music", "seat",
        "legroom", "cabin", "meal", "food", "wifi", "onboard",
    ),
    "Booking and ticketing": (
        "booking", "reservation", "ticket", "check-in", "check in", "boarding pass",
    ),
    "Pricing and fees": (
        "price", "pricing", "fee", "charge", "fare", "cost", "expensive", "refund",
    ),
    "Routes and schedules": (
        "route", "schedule", "destination", "flight time", "flight schedule",
    ),
    "Airport and boarding": ("boarding", "gate", "airport", "terminal", "security line"),
    "Staff and crew": (
        "flight attendant", "crew", "pilot", "staff", "employee", "personnel",
    ),
    "App and website": (
        "app", "website", "online", "interface", "payment", "update", "crash",
    ),
    "Loyalty and rewards": ("loyalty", "frequent flyer", "miles", "points", "rewards"),
    "Safety": ("safety", "unsafe", "security concern"),
}
SENTIMENT_ORDER = ("Positive", "Neutral", "Negative", "Mixed")
SENTIMENT_COLORS = {
    "Positive": "#4CAF50",
    "Neutral": "#9E9E9E",
    "Negative": "#F44336",
    "Mixed": "#FF9800",
}


def sentiment_distribution_data(sentiment_counts: dict) -> list[tuple[str, int, str]]:
    return [
        (sentiment, sentiment_counts[sentiment], SENTIMENT_COLORS[sentiment])
        for sentiment in SENTIMENT_ORDER
        if sentiment in sentiment_counts
    ]


def normalize_theme(topic: str, evidence: str = "") -> str:
    text = re.sub(r"[^a-z0-9]+", " ", f"{topic} {evidence}".casefold()).strip()
    for theme, keywords in THEME_KEYWORDS.items():
        normalized_keywords = (
            re.sub(r"[^a-z0-9]+", " ", keyword.casefold()).strip()
            for keyword in keywords
        )
        if any(re.search(rf"\b{re.escape(keyword)}\b", text) for keyword in normalized_keywords):
            return theme
    return "Other / unclear"


def aggregate(
    results: list,
    challenge: dict,
    preprocessing_summary: dict,
    model_info: dict | None = None,
) -> dict:
    sentiments = Counter(row["sentiment"] for row in results)
    emotions = Counter(row["emotion"] for row in results)
    topics = Counter(
        normalize_theme(row.get("topic", ""), row.get("evidence", ""))
        for row in results
    )
    total = len(results)

    sentiment_percentages = {
        key: round(sentiments[key] / total * 100, 2) if total else 0
        for key in ("Positive", "Neutral", "Negative")
    }
    recurring_themes = [
        {"topic": topic, "count": count}
        for topic, count in topics.most_common(15)
    ]

    return {
        "dataset_subject": "U.S. airline social-media posts",
        "model": model_info or {},
        "preprocessing": preprocessing_summary,
        "total_analyzed": total,
        "sentiment_counts": dict(sentiments),
        "sentiment_percentages": sentiment_percentages,
        "dominant_emotions": dict(emotions.most_common()),
        "recurring_themes": recurring_themes,
        "challenge_task": challenge,
        "representative_posts": results[:5],
    }


def create_visualizations(report: dict, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    sentiment_counts = report["sentiment_counts"]
    sentiment_data = sentiment_distribution_data(sentiment_counts)
    plt.figure(figsize=(7, 4.5))
    plt.bar(
        [item[0] for item in sentiment_data],
        [item[1] for item in sentiment_data],
        color=[item[2] for item in sentiment_data],
    )
    plt.title("Sentiment Distribution")
    plt.ylabel("Number of posts")
    plt.tight_layout()
    paths["sentiment"] = output_dir / "sentiment_distribution.png"
    plt.savefig(paths["sentiment"])
    plt.close()

    emotions = report["dominant_emotions"]
    plt.figure(figsize=(8, 4.5))
    plt.bar(emotions.keys(), emotions.values(), color="#2196F3")
    plt.title("Emotion Distribution")
    plt.ylabel("Number of posts")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    paths["emotion"] = output_dir / "emotion_distribution.png"
    plt.savefig(paths["emotion"])
    plt.close()

    themes = report["recurring_themes"][:10]
    plt.figure(figsize=(9, 5.5))
    plt.barh(
        [item["topic"] for item in reversed(themes)],
        [item["count"] for item in reversed(themes)],
        color="#FF9800",
    )
    plt.title("Frequently Discussed Themes")
    plt.xlabel("Number of posts")
    plt.tight_layout()
    paths["themes"] = output_dir / "theme_distribution.png"
    plt.savefig(paths["themes"])
    plt.close()

    return {key: str(path) for key, path in paths.items()}
