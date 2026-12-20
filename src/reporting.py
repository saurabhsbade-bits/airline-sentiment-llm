import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt


def aggregate(results: list, challenge: dict, preprocessing_summary: dict) -> dict:
    sentiments = Counter(row["sentiment"] for row in results)
    emotions = Counter(row["emotion"] for row in results)
    topics = Counter(row["topic"].strip().lower() for row in results if row["topic"].strip())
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

    sentiment = report["sentiment_counts"]
    plt.figure(figsize=(7, 4.5))
    plt.bar(sentiment.keys(), sentiment.values(), color=["#4CAF50", "#9E9E9E", "#F44336"])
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
