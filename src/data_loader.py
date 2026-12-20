from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {"tweet_id", "text", "airline_sentiment"}


def load_dataset(path: str | Path, limit: int = 150) -> tuple[pd.DataFrame, dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    source = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(source.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    original_count = len(source)
    missing_text_count = int(source["text"].isna().sum())
    source = source.dropna(subset=["text"]).copy()
    source["text"] = source["text"].astype(str)
    duplicates_before = len(source)
    source = source.drop_duplicates(subset=["tweet_id", "text"])
    duplicates_removed = duplicates_before - len(source)

    by_sentiment = []
    for sentiment in ("positive", "neutral", "negative"):
        rows = source[source["airline_sentiment"].str.lower() == sentiment]
        by_sentiment.append(rows)

    available = sum(len(rows) for rows in by_sentiment)
    if limit > available:
        limit = available

    per_group = max(1, limit // len(by_sentiment))
    remainder = limit - per_group * len(by_sentiment)
    selected = []
    for index, rows in enumerate(by_sentiment):
        take = per_group + (1 if index < remainder else 0)
        selected.append(rows.head(take))

    frame = pd.concat(selected).sort_index().reset_index(drop=True)
    summary = {
        "original_count": original_count,
        "missing_text_removed": missing_text_count,
        "duplicates_removed": duplicates_removed,
        "selected_count": len(frame),
    }
    return frame, summary

