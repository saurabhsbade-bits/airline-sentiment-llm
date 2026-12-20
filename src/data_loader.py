from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {"text", "airline_sentiment"}


def load_dataset(
    path: str | Path,
    limit: int = 150,
    airline: str | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    if limit < 1:
        raise ValueError("limit must be at least 1")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    source = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(source.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    original_count = len(source)
    missing_text_count = int(source["text"].isna().sum())
    source = source.dropna(subset=["text", "airline_sentiment"]).copy()
    keep_columns = ["text", "airline_sentiment"]
    if "airline" in source.columns:
        keep_columns.append("airline")
    elif airline is not None:
        raise ValueError("Cannot filter by airline: dataset has no 'airline' column")
    source = source.loc[:, keep_columns].copy()
    if "airline" not in source.columns:
        source["airline"] = "Unspecified"
    source["text"] = source["text"].astype(str)
    source["airline_sentiment"] = source["airline_sentiment"].astype(str).str.lower()

    if airline is not None:
        requested_airline = airline.strip()
        source = source[
            source["airline"].astype(str).str.casefold() == requested_airline.casefold()
        ].copy()
        if source.empty:
            raise ValueError(f"No posts found for airline {requested_airline!r}")

    duplicates_before = len(source)
    source = source.drop_duplicates(subset=["text"])
    duplicates_removed = duplicates_before - len(source)

    labels = ("positive", "neutral", "negative")
    per_group, remainder = divmod(limit, len(labels))
    selected = []
    available_counts = {}
    for index, sentiment in enumerate(labels):
        rows = source[source["airline_sentiment"] == sentiment]
        available_counts[sentiment] = len(rows)
        take = min(per_group + (1 if index < remainder else 0), len(rows))
        if take:
            selected.append(rows.sample(n=take, random_state=seed + index))

    if not selected:
        raise ValueError("No posts with Positive, Neutral, or Negative sentiment were found")

    frame = pd.concat(selected).sample(frac=1, random_state=seed).reset_index(drop=True)
    summary = {
        "original_count": original_count,
        "missing_text_removed": missing_text_count,
        "duplicates_removed": duplicates_removed,
        "airline_filter": airline.strip() if airline else None,
        "sampling_seed": seed,
        "sampling_strategy": "random stratified by source sentiment",
        "available_by_source_sentiment": available_counts,
        "selected_count": len(frame),
        "selected_by_source_sentiment": frame["airline_sentiment"].value_counts().to_dict(),
    }
    return frame, summary

