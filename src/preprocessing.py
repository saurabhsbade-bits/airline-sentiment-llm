import html
import re
import unicodedata

import pandas as pd


URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"(?<!\w)@\w+", re.UNICODE)
REPEAT_RE = re.compile(r"(.)\1{2,}", re.DOTALL)
HTML_TAG_RE = re.compile(r"<[^>]+>")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", "" if pd.isna(text) else str(text))
    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = REPEAT_RE.sub(r"\1\1", text)
    text = re.sub(r"[^\S\r\n]+", " ", text)
    return text.strip()


def preprocess(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    normalized = frame["text"].map(clean_text)
    frame["clean_text"] = normalized
    frame = frame[frame["clean_text"].str.len() > 0].copy()
    frame = frame.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    frame.insert(0, "post_id", [f"P{index:03d}" for index in range(1, len(frame) + 1)])
    return frame

