"""Одинаковая очистка предложений для обучения и прогноза."""
from html import unescape
from pathlib import Path
import re

import pandas as pd

from finnews_sentiment.data.load_data import LABELS, RAW, load_raw_news

CLEAN_CSV = Path("data/processed/clean_news.csv")
CODES = {name: i for i, name in enumerate(LABELS)}


def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]*>", " ", unescape(text)).lower()
    text = " ".join(text.split())
    return text if any(c.isalpha() for c in text) else ""


def clean_news_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["text", "sentiment"]).copy()
    df["text_clean"] = df.text.map(preprocess_text)
    df = df.loc[df.text_clean != ""].copy()
    labels = df.sentiment.astype("string").str.strip().str.lower()
    df["sentiment"] = labels.replace({str(i): name for name, i in CODES.items()})
    if not df.sentiment.isin(LABELS).all():
        raise ValueError("Неизвестный sentiment. Нужны negative, neutral, positive или 0, 1, 2")
    # При конфликте разметки нельзя произвольно выбирать первую метку.
    consistent = df.groupby("text_clean").sentiment.transform("nunique") == 1
    df = df.loc[consistent].drop_duplicates("text_clean").reset_index(drop=True)
    df["label"] = df.sentiment.map(CODES)
    df["word_count_clean"] = df.text_clean.str.split().str.len()
    df["char_count"] = df.text_clean.str.len()
    df["dollar_count"] = df.text_clean.str.count(r"\$")
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    clean = clean_news_data(df)
    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(CLEAN_CSV, index=False)
    print(f"До очистки {len(df)}, после {len(clean)}", clean.sentiment.value_counts().to_dict())
    return clean


if __name__ == "__main__":
    prepare(load_raw_news(RAW / "news.csv"))
