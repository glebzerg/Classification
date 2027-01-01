"""Базовая модель и общее для всех экспериментов разбиение."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from finnews_sentiment.data.load_data import LABELS
from finnews_sentiment.features.preprocess import CLEAN_CSV, preprocess_text

SEED = 42
MODELS = Path("models")
REPORTS = Path("reports")


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df.sentiment)
    return train, test


def build_baseline_pipeline() -> Pipeline:
    # Внутри Pipeline очистка работает и при прогнозе на сыром тексте.
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=preprocess_text, max_features=5000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=200)),
    ])


def save_result(name: str, model: Pipeline, test: pd.DataFrame) -> float:
    predictions = model.predict(test.text)
    score = f1_score(test.sentiment, predictions, average="macro")
    report = classification_report(test.sentiment, predictions, labels=LABELS, digits=4, zero_division=0)
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / f"{name}.joblib", compress=3)
    (REPORTS / f"{name}_result.txt").write_text(
        f"Macro F1 = {score:.6f}\n\n{report}", encoding="utf-8"
    )
    print(f"{name} · Macro F1 = {score:.6f}\n{report}")
    return score


def train_baseline(df: pd.DataFrame) -> float:
    train, test = split_data(df)
    model = build_baseline_pipeline().fit(train.text, train.sentiment)
    return save_result("baseline", model, test)


if __name__ == "__main__":
    train_baseline(pd.read_csv(CLEAN_CSV))
