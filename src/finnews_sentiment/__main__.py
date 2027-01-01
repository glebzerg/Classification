"""Обучение на Financial PhraseBank и демонстрация сохранённой модели."""
import argparse

import pandas as pd

from finnews_sentiment.models.predict import load_model, predict_sentiment


def demo() -> pd.DataFrame:
    examples = pd.read_csv("examples/news.csv")
    examples["pred_sentiment"] = predict_sentiment(examples.text.tolist(), load_model())
    return examples


def train() -> None:
    from finnews_sentiment.data.load_data import load_phrasebank
    from finnews_sentiment.features.preprocess import prepare
    from finnews_sentiment.models.error_analysis import analyze
    from finnews_sentiment.models.train_improved import compare
    from finnews_sentiment.models.train_model import train_baseline
    from finnews_sentiment.visualization.eda import run_eda

    raw = load_phrasebank()
    run_eda(raw)
    data = prepare(raw)
    baseline = train_baseline(data)
    compare(data, baseline)
    analyze()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["demo", "train"])
    if parser.parse_args().command == "train":
        train()
    else:
        print(demo().to_string(index=False))
