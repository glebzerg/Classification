"""Прогноз для отдельного текста или CSV без обучения."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from finnews_sentiment.features.preprocess import preprocess_text

BEST_MODEL = Path("models/best.joblib")


def load_model() -> Pipeline:
    return joblib.load(BEST_MODEL)


def predict_sentiment(texts: str | list[str], model: Pipeline) -> list[str]:
    batch = [texts] if isinstance(texts, str) else texts
    if not batch:
        raise ValueError("Передайте хотя бы одну новость")
    for number, text in enumerate(batch, 1):
        if not preprocess_text(text):
            raise ValueError(f"В примере №{number} нет текста")
    return model.predict(batch).tolist()


def predict_for_file(source: Path, dest: Path, model: Pipeline) -> None:
    if source.resolve() == dest.resolve():
        raise ValueError("Укажите другой файл для результатов")
    df = pd.read_csv(source, dtype=str, keep_default_na=False, skip_blank_lines=False)
    if "text" not in df or "pred_sentiment" in df:
        raise ValueError("Нужен столбец text и свободное имя pred_sentiment")
    df["pred_sentiment"] = predict_sentiment(df.text.tolist(), model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False, mode="x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Предложение на английском")
    source.add_argument("--input", type=Path, help="CSV UTF-8 со столбцом text")
    parser.add_argument("--output", type=Path, help="Новый CSV для прогнозов")
    args = parser.parse_args()
    if bool(args.input) != bool(args.output):
        parser.error("--input и --output используются вместе")
    try:
        model = load_model()
        if args.input:
            predict_for_file(args.input, args.output, model)
            print(args.output)
        else:
            print(predict_sentiment(args.text, model)[0])
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
