"""Матрица ошибок и примеры из отложенной выборки."""
from pathlib import Path

from matplotlib.figure import Figure
import pandas as pd
from sklearn.metrics import confusion_matrix

from finnews_sentiment.data.load_data import LABELS
from finnews_sentiment.models.train_model import REPORTS


def mistakes(predictions: pd.DataFrame) -> pd.DataFrame:
    return predictions.loc[predictions.sentiment != predictions.predicted]


def analyze(out: Path = REPORTS) -> None:
    df = pd.read_csv(out / "test_predictions.csv")
    errors = mistakes(df)
    errors.to_csv(out / "errors.csv", index=False)
    cm = confusion_matrix(df.sentiment, df.predicted, labels=LABELS)
    fig = Figure(figsize=(7, 5.3), layout="constrained")
    ax = fig.subplots()
    ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set(xlabel="Прогноз модели", ylabel="Разметка в датасете")
    ax.set_title(f"Матрица ошибок   ·   {len(df)} предложений", pad=15, weight="bold", fontsize=14)
    for i, row in enumerate(cm):
        for j, count in enumerate(row):
            share = count / max(1, row.sum())
            ax.text(j, i, f"{count}\n{share:.1%}", ha="center", va="center", fontsize=13,
                    color="white" if count > cm.max() / 2 else "#0a284a")
    fig.savefig(out / "confusion_matrix.png", dpi=150)

    lines = [f"Ошибок {len(errors)} из {len(df)} ({len(errors)/len(df):.1%})",
             "Разметка → прогноз. До трёх примеров на каждую пару."]
    for (actual, predicted), group in errors.groupby(["sentiment", "predicted"]):
        lines.extend(["", f"{actual} → {predicted} ({len(group)})", *group.text.head(3)])
    (out / "error_examples.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[0])


if __name__ == "__main__":
    analyze()
