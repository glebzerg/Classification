"""Разведочный анализ исходных текстов."""
from pathlib import Path

from matplotlib.figure import Figure
import pandas as pd

from finnews_sentiment.data.load_data import LABELS, load_phrasebank

REPORTS = Path("reports")


def chart(title, xlabel):
    fig = Figure(figsize=(8, 4.3), layout="constrained")
    ax = fig.subplots()
    ax.set_title(title, loc="left", fontsize=15, weight="bold", pad=15)
    ax.set(xlabel=xlabel, ylabel="Число предложений")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8f0")
    return fig, ax


def run_eda(df: pd.DataFrame, out: Path = REPORTS) -> None:
    out.mkdir(parents=True, exist_ok=True)
    counts = df.sentiment.value_counts().reindex(LABELS, fill_value=0)
    lengths = df.text.str.len().dropna().astype(int)
    words = df.text.str.split().str.len()
    fig, ax = chart("Тональность финансовых новостей", "")
    bars = ax.bar(["Негативная", "Нейтральная", "Позитивная"], counts,
                  color=["#c6543f", "#547397", "#00816d"], width=0.56)
    ax.bar_label(bars, [f"{n}  ({n/len(df):.1%})" for n in counts], padding=5)
    ax.margins(y=0.16)
    fig.savefig(out / "sentiment_distribution.png", dpi=150)

    fig, ax = chart("Длина предложений", "Символы с пробелами")
    ax.hist(lengths, bins=50, color="#38669a", edgecolor="white")
    ax.axvline(lengths.median(), color="#c6543f", label=f"Медиана {lengths.median():.0f}")
    ax.legend(frameon=False)
    fig.savefig(out / "text_length_distribution.png", dpi=150)

    lines = [f"Размер таблицы {df.shape}", f"Типы\n{df.dtypes.to_string()}",
             f"Пропуски\n{df.isna().sum().to_string()}", f"Повторы строк {df.duplicated().sum()}",
             f"Повторы текстов {df.text.duplicated().sum()}", counts.to_string(),
             f"Символы\n{lengths.describe().round(1).to_string()}",
             f"Слова\n{words.describe().round(1).to_string()}",
             f"Первые пять строк\n{df.head().to_string(index=False)}"]
    for label in LABELS:
        lines.extend([label, *df.loc[df.sentiment == label, "text"].dropna().head(2)])
    lines.extend(["Выводы",
                  f"Преобладает класс {counts.idxmax()} ({counts.max()/len(df):.1%}). "
                  "Для сравнения моделей каждому классу дадим равный вес в Macro F1.",
                  f"Типичная длина предложения по медиане — {words.median():.0f} слов. "
                  "Перед разделением данных проверим повторы и противоречия разметки."])
    (out / "eda.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(df.shape, counts.to_dict())


if __name__ == "__main__":
    run_eda(load_phrasebank())
