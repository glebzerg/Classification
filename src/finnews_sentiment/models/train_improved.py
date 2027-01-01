"""Сравнение моделей на одинаковых разбиениях обучающей части."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import LinearSVC

from finnews_sentiment.features.finance import financial_text, lemmatize
from finnews_sentiment.features.preprocess import CLEAN_CSV
from finnews_sentiment.models.train_model import (
    REPORTS, SEED, build_baseline_pipeline, save_result, split_data,
)


def improvement(baseline: float, score: float) -> float:
    return (score / baseline - 1) * 100


def experiments():
    yield "TF-IDF + логистическая регрессия", {}
    yield "Лемматизация", {"tfidf__preprocessor": [lemmatize]}
    yield "Триграммы", {"tfidf__ngram_range": [(1, 3)]}
    yield "Случайный лес", {"clf": [RandomForestClassifier(n_estimators=100, random_state=SEED)]}
    yield "LinearSVC", {"clf": [LinearSVC(random_state=SEED, max_iter=3000)]}
    yield "Подбор параметров регрессии", {
        "clf__C": [0.1, 1, 10], "clf__class_weight": [None, "balanced"],
    }
    yield "LinearSVC + леммы и динамика показателей", {
        "tfidf__preprocessor": [financial_text], "tfidf__max_features": [None],
        "tfidf__min_df": [2], "tfidf__sublinear_tf": [True],
        "clf": [LinearSVC(class_weight="balanced", max_iter=3000, random_state=SEED)],
    }


def compare(df: pd.DataFrame, baseline: float) -> None:
    train, test = split_data(df)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scores = {}
    winner = None
    for name, grid in experiments():
        search = GridSearchCV(build_baseline_pipeline(), grid, scoring="f1_macro",
                              cv=cv, error_score="raise")
        search.fit(train.text, train.sentiment)
        if "clf__C" in grid:
            name += f" (C={search.best_params_['clf__C']}, веса={search.best_params_['clf__class_weight']})"
        score = search.best_score_
        if winner is None or score > max(scores.values()):
            winner = search.best_estimator_
        scores[name] = score
        print(f"{name} · CV {score:.5f}", flush=True)

    # Контрольный набор используется только после выбора по CV.
    best_name = max(scores, key=scores.get)
    final = save_result("best", winner, test)
    predictions = test[["text", "sentiment"]].copy()
    predictions["predicted"] = winner.predict(test.text)
    predictions.to_csv(REPORTS / "test_predictions.csv", index=False)

    reference = next(iter(scores.values()))
    lines = ["# Сравнение моделей", "",
             f"Три стратифицированных разбиения на {len(train)} обучающих примерах. "
             "Прирост рассчитан относительно исходного Macro F1 на тех же разбиениях.",
             "", "| Метод | Macro F1 (CV) | Прирост |", "|---|---:|---:|"]
    for name, score in scores.items():
        lines.append(f"| {name} | {score:.4f} | {improvement(reference, score):+.2f}% |")
    lines.extend(["", f"По среднему Macro F1 выбран метод **{best_name}**.", "",
                  f"На отложенных {len(test)} примерах базовая модель получила {baseline:.6f}, "
                  f"выбранная — {final:.6f}. Прирост {improvement(baseline, final):+.2f}% "
                  f"({(final-baseline)*100:+.2f} п. п.)."])
    (REPORTS / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    from finnews_sentiment.models.train_model import train_baseline

    data = pd.read_csv(CLEAN_CSV)
    compare(data, train_baseline(data))
