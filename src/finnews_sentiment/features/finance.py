"""Дополнительные признаки для англоязычных финансовых предложений."""
from functools import lru_cache
import re

import simplemma

from finnews_sentiment.features.preprocess import preprocess_text


@lru_cache(maxsize=30_000)
def lemma(token: str) -> str:
    return simplemma.lemmatize(token, lang="en")


def lemmatize(text: str) -> str:
    return re.sub(r"[a-z]+", lambda m: lemma(m[0]), preprocess_text(text))


# Сравниваем только суммы с одинаковыми валютами и единицами.
AMOUNT = r"\b(eur|usd|gbp)\s*(-?\d+(?:\.\d+)?)\s*(million|mn|m|billion|bn|b)?\b"
PAIR = re.compile(AMOUNT + r"\s*,?\s*(to|from|compared (?:to|with)|versus|vs\.?)\s*" + AMOUNT)
UP = {"rise", "increase", "grow", "growth", "gain", "improve", "double", "higher", "jump", "surge"}
DOWN = {"fall", "decrease", "drop", "decline", "shrink", "lower", "reduce", "plunge", "weaken"}


def financial_text(text: str) -> str:
    words = lemmatize(text)
    # Словарь оставляет неоднозначные rose и fell без изменений.
    tokens = set(re.findall(r"[a-z]+", words + " " + preprocess_text(text)))
    if tokens & {"no", "not", "never"}:
        return words
    direction = int(bool(tokens & (UP | {"rose"}))) - int(bool(tokens & (DOWN | {"fell"})))
    match = PAIR.search(preprocess_text(text))
    if match:
        currency, first, unit, link, other, second, scale = match.groups()
        if currency == other and unit == scale:
            # «12 to 9» идёт по времени, «12 compared to 9» — наоборот.
            change = float(second) - float(first)
            if link != "to":
                change = -change
            direction = (change > 0) - (change < 0)
    if tokens & {"loss", "expense", "cost", "debt"}:
        direction *= -1
    if direction:
        words += " trend_up" if direction > 0 else " trend_down"
    return words
