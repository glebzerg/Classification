"""Получение одной версии Financial PhraseBank без исполнения стороннего кода."""
import hashlib
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

RAW = Path("data/raw")
URL = "https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip"
SHA256 = "0e1a06c4900fdae46091d031068601e3773ba067c7cecb5b0da1dcba5ce989a6"
LABELS = ["negative", "neutral", "positive"]


def load_raw_news(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype="string", keep_default_na=False, na_values=[""])
    df.columns = df.columns.str.strip().str.lower()
    if df.columns.has_duplicates or not {"text", "sentiment"} <= set(df):
        raise ValueError("CSV должен содержать уникальные столбцы text и sentiment")
    return df[["text", "sentiment"]]


def load_phrasebank() -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    archive = RAW / "FinancialPhraseBank-v1.0.zip"
    if not archive.exists():
        with urlopen(URL, timeout=60) as response:
            data = response.read(700_000)
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Не удалось проверить полученный архив Financial PhraseBank")
        archive.write_bytes(data)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Контрольная сумма не совпала. Проверьте {archive}")
    with ZipFile(archive) as source:
        raw = source.read("FinancialPhraseBank-v1.0/Sentences_50Agree.txt")
    rows = [line.rsplit("@", 1) for line in raw.decode("latin-1").splitlines() if line.strip()]
    csv = RAW / "news.csv"
    pd.DataFrame(rows, columns=["text", "sentiment"]).to_csv(csv, index=False)
    return load_raw_news(csv)
