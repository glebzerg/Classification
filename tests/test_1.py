from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from finnews_sentiment.data.load_data import load_raw_news


class DataTests(unittest.TestCase):
    def test_csv_without_headline(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            path.write_text(" Text ,SENTIMENT\nUp,positive\nDown,negative\n", encoding="utf-8")
            frame = load_raw_news(path)
            self.assertEqual(frame.shape, (2, 2))
            self.assertEqual(list(frame), ["text", "sentiment"])

    def test_missing_label_column(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text("text\nHello\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sentiment"):
                load_raw_news(path)
