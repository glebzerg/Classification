from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from finnews_sentiment.models.predict import load_model, predict_for_file, predict_sentiment


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def test_empty_input(self):
        for invalid in ["  ", [], ["hello", None], "<b></b>"]:
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                predict_sentiment(invalid, self.model)

    def test_loaded_model(self):
        self.assertEqual(predict_sentiment("<b>Profit</b> fell by 30%.", self.model), ["negative"])
        self.assertEqual(predict_sentiment(["Profit rose by 30%.", "Profit fell by 30%."],
                                           self.model), ["positive", "negative"])

    def test_blank_csv_row_stops_before_writing(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.csv"
            dest = Path(tmp) / "out.csv"
            src.write_text("text\nProfit rose.\n\nProfit fell.\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "№2"):
                predict_for_file(src, dest, self.model)
            self.assertFalse(dest.exists())

    def test_file_keeps_columns_and_order(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.csv"
            dest = Path(tmp) / "out.csv"
            pd.DataFrame({"id": [2, 1], "text": ["Profit rose.", "Profit fell."]}).to_csv(src, index=False)
            with self.assertRaises(ValueError):
                predict_for_file(src, src, self.model)
            predict_for_file(src, dest, self.model)
            df = pd.read_csv(dest)
            self.assertEqual(df.id.tolist(), [2, 1])
            self.assertEqual(df.pred_sentiment.tolist(), ["positive", "negative"])
