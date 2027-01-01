import unittest

import pandas as pd

from finnews_sentiment.features.preprocess import clean_news_data, preprocess_text


class CleaningTests(unittest.TestCase):
    def test_preserve_direction(self):
        self.assertEqual(preprocess_text(" NOT  up 5% "), "not up 5%")
        self.assertEqual(preprocess_text("<b>EPS</b> -$2 &amp; $3"), "eps -$2 & $3")
        self.assertEqual(preprocess_text(None), "")

    def test_reject_conflicts_and_duplicates(self):
        df = pd.DataFrame({
            "text": [" Up ", "up", "Flat", "flat", None, "<i></i>", " - ", "Down $5"],
            "sentiment": ["positive", "2", "neutral", "negative", "1", 1, 2, 0],
        })
        result = clean_news_data(df)
        self.assertEqual(result.text_clean.tolist(), ["up", "down $5"])
        self.assertEqual(result.label.tolist(), [2, 0])
        self.assertEqual(result.dollar_count.tolist(), [0, 1])

    def test_unknown_label(self):
        with self.assertRaisesRegex(ValueError, "sentiment"):
            clean_news_data(pd.DataFrame({"text": ["Up"], "sentiment": ["other"]}))
