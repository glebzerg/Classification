import unittest

import pandas as pd

from finnews_sentiment.models.error_analysis import mistakes


class ErrorTests(unittest.TestCase):
    def test_mistakes(self):
        df = pd.DataFrame({
            "text": ["Profit fell.", "No change."],
            "sentiment": ["negative", "neutral"],
            "predicted": ["neutral", "neutral"],
        })
        errors = mistakes(df)
        self.assertEqual(errors.text.tolist(), ["Profit fell."])
        self.assertEqual(errors.predicted.tolist(), ["neutral"])
        self.assertTrue(mistakes(df.iloc[1:]).empty)
