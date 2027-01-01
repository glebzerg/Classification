import unittest

import pandas as pd

from finnews_sentiment.data.load_data import LABELS
from finnews_sentiment.models.train_model import build_baseline_pipeline, split_data


class BaselineTests(unittest.TestCase):
    def test_holdout(self):
        df = pd.DataFrame({"sentiment": LABELS * 10, "text": [f"news word{i}" for i in range(30)]})
        train, test = split_data(df)
        self.assertEqual(len(test), 6)
        self.assertEqual(test.sentiment.value_counts().tolist(), [2, 2, 2])
        self.assertFalse(set(test.index) & set(train.index))
        model = build_baseline_pipeline().fit(train.text, train.sentiment)
        model.predict(test.text)
        self.assertNotIn(f"word{test.index[0]}", model.named_steps["tfidf"].vocabulary_)
        self.assertEqual(list(test.index), list(split_data(df)[1].index))

    def test_preprocessing_inside_pipeline(self):
        model = build_baseline_pipeline().fit(["<i>Up</i>", "down", "flat"], LABELS)
        self.assertEqual(model.predict(["<b>UP</b>"])[0], model.predict(["up"])[0])
        self.assertIn("up", model.named_steps["tfidf"].vocabulary_)
