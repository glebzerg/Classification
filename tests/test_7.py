import unittest

import pandas as pd

from finnews_sentiment.__main__ import demo


class DemoTests(unittest.TestCase):
    def test_demo(self):
        expected = pd.read_csv("examples/predictions.csv")
        predictions = demo()
        self.assertEqual(len(predictions), 5)
        pd.testing.assert_frame_equal(predictions, expected)
