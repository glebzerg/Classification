import unittest

from finnews_sentiment.features.finance import financial_text, lemmatize
from finnews_sentiment.models.train_improved import improvement


class ExperimentTests(unittest.TestCase):
    def test_improvement(self):
        self.assertAlmostEqual(improvement(0.5, 0.55), 10)
        self.assertAlmostEqual(improvement(0.5, 0.4), -20)

    def test_lemmas(self):
        self.assertEqual(lemmatize("<b>shares</b>"), "share")

    def test_profit_and_loss_have_opposite_direction(self):
        self.assertIn("trend_down", financial_text("Profit fell by 3%"))
        self.assertIn("trend_up", financial_text("Revenue rose."))
        self.assertIn("trend_up", financial_text("Operating losses fell by 3%"))
        self.assertNotIn("trend_up", financial_text("Profit did not rise"))

    def test_stated_amounts(self):
        self.assertIn("trend_up", financial_text("Net profit was EUR 7.2m compared to EUR 3.4m"))
        self.assertIn("trend_down", financial_text("Sales went from EUR 12m to EUR 9m"))
        self.assertNotIn("trend_", financial_text("Sales went from EUR 1m to USD 5m"))
