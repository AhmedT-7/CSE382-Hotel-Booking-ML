"""Quick checks for the cancellation prediction code.

python -m unittest discover -s tests -p "test_classification.py"

A small model is trained on a sample of the training rows, so the saved model
from tune_classification.py is not needed.
"""

import json
import unittest
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.classification import (
    EXAMPLE_BOOKING,
    allowed_values,
    load_splits,
    predict_booking,
)
from src.preprocessing import build_preprocessor

ROOT = Path(__file__).resolve().parents[1]


class ClassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits, _ = load_splits()
        X = cls.splits["X_train"].sample(n=3000, random_state=42)
        y = cls.splits["y_train"].loc[X.index]
        pipeline = Pipeline(steps=[
            ("preprocessing", build_preprocessor(X)),
            ("classifier", RandomForestClassifier(
                n_estimators=20, random_state=42)),
        ])
        pipeline.fit(X, y)
        cls.saved = {"model": pipeline, "name": "test model"}

    def test_shared_split_sizes(self):
        sizes = [len(self.splits["X_" + part]) for part in ("train", "val", "test")]
        self.assertEqual(sizes, [55920, 12054, 11356])

    def test_inputs_have_no_target_or_later_information(self):
        for forbidden in ("IsCanceled", "ADR", "ReservationStatus",
                          "ReservationStatusDate", "AssignedRoomType",
                          "BookingChanges", "Country", "DepositType"):
            self.assertNotIn(forbidden, self.splits["X_train"].columns)

    def test_prediction_format(self):
        result = predict_booking(EXAMPLE_BOOKING, self.saved)
        self.assertIsInstance(result["canceled"], bool)
        self.assertTrue(0 <= result["probability"] <= 1)
        self.assertEqual(result["model"], "test model")

    def test_team_example_booking_is_accepted(self):
        # Raw row: text padded with spaces and an extra Country field.
        booking = json.loads(
            (ROOT / "example_booking.json").read_text(encoding="utf-8-sig"))
        self.assertIn("probability", predict_booking(booking, self.saved))

    def test_same_booking_gives_same_answer(self):
        first = predict_booking(EXAMPLE_BOOKING, self.saved)
        second = predict_booking(dict(EXAMPLE_BOOKING), self.saved)
        self.assertEqual(first, second)

    def test_bad_input_is_rejected(self):
        with self.assertRaises(ValueError):
            predict_booking({**EXAMPLE_BOOKING, "Meal": "XX"}, self.saved)
        with self.assertRaises(ValueError):
            predict_booking({**EXAMPLE_BOOKING, "Adults": -1}, self.saved)
        with self.assertRaises(ValueError):
            predict_booking({"LeadTime": 5}, self.saved)

    def test_allowed_values_come_from_training(self):
        choices = allowed_values(self.saved["model"])
        self.assertIn("MarketSegment", choices)
        self.assertNotIn("DepositType", choices)
        self.assertNotIn("LeadTime", choices)


if __name__ == "__main__":
    unittest.main()
