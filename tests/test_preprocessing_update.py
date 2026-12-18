from pathlib import Path
import unittest
import tempfile
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LinearRegression, LogisticRegression
from src.features import FEATURES, make_input_features
from src.preprocessing import (prepare_supervised_data,
                               build_model_pipeline, predict_booking)

ROOT = Path(__file__).resolve().parents[1]

class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(ROOT / "data" / "H2.csv")

    def test_dataset_and_groups(self):
        self.assertEqual(self.df.shape, (79330, 31))
        for task in ("regression", "classification"):
            splits, pre = prepare_supervised_data(self.df, task)
            groups = [set(splits["groups_" + name]) for name in ("train", "val", "test")]
            self.assertFalse(groups[0] & groups[1])
            self.assertFalse(groups[0] & groups[2])
            self.assertFalse(groups[1] & groups[2])
            self.assertEqual(sum(len(splits["X_" + name]) for name in ("train", "val", "test")), len(self.df))
            self.assertEqual([len(splits["X_" + name]) for name in ("train", "val", "test")],
                             [55920, 12054, 11356])
            train = pre.fit_transform(splits["X_train"])
            val = pre.transform(splits["X_val"])
            self.assertEqual(train.shape[1], val.shape[1])
            for forbidden in ("ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate", "AssignedRoomType"):
                self.assertNotIn(forbidden, splits["X_train"].columns)

    def test_task_specific_features(self):
        regression = make_input_features(self.df, "regression")
        classification = make_input_features(self.df, "classification")
        self.assertIn("Country", regression.columns)
        self.assertNotIn("Country", classification.columns)
        self.assertIn("DepositType", regression.columns)
        self.assertNotIn("DepositType", classification.columns)
        self.assertNotIn("ADR", classification.columns)
        self.assertNotIn("IsCanceled", regression.columns)
        self.assertNotIn("LogLeadTime", regression.columns)
        self.assertNotIn("LogLeadTime", classification.columns)
        self.assertEqual(set(regression.columns) - set(classification.columns), {"Country", "DepositType"})

    def test_saved_inference_and_reduction(self):
        for task, model, reduction in (
            ("regression", LinearRegression(), PCA(n_components=5, random_state=42)),
            ("classification", LogisticRegression(max_iter=500), LinearDiscriminantAnalysis(n_components=1)),
        ):
            splits, _ = prepare_supervised_data(self.df, task)
            # Small training-only subset for a quick integration check, not a model experiment.
            X = splits["X_train"].sample(n=3000, random_state=42)
            y = splits["y_train"].loc[X.index]
            pipeline = build_model_pipeline(X, model, reduction)
            pipeline.fit(X, y)
            booking = self.df.loc[splits["X_val"].index[0], FEATURES[task]].to_dict()
            booking["Meal"] = "unseen_category"
            direct = predict_booking(pipeline, booking, task)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "pipeline.joblib"
                joblib.dump(pipeline, path)
                loaded = joblib.load(path)
                self.assertAlmostEqual(direct, predict_booking(loaded, booking, task))
            self.assertTrue(np.isfinite(direct))

if __name__ == "__main__":
    unittest.main()
