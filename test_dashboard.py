"""Automated verification tests for groundwater_utils and Streamlit app.py."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from groundwater_utils import (
    classify_depth,
    compute_feature_contributions,
    compute_model_metrics,
    load_dataset,
    load_model_bundle,
    predict_batch,
    predict_depth,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "data" / "groundwater_model.pkl"
DATA_PATH = BASE_DIR / "data" / "groundwater_level_synthetic_dataset.csv"


class DashboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle = load_model_bundle(MODEL_PATH)
        self.df = load_dataset(DATA_PATH, self.bundle["safe_limit"], self.bundle["watch_limit"])

    def test_model_bundle_and_sample_prediction(self) -> None:
        self.assertEqual(
            self.bundle["features"],
            ["rainfall_mm", "pumping_hours_per_day", "working_borewells", "month"],
        )
        self.assertEqual(self.bundle["safe_limit"], 8.0)
        self.assertEqual(self.bundle["watch_limit"], 11.0)

        # Matches Cell 4 in train.ipynb: rainfall=50, pumping=6, borewells=15, month=5 -> ~10.00m WATCH
        pred = predict_depth(
            self.bundle, rainfall_mm=50, pumping_hours_per_day=6, working_borewells=15, month=5
        )
        self.assertGreaterEqual(pred, 9.95)
        self.assertLessEqual(pred, 10.05)
        self.assertEqual(
            classify_depth(pred, self.bundle["safe_limit"], self.bundle["watch_limit"]),
            "WATCH",
        )

    def test_boundary_classifications(self) -> None:
        self.assertEqual(classify_depth(8.00), "SAFE")
        self.assertEqual(classify_depth(8.01), "WATCH")
        self.assertEqual(classify_depth(11.00), "WATCH")
        self.assertEqual(classify_depth(11.01), "CRITICAL")

    def test_non_negative_prediction_clipping(self) -> None:
        pred = predict_depth(
            self.bundle, rainfall_mm=2000, pumping_hours_per_day=0.0, working_borewells=0, month=12
        )
        self.assertEqual(pred, 0.0)

    def test_feature_contributions_sum_to_prediction(self) -> None:
        intercept, contrib_df = compute_feature_contributions(
            self.bundle, rainfall_mm=50, pumping_hours_per_day=6, working_borewells=15, month=5
        )
        total = intercept + float(contrib_df["contribution_m"].sum())
        pred = predict_depth(
            self.bundle, rainfall_mm=50, pumping_hours_per_day=6, working_borewells=15, month=5
        )
        self.assertAlmostEqual(total, pred, places=6)

    def test_dataset_and_model_metrics(self) -> None:
        self.assertEqual(len(self.df), 400)
        self.assertTrue(set(self.df["status"].unique()).issubset({"SAFE", "WATCH", "CRITICAL"}))

        metrics = compute_model_metrics(self.bundle, self.df)
        self.assertEqual(metrics["train_count"], 320)
        self.assertEqual(metrics["test_count"], 80)
        self.assertAlmostEqual(metrics["test_scores"]["R2 Score"], 0.8369, places=3)
        self.assertAlmostEqual(metrics["test_scores"]["MAE (m)"], 0.6240, places=3)

    def test_batch_prediction_valid_and_invalid_inputs(self) -> None:
        valid_df = pd.DataFrame(
            [
                {
                    "village": "Rampur",
                    "rainfall_mm": 300,
                    "pumping_hours_per_day": 3,
                    "working_borewells": 10,
                    "month": 8,
                },
                {
                    "village": "Devgaon",
                    "rainfall_mm": 5,
                    "pumping_hours_per_day": 9,
                    "working_borewells": 23,
                    "month": 4,
                },
            ]
        )
        out = predict_batch(self.bundle, valid_df)
        self.assertEqual(list(out["predicted_status"]), ["SAFE", "CRITICAL"])

        with self.assertRaisesRegex(ValueError, "missing required column"):
            predict_batch(self.bundle, valid_df.drop(columns=["month"]))

        bad_month = valid_df.copy()
        bad_month.loc[0, "month"] = 13
        with self.assertRaisesRegex(ValueError, "between 1 and 12"):
            predict_batch(self.bundle, bad_month)

        bad_nan = valid_df.copy()
        bad_nan["rainfall_mm"] = bad_nan["rainfall_mm"].astype(object)
        bad_nan.loc[0, "rainfall_mm"] = "not-a-number"
        with self.assertRaisesRegex(ValueError, "missing or non-numeric"):
            predict_batch(self.bundle, bad_nan)

    def test_streamlit_app_renders_and_interacts_without_errors(self) -> None:
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"App raised exception: {at.exception}")
        self.assertFalse(at.error, f"App showed error: {at.error}")

        # Click preset button ("Dry Summer Crisis (April)") and verify update
        crisis_buttons = [b for b in at.button if "Dry Summer Crisis" in b.label]
        self.assertEqual(len(crisis_buttons), 1)
        crisis_buttons[0].click()
        at.run()
        self.assertFalse(at.exception, f"App raised exception after preset click: {at.exception}")
        self.assertFalse(at.error, f"App showed error after preset click: {at.error}")
        self.assertEqual(at.session_state["month"], 4)
        self.assertEqual(at.session_state["working_borewells"], 22)

        # Test empty village filter edge case in Historical tab
        at.multiselect[0].set_value([])
        at.run()
        self.assertFalse(at.exception, f"App raised exception with empty filter: {at.exception}")
        self.assertFalse(at.error, f"App showed error with empty filter: {at.error}")
        self.assertTrue(any("No records match" in info.value for info in at.info))


if __name__ == "__main__":
    unittest.main()
