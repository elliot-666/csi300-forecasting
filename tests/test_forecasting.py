"""Offline checks for the forecasting pipeline, using synthetic trading days."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import config
from train import build_model
from utils.data_loader import load_and_preprocess
from utils.metrics import evaluate_all


class ForecastTests(unittest.TestCase):
    def test_train_only_scaling_and_alignment(self):
        days = np.arange(240, dtype=float)
        prices = 100 + days * 0.1 + np.sin(days)
        prices[-2:] += 1000  # An extreme test observation must never affect training.
        daily = pd.DataFrame({
            "date": pd.bdate_range("2020-01-01", periods=len(days)),
            "open": prices - 0.1, "high": prices + 1, "low": prices - 1,
            "close": prices, "volume": days * 13 + 1000,
        })
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "daily.csv"
            processed = Path(temp) / "processed.csv"
            daily.iloc[::-1].to_csv(raw, index=False)
            with patch.multiple(config, RAW_DATA_PATH=raw, PROCESSED_DATA_PATH=processed):
                train, val, test, target_scaler, x_scaler = load_and_preprocess()
            frame = pd.read_csv(processed)

        self.assertTrue(frame.date.is_monotonic_increasing)
        n = len(frame) - config.SEQ_LEN
        self.assertEqual(len(train.dataset), int(n * config.TRAIN_RATIO))
        self.assertEqual(len(train.dataset) + len(val.dataset) + len(test.dataset), n)
        self.assertGreater(float(test.dataset.y.max()), 1.0)
        self.assertGreater(float(test.dataset.X[:, :, 3].max()), 1.0)
        self.assertAlmostEqual(float(train.dataset.y.max()), 1.0, places=5)
        self.assertLessEqual(float(train.dataset.X.max()), 1.00001)
        boundary = len(train.dataset) + config.SEQ_LEN
        x, y = val.dataset[0]
        np.testing.assert_allclose(
            x_scaler.inverse_transform(x.numpy())[:, config.FEATURE_COLS.index("close")],
            frame.close.iloc[boundary - config.SEQ_LEN:boundary], rtol=1e-5,
        )
        actual = target_scaler.inverse_transform([[y.item()]])[0, 0]
        self.assertAlmostEqual(actual, frame.close.iloc[boundary], places=4)

    @torch.no_grad()
    def test_model_outputs(self):
        x = torch.randn(3, config.SEQ_LEN, len(config.FEATURE_COLS))
        for name in ["LSTM", "BiLSTM", "CNN-BiLSTM", "BiLSTM-AM", "CNN-BiLSTM-AM"]:
            with self.subTest(model=name):
                model = build_model(name, x.size(-1)).eval()
                y = model(x)
                self.assertEqual(tuple(y.shape), (len(x),))
                self.assertTrue(torch.isfinite(y).all())
                if name.endswith("-AM"):
                    pred, weights = model(x, return_attention=True)
                    torch.testing.assert_close(pred, y)
                    self.assertEqual(weights.shape, x.shape[:2])
                    torch.testing.assert_close(weights.sum(1), torch.ones(len(x)))

    def test_metrics(self):
        scores = evaluate_all(np.array([100., 200.]), np.array([90., 220.]))
        self.assertAlmostEqual(scores["MAE"], 15.)
        self.assertAlmostEqual(scores["RMSE"], np.sqrt(250.))
        self.assertAlmostEqual(scores["MAPE"], 10.)
        self.assertAlmostEqual(scores["R2"], 0.9)


if __name__ == "__main__":
    unittest.main()
