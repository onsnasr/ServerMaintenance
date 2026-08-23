"""Inference wrapper: load the trained artifact once, predict from either
a ready-made feature dict or a short window of raw sensor history."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .features import engineer_features


class RULPredictor:
    def __init__(self, model_path: Path | None = None):
        model_path = model_path or config.MODEL_PATH
        if not model_path.exists():
            raise FileNotFoundError(
                f"No trained model at {model_path} — run `python -m rul_maintenance.train` "
                "(or `make train`) first."
            )
        artifact = joblib.load(model_path)
        self.model = artifact["model"]
        self.scaler = artifact["scaler"]
        self.sensor_cols: list[str] = artifact["sensor_cols"]
        self.feature_cols: list[str] = artifact["feature_cols"]
        self.window: int = artifact["window"]

    def predict_from_features(self, features: dict[str, float]) -> float:
        missing = [c for c in self.feature_cols if c not in features]
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        row = np.array([[features[c] for c in self.feature_cols]], dtype=float)
        return max(0.0, float(self.model.predict(row)[0]))

    def predict_from_history(self, history_df: pd.DataFrame) -> float:
        """``history_df``: the most recent raw cycles (up to ``self.window``) for a
        single engine, with the same columns produced by :func:`rul_maintenance.data.load_train`
        (minus RUL). Rolling statistics are computed over that window and the prediction is
        made from the last row."""
        df_feat, _, _ = engineer_features(
            history_df, self.sensor_cols, scaler=self.scaler, window=self.window
        )
        last_row = df_feat.iloc[[-1]]
        row = last_row[self.feature_cols].to_numpy(dtype=float)
        return max(0.0, float(self.model.predict(row)[0]))
