"""Evaluate the trained model on the official, held-out-*engine* C-MAPSS test set.

This is the fairer generalization number: `train.py`'s validation split is a random
row split (rows from the same engine can land on both sides), while every engine in
`test_FD001.txt` was never seen during training at all.

Run: ``python scripts/evaluate_on_test_set.py`` (after `make train`).
"""

import json

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from rul_maintenance import config
from rul_maintenance.data import load_test
from rul_maintenance.features import engineer_features
from rul_maintenance.predict import RULPredictor


def main() -> None:
    predictor = RULPredictor()
    df = load_test()
    df_feat, feature_cols, _ = engineer_features(
        df, predictor.sensor_cols, scaler=predictor.scaler, window=predictor.window
    )

    # One prediction per engine, at its last recorded (most informative) cycle —
    # matches how the RUL_FD001.txt ground truth is defined.
    last_per_engine = df_feat.sort_values("cycle").groupby("engine_id").tail(1)

    X = last_per_engine[feature_cols].to_numpy(dtype=float)
    y_true = last_per_engine["RUL"].to_numpy(dtype=float)
    y_pred = np.clip(predictor.model.predict(X), 0, None)

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "n_engines": len(y_true),
    }
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.TEST_METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Held-out-engine test metrics ({metrics['n_engines']} engines):")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
