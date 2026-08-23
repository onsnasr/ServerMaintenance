"""Feature engineering shared by training and inference.

Deliberately excluded, compared to the original prototype:

- ``RUL_norm`` (RUL divided by each engine's own max RUL) — this is a
  transform of the *target*, so including it as an input feature is a
  target-leakage bug: the model would partly be predicting RUL from RUL.
- ``cycle_ratio`` (cycle divided by each engine's own *final* cycle count) —
  the final cycle count is only known in hindsight (that's the whole point of
  predicting RUL), so this leaks information that is not available at real
  inference time. Raw ``cycle`` (elapsed operating cycles) is kept instead,
  since that number *is* legitimately known online.
"""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config


def select_informative_sensors(
    df: pd.DataFrame, variance_threshold: float = config.SENSOR_VARIANCE_THRESHOLD
) -> list[str]:
    """Drop sensors that barely vary — they carry ~no predictive signal."""
    sensor_cols = [c for c in df.columns if c.startswith("s")]
    return [c for c in sensor_cols if df[c].var() > variance_threshold]


def engineer_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    scaler: StandardScaler | None = None,
    window: int = config.ROLLING_WINDOW,
) -> tuple[pd.DataFrame, list[str], StandardScaler]:
    """Scale sensors and add rolling-window statistics, per engine.

    Pass a already-fitted ``scaler`` (from training) to transform new data
    without re-fitting on it. Returns the augmented dataframe, the ordered
    list of feature column names the model expects, and the scaler used.
    """
    df = df.copy()
    if scaler is None:
        scaler = StandardScaler()
        df[sensor_cols] = scaler.fit_transform(df[sensor_cols])
    else:
        df[sensor_cols] = scaler.transform(df[sensor_cols])

    groups = df.groupby("engine_id")
    engineered: dict[str, pd.Series] = {}
    for col in sensor_cols:
        g = groups[col]
        engineered[f"{col}_roll_mean"] = g.transform(lambda x: x.rolling(window, min_periods=1).mean())
        engineered[f"{col}_roll_std"] = g.transform(
            lambda x: x.rolling(window, min_periods=1).std().fillna(0.0)
        )
        engineered[f"{col}_roll_min"] = g.transform(lambda x: x.rolling(window, min_periods=1).min())
        engineered[f"{col}_roll_max"] = g.transform(lambda x: x.rolling(window, min_periods=1).max())
        engineered[f"{col}_diff"] = g.transform(lambda x: x.diff().fillna(0.0))
        engineered[f"{col}_ema"] = g.transform(lambda x: x.ewm(span=window, adjust=False).mean())

    df = pd.concat([df, pd.DataFrame(engineered, index=df.index)], axis=1)

    feature_cols = list(sensor_cols) + list(engineered.keys()) + ["cycle"]
    return df, feature_cols, scaler
