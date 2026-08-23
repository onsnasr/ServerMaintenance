import numpy as np
import pandas as pd

from rul_maintenance.features import engineer_features, select_informative_sensors


def _toy_df():
    return pd.DataFrame(
        {
            "engine_id": [1, 1, 1, 2, 2, 2],
            "cycle": [1, 2, 3, 1, 2, 3],
            "s1": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # zero variance -> should be dropped
            "s2": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "RUL": [2, 1, 0, 2, 1, 0],
        }
    )


def test_select_informative_sensors_drops_zero_variance_columns():
    kept = select_informative_sensors(_toy_df())
    assert kept == ["s2"]


def test_engineer_features_shape_and_no_missing_values():
    df = _toy_df()
    sensor_cols = select_informative_sensors(df)
    df_feat, feature_cols, scaler = engineer_features(df, sensor_cols, window=2)

    assert set(feature_cols) <= set(df_feat.columns)
    assert not df_feat[feature_cols].isna().any().any()
    # 1 scaled sensor + 6 engineered variants + cycle
    assert len(feature_cols) == 1 + 6 + 1
    assert scaler.n_features_in_ == len(sensor_cols)


def test_engineer_features_does_not_leak_target_derived_columns():
    df = _toy_df()
    sensor_cols = select_informative_sensors(df)
    _, feature_cols, _ = engineer_features(df, sensor_cols)

    assert "RUL_norm" not in feature_cols
    assert "cycle_ratio" not in feature_cols
    assert "RUL" not in feature_cols


def test_engineer_features_reuses_a_fitted_scaler_without_refitting():
    df = _toy_df()
    sensor_cols = select_informative_sensors(df)
    _, _, scaler = engineer_features(df, sensor_cols)

    other = df.copy()
    other["s2"] = other["s2"] + 100
    df_feat, _, reused_scaler = engineer_features(other, sensor_cols, scaler=scaler)

    assert reused_scaler is scaler
    # transformed with the *training* scaler, so a shifted input should not renormalize to
    # the same distribution as the original (that would indicate a silent re-fit).
    assert not np.allclose(df_feat["s2"].to_numpy(), df["s2"].to_numpy())
