import pytest

from rul_maintenance.data import load_train
from rul_maintenance.features import engineer_features
from rul_maintenance.predict import RULPredictor


def test_predict_from_features_returns_a_plausible_rul(trained_model):
    predictor = RULPredictor()
    df = load_train()
    df_feat, feature_cols, _ = engineer_features(
        df[df["engine_id"] == 1], predictor.sensor_cols, scaler=predictor.scaler, window=predictor.window
    )
    features = df_feat.iloc[0][feature_cols].to_dict()

    prediction = predictor.predict_from_features(features)
    assert isinstance(prediction, float)
    assert prediction >= 0.0


def test_predict_from_features_rejects_missing_features(trained_model):
    predictor = RULPredictor()
    with pytest.raises(ValueError):
        predictor.predict_from_features({})


def test_predict_from_history_matches_predict_from_features(trained_model):
    predictor = RULPredictor()
    df = load_train()
    history = df[df["engine_id"] == 1].sort_values("cycle").head(predictor.window)

    df_feat, feature_cols, _ = engineer_features(
        history, predictor.sensor_cols, scaler=predictor.scaler, window=predictor.window
    )
    features = df_feat.iloc[-1][feature_cols].to_dict()

    assert predictor.predict_from_history(history) == pytest.approx(
        predictor.predict_from_features(features)
    )


def test_missing_model_raises_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        RULPredictor(model_path=tmp_path / "does_not_exist.joblib")
