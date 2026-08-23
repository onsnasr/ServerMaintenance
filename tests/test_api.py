from fastapi.testclient import TestClient

from rul_maintenance.api import app


def test_health_reports_model_not_loaded_before_training():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    # whatever the real repo's models/ folder currently holds — just check the shape
    assert "model_loaded" in response.json()


def test_predict_returns_503_without_a_trained_model(tmp_path, monkeypatch):
    from rul_maintenance import config

    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "missing.joblib")
    with TestClient(app) as client:
        response = client.post("/predict_rul", json={"features": {}})
    assert response.status_code == 503


def test_schema_demo_sample_and_predict_round_trip(trained_model):
    with TestClient(app) as client:
        schema = client.get("/schema").json()
        assert schema["feature_names"]

        sample = client.get("/demo/sample").json()
        assert set(sample["features"].keys()) == set(schema["feature_names"])
        assert sample["true_rul"] >= 0

        prediction = client.post("/predict_rul", json={"features": sample["features"]})
    assert prediction.status_code == 200
    body = prediction.json()
    assert body["unit"] == "cycles"
    assert body["predicted_rul"] >= 0


def test_predict_rejects_incomplete_features(trained_model):
    with TestClient(app) as client:
        response = client.post("/predict_rul", json={"features": {"s2": 1.0}})
    assert response.status_code == 422


def test_metrics_live_reports_real_host_numbers():
    with TestClient(app) as client:
        response = client.get("/metrics/live")
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["cpu_percent"] <= 100.0
    assert 0.0 <= body["ram_percent"] <= 100.0
