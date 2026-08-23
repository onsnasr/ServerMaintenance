import pytest

from rul_maintenance import api, config, train


@pytest.fixture
def trained_model(tmp_path, monkeypatch):
    """Trains a real model into a throwaway directory so tests never depend on
    (or pollute) whatever is in the real `models/` folder."""
    models_dir = tmp_path / "models"
    docs_dir = tmp_path / "docs"
    monkeypatch.setattr(config, "MODELS_DIR", models_dir)
    monkeypatch.setattr(config, "MODEL_PATH", models_dir / "rul_model.joblib")
    monkeypatch.setattr(config, "METRICS_PATH", models_dir / "metrics.json")
    monkeypatch.setattr(config, "DOCS_DIR", docs_dir)
    monkeypatch.setattr(config, "MODEL_CARD_PATH", docs_dir / "model_card.md")

    api._demo_pool.cache_clear()
    _, metrics = train.train()
    yield metrics
    api._demo_pool.cache_clear()
