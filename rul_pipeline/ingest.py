# rul_pipeline/ingest.py
import numpy as np

def ingest_features(data_dict):
    """
    Convert input dictionary of features to a NumPy array.
    Expected keys: f1, f2, ..., f112
    Returns: numpy array shape (1, 112)
    """
    features = [data_dict[f"f{i}"] for i in range(1, 113)]
    return np.array([features])
