import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load pre-trained model
model = joblib.load("rul_xgb_model.pkl")

# Optional: load or define scaler if needed
# If you trained the model with scaled features, replicate the same scaler
scaler = StandardScaler()

def pipeline(features):
    """
    features: list of 112 floats
    returns: predicted RUL
    """
    # Convert to numpy array and reshape for scaler/model
    X = np.array(features).reshape(1, -1)
    
    # Scale features
    X_scaled = scaler.fit_transform(X)  # For real project, you should load a pre-fitted scaler
    
    # Predict RUL
    pred = model.predict(X_scaled)[0]
    
    # Postprocess (clip to non-negative)
    pred = max(0, float(pred))
    
    return pred

# -------- Test the pipeline --------
if __name__ == "__main__":
    dummy_features = [i*0.1 for i in range(112)]
    rul = pipeline(dummy_features)
    print(f"Predicted RUL: {rul:.1f} cycles")
