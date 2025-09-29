from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

# Load the trained model at startup
model = joblib.load("rul_xgb_model.pkl")

app = FastAPI(
    title="Server RUL Prediction API",
    version="1.0.0",
    description="Predict Remaining Useful Life of a server based on sensor data"
)

# Enable CORS so your frontend can fetch from this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # You can restrict to ["http://127.0.0.1:8000"] if you want
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define the expected input data format for all 112 features
class ServerMetrics(BaseModel):
    f1: float; f2: float; f3: float; f4: float; f5: float; f6: float; f7: float; f8: float; f9: float; f10: float
    f11: float; f12: float; f13: float; f14: float; f15: float; f16: float; f17: float; f18: float; f19: float; f20: float
    f21: float; f22: float; f23: float; f24: float; f25: float; f26: float; f27: float; f28: float; f29: float; f30: float
    f31: float; f32: float; f33: float; f34: float; f35: float; f36: float; f37: float; f38: float; f39: float; f40: float
    f41: float; f42: float; f43: float; f44: float; f45: float; f46: float; f47: float; f48: float; f49: float; f50: float
    f51: float; f52: float; f53: float; f54: float; f55: float; f56: float; f57: float; f58: float; f59: float; f60: float
    f61: float; f62: float; f63: float; f64: float; f65: float; f66: float; f67: float; f68: float; f69: float; f70: float
    f71: float; f72: float; f73: float; f74: float; f75: float; f76: float; f77: float; f78: float; f79: float; f80: float
    f81: float; f82: float; f83: float; f84: float; f85: float; f86: float; f87: float; f88: float; f89: float; f90: float
    f91: float; f92: float; f93: float; f94: float; f95: float; f96: float; f97: float; f98: float; f99: float; f100: float
    f101: float; f102: float; f103: float; f104: float; f105: float; f106: float; f107: float; f108: float; f109: float; f110: float
    f111: float; f112: float

@app.post("/predict_rul")
def predict_rul(data: ServerMetrics):
    # Convert input to a numpy array (model expects 2D array)
    input_data = np.array([[getattr(data, f'f{i}') for i in range(1, 113)]])
    
    # Make prediction
    try:
        prediction = model.predict(input_data)
    except Exception as e:
        return {"error": f"Error during prediction: {e}"}

    return {
        "predicted_RUL": float(prediction[0]),
        "unit": "cycles (or days depending on dataset)"
    }

# Run with:
# uvicorn rul_api:app --reload --host 0.0.0.0 --port 5000
