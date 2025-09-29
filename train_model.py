# train_model.py
import numpy as np
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ------------------------------
# 1. Load saved training arrays
# ------------------------------
X = np.load("train_features.npy")
y = np.load("train_target.npy")

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# ensure numeric dtype
X = X.astype(float)
y = y.astype(float)

# ------------------------------
# 2. Train / Validation split
# ------------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------
# 3. Define the model
# ------------------------------
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

# ------------------------------
# 4. Train the model
# ------------------------------
print("Training model...")
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

# ------------------------------
# 5. Evaluate on validation set
# ------------------------------
y_pred = model.predict(X_val)
mse = mean_squared_error(y_val, y_pred)         # mean squared error
rmse = float(np.sqrt(mse))                      # root MSE
mae = mean_absolute_error(y_val, y_pred)
r2 = r2_score(y_val, y_pred)

print(f"Validation RMSE: {rmse:.4f}")
print(f"Validation MAE : {mae:.4f}")
print(f"Validation R²  : {r2:.4f}")

# ------------------------------
# 6. Save model
# ------------------------------
joblib.dump(model, "rul_xgb_model.pkl")
print("✅ Model saved as 'rul_xgb_model.pkl'")
