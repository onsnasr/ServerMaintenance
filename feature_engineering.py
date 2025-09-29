import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
import joblib

# Paths
data_path = r"C:\MLOPS\Maintenance\archive\CMaps"
train_file = os.path.join(data_path, "train_FD001_clean.csv")

# Load cleaned CSV
df = pd.read_csv(train_file)

# Drop near-constant sensors (variance < threshold)
sensor_cols = [col for col in df.columns if col.startswith('s')]
variance_threshold = 1e-5
drop_cols = [col for col in sensor_cols if df[col].var() < variance_threshold]
df.drop(columns=drop_cols, inplace=True)
sensor_cols = [col for col in sensor_cols if col not in drop_cols]

# Scale sensor readings
scaler = StandardScaler()
df[sensor_cols] = scaler.fit_transform(df[sensor_cols])

# Advanced feature engineering per engine
engine_groups = df.groupby('engine_id')

# Rolling statistics
window_size = 5
for col in sensor_cols:
    df[f'{col}_roll_mean'] = engine_groups[col].transform(lambda x: x.rolling(window_size, min_periods=1).mean())
    df[f'{col}_roll_std']  = engine_groups[col].transform(lambda x: x.rolling(window_size, min_periods=1).std())
    df[f'{col}_roll_min']  = engine_groups[col].transform(lambda x: x.rolling(window_size, min_periods=1).min())
    df[f'{col}_roll_max']  = engine_groups[col].transform(lambda x: x.rolling(window_size, min_periods=1).max())
    df[f'{col}_diff']      = engine_groups[col].transform(lambda x: x.diff().fillna(0))
    df[f'{col}_ema']       = engine_groups[col].transform(lambda x: x.ewm(span=5, adjust=False).mean())

# Add cycle ratio feature
df['cycle_ratio'] = df['cycle'] / (df.groupby('engine_id')['cycle'].transform('max'))

# Optional: normalized RUL
df['RUL_norm'] = df['RUL'] / df.groupby('engine_id')['RUL'].transform('max')

# Save advanced features
df.to_csv(os.path.join(data_path, 'train_FD001_advanced.csv'), index=False)

# Save scaler in the same folder as your CSVs
joblib.dump(scaler, os.path.join(data_path, "scaler_fd001.pkl"))

print("Advanced features dataset shape:", df.shape)
print(df.head())
