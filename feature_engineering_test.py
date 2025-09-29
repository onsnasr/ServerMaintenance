import pandas as pd
import os
import joblib

# Paths
data_path = r"C:\MLOPS\Maintenance\archive\CMaps"
test_file = os.path.join(data_path, "test_FD001.txt")
rul_file = os.path.join(data_path, "RUL_FD001.txt")
scaler_file = os.path.join(data_path, "scaler_fd001.pkl")  # path to your saved scaler

# Load test data
df_test = pd.read_csv(test_file, sep=r"\s+", header=None)
print("Original test shape:", df_test.shape)
print(df_test.head())

# Load RUL
rul = pd.read_csv(rul_file, header=None)
rul.columns = ['RUL']

# Compute full RUL per cycle
df_test = df_test.groupby(0).apply(
    lambda x: x.assign(RUL=rul.loc[x.name-1, 'RUL'] + x.iloc[-1, 1] - x.iloc[:, 1])
).reset_index(drop=True)
print("Test with RUL shape:", df_test.shape)
print(df_test.head())

# Load scaler
scaler = joblib.load(scaler_file)
train_sensor_cols = list(scaler.feature_names_in_)

# Rename test sensor columns to match training
num_sensors = len(train_sensor_cols)
sensor_cols_test = df_test.columns[2:2+num_sensors]  # assuming first 2 cols are engine_id, cycle
rename_dict = dict(zip(sensor_cols_test, train_sensor_cols))
df_test.rename(columns=rename_dict, inplace=True)

# Scale test sensors
df_test[train_sensor_cols] = scaler.transform(df_test[train_sensor_cols])

# Advanced feature engineering
engine_groups = df_test.groupby(0)
window_size = 5

for col in train_sensor_cols:
    df_test[f'{col}_roll_mean'] = engine_groups[col].transform(lambda x: x.rolling(window_size, min_periods=1).mean())
    df_test[f'{col}_roll_std']  = engine_groups[col].transform(lambda x: x.rolling(window_size, min_periods=1).std())
    df_test[f'{col}_roll_min']  = engine_groups[col].transform(lambda x: x.rolling(window_size, min_periods=1).min())
    df_test[f'{col}_roll_max']  = engine_groups[col].transform(lambda x: x.rolling(window_size, min_periods=1).max())
    df_test[f'{col}_diff']      = engine_groups[col].transform(lambda x: x.diff().fillna(0))
    df_test[f'{col}_ema']       = engine_groups[col].transform(lambda x: x.ewm(span=5, adjust=False).mean())

# Add cycle ratio
df_test['cycle_ratio'] = df_test[1] / df_test.groupby(0)[1].transform('max')

# Optional: normalized RUL
df_test['RUL_norm'] = df_test['RUL'] / df_test.groupby(0)['RUL'].transform('max')

# Save final test set
df_test.to_csv(os.path.join(data_path, 'test_FD001_advanced.csv'), index=False)

print("Advanced test dataset shape:", df_test.shape)
print(df_test.head())
# Save processed dataset for later use
df_test.to_csv("processed_dataset.csv", index=False)
print("Processed dataset saved as processed_dataset.csv")

