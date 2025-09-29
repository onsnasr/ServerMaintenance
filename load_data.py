import pandas as pd
import os

# Path to dataset folder
data_path = r"C:\MLOPS\Maintenance\archive\CMaps"
train_file = os.path.join(data_path, "train_FD001.txt")

# Load raw data, drop empty columns automatically
df = pd.read_csv(train_file, sep=r"\s+", header=None)
df = df.dropna(axis=1, how='all')  # drop any columns that are completely empty

# Name columns
num_sensors = df.shape[1] - 2 - 3  # total columns minus engine_id, cycle, setting1-3
col_names = ['engine_id', 'cycle', 'setting1', 'setting2', 'setting3'] + \
            [f's{i+1}' for i in range(num_sensors)]
df.columns = col_names

# Compute RUL (Remaining Useful Life) for each engine
max_cycle = df.groupby('engine_id')['cycle'].max().reset_index()
max_cycle.columns = ['engine_id', 'max_cycle']
df = df.merge(max_cycle, on='engine_id')
df['RUL'] = df['max_cycle'] - df['cycle']
df.drop(columns=['max_cycle'], inplace=True)

# Save cleaned CSV
df.to_csv(os.path.join(data_path, 'train_FD001_clean.csv'), index=False)

# Quick look
print(df.head())
print("Cleaned dataset shape:", df.shape)
