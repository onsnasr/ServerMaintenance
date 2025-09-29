import numpy as np
import pandas as pd
import joblib

# Step 1: Load processed test dataset
df_test = pd.read_csv("processed_dataset.csv")

# Show columns to debug
print("Columns in dataset:", df_test.columns.tolist())

# If "RUL" exists, drop it + engine/cycle identifiers
drop_cols = [col for col in ["RUL", "unit_number", "cycle", 0, 1] if col in df_test.columns]
X_test = df_test.drop(columns=drop_cols)

print(f"Test features shape: {X_test.shape}")
