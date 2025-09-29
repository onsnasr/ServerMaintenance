import pandas as pd
import numpy as np

# Load the processed dataset
df = pd.read_csv("processed_dataset.csv")

# Separate features and target
X = df.drop(columns=["RUL"])
y = df["RUL"]

# Save features and target
np.save("train_features.npy", X.values)
np.save("train_target.npy", y.values)

print("Training features shape:", X.shape)
print("Training target shape:", y.shape)
