import pandas as pd
import numpy as np
import os

# ================== PATHS ==================
FEATURE_DIR = "data/features"
LABEL_PATH = "data/raw_videos/Labels/AllLabels.csv"
OUTPUT_DIR = "data/dataset"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================== LOAD LABELS ==================
labels = pd.read_csv(LABEL_PATH)

X = []
y = []

missing_features = 0

for _, row in labels.iterrows():
    clip_id = row["ClipID"].replace(".avi", "")
    feature_path = os.path.join(FEATURE_DIR, clip_id + ".npy")

    if os.path.exists(feature_path):
        X.append(np.load(feature_path))
        y.append(int(row["Engagement"]))
    else:
        missing_features += 1

X = np.array(X)
y = np.array(y)

# ================== SAVE DATASET ==================
np.save(os.path.join(OUTPUT_DIR, "X.npy"), X)
np.save(os.path.join(OUTPUT_DIR, "y.npy"), y)

# ================== SUMMARY ==================
print("Dataset built successfully")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Missing feature files:", missing_features)
