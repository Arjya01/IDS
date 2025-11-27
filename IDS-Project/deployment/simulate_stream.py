#!/usr/bin/env python3

import time
import pandas as pd
from models.model_trainer import ModelTrainer

MODEL_PATH = "results/models/decision_tree_*.pkl"  # replace with actual filename
N_SAMPLES = 50          # number of events to simulate
DELAY_SEC = 0.5         # delay between events

def load_latest_model(path_pattern):
    import glob, os
    paths = sorted(glob.glob(path_pattern))
    if not paths:
        raise FileNotFoundError("No model files matched pattern.")
    return paths[-1]

def main():
    # 1. Load model + preprocessor from .pkl
    trainer = ModelTrainer()
    model_file = load_latest_model(MODEL_PATH)
    saved = trainer.load_model(model_file)
    model = saved["model"]
    preprocessor = saved["preprocessor"]
    selected_features = saved["selected_features"]

    # 2. Load some processed data
    df = pd.read_csv("data/processed_data.csv")  # or from preprocessor.save step
    if selected_features:
        df = df[selected_features + ["Label"]]

    print(f"Simulating {N_SAMPLES} flows...\n")

    for i, row in df.sample(N_SAMPLES).iterrows():
        X = row[selected_features].to_frame().T if selected_features else row.drop("Label").to_frame().T
        X_scaled = preprocessor.scaler.transform(X)

        pred = model.predict(X_scaled)[0]
        label = preprocessor.label_encoder.inverse_transform([pred])[0]

        print(f"[{i}] Predicted: {label}")
        time.sleep(DELAY_SEC)

if __name__ == "__main__":
    main()
