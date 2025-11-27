#!/usr/bin/env python3

import os
from data.data_loader import DataLoader
from data.preprocessor import DataPreprocessor
from models.model_trainer import ModelTrainer

def main():
    # 1. Load & preprocess (you can change sample_frac / balance_method)
    loader = DataLoader()
    raw_data = loader.load_full_dataset(use_sample=True, sample_frac=0.2)

    preprocessor = DataPreprocessor()
    processed_data = preprocessor.preprocess_pipeline(raw_data)

    trainer = ModelTrainer()
    X_train, X_test, y_train, y_test, _, _ = trainer.prepare_data(
        processed_data, target_col="Label", balance_method="undersample"
    )

    # 2. Define search spaces
    param_spaces = {
        "decision_tree": {
            "max_depth": [5, 10, 15, 20, None],
            "min_samples_split": [2, 10, 20, 50],
            "min_samples_leaf": [1, 2, 5]
        },
        "random_forest": {
            "n_estimators": [50, 100, 200],
            "max_depth": [10, 20, None],
            "min_samples_split": [2, 10],
        },
        "lightgbm": {
            "n_estimators": [50, 100, 200],
            "max_depth": [-1, 5, 10],
            "learning_rate": [0.05, 0.1, 0.2]
        }
    }

    # 3. Initialize base models
    trainer.initialize_models()

    best_models = {}
    for name in ["decision_tree", "random_forest", "lightgbm"]:
        print(f"\n=== Hyperparameter tuning: {name} ===")
        model = trainer.models[name]
        best_model, best_params = trainer.hyperparameter_tuning(
            model, name, X_train, y_train, param_spaces[name], n_iter=10
        )
        best_models[name] = (best_model, best_params)
        print(f"Best params for {name}: {best_params}")

    print("\nTUNING COMPLETE.")
    for name, (m, p) in best_models.items():
        print(name, "->", p)

if __name__ == "__main__":
    main()
