#!/usr/bin/env python3

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Optional
import numpy as np
import glob
import logging

from models.model_trainer import ModelTrainer

# -------------------------------------------------
# Logging
# -------------------------------------------------
logger = logging.getLogger("ids_api")
logger.setLevel(logging.INFO)

# -------------------------------------------------
# Load latest saved model + preprocessor
# -------------------------------------------------
MODEL_PATH_PATTERN = "results/models/decision_tree_*.pkl"


def load_latest_model(path_pattern: str):
    paths = sorted(glob.glob(path_pattern))
    if not paths:
        raise FileNotFoundError(f"No model files found for pattern: {path_pattern}")
    latest = paths[-1]
    logger.info(f"Loading model from: {latest}")
    trainer = ModelTrainer()
    saved = trainer.load_model(latest)
    return saved


saved_model = load_latest_model(MODEL_PATH_PATTERN)
model = saved_model["model"]
preprocessor = saved_model.get("preprocessor")
selected_features: List[str] = saved_model.get("selected_features", [])
label_encoder = saved_model.get("label_encoder")

logger.info(f"Loaded model with {len(selected_features)} features.")

if preprocessor is None or not selected_features:
    raise RuntimeError("Preprocessor or selected_features missing from saved model.")

# -------------------------------------------------
# FastAPI app + request schema
# -------------------------------------------------
app = FastAPI(
    title="IDS API",
    description="Lightweight ML-based IDS using CIC-IDS2017",
    version="1.0.0",
)


class FlowFeatures(BaseModel):
    # Body format: { "features": { "<feature_name>": <float>, ... } }
    features: Dict[str, float]


# -------------------------------------------------
# Helper to build feature vector
# -------------------------------------------------
def build_feature_vector(feature_dict: Dict[str, float]) -> Dict[str, object]:
    """
    Check for missing / extra features and build the feature vector
    in the exact order expected by the model.
    """
    missing = [f for f in selected_features if f not in feature_dict]
    extra = [k for k in feature_dict.keys() if k not in selected_features]

    if missing:
        return {
            "error": "Missing required features",
            "missing_features": missing,
            "expected_features": selected_features,
        }

    # Build vector in correct order
    try:
        vector = [float(feature_dict[f]) for f in selected_features]
    except Exception as e:
        return {
            "error": f"Failed to convert features to float: {e}",
            "expected_features": selected_features,
        }

    return {"vector": np.array([vector], dtype=float), "extra_features": extra}


# -------------------------------------------------
# Prediction endpoint
# -------------------------------------------------
@app.post("/predict")
def predict(payload: FlowFeatures):
    try:
        feature_dict = payload.features

        # 1. Validate + build feature vector
        vec_result = build_feature_vector(feature_dict)
        if "error" in vec_result:
            # return 200 with explicit error info (what you saw earlier)
            return vec_result

        data = vec_result["vector"]

        # 2. Scale using stored preprocessor (only if scaler is fitted)
        if (
            hasattr(preprocessor, "scaler")
            and hasattr(preprocessor.scaler, "mean_")  # StandardScaler fitted check
        ):
            data_scaled = preprocessor.scaler.transform(data)
        else:
            logger.warning(
                "Scaler is not fitted or missing; using raw feature values for prediction."
            )
            data_scaled = data

        # 3. Predict
        pred_idx = int(model.predict(data_scaled)[0])

        if label_encoder is not None:
            label = label_encoder.inverse_transform([pred_idx])[0]
        else:
            # fallback: directly use index if label encoder not present
            label = pred_idx

        proba = None
        if hasattr(model, "predict_proba"):
            proba_vec = model.predict_proba(data_scaled)[0]
            proba = {
                (
                    label_encoder.inverse_transform([i])[0]
                    if label_encoder is not None
                    else i
                ): float(p)
                for i, p in enumerate(proba_vec)
            }

        return {
            "predicted_label": label,
            "probabilities": proba,
            "extra_features_ignored": vec_result["extra_features"],
        }

    except Exception as e:
        logger.exception("Error during prediction")
        # This will show up in Swagger as JSON instead of plain 'Internal Server Error'
        raise HTTPException(
            status_code=500,
            detail=f"Internal error during prediction: {e}",
        )
