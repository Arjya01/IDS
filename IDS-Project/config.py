# Configuration file for the IDS project

import os
from datetime import datetime

# -------------------------------------------------------------------
# Base paths
# -------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Root data directory (for both raw + processed data)
DATA_DIR = os.path.join(BASE_DIR, "data")

# Raw data directory – NOTE: folder name has a space: "MachineLearning CVE"
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
BASE_DATA_DIR = os.path.join(RAW_DATA_DIR, "MachineLearning CVE")

# Results directories
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")

# Create dirs if they don't exist
for d in [DATA_DIR, RAW_DATA_DIR, RESULTS_DIR, MODELS_DIR, PLOTS_DIR, METRICS_DIR]:
    os.makedirs(d, exist_ok=True)

# -------------------------------------------------------------------
# Dataset configuration  (filenames must match EXACTLY)
# -------------------------------------------------------------------
CSV_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]

DATASET_PATHS = {
    name.lower().split(".")[0]: os.path.join(BASE_DATA_DIR, name)
    for name in CSV_FILES
}

# -------------------------------------------------------------------
# Preprocessing configuration
# -------------------------------------------------------------------
PREPROCESSING = {
    "missing_threshold": 0.5,
    "correlation_threshold": 0.95,
    "feature_selection_method": "mutual_info",  # 'mutual_info', 'random_forest', 'both'
    "n_features": 50,
    "test_size": 0.2,
    "random_state": 42,
}

# -------------------------------------------------------------------
# Model configuration
# -------------------------------------------------------------------
MODELS = {
    "logistic_regression": {
        "C": 1.0,
        "max_iter": 1000,
        "random_state": 42,
    },
    "decision_tree": {
        "max_depth": 10,
        "min_samples_split": 20,
        "random_state": 42,
    },
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 15,
        "random_state": 42,
        "n_jobs": -1,
    },
    "xgboost": {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": 42,
        "n_jobs": -1,
    },
    "lightgbm": {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": 42,
        "n_jobs": -1,
    },
    "naive_bayes": {},
}

# -------------------------------------------------------------------
# Evaluation configuration
# -------------------------------------------------------------------
EVALUATION = {
    "metrics": ["accuracy", "precision", "recall", "f1", "roc_auc"],
    "cv_folds": 5,
    "scoring": "f1_weighted",
}

# -------------------------------------------------------------------
# Logging configuration
# -------------------------------------------------------------------
LOGGING = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
}

def get_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")
