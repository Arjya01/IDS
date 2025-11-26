# Lightweight ML-based Intrusion Detection using CIC-IDS2017

A comprehensive machine learning project for network intrusion detection using the CIC-IDS2017 dataset.

## 📋 Project Overview

This project implements a lightweight machine learning pipeline for detecting network intrusions using various classification algorithms. The system is designed to be efficient, scalable, and provide comprehensive evaluation metrics.

## 🚀 Features

- **Data Preprocessing**: Handles missing values, feature selection, and data normalization
- **Multiple ML Models**: Implements Logistic Regression, Random Forest, XGBoost, LightGBM, and more
- **Class Imbalance Handling**: SMOTE, undersampling, and other techniques
- **Comprehensive Evaluation**: Multiple metrics and visualization tools
- **Feature Importance Analysis**: Identifies most important features for intrusion detection
- **Model Persistence**: Save and load trained models for deployment

## 📊 Dataset

The project uses the CIC-IDS2017 dataset, which contains:
- Benign and common attack network traffic
- Various attack types: DDoS, Brute Force, Infiltration, etc.
- 80+ network traffic features

## 🛠 Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd IDS-Project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the CIC-IDS2017 dataset and update the paths in `config.py`

## 🎯 Usage

### Run Complete Pipeline
```bash
python main.py --sample 0.1 --balance smote
```

### Command Line Arguments
- `--sample`: Fraction of data to sample (default: 0.1)
- `--no-sample`: Use full dataset
- `--balance`: Imbalance handling method [smote, undersample, oversample, none]

### Manual Execution
```python
from main import IDSProject

project = IDSProject()
results = project.run_complete_pipeline(use_sample=True, sample_frac=0.1)
```

## 📁 Project Structure

```
IDS-Project/
├── data/           # Data loading and preprocessing
├── models/         # Model training and evaluation
├── utils/          # Utility functions and visualization
├── results/        # Saved models, plots, and metrics
├── config.py       # Configuration settings
├── main.py         # Main execution script
└── requirements.txt
```

## 🤖 Implemented Models

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Naive Bayes
5. XGBoost
6. LightGBM

## 📈 Evaluation Metrics

- Accuracy, Precision, Recall, F1-Score
- ROC AUC curves
- Confusion matrices
- Feature importance plots
- Model comparison charts

## 🎨 Visualization

The project generates various plots:
- Label distribution
- Feature correlations
- Confusion matrices
- ROC curves
- Feature importance
- Model comparisons

## 💾 Results

All results are saved in the `results/` directory:
- Trained models in `results/models/`
- Visualization plots in `results/plots/`
- Evaluation metrics in `results/metrics/`

## 🔧 Configuration

Modify `config.py` to adjust:
- Dataset paths
- Preprocessing parameters
- Model hyperparameters
- Evaluation settings

## 📄 License

This project is for educational purposes. Please ensure proper attribution when using the CIC-IDS2017 dataset.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for improvements.