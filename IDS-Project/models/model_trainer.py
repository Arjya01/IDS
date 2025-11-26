import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import logging
from config import MODELS, PREPROCESSING, MODELS_DIR
from data.preprocessor import DataPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.preprocessor = DataPreprocessor()
        self.results = {}
        
    def initialize_models(self):
        """
        Initialize all models with their configurations
        """
        logger.info("Initializing models...")
        
        self.models = {
            'logistic_regression': LogisticRegression(**MODELS['logistic_regression']),
            'decision_tree': DecisionTreeClassifier(**MODELS['decision_tree']),
            'random_forest': RandomForestClassifier(**MODELS['random_forest']),
            'naive_bayes': GaussianNB(**MODELS['naive_bayes']),
            'xgboost': XGBClassifier(**MODELS['xgboost']),
            'lightgbm': LGBMClassifier(**MODELS['lightgbm'])
        }
        
        logger.info(f"Initialized {len(self.models)} models")
        return self.models
    
    def prepare_data(self, df, target_col='Label', balance_method='smote'):
        """
        Prepare data for training
        """
        logger.info("Preparing data for training...")
        
        # Separate features and target
        if 'day' in df.columns:
            X = df.drop(columns=[target_col, 'day'])
        else:
            X = df.drop(columns=[target_col])
        
        y = df[target_col]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=PREPROCESSING['test_size'], 
            random_state=PREPROCESSING['random_state'],
            stratify=y
        )
        
        # Handle class imbalance
        if balance_method:
            X_train_bal, y_train_bal = self.preprocessor.handle_class_imbalance(
                X_train, y_train, method=balance_method
            )
        else:
            X_train_bal, y_train_bal = X_train, y_train
        
        # Scale features
        X_train_scaled = self.preprocessor.scaler.fit_transform(X_train_bal)
        X_test_scaled = self.preprocessor.scaler.transform(X_test)
        
        logger.info(f"Training data shape: {X_train_scaled.shape}")
        logger.info(f"Test data shape: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled, y_train_bal, y_test, X_train, X_test
    
    def train_single_model(self, model, model_name, X_train, y_train, X_test, y_test):
        """
        Train a single model and return results
        """
        logger.info(f"Training {model_name}...")
        
        try:
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            # -------- Dynamic Cross-validation score --------
            min_class_samples = y_train.value_counts().min()
            cv_splits = min(3, int(min_class_samples))  # up to 3 folds, but not more than min class count

            if cv_splits > 1:
                cv_scores = cross_val_score(model, X_train, y_train,
                                            cv=cv_splits,
                                            scoring='f1_weighted')
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()
                logger.info(f"{model_name}: using {cv_splits}-fold CV")
            else:
                cv_mean, cv_std = None, None
                logger.warning(f"Skipping CV for {model_name}: "
                               f"not enough samples per class (min={min_class_samples})")
            # ------------------------------------------------
            
            results = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'cv_mean': cv_mean,
                'cv_std': cv_std,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            if cv_mean is not None:
                logger.info(f"{model_name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}, "
                            f"CV F1: {cv_mean:.4f} ± {cv_std:.4f}")
            else:
                logger.info(f"{model_name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}, CV skipped")
            
            return results
            
        except Exception as e:
            logger.error(f"Error training {model_name}: {str(e)}")
            return None
    
    def train_all_models(self, df, target_col='Label', balance_method='smote'):
        """
        Train all models and compare their performance
        """
        logger.info("Training all models...")
        
        # Prepare data
        X_train, X_test, y_train, y_test, X_train_raw, X_test_raw = self.prepare_data(
            df, target_col, balance_method
        )
        
        # Initialize models
        self.initialize_models()
        
        # Train each model
        self.results = {}
        for model_name, model in self.models.items():
            result = self.train_single_model(model, model_name, X_train, y_train, X_test, y_test)
            if result is not None:
                self.results[model_name] = result
        
        # Find best model
        if self.results:
            self.best_model_name = max(
                self.results.keys(),
                key=lambda x: self.results[x]['f1_score']
            )
            self.best_model = self.results[self.best_model_name]['model']
            self.best_score = self.results[self.best_model_name]['f1_score']
            
            logger.info(f"Best model: {self.best_model_name} with F1-score: {self.best_score:.4f}")
        
        return self.results, (X_test, y_test)
    
    def hyperparameter_tuning(self, model, model_name, X_train, y_train, param_distributions, n_iter=20):
        """
        Perform hyperparameter tuning using RandomizedSearchCV
        """
        logger.info(f"Performing hyperparameter tuning for {model_name}...")
        
        search = RandomizedSearchCV(
            model, param_distributions, 
            n_iter=n_iter, 
            cv=3, 
            scoring='f1_weighted', 
            random_state=42, 
            n_jobs=-1
        )
        
        search.fit(X_train, y_train)
        
        logger.info(f"Best parameters for {model_name}: {search.best_params_}")
        logger.info(f"Best cross-validation score: {search.best_score_:.4f}")
        
        return search.best_estimator_, search.best_params_
    
    def save_model(self, model, model_name, preprocessor=None):
        """
        Save trained model to file
        """
        filename = f"{model_name}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.pkl"
        filepath = os.path.join(MODELS_DIR, filename)
        
        # Save model and preprocessor together
        save_dict = {
            'model': model,
            'model_name': model_name,
            'timestamp': pd.Timestamp.now()
        }
        
        if preprocessor:
            save_dict['preprocessor'] = preprocessor
            save_dict['selected_features'] = preprocessor.selected_features
            save_dict['label_encoder'] = preprocessor.label_encoder
        
        joblib.dump(save_dict, filepath)
        logger.info(f"Model saved to {filepath}")
        
        return filepath
    
    def load_model(self, filepath):
        """
        Load trained model from file
        """
        if not os.path.exists(filepath):
            logger.error(f"Model file not found: {filepath}")
            return None
        
        loaded_data = joblib.load(filepath)
        logger.info(f"Model loaded from {filepath}")
        
        return loaded_data

# Example usage
if __name__ == "__main__":
    from data.data_loader import DataLoader
    from data.preprocessor import DataPreprocessor
    
    # Load and preprocess data
    loader = DataLoader()
    data = loader.load_full_dataset(use_sample=True, sample_frac=0.1)
    
    preprocessor = DataPreprocessor()
    processed_data = preprocessor.preprocess_pipeline(data)
    
    # Train models
    trainer = ModelTrainer()
    results, test_data = trainer.train_all_models(processed_data)
    
    # Save best model
    if trainer.best_model:
        trainer.save_model(trainer.best_model, trainer.best_model_name, preprocessor)
