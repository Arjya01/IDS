#!/usr/bin/env python3
"""
Main script for Lightweight ML-based Intrusion Detection System
Using CIC-IDS2017 Dataset
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import logging
from datetime import datetime

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.data_loader import DataLoader
from data.preprocessor import DataPreprocessor
from models.model_trainer import ModelTrainer
from models.model_evaluator import ModelEvaluator
from utils.visualization import DataVisualizer
from config import get_timestamp

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'ids_project_{get_timestamp()}.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

class IDSProject:
    def __init__(self):
        self.data_loader = DataLoader()
        self.preprocessor = DataPreprocessor()
        self.model_trainer = ModelTrainer()
        self.model_evaluator = ModelEvaluator()
        self.visualizer = DataVisualizer()
        
        self.processed_data = None
        self.training_results = None
        self.evaluation_results = None
        
    def run_complete_pipeline(self, use_sample=True, sample_frac=0.1, balance_method='undersample'):
        """
        Run the complete ML pipeline from data loading to model evaluation.
        Default imbalance method is 'undersample' to avoid SMOTE issues on small classes.
        """
        logger.info("Starting Complete IDS Project Pipeline")
        
        try:
            # Step 1: Data Loading
            logger.info("Step 1: Loading Data...")
            raw_data = self.data_loader.load_full_dataset(
                use_sample=use_sample, 
                sample_frac=sample_frac
            )
            
            # Display dataset information
            dataset_info = self.data_loader.get_dataset_info()
            logger.info(f"Dataset Info: {dataset_info}")
            
            # Step 2: Data Visualization
            logger.info("Step 2: Data Visualization...")
            self.visualizer.plot_label_distribution(raw_data)
            self.visualizer.plot_feature_correlations(
                raw_data, 
                target_col='Label' if 'Label' in raw_data.columns else None
            )
            
            # Step 3: Data Preprocessing
            logger.info("Step 3: Data Preprocessing...")
            self.processed_data = self.preprocessor.preprocess_pipeline(raw_data)
            
            # Step 4: Model Training
            logger.info("Step 4: Model Training...")
            self.training_results, test_data = self.model_trainer.train_all_models(
                self.processed_data, 
                balance_method=balance_method
            )
            
            X_test, y_test = test_data
            
            # Step 5: Model Evaluation
            logger.info("Step 5: Model Evaluation...")
            self.evaluation_results = {}
            
            for model_name, result in self.training_results.items():
                eval_result = self.model_evaluator.comprehensive_evaluation(
                    result['model'], 
                    X_test, 
                    y_test, 
                    model_name, 
                    self.preprocessor.label_encoder
                )
                self.evaluation_results[model_name] = eval_result
                
                # Generate plots for each model
                self.model_evaluator.plot_confusion_matrix(
                    eval_result['confusion_matrix'],
                    self.preprocessor.label_encoder.classes_,
                    model_name
                )
                
                if eval_result['probabilities'] is not None:
                    self.model_evaluator.plot_roc_curves(
                        y_test, 
                        eval_result['probabilities'],
                        self.preprocessor.label_encoder.classes_, 
                        model_name
                    )
            
            # Step 6: Model Comparison
            logger.info("Step 6: Model Comparison...")
            comparison_df = self.model_evaluator.compare_models(self.evaluation_results)
            
            # Step 7: Feature Importance Analysis
            logger.info("Step 7: Feature Importance Analysis...")
            best_model_name = comparison_df.iloc[0]['Model']
            best_model = self.training_results[best_model_name]['model']
            
            if hasattr(best_model, 'feature_importances_'):
                feature_importance_df = self.model_evaluator.plot_feature_importance(
                    best_model, 
                    self.preprocessor.selected_features, 
                    best_model_name
                )
                
                # Display top features
                print("\nTop 10 Most Important Features:")
                print(feature_importance_df.head(10))
            
            # Step 8: Save Best Model
            logger.info("Step 8: Saving Best Model...")
            if self.model_trainer.best_model:
                model_path = self.model_trainer.save_model(
                    self.model_trainer.best_model, 
                    self.model_trainer.best_model_name, 
                    self.preprocessor
                )
                logger.info(f"Best model saved to: {model_path}")
            
            # Step 9: Generate Comprehensive Report
            logger.info("Step 9: Generating Comprehensive Report...")
            report = self.model_evaluator.generate_comprehensive_report(
                self.evaluation_results, 
                feature_importance_df if 'feature_importance_df' in locals() else None
            )
            
            logger.info("✅ IDS Project Pipeline Completed Successfully!")
            
            return {
                'processed_data': self.processed_data,
                'training_results': self.training_results,
                'evaluation_results': self.evaluation_results,
                'comparison_df': comparison_df,
                'best_model': self.model_trainer.best_model,
                'best_model_name': self.model_trainer.best_model_name,
                'report': report
            }
            
        except Exception as e:
            logger.error(f"❌ Error in pipeline: {str(e)}")
            raise
    
    def predict_new_data(self, model_path, new_data):
        """
        Make predictions on new data using a saved model
        """
        logger.info("Loading model for prediction...")
        
        loaded_data = self.model_trainer.load_model(model_path)
        if loaded_data is None:
            return None
        
        model = loaded_data['model']
        preprocessor = loaded_data.get('preprocessor')
        selected_features = loaded_data.get('selected_features', [])
        
        if preprocessor is None:
            logger.error("Preprocessor not found in saved model")
            return None
        
        # Preprocess new data
        new_data_processed = new_data[selected_features] if selected_features else new_data
        
        # Scale features
        new_data_scaled = preprocessor.scaler.transform(new_data_processed)
        
        # Make predictions
        predictions = model.predict(new_data_scaled)
        probabilities = model.predict_proba(new_data_scaled) if hasattr(model, "predict_proba") else None
        
        # Decode labels
        predicted_labels = preprocessor.label_encoder.inverse_transform(predictions)
        
        results = {
            'predictions': predictions,
            'predicted_labels': predicted_labels,
            'probabilities': probabilities
        }
        
        return results

def main():
    parser = argparse.ArgumentParser(description='Lightweight ML-based Intrusion Detection System')
    parser.add_argument('--sample', type=float, default=0.1, 
                       help='Fraction of data to sample (for large datasets)')
    parser.add_argument('--no-sample', action='store_true', 
                       help='Use full dataset (not recommended for large datasets)')
    parser.add_argument(
        '--balance',
        choices=['smote', 'undersample', 'oversample', 'none'], 
        default='undersample',
        help="Method for handling class imbalance (default: 'undersample')"
    )
    
    args = parser.parse_args()
    
    use_sample = not args.no_sample
    sample_frac = args.sample
    balance_method = args.balance if args.balance != 'none' else None
    
    print("🚀 Lightweight ML-based Intrusion Detection System")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  - Sampling: {'Enabled' if use_sample else 'Disabled'}")
    if use_sample:
        print(f"  - Sample Fraction: {sample_frac}")
    print(f"  - Balance Method: {balance_method}")
    print("=" * 60)
    
    # Initialize and run the project
    project = IDSProject()
    
    try:
        results = project.run_complete_pipeline(
            use_sample=use_sample,
            sample_frac=sample_frac,
            balance_method=balance_method
        )
        
        # Display final results
        print("\n🎉 PROJECT COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("FINAL RESULTS SUMMARY:")
        print(f"Best Model: {results['best_model_name']}")
        print(f"Best F1-Score: {results['comparison_df'].iloc[0]['F1-Score']:.4f}")
        print(f"Best Accuracy: {results['comparison_df'].iloc[0]['Accuracy']:.4f}")
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ Project failed with error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
