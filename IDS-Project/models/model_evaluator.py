import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    precision_recall_curve, roc_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize
import joblib
import os
import logging
from config import PLOTS_DIR, METRICS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    def __init__(self):
        self.results = {}
        self.plots_dir = PLOTS_DIR
        self.metrics_dir = METRICS_DIR
        
        # Set plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
    def comprehensive_evaluation(self, model, X_test, y_test, model_name, label_encoder=None):
        """
        Perform comprehensive evaluation of a model
        """
        logger.info(f"Evaluating {model_name}...")
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        
        # Basic metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)

        # ------------------------------------------------------------------
        # ROC AUC & Average Precision (robust to single-class / mismatch)
        # ------------------------------------------------------------------
        unique_classes = np.unique(y_test)
        n_unique = len(unique_classes)

        roc_auc = None
        avg_precision = None

        if y_pred_proba is None:
            logger.warning("No probability scores available; skipping ROC AUC / Avg Precision.")
        elif n_unique < 2:
            logger.warning("Only one class present in y_true; ROC AUC / Avg Precision are undefined.")
        else:
            try:
                # Multi-class case
                if n_unique > 2:
                    # Only compute if y_score columns match number of classes in y_true
                    if y_pred_proba.shape[1] == n_unique:
                        roc_auc = roc_auc_score(
                            y_test, y_pred_proba,
                            multi_class='ovr',
                            average='weighted'
                        )
                        avg_precision = average_precision_score(
                            y_test, y_pred_proba,
                            average='weighted'
                        )
                    else:
                        logger.warning(
                            "Skipping ROC AUC / Avg Precision for %s: "
                            "number of classes in y_true (%d) "
                            "!= number of columns in y_score (%d)",
                            model_name, n_unique, y_pred_proba.shape[1]
                        )
                # Binary case
                else:
                    # y_pred_proba shape: (n_samples, 2)
                    if y_pred_proba.shape[1] >= 2:
                        roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])
                        avg_precision = average_precision_score(y_test, y_pred_proba[:, 1])
                    else:
                        logger.warning(
                            "Skipping ROC AUC / Avg Precision for %s: "
                            "probability array does not have 2 columns.", model_name
                        )
            except Exception as e:
                logger.warning(f"Could not calculate ROC AUC / Avg Precision for {model_name}: {str(e)}")
                roc_auc = None
                avg_precision = None
        
        # Store results
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'avg_precision': avg_precision,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'classification_report': classification_report(
                y_test, y_pred, output_dict=True, zero_division=0
            )
        }
        
        # Print results
        self._print_evaluation_results(results, model_name)
        
        return results
    
    def _print_evaluation_results(self, results, model_name):
        """
        Print evaluation results in a formatted way
        """
        print(f"\n{'='*60}")
        print(f"EVALUATION RESULTS - {model_name.upper()}")
        print(f"{'='*60}")
        print(f"Accuracy:          {results['accuracy']:.4f}")
        print(f"Precision:         {results['precision']:.4f}")
        print(f"Recall:            {results['recall']:.4f}")
        print(f"F1-Score:          {results['f1_score']:.4f}")
        
        if results['roc_auc'] is not None:
            print(f"ROC AUC:           {results['roc_auc']:.4f}")
        else:
            print("ROC AUC:           (skipped)")
        if results['avg_precision'] is not None:
            print(f"Average Precision: {results['avg_precision']:.4f}")
        else:
            print("Average Precision: (skipped)")
        
        print(f"\nClassification Report:")
        report_df = pd.DataFrame(results['classification_report']).transpose()
        print(report_df.round(4))
    
    def plot_confusion_matrix(self, cm, classes, model_name, normalize=False):
        """
        Plot confusion matrix
        """
        plt.figure(figsize=(12, 10))
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            title = f'Normalized Confusion Matrix - {model_name}'
        else:
            fmt = 'd'
            title = f'Confusion Matrix - {model_name}'
        
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                   xticklabels=classes, yticklabels=classes,
                   cbar_kws={'shrink': 0.8})
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Save plot
        filename = f"confusion_matrix_{model_name}_{ 'normalized' if normalize else 'count'}.png"
        filepath = os.path.join(self.plots_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Confusion matrix saved to {filepath}")
    
    def plot_roc_curves(self, y_test, y_proba, classes, model_name):
        """
        Plot ROC curves for each class
        """
        if y_proba is None:
            logger.warning("No probability scores available for ROC curve")
            return
        
        unique_classes = np.unique(y_test)
        if len(unique_classes) < 2:
            logger.warning("Only one class present in y_true; skipping ROC curves.")
            return
        
        # Binarize the output for multi-class
        y_test_bin = label_binarize(y_test, classes=classes)
        n_classes = y_test_bin.shape[1]
        
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        plt.figure(figsize=(10, 8))
        
        for i in range(n_classes):
            # Skip classes with no positive samples
            if y_test_bin[:, i].sum() == 0:
                logger.warning(f"Skipping ROC curve for class {classes[i]}: no positive samples in y_true.")
                continue
            try:
                fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
                roc_auc[i] = roc_auc_score(y_test_bin[:, i], y_proba[:, i])
                plt.plot(
                    fpr[i], tpr[i], lw=2,
                    label=f'Class {classes[i]} (AUC = {roc_auc[i]:.2f})'
                )
            except Exception as e:
                logger.warning(f"Skipping ROC for class {classes[i]} due to error: {e}")
        
        if not roc_auc:
            logger.warning("No valid ROC curves could be plotted.")
            return
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curves - {model_name}', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        # Save plot
        filename = f"roc_curves_{model_name}.png"
        filepath = os.path.join(self.plots_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"ROC curves saved to {filepath}")
    
    def plot_precision_recall_curves(self, y_test, y_proba, classes, model_name):
        """
        Plot Precision-Recall curves for each class
        """
        if y_proba is None:
            logger.warning("No probability scores available for Precision-Recall curve")
            return
        
        unique_classes = np.unique(y_test)
        if len(unique_classes) < 2:
            logger.warning("Only one class present in y_true; skipping Precision-Recall curves.")
            return
        
        # Binarize the output for multi-class
        y_test_bin = label_binarize(y_test, classes=classes)
        n_classes = y_test_bin.shape[1]
        
        precision = dict()
        recall = dict()
        average_precision = dict()
        
        plt.figure(figsize=(10, 8))
        
        for i in range(n_classes):
            # Skip classes with no positive samples
            if y_test_bin[:, i].sum() == 0:
                logger.warning(f"Skipping PR curve for class {classes[i]}: no positive samples in y_true.")
                continue
            try:
                precision[i], recall[i], _ = precision_recall_curve(y_test_bin[:, i], y_proba[:, i])
                average_precision[i] = average_precision_score(y_test_bin[:, i], y_proba[:, i])
                plt.plot(
                    recall[i], precision[i], lw=2,
                    label=f'Class {classes[i]} (AP = {average_precision[i]:.2f})'
                )
            except Exception as e:
                logger.warning(f"Skipping PR curve for class {classes[i]} due to error: {e}")
        
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(f'Precision-Recall Curves - {model_name}', fontsize=16, fontweight='bold')
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        
        # Save plot
        filename = f"precision_recall_curves_{model_name}.png"
        filepath = os.path.join(self.plots_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Precision-Recall curves saved to {filepath}")
    
    def plot_feature_importance(self, model, feature_names, model_name, top_n=20):
        """
        Plot feature importance for tree-based models
        """
        if not hasattr(model, 'feature_importances_'):
            logger.warning("Model doesn't have feature_importances_ attribute")
            return
        
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # Plot
        plt.figure(figsize=(12, 8))
        plt.title(f"Feature Importances - {model_name}", fontsize=16, fontweight='bold')
        plt.bar(range(min(top_n, len(importances))), 
                importances[indices[:top_n]])
        plt.xticks(range(min(top_n, len(importances))), 
                  [feature_names[i] for i in indices[:top_n]], rotation=45)
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.tight_layout()
        
        # Save plot
        filename = f"feature_importance_{model_name}.png"
        filepath = os.path.join(self.plots_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Feature importance plot saved to {filepath}")
        
        # Return feature importance dataframe
        feature_importance_df = pd.DataFrame({
            'feature': [feature_names[i] for i in indices],
            'importance': importances[indices]
        })
        
        return feature_importance_df
    
    def compare_models(self, results_dict):
        """
        Compare performance of all models
        """
        comparison_data = []
        
        for model_name, results in results_dict.items():
            row = {
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score']
            }
            
            if results['roc_auc'] is not None:
                row['ROC AUC'] = results['roc_auc']
            if results['avg_precision'] is not None:
                row['Avg Precision'] = results['avg_precision']
            
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('F1-Score', ascending=False)
        
        # Print comparison
        print("\n" + "="*80)
        print("MODEL COMPARISON SUMMARY")
        print("="*80)
        print(comparison_df.round(4))
        
        # Visualization
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        plt.figure(figsize=(14, 8))
        
        comparison_df.set_index('Model')[metrics].plot(kind='bar', figsize=(14, 8))
        plt.title('Model Comparison - Performance Metrics', fontsize=16, fontweight='bold')
        plt.ylabel('Score')
        plt.xticks(rotation=45)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        filename = "model_comparison.png"
        filepath = os.path.join(self.plots_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Model comparison plot saved to {filepath}")
        
        # Save metrics to CSV
        metrics_filepath = os.path.join(self.metrics_dir, "model_metrics_comparison.csv")
        comparison_df.to_csv(metrics_filepath, index=False)
        logger.info(f"Model metrics saved to {metrics_filepath}")
        
        return comparison_df
    
    def generate_comprehensive_report(self, results_dict, feature_importance_df=None):
        """
        Generate a comprehensive evaluation report
        """
        report = {
            'timestamp': pd.Timestamp.now(),
            'models_tested': list(results_dict.keys()),
            'best_model': max(results_dict.keys(), key=lambda x: results_dict[x]['f1_score']),
            'comparison': self.compare_models(results_dict),
            'feature_importance': feature_importance_df
        }
        
        # Save report
        report_filepath = os.path.join(self.metrics_dir, "comprehensive_evaluation_report.pkl")
        joblib.dump(report, report_filepath)
        
        logger.info(f"Comprehensive report saved to {report_filepath}")
        
        return report
