import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from sklearn.preprocessing import label_binarize
import logging
from config import PLOTS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataVisualizer:
    def __init__(self):
        self.plots_dir = PLOTS_DIR
        plt.style.use('default')
        sns.set_palette("husl")
        
    def plot_label_distribution(self, df, label_col='Label', title='Label Distribution'):
        """
        Plot the distribution of labels
        """
        plt.figure(figsize=(12, 6))
        
        label_counts = df[label_col].value_counts()
        
        # Bar plot
        plt.subplot(1, 2, 1)
        bars = plt.bar(range(len(label_counts)), label_counts.values)
        plt.title(f'{title} - Count', fontweight='bold')
        plt.xlabel('Class')
        plt.ylabel('Count')
        plt.xticks(range(len(label_counts)), label_counts.index, rotation=45)
        
        # Add count labels on bars
        for bar, count in zip(bars, label_counts.values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                    str(count), ha='center', va='bottom')
        
        # Pie chart
        plt.subplot(1, 2, 2)
        plt.pie(label_counts.values, labels=label_counts.index, autopct='%1.1f%%', startangle=90)
        plt.title(f'{title} - Percentage', fontweight='bold')
        
        plt.tight_layout()
        
        # Save plot
        filename = "label_distribution.png"
        filepath = os.path.join(self.plots_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Label distribution plot saved to {filepath}")
        
        return label_counts
    
    def plot_feature_correlations(self, df, target_col=None, top_k=20):
        """
        Plot feature correlations
        """
        numeric_df = df.select_dtypes(include=[np.number])
        
        if target_col and target_col in numeric_df.columns:
            # Correlation with target
            correlations = numeric_df.corr()[target_col].abs().sort_values(ascending=False)
            top_correlations = correlations.head(top_k)
            
            plt.figure(figsize=(12, 8))
            top_correlations.drop(target_col, errors='ignore').plot(kind='bar')
            plt.title(f'Top {top_k} Features Correlated with Target', fontweight='bold')
            plt.xlabel('Features')
            plt.ylabel('Absolute Correlation')
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            # Save plot
            filename = "feature_target_correlations.png"
            filepath = os.path.join(self.plots_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.show()
            
            logger.info(f"Feature-target correlations plot saved to {filepath}")
        
        # Heatmap of feature correlations
        if len(numeric_df.columns) > 1:
            plt.figure(figsize=(16, 14))
            correlation_matrix = numeric_df.corr()
            
            # Create a mask for the upper triangle
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
            
            sns.heatmap(correlation_matrix, mask=mask, cmap='coolwarm', center=0,
                       square=True, linewidths=0.5, cbar_kws={"shrink": .8})
            plt.title('Feature Correlation Matrix', fontweight='bold', fontsize=16)
            plt.tight_layout()
            
            # Save plot
            filename = "feature_correlation_heatmap.png"
            filepath = os.path.join(self.plots_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.show()
            
            logger.info(f"Feature correlation heatmap saved to {filepath}")
    
    def plot_feature_distributions(self, df, features=None, target_col=None, n_cols=4):
        """
        Plot distributions of features
        """
        if features is None:
            features = df.select_dtypes(include=[np.number]).columns.tolist()[:20]
        
        n_features = len(features)
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5*n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for i, feature in enumerate(features):
            if i < len(axes):
                if target_col and target_col in df.columns:
                    # Plot with target separation
                    for label in df[target_col].unique():
                        subset = df[df[target_col] == label]
                        axes[i].hist(subset[feature], alpha=0.7, label=str(label), bins=30)
                    axes[i].legend()
                else:
                    axes[i].hist(df[feature], bins=30, alpha=0.7)
                
                axes[i].set_title(f'Distribution of {feature}')
                axes[i].set_xlabel(feature)
                axes[i].set_ylabel('Frequency')
        
        # Hide empty subplots
        for i in range(n_features, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        # Save plot
        filename = "feature_distributions.png"
        filepath = os.path.join(self.plots_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Feature distributions plot saved to {filepath}")
    
    def plot_training_history(self, history, model_name):
        """
        Plot training history for neural networks (if used)
        """
        if not history:
            return
        
        plt.figure(figsize=(12, 4))
        
        # Plot training & validation accuracy
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        if 'val_accuracy' in history.history:
            plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title(f'{model_name} - Accuracy', fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # Plot training & validation loss
        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Training Loss')
        if 'val_loss' in history.history:
            plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title(f'{model_name} - Loss', fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.tight_layout()
        
        # Save plot
        filename = f"training_history_{model_name}.png"
        filepath = os.path.join(self.plots_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Training history plot saved to {filepath}")
    
    def plot_model_comparison(self, comparison_df, metrics=None):
        """
        Plot comparison of multiple models
        """
        if metrics is None:
            metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        # Filter available metrics
        available_metrics = [metric for metric in metrics if metric in comparison_df.columns]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(available_metrics[:4]):
            sorted_df = comparison_df.sort_values(metric, ascending=True)
            axes[i].barh(range(len(sorted_df)), sorted_df[metric])
            axes[i].set_yticks(range(len(sorted_df)))
            axes[i].set_yticklabels(sorted_df['Model'])
            axes[i].set_xlabel(metric)
            axes[i].set_title(f'Model Comparison - {metric}', fontweight='bold')
            
            # Add value labels on bars
            for j, value in enumerate(sorted_df[metric]):
                axes[i].text(value, j, f'{value:.4f}', va='center', ha='left')
        
        plt.tight_layout()
        
        # Save plot
        filename = "model_comparison_detailed.png"
        filepath = os.path.join(self.plots_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Detailed model comparison plot saved to {filepath}")
    
    def create_radar_chart(self, comparison_df, models=None, metrics=None):
        """
        Create a radar chart for model comparison
        """
        if metrics is None:
            metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        if models is None:
            models = comparison_df['Model'].tolist()
        
        # Filter data
        plot_data = comparison_df[comparison_df['Model'].isin(models)]
        
        # Normalize metrics to 0-1 scale for radar chart
        normalized_data = plot_data[metrics].copy()
        for metric in metrics:
            normalized_data[metric] = (normalized_data[metric] - normalized_data[metric].min()) / \
                                    (normalized_data[metric].max() - normalized_data[metric].min())
        
        # Set up the radar chart
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        # Plot each model
        for idx, model in enumerate(models):
            values = normalized_data[normalized_data.index == plot_data[plot_data['Model'] == model].index[0]][metrics].values.flatten().tolist()
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=model)
            ax.fill(angles, values, alpha=0.1)
        
        # Add metric labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1)
        
        plt.title('Model Comparison - Radar Chart', size=16, fontweight='bold', y=1.08)
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        # Save plot
        filename = "model_comparison_radar.png"
        filepath = os.path.join(self.plots_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Radar chart saved to {filepath}")

# Example usage
if __name__ == "__main__":
    from data.data_loader import DataLoader
    
    # Load sample data
    loader = DataLoader()
    data = loader.load_full_dataset(use_sample=True, sample_frac=0.1)
    
    # Create visualizations
    visualizer = DataVisualizer()
    
    # Plot label distribution
    label_counts = visualizer.plot_label_distribution(data)
    
    # Plot feature correlations
    visualizer.plot_feature_correlations(data, target_col='Label' if 'Label' in data.columns else None)
    
    # Plot feature distributions for first 8 features
    numeric_features = data.select_dtypes(include=[np.number]).columns.tolist()[:8]
    visualizer.plot_feature_distributions(data, features=numeric_features)