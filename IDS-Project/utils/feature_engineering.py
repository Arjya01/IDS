import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    def __init__(self):
        self.scaler = StandardScaler()
        self.selected_features = []
        self.feature_importance = {}
        
    def calculate_correlation_matrix(self, df, target_col=None, threshold=0.9):
        """
        Calculate correlation matrix and identify highly correlated features
        """
        numeric_df = df.select_dtypes(include=[np.number])
        
        if target_col and target_col in numeric_df.columns:
            # Correlation with target
            target_correlation = numeric_df.corr()[target_col].abs().sort_values(ascending=False)
            high_corr_with_target = target_correlation[target_correlation > 0.1]
        else:
            high_corr_with_target = pd.Series()
        
        # Feature-feature correlation
        corr_matrix = numeric_df.corr().abs()
        upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        # Find highly correlated features
        high_corr_features = [column for column in upper_triangle.columns 
                             if any(upper_triangle[column] > threshold)]
        
        return {
            'target_correlation': high_corr_with_target,
            'high_corr_features': high_corr_features,
            'correlation_matrix': corr_matrix
        }
    
    def mutual_information_selection(self, X, y, k=50):
        """
        Select features using mutual information
        """
        selector = SelectKBest(score_func=mutual_info_classif, k=min(k, X.shape[1]))
        X_selected = selector.fit_transform(X, y)
        
        selected_features = X.columns[selector.get_support()].tolist()
        scores = selector.scores_
        
        mi_scores = pd.DataFrame({
            'feature': X.columns,
            'mi_score': scores
        }).sort_values('mi_score', ascending=False)
        
        return selected_features, mi_scores
    
    def random_forest_selection(self, X, y, k=50):
        """
        Select features using Random Forest importance
        """
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        
        importance_scores = rf.feature_importances_
        
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': importance_scores
        }).sort_values('importance', ascending=False)
        
        selected_features = importance_df.head(k)['feature'].tolist()
        
        return selected_features, importance_df
    
    def recursive_feature_elimination(self, X, y, k=50):
        """
        Select features using Recursive Feature Elimination
        """
        estimator = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        selector = RFE(estimator, n_features_to_select=k, step=0.1)
        selector = selector.fit(X, y)
        
        selected_features = X.columns[selector.support_].tolist()
        rankings = pd.DataFrame({
            'feature': X.columns,
            'ranking': selector.ranking_,
            'support': selector.support_
        }).sort_values('ranking')
        
        return selected_features, rankings
    
    def hybrid_feature_selection(self, X, y, k=50):
        """
        Combine multiple feature selection methods
        """
        # Method 1: Mutual Information
        mi_features, mi_scores = self.mutual_information_selection(X, y, k*2)
        
        # Method 2: Random Forest
        rf_features, rf_scores = self.random_forest_selection(X, y, k*2)
        
        # Method 3: Correlation with target (for numeric targets)
        if y.dtype in [np.int64, np.float64]:
            corr_with_target = X.apply(lambda col: col.corr(pd.Series(y))).abs()
            corr_features = corr_with_target.nlargest(k*2).index.tolist()
        else:
            corr_features = []
        
        # Combine features from all methods
        all_features = set(mi_features + rf_features + corr_features)
        
        # Final selection using Random Forest
        if len(all_features) > k:
            X_subset = X[list(all_features)]
            final_features, final_scores = self.random_forest_selection(X_subset, y, k)
        else:
            final_features = list(all_features)
            final_scores = None
        
        logger.info(f"Selected {len(final_features)} features using hybrid selection")
        
        return final_features, {
            'mi_scores': mi_scores,
            'rf_scores': rf_scores,
            'final_features': final_features
        }
    
    def create_interaction_features(self, df, feature_pairs):
        """
        Create interaction features between pairs of features
        """
        df_interaction = df.copy()
        
        for feature1, feature2 in feature_pairs:
            if feature1 in df.columns and feature2 in df.columns:
                interaction_name = f"{feature1}_{feature2}_interaction"
                df_interaction[interaction_name] = df[feature1] * df[feature2]
        
        return df_interaction
    
    def create_polynomial_features(self, df, features, degree=2):
        """
        Create polynomial features for specified columns
        """
        from sklearn.preprocessing import PolynomialFeatures
        
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        poly_features = poly.fit_transform(df[features])
        
        poly_feature_names = poly.get_feature_names_out(features)
        poly_df = pd.DataFrame(poly_features, columns=poly_feature_names, index=df.index)
        
        # Combine with original dataframe
        result_df = pd.concat([df, poly_df], axis=1)
        
        return result_df
    
    def apply_pca(self, X, n_components=None, variance_threshold=0.95):
        """
        Apply PCA for dimensionality reduction
        """
        if n_components is None:
            pca = PCA(n_components=variance_threshold)
        else:
            pca = PCA(n_components=n_components)
        
        X_pca = pca.fit_transform(X)
        
        explained_variance = np.sum(pca.explained_variance_ratio_)
        logger.info(f"PCA: {X.shape[1]} features -> {X_pca.shape[1]} components")
        logger.info(f"Variance explained: {explained_variance:.3f}")
        
        # Create feature names for PCA components
        pca_columns = [f'PC_{i+1}' for i in range(X_pca.shape[1])]
        
        return X_pca, pca, pca_columns
    
    def feature_engineering_pipeline(self, df, target_col, k=50):
        """
        Complete feature engineering pipeline
        """
        logger.info("Starting feature engineering pipeline...")
        
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # 1. Remove constant features
        constant_features = X.columns[X.nunique() == 1]
        if len(constant_features) > 0:
            logger.info(f"Removing constant features: {constant_features}")
            X = X.drop(columns=constant_features)
        
        # 2. Remove duplicate features
        X_T = X.T
        duplicate_features = X_T.duplicated().index[X_T.duplicated()].tolist()
        if len(duplicate_features) > 0:
            logger.info(f"Removing duplicate features: {duplicate_features}")
            X = X.drop(columns=duplicate_features)
        
        # 3. Hybrid feature selection
        selected_features, selection_info = self.hybrid_feature_selection(X, y, k)
        
        # 4. Scale features
        X_selected = X[selected_features]
        X_scaled = self.scaler.fit_transform(X_selected)
        X_scaled_df = pd.DataFrame(X_scaled, columns=selected_features, index=X.index)
        
        # 5. Add target back
        result_df = X_scaled_df.copy()
        result_df[target_col] = y.values
        
        logger.info(f"Feature engineering completed. Final shape: {result_df.shape}")
        
        return result_df, selection_info

# Example usage
if __name__ == "__main__":
    from data.data_loader import DataLoader
    
    # Load sample data
    loader = DataLoader()
    data = loader.load_full_dataset(use_sample=True, sample_frac=0.1)
    
    # Basic preprocessing (just for demo)
    from data.preprocessor import DataPreprocessor
    preprocessor = DataPreprocessor()
    processed_data = preprocessor.preprocess_pipeline(data)
    
    # Feature engineering
    engineer = FeatureEngineer()
    final_data, feature_info = engineer.feature_engineering_pipeline(
        processed_data, 'Label', k=30
    )
    
    print("Feature engineering completed!")
    print(f"Final data shape: {final_data.shape}")