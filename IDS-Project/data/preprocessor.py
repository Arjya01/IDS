import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import logging
from config import PREPROCESSING

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_selector = None
        self.selected_features = None
        self.imputer = None
        
    def handle_missing_values(self, df, threshold=0.5):
        """
        Handle missing values in the dataset
        """
        logger.info("Handling missing values...")
        
        # Remove columns with too many missing values
        missing_ratio = df.isnull().sum() / len(df)
        columns_to_drop = missing_ratio[missing_ratio > threshold].index.tolist()
        
        if columns_to_drop:
            logger.info(f"Dropping columns with >{threshold*100}% missing values: {columns_to_drop}")
            df = df.drop(columns=columns_to_drop)
        
        # Replace infinite values with NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Separate numeric and categorical columns
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        categorical_columns = df.select_dtypes(include=['object']).columns
        
        # Impute numeric columns with median
        if len(numeric_columns) > 0:
            self.imputer = SimpleImputer(strategy='median')
            df[numeric_columns] = self.imputer.fit_transform(df[numeric_columns])
        
        # Impute categorical columns with mode
        if len(categorical_columns) > 0:
            for col in categorical_columns:
                if col != 'Label' and col != 'day':  # Don't impute label column
                    df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown')
        
        logger.info(f"Missing values after handling: {df.isnull().sum().sum()}")
        return df
    
    def remove_highly_correlated_features(self, df, threshold=0.95):
        """
        Remove highly correlated features
        """
        logger.info("Removing highly correlated features...")
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df_numeric = df[numeric_columns]
        
        # Calculate correlation matrix
        corr_matrix = df_numeric.corr().abs()
        
        # Select upper triangle of correlation matrix
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        # Find features with correlation greater than threshold
        to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
        
        if to_drop:
            logger.info(f"Dropping highly correlated features: {to_drop}")
            df = df.drop(columns=to_drop)
        
        return df
    
    def encode_categorical_features(self, df):
        """
        Encode categorical features and labels
        """
        logger.info("Encoding categorical features...")
        
        # Encode the target variable
        if 'Label' in df.columns:
            df['Label'] = self.label_encoder.fit_transform(df['Label'])
            logger.info(f"Label classes: {self.label_encoder.classes_}")
        
        # Encode other categorical features (if any)
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col != 'day':  # Keep day information for analysis
                df[col] = df[col].astype('category').cat.codes
        
        return df
    
    def select_features(self, df, target_col='Label', method='mutual_info', n_features=50):
        """
        Select the most important features
        """
        logger.info(f"Selecting features using {method}...")
        
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataframe")
        
        X = df.drop(columns=[target_col, 'day'] if 'day' in df.columns else [target_col])
        y = df[target_col]
        
        # Remove non-numeric columns
        numeric_columns = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_columns]
        
        if method == 'mutual_info':
            self.feature_selector = SelectKBest(score_func=mutual_info_classif, k=min(n_features, X_numeric.shape[1]))
            X_selected = self.feature_selector.fit_transform(X_numeric, y)
            self.selected_features = X_numeric.columns[self.feature_selector.get_support()].tolist()
            
        elif method == 'random_forest':
            rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X_numeric, y)
            
            feature_importance = pd.DataFrame({
                'feature': X_numeric.columns,
                'importance': rf.feature_importances_
            }).sort_values('importance', ascending=False)
            
            self.selected_features = feature_importance.head(n_features)['feature'].tolist()
            X_selected = X_numeric[self.selected_features]
            
        elif method == 'both':
            # Use mutual information for initial selection
            mi_selector = SelectKBest(score_func=mutual_info_classif, k=min(n_features*2, X_numeric.shape[1]))
            X_mi = mi_selector.fit_transform(X_numeric, y)
            mi_features = X_numeric.columns[mi_selector.get_support()].tolist()
            
            # Then use random forest for final selection
            rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X_numeric[mi_features], y)
            
            feature_importance = pd.DataFrame({
                'feature': mi_features,
                'importance': rf.feature_importances_
            }).sort_values('importance', ascending=False)
            
            self.selected_features = feature_importance.head(n_features)['feature'].tolist()
            X_selected = X_numeric[self.selected_features]
        
        else:
            raise ValueError("Invalid feature selection method. Choose from 'mutual_info', 'random_forest', or 'both'")
        
        logger.info(f"Selected {len(self.selected_features)} features")
        logger.info(f"Selected features: {self.selected_features}")
        
        # Create the final dataframe with selected features
        selected_df = pd.DataFrame(X_selected, columns=self.selected_features)
        selected_df[target_col] = y.values
        if 'day' in df.columns:
            selected_df['day'] = df['day'].values
        
        return selected_df
    
    def handle_class_imbalance(self, X, y, method='smote'):
        """
        Handle class imbalance using various techniques
        """
        logger.info(f"Handling class imbalance using {method}...")
        
        original_distribution = np.bincount(y)
        logger.info(f"Original class distribution: {original_distribution}")
        
        if method == 'smote':
            from imblearn.over_sampling import SMOTE
            sampler = SMOTE(random_state=42)
        elif method == 'undersample':
            from imblearn.under_sampling import RandomUnderSampler
            sampler = RandomUnderSampler(random_state=42)
        elif method == 'oversample':
            from imblearn.over_sampling import RandomOverSampler
            sampler = RandomOverSampler(random_state=42)
        elif method == 'smoteenn':
            from imblearn.combine import SMOTEENN
            sampler = SMOTEENN(random_state=42)
        else:
            logger.warning(f"Unknown method {method}. Returning original data.")
            return X, y
        
        X_resampled, y_resampled = sampler.fit_resample(X, y)
        resampled_distribution = np.bincount(y_resampled)
        
        logger.info(f"Resampled class distribution: {resampled_distribution}")
        logger.info(f"Data shape after resampling: {X_resampled.shape}")
        
        return X_resampled, y_resampled
    
    def apply_pca(self, X, variance_threshold=0.95):
        """
        Apply PCA for dimensionality reduction
        """
        logger.info("Applying PCA...")
        
        pca = PCA(n_components=variance_threshold)
        X_pca = pca.fit_transform(X)
        
        logger.info(f"Original features: {X.shape[1]}")
        logger.info(f"Features after PCA: {X_pca.shape[1]}")
        logger.info(f"Variance explained: {np.sum(pca.explained_variance_ratio_):.3f}")
        
        return X_pca, pca
    
    def preprocess_pipeline(self, df, target_col='Label'):
        """
        Complete preprocessing pipeline
        """
        logger.info("Starting preprocessing pipeline...")
        
        # Step 1: Handle missing values
        df_clean = self.handle_missing_values(df, threshold=PREPROCESSING['missing_threshold'])
        
        # Step 2: Remove highly correlated features
        df_clean = self.remove_highly_correlated_features(df_clean, threshold=PREPROCESSING['correlation_threshold'])
        
        # Step 3: Encode categorical features
        df_encoded = self.encode_categorical_features(df_clean)
        
        # Step 4: Feature selection
        df_final = self.select_features(
            df_encoded, 
            target_col=target_col,
            method=PREPROCESSING['feature_selection_method'],
            n_features=PREPROCESSING['n_features']
        )
        
        logger.info(f"Final dataset shape: {df_final.shape}")
        return df_final

# Example usage
if __name__ == "__main__":
    from data_loader import DataLoader
    
    # Load data
    loader = DataLoader()
    data = loader.load_full_dataset(use_sample=True, sample_frac=0.1)
    
    # Preprocess data
    preprocessor = DataPreprocessor()
    processed_data = preprocessor.preprocess_pipeline(data)
    
    print("Preprocessing completed!")
    print(f"Processed data shape: {processed_data.shape}")