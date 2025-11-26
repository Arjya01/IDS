import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import logging
from config import DATASET_PATHS, DATA_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self):
        self.data = None
        self.raw_data = None
        
    def load_single_file(self, file_path, sample_frac=0.1):
        """
        Load a single CSV file with sampling for memory efficiency
        """
        try:
            logger.info(f"Loading data from {file_path}")
            
            # Get the file size to decide sampling strategy
            file_size = os.path.getsize(file_path) / (1024 ** 3)  # Size in GB
            
            if file_size > 1:  # If file is larger than 1GB, use sampling
                logger.info(f"Large file detected ({file_size:.2f} GB). Using sampling.")
                # First, read only the first few rows to get columns
                sample_df = pd.read_csv(file_path, nrows=1000)
                
                # Read the actual data with sampling
                chunks = []
                for chunk in tqdm(pd.read_csv(file_path, chunksize=10000), desc="Loading chunks"):
                    chunks.append(chunk.sample(frac=sample_frac))
                
                df = pd.concat(chunks, ignore_index=True)
            else:
                df = pd.read_csv(file_path)
            
            logger.info(f"Loaded data shape: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading {file_path}: {str(e)}")
            return None
    
    def load_full_dataset(self, use_sample=True, sample_frac=0.1):
        """
        Load the complete CIC-IDS2017 dataset
        """
        all_data = []
        
        for day, file_path in DATASET_PATHS.items():
            if not os.path.exists(file_path):
                logger.warning(f"File not found: {file_path}")
                continue
                
            df = self.load_single_file(file_path, sample_frac if use_sample else 1.0)
            
            if df is not None:
                # Strip leading/trailing spaces from column names
                df.columns = [c.strip() for c in df.columns]

                # Add day information for analysis
                df['day'] = day
                all_data.append(df)
                logger.info(f"Successfully loaded {day} data: {df.shape}")
        
        if not all_data:
            raise ValueError("No data files were successfully loaded!")
        
        # Combine all datasets
        self.raw_data = pd.concat(all_data, ignore_index=True)
        
        # One more safeguard to strip any remaining spaces
        self.raw_data.columns = [c.strip() for c in self.raw_data.columns]

        logger.info(f"Combined dataset shape: {self.raw_data.shape}")
        logger.info(f"Columns after cleaning: {self.raw_data.columns.tolist()}")
        
        return self.raw_data
    
    def get_dataset_info(self):
        """
        Get basic information about the dataset
        """
        if self.raw_data is None:
            raise ValueError("No data loaded. Call load_full_dataset first.")
        
        info = {
            'shape': self.raw_data.shape,
            'columns': self.raw_data.columns.tolist(),
            'data_types': self.raw_data.dtypes.value_counts().to_dict(),
            'missing_values': self.raw_data.isnull().sum().sum(),
            'memory_usage_mb': self.raw_data.memory_usage(deep=True).sum() / (1024 ** 2)
        }
        
        # Label distribution
        if 'Label' in self.raw_data.columns:
            info['label_distribution'] = self.raw_data['Label'].value_counts().to_dict()
        
        return info
    
    def save_processed_data(self, df, filename='processed_data.csv'):
        """
        Save processed data to file
        """
        filepath = os.path.join(DATA_DIR, filename)
        df.to_csv(filepath, index=False)
        logger.info(f"Processed data saved to {filepath}")
    
    def load_processed_data(self, filename='processed_data.csv'):
        """
        Load previously processed data
        """
        filepath = os.path.join(DATA_DIR, filename)
        if os.path.exists(filepath):
            self.data = pd.read_csv(filepath)
            logger.info(f"Loaded processed data from {filepath}")
            return self.data
        else:
            logger.warning(f"Processed data file not found: {filepath}")
            return None

# Example usage
if __name__ == "__main__":
    loader = DataLoader()
    data = loader.load_full_dataset(use_sample=True, sample_frac=0.1)
    info = loader.get_dataset_info()
    print("Dataset Info:", info)
