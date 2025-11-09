"""
Data Preprocessing Module
Handles data cleaning, missing value imputation, and encoding
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Data preprocessing pipeline for Titanic dataset"""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset"""
        logger.info("Handling missing values...")
        df = df.copy()
        
        # Fill Age with median
        if df['Age'].isnull().any():
            median_age = df['Age'].median()
            df['Age'] = df['Age'].fillna(median_age)
            logger.info(f"Filled {df['Age'].isnull().sum()} missing Age values with median: {median_age}")
        
        # Fill Embarked with mode
        if df['Embarked'].isnull().any():
            mode_embarked = df['Embarked'].mode()[0]
            df['Embarked'] = df['Embarked'].fillna(mode_embarked)
            logger.info(f"Filled missing Embarked values with mode: {mode_embarked}")
        
        # Fill Fare with median if missing
        if 'Fare' in df.columns and df['Fare'].isnull().any():
            median_fare = df['Fare'].median()
            df['Fare'] = df['Fare'].fillna(median_fare)
            logger.info(f"Filled missing Fare values with median: {median_fare}")
        
        return df
    
    def drop_irrelevant_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop columns that won't be used for modeling"""
        logger.info("Dropping irrelevant columns...")
        df = df.copy()
        
        columns_to_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin']
        existing_columns = [col for col in columns_to_drop if col in df.columns]
        
        if existing_columns:
            df = df.drop(columns=existing_columns)
            logger.info(f"Dropped columns: {existing_columns}")
        
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """Encode categorical features"""
        logger.info("Encoding categorical features...")
        df = df.copy()
        
        categorical_columns = ['Sex', 'Embarked', 'Title']
        
        for col in categorical_columns:
            if col not in df.columns:
                continue
                
            if is_training:
                # Fit and transform for training data
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(df[col])
                logger.info(f"Encoded {col}: {dict(enumerate(self.label_encoders[col].classes_))}")
            else:
                # Transform for new data
                if col in self.label_encoders:
                    # Handle unseen categories
                    known_classes = set(self.label_encoders[col].classes_)
                    df[col] = df[col].apply(
                        lambda x: x if x in known_classes else self.label_encoders[col].classes_[0]
                    )
                    df[col] = self.label_encoders[col].transform(df[col])
                else:
                    logger.warning(f"No encoder found for {col}, skipping...")
        
        return df
    
    def scale_numerical_features(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """Scale numerical features"""
        logger.info("Scaling numerical features...")
        df = df.copy()
        
        numerical_columns = ['Age', 'Fare', 'SibSp', 'Parch', 'FamilySize']
        existing_numerical = [col for col in numerical_columns if col in df.columns]
        
        if not existing_numerical:
            logger.warning("No numerical columns to scale")
            return df
        
        if is_training:
            df[existing_numerical] = self.scaler.fit_transform(df[existing_numerical])
            logger.info(f"Fitted and transformed: {existing_numerical}")
        else:
            df[existing_numerical] = self.scaler.transform(df[existing_numerical])
            logger.info(f"Transformed: {existing_numerical}")
        
        return df
    
    def preprocess(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """
        Complete preprocessing pipeline
        
        Args:
            df: Input dataframe
            is_training: Whether processing training data or new data
            
        Returns:
            Preprocessed dataframe
        """
        logger.info("Starting preprocessing pipeline...")
        logger.info(f"Initial shape: {df.shape}")
        
        df = self.handle_missing_values(df)
        df = self.encode_categorical_features(df, is_training)
        df = self.scale_numerical_features(df, is_training)
        
        logger.info(f"Final shape: {df.shape}")
        logger.info("Preprocessing completed!")
        
        return df
    
    def save_preprocessor(self, path: str):
        """Save preprocessor objects"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        preprocessor_data = {
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        
        joblib.dump(preprocessor_data, path)
        logger.info(f"Preprocessor saved to {path}")
    
    def load_preprocessor(self, path: str):
        """Load preprocessor objects"""
        preprocessor_data = joblib.load(path)
        
        self.label_encoders = preprocessor_data['label_encoders']
        self.scaler = preprocessor_data['scaler']
        self.feature_names = preprocessor_data.get('feature_names', [])
        
        logger.info(f"Preprocessor loaded from {path}")


def prepare_train_test_split(df: pd.DataFrame, test_size: float = 0.2, 
                             random_state: int = 42) -> tuple:
    """
    Split data into train and test sets
    
    Args:
        df: Preprocessed dataframe
        test_size: Proportion of test set
        random_state: Random seed
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    logger.info(f"Splitting data: {100*(1-test_size):.0f}% train, {100*test_size:.0f}% test")
    
    X = df.drop('Survived', axis=1)
    y = df['Survived']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    logger.info(f"Class distribution - Train: {y_train.value_counts().to_dict()}")
    logger.info(f"Class distribution - Test: {y_test.value_counts().to_dict()}")
    
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Test preprocessing
    df = pd.read_csv('data/titanic_cleaned.csv')
    
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess(df, is_training=True)
    
    print("\nProcessed Data:")
    print(df_processed.head())
    print(f"\nShape: {df_processed.shape}")
    print(f"\nColumns: {df_processed.columns.tolist()}")

