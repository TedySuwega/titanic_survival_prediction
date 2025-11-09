"""
Feature Engineering Module
Handles all feature creation and transformation based on EDA insights
"""

import pandas as pd
import numpy as np
from typing import Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Feature engineering class for Titanic dataset"""
    
    def __init__(self):
        self.title_mapping = {
            'Mr': 'Mr',
            'Miss': 'Miss',
            'Mrs': 'Mrs',
            'Master': 'Master',
            'Rare': 'Rare'
        }
        
    def extract_title(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract title from passenger names"""
        logger.info("Extracting titles from names...")
        df = df.copy()
        
        # Extract title
        df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
        
        # Map rare titles
        df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col','Don', 
                                            'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 
                                            'Dona'], 'Rare')
        df['Title'] = df['Title'].replace('Mlle', 'Miss')
        df['Title'] = df['Title'].replace('Ms', 'Miss')
        df['Title'] = df['Title'].replace('Mme', 'Mrs')
        
        logger.info(f"Title distribution:\n{df['Title'].value_counts()}")
        return df
    
    def create_family_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create family-related features"""
        logger.info("Creating family features...")
        df = df.copy()
        
        # Family size
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        
        # Is alone
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        
        logger.info(f"FamilySize range: {df['FamilySize'].min()} - {df['FamilySize'].max()}")
        logger.info(f"IsAlone distribution:\n{df['IsAlone'].value_counts()}")
        
        return df
    
    def create_age_bins(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create age group bins"""
        logger.info("Creating age bins...")
        df = df.copy()
        
        # Define age bins
        df['AgeBin'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], 
                              labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])
        
        logger.info(f"Age bins distribution:\n{df['AgeBin'].value_counts()}")
        return df
    
    def create_fare_bins(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create fare bins based on quartiles"""
        logger.info("Creating fare bins...")
        df = df.copy()
        
        # Create fare bins based on quartiles
        df['FareBin'] = pd.qcut(df['Fare'], q=4, 
                                labels=['Low', 'Medium', 'High', 'Very High'],
                                duplicates='drop')
        
        logger.info(f"Fare bins distribution:\n{df['FareBin'].value_counts()}")
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering steps
        
        Args:
            df: Input dataframe
            
        Returns:
            DataFrame with engineered features
        """
        logger.info("Starting feature engineering pipeline...")
        
        df = self.extract_title(df)
        df = self.create_family_features(df)
        df = self.create_age_bins(df)
        df = self.create_fare_bins(df)
        
        logger.info("Feature engineering completed!")
        return df


def prepare_features(df: pd.DataFrame, is_training: bool = True) -> Tuple[pd.DataFrame, list]:
    """
    Prepare features for model training or prediction
    
    Args:
        df: Input dataframe
        is_training: Whether preparing for training (includes target variable)
        
    Returns:
        Tuple of (processed_dataframe, feature_names)
    """
    engineer = FeatureEngineer()
    df_processed = engineer.engineer_features(df)
    
    # Define features to use for modeling
    categorical_features = ['Sex', 'Embarked', 'Title', 'Pclass']
    numerical_features = ['Age', 'Fare', 'SibSp', 'Parch', 'FamilySize', 'IsAlone']
    
    # Select features
    if is_training:
        features = categorical_features + numerical_features + ['Survived']
    else:
        features = categorical_features + numerical_features
    
    df_final = df_processed[features].copy()
    
    logger.info(f"Final feature set: {features}")
    logger.info(f"Final dataset shape: {df_final.shape}")
    
    return df_final, features


if __name__ == "__main__":
    # Test the feature engineering
    df = pd.read_csv('data/titanic_cleaned.csv')
    df_engineered, features = prepare_features(df, is_training=True)
    print("\nEngineered Features:")
    print(df_engineered.head())
    print(f"\nFeature list: {features}")

