"""
Preprocessing Tests
"""

import pytest
import pandas as pd
import sys
sys.path.append('.')

from src.data.preprocess import DataPreprocessor
from src.features.engineering import FeatureEngineer


def test_feature_engineer():
    """Test feature engineering"""
    df = pd.DataFrame({
        'Name': ['Braund, Mr. Owen Harris', 'Cumings, Mrs. John Bradley'],
        'SibSp': [1, 1],
        'Parch': [0, 0],
        'Age': [22, 38],
        'Fare': [7.25, 71.28]
    })
    
    engineer = FeatureEngineer()
    
    # Test title extraction
    df_title = engineer.extract_title(df)
    assert 'Title' in df_title.columns
    
    # Test family features
    df_family = engineer.create_family_features(df)
    assert 'FamilySize' in df_family.columns
    assert 'IsAlone' in df_family.columns
    assert df_family['FamilySize'].iloc[0] == 2  # 1 sibling + 1 self


def test_data_preprocessor():
    """Test data preprocessing"""
    df = pd.DataFrame({
        'Age': [22, 38, None],
        'Fare': [7.25, 71.28, 8.05],
        'Embarked': ['S', 'C', None],
        'Sex': ['male', 'female', 'male']
    })
    
    preprocessor = DataPreprocessor()
    
    # Test missing value handling
    df_clean = preprocessor.handle_missing_values(df)
    assert df_clean['Age'].isnull().sum() == 0
    assert df_clean['Embarked'].isnull().sum() == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

