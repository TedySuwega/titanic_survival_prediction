"""
Model Training Module
Handles model training with multiple algorithms and hyperparameter tuning
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score
import joblib
import logging
from pathlib import Path
from typing import Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Model training class with multiple algorithms"""
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0
        
    def get_model_configs(self) -> Dict[str, Dict[str, Any]]:
        """Get model configurations with hyperparameters"""
        return {
            'RandomForest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 20, 30, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2']
                }
            },
            'GradientBoosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7],
                    'min_samples_split': [2, 5],
                    'min_samples_leaf': [1, 2]
                }
            },
            'LogisticRegression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'params': {
                    'C': [0.001, 0.01, 0.1, 1, 10, 100],
                    'penalty': ['l2'],
                    'solver': ['lbfgs', 'liblinear']
                }
            },
            'SVM': {
                'model': SVC(random_state=42, probability=True),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear'],
                    'gamma': ['scale', 'auto']
                }
            }
        }
    
    def train_single_model(self, model_name: str, X_train: pd.DataFrame, 
                          y_train: pd.Series, use_grid_search: bool = True) -> Any:
        """
        Train a single model with optional hyperparameter tuning
        
        Args:
            model_name: Name of the model to train
            X_train: Training features
            y_train: Training labels
            use_grid_search: Whether to use GridSearchCV for hyperparameter tuning
            
        Returns:
            Trained model
        """
        logger.info(f"\n{'='*50}")
        logger.info(f"Training {model_name}...")
        logger.info(f"{'='*50}")
        
        model_config = self.get_model_configs()[model_name]
        
        if use_grid_search and model_config['params']:
            logger.info("Performing Grid Search for hyperparameter tuning...")
            grid_search = GridSearchCV(
                model_config['model'],
                model_config['params'],
                cv=5,
                scoring='accuracy',
                n_jobs=-1,
                verbose=1
            )
            grid_search.fit(X_train, y_train)
            
            logger.info(f"Best parameters: {grid_search.best_params_}")
            logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
            
            model = grid_search.best_estimator_
        else:
            logger.info("Training with default parameters...")
            model = model_config['model']
            model.fit(X_train, y_train)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            logger.info(f"Cross-validation scores: {cv_scores}")
            logger.info(f"Mean CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        self.models[model_name] = model
        return model
    
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series, 
                        use_grid_search: bool = False) -> Dict[str, Any]:
        """
        Train all available models
        
        Args:
            X_train: Training features
            y_train: Training labels
            use_grid_search: Whether to use GridSearchCV (slower but better)
            
        Returns:
            Dictionary of trained models
        """
        logger.info(f"Training {len(self.get_model_configs())} models...")
        
        for model_name in self.get_model_configs().keys():
            try:
                self.train_single_model(model_name, X_train, y_train, use_grid_search)
            except Exception as e:
                logger.error(f"Error training {model_name}: {str(e)}")
        
        logger.info("\nAll models trained successfully!")
        return self.models
    
    def select_best_model(self, X_train: pd.DataFrame, y_train: pd.Series):
        """Select the best performing model based on cross-validation"""
        logger.info("\n" + "="*50)
        logger.info("Selecting Best Model...")
        logger.info("="*50)
        
        for model_name, model in self.models.items():
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            mean_score = cv_scores.mean()
            
            logger.info(f"{model_name}: {mean_score:.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            if mean_score > self.best_score:
                self.best_score = mean_score
                self.best_model = model
                self.best_model_name = model_name
        
        logger.info(f"\nBest Model: {self.best_model_name} with score: {self.best_score:.4f}")
        return self.best_model, self.best_model_name
    
    def save_model(self, model: Any, model_path: str, model_name: str = None):
        """Save trained model"""
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Save model metadata
        if model_name:
            metadata = {
                'model_name': model_name,
                'model_type': type(model).__name__,
                'best_score': self.best_score
            }
            metadata_path = model_path.replace('.pkl', '_metadata.pkl')
            joblib.dump(metadata, metadata_path)
            logger.info(f"Model metadata saved to {metadata_path}")
    
    @staticmethod
    def load_model(model_path: str) -> Any:
        """Load trained model"""
        model = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")
        return model


if __name__ == "__main__":
    # Test model training
    from src.data.preprocess import DataPreprocessor, prepare_train_test_split
    from src.features.engineering import prepare_features
    
    # Load and prepare data
    df = pd.read_csv('data/titanic_cleaned.csv')
    df_features, _ = prepare_features(df, is_training=True)
    
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess(df_features, is_training=True)
    
    X_train, X_test, y_train, y_test = prepare_train_test_split(df_processed)
    
    # Train models
    trainer = ModelTrainer()
    trainer.train_all_models(X_train, y_train, use_grid_search=False)
    
    # Select best model
    best_model, best_name = trainer.select_best_model(X_train, y_train)
    
    print(f"\nBest Model: {best_name}")

