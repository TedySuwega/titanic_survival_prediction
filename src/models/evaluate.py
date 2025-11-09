"""
Model Evaluation Module
Handles model evaluation with comprehensive metrics and visualizations
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from pathlib import Path
from typing import Any, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Model evaluation class with comprehensive metrics"""
    
    def __init__(self):
        self.metrics = {}
        
    def calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray, 
                         y_pred_proba: np.ndarray = None) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (for ROC-AUC)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='binary'),
            'recall': recall_score(y_true, y_pred, average='binary'),
            'f1_score': f1_score(y_true, y_pred, average='binary')
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        
        self.metrics = metrics
        return metrics
    
    def print_metrics(self, metrics: Dict[str, float]):
        """Pretty print metrics"""
        logger.info("\n" + "="*50)
        logger.info("MODEL EVALUATION METRICS")
        logger.info("="*50)
        
        for metric_name, value in metrics.items():
            logger.info(f"{metric_name.upper():.<40} {value:.4f}")
        
        logger.info("="*50)
    
    def plot_confusion_matrix(self, y_true: pd.Series, y_pred: np.ndarray, 
                             save_path: str = None):
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save the plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Not Survived', 'Survived'],
                   yticklabels=['Not Survived', 'Survived'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def plot_roc_curve(self, y_true: pd.Series, y_pred_proba: np.ndarray, 
                      save_path: str = None):
        """
        Plot ROC curve
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            save_path: Path to save the plot
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")
        
        plt.show()
    
    def plot_feature_importance(self, model: Any, feature_names: list, 
                               top_n: int = 15, save_path: str = None):
        """
        Plot feature importance for tree-based models
        
        Args:
            model: Trained model with feature_importances_ attribute
            feature_names: List of feature names
            top_n: Number of top features to display
            save_path: Path to save the plot
        """
        if not hasattr(model, 'feature_importances_'):
            logger.warning("Model does not have feature_importances_ attribute")
            return
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)
        
        plt.figure(figsize=(10, 8))
        sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis')
        plt.title(f'Top {top_n} Feature Importances')
        plt.xlabel('Importance')
        plt.ylabel('Feature')
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")
        
        plt.show()
        
        return importance_df
    
    def generate_classification_report(self, y_true: pd.Series, y_pred: np.ndarray):
        """Generate and print classification report"""
        logger.info("\n" + "="*50)
        logger.info("CLASSIFICATION REPORT")
        logger.info("="*50)
        
        report = classification_report(y_true, y_pred, 
                                      target_names=['Not Survived', 'Survived'])
        logger.info("\n" + report)
    
    def evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series,
                      feature_names: list = None, save_dir: str = None) -> Dict[str, float]:
        """
        Complete model evaluation pipeline
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            feature_names: List of feature names
            save_dir: Directory to save plots
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info("\nStarting model evaluation...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Get prediction probabilities if available
        try:
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        except AttributeError:
            y_pred_proba = None
            logger.warning("Model does not support predict_proba")
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_test, y_pred, y_pred_proba)
        self.print_metrics(metrics)
        
        # Generate classification report
        self.generate_classification_report(y_test, y_pred)
        
        # Plot confusion matrix
        cm_path = f"{save_dir}/confusion_matrix.png" if save_dir else None
        self.plot_confusion_matrix(y_test, y_pred, cm_path)
        
        # Plot ROC curve
        if y_pred_proba is not None:
            roc_path = f"{save_dir}/roc_curve.png" if save_dir else None
            self.plot_roc_curve(y_test, y_pred_proba, roc_path)
        
        # Plot feature importance
        if feature_names and hasattr(model, 'feature_importances_'):
            fi_path = f"{save_dir}/feature_importance.png" if save_dir else None
            importance_df = self.plot_feature_importance(model, feature_names, save_path=fi_path)
            
            if save_dir:
                # Save feature importance to CSV
                csv_path = f"{save_dir}/feature_importance.csv"
                importance_df.to_csv(csv_path, index=False)
                logger.info(f"Feature importance saved to {csv_path}")
        
        logger.info("\nModel evaluation completed!")
        return metrics


if __name__ == "__main__":
    # Test evaluation
    from src.models.train import ModelTrainer
    from src.data.preprocess import DataPreprocessor, prepare_train_test_split
    from src.features.engineering import prepare_features
    
    # Load and prepare data
    df = pd.read_csv('data/titanic_cleaned.csv')
    df_features, feature_list = prepare_features(df, is_training=True)
    
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess(df_features, is_training=True)
    
    X_train, X_test, y_train, y_test = prepare_train_test_split(df_processed)
    
    # Train a model
    trainer = ModelTrainer()
    model = trainer.train_single_model('RandomForest', X_train, y_train, use_grid_search=False)
    
    # Evaluate
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate_model(model, X_test, y_test, 
                                      feature_names=X_train.columns.tolist(),
                                      save_dir='models/evaluation')
    
    print("\nFinal Metrics:", metrics)

