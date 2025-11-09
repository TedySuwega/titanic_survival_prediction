"""
Comprehensive Training Pipeline
Trains and evaluates Titanic survival prediction models
"""

import sys
sys.path.append('.')

import pandas as pd
import logging
from pathlib import Path

from src.features.engineering import prepare_features
from src.data.preprocess import DataPreprocessor, prepare_train_test_split
from src.models.train import ModelTrainer
from src.models.evaluate import ModelEvaluator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main training pipeline"""
    logger.info("="*60)
    logger.info("TITANIC SURVIVAL PREDICTION - TRAINING PIPELINE")
    logger.info("="*60)
    
    # Configuration
    DATA_PATH = 'data/titanic_cleaned.csv'
    MODEL_DIR = 'models'
    EVALUATION_DIR = 'models/evaluation'
    USE_GRID_SEARCH = False  # Set to True for hyperparameter tuning (slower)
    
    # Create directories
    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
    Path(EVALUATION_DIR).mkdir(parents=True, exist_ok=True)
    
    # Step 1: Load data
    logger.info("\n[Step 1/6] Loading data...")
    df = pd.read_csv(DATA_PATH)
    logger.info(f"Loaded dataset with shape: {df.shape}")
    
    # Step 2: Feature engineering
    logger.info("\n[Step 2/6] Feature engineering...")
    df_features, feature_list = prepare_features(df, is_training=True)
    logger.info(f"Engineered features shape: {df_features.shape}")
    
    # Step 3: Preprocessing
    logger.info("\n[Step 3/6] Preprocessing data...")
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess(df_features, is_training=True)
    
    # Save preprocessor
    preprocessor_path = f'{MODEL_DIR}/preprocessor.pkl'
    preprocessor.save_preprocessor(preprocessor_path)
    
    # Split data
    X_train, X_test, y_train, y_test = prepare_train_test_split(
        df_processed, test_size=0.2, random_state=42
    )
    
    # Step 4: Train models
    logger.info(f"\n[Step 4/6] Training models (Grid Search: {USE_GRID_SEARCH})...")
    trainer = ModelTrainer()
    
    # Train all models
    trained_models = trainer.train_all_models(X_train, y_train, 
                                             use_grid_search=USE_GRID_SEARCH)
    
    # Select best model
    best_model, best_model_name = trainer.select_best_model(X_train, y_train)
    
    # Step 5: Evaluate best model
    logger.info(f"\n[Step 5/6] Evaluating best model: {best_model_name}...")
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate_model(
        best_model, X_test, y_test,
        feature_names=X_train.columns.tolist(),
        save_dir=EVALUATION_DIR
    )
    
    # Step 6: Save best model
    logger.info(f"\n[Step 6/6] Saving best model...")
    model_path = f'{MODEL_DIR}/best_model.pkl'
    trainer.save_model(best_model, model_path, best_model_name)
    
    # Also save all models for comparison
    for name, model in trained_models.items():
        model_path = f'{MODEL_DIR}/{name.lower()}_model.pkl'
        trainer.save_model(model, model_path, name)
    
    # Final summary
    logger.info("\n" + "="*60)
    logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("="*60)
    logger.info(f"Best Model: {best_model_name}")
    logger.info(f"Test Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Test F1-Score: {metrics['f1_score']:.4f}")
    if 'roc_auc' in metrics:
        logger.info(f"Test ROC-AUC: {metrics['roc_auc']:.4f}")
    logger.info(f"\nModel saved to: {MODEL_DIR}/best_model.pkl")
    logger.info(f"Preprocessor saved to: {preprocessor_path}")
    logger.info(f"Evaluation results saved to: {EVALUATION_DIR}")
    logger.info("="*60)


if __name__ == "__main__":
    main()
