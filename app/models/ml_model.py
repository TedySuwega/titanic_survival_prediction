"""
ML Model Handler
Handles model loading, preprocessing, and predictions
"""

import pandas as pd
import joblib
import logging
from pathlib import Path
from typing import Union, List
import sys

sys.path.append('.')

from app.schemas.request import PassengerData
from src.features.engineering import FeatureEngineer
from src.data.preprocess import DataPreprocessor

logger = logging.getLogger(__name__)


class ModelHandler:
    """Handles ML model operations"""
    
    _instance = None  # Singleton pattern
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelHandler, cls).__new__(cls)
            cls._instance.initialized = False
        return cls._instance
    
    def __init__(self):
        if self.initialized:
            return
            
        self.model = None
        self.preprocessor = None
        self.feature_engineer = FeatureEngineer()
        self.model_type = None
        self.initialized = True
        logger.info("ModelHandler initialized")
    
    def load_model(self, model_path: str = "models/best_model.pkl"):
        """Load trained model"""
        try:
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            self.model = joblib.load(model_path)
            self.model_type = type(self.model).__name__
            logger.info(f"Model loaded successfully: {self.model_type}")
            
            # Try to load metadata
            metadata_path = model_path.replace('.pkl', '_metadata.pkl')
            if Path(metadata_path).exists():
                metadata = joblib.load(metadata_path)
                logger.info(f"Model metadata: {metadata}")
            
            return True
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def load_preprocessor(self, preprocessor_path: str = "models/preprocessor.pkl"):
        """Load preprocessor"""
        try:
            if not Path(preprocessor_path).exists():
                raise FileNotFoundError(f"Preprocessor file not found: {preprocessor_path}")
            
            self.preprocessor = DataPreprocessor()
            self.preprocessor.load_preprocessor(preprocessor_path)
            logger.info("Preprocessor loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Error loading preprocessor: {str(e)}")
            raise
    
    def is_model_loaded(self) -> bool:
        """Check if model is loaded"""
        return self.model is not None and self.preprocessor is not None
    
    def preprocess_input(self, passenger_data: Union[PassengerData, pd.DataFrame]) -> pd.DataFrame:
        """
        Preprocess input data for prediction
        
        Args:
            passenger_data: PassengerData object or DataFrame
            
        Returns:
            Preprocessed DataFrame ready for prediction
        """
        # Convert to DataFrame if needed
        if isinstance(passenger_data, PassengerData):
            df = pd.DataFrame([passenger_data.model_dump()])
        else:
            df = passenger_data.copy()
        
        logger.debug(f"Input data shape: {df.shape}")
        logger.debug(f"Input columns: {df.columns.tolist()}")
        
        # Add a dummy Name column for title extraction
        if 'Name' not in df.columns:
            df['Name'] = df['Sex'].apply(lambda x: f"Passenger, {'Mr' if x == 'male' else 'Mrs'}.")
        
        # Feature engineering
        df = self.feature_engineer.extract_title(df)
        df = self.feature_engineer.create_family_features(df)
        
        # Select required features
        required_features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 
                           'Embarked', 'FamilySize', 'IsAlone', 'Title']
        
        # Ensure all required features are present
        for feat in required_features:
            if feat not in df.columns:
                logger.warning(f"Missing feature: {feat}, adding default value")
                if feat == 'FamilySize':
                    df[feat] = 1
                elif feat == 'IsAlone':
                    df[feat] = 1
                else:
                    df[feat] = 0
        
        df = df[required_features]
        
        # Preprocess
        df_processed = self.preprocessor.preprocess(df, is_training=False)
        
        logger.debug(f"Processed data shape: {df_processed.shape}")
        
        return df_processed
    
    def predict(self, passenger_data: PassengerData) -> dict:
        """
        Make prediction for a single passenger
        
        Args:
            passenger_data: Passenger information
            
        Returns:
            Dictionary with prediction results
        """
        if not self.is_model_loaded():
            raise RuntimeError("Model or preprocessor not loaded")
        
        try:
            # Preprocess
            X = self.preprocess_input(passenger_data)
            
            # Predict
            prediction = self.model.predict(X)[0]
            
            # Get prediction probability if available
            if hasattr(self.model, 'predict_proba'):
                proba = self.model.predict_proba(X)[0]
                survival_prob = float(proba[1])  # Probability of survival
            else:
                survival_prob = float(prediction)
            
            # Determine confidence level
            confidence_score = max(abs(survival_prob - 0.5) * 2, 0)  # Scale 0-1
            if confidence_score > 0.6:
                confidence = "High"
            elif confidence_score > 0.3:
                confidence = "Medium"
            else:
                confidence = "Low"
            
            # Create message
            outcome = "Survived" if prediction == 1 else "Not Survived"
            confidence_pct = int((1 - abs(survival_prob - 0.5) * 2) * 100)
            message = f"Prediction: {outcome} ({confidence_pct}% confidence)"
            
            return {
                "survived": int(prediction),
                "survival_probability": round(survival_prob, 4),
                "confidence": confidence,
                "message": message
            }
            
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            raise
    
    def predict_batch(self, passengers: List[PassengerData]) -> List[dict]:
        """
        Make predictions for multiple passengers
        
        Args:
            passengers: List of passenger data
            
        Returns:
            List of prediction results
        """
        if not self.is_model_loaded():
            raise RuntimeError("Model or preprocessor not loaded")
        
        try:
            # Convert to DataFrame
            df = pd.DataFrame([p.model_dump() for p in passengers])
            
            # Preprocess
            X = self.preprocess_input(df)
            
            # Predict
            predictions = self.model.predict(X)
            
            # Get probabilities if available
            if hasattr(self.model, 'predict_proba'):
                probas = self.model.predict_proba(X)[:, 1]
            else:
                probas = predictions
            
            # Format results
            results = []
            for pred, prob in zip(predictions, probas):
                confidence_score = max(abs(prob - 0.5) * 2, 0)
                if confidence_score > 0.6:
                    confidence = "High"
                elif confidence_score > 0.3:
                    confidence = "Medium"
                else:
                    confidence = "Low"
                
                outcome = "Survived" if pred == 1 else "Not Survived"
                confidence_pct = int((1 - abs(prob - 0.5) * 2) * 100)
                message = f"Prediction: {outcome} ({confidence_pct}% confidence)"
                
                results.append({
                    "survived": int(pred),
                    "survival_probability": round(float(prob), 4),
                    "confidence": confidence,
                    "message": message
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Batch prediction error: {str(e)}")
            raise


# Global model handler instance
model_handler = ModelHandler()

