"""
Application Configuration
"""

from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    """Application settings"""
    
    # API Settings
    API_TITLE: str = "Titanic Survival Prediction API"
    API_DESCRIPTION: str = "Machine Learning API for predicting Titanic passenger survival"
    API_VERSION: str = "1.0.0"
    API_PREFIX: str = "/api/v1"
    
    # CORS Settings
    ALLOWED_ORIGINS: list = ["*"]  # In production, specify exact origins
    
    # Model Settings
    MODEL_PATH: str = "models/best_model.pkl"
    PREPROCESSOR_PATH: str = "models/preprocessor.pkl"
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Create settings instance
settings = Settings()

