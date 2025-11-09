"""
Response Schemas
"""

from pydantic import BaseModel, Field
from typing import Optional


class PredictionResponse(BaseModel):
    """Schema for single prediction response"""
    
    survived: int = Field(..., description="Prediction: 0 = Not Survived, 1 = Survived")
    survival_probability: float = Field(..., description="Probability of survival (0-1)")
    confidence: str = Field(..., description="Confidence level: Low, Medium, High")
    message: str = Field(..., description="Human-readable prediction message")
    
    class Config:
        json_schema_extra = {
            "example": {
                "survived": 0,
                "survival_probability": 0.15,
                "confidence": "High",
                "message": "Prediction: Not Survived (85% confidence)"
            }
        }


class BatchPredictionResponse(BaseModel):
    """Schema for batch prediction response"""
    
    predictions: list[PredictionResponse]
    total_passengers: int
    survived_count: int
    not_survived_count: int
    average_survival_probability: float


class HealthResponse(BaseModel):
    """Schema for health check response"""
    
    status: str = Field(..., description="API status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_type: Optional[str] = Field(None, description="Type of loaded model")
    version: str = Field(..., description="API version")


class ErrorResponse(BaseModel):
    """Schema for error responses"""
    
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    
    class Config:
        json_schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "Invalid input data",
                "detail": "Pclass must be between 1 and 3"
            }
        }

