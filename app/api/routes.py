"""
API Routes
"""

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import JSONResponse
import logging

from app.schemas import (
    PassengerData,
    BatchPredictionRequest,
    PredictionResponse,
    BatchPredictionResponse,
    HealthResponse,
    ErrorResponse
)
from app.models.ml_model import model_handler
from app.core.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model_handler.is_model_loaded(),
        "model_type": model_handler.model_type,
        "version": settings.API_VERSION
    }


@router.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_survival(passenger: PassengerData):
    """
    Predict survival for a single passenger
    
    - **Pclass**: Passenger class (1 = 1st, 2 = 2nd, 3 = 3rd)
    - **Sex**: Gender (male/female)
    - **Age**: Age in years
    - **SibSp**: Number of siblings/spouses aboard
    - **Parch**: Number of parents/children aboard
    - **Fare**: Passenger fare
    - **Embarked**: Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)
    """
    try:
        if not model_handler.is_model_loaded():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded. Please contact system administrator."
            )
        
        prediction = model_handler.predict(passenger)
        logger.info(f"Prediction made: {prediction}")
        
        return prediction
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@router.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_survival_batch(request: BatchPredictionRequest):
    """
    Predict survival for multiple passengers (max 100 at once)
    
    Returns predictions for all passengers along with summary statistics
    """
    try:
        if not model_handler.is_model_loaded():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded. Please contact system administrator."
            )
        
        predictions = model_handler.predict_batch(request.passengers)
        
        # Calculate summary statistics
        survived_count = sum(1 for p in predictions if p['survived'] == 1)
        not_survived_count = len(predictions) - survived_count
        avg_survival_prob = sum(p['survival_probability'] for p in predictions) / len(predictions)
        
        logger.info(f"Batch prediction completed: {len(predictions)} passengers")
        
        return {
            "predictions": predictions,
            "total_passengers": len(predictions),
            "survived_count": survived_count,
            "not_survived_count": not_survived_count,
            "average_survival_probability": round(avg_survival_prob, 4)
        }
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


@router.get("/", tags=["Root"])
async def root():
    """Root endpoint - API information"""
    return {
        "message": "Welcome to Titanic Survival Prediction API",
        "version": settings.API_VERSION,
        "endpoints": {
            "health": "/api/v1/health",
            "predict": "/api/v1/predict",
            "batch_predict": "/api/v1/predict/batch",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }

