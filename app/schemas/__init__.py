"""API Schemas"""

from app.schemas.request import PassengerData, BatchPredictionRequest
from app.schemas.response import (
    PredictionResponse,
    BatchPredictionResponse,
    HealthResponse,
    ErrorResponse
)

__all__ = [
    'PassengerData',
    'BatchPredictionRequest',
    'PredictionResponse',
    'BatchPredictionResponse',
    'HealthResponse',
    'ErrorResponse'
]

