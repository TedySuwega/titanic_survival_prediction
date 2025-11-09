"""
Request Schemas
"""

from pydantic import BaseModel, Field, field_validator
from typing import Literal


class PassengerData(BaseModel):
    """Schema for passenger data input"""
    
    Pclass: int = Field(..., ge=1, le=3, description="Passenger class (1, 2, or 3)")
    Sex: Literal['male', 'female'] = Field(..., description="Passenger gender")
    Age: float = Field(..., ge=0, le=100, description="Passenger age")
    SibSp: int = Field(..., ge=0, description="Number of siblings/spouses aboard")
    Parch: int = Field(..., ge=0, description="Number of parents/children aboard")
    Fare: float = Field(..., ge=0, description="Passenger fare")
    Embarked: Literal['C', 'Q', 'S'] = Field(..., description="Port of embarkation")
    
    class Config:
        json_schema_extra = {
            "example": {
                "Pclass": 3,
                "Sex": "male",
                "Age": 22.0,
                "SibSp": 1,
                "Parch": 0,
                "Fare": 7.25,
                "Embarked": "S"
            }
        }
    
    @field_validator('Pclass')
    @classmethod
    def validate_pclass(cls, v):
        if v not in [1, 2, 3]:
            raise ValueError('Pclass must be 1, 2, or 3')
        return v
    
    @field_validator('Sex')
    @classmethod
    def validate_sex(cls, v):
        if v not in ['male', 'female']:
            raise ValueError('Sex must be "male" or "female"')
        return v.lower()
    
    @field_validator('Embarked')
    @classmethod
    def validate_embarked(cls, v):
        if v not in ['C', 'Q', 'S']:
            raise ValueError('Embarked must be "C", "Q", or "S"')
        return v.upper()


class BatchPredictionRequest(BaseModel):
    """Schema for batch prediction requests"""
    
    passengers: list[PassengerData] = Field(..., min_items=1, max_items=100)
    
    class Config:
        json_schema_extra = {
            "example": {
                "passengers": [
                    {
                        "Pclass": 3,
                        "Sex": "male",
                        "Age": 22.0,
                        "SibSp": 1,
                        "Parch": 0,
                        "Fare": 7.25,
                        "Embarked": "S"
                    },
                    {
                        "Pclass": 1,
                        "Sex": "female",
                        "Age": 38.0,
                        "SibSp": 1,
                        "Parch": 0,
                        "Fare": 71.2833,
                        "Embarked": "C"
                    }
                ]
            }
        }

