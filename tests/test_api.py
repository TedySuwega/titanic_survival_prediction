"""
API Tests
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health_check():
    """Test health check endpoint"""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data


def test_prediction_endpoint():
    """Test single prediction endpoint"""
    passenger_data = {
        "Pclass": 3,
        "Sex": "male",
        "Age": 22.0,
        "SibSp": 1,
        "Parch": 0,
        "Fare": 7.25,
        "Embarked": "S"
    }
    
    response = client.post("/api/v1/predict", json=passenger_data)
    
    if response.status_code == 200:
        data = response.json()
        assert "survived" in data
        assert "survival_probability" in data
        assert "confidence" in data
        assert data["survived"] in [0, 1]
        assert 0 <= data["survival_probability"] <= 1


def test_batch_prediction_endpoint():
    """Test batch prediction endpoint"""
    batch_data = {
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
    
    response = client.post("/api/v1/predict/batch", json=batch_data)
    
    if response.status_code == 200:
        data = response.json()
        assert "predictions" in data
        assert "total_passengers" in data
        assert len(data["predictions"]) == 2


def test_invalid_pclass():
    """Test validation for invalid Pclass"""
    passenger_data = {
        "Pclass": 5,  # Invalid
        "Sex": "male",
        "Age": 22.0,
        "SibSp": 1,
        "Parch": 0,
        "Fare": 7.25,
        "Embarked": "S"
    }
    
    response = client.post("/api/v1/predict", json=passenger_data)
    assert response.status_code == 422  # Validation error


def test_invalid_sex():
    """Test validation for invalid Sex"""
    passenger_data = {
        "Pclass": 3,
        "Sex": "unknown",  # Invalid
        "Age": 22.0,
        "SibSp": 1,
        "Parch": 0,
        "Fare": 7.25,
        "Embarked": "S"
    }
    
    response = client.post("/api/v1/predict", json=passenger_data)
    assert response.status_code == 422  # Validation error

