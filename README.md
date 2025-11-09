# 🚢 Titanic Survival Prediction

A production-ready Machine Learning project for predicting Titanic passenger survival using Random Forest and other ML algorithms, with a complete FastAPI REST API.

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.121-green.svg)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange.svg)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Complete Workflow](#-complete-workflow)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Model Training](#model-training)
- [Docker Deployment](#docker-deployment)
- [Testing](#testing)

## ✨ Features

- **Complete ML Pipeline**: Data preprocessing → Feature engineering → Model training → Evaluation
- **Multiple ML Algorithms**: Random Forest, Gradient Boosting, Logistic Regression, SVM
- **Production-Ready API**: FastAPI with automatic documentation, validation, and error handling
- **Comprehensive EDA**: Jupyter notebook with detailed exploratory data analysis
- **Feature Engineering**: Title extraction, family size, age bins, fare bins
- **Model Evaluation**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix
- **Docker Support**: Complete containerization with docker-compose
- **Logging**: Structured logging for debugging and monitoring
- **Testing**: Unit tests for API and preprocessing
- **Documentation**: Interactive API docs (Swagger UI and ReDoc)

## 📁 Project Structure

```
titanic_survival_prediction/
├── app/                          # FastAPI Application
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py            # API endpoints
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py            # Configuration
│   │   └── logging_config.py    # Logging setup
│   ├── models/
│   │   ├── __init__.py
│   │   └── ml_model.py          # Model handler
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── request.py           # Request schemas
│   │   └── response.py          # Response schemas
│   └── main.py                  # FastAPI app
│
├── src/                          # Source Code
│   ├── data/
│   │   ├── __init__.py
│   │   └── preprocess.py        # Data preprocessing
│   ├── features/
│   │   ├── __init__.py
│   │   └── engineering.py       # Feature engineering
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py             # Model training
│   │   └── evaluate.py          # Model evaluation
│   └── utils/
│       └── __init__.py
│
├── scripts/
│   └── train_model.py           # Training pipeline
│
├── notebooks/
│   └── eda.ipynb                # Exploratory Data Analysis
│
├── tests/
│   ├── __init__.py
│   ├── test_api.py              # API tests
│   └── test_preprocessing.py    # Preprocessing tests
│
├── data/
│   ├── raw/                     # Raw data
│   ├── processed/               # Processed data
│   └── titanic_cleaned.csv      # Cleaned dataset
│
├── models/
│   ├── best_model.pkl           # Trained model
│   ├── preprocessor.pkl         # Preprocessing objects
│   └── evaluation/              # Evaluation results
│
├── logs/                         # Application logs
│
├── Dockerfile                    # Docker configuration
├── docker-compose.yml            # Docker Compose
├── requirements.txt              # Python dependencies
├── Makefile                      # Automation commands
├── .gitignore                    # Git ignore rules
└── README.md                     # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.12+
- pip
- (Optional) Docker and Docker Compose

### Local Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd titanic_survival_prediction
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   make install
   # or
   pip install -r requirements.txt
   ```

4. **Setup project directories**
   ```bash
   make setup
   ```

## 🔄 Complete Workflow

Follow this step-by-step guide to go from raw data to a working prediction API.

### Step 1️⃣: Get the Data

Download the Titanic dataset from [Kaggle](https://www.kaggle.com/c/titanic/data) and place it in the `data/` directory:

```bash
# Create data directory structure
mkdir -p data/raw data/processed

# Download dataset manually from Kaggle or use Kaggle CLI
# Place train.csv in data/raw/
```

**Expected files:**
- `data/raw/train.csv` - Raw Titanic training data

### Step 2️⃣: Exploratory Data Analysis (EDA)

Run the Jupyter notebook to explore, visualize, and understand the dataset:

```bash
# Start Jupyter notebook
make notebook
# or
jupyter notebook notebooks/eda.ipynb
```

**What happens in EDA:**
- 📊 Load and inspect the dataset
- 🔍 Analyze missing values (Age, Cabin, Embarked)
- 📈 Visualize survival patterns by gender, class, age, fare
- 🏗️ Engineer new features (Title, FamilySize, IsAlone)
- 🧹 Clean the data and save to `data/titanic_cleaned.csv`

**Output:**
- `data/titanic_cleaned.csv` - Cleaned dataset ready for training

### Step 3️⃣: Train the Model

Train multiple ML models and select the best performer:

```bash
# Run the training pipeline
make train
# or
python scripts/train_model.py
```

**What happens during training:**
1. 📥 **Load Data**: Read `data/titanic_cleaned.csv`
2. 🛠️ **Feature Engineering**:
   - Extract titles from names (Mr., Mrs., Miss., Master, Rare)
   - Create FamilySize = SibSp + Parch + 1
   - Create IsAlone binary feature
   - Create age and fare bins
3. ⚙️ **Preprocessing**:
   - Handle missing values (imputation)
   - Encode categorical features (LabelEncoder)
   - Scale numerical features (StandardScaler)
4. 🤖 **Train Models**:
   - Random Forest Classifier
   - Gradient Boosting Classifier
   - Logistic Regression
   - Support Vector Machine (SVM)
5. 🏆 **Select Best Model**: Based on cross-validation scores
6. 📊 **Evaluate**: Test accuracy, precision, recall, F1, ROC-AUC
7. 💾 **Save Artifacts**:
   - `models/best_model.pkl` - Best trained model
   - `models/preprocessor.pkl` - Preprocessing pipeline
   - `models/evaluation/` - Evaluation results (confusion matrix, ROC curve, feature importance)

**Output:**
```
models/
├── best_model.pkl                          # ⭐ Best model
├── preprocessor.pkl                        # Preprocessor
├── randomforest_model.pkl                  # Individual models
├── gradientboosting_model.pkl
├── logisticregression_model.pkl
├── svc_model.pkl
└── evaluation/
    ├── confusion_matrix.png
    ├── roc_curve.png
    ├── feature_importance.png
    └── feature_importance.csv
```

### Step 4️⃣: Run the API

Start the FastAPI server to serve predictions:

```bash
# Start the API server
make serve
# or
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**API will be available at:**
- 🏠 **Base URL**: http://localhost:8000
- 📚 **Interactive Docs**: http://localhost:8000/docs
- 📖 **ReDoc**: http://localhost:8000/redoc

### Step 5️⃣: Make Predictions

Use the API to make predictions via multiple methods:

#### Method 1: Interactive Swagger UI

1. Open http://localhost:8000/docs in your browser
2. Try the `/api/v1/predict` endpoint
3. Click "Try it out" and input passenger data
4. Click "Execute" to get predictions

#### Method 2: cURL

```bash
# Health check
curl -X GET "http://localhost:8000/api/v1/health"

# Single prediction
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Pclass": 1,
    "Sex": "female",
    "Age": 29.0,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 211.34,
    "Embarked": "S"
  }'

# Expected response:
# {
#   "survived": 1,
#   "survival_probability": 0.95,
#   "confidence": "High",
#   "message": "Prediction: Survived (95% confidence)"
# }
```

#### Method 3: Python Requests

```python
import requests

url = "http://localhost:8000/api/v1/predict"
passenger = {
    "Pclass": 3,
    "Sex": "male",
    "Age": 22.0,
    "SibSp": 1,
    "Parch": 0,
    "Fare": 7.25,
    "Embarked": "S"
}

response = requests.post(url, json=passenger)
print(response.json())
```

### 🎯 Quick Start (All-in-One)

Want to run everything at once? Use this command:

```bash
# Install dependencies, train model, and start API
make all

# Or manually:
pip install -r requirements.txt
python scripts/train_model.py
uvicorn app.main:app --reload
```

### 📋 Workflow Summary

```mermaid
graph LR
    A[Raw Data] --> B[EDA Notebook]
    B --> C[Cleaned Data]
    C --> D[Training Pipeline]
    D --> E[Trained Model]
    E --> F[FastAPI Server]
    F --> G[Predictions]
```

**File Flow:**
```
data/raw/train.csv 
  → notebooks/eda.ipynb 
  → data/titanic_cleaned.csv 
  → scripts/train_model.py 
  → models/best_model.pkl + preprocessor.pkl 
  → app/main.py 
  → API Predictions 🎉
```

## 📊 Usage

### 1. Explore the Data (EDA)

Run the Jupyter notebook to explore the dataset:

```bash
make notebook
# or
jupyter notebook notebooks/eda.ipynb
```

### 2. Train the Model

Train all models and select the best one:

```bash
make train
# or
python scripts/train_model.py
```

This will:
- Load and preprocess data
- Engineer features (Title, FamilySize, IsAlone, etc.)
- Train multiple ML models
- Evaluate and select the best model
- Save models and evaluation results

### 3. Run the API

Start the FastAPI server:

```bash
make serve
# or
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:
- **API**: http://localhost:8000
- **Interactive Docs (Swagger)**: http://localhost:8000/docs
- **Alternative Docs (ReDoc)**: http://localhost:8000/redoc

## 🔌 API Documentation

### Endpoints

#### 1. Health Check
```http
GET /api/v1/health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_type": "RandomForestClassifier",
  "version": "1.0.0"
}
```

#### 2. Single Prediction
```http
POST /api/v1/predict
```

**Request Body:**
```json
{
  "Pclass": 3,
  "Sex": "male",
  "Age": 22.0,
  "SibSp": 1,
  "Parch": 0,
  "Fare": 7.25,
  "Embarked": "S"
}
```

**Response:**
```json
{
  "survived": 0,
  "survival_probability": 0.15,
  "confidence": "High",
  "message": "Prediction: Not Survived (85% confidence)"
}
```

#### 3. Batch Prediction
```http
POST /api/v1/predict/batch
```

**Request Body:**
```json
{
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
```

**Response:**
```json
{
  "predictions": [...],
  "total_passengers": 2,
  "survived_count": 1,
  "not_survived_count": 1,
  "average_survival_probability": 0.575
}
```

### API Testing with cURL

```bash
# Health check
curl -X GET "http://localhost:8000/api/v1/health"

# Single prediction
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Pclass": 1,
    "Sex": "female",
    "Age": 29.0,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 211.34,
    "Embarked": "S"
  }'
```

## 🧪 Testing

Run all tests:

```bash
make test
# or
pytest tests/ -v --cov=app --cov=src
```

Run specific test files:

```bash
pytest tests/test_api.py -v
pytest tests/test_preprocessing.py -v
```

## 🐳 Docker Deployment

### Build and run with Docker Compose

```bash
# Build image
make docker-build

# Start containers
make docker-up

# View logs
make docker-logs

# Stop containers
make docker-down
```

### Manual Docker commands

```bash
# Build
docker build -t titanic-api .

# Run
docker run -p 8000:8000 -v $(pwd)/models:/app/models titanic-api

# Check health
docker ps
```

## 📈 Model Training

### Training Pipeline

The training script (`scripts/train_model.py`) performs:

1. **Data Loading**: Load cleaned dataset
2. **Feature Engineering**: 
   - Extract titles from names (Mr., Mrs., Miss., Master, Rare)
   - Create FamilySize (SibSp + Parch + 1)
   - Create IsAlone binary feature
   - Create age and fare bins
3. **Preprocessing**:
   - Handle missing values
   - Encode categorical features
   - Scale numerical features
4. **Model Training**:
   - Train multiple algorithms
   - Hyperparameter tuning (optional with GridSearchCV)
   - Cross-validation
5. **Model Selection**: Select best model based on CV score
6. **Evaluation**:
   - Calculate metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
   - Generate confusion matrix
   - Plot ROC curve
   - Feature importance analysis

### Evaluation Results

After training, evaluation results are saved to `models/evaluation/`:
- `confusion_matrix.png`
- `roc_curve.png`
- `feature_importance.png`
- `feature_importance.csv`

## 🔧 Makefile Commands

```bash
make help           # Show all available commands
make install        # Install dependencies
make train          # Train the model
make serve          # Run API server
make test           # Run tests
make lint           # Run code quality checks
make format         # Format code with black
make docker-build   # Build Docker image
make docker-up      # Start Docker containers
make docker-down    # Stop Docker containers
make clean          # Clean temporary files
make notebook       # Start Jupyter notebook
make setup          # Initial project setup
make all            # Install, train, and serve
```

## 📊 Key Findings from EDA

1. **Gender**: Females had ~74% survival rate vs ~19% for males
2. **Passenger Class**: 1st class had highest survival rates
3. **Age**: Children had higher survival rates
4. **Family Size**: Small families (2-4 members) had better survival
5. **Fare**: Higher fares correlated with higher survival
6. **Embarked**: Cherbourg passengers had higher survival rates

## 🏆 Model Performance

Best Model: **Random Forest Classifier**

- **Accuracy**: ~82%
- **Precision**: ~80%
- **Recall**: ~75%
- **F1-Score**: ~77%
- **ROC-AUC**: ~85%

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

Your Name - [Your Email]

## 🙏 Acknowledgments

- Titanic dataset from [Kaggle](https://www.kaggle.com/c/titanic)
- FastAPI framework
- scikit-learn library
- The open-source community

---

Made with ❤️ for ML and API development

