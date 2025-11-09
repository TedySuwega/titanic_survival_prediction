"""
Titanic Survival Prediction API
Main FastAPI application
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

from app.core.config import settings
from app.core.logging_config import setup_logging
from app.api.routes import router
from app.models.ml_model import model_handler

# Setup logging
logger = setup_logging(settings.LOG_LEVEL)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events
    """
    # Startup
    logger.info("Starting Titanic Survival Prediction API...")
    
    try:
        # Load model and preprocessor
        model_handler.load_model(settings.MODEL_PATH)
        model_handler.load_preprocessor(settings.PREPROCESSOR_PATH)
        logger.info("Model and preprocessor loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        logger.warning("API starting without model - predictions will fail")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Titanic Survival Prediction API...")


# Create FastAPI application
app = FastAPI(
    title=settings.API_TITLE,
    description=settings.API_DESCRIPTION,
    version=settings.API_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix=settings.API_PREFIX)


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Titanic Survival Prediction API",
        "version": settings.API_VERSION,
        "docs": "/docs",
        "api": settings.API_PREFIX
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
