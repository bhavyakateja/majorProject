"""
KrishiDrishti AI - Backend API Module

This module provides FastAPI-based REST API for the system.

Components:
- main: FastAPI application with endpoints
- schemas: Pydantic models for request/response validation
"""

from .schemas import (
    PredictionRequest,
    PredictionResponse,
    FeedbackRequest,
    FeedbackResponse,
    TreatmentRequest,
    TreatmentResponse,
    TopPrediction
)

__all__ = [
    'PredictionRequest',
    'PredictionResponse',
    'FeedbackRequest',
    'FeedbackResponse',
    'TreatmentRequest',
    'TreatmentResponse',
    'TopPrediction'
]

__version__ = '1.0.0'
