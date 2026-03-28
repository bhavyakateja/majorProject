"""
Pydantic schemas for FastAPI
Defines request and response models
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime


class PredictionRequest(BaseModel):
    """Request model for prediction"""
    image_base64: str = Field(..., description="Base64 encoded image")
    return_attention: bool = Field(default=True, description="Whether to return attention map")
    return_all_probs: bool = Field(default=False, description="Whether to return all class probabilities")
    
    class Config:
        schema_extra = {
            "example": {
                "image_base64": "iVBORw0KGgoAAAANSUhEUg...",
                "return_attention": True,
                "return_all_probs": False
            }
        }


class TopPrediction(BaseModel):
    """Top prediction model"""
    class_name: str = Field(..., alias="class")
    confidence: float
    
    class Config:
        populate_by_name = True


class PredictionResponse(BaseModel):
    """Response model for prediction"""
    success: bool
    disease: str
    confidence: float
    is_confident: bool
    severity_level: str
    severity_score: float
    severity_description: str
    top_predictions: List[TopPrediction]
    treatment_recommendation: Dict
    inference_time: float
    attention_map_base64: Optional[str] = None
    attention_overlay_base64: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)
    
    class Config:
        schema_extra = {
            "example": {
                "success": True,
                "disease": "Tomato___Early_blight",
                "confidence": 0.95,
                "is_confident": True,
                "severity_level": "Moderate",
                "severity_score": 0.45,
                "severity_description": "Infection has spread noticeably...",
                "top_predictions": [
                    {"class": "Tomato___Early_blight", "confidence": 0.95}
                ],
                "treatment_recommendation": {},
                "inference_time": 0.234
            }
        }


class FeedbackRequest(BaseModel):
    """Request model for feedback"""
    prediction_id: Optional[str] = None
    image_id: Optional[str] = None
    predicted_disease: str
    actual_disease: Optional[str] = None
    severity_feedback: Optional[str] = None
    treatment_helpful: Optional[bool] = None
    comments: Optional[str] = None
    rating: Optional[int] = Field(None, ge=1, le=5, description="Rating from 1-5")
    
    class Config:
        schema_extra = {
            "example": {
                "predicted_disease": "Tomato___Early_blight",
                "actual_disease": "Tomato___Early_blight",
                "severity_feedback": "Accurate",
                "treatment_helpful": True,
                "comments": "Helpful recommendations",
                "rating": 5
            }
        }


class FeedbackResponse(BaseModel):
    """Response model for feedback"""
    success: bool
    message: str
    feedback_id: str
    timestamp: datetime = Field(default_factory=datetime.now)


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    model_loaded: bool
    device: str
    timestamp: datetime = Field(default_factory=datetime.now)
    version: str = "1.0.0"


class ErrorResponse(BaseModel):
    """Response model for errors"""
    success: bool = False
    error: str
    details: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)


class ModelInfoResponse(BaseModel):
    """Response model for model information"""
    num_classes: int
    class_names: List[str]
    total_parameters: int
    trainable_parameters: int
    device: str
    confidence_threshold: float
    model_architecture: str = "Vision Transformer (ViT)"


class BatchPredictionRequest(BaseModel):
    """Request model for batch prediction"""
    images_base64: List[str] = Field(..., description="List of base64 encoded images")
    return_attention: bool = Field(default=False, description="Whether to return attention maps")
    
    class Config:
        schema_extra = {
            "example": {
                "images_base64": ["iVBORw0KG...", "iVBORw0KG..."],
                "return_attention": False
            }
        }


class BatchPredictionResponse(BaseModel):
    """Response model for batch prediction"""
    success: bool
    predictions: List[PredictionResponse]
    total_images: int
    successful_predictions: int
    failed_predictions: int
    total_inference_time: float


class StatisticsResponse(BaseModel):
    """Response model for statistics"""
    total_predictions: int
    total_feedback: int
    average_confidence: float
    most_common_diseases: List[Dict[str, int]]
    severity_distribution: Dict[str, int]
    uptime: str


class TreatmentRequest(BaseModel):
    """Request model for treatment recommendation"""
    disease: str
    severity: str = Field(default="Moderate", description="Severity level: Mild, Moderate, or Severe")
    organic_only: bool = Field(default=False, description="Return only organic treatments")
    
    class Config:
        schema_extra = {
            "example": {
                "disease": "Tomato___Early_blight",
                "severity": "Moderate",
                "organic_only": False
            }
        }


class TreatmentResponse(BaseModel):
    """Response model for treatment recommendation"""
    success: bool
    disease: str
    severity: str
    primary_treatment: Dict
    precautions: List[str]
    alternative_treatments: List[str]
    preventive_measures: List[str]
    organic_alternatives: List[str]


class ExportRequest(BaseModel):
    """Request model for result export"""
    format: str = Field(default="json", description="Export format: json or pdf")
    prediction_data: Dict
    include_images: bool = Field(default=True, description="Include images in export")


class ExportResponse(BaseModel):
    """Response model for export"""
    success: bool
    format: str
    file_base64: Optional[str] = None
    filename: str
    message: str
