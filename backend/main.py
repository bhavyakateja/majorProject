"""
FastAPI Backend for KrishiDrishti AI
Plant Disease Detection API
"""

from fastapi import FastAPI, HTTPException, File, UploadFile, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import base64
import io
import numpy as np
from PIL import Image
import cv2
from datetime import datetime
import uuid
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.schemas import (
    PredictionRequest, PredictionResponse, FeedbackRequest, FeedbackResponse,
    HealthResponse, ErrorResponse, ModelInfoResponse, TreatmentRequest,
    TreatmentResponse, ExportRequest, ExportResponse, TopPrediction
)
from inference.predictor import PlantDiseasePredictor
from inference.treatment_engine import get_treatment_recommendation
from feedback.feedback_logger import FeedbackLogger


# Initialize FastAPI app
app = FastAPI(
    title="KrishiDrishti AI API",
    description="Real-Time Vision Transformer Based Crop Health Monitoring System",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
predictor = None
feedback_logger = None
start_time = datetime.now()


# Sample class names (update with actual classes)
# CLASS_NAMES = [
#     'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
#     'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 
#     'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
#     'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy',
#     'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
#     'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot',
#     'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy',
#     'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
#     'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
#     'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot',
#     'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
#     'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
#     'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 
#     'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
# ]
import json

with open("weights/class_mapping.json", "r") as f:
    mapping = json.load(f)

CLASS_NAMES = list(mapping["idx_to_class"].values())

@app.on_event("startup")
async def startup_event():
    """Initialize model and components on startup"""
    global predictor, feedback_logger
    
    print("Initializing KrishiDrishti AI Backend...")
    
    # Initialize feedback logger
    feedback_logger = FeedbackLogger(log_dir="logs/feedback")
    
    # Initialize predictor
    # For demonstration, we'll use a placeholder path
    model_path = os.getenv("MODEL_PATH", "checkpoints/final_model.pth")
    
    try:
        if not os.path.exists(model_path):
            print(f"Warning: Model file not found at {model_path}")
            print("Creating directory structure...")
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            print("Using untrained model for demonstration purposes")
        
        predictor = PlantDiseasePredictor(
            model_path=model_path,
            class_names=CLASS_NAMES,
            device='cuda'
        )
        print("Predictor initialized successfully")
    except Exception as e:
        print(f"Error initializing predictor: {e}")
        print("API will start but predictions may not work properly")


@app.get("/", tags=["General"])
async def root():
    """Root endpoint"""
    return {
        "message": "Welcome to KrishiDrishti AI API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if predictor is not None else "degraded",
        model_loaded=predictor is not None,
        device=predictor.device if predictor else "unknown"
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info():
    """Get model information"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    info = predictor.get_model_info()
    
    return ModelInfoResponse(
        num_classes=info['num_classes'],
        class_names=info['class_names'],
        total_parameters=info['total_parameters'],
        trainable_parameters=info['trainable_parameters'],
        device=info['device'],
        confidence_threshold=info['confidence_threshold']
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    """
    Predict disease from base64 encoded image
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Decode base64 image
        image_data = base64.b64decode(request.image_base64)
        image = Image.open(io.BytesIO(image_data))
        
        # Make prediction
        result = predictor.predict(
            image,
            return_attention=request.return_attention,
            return_all_probs=request.return_all_probs
        )
        
        if not result['success']:
            raise HTTPException(status_code=400, detail=result.get('error', 'Prediction failed'))
        
        # Get treatment recommendation
        treatment = get_treatment_recommendation(
            result['disease'],
            result['severity_level']
        )
        
        # Encode attention maps to base64 if available
        attention_map_base64 = None
        attention_overlay_base64 = None
        
        if request.return_attention and 'attention_overlay' in result:
            # Encode overlay
            overlay_image = Image.fromarray(result['attention_overlay'])
            buffer = io.BytesIO()
            overlay_image.save(buffer, format='PNG')
            attention_overlay_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        # Build response
        response = PredictionResponse(
            success=True,
            disease=result['disease'],
            confidence=result['confidence'],
            is_confident=result['is_confident'],
            severity_level=result['severity_level'],
            severity_score=result['severity_score'],
            severity_description=result['severity_description'],
            top_predictions=[
                TopPrediction(**{"class": p['class'], "confidence": p['confidence']}) 
                for p in result['top_predictions']
            ],
            treatment_recommendation=treatment,
            inference_time=result['inference_time'],
            attention_overlay_base64=attention_overlay_base64
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict/upload", response_model=PredictionResponse, tags=["Prediction"])
async def predict_upload(file: UploadFile = File(...)):
    """
    Predict disease from uploaded image file
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Make prediction
        result = predictor.predict(image, return_attention=True)
        
        if not result['success']:
            raise HTTPException(status_code=400, detail=result.get('error', 'Prediction failed'))
        
        # Get treatment recommendation
        treatment = get_treatment_recommendation(
            result['disease'],
            result['severity_level']
        )
        
        # Encode attention overlay
        attention_overlay_base64 = None
        if 'attention_overlay' in result:
            overlay_image = Image.fromarray(result['attention_overlay'])
            buffer = io.BytesIO()
            overlay_image.save(buffer, format='PNG')
            attention_overlay_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        # Build response
        response = PredictionResponse(
            success=True,
            disease=result['disease'],
            confidence=result['confidence'],
            is_confident=result['is_confident'],
            severity_level=result['severity_level'],
            severity_score=result['severity_score'],
            severity_description=result['severity_description'],
            top_predictions=[
                TopPrediction(**{"class": p['class'], "confidence": p['confidence']}) 
                for p in result['top_predictions']
            ],
            treatment_recommendation=treatment,
            inference_time=result['inference_time'],
            attention_overlay_base64=attention_overlay_base64
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/feedback", response_model=FeedbackResponse, tags=["Feedback"])
async def submit_feedback(feedback: FeedbackRequest):
    """
    Submit feedback for a prediction
    """
    if feedback_logger is None:
        raise HTTPException(status_code=503, detail="Feedback system not initialized")
    
    try:
        # Generate feedback ID
        feedback_id = str(uuid.uuid4())
        
        # Log feedback
        feedback_data = feedback.dict()
        feedback_data['feedback_id'] = feedback_id
        feedback_data['timestamp'] = datetime.now().isoformat()
        
        feedback_logger.log_feedback(feedback_data)
        
        return FeedbackResponse(
            success=True,
            message="Feedback submitted successfully",
            feedback_id=feedback_id
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Feedback submission error: {str(e)}")


@app.post("/treatment", response_model=TreatmentResponse, tags=["Treatment"])
async def get_treatment(request: TreatmentRequest):
    """
    Get treatment recommendation for a disease
    """
    try:
        treatment = get_treatment_recommendation(
            request.disease,
            request.severity,
            request.organic_only
        )
        
        return TreatmentResponse(
            success=True,
            disease=request.disease,
            severity=request.severity,
            primary_treatment=treatment['primary_treatment'],
            precautions=treatment['precautions'],
            alternative_treatments=treatment['alternative_treatments'],
            preventive_measures=treatment['preventive_measures'],
            organic_alternatives=treatment.get('organic_alternatives', [])
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Treatment retrieval error: {str(e)}")


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler"""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            details=str(exc)
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """General exception handler"""
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            details=str(exc)
        ).dict()
    )


if __name__ == "__main__":
    # Run the API
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
