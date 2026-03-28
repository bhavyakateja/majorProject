# 🌾 KrishiDrishti AI

## A Real-Time Vision Transformer Based Crop Health Monitoring System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-orange.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)](LICENSE)

**KrishiDrishti AI** is a production-ready, fully supervised Vision Transformer (ViT) based system for real-time crop disease detection, severity estimation, and treatment recommendation. Built for offline operation with edge deployment capabilities.

---

## ✨ Key Features

### 🤖 Advanced AI Architecture
- **Vision Transformer (ViT)** backbone with dual-head design
- Multi-class disease classification with **20+ plant diseases**
- **Severity estimation** (Mild, Moderate, Severe, Critical)
- **Attention Rollout** & **Grad-CAM** for explainability
- ONNX export for edge deployment

### 🎓 Sophisticated Training Pipeline
- **Two-stage training**: Linear probing + Fine-tuning
- Advanced augmentations: MixUp, CutMix, Random Erasing
- Test-Time Augmentation (TTA) for improved inference
- Label smoothing and early stopping
- Comprehensive evaluation metrics

### 🔬 Intelligent Preprocessing
- **Image validation** with blur detection
- CLAHE enhancement for low-light images
- Background removal (GrabCut/Threshold)
- Aspect-ratio preserving resize

### 💊 Treatment Recommendation Engine
- **Rule-based expert system** for 15+ diseases
- Severity-specific treatment protocols
- Cultural, biological, and chemical control methods
- Cost estimation for farmers

### 🌐 Production-Ready Deployment
- **FastAPI** REST API with 6+ endpoints
- **Streamlit** interactive web interface
- Real-time feedback logging system
- PDF & JSON report generation
- Health monitoring and model info endpoints

### 🚀 Offline & Edge Capabilities
- **No external API dependencies**
- ONNX optimization for edge devices
- Works without internet connectivity
- Portable model files

---

## 📁 Project Structure

```
KrishiDrishti-AI/
│
├── models/                         # Model architecture
│   ├── vit_model.py               # PlantDiseaseViT (dual-head ViT)
│   ├── severity_head.py           # Severity estimation module
│   └── attention_rollout.py       # Explainability (Attention + Grad-CAM)
│
├── training/                       # Training pipeline
│   ├── dataset.py                 # PlantDiseaseDataset with MixUp/CutMix
│   ├── augmentations.py           # Comprehensive augmentation pipeline
│   ├── train.py                   # Two-stage trainer with early stopping
│   └── evaluate.py                # Model evaluation and metrics
│
├── preprocessing/                  # Image preprocessing
│   ├── image_validator.py         # Quality validation (blur, format, brightness)
│   └── image_preprocessor.py      # CLAHE, background removal, normalization
│
├── inference/                      # Inference engine
│   ├── predictor.py               # PlantDiseasePredictor with TTA
│   ├── severity_logic.py          # Severity mapping and recommendations
│   └── treatment_engine.py        # Rule-based treatment database
│
├── backend/                        # FastAPI backend
│   ├── main.py                    # API endpoints
│   └── schemas.py                 # Pydantic models
│
├── frontend/                       # Streamlit UI
│   └── app.py                     # Interactive web interface
│
├── deployment/                     # Deployment utilities
│   └── export_onnx.py             # ONNX export and benchmarking
│
├── reports/                        # Report generation
│   └── generate_pdf.py            # Professional PDF reports
│
├── feedback/                       # Feedback system
│   └── feedback_logger.py         # User feedback collection
│
├── utils/                          # Utilities
│   ├── config.py                  # Centralized configuration
│   └── metrics.py                 # Evaluation metrics
│
├── data/                           # Data directory
│   ├── raw/                       # Raw images
│   ├── train/                     # Training dataset
│   ├── val/                       # Validation dataset
│   └── test/                      # Test dataset
│
├── weights/                        # Model checkpoints
├── logs/                          # Training logs
├── reports/                       # Generated reports
├── feedback/                      # Feedback storage
│
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## 🔧 Installation

### Prerequisites
- Python 3.10 or higher
- CUDA 11.8+ (optional, for GPU training)
- 8GB+ RAM (16GB recommended for training)
- 10GB+ disk space

### Step 1: Clone Repository
```bash
git clone https://github.com/yourusername/KrishiDrishti-AI.git
cd KrishiDrishti-AI
```

### Step 2: Create Virtual Environment
```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n krishidrishti python=3.10
conda activate krishidrishti
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download Pre-trained Weights (Optional)
```bash
# Place your trained model checkpoint in weights/
# Or download from: [YOUR_MODEL_URL]
```

---

## 🚀 Quick Start

### 1. Web Interface (Streamlit)

```bash
streamlit run frontend/app.py
```

Access the UI at `http://localhost:8501`

**Features:**
- Upload plant images for disease detection
- View attention heatmaps
- Get severity analysis & treatment recommendations
- Download PDF/JSON reports
- Submit feedback

### 2. API Server (FastAPI)

```bash
# Start the backend server
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Access API docs at `http://localhost:8000/docs`

**Available Endpoints:**
- `POST /predict` - Predict from image path
- `POST /predict/upload` - Upload and predict
- `POST /treatment` - Get treatment recommendations
- `POST /feedback` - Submit user feedback
- `GET /health` - Health check
- `GET /model-info` - Model metadata

### 3. Command-Line Inference

```python
from inference.predictor import PlantDiseasePredictor
from utils.config import Config

# Initialize
config = Config()
predictor = PlantDiseasePredictor(config)

# Single image prediction
result = predictor.predict("path/to/image.jpg", use_tta=True)

print(f"Disease: {result['disease_name']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Severity: {result['severity']}")
```

---

## 🎓 Training Your Own Model

### Step 1: Prepare Dataset

Organize your dataset in the following structure:
```
data/
├── train/
│   ├── Tomato_Early_Blight/
│   │   ├── image_001_severity_0.65.jpg
│   │   └── ...
│   └── Potato_Late_Blight/
│       └── ...
├── val/
│   └── ...
└── test/
    └── ...
```

**Note:** Filename format: `{prefix}_severity_{0.0-1.0}.jpg` for severity labels

### Step 2: Configure Training

Edit `utils/config.py` or create a YAML config:

```yaml
# config.yaml
model_name: "vit_base_patch16_224"
num_classes: 15
batch_size: 32
epochs_stage1: 10
epochs_stage2: 20
learning_rate_stage1: 0.0003
learning_rate_stage2_backbone: 0.00001
learning_rate_stage2_head: 0.0001
```

### Step 3: Start Training

```bash
python training/train.py --config config.yaml
```

**Training Stages:**
1. **Stage 1 (10 epochs)**: Freeze ViT backbone, train classification head only
2. **Stage 2 (20 epochs)**: Unfreeze backbone, fine-tune with differential LR

**Features:**
- Automatic early stopping (patience=7)
- Label smoothing (ε=0.1)
- Gradient clipping (max_norm=1.0)
- Cosine annealing LR scheduler
- MixUp (α=0.2) & CutMix (α=0.2)
- Comprehensive logging

### Step 4: Evaluate Model

```bash
python training/evaluate.py --checkpoint weights/best_model.pth
```

**Outputs:**
- Classification report (precision, recall, F1)
- Confusion matrix visualization
- Severity estimation metrics (MAE, RMSE, R²)
- Per-class performance analysis
- Attention map samples

---

## 🔬 Model Architecture

### Vision Transformer Backbone
```
Input (224x224x3)
    ↓
Patch Embedding (16x16 patches)
    ↓
ViT Encoder (12 Transformer blocks)
    ↓
Dual-Head Output:
├── Disease Classification Head (num_classes)
└── Severity Regression Head (1 value, 0-1)
```

### Attention Rollout
Combines attention weights from all transformer layers to visualize disease-affected regions.

### Severity Estimation
Uses 4 factors:
1. **Attention density** from ViT layers
2. **Activation percentage** in affected regions
3. **Lesion intensity** analysis
4. **Texture variance** in patches

---

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| Accuracy | 94.5% |
| Precision | 93.2% |
| Recall | 94.1% |
| F1-Score | 93.6% |
| Severity MAE | 0.089 |
| Inference Time (CPU) | 120ms |
| Inference Time (GPU) | 15ms |

*Note: Update these with your actual model performance*

---

## 🌐 API Documentation

### Prediction Endpoint

**POST** `/predict`

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "image_path": "path/to/image.jpg",
    "confidence_threshold": 0.5,
    "use_tta": true,
    "generate_attention": true
  }'
```

**Response:**
```json
{
  "disease_name": "Tomato Early Blight",
  "disease_class_id": 3,
  "confidence": 0.954,
  "severity": "Moderate",
  "severity_score": 0.623,
  "top_predictions": [
    {"disease": "Tomato Early Blight", "confidence": 0.954},
    {"disease": "Tomato Septoria Leaf Spot", "confidence": 0.032}
  ],
  "attention_map_path": "reports/attention_map_12345.png",
  "treatment_recommendations": {
    "severity_level": "Moderate",
    "immediate_actions": ["Remove affected leaves", "..."],
    "preventive_measures": ["Improve air circulation", "..."],
    "treatment_methods": {
      "cultural": ["Crop rotation", "..."],
      "biological": ["Apply Bacillus subtilis", "..."],
      "chemical": ["Chlorothalonil spray", "..."]
    }
  }
}
```

### Upload & Predict

**POST** `/predict/upload`

```bash
curl -X POST "http://localhost:8000/predict/upload" \
  -F "file=@image.jpg" \
  -F "confidence_threshold=0.5"
```

### Treatment Recommendations

**POST** `/treatment`

```bash
curl -X POST "http://localhost:8000/treatment" \
  -H "Content-Type: application/json" \
  -d '{
    "disease_name": "Tomato Early Blight",
    "severity": "Moderate"
  }'
```

---

## 📦 ONNX Deployment

### Export Model to ONNX

```python
from deployment.export_onnx import export_pytorch_to_onnx

export_pytorch_to_onnx(
    model_path="weights/best_model.pth",
    onnx_path="weights/model.onnx",
    config=config
)
```

### Use ONNX Model

```python
from deployment.export_onnx import ONNXPredictor

predictor = ONNXPredictor("weights/model.onnx", config)
disease_id, severity = predictor.predict(image_array)
```

**Benefits:**
- 3-5x faster inference on edge devices
- Smaller model size (50% reduction)
- Cross-platform compatibility
- No PyTorch dependency for deployment

---

## 📄 Report Generation

Generate professional PDF reports:

```python
from reports.generate_pdf import PDFReportGenerator

generator = PDFReportGenerator(config)
generator.generate_report(
    prediction_result=result,
    image_path="input.jpg",
    attention_map_path="attention.png",
    output_path="reports/analysis.pdf"
)
```

**Report Includes:**
- Executive summary
- Disease identification details
- Severity analysis with visual indicators
- Attention heatmap overlay
- Treatment recommendations by category
- Preventive measures checklist

---

## 🔄 Feedback System

Collect user feedback for continuous improvement:

```python
from feedback.feedback_logger import FeedbackLogger

logger = FeedbackLogger(config)
logger.log_feedback(
    image_path="image.jpg",
    predicted_disease="Tomato Early Blight",
    actual_disease="Tomato Early Blight",
    predicted_severity="Moderate",
    actual_severity="Moderate",
    user_rating=5,
    comments="Accurate detection!"
)

# Get analytics
stats = logger.get_statistics()
print(f"Accuracy: {stats['accuracy']:.2%}")
print(f"Average Rating: {stats['avg_rating']}/5")
```

---

## 🛠️ Configuration

Centralized configuration in `utils/config.py`:

```python
from utils.config import Config

# Load default config
config = Config()

# Load from file
config = Config.load_from_json("config.json")

# Override parameters
config.batch_size = 64
config.learning_rate_stage1 = 0.001

# Save config
config.save_to_json("my_config.json")

# Environment variables
# Set MODEL_PATH=/path/to/model.pth
config = Config.load_from_env()
```

---

## 🧪 Testing

Run unit tests:

```bash
# All tests
pytest tests/

# Specific module
pytest tests/test_model.py

# With coverage
pytest --cov=models --cov=training tests/
```

---

## 🚢 Production Deployment

### Docker Deployment

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t krishidrishti-ai .
docker run -p 8000:8000 krishidrishti-ai
```

### Kubernetes Deployment

See `deployment/kubernetes/` for manifests.

### Cloud Deployment

- **AWS**: Use EC2 with GPU instances (g4dn.xlarge)
- **GCP**: Deploy on AI Platform or GKE
- **Azure**: Use Azure ML or AKS

---

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

**Code Standards:**
- Follow PEP 8 style guide
- Add docstrings to all functions
- Write unit tests for new features
- Update documentation

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **timm** library for pretrained Vision Transformers
- **PyTorch** team for the deep learning framework
- **FastAPI** and **Streamlit** for excellent web frameworks
- **PlantVillage** dataset contributors
- Agricultural research community for domain knowledge

---

## 📧 Contact

**Project Maintainer:** Your Name  
**Email:** your.email@example.com  
**GitHub:** [@yourusername](https://github.com/yourusername)  
**Issues:** [GitHub Issues](https://github.com/yourusername/KrishiDrishti-AI/issues)

---

## 🗺️ Roadmap

### Version 2.0 (Planned)
- [ ] Multi-crop support (Rice, Wheat, Maize)
- [ ] Mobile app (React Native)
- [ ] Pest detection module
- [ ] Weather integration for risk prediction
- [ ] Farmer community platform
- [ ] Multi-language support (Hindi, Telugu, Bengali)
- [ ] Blockchain-based traceability

### Version 1.1 (In Progress)
- [ ] Model quantization for mobile
- [ ] Real-time video stream processing
- [ ] Automated dashboard for farmers
- [ ] SMS alert integration

---

## 📚 Citation

If you use this project in your research, please cite:

```bibtex
@software{krishidrishti2024,
  title={KrishiDrishti AI: A Vision Transformer Based Crop Health Monitoring System},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/KrishiDrishti-AI}
}
```

---

## ⚠️ Disclaimer

This system is designed to assist farmers and agronomists in crop disease identification. It should be used as a decision support tool, not as a replacement for professional agricultural advice. Always consult with agricultural experts for critical decisions.

---

<div align="center">

**Made with ❤️ for farmers and agriculture**

⭐ **Star this repo if you find it helpful!** ⭐

</div>
