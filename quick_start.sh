#!/bin/bash
# Quick Start Script for KrishiDrishti AI

echo "============================================"
echo "  KrishiDrishti AI - Quick Start Setup"
echo "============================================"
echo ""

# Check Python version
echo "[1/6] Checking Python version..."
python_version=$(python3 --version 2>&1 | grep -Po '(?<=Python )(.+)')
if [[ -z "$python_version" ]]; then
    echo "❌ Python 3.10+ not found. Please install Python first."
    exit 1
fi
echo "✓ Found Python $python_version"
echo ""

# Create virtual environment
echo "[2/6] Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi
echo ""

# Activate virtual environment
echo "[3/6] Activating virtual environment..."
source venv/bin/activate
echo "✓ Virtual environment activated"
echo ""

# Install dependencies
echo "[4/6] Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt
echo "✓ Dependencies installed"
echo ""

# Create necessary directories
echo "[5/6] Creating project directories..."
mkdir -p data/{raw,train,val,test}
mkdir -p weights
mkdir -p logs
mkdir -p reports
mkdir -p feedback
echo "✓ Directories created"
echo ""

# Set up configuration
echo "[6/6] Setting up configuration..."
if [ ! -f "config.yaml" ]; then
    cat > config.yaml <<EOF
# KrishiDrishti AI Configuration
model_name: "vit_base_patch16_224"
num_classes: 15
image_size: 224
batch_size: 32
num_workers: 4
device: "cuda"  # or "cpu"

# Training
epochs_stage1: 10
epochs_stage2: 20
learning_rate_stage1: 0.0003
learning_rate_stage2_backbone: 0.00001
learning_rate_stage2_head: 0.0001

# Paths
data_dir: "./data"
model_path: "./weights/best_model.pth"
log_dir: "./logs"
report_dir: "./reports"
EOF
    echo "✓ Configuration file created"
else
    echo "✓ Configuration file already exists"
fi
echo ""

echo "============================================"
echo "  Setup Complete! 🎉"
echo "============================================"
echo ""
echo "Next steps:"
echo "1. Prepare your dataset in data/train, data/val, data/test"
echo "2. Start training: python training/train.py"
echo "3. Launch UI: streamlit run frontend/app.py"
echo "4. Start API: uvicorn backend.main:app --reload"
echo ""
echo "For more information, see README.md"
echo ""
