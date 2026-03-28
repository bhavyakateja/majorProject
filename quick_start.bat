@echo off
REM Quick Start Script for KrishiDrishti AI (Windows)

echo ============================================
echo   KrishiDrishti AI - Quick Start Setup
echo ============================================
echo.

REM Check Python version
echo [1/6] Checking Python version...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo X Python 3.10+ not found. Please install Python first.
    exit /b 1
)
for /f "tokens=2" %%i in ('python --version 2^>^&1') do set python_version=%%i
echo √ Found Python %python_version%
echo.

REM Create virtual environment
echo [2/6] Creating virtual environment...
if not exist "venv" (
    python -m venv venv
    echo √ Virtual environment created
) else (
    echo √ Virtual environment already exists
)
echo.

REM Activate virtual environment
echo [3/6] Activating virtual environment...
call venv\Scripts\activate.bat
echo √ Virtual environment activated
echo.

REM Install dependencies
echo [4/6] Installing dependencies...
python -m pip install --upgrade pip
pip install -r requirements.txt
echo √ Dependencies installed
echo.

REM Create necessary directories
echo [5/6] Creating project directories...
if not exist "data\raw" mkdir data\raw
if not exist "data\train" mkdir data\train
if not exist "data\val" mkdir data\val
if not exist "data\test" mkdir data\test
if not exist "weights" mkdir weights
if not exist "logs" mkdir logs
if not exist "reports" mkdir reports
if not exist "feedback" mkdir feedback
echo √ Directories created
echo.

REM Set up configuration
echo [6/6] Setting up configuration...
if not exist "config.yaml" (
    (
        echo # KrishiDrishti AI Configuration
        echo model_name: "vit_base_patch16_224"
        echo num_classes: 15
        echo image_size: 224
        echo batch_size: 32
        echo num_workers: 4
        echo device: "cuda"  # or "cpu"
        echo.
        echo # Training
        echo epochs_stage1: 10
        echo epochs_stage2: 20
        echo learning_rate_stage1: 0.0003
        echo learning_rate_stage2_backbone: 0.00001
        echo learning_rate_stage2_head: 0.0001
        echo.
        echo # Paths
        echo data_dir: "./data"
        echo model_path: "./weights/best_model.pth"
        echo log_dir: "./logs"
        echo report_dir: "./reports"
    ) > config.yaml
    echo √ Configuration file created
) else (
    echo √ Configuration file already exists
)
echo.

echo ============================================
echo   Setup Complete! 
echo ============================================
echo.
echo Next steps:
echo 1. Prepare your dataset in data\train, data\val, data\test
echo 2. Start training: python training\train.py
echo 3. Launch UI: streamlit run frontend\app.py
echo 4. Start API: uvicorn backend.main:app --reload
echo.
echo For more information, see README.md
echo.
pause
