@echo off
echo.
echo ========================================
echo   Agri-Vision Quick Start Guide
echo ========================================
echo.
echo This script will help you set up and run the system.
echo.
echo STEP 1: Install Dependencies
echo ----------------------------
echo.
choice /C YN /M "Do you want to install Python dependencies"
if errorlevel 2 goto step2
if errorlevel 1 goto install

:install
echo.
echo Creating virtual environment...
python -m venv venv
if %errorlevel% neq 0 (
    echo Error: Python not found or failed to create venv
    echo Please install Python 3.8+ from python.org
    pause
    exit /b 1
)

echo Activating virtual environment...
call venv\Scripts\activate.bat

echo Installing packages (this may take 5-10 minutes)...
pip install --upgrade pip
pip install tensorflow keras flask flask-cors pillow numpy opencv-python scikit-learn matplotlib

if %errorlevel% neq 0 (
    echo Error: Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo ✓ Dependencies installed successfully!
echo.

:step2
echo.
echo STEP 2: Train the Model
echo -----------------------
echo.
echo The model needs to be trained before use.
echo This will create a synthetic dataset for demonstration.
echo Training takes ~10-15 minutes on CPU.
echo.
choice /C YN /M "Do you want to train the model now"
if errorlevel 2 goto step3
if errorlevel 1 goto train

:train
echo.
echo Training model...
call venv\Scripts\activate.bat
python backend\model\train.py

if %errorlevel% neq 0 (
    echo Error: Training failed
    pause
    exit /b 1
)

echo.
echo ✓ Model trained successfully!
echo.

:step3
echo.
echo STEP 3: Start the API Server
echo ----------------------------
echo.
echo The API server needs to run continuously.
echo It will start on http://localhost:5000
echo.
echo Press any key to start the server...
pause > nul

call venv\Scripts\activate.bat
echo.
echo Starting API server...
echo (Keep this window open)
echo.
python backend\api.py

pause
