@echo off
cd /d "%~dp0"
echo Current directory: %CD%
echo.

echo Checking for required files...
if not exist "requirements.txt" (
    echo ERROR: requirements.txt not found!
    pause
    exit /b 1
)
if not exist "train.py" (
    echo ERROR: train.py not found!
    pause
    exit /b 1
)
if not exist "predict.py" (
    echo ERROR: predict.py not found!
    pause
    exit /b 1
)
if not exist "data" (
    echo ERROR: data folder not found!
    pause
    exit /b 1
)
echo All required files found!
echo.

echo Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment
    pause
    exit /b 1
)

echo Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)

echo Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo Training model...
python train.py --data data/ --model-out model/
if errorlevel 1 (
    echo ERROR: Training failed
    pause
    exit /b 1
)

echo.
echo Making predictions...
python predict.py --data data/ --model-in model/ > predictions.txt
if errorlevel 1 (
    echo ERROR: Prediction failed
    pause
    exit /b 1
)

echo.
echo ========================================
echo SUCCESS! Check predictions.txt
echo ========================================
pause