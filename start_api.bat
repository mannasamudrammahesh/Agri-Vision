@echo off
echo Starting Agri-Vision API Server...
echo.

if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
) else (
    echo Warning: Virtual environment not found
    echo Using system Python...
)

echo.
echo API Server running on http://localhost:5000
echo Keep this window open!
echo Press Ctrl+C to stop the server
echo.

python backend\api.py

pause
