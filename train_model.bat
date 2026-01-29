@echo off
echo Training Cotton Classifier Model...
echo.

if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
) else (
    echo Warning: Virtual environment not found
    echo Using system Python...
)

echo.
echo This will take 10-15 minutes on CPU
echo.

python backend\model\train.py

echo.
echo Training complete!
echo.
pause
