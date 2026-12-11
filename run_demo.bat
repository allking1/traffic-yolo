@echo off
REM Mo giao dien demo (Windows). Bam dup file nay.
REM Can: da tao moi truong conda "traffic-yolo" (xem docs\team_setup.md).
cd /d "%~dp0"
set DEMO_OPEN=1

where conda >nul 2>nul
if %errorlevel%==0 (
    call conda activate traffic-yolo
) else if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" (
    call "%USERPROFILE%\miniconda3\Scripts\activate.bat" traffic-yolo
) else if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" (
    call "%USERPROFILE%\anaconda3\Scripts\activate.bat" traffic-yolo
) else (
    echo [LOI] Khong tim thay conda. Cai Miniconda va tao moi truong theo docs\team_setup.md
    pause
    exit /b 1
)
if errorlevel 1 (
    echo [LOI] Chua co moi truong traffic-yolo: conda env create -f environment.yml
    pause
    exit /b 1
)

echo.
echo  Dang mo giao dien... trinh duyet se tu mo http://127.0.0.1:7860
echo  Giu cua so nay mo trong luc dung. Bam Ctrl+C de tat.
echo.
python -X utf8 app\demo.py
pause
