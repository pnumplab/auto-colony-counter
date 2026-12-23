@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Auto Colony Counter

set "PORT=8501"
set "URL=http://127.0.0.1:%PORT%"

python --version >nul 2>nul
if errorlevel 1 (
    echo Python을 찾을 수 없습니다. python.org 에서 설치한 뒤 다시 실행해 주세요.
    pause
    exit /b 1
)

python -c "import streamlit, cv2, numpy" >nul 2>nul
if errorlevel 1 (
    echo 필요한 패키지를 설치합니다. 처음 한 번만 몇 분 걸립니다.
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo 패키지 설치에 실패했습니다. 위 메시지를 확인해 주세요.
        pause
        exit /b 1
    )
)

rem 이미 켜져 있으면 브라우저만 다시 엽니다.
powershell -NoProfile -Command "try{(New-Object Net.Sockets.TcpClient('127.0.0.1',%PORT%)).Close();exit 0}catch{exit 1}" >nul 2>nul
if not errorlevel 1 (
    if /i not "%~1"=="--no-browser" start "" "%URL%"
    exit /b 0
)

echo Auto Colony Counter를 시작합니다. 잠시 후 브라우저가 열립니다.
echo 끝내려면 이 창을 닫으세요.
echo.

rem 서버가 준비되면 브라우저를 엽니다.
if /i not "%~1"=="--no-browser" start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 120;$i++){try{(New-Object Net.Sockets.TcpClient('127.0.0.1',%PORT%)).Close();Start-Process '%URL%';break}catch{Start-Sleep -Milliseconds 500}}"

python -m streamlit run Colony_counter.py --server.headless true --server.address 127.0.0.1 --server.port %PORT% --browser.gatherUsageStats false
if errorlevel 1 pause
