@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title 콜로니 카운터 바로가기 만들기

where pythonw >nul 2>nul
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

rem 바로가기에는 이 폴더의 위치가 들어가므로 PC마다 새로 만듭니다.
powershell -NoProfile -Command "$folder = (Get-Location).Path; $link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $folder '콜로니 카운터.lnk')); $link.TargetPath = (Get-Command pythonw).Source; $link.Arguments = [char]34 + (Join-Path $folder '콜로니카운터.pyw') + [char]34; $link.WorkingDirectory = $folder; $link.IconLocation = (Join-Path $folder '콜로니카운터.ico') + ',0'; $link.Description = '효모 콜로니 자동 계수'; $link.Save()"
if errorlevel 1 (
    echo 바로가기를 만들지 못했습니다.
    pause
    exit /b 1
)

echo "콜로니 카운터" 바로가기를 이 폴더에 만들었습니다. 바탕화면에 복사해서 써도 됩니다.
pause
