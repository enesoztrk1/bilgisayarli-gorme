@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" goto :need_setup
".venv\Scripts\python.exe" -c "import streamlit, cv2" >nul 2>nul
if errorlevel 1 goto :need_setup

echo ============================================================
echo  Template Matching - Canli Demo
echo ============================================================
rem Bos port secer, sunucu hazir olunca tarayiciyi acar (internet gerekmez)
".venv\Scripts\python.exe" scripts\demo_launcher.py
if not "%NOPAUSE%"=="1" pause
exit /b 0

:need_setup
echo [HATA] Kurulum eksik veya bozuk. Once setup.bat dosyasini calistirin.
if not "%NOPAUSE%"=="1" pause
exit /b 1
