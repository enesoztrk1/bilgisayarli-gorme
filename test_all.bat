@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "VPY=.venv\Scripts\python.exe"
if not exist "%VPY%" (
    echo [HATA] Once setup.bat dosyasini calistirin.
    if not "%NOPAUSE%"=="1" pause
    exit /b 1
)
if not exist results mkdir results
set "FAILED="

echo ============================================================
echo  [1/3] Kod kalitesi (ruff lint + format)
echo ============================================================
"%VPY%" -m ruff check .
if errorlevel 1 set "FAILED=%FAILED% [ruff-lint]"
"%VPY%" -m ruff format --check .
if errorlevel 1 set "FAILED=%FAILED% [ruff-format]"

echo.
echo ============================================================
echo  [2/3] Testler: birim, kutuphane siniri, internetsiz calisma,
echo        scriptler, web demo (AppTest), gercek tarayici (E2E)
echo ============================================================
"%VPY%" -m pytest -p no:cacheprovider --junitxml=results\pytest.xml -rs
if errorlevel 1 set "FAILED=%FAILED% [pytest]"

echo.
echo ============================================================
echo  [3/3] Dokumanlardaki test sayisini guncelle
echo ============================================================
"%VPY%" scripts\build_docs.py --no-materials
if errorlevel 1 set "FAILED=%FAILED% [build_docs]"

echo.
echo ============================================================
if defined FAILED (
    echo  BASARISIZ ADIMLAR:%FAILED%
    echo ============================================================
    if not "%NOPAUSE%"=="1" pause
    exit /b 1
)
echo  TUM TESTLER GECTI
echo ============================================================
if not "%NOPAUSE%"=="1" pause
exit /b 0
