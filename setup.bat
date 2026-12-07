@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo  Template Matching - Kurulum
echo ============================================================
echo.

rem ---------------------------------------------------------------
rem 1) Uygun Python'u bul (3.10 - 3.13)
rem ---------------------------------------------------------------
set "PY="
for %%V in (3.12 3.13 3.11 3.10) do call :try_py "py -%%V"
if not defined PY call :try_py "python"
if not defined PY call :try_py "python3"
if defined PY goto :python_ok

echo [HATA] Python 3.10, 3.11, 3.12 veya 3.13 bulunamadi.
python --version 2>nul && echo        Bulunan surum desteklenmiyor.
echo        python.org adresinden Python 3.12 kurun ve kurulumda
echo        "Add python.exe to PATH" secenegini isaretleyin.
goto :fail

:python_ok
for /f "delims=" %%I in ('%PY% -c "import sys; print(sys.version.split()[0])"') do set "PYVER=%%I"
echo [1/4] Python bulundu: %PYVER%

rem ---------------------------------------------------------------
rem 2) Sanal ortam (.venv) - baska bilgisayardan kopyalandiysa bozuktur, yeniden olustur
rem ---------------------------------------------------------------
if not exist ".venv\Scripts\python.exe" goto :create_venv
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>nul
if not errorlevel 1 goto :venv_ok
echo        Mevcut .venv calismiyor (baska bilgisayardan kopyalanmis olabilir); yeniden olusturuluyor...
rmdir /s /q ".venv"

:create_venv
echo [2/4] Sanal ortam olusturuluyor...
%PY% -m venv .venv
if errorlevel 1 (
    echo [HATA] Sanal ortam olusturulamadi.
    goto :fail
)
goto :install

:venv_ok
echo [2/4] Sanal ortam zaten var.

rem ---------------------------------------------------------------
rem 3) Bagimliliklar: once internetten, olmazsa wheels\ klasorunden (internetsiz)
rem ---------------------------------------------------------------
:install
set "VPY=.venv\Scripts\python.exe"
if "%SETUP_OFFLINE%"=="1" goto :offline
echo [3/4] Bagimliliklar internetten kuruluyor...
"%VPY%" -m pip install --disable-pip-version-check --timeout 15 --retries 1 -q -r requirements.txt -r requirements-dev.txt
if not errorlevel 1 goto :installed
echo        Internetten kurulamadi; wheels\ klasorunden internetsiz kurulum deneniyor...

:offline
if not exist "wheels" (
    echo [HATA] Internet yok ve wheels\ klasoru bulunamadi.
    goto :fail
)
echo [3/4] Bagimliliklar wheels\ klasorunden kuruluyor (internetsiz)...
"%VPY%" -m pip install --disable-pip-version-check --no-index --find-links wheels -q -r requirements.txt -r requirements-dev.txt
if errorlevel 1 (
    echo [HATA] Internetsiz kurulum basarisiz. Python surumunuz: %PYVER%
    goto :fail
)

:installed
"%VPY%" -c "import cv2, numpy, pandas, matplotlib; from importlib.metadata import version as v; print('       OpenCV', cv2.__version__, '- NumPy', numpy.__version__, '- Streamlit', v('streamlit'), '- cropper', v('streamlit-cropper'))"
if errorlevel 1 (
    echo [HATA] Kurulum dogrulanamadi.
    goto :fail
)

rem ---------------------------------------------------------------
rem 4) Ornek goruntuler (projede hazir gelir; eksikse uretilir)
rem ---------------------------------------------------------------
if exist "data\samples\1_tekil_sahne.png" (
    echo [4/4] Ornek goruntuler hazir.
) else (
    echo [4/4] Ornek goruntuler uretiliyor...
    "%VPY%" scripts\generate_samples.py
)

echo.
echo KURULUM TAMAMLANDI. Demoyu baslatmak icin run_demo.bat dosyasini calistirin.
if not "%NOPAUSE%"=="1" pause
exit /b 0

:fail
echo.
echo KURULUM BASARISIZ.
if not "%NOPAUSE%"=="1" pause
exit /b 1

rem Verilen komut 3.10-3.13 arasi bir Python ise PY degiskenine ata
:try_py
if defined PY exit /b 0
%~1 -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=%~1"
exit /b 0
