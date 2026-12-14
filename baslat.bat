@echo off
rem Satranç Koçu — Windows başlatıcı
setlocal
cd /d "%~dp0"

set "PYTHONPATH=%~dp0src"
set "PYTHONIOENCODING=utf-8"
rem torch (yalnızca eğitim) ile OpenCV aynı süreçte OpenMP çakışmasın
set "KMP_DUPLICATE_LIB_OK=TRUE"

set "PY="
where py >nul 2>nul && set "PY=py"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python bulunamadi. https://www.python.org/downloads/ adresinden kurun.
  pause
  exit /b 1
)

%PY% -c "import chesscoach" >nul 2>nul
if errorlevel 1 (
  echo Bagimliliklar eksik. Kurmak icin:
  echo   %PY% -m pip install -r requirements.txt
  pause
  exit /b 1
)

echo Satranc Kocu baslatiliyor... Tarayici acilacak.
%PY% -m chesscoach run --open
if errorlevel 1 pause
endlocal
