@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.13 -m venv .venv
  if errorlevel 1 (
    echo Instala Python 3.13 desde python.org y vuelve a abrir este archivo.
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo No se pudieron instalar las librerias. Revisa tu conexion.
  pause
  exit /b 1
)
if not exist "modelo_riesgo.pkl" (
  ".venv\Scripts\python.exe" entrenar.py
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
