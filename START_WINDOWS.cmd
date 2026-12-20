@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONPATH=%CD%\src"
set "PY=python"
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import sys; assert sys.version_info >= (3,10)" >nul 2>&1
if errorlevel 1 (
  echo Install Python 3.10 or later and try again.
  pause
  exit /b 1
)
echo Hexaprism 1.0 - Start your local server first.
echo 1. Ollama    2. OpenAI-compatible server    3. Demo without a model
choice /c 123 /n /m "Choose 1, 2 or 3 "
if errorlevel 3 goto demo
if errorlevel 2 goto openai
:ollama
set "HPBACKEND=ollama"
set "HPPORT=11434"
goto model
:openai
set "HPBACKEND=openai"
set "HPPORT=8080"
:model
set /p "HPMODEL=Installed local model name: "
set /p "HPPORT=Server port (press Enter to use %HPPORT%): "
"%PY%" -c "import os,sys; from hexaprism.cli import main; sys.argv=['hexaprism','lab','--backend',os.environ['HPBACKEND'],'--model',os.environ.get('HPMODEL',''),'--origin','http://127.0.0.1:'+os.environ['HPPORT']]; main()"
if errorlevel 1 pause
exit /b
:demo
"%PY%" -m hexaprism demo
pause
