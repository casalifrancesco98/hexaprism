@echo off
setlocal
cd /d "%~dp0"
echo Hexaprism 1.0 - Qwen internal study
echo First run downloads dependencies and Qwen 1.5B, about 0.99 GB for the weights.
echo Questions are processed locally.
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "ENV=.hexaprism42\Scripts\python.exe"
if exist "%ENV%" goto deps
if exist "%USERPROFILE%\anaconda3\python.exe" (
  "%USERPROFILE%\anaconda3\python.exe" -m venv .hexaprism42
) else if exist "%ProgramData%\anaconda3\python.exe" (
  "%ProgramData%\anaconda3\python.exe" -m venv .hexaprism42
) else (
  python -m venv .hexaprism42
)
if not exist "%ENV%" py -3 -m venv .hexaprism42
if not exist "%ENV%" goto fail
:deps
"%ENV%" -c "import llama_cpp, numpy, diskcache, jinja2; assert llama_cpp.__version__=='0.3.38'" >nul 2>&1
if not errorlevel 1 goto weights
"%ENV%" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 goto fail
:weights
"%ENV%" models.py install
if errorlevel 1 goto fail
if not exist it.csv "%ENV%" -c "from protocol42 import original; original()"
if not exist it.csv echo MMMLU text unavailable. You can try your own questions.
"%ENV%" runtime.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo Launch failed. Check the message above and see README.md.
pause
exit /b 1

