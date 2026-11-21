@echo off
REM Launch annotation-station: FastAPI backend + Vite frontend, then open the UI.
REM Paths are resolved relative to this script, so the repository can live
REM anywhere. Override VENV or NPM below only if your setup differs from the
REM one described in INSTALL.md.

setlocal
set ROOT=%~dp0
set BACKEND=%ROOT%backend
set FRONTEND=%ROOT%frontend

REM Python environment. Set VENV to point at it directly, or set CONDA_ENV to
REM the name of a conda environment. Without either, the script looks for the
REM .venv that INSTALL.md creates, at the repository root or inside backend\.
if "%CONDA_ENV%"=="" set CONDA_ENV=detector_copas

if "%VENV%"=="" (
    for %%D in (
        "%USERPROFILE%\anaconda3\envs\%CONDA_ENV%"
        "%USERPROFILE%\miniconda3\envs\%CONDA_ENV%"
        "%ROOT%.venv"
        "%BACKEND%\.venv"
    ) do if not defined VENV if exist "%%~D\Scripts\uvicorn.exe" set VENV=%%~D
)
if "%VENV%"=="" set VENV=%ROOT%.venv
set UVICORN=%VENV%\Scripts\uvicorn.exe

REM Node. A conda environment often carries its own copy, which is not on PATH
REM when this script is launched by double-clicking. Prefer that one, then PATH.
if "%NPM%"=="" if exist "%VENV%\npm.cmd" set NPM=%VENV%\npm.cmd
if "%NPM%"=="" set NPM=npm.cmd

if not exist "%UVICORN%" (
    echo.
    echo ERROR: uvicorn not found at "%UVICORN%".
    echo Looked for conda env "%CONDA_ENV%", "%ROOT%.venv" and "%BACKEND%\.venv".
    echo Set VENV or CONDA_ENV to point at the right one, or create it:
    echo     python -m venv .venv
    echo     .venv\Scripts\activate
    echo     cd backend ^&^& pip install -e ".[dev]"
    echo See INSTALL.md for the full sequence.
    echo.
    pause
    exit /b 1
)

if exist "%NPM%" goto npm_ok
where "%NPM%" >nul 2>&1
if not errorlevel 1 goto npm_ok
echo.
echo ERROR: npm not found ^("%NPM%"^). Install Node.js 18 or newer,
echo or set NPM to its full path before running this script.
echo.
pause
exit /b 1
:npm_ok

REM npm.cmd finds node next to itself, but the vite shim it spawns resolves
REM "node" through PATH. Put node's directory there so the frontend can start.
for %%I in ("%NPM%") do set "NODEDIR=%%~dpI"
if exist "%NODEDIR%node.exe" set "PATH=%NODEDIR%;%PATH%"

echo Starting annotation-station...

start "annotation-station - Backend" cmd /k "set KMP_DUPLICATE_LIB_OK=TRUE && cd /d %BACKEND% && "%UVICORN%" app.main:app --host 127.0.0.1 --port 8000 --reload"

start "annotation-station - Frontend" cmd /k "cd /d %FRONTEND% && "%NPM%" run dev"

echo Waiting for the backend to load SAM (this takes 10-30 s on first start)...
:wait_backend
timeout /t 2 /nobreak >nul
curl -s http://localhost:8000/api/health >nul 2>&1
if errorlevel 1 goto wait_backend

echo Waiting for the frontend...
:wait_frontend
timeout /t 2 /nobreak >nul
curl -s http://localhost:5173 >nul 2>&1
if errorlevel 1 goto wait_frontend

echo Ready. Opening the browser...
start http://localhost:5173
endlocal
