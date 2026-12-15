@echo off
REM Keep this file pure ASCII (see chat.bat for the full explanation).
REM chcp 65001 and PYTHONIOENCODING must stay together.
REM
REM Why the interpreter is called by absolute path:
REM   double-clicking a .bat does NOT inherit any activated conda env,
REM   so a bare "uvicorn" here would fail with
REM   "'uvicorn' is not recognized as an internal or external command".
REM   Calling python.exe -m uvicorn works without PATH or activation.
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"

set PY="D:\Anaconda3\envs\ai\python.exe"
if not exist %PY% set PY=python

echo Starting the HTTP service on http://127.0.0.1:8000
echo   Swagger UI : http://127.0.0.1:8000/docs
echo   Health     : http://127.0.0.1:8000/health
echo   Stop       : Ctrl+C
echo.
echo NOTE: this window does not accept typed questions.
echo       Use the Swagger UI above, or run chat.bat for the CLI.
echo.

%PY% -m uvicorn api:app --port 8000
echo.
echo [server stopped] press any key to close
pause >nul
