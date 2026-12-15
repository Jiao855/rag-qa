@echo off
REM Keep this file pure ASCII: cmd parses the .bat with the OEM code page,
REM so any Chinese byte in here could be mis-parsed before chcp takes effect.
REM
REM These two lines are a pair. Never keep only one:
REM   chcp 65001        -> the console talks UTF-8
REM   PYTHONIOENCODING  -> python talks UTF-8
REM Keeping only chcp leaves python encoding as GBK while the console decodes
REM as UTF-8, and every Chinese character becomes mojibake. Verified.
REM Forcing both also makes the behaviour independent of whatever UTF-8
REM settings happen to exist on this machine, which is the part that bit us.
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo Starting the chat program (NOT the HTTP server)...
echo.
"D:\Anaconda3\envs\ai\python.exe" main.py %*
echo.
echo [program exited] press any key to close
pause >nul
