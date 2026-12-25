@echo off
rem Read-only: record the paper account and redraw data\paper\dashboard.html.
setlocal
set JARVIS=C:\Users\you\jarvis
set CODE=%~dp0..
set PYTHONPATH=%CODE%
set PYTHONIOENCODING=utf-8
set JARVIS_DATA_ROOT=%JARVIS%\data
for /f %%d in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd"') do set D=%%d
if not exist "%JARVIS%\data\paper\logs" mkdir "%JARVIS%\data\paper\logs"
rem Tasks start in system32; the Webull SDK writes its own log file to the CWD.
if not exist "%JARVIS%\data\paper\logs\sdk-snapshot" mkdir "%JARVIS%\data\paper\logs\sdk-snapshot"
rem Own folder per job: the SDK rotates its log file, and jobs sharing one file collide.
cd /d "%JARVIS%\data\paper\logs\sdk-snapshot"
"%JARVIS%\.venv\Scripts\python.exe" "%CODE%\scripts\paper_snapshot.py" --data-root "%JARVIS%\data" --env-file "%JARVIS%\.env" --market-token-dir "%JARVIS%\conf" >> "%JARVIS%\data\paper\logs\snapshot-%D%.txt" 2>&1
