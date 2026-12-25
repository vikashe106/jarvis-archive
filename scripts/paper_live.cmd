@echo off
rem JARVIS web app at http://127.0.0.1:8765 (local only): live books, market, news, backtests, chat. Runs until logoff.
setlocal
set JARVIS=C:\Users\you\jarvis
set CODE=%~dp0..
set PYTHONPATH=%CODE%
set PYTHONIOENCODING=utf-8
set JARVIS_DATA_ROOT=%JARVIS%\data
if not exist "%JARVIS%\data\paper\logs" mkdir "%JARVIS%\data\paper\logs"
rem Tasks start in system32; the Webull SDK writes its own log file to the CWD.
if not exist "%JARVIS%\data\paper\logs\sdk-live" mkdir "%JARVIS%\data\paper\logs\sdk-live"
rem Own folder per job: the SDK rotates its log file, and jobs sharing one file collide.
cd /d "%JARVIS%\data\paper\logs\sdk-live"
"%JARVIS%\.venv\Scripts\python.exe" "%CODE%\scripts\paper_live.py" --data-root "%JARVIS%\data" --env-file "%JARVIS%\.env" --market-token-dir "%JARVIS%\conf" >> "%JARVIS%\data\paper\logs\live.txt" 2>&1
