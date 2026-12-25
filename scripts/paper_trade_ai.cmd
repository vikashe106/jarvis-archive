@echo off
rem Every 15 min, 5 min after APEX: the AI/semiconductor comparison sleeve. Same runner,
rem rules and gates as APEX; only the selection differs (a fixed basket). Its own sandbox
rem account (INDIVIDUAL_MARGIN); state in data\paper\sleeves\ai. Paper account ONLY.
setlocal
set JARVIS=C:\Users\you\jarvis
set CODE=%~dp0..
set PYTHONPATH=%CODE%
set PYTHONIOENCODING=utf-8
set JARVIS_DATA_ROOT=%JARVIS%\data
for /f %%d in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd"') do set D=%%d
if not exist "%JARVIS%\data\paper\logs" mkdir "%JARVIS%\data\paper\logs"
if not exist "%JARVIS%\data\paper\logs\sdk-ai" mkdir "%JARVIS%\data\paper\logs\sdk-ai"
rem Own folder per job: the SDK rotates its log file, and jobs sharing one file collide.
cd /d "%JARVIS%\data\paper\logs\sdk-ai"
"%JARVIS%\.venv\Scripts\python.exe" "%CODE%\scripts\run_paper_apex.py" --execute --intraday --data-root "%JARVIS%\data" --env-file "%JARVIS%\.env" --market-token-dir "%JARVIS%\conf" --sleeve ai --account-class INDIVIDUAL_MARGIN --basket NVDA,AVGO,TSM,AMD,ASML,MSFT,META,GOOGL --top 8 >> "%JARVIS%\data\paper\logs\trade-ai-%D%.txt" 2>&1
