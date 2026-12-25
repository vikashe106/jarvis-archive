@echo off
rem Fridays after the close: weekly review of every paper book (feedback loop).
rem May pause a book's new entries on a pre-set failure line; never changes a strategy.
setlocal
set JARVIS=C:\Users\you\jarvis
set CODE=%~dp0..
set PYTHONPATH=%CODE%
set PYTHONIOENCODING=utf-8
set JARVIS_DATA_ROOT=%JARVIS%\data
if not exist "%JARVIS%\data\paper\logs" mkdir "%JARVIS%\data\paper\logs"
cd /d "%JARVIS%\data\paper\logs"
"%JARVIS%\.venv\Scripts\python.exe" "%CODE%\scripts\paper_review.py" --data-root "%JARVIS%\data" >> "%JARVIS%\data\paper\logs\review.txt" 2>&1
