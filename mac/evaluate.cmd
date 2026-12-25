@echo off
rem Evaluate one ticker with the Mac JARVIS evaluate_stock on this PC.
rem   mac\evaluate.cmd TICKER [BANKROLL] [PROFILE]
rem Research only. See mac\win_run.py for what it loads and what it refuses.
setlocal
set PYTHONIOENCODING=utf-8
"C:\Users\you\jarvis\.venv\Scripts\python.exe" "%~dp0win_run.py" evaluate_stock %*
