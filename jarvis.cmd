@echo off
REM JARVIS launcher.
REM
REM Calls the virtualenv interpreter directly rather than activating it.
REM Windows blocks Activate.ps1 under the default Restricted execution policy,
REM and a blocked activation fails quietly enough that `python` then resolves
REM to the Windows Store stub -- which has none of the dependencies installed.
REM A .cmd file is not subject to that policy, so this always works.
"%~dp0.venv\Scripts\python.exe" -m jarvis.cli.main %*
