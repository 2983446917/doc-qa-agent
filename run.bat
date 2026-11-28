@echo off
rem Dev helper: run a script with the Python that has our packages installed.
rem Temporary - uses the sibling practice venv. Before publishing you can delete this file.
set "PY=%~dp0..\agent-30d\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -X utf8 %*
