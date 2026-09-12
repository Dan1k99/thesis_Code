@echo off
title Multi-Temporal Field Index Visualizer Web App
echo ===============================================================================
echo Starting Multi-Temporal Field Index Visualizer Web GUI...
echo Creating local URL and launching default browser...
echo ===============================================================================
echo.

if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe app.py
) else (
    python app.py
)

pause
