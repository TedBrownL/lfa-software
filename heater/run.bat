@echo off
REM Launch the heater control GUI.
REM Uses the casimir conda env, which lives on drive D.
cd /d "%~dp0.."
"D:\MINICONDA\envs\casimir\python.exe" -m heater.heater_gui
if errorlevel 1 pause
