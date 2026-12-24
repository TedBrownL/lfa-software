@echo off
REM Launch the heater control GUI without keeping a console window open.
REM Uses the casimir conda env, which lives on drive D.
cd /d "%~dp0.."
start "" "D:\MINICONDA\envs\casimir\pythonw.exe" -m heater.heater_gui
