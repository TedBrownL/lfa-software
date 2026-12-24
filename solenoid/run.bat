@echo off
REM Launch the solenoid control GUI without keeping a console window open.
REM Uses the casimir conda env, which lives on drive D.
cd /d "%~dp0.."
start "" "D:\MINICONDA\envs\casimir\pythonw.exe" -m solenoid.solenoid_gui
