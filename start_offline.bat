@echo off
REM Ξεκινά το Smart Factory Twin χωρίς internet. Χρειάζεται μόνο Python.
cd /d "%~dp0docs"
start "" http://localhost:8611/index.html?q=rtx
python -m http.server 8611
