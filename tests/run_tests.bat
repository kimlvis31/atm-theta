@echo off
"%~dp0..\.venv\Scripts\python.exe" "%~dp0run_tests.py"
exit /b %errorlevel%
