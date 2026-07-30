@echo off
setlocal
echo Installing Dimo for Codex on Windows...
echo.
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1"
set "DIMO_EXIT=%ERRORLEVEL%"
echo.
if not "%DIMO_EXIT%"=="0" echo Installation failed with exit code %DIMO_EXIT%.
pause
exit /b %DIMO_EXIT%
