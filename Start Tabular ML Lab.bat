@echo off
setlocal
title Tabular ML Lab
rem Tabular ML Lab - Windows starter.
rem First time: Windows SmartScreen may ask once ("More info" -> "Run anyway")
rem because this file was downloaded from the internet. Setup runs once
rem (~5 minutes), then the app opens in your browser and a "Tabular ML Lab"
rem shortcut appears on your Desktop and Start Menu for future launches.

rem Windows Explorer can run this file straight out of the zip without
rem unpacking it. It then copies it into a temporary folder under %TEMP%
rem whose name starts with "Temp" (Temp1_TabularMLLab-....zip), often without
rem the rest of the app, and that folder can vanish at any time - taking the
rem app and the shortcuts' target with it. Both cases are caught here, before
rem anything is installed. Short (8.3) names on both sides, because %TEMP% is
rem often written in short form and this file's own path is not.
rem No labels or goto: the release zip is built on Linux, so this file can
rem arrive with LF line endings, and cmd mis-finds labels in such files.
set "TML_IN_ZIP="
for %%I in ("%TEMP%") do set "TML_TEMP_SHORT=%%~sI"
for %%I in ("%~dp0.") do set "TML_HERE_SHORT=%%~sI"
call set "TML_REST=%%TML_HERE_SHORT:*%TML_TEMP_SHORT%\=%%"
if /I not "%TML_REST%"=="%TML_HERE_SHORT%" if /I "%TML_REST:~0,4%"=="Temp" set "TML_IN_ZIP=1"
if not exist "%~dp0launcher\windows_setup.ps1" set "TML_IN_ZIP=1"
if defined TML_IN_ZIP (
    echo.
    echo   Tabular ML Lab is being run from inside the zip file.
    echo.
    echo   Windows can open a file inside a zip without unpacking it, but this
    echo   app needs its whole folder, unpacked, in a place that stays put.
    echo.
    echo     1. Close this window.
    echo     2. Right-click the downloaded zip file and choose "Extract All...".
    echo     3. Extract it to a folder you will keep, such as your user folder
    echo        - not Downloads, which is often cleaned out.
    echo     4. Open the extracted folder and double-click
    echo        "Start Tabular ML Lab" again.
    echo.
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher\windows_setup.ps1"
if errorlevel 1 (
    echo.
    echo Something went wrong. Please screenshot the message above when asking for help.
    pause
)
