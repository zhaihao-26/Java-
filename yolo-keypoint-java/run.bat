@echo off
setlocal
cd /d "%~dp0"

echo === Building ===
call mvn -q package
if errorlevel 1 (
    echo Build failed.
    exit /b 1
)

echo.
echo === Running inference ===
java -jar target\yolo-keypoint-java-1.0.0-all.jar "%~dp0.."

endlocal
