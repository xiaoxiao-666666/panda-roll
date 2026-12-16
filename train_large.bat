@echo off
setlocal
cd /d "%~dp0panda_roll"
python train_curriculum.py --scale large --rounds 1
echo.
pause
