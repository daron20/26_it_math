@echo off
cd /d "%~dp0"
call conda activate it_lecture
python 03_yolo_live.py --model best_mix_v2.pt
pause
