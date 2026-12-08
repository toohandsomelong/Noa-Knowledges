@echo off
cd /d "%~dp0"
call conda activate noa-kgrag
python main.py