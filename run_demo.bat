@echo off
REM Adjust python path and project root as needed
set PY=python
REM Example: run with images folder
%PY% run_pipeline.py --mode images --input "C:\Users\SURAJ\Downloads\gerrard-hall\images" --workspace "outputs/demo" 
REM OR run with a video
REM %PY% run_pipeline.py --mode video --input "data/my_video.mp4" --workspace "outputs/demo" --use_dense
pause
