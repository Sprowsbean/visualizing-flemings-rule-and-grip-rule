@echo off
REM Builds dist\rotate.exe (Windows). Run inside your venv from this folder.
pip install pyinstaller
pyinstaller --noconfirm --onefile --name rotate ^
  --add-data "viewer.html;." ^
  --collect-all mediapipe ^
  rotate.py
echo.
echo Done. Run dist\rotate.exe  (put hand.glb next to the exe to load your model)
pause
