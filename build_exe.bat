@echo off
REM Builds dist\rotate.exe (Windows). Run inside your venv from this folder.
REM pose_model.pkl is bundled when it exists; a pose_model.pkl placed next to the
REM exe overrides the bundled one, so a retrained model needs no rebuild.
pip install pyinstaller
set MODEL_DATA=
if exist pose_model.pkl set MODEL_DATA=--add-data "pose_model.pkl;."
if not exist pose_model.pkl echo WARNING: pose_model.pkl not found - the exe will start in Idle only.
pyinstaller --noconfirm --onefile --name rotate ^
  --add-data "viewer.html;." %MODEL_DATA% ^
  --collect-all mediapipe ^
  --collect-submodules sklearn ^
  rotate.py
echo.
echo Done. Run dist\rotate.exe  (put hand.glb / pose_model.pkl next to the exe to override)
pause
