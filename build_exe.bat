@echo off
REM Builds dist\rotate.exe (Windows) from the deployable app\ folder only.
REM Run inside your venv from the project folder.
REM The model and hand.glb are bundled; a pose_model.pkl or hand.glb placed next to
REM rotate.exe overrides the bundled one, so a retrained model needs no rebuild.
pip install pyinstaller
if not exist app\models\pose_model.pkl echo WARNING: app\models\pose_model.pkl not found - the exe will start in Idle only.
pyinstaller --noconfirm --onefile --name rotate ^
  --paths app ^
  --add-data "app\viewer.html;." ^
  --add-data "app\models;models" ^
  --add-data "app\assets;assets" ^
  --collect-all mediapipe ^
  --collect-submodules sklearn ^
  app\rotate.py
echo.
echo Done. Run dist\rotate.exe
pause
