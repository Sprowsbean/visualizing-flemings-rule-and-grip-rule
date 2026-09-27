# Hand Rotation + Right-Hand Generator Rule (duck_cv)

Webcam hand tracking (MediaPipe) -> finger axes, roll/pitch/yaw, and a live
Three.js viewer that drives a rigged hand model and checks Fleming's
right-hand (generator) rule.

## Files
| File | What it is |
|---|---|
| `rotate.py` | Tracker + local server (http://localhost:8000). Replaces your old `rotate.py`. |
| `viewer.html` | 3D/2D viewer. Must sit next to `rotate.py`. Replaces your old `viewer.html`. |
| `requirements_rotate.txt` | Packages for this tool (Python 3.9-3.12). |
| `build_exe.bat` | Optional: builds a Windows `rotate.exe` with PyInstaller. |
| `PROMPT.md` | Prompt to give an AI coding assistant to apply/continue this work. |

## Run
```
pip install -r requirements_rotate.txt
python rotate.py
```
Browser opens at http://localhost:8000. Optional: put `hand.glb` (right-hand rig) next to `rotate.py`, or drag a .glb onto the page.

## Controls (webcam window)
- Hold thumb + index + middle out (~1s) or press `c`: lock reference (angles = 0)
- Hold fist (~1s): clear reference
- `d`: flip depth sign (default +1)
- `q`: quit

## Axes (matches the linear-rail diagram)
| Finger | Axis | Color | Angle | Generator rule |
|---|---|---|---|---|
| Index | x (forward) | red | Roll | Field B |
| Middle | y (side) | green | Pitch | Current I |
| Thumb | z (up) | blue | Yaw | Motion v |

Rest pose (right hand): index at camera, thumb up, middle pointing left.
Physics check: predicted current = v x B (amber arrow).
