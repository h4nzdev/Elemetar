# ELEMENTAL AR — Interactive Element Bending

A real-time Python + OpenCV + MediaPipe + ModernGL exhibition experience inspired by *Avatar: The Last Airbender*. Visitors bend **Fire, Air, Earth, Water**, and 6 **Two-Hand Combo Elements** (**Lava, Steam, Lightning, Ice, Sand, Mud**) anchored to both tracked hands over a live mirrored webcam feed, launch **3D forward perspective blasts** into the scene, and battle a floating **3D Target Sentinel** with GPU shaders, additive bloom, and offline procedural SFX.

## Start the exhibit

From the project folder in PowerShell:

```powershell
.\.venv\Scripts\python main.py
```

For a fresh installation (64-bit Python 3.10):

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python main.py
```

Options: `--camera 1` (select camera), `--mouse` (mouse fallback without camera), `--low` (lower particle budget/mesh detail), `--cpu` (software fallback), `--mute` (disable SFX).

## Visitor controls

| Action | Hand Gesture | Keyboard / Mouse |
|---|---|---|
| Summon element | Open palm (1 or 2 hands) | Move mouse (`--mouse` mode) |
| Grab & manipulate | Pinch thumb + index | Move mouse |
| Compress & charge | Closed fist | Hold right mouse button |
| Launch 3D forward blast | Close fist, then open hand | `Space`, left-click, or swipe-drag |
| Fuse & grow giant element | Bring both palms together (`~0.4s`), then spread apart | Keys `5`–`0` for combo presets, scroll wheel to scale |
| Switch element (per hand) | Hold peace sign on left or right hand | `1`–`4` both hands, `Left`/`Right` one hand, `Tab` switch |
| Toggle 3D Target Sentinel | — | `E` toggle target on/off |
| Reset / Camera / Mute / Fullscreen | — | `R` reset, `P` webcam backdrop, `M` mute SFX, `F` fullscreen, `Esc` quit |

### Two-Hand Fusion Recipes
- **Same element + same element** → **Mega Fire / Mega Air / Mega Earth / Mega Water**
- **Fire + Earth** → **Lava** (`5`) · **Fire + Water** → **Steam** (`6`) · **Fire + Air** → **Lightning** (`7`)
- **Water + Air** → **Ice** (`8`) · **Earth + Air** → **Sand** (`9`) · **Earth + Water** → **Mud** (`0`)

## Local model & tests

The bundled Google MediaPipe Hand Landmarker (full, float16, v1) runs completely offline from `assets/models/hand_landmarker.task` (Apache License 2.0, see [LICENSE.txt](assets/models/LICENSE.txt)).

Run the unit tests with:

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
```

See [PROGRESS.md](PROGRESS.md) for measured performance and remaining live-visitor checks.
