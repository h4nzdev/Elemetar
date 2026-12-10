# Implementation progress

Tested December 10, 2026 on the available Windows desktop. Launch from the project root with `.\.venv\Scripts\python main.py`.

| Phase | Status | Evidence |
|---|---|---|
| 0 Environment | Installed and exercised | Python 3.10.11 isolated environment, one OpenCV distribution, local model loaded, OpenGL context created. |
| 1 Camera and tracking | Capture and inference verified | DirectShow device 0 delivered 30 distinct live observations. Mean inference took 20.7 ms. All 30 had zero detected hands. Worker stopped cleanly. |
| 2 Sphere | Implemented and smoke-tested | Rendered 4,200 sphere points plus an orbit ring with perspective in OpenGL and CPU mode. Exercised 1000 x 680 windowed and 1920 x 1080 fullscreen rendering. |
| 3 Gestures | Controller tested, visitor check pending | Four unit tests cover invalid input, palm-relative ratio, pinch hysteresis, release, staleness, reacquisition, two-hand scale clamp, hand reordering, reset and one-shot palm hold. |
| 4 Exhibition polish | Implemented, usability check pending | Guided prompts, measured FPS and inference time, opt-in mirrored preview, restart and fullscreen controls. Integrated desktop run cycled fullscreen twice, enabled preview, reset and exited. |
| 5 Optional features | Deferred | Live visitor acceptance takes priority. |

## Setup and evidence

- Application files are `main.py` (window, events and HUD), `camera.py` (worker and observations), `gestures.py` (interaction) and `rendering.py` (geometry and renderers). The model and its license are under `assets/models`. The installation and controls are in README.md.
- Installed with `python -m venv .venv` and `.\.venv\Scripts\python -m pip install --only-binary=:all: -r requirements.txt`. The pinned direct versions are recorded in requirements.txt. `.\.venv\Scripts\python -m pip check` reported no broken requirements.
- `.\.venv\Scripts\python -m unittest discover -s tests -v` passed all four tests in tests/test_gestures.py.
- A dummy SDL video driver exercised automatic OpenGL fallback, mouse drag, wheel, reset and exit through main.py. The sandbox camera probe exercised the unavailable-camera status. On the desktop the default camera backend was slow to open. DirectShow successfully returned live frames.
- In separate 10-second default-resolution runs with the camera active and preview hidden, the final seven seconds averaged 60.0 FPS on OpenGL and 57.7 FPS on CPU. The 95th percentile frame time was 31 ms in both runs. The 360-frame OpenGL run including preview and fullscreen transitions averaged 21.7 FPS over 16.58 seconds, with a 186.1 ms 95th percentile. The 30 FPS target is still unverified throughout the complete visitor flow.

## Next exhibition check

The main scene now shows a cyan cursor between each tracked thumb and index fingertip. A confirmed grip turns it amber. A headless CPU-renderer smoke test with synthetic landmarks verified both cursor positions, grip colors, and disappearance on stale and empty observations. All four gesture tests still pass. Cursor alignment with a live visitor remains a manual check.

Have a visitor pinch and drag, add a second pinch to scale, release one hand, leave frame, return, and hold an open palm to reset. Test in the venue lighting with the projector and record latency and FPS with hands visible. Check preview and window resize visually, camera unplug and relaunch, repeated visitor sessions and launch with networking disabled. These checks still need an operator.

## Live backdrop and Blue gesture

The mirrored camera image now forms the default backdrop. The sphere, hand cursors and fingertip vortex share the same aspect-preserving viewport. P toggles the camera image. Raising the index and middle fingers with the ring and little fingers curled for 120 ms activates Blue. Release or stale input clears it.

Five gesture tests passed. A headless CPU composite test verified backdrop color, fingertip alignment, vortex activation and the P toggle with synthetic observations. A desktop OpenGL smoke test drew 110 frames over the live feed at 60.7 FPS. Performing the new pose with a visitor remains a manual check.

## Gojo target training

Launch with `.\.venv\Scripts\python main.py`. Blue travels upward from the last charged fingertip position after a tracked release. Losing the hand cancels the charge. Each seal hit triggers an impact, increments the score and reveals the next target. The particle sphere requires a current open palm. Restart clears the round.

Six unit tests passed. CPU application-loop smoke checks exercised the mouse shot, then synthetic open-palm, two-finger, release and hand-loss observations through to a scored impact. Live visitor casting and aim under exhibition lighting still need a hands-on check.

## Movable 3D molecules and atomic models

Launch from the project root with `.\.venv\Scripts\python main.py`. Replaced the Gojo target game with five animated, 3D-shaded movable models composited over the live OpenCV webcam feed: Water (`H2O`), Methane (`CH4`), Carbon Dioxide (`CO2`), Benzene (`C6H6`), and a Carbon Atom (`C-12`) with orbiting electrons. Both OpenGL (`rendering.GPU`, Blinn-Phong + Fresnel rim lighting with 24-bit depth buffer) and CPU fallback (`rendering.Software`, depth-sorted shaded primitives) render the same `molecules.parts` stream. Pinch with one hand to grab and move, pinch with two hands to resize, hold an open palm to recenter, and use Left/Right/Tab or keys `1`–`5` to switch models.

Eight unit tests passed (`.\.venv\Scripts\python -m unittest discover -s tests -v`), covering gesture state transitions, animation motion for all 5 models, mesh generation, and headless CPU rendering. A desktop OpenGL smoke test rendered 75 frames cycling all 5 models over a backdrop at 282.0 FPS (`gl_error=GL_NO_ERROR`). Live webcam + hand-pinch manipulation with a visitor remains a manual check.

## ELEMENTAL AR — Interactive Element Bending

Launch from the project root with `.\.venv\Scripts\python main.py`. Reused `camera.py`, `gestures.py`, `rendering.py`, and `main.py` to build a real-time elemental bending exhibit over the live mirrored OpenCV webcam feed:

- **Elements (`elements.py`)**: Fire (turbulent rising flames, sparks/embers, heat shimmer rings, chargeable fist fireball, directional fire blasts), Air (miniature rising tornado, rotating wind vortex, elongated aerodynamic wind trails, circular air blasts), Earth (procedural chiseled 3D boulders with glowing amber charge veins, orbiting rock fragments, earthen dust, hurlable rock projectiles), and Water (undulating translucent Fresnel water orbs with caustic shimmer, counter-orbiting 3D water ribbons, shedding droplets, torrent blasts). Includes dual-hand resonance surge when both active palms converge.
- **Gestures (`gestures.py`)**: Independent two-hand palm anchoring, open palm to summon, pinch to grab/manipulate, two hands spreading apart to amplify intensity/size, closed fist to compress & charge, fast directional swipe to launch elemental blasts (with per-hand cooldown), and held peace sign (`0.18s`, `0.9s` cooldown) to switch elements.
- **GPU VFX (`rendering.py`)**: Procedural GLSL fBM noise flames, flickering sparks, heat rings, rotated wind streaks, glossy water droplets, chiseled 3D rock shader, undulating translucent water orb shader, and a quarter-resolution 9-tap separable Gaussian bloom FBO composited additively over the live webcam backdrop, plus CPU fallback (`--cpu`) and adaptive particle quality.
- **Audio (`audio.py`)**: Offline procedural NumPy + `pygame.mixer` elemental SFX (switch chime + Fire/Air/Earth/Water blasts), toggleable with `M` or `--mute`.

**Verified evidence**:
- Unit tests (`.\.venv\Scripts\python -m unittest discover -s tests -v`): 9/9 passed (`test_gestures.py` + `test_elements.py`, covering fist/peace/swipe/spread gestures, all 4 elements, projectiles, graceful hand-loss decay, and headless CPU fallback).
- Desktop OpenGL + bloom + audio smoke test: 120 frames cycling all 4 elements with launches and open-palm/fist states rendered at **427.0 FPS** (`gl_error=GL_NO_ERROR`, `audio_enabled=True`).
- **Manual checks remaining**: Live visitor webcam bending (open palm, fist charge, fast directional swipe, peace sign switch, two-hand spread) under exhibition lighting and projector output.

## Two-hand fusion, 3D forward blasts, and 3D target sentinel

Launch from the project root with `.\.venv\Scripts\python main.py`.

- **Easier blasting (`gestures.py`)**: Blasts now trigger either from a fist-charge -> open-palm release (aimed along the finger direction) or from a faster palm swipe measured on unsmoothed history (`swipe_speed = 0.85`, `swipe_min_dist = 0.075`, `0.35s` cooldown).
- **Per-hand elements & two-hand fusion (`elements.py`)**: Left and right hands hold independent elements (switchable with peace sign per hand, `Left`/`Right` arrow keys, or `5`–`0` combo presets). Bringing both palms together fuses them: same element creates a giant **Mega** form (`FIRE`, `AIR`, `EARTH`, `WATER`), while different elements fuse into **Lava**, **Steam**, **Lightning**, **Ice**, **Sand**, or **Mud**. Spreading hands apart grows the fused form, and swiping or opening from a fist launches it.
- **True 3D forward blasts & floating 3D enemy (`elements.py`, `rendering.py`, `audio.py`, `main.py`)**: Blasts now fire forward into `-Z` depth along the camera perspective ray with natural perspective foreshortening and subtle aim-assist toward a floating 3D obsidian-and-crimson **Target Sentinel** (`z ≈ -7.5`). Hits trigger procedural 3D impact bursts, hit flashes, knockback, and `'HIT'`/`'DEFEAT'` audio SFX; defeating the sentinel shatters and respawns it at a new 3D depth. A sleek projected target reticle + HP bar overlays the sentinel (`E` toggles target on/off).

**Verified evidence**:
- Unit tests (`.\.venv\Scripts\python -m unittest discover -s tests -v`): **13/13 passed** (`test_gestures.py` + `test_elements.py`, including fist-release blasts, per-hand fusion/combos/mega launch, all 6 combo emitters, and 3D forward blast hit/defeat/respawn).
- Desktop OpenGL + bloom + audio + 3D enemy smoke test: 180 frames firing 3D forward blasts at the sentinel ran at **426.5 FPS** (`gl_error=GL_NO_ERROR`, `hits=2`, `defeats=1`, `hit_sfx=True`).
- Scripted `main.run()` end-to-end loop (mouse mode, `1`–`5` keys, `E` target toggle, mouse blasts): **60.1 FPS** over 200 frames in OpenGL (`3.33s`) and **59.3 FPS** over 200 frames in `--cpu` mode (`3.38s`).
- **Manual checks remaining**: Live webcam testing of fist-release blasts, swipes, two-hand fusion, and hitting the 3D sentinel under exhibition lighting.

## Reliable webcam blast techniques & 3D blast cores

- **Fixed closed-fist vs. pinch collision (`gestures.py`)**: Real webcam closed fists often place the thumb tip close to the curled index finger; `hand_features` now separates real fists (`palm_len > 0.35 * palm_w`) so fists stay in `FIST` mode rather than flipping to `PINCH`, and opens (`open_release = sum(straight[1:]) >= 2 and not real_fist`) reliably fire a 3D blast (`release_window = 0.55s`, `release_charge = 0.14`).
- **Forward palm Z-push (`gestures.py`)**: Tracking apparent `palm_w` growth (`push_ratio = 1.24` over `0.18s`) lets visitors punch/push an open palm straight toward the camera to shoot a 3D forward blast, alongside lower-threshold swipes (`swipe_speed = 0.72`, `swipe_min_dist = 0.06`).
- **3D blast spheres & shockwaves (`elements.py`, `rendering.py`)**: Added incandescent `blast_core` 3D spheres (`mesh_mode == 7`) for Fire, Air, Lightning, Steam, and Sand, plus expanding 32-particle muzzle shockwave rings at the palm on every launch.
- **Spacebar blast & HUD feedback (`main.py`)**: Pressing `Space` blasts immediately from active palms, fused forms, or mouse cursor; top-center feedback banners flash on `BLAST`, `COMBO`, `HIT`, and `DEFEAT`.

**Verified evidence**:
- Unit tests (`.\.venv\Scripts\python -m unittest discover -s tests -v`): **14/14 passed** (added `test_real_fist_never_pinched_and_forward_push_blasts`).
- OpenGL smoke test across all 10 elemental 3D forward blasts (`FIRE`, `AIR`, `EARTH`, `WATER`, `LAVA`, `LIGHTNING`, `ICE`, `STEAM`, `SAND`, `MUD`) + 3D enemy: 200 frames at **182.8 FPS** (`gl_error=GL_NO_ERROR`, `hits=4`, `defeats=2`).
- Scripted `main.run()` loop with `Space` blasts and `E` toggle: **60.0 FPS** (225 frames in `3.75s`) in OpenGL and **42.5 FPS** (225 frames in `5.30s`) in `--cpu` mode.
- **Manual checks remaining**: Live webcam testing of forward palm push, fist->open, swipe blasts, and hitting the 3D sentinel under exhibition lighting.

## Camera stability, unobstructed blasts, and far 3D perspective

- **Camera backdrop stability (`camera.py`, `main.py`)**: `Camera` now stamps `Observation` after `detect_for_video` finishes, and `main.py` keeps the latest `camera_surface` displayed persistently (retaining its NumPy RGB buffer) instead of flashing to dark navy whenever inference briefly exceeds `controller.timeout`. Verified with a 34-frame simulated 0.6s stall test (`all_had_camera_backdrop=True`, constant `(933, 700)` viewport).
- **Clear hand visibility on blast (`elements.py`)**: Blasts now spawn `0.65` units ahead of the palm into `-Z` depth (`0.70` when fused), replaced the palm-blocking launch burst with a slim, crisp shockwave ring, and briefly dim the launching hand's idle aura (`recoil = 0.28s`) so your hand and departing 3D blast stay clearly separated.
- **Far-distance 3D enemy & atmospheric perspective (`elements.py`, `rendering.py`, `main.py`)**: Pushed the 3D Target Sentinel deep into the background (`z ≈ -15.5`, respawning in `z ∈ [-17.5, -13.5]`), extended the camera far clip plane to `50.0`, added subtle atmospheric depth haze to far sentinel meshes in `MESH_FRAG`, scaled the target reticle down to reflect distance, and showed distance (`Target 19m`) in the status bar.

**Verified evidence**:
- Unit tests (`.\.venv\Scripts\python -m unittest discover -s tests -v`): **14/14 passed** (updated `test_3d_forward_blast_and_enemy_hit_defeat` for far `-Z` enemy distance and forward spawn).
- OpenGL smoke test (240 frames firing across all 10 elements at the distant 3D enemy): **393.4 FPS** (`gl_error=GL_NO_ERROR`, `hits=4`, `defeats=2`).
- Scripted `main.run()` OpenGL loop: **60.0 FPS** (225 frames in `3.75s`, clean exit).
- **Fist-only blast trigger (`gestures.py`, `main.py`, `README.md`)**: Removed open-palm swipe and forward Z-push triggers so bringing both palms together to fuse or moving hands never fires random blasts; only **closed fist → open hand** (or `Space` / mouse click) launches 3D forward blasts (`14/14` unit tests pass, verifying that fast open-palm movement and forward Z-push without closing a fist do not fire).
- **Auto-homing 3D blasts (`elements.py`)**: When the 3D Target Sentinel is active and alive, every blast curves smoothly through 3D depth toward it (`_forward_direction` + per-frame steering in `_step_projectiles`), so blasts fired from anywhere on screen auto-hit the distant target (verified in OpenGL smoke test launching from far screen corners: `348.8 FPS`, `gl_error=GL_NO_ERROR`, `corner_hits=4`, `defeats=2`).
- **Distance-aware element sizing (`gestures.py`, `elements.py`)**: Smoothly scales each hand's elemental size (`track.proximity` from `0.35` when standing far away to `1.15` up close based on `palm_w`), encouraging students to step closer while keeping far-away effects proportional (`15/15` unit tests pass, including `test_far_hand_scales_elements_smaller`).
- **Manual checks remaining**: Live webcam check of fist → open blasting, two-hand fusion without accidental blasts, distance scaling when stepping back vs. forward, and auto-homing blasts hitting the far sentinel.
