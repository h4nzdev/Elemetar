# JARVIS — Touchless Holographic Interaction System

## Mission
Build a standalone Python desktop exhibition application for senior high school visitors. A webcam tracks hands and lets visitors manipulate a real-time 3D particle hologram on a monitor. This is screen-based augmented interaction, not a physical hologram. No backend, web frontend, login, database or paid API. Exhibition: December 11, 2026. Prioritize a dependable demonstration over scope.

## Current status and handoff
Only the concept and architecture are defined in this kit. No application source, dependencies, model files, or successful test results are included. Inspect the target repository before coding; if an implementation already exists, preserve working functionality and update PROGRESS.md with observed evidence. Do not assume any phase is complete.

## Stack
- Python 3.10 or 3.11, subject to compatible package wheels on the target Windows PC.
- OpenCV: capture webcam frames; MediaPipe Tasks Hand Landmarker: detect 21 landmarks per hand, up to two hands. Use a local compatible .task model file. Gesture recognition is custom landmark logic; use Gesture Recognizer instead only if justified.
- NumPy: geometry, smoothing and particle data; ModernGL: GPU particle rendering with GLSL; pygame: window/context and optional sound. Use a single pygame OpenGL window for the MVP, not PySide6 integration. PySide6 is a later optional enhancement.
- Optional pyttsx3 for offline announcements, isolated from rendering. Microphone commands are outside MVP.
- Check Python version, installed wheels, graphics context and webcam first. Choose compatible versions and record the tested versions; avoid claiming compatibility without verification. Do not install multiple conflicting OpenCV distributions.

## Phase 0 — Environment and smoke test
Inspect the current repository and available Python interpreters. Create a virtual environment and requirements file if absent. Verify camera read, MediaPipe model load, and an OpenGL context on the actual computer. Obtain model from official documentation, store in assets/models, document source and license; no runtime dependency on CDN. If OpenGL fails, use a clearly labeled CPU-rendered fallback with projected 3D points. If camera fails, enable mouse mode. Record observed blockers.

## Phase 1 — Camera and hand tracking
- Open webcam once; select camera index in config, default 0. Use 640x480 at a reasonable frame rate. Mirror preview and coordinate mapping consistently.
- Convert BGR to RGB for inference. Use monotonic timestamps for VIDEO mode; process at about 15–30 Hz and avoid blocking render loop. Use a worker or latest-frame queue (size 1), not an accumulating backlog. Release resources on exit.
- Detect up to two hands with configurable confidence thresholds. Show live preview, landmark overlay, actual tracking status and detected hand count. No simulated results presented as real.
- Define normalized landmark data, handedness, timestamp and validity. Smooth positions; clear stale tracking after a short timeout. Do not retain webcam recordings.
- Gate: live hand landmarks follow real hands, loss and reacquisition work, camera denial is recoverable.

## Phase 2 — 3D particle hologram
- Create a true 3D sphere with Fibonacci-distributed points (start at 3,000–6,000). Use perspective projection, depth, model/view/projection matrices and point sprites with soft edges. No flat image masquerading as 3D.
- Create GPU buffers once, reuse resources, animate with delta time. Keep shader effects tasteful; use subtle additive glow, depth cues and orbit rings. Use a static particle count setting with a low-quality preset.
- Add fullscreen toggle, escape, reset, mouse orbit and zoom. A stable 30 FPS target is more important than expensive bloom; report measured results rather than claims.
- Gate: rotating sphere has visible depth, mouse controls work, resize/fullscreen is stable.

## Phase 3 — Gesture interaction (MVP)
Use the gesture specifications in the skill. Implement one-hand pinch to grab/drag, release to drop, and two-hand pinch distance for scale. Open palm summons or restores hologram only after a stable hold; avoid requiring all gestures for the demo. Use normalized coordinates, palm-relative thresholds, hysteresis, smoothing and explicit states. No repeated triggers while held. Prevent accidental scaling when a second hand appears; capture initial scale/distance on entry. Mouse fallback must operate through the same controller.
- Gate: real hand gestures visibly manipulate object; no jumps on acquisition, release or switching modes; loss of hand releases controls safely.

## Phase 4 — Exhibition polish
Use a black/navy background, restrained cyan and amber accents, one dominant 3D object, thin technical typography, meaningful indicators, camera preview and a small gesture hint. Avoid generic dashboards, excessive cards, fake metrics or random text. Add smooth time-based morph/entrance effects; do not obscure interaction. Include a short calibration/tutorial, restart button and clear no-camera state. Camera preview can be toggled; optional composited webcam background only if tracking and rendering are stable. Keep actual webcam processing local; obtain permission before showing visitors on screen.
- Gate: first-time visitor can perform pinch/drag and scale without developer intervention.

## Phase 5 — Optional enhancements
Only after core phases pass: DNA double helix and energy core modes, particle morph between equal-sized point sets, sound feedback, offline spoken greeting, additional stable gesture (peace sign to switch mode). Earth geography requires a properly licensed texture or data; a generic globe must not be called accurate Earth. Do not add voice commands, complex AR anchoring or Qt unless MVP is reliable.

## Suggested layout
```text
main.py
requirements.txt
README.md
assets/models/hand_landmarker.task
assets/shaders/
core/camera.py
core/hand_tracker.py
core/gesture_engine.py
core/state_manager.py
rendering/renderer.py
rendering/particles.py
rendering/shapes.py
ui/hud.py
services/audio.py
tests/
```
Adapt to existing code rather than duplicating modules. Keep runtime state separate from UI. Capture/inference publishes latest observation; controller owns transforms; renderer reads snapshots. Use one window and one event loop; workers shut down cleanly.

## Exhibition acceptance criteria
- Clean documented installation and launch on target Windows PC.
- No network needed once dependencies and model assets are installed; verify with network disabled.
- Webcam permission/camera unavailable paths work, and mouse fallback remains usable.
- Actual live landmark detection and at least two reliable manipulations (drag and scale).
- True 3D scene, stable rendering, restart/fullscreen/exit controls, no crashes during repeated visitors.
- Measure frame rate and gesture response on target hardware; test multiple hands/visitors and lighting, and note untested items.
- Camera frames are not saved or uploaded. No false claims of physical holography or AI accuracy.

## Agent execution order
Read SKILL.md and its references. Inspect repository, implement one phase at a time, run tests, then update PROGRESS.md with commands, results, changed files and remaining work. Stop optional work when the core demo is not stable. Never mark a phase complete based solely on code creation.
