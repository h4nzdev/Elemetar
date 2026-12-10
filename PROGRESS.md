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

## Elemental weaknesses, sentinel counterattacks, and magical backdrop

- **Elemental weakness (`elements.py`)**: Each sentinel spawns with one of four weaknesses (`WEAKNESS`: Fire→Water→Earth→Air→Fire). Only the matching element, or a combo containing it (`COMBO_PARTS`), damages it; other elements trigger a `RESIST` event and banner. Respawning sentinels roll a new weakness.
- **Sentinel attacks (`elements.py`, `main.py`, `audio.py`)**: Every ~4s the core charges for 0.9s (warning pulse `ALERT`), then fires a crimson 3D bolt toward the visitor. Bolts can be intercepted by player blasts (`BLOCK`); if one reaches the lens it drains 18 VITALITY, flashes the screen red, and at zero is the system down for 3s before resetting with fresh vitality and a new sentinel. VITALITY and `WEAK TO <element>` HUD readouts were added.
- **Backdrop modes (`main.py`)**: `B` or the `[ BG ]` button cycles Camera → Magical → Void; `P` still toggles the backdrop on/off. Magical is a procedurally painted starlit astral gradient with nebula bands, a star field, and drifting motes rendered at half resolution; Void removes every backdrop so only the elements and the sentinel remain.

**Verified evidence**:
- Unit tests: **16/16 passed**, including the new `test_enemy_weakness_resists_and_counterattacks` (wrong element deals no damage, correct element does, counterattack drains vitality) and the updated weakness-aware defeat/respawn test.
- Headless CPU smoke run drove `main.run()` through all three backdrop modes, a blast, and backdrop toggling; the captured frame showed the magical backdrop, VITALITY bar, `WEAK TO FIRE` tag, and BG button. Live webcam play and projector appearance remain manual checks.

## Frame-rate cleanup (lag fix)

- **CPU projection (`rendering.py`)**: `Software.scene` used to loop over every particle in Python, projecting one point at a time and calling `draw.circle` per particle. It now projects the whole particle array in one NumPy matrix multiply and batches quantized-colour, cached dot sprites through a single `Surface.blits`. Measured headless: **1007 particles cost 3.1 ms per frame instead of ~15 ms**. The scaled webcam frame is also cached and only re-scaled when a new camera frame arrives.
- **Magical backdrop (`main.py`)**: The starfield/mote surface is now reused per window size and repainted at 24 Hz instead of being rebuilt every frame. The GPU renderer uses a `bg_stamp` revision so it still re-uploads repainted frames but skips the rest. A 560x350 backdrop frame dropped from **1.4 ms** of rebuild plus a full texture upload to about **1 ms** on 1 repaint in 2.5 frames.
- **Hurt flash (`main.py`)**: The full-window red overlay is cached per alpha step instead of allocating and uploading a new full-screen surface on every frame of the hit flash.
- **CPU particle budget (`main.py`)**: The software path starts at 1200 particles (700 with `--low`) instead of 3200 and now adapts down to a 0.3 quality floor, since its per-particle cost is real CPU time.

**Verified evidence**: headless profile of a full `main.run()` loop shows **~6 ms of work per frame** on the CPU path (down from 15–30 ms), all 16 unit tests pass, and a scripted run cycled Camera/Magical/Void with a blast and exited cleanly. GPU frame timing and live projector appearance still need a desktop check.

## Telekinesis, singularity special, sentinel swarm, and GAME OVER

- **New element (`elements.py`, `main.py`, `audio.py`)**: `TELEKINESIS` joins the base cycle (peace sign or `Tab` reaches it) with a violet orb, an orbiting debris ring, and new feed/blast SFX routing. Four new fusions: **Telekinetic Fire → Plasma**, **Air → Gravity**, **Earth → Metal**, **Water → Tide**; all fifteen base/combo elements emit particles, launch a 3D mesh, and render.
- **SPECIAL meter (`elements.py`, `main.py`)**: hits add 6 charge, shatters add 30, bolts that connect remove 6. At 100 the HUD bar flips to `SPECIAL  [ Q ]`; holding both fists (0.5s) or pressing `Q` spends it on **SINGULARITY**, which wipes incoming bolts, knocks back and hits every living sentinel for 55, and reports its own `SPECIAL` event/banner.
- **Sentinel swarm (`elements.py`, `main.py`)**: the arena now holds `enemy_count` sentinels (4 GPU / 3 CPU / 2 with `--low`), each with its own weakness, health, reticle and respawn. Attacks are serialized behind a global cooldown and a 4-bolt in-flight cap; only the lead sentinel keeps its orbiting shield plates, so mesh count stays bounded.
- **GAME OVER (`elements.py`, `main.py`)**: zero VITALITY now latches `game_over` instead of auto-reviving. Sentinels stop firing, blasts and specials are locked out, and a dimmed `GAME OVER` panel reports the shatter count until `R` or `[ Reset ]` restarts the run.

**Verified evidence**:
- Unit tests: **18/18 passed**, including new `test_telekinesis_and_its_fusions` (all four fusions combine, emit and launch) and `test_special_meter_and_game_over` (special needs a full meter, damages every sentinel, empties; game over latches, survives steps, and clears on restart).
- Headless cost with 1200 particles: `sys.step` **1.16 ms → 1.19 ms** per frame going from 1 to 4 sentinels; CPU `Software.scene` at 1120x700 **3.90 ms → 5.31 ms** with 11 meshes instead of 5.
- Scripted `main.run()` (dummy SDL, CPU projector, Q pressed at full meter, forced loss): 171 frames in ~4 s, `game_over=True`, 3 sentinels alive, special spent, clean exit.
- **Manual checks remaining**: live webcam feel of the dual-fist special, game-over readability from projector distance, and whether four sentinels plus a full hand load stays at 60 FPS on the exhibition PC.

## Wave spawning, monster layout, and telekinetic grab

- **Waves (`elements.py`, `main.py`)**: `_next_wave` replaces the old fixed arena. Wave 1 spawns a single monster, every cleared wave adds one more up to the arena cap (4 GPU / 3 CPU / 2 `--low`), and each wave adds +10 HP (capped at 170). Clearing a wave starts a 1.25 s countdown, then the next wave enters at fresh far positions with a `WAVE` event/banner; the status bar shows wave, monsters remaining, and the next-wave countdown.
- **Monster layout (`elements.py`)**: the armored sphere + core + orbiting plates were replaced by a creature silhouette built from the existing rock/orb meshes: hunched body, skull, two glowing eyes (which flare while charging) and horns on the lead monster only, keeping the mesh budget bounded (6 meshes for the lead, 4 for the rest).
- **Telekinetic grab (`elements.py`, `main.py`)**: while a hand holds Telekinesis (or Plasma/Gravity/Metal/Tide) and pinches within ~0.24 normalized units of a monster's projected position, it is captured, dragged to the palm at z = -2.6, refuses to attack, and glows. Releasing the pinch slams it for 30 damage plus 35 splash to monsters within 2.4 units, adds SPECIAL charge, and returns it to arena depth. `GRAB`/`SLAM` events drive banners and SFX; the status bar reports an active grab.

**Verified evidence**:
- Unit tests: **20/20 passed**, including new `test_waves_ramp_and_monster_layout` (1 → 2 monsters after a cleared wave, monster mesh counts) and `test_telekinesis_grab_and_slam` (pinch capture, drag toward the camera, release damage + `SLAM`).
- Wave ramp headless with a 3-monster cap: **2 → 3 → 3 …** monsters at **110 → 120 → 130 HP**.
- CPU `Software.scene` at 1120x700 with a full wave: **5.99 ms/frame at 14 meshes** (3 monsters) versus **5.45 ms at 6 meshes** (1 monster).
- Grab verified through the real `Controller` for both a pure Telekinesis hand and a Telekinesis+Fusion pair (the pinching hand must be the Telekinesis hand); scripted `main.run()` still exits cleanly with the wave HUD and Q special.
- **Manual checks remaining**: projector readability of the monster silhouette and horns, grab feel on live webcam tracking, and whether a 4-monster wave holds 60 FPS on the exhibition PC.

## Simplified waves (two types, shrinking spawn delay) and telekinesis fixes

- **Wave rule (`elements.py`, `main.py`)**: each wave is at most **two monsters**, one **BRUTE** (130 HP, horns, slower) and one **STALKER** (80 HP, no horns, faster and quicker to attack). The second monster of a wave spawns after `max(0.5, 3.0 - 0.5*(wave-1))` seconds — **3 s, 2.5 s, 2 s, 1.5 s, 1 s, 0.5 s** — so the challenge is arrival speed rather than crowd size. Clearing the wave waits out a 1.25 s gap, then the next wave starts with the types in opposite order. Old count/HP ramping removed, and the arena is capped at 2 monsters (`enemies=` is clamped), cutting mesh and HUD load.
- **HUD (`main.py`)**: status shows `Wave N | Monsters alive | KO` plus `Next monster in Xs` while a spawn is pending or `Next wave in Xs` after a clear; `SPAWN`/`WAVE` banners and a chime announce arrivals.
- **Grab was too strict (`elements.py`)**: it needed a precise thumb-index pinch and a tight 0.20 screen radius. It now accepts **fist or pinch**, compares against the palm (not the pinch point), and uses a **0.30** normalized radius, so a closed fist near a monster picks it up; opening the hand slams it.
- **Telekinesis looked like water (`elements.py`)**: the element and its projectile used the translucent `water_orb` shader. Both are now a violet `blast_core` energy release plus the orbiting debris ring, so it no longer reads as a water ball.

**Verified evidence**:
- Unit tests: **20/20 passed**, including the rewritten `test_waves_spawn_two_types_with_shrinking_delay` (BRUTE first, STALKER after 3 s, wave 2 delay 2.5 s, `SPAWN`/`WAVE` events) and the telekinesis test asserting no `water_orb` mesh is used.
- Headless wave trace: `(wave 1, 1 monster, ['BRUTE'], spawn 2.97 s) -> (wave 1, 2, ['BRUTE','STALKER'])`; after clearing, `wave 2, delay 2.5 s`.
- Grab verified through the real `Controller` with a **fist**: captured, then released for `SLAM` and 30 damage.
- **Manual checks remaining**: live webcam fist-grab feel and whether the violet telekinesis core reads clearly on the projector.

## Telekinesis grab made gesture-free; no more water look

Follow-up after live feedback that the grab did not fire and the element looked like water.

- **Grab no longer needs a gesture (`elements.py`)**: acquisition previously required `FIST` or `PINCH`, which live MediaPipe hands often classify as `NEUTRAL`, so the grab silently never happened. It now only needs a **Telekinesis hand hovering over the monster** for a **0.2 s dwell**, uses the palm's screen position and an adaptive reach (`max(0.16, projected_radius * 2.4)`, capped 0.30). The held monster stays grabbed until the hand leaves the frame, makes a peace sign, or launches a blast (which hurls it).
- **Water look removed at the source (`elements.py`, `rendering.py` investigation)**: `blast_core` looked plausible but `MESH_STYLE['blast_core'] = ('water_orb', 7, True)`, and shader modes 1/4/7 all apply the *undulating liquid* vertex displacement — so any orb reads as water. Telekinesis and Gravity now use the faceted `rock` mesh with violet base colour, plus the existing orbiting debris ring, and their projectiles are `rock` as well. No orb meshes remain in the telekinesis path.
- **HUD (`main.py`)**: the status bar shows `TK GRAB: point at a monster` whenever a hand holds Telekinesis or one of its fusions, and `TELEKINETIC GRAB` while holding.

**Verified evidence**:
- Unit tests: **20/20 passed**; the telekinesis test now asserts no `water_orb`/`blast_core` mesh is emitted (only `rock`) and covers grabbing with an **open palm** after the dwell, plus release-by-hand-loss `SLAM`.
- Pixel check of the CPU renderer with Telekinesis active: mean lit colour **R=151 G=112 B=219** (violet), 8,724 lit pixels — no blue/water tint.
- Poses checked through the real `Controller`: fist, pinch, and open palm all acquire the monster after ~0.2 s.
- **Manual checks remaining**: live webcam grab (this is the path that failed before) and how the violet crystal reads at projector distance.

## One monster at a time, a plain purple glow, and a passive mode

Three changes from live feedback.

- **One by one (`elements.py`)**: `MAX_WAVE_MONSTERS` is now `1`, so the arena never holds more than one monster. Waves alternate BRUTE / STALKER starting with the brute, and the countdown the old second monster used to have is now the wait between kills: **3.0 s after wave 1's kill, then 2.5, 2.0, 1.5, 1.0, 0.5** (`wave_timer = spawn_delay` in `_defeat`). `WAVE_GAP` is gone. Traced waves 1-8: each kill spawned exactly one new monster after 3.0/2.5/2.0/1.5/1.0/0.5/0.5 s, alternating type, never two alive.
- **Telekinesis is only a glowing purple ball (`elements.py`)**: removed the faceted rock crystal and the orbiting debris ring. `_emit_telekinesis` now emits just additive violet particles anchored to the palm, denser in the middle than at the rim; no mesh instances at all. CPU pixel check: mean lit colour **R=141 G=84 B=234**, 7,052 lit pixels, `meshes []`, 263 live particles.
- **Passive monsters (`elements.py`, `main.py`)**: new `ElementalSystem.enemy_attacks` flag. When off, `_step_enemy_attack` returns immediately, clears any charge and empties bolts in flight — monsters still drift between waves and can be shot or grabbed, but never telegraph or fire. Exposed as `--no-attack` and as a live **`A`** toggle with a `MONSTERS PASSIVE` / `MONSTERS ATTACKING` banner and a `PASSIVE` chip in the status bar.
- HUD wording: the countdown now reads `Next monster in X s` (one monster per wave).
- README and the controls/hint lines were updated to match: grab is hover-based, telekinesis is a purple glow, `A` / `--no-attack` documented.

**Checks**: 21/21 unit tests pass (new `test_monsters_can_be_made_passive`, rewritten one-at-a-time wave test, telekinesis test now asserts no crystal/orb mesh and a violet particle mix). Headless `main.run()` with `--no-attack` ran 241 frames, vitality stayed at 100 with one monster alive, and a synthetic `A` keydown flipped `enemy_attacks` back on. **Not verified here**: live webcam play and how the glow looks on the projector.

## Visitor UI stripped of controls

The on-screen control chrome is gone: no key legend on the performance line, no `[ Reset ]` / `[ BG: … ]` buttons in the top-right (their click handlers went with them), no `[Q]` tag on `SPECIAL READY`, and the GAME OVER panel now shows only the shatter count. The mouse-mode hint line, which was purely a key list, is gone too; camera mode keeps a gesture-only hint with no key names. Every shortcut (`R`, `P`, `B`, `M`, `F`, `A`, `Q`, `Space`, `1-4`, `5-0`, arrows/Tab) still works, it is just undocumented on screen.

**Checks**: 21/21 tests pass; a headless mouse-mode session with clicks, drag, and synthetic `B` / `P` / `A` / `Q` / `1` presses plus a forced GAME OVER overlay ran 121 frames with no errors. The redesigned UI was not viewed on a real display.

## Readable HUD pass

The overlay no longer fights itself. The announcement banner ("MONSTERS PASSIVE", "GAME OVER" style shouts) now sits on the same row as the element title instead of dropping onto the status line, so `Wave / Monsters / KO / PASSIVE / Special` stays legible while a banner is up. Status separators are now a thin `·` instead of heavy `|`, the HUD font went from 15 px to 16 px, VITALITY and SPECIAL bars got padding under their labels instead of touching them, and the still-lingering `SPECIAL [ Q ]` label is gone (now `SPECIAL READY`). The bottom gesture hint is brightened 65 % toward white so the element tint reads over a dark camera feed.

**Checks**: 21/21 tests pass; headless software-rendered frames captured before and after confirm the banner/status collision is gone and the meters no longer clip their labels. Backdrop cycling is `B` (Camera → Magical → Void); `P` toggles the whole preview.

## The monster is now a ragdoll and Telekinesis grabs limbs (Phase 1 + 2)

`Enemy` carries a nine-joint verlet skeleton (`Ragdoll`) instead of a floating position: pelvis, chest, head, two hands, two knees, two feet, nine distance constraints, a 12 %-weight pelvis, floor at `y = -0.62` and side/back walls. Substeps run at ~120 Hz with a gravity turn-off on the standing pelvis, so limbs hang and swing while the body stays on its feet; a weak torso servo keeps the spine from folding *only* while it is standing, and a twitch force keeps it from ever looking frozen. Thrown, grabbed and dead bodies get no servo at all — they are free ragdolls. It is drawn as lumpy bone segments (3–4 `enemy_body` meshes per bone) with the same two glowing `enemy_core` eyes, so the renderer needed no shader work.

The pelvis limps back to its post at 2.8 units/s after a slam instead of snapping, which reads as the creature dragging itself upright. Death no longer deletes the monster: `_defeat` sets `corpse_time = 1.8`, and the corpse keeps a real gravity simulation and stays drawn (dimmed) on the floor while the next-wave countdown runs.

Telekinesis now targets a joint: `_update_grab` projects `HEAD, CHEST, HAND_L/R, KNEE_L/R` to the screen and picks the closest inside the reach, so the palm can seize a wrist and let the rest of the body dangle. `_release_grab` throws the body along the limb's held velocity, adds a downward slam, and deals **14 + up to 26 by limb speed**. Any floor or wall hit at > 3.6 units/s deals `(speed - 3.6) * 16` damage, throttled to one damaging impact per 0.25 s and gated on the body actually moving (`active`), so idle flailing can never hurt a monster — an early build killed a 130 HP brute in ten seconds of standing still.

**Checks**: 23/23 tests pass (new: ragdoll stands without self-damage, bones stay within 0.18 of rest length, corpse collapses, grab picks a limb and the slam puts a joint on the floor for > 20 damage). A headless simulation grabbed the left hand, dragged the body from z = -7.9 to -3.6, and one yank-and-release took a brute from 130 to 52 HP. `step()` costs 5.9 ms/frame with 26 meshes on the CPU path. Software-rendered frames confirm the new silhouette (hunched puppet, eyes, hanging arms). Live webcam grabbing was not tested.
