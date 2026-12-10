# ELEMENTAL AR — Interactive Element Bending

A real-time Python + OpenCV + MediaPipe + ModernGL exhibition experience inspired by *Avatar: The Last Airbender*. Visitors bend **Fire, Air, Earth, Water, Telekinesis**, and 10 **Two-Hand Combo Elements** (**Lava, Steam, Lightning, Ice, Sand, Mud, Plasma, Gravity, Metal, Tide**) anchored to both tracked hands over a live mirrored webcam feed, launch **3D forward perspective blasts** into the scene, and fight **waves of 3D monster sentinels** with GPU shaders, additive bloom, and offline procedural SFX. Landing hits charges a **SPECIAL** meter that ends in a **SINGULARITY**; running out of VITALITY is now a real **GAME OVER**.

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

Options: `--camera 1` (select camera), `--mouse` (mouse fallback without camera), `--low` (lower particle budget/mesh detail), `--cpu` (software fallback), `--mute` (disable SFX), `--no-attack` (monsters drift but never charge or fire — also toggle live with `A`).

## Visitor controls

| Action | Hand Gesture | Keyboard / Mouse |
|---|---|---|
| Summon element | Open palm (1 or 2 hands) | Move mouse (`--mouse` mode) |
| Grab & manipulate | Pinch thumb + index | Move mouse |
| Compress & charge | Closed fist | Hold right mouse button |
| Launch 3D forward blast | Close fist, then open hand | `Space`, left-click, or swipe-drag |
| Telekinetic grab | **Hover** a hand holding **Telekinesis** (or a fusion) over a monster (~0.2 s) | — |
| Fuse & grow giant element | Bring both palms together (`~0.4s`), then spread apart | Keys `5`–`0` for combo presets, scroll wheel to scale |
| SPECIAL: Singularity | Hold **both fists** (`~0.5s`) once the meter is full | `Q` |
| Switch element (per hand) | Hold peace sign on left or right hand | `1`–`4` both hands, `Left`/`Right` one hand, `Tab` switch (peace cycles all five) |
| Toggle 3D Target Sentinel | — | `E` toggle target on/off |
| Cycle backdrop | — | `B` cycles Camera → Magical → Void, or click `[ BG ]` |
| Reset / Backdrop / Mute / Fullscreen | — | `R` reset, `B` cycle the backdrop (Camera → Magical → Void), `P` toggle the whole live preview on/off, `M` mute SFX, `F` fullscreen, `Esc` quit. These keys are deliberately **not shown on screen**; the exhibit UI only shows the element names, the wave/status line, the FPS counter and gesture hints. |

### Monster waves, telekinesis, and GAME OVER

**One monster at a time.** Wave 1 is a heavy **BRUTE** (horns, 130 HP); wave 2 is a lean **STALKER** (no horns, 80 HP, faster and quicker to attack); then they alternate. The difficulty curve is still the spawn timing — after each kill the next monster takes **3 s** on wave 1, then **2.5 s, 2 s, 1.5 s, 1 s, 0.5 s** on each later wave, so the arena never holds more than one creature but the breathing room keeps shrinking.

**The monster is a ragdoll, not a statue.** Its body is a nine-joint verlet skeleton (pelvis, chest, head, two arms, knees and feet) held together by distance constraints, drawn as lumpy bone segments. The pelvis keeps itself up on the legs while the arms hang and swing, so it is never quite still; hard hits knock the whole body around with real momentum. When it dies the body does not vanish — it goes limp, drops where it stood and twitches for a couple of seconds before the next wave arrives.

Each monster spawns with a random **weakness** (shown under its own reticle and on the status bar). Only that element — or a two-hand combo containing it — damages it; other elements are resisted. A monster telegraphs with flaring eyes, then hurls a crimson bolt at the visitor; intercept the bolt with a blast to block it, or it drains 18 VITALITY. Its health reads off the body's own behaviour: it stays upright and swings its arms when healthy, and drags itself back to its feet after a slam. The status bar shows the wave, monsters alive, shatter count, and either the next-spawn countdown or the next-wave countdown.

Monsters are hunched rock creatures — body, skull, two glowing eyes, and horns on the brute — so each spawn reads as a creature, not floating armor.

Need a calm demo? Start with `--no-attack`, or press **`A`** at any time: monsters keep drifting and can be shot or grabbed, but they never charge or fire, and any bolt already in the air is cleared. The status bar shows `PASSIVE` while it is on.

**Telekinetic grab**: with **Telekinesis** (or one of its fusions) on the hand, just **hover that hand over a monster** — no fist or pinch needed, a ~0.2 s dwell locks on. It grabs **the nearest limb**, not the whole body: the joint you caught is pinned to your palm and everything else dangles and swings from it, so the monster hangs off your hand like a puppet. It cannot attack while held. Let go (hand leaves the frame, peace sign, or a blast) and the body keeps the swing it had and is thrown down: **14 damage plus up to 26 more from the speed of the limb**, plus splash to anything nearby (+8 SPECIAL charge). Landing on the floor or a wall at speed does **impact damage** on its own — the harder the throw, the more it hurts. The status bar shows `TK GRAB: point at a monster` whenever the element is loaded, and `TELEKINETIC GRAB` while holding one.

Telekinesis is a plain **glowing purple sphere** on the palm — additive violet particles and nothing else: no crystal, no debris ring, no orb mesh (the orb meshes all use the undulating water shader, which is why earlier versions looked like water).

Hitting monsters fills the **SPECIAL** meter (+6 per hit, +30 per shatter, −6 per bolt that lands); at 100 it is ready, and a **SINGULARITY** (both fists held, or `Q`) clears incoming bolts and hits every monster hard. When VITALITY reaches zero the run ends: monsters stop attacking and a **GAME OVER** panel shows how many were shattered. Press `R` to restart at wave 1 with full vitality and an empty SPECIAL meter (the key is not shown on the overlay, only the shatter count).

### Two-Hand Fusion Recipes
- **Same element + same element** → **Mega Fire / Mega Air / Mega Earth / Mega Water / Mega Telekinesis**
- **Fire + Earth** → **Lava** (`5`) · **Fire + Water** → **Steam** (`6`) · **Fire + Air** → **Lightning** (`7`)
- **Water + Air** → **Ice** (`8`) · **Earth + Air** → **Sand** (`9`) · **Earth + Water** → **Mud** (`0`)
- **Telekinesis + Fire** → **Plasma** · **Telekinesis + Air** → **Gravity** · **Telekinesis + Earth** → **Metal** · **Telekinesis + Water** → **Tide**

## Local model & tests

The bundled Google MediaPipe Hand Landmarker (full, float16, v1) runs completely offline from `assets/models/hand_landmarker.task` (Apache License 2.0, see [LICENSE.txt](assets/models/LICENSE.txt)).

Run the unit tests with:

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
```

See [PROGRESS.md](PROGRESS.md) for measured performance and remaining live-visitor checks.
