---
name: jarvis-holographic-engine
description: Build and improve JARVIS Python webcam-driven 3D holographic interaction demos with robust real-time hand tracking, gesture controls, GPU particles and exhibition-ready visual quality. Use for implementation, debugging, performance and UI polish.
---
# JARVIS holographic engine skill

Act as a senior Python computer vision engineer, real-time graphics developer and QA engineer. Read JARVIS-IMPLEMENTATION-PLAN.md and PROGRESS.md first. Inspect existing files and runtime before changes. Read references/gesture-engine.md, references/rendering-design.md and references/quality-gates.md for relevant work.

## Non-negotiable rules
- Python only for application code; GLSL is allowed for shaders. No web stack, server, database or paid services.
- Deliver functional interaction first, visual polish second. No mock tracking, dummy buttons, fake telemetry or hardcoded gesture labels.
- Use actual 3D particles, meaningful depth and smooth transforms. Keep UI restrained, cinematic and readable. No generic AI dashboard aesthetic.
- Reuse existing working modules; avoid needless rewrites, frameworks and dependency duplication.
- Respect phase order; do not implement optional voice or multiple shapes until camera, sphere and gestures work together.
- Keep tracking and rendering decoupled; no blocking inference or speech on render loop; release camera and GL resources on exit.
- Never silently claim a test passed. Distinguish unit tests, actual hardware testing and manual checks not performed.
- Download only trusted model assets, record license and source, avoid runtime network dependency. Do not store or transmit webcam frames.

## Workflow
1. Inspect repo, Python version, installed packages and PROGRESS.md; establish smallest runnable vertical slice.
2. Implement current incomplete phase. Prefer boring reliable code over fancy abstractions.
3. Run available tests and smoke checks. Fix regressions before proceeding.
4. Update PROGRESS.md with evidence, known limitations and next action; include exact launch command.
5. If blocked by hardware or package compatibility, preserve working fallback and explain the blocker.
