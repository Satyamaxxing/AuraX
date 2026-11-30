# AuraX — Hand-Tracked Visual Effects

A real-time computer-vision playground that overlays glowing energy effects on tracked hands.

## Planned interaction
- Detect and track up to two hands from a webcam.
- Anchor an energy effect to each detected palm.
- Smooth landmark motion to reduce jitter.
- Render glow, particles and trails over the live camera feed.
- Add gesture-triggered effects after the basic tracking/rendering pipeline works.

## Project structure

```text
AuraX/
├── assets/
│   ├── effects/
│   └── sounds/
├── config/
│   └── settings.py
├── src/
│   ├── camera.py
│   ├── hand_tracker.py
│   ├── gesture_controller.py
│   ├── renderer.py
│   ├── effects/
│   │   ├── __init__.py
│   │   ├── energy_orb.py
│   │   ├── particle_system.py
│   │   └── glow.py
│   ├── utils/
│   │   ├── __init__.py
│   │   └── smoothing.py
│   └── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

```powershell
python -m src.main
```

The initial scaffold prints a setup message. We will implement and test each module in stages.

## Development milestones

1. Webcam capture and stable two-hand landmark detection.
2. Palm-centre and hand-orientation extraction.
3. Smooth motion tracking.
4. Energy orb rendering and alpha compositing.
5. Particle trails, glow and gesture-triggered effects.
6. Performance tuning and final UI polish.

## Controls (planned)

- `Q` / `Esc`: quit.
- Additional gesture and keyboard controls will be documented as they are implemented.

## Notes

- Put optional effect sprites and sound assets in `assets/`.
- Keep generated assets out of Git unless they are small and intentionally part of the project.
- Start with the live tracking pipeline; do not add expensive effects until tracking is stable.
