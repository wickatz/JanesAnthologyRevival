"""What import_flightgear.py takes from each FlightGear aircraft.

- mesh, animations, skin_files: files under the download folder; `skins` are the
  texture names the mesh uses for them, in the same order.
- fit: nose, tail, half span and the bottom of the lowered wheels of the imported
  aircraft, in its own units (`tore-app --aircraft-measurements`).
- drop, glass, gear, smooth: object names (or patterns) to leave out, draw as
  glass, show only with the gear down, and leave without panel lines.
- paint: untextured or missing-texture objects and their colors.
- heat: engine interiors that glow: where the glow ends and is full (metres aft),
  how strong it is, and the jet axis (metres out from the center, and up).
- extra: meshes from other files: file, object names, offset (aft, right, up).
- hinge: control surfaces whose published hinge lines miss the mesh.
- travel: share of a control's published travel to use.
- panels: strength of the panel lines the game adds to plain paint.
"""

import numpy as np
from PIL import Image


def f22_edges(image):
    """The livery's white leading edges become the light grey of the real ones."""
    p = np.asarray(image).astype(int)
    p = p.copy()
    top = p[: int(p.shape[0] * 0.66)]
    white = (top.min(-1) > 185) & (top.max(-1) - top.min(-1) < 12)
    top[white] = (176, 178, 181)
    # Panel outlines drawn in black become dark grey seams.
    ink = top.max(-1) < 90
    top[ink] = top[ink] // 2 + 48
    return Image.fromarray(p.astype(np.uint8))


DARK = (0.10, 0.10, 0.11)
PILOT = "Lee Elliott, Alexis Bory, David Bastien, pilot from the A-10 for FlightGear, GPL (version 2 text supplied)"
AIRCRAFT = {
    "a4": {
        "stem": "a4",
        "credit": ["Stuart Buchanan and others, A-4F for FlightGear, GPL (version 2 text supplied)", PILOT],
        "mesh": "Models/a4f.ac",
        "animations": "Models/a4f.xml",
        "skins": ["a4f-fuselage.png", "a4f-wing.png", "a4f-tail.png", "a4f-gear.png"],
        "skin_files": [f"Models/a4f-{n}.png" for n in ("fuselage", "wing", "tail", "gear")],
        "fit": (60, -60, 40, -26),
        "drop": ["Holdback"],
        "extra": [("Models/pilot.ac", ["Pilot"], (0.12, 0, -0.33))],
        "panels": 1.0,
    },
    "a10": {
        "stem": "a10",
        "credit": ["Lee Elliott, Alexis Bory, David Bastien, A-10 for FlightGear, GPL (version 2 text supplied)"],
        "mesh": "Models/A10-004-015l3.ac",
        "animations": "Models/A-10-model.xml",
        "skins": ["A-10-000.rgb", "A-10-000B.png"],
        "skin_files": ["Models/A-10-000.rgb", "Models/A-10-000B.png"],
        "fit": (71, -75, 81, -22),
        "drop": [
            "FTank*", "ExtLoads", "*-light-on", "*-lock-1", "*Formation*", "Pylons",
            "pave-*", "seeker", "UC-NFD-*",
            "*Glass-int",
        ],
        "extra": [("Models/pilot.ac", ["Pilot", "seat"], (0, 0, 0))],
        "panels": 0.35,
    },
    "f22": {
        "stem": "f22",
        "credit": ["Fabrizio Fracaroli, F-22 for FlightGear, GPL (version 2 text supplied)", PILOT],
        "mesh": "Models/Lockheed-Martin-FA-22A-Raptor.ac",
        "animations": "Models/F-22-JSBSIM-Model-File.xml",
        "skins": ["x5.png", "gear.png"],
        "skin_files": ["Models/Liveries/x5.png", "Models/gear.png"],
        "adjust": {0: f22_edges},
        "fit": (117, -72, 63.5, -23),
        "drop": ["hud*", "screen*", "pilot-view", "landing-lights"],
        "paint": [(["cockpit"], DARK)],
        "extra": [("Models/pilot.ac", ["Pilot"], (-8.12, 0, -0.98))],
        "glass_color": (0.50, 0.36, 0.16),
        "hinge": ["*-rudder", "*-aileron", "*-flap"],
        "travel": {"rudder": 0.6, "brake": 0.6},
        "heat": {
            "reheat-box": (6.6, 5.6, 1.0, 0.62, -0.72),
            "vector-base-*": (7.2, 6.0, 0.8, 0.62, -0.74),
            "*-vector": (7.35, 6.2, 0.7, 0.62, -0.74),
        },
        "panels": 1.1,
    },
}
