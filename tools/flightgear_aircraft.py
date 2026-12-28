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
- steps: hinges the source lacks, for the right side: object names, control,
  pivot, axis, and (control, degrees) pairs.
- added: meshes made here: name, color, points, faces.
- tint: replacements for material colors.
- flame: this model's nozzle exit (metres aft, up) and where the game's own
  flame starts (its units forward, up).
- panels: strength of the panel lines the game adds to plain paint.
"""

import math

import numpy as np
from PIL import Image


def well(name, color, front, back, inner, outer, top):
    """An open box seen from below; `inner` and `outer` are (right, up) of the
    lower edges of its walls."""
    points = [
        (x, y, z)
        for x in (front, back)
        for y, z in ((inner[0], inner[1]), (inner[0], top), (outer[0], top), (outer[0], outer[1]))
    ]
    faces = [(1, 5, 6, 2), (0, 4, 5, 1), (2, 6, 7, 3), (0, 1, 2, 3), (7, 6, 5, 4)]
    if outer[0] < inner[0]:
        faces = [f[::-1] for f in faces]
    return name, color, points, faces


def missile(name, front, right, up, length=3.6, radius=0.09, sides=12):
    """A missile hung in a bay."""
    rows = [(0, 0.004), (0.18, 0.5), (0.42, 1), (length, 1), (length, 0.004)]
    points = [
        (front + x, right + radius * r * math.cos(a), up + radius * r * math.sin(a))
        for x, r in rows
        for a in (2 * math.pi * i / sides for i in range(sides))
    ]
    faces = [
        (r * sides + i, (r + 1) * sides + i, (r + 1) * sides + (i + 1) % sides, r * sides + (i + 1) % sides)
        for r in range(len(rows) - 1)
        for i in range(sides)
    ]
    faces = [f[::-1] for f in faces]
    for x, chord, reach in ((1.5, 0.35, 0.2), (length - 0.35, 0.3, 0.2)):
        for i in range(4):
            a = math.pi / 4 + i * math.pi / 2
            at = lambda aft, out: (
                front + aft, right + out * math.cos(a), up + out * math.sin(a)
            )
            base = len(points)
            points += [at(x, radius * 0.9), at(x + chord, radius * 0.9), at(x + chord, reach), at(x + chord * 0.7, reach)]
            faces += [(base, base + 1, base + 2, base + 3), (base + 3, base + 2, base + 1, base)]
    return name, (0.72, 0.73, 0.74), points, faces


def disc(name, color, aft, right, up, radius, sides=24):
    """A round plate across the engine axis."""
    turn = [2 * math.pi * i / sides for i in range(sides)]
    points = [(aft, right + radius * math.cos(a), up + radius * math.sin(a)) for a in turn]
    return name, color, points, [tuple(range(sides))]


def a10_greys(image):
    """The lighter of the two greys is cream in the source."""
    p = np.asarray(image).astype(float)
    warm = np.clip((p[..., 0] - p[..., 2]) / 12, 0, 1) * (np.ptp(p, axis=-1) < 40)
    level = p.mean(-1) * 0.875
    grey = np.stack([level * 0.975, level * 1.0, level * 1.02], -1)
    return Image.fromarray((p + (grey - p) * warm[..., None]).clip(0, 255).astype(np.uint8))


def f22_edges(image):
    """The livery's white leading edges become the light grey of the real ones."""
    p = np.asarray(image).astype(int)
    p = p.copy()
    top = p[: int(p.shape[0] * 0.66)]
    white = (top.min(-1) > 185) & (top.max(-1) - top.min(-1) < 12)
    top[white] = (176, 178, 181)
    # Panel outlines drawn in black become dark grey seams.
    ink = top.max(-1) < 90
    top[ink] = top[ink] // 3 + 78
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
        "adjust": {0: a10_greys, 1: a10_greys},
        "extra": [("Models/pilot.ac", ["Pilot", "seat"], (0, 0, 0))],
        # Between the fans and the glowing turbines behind them.
        "added": [disc(f"core{y}", (0.02, 0.02, 0.02), 9.828, y, 1.215, 0.36) for y in (-1.47, 1.47)],
        "heat": {
            "?ETurbineInside": (13.0, 11.0, 1.0, 1.47, 1.13),
            "?TurbineCap": (13.0, 11.0, 1.0, 1.47, 1.2),
            "?EnginePodExdisk": (13.4, 11.9, 1.0, 1.47, 1.13),
        },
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
        "controls": [(r"surface-positions/(left|right)-taileron-pos-norm", "elevator")],
        "steps": [
            # Folding doors under the main weapon bay.
            (["down-missile-bay-door-*"], "bay", (0, 1.055, -1.68), (1, 0, 0), [(0, 0), (1, 92)]),
            (["down-missile-bay-door-[24]"], "bay", (0, 0.365, -1.68), (1, 0, 0), [(0, 0), (1, 165)]),
            (["*-main-door-up"], "gear", (1.61, 2.55, -0.73), (1, 0, 0), [(0, 0), (0.35, 95), (1, 95)]),
            (["*-main-door-down"], "gear", (1.75, 0.78, -1.67), (1, 0, 0), [(0, 0), (0.35, -85), (1, -85)]),
        ],
        "added": [
            well("bay", (0.66, 0.67, 0.67), -2.5, 1.74, (-1.04, -1.67), (1.04, -1.67), -1.15),
            *(missile(f"missile{y}", -2.2, y, -1.42) for y in (-0.72, -0.25, 0.25, 0.72)),
            well("wheel-well-r", (0.62, 0.63, 0.63), 1.70, 2.94, (0.82, -1.55), (2.0, -1.12), -0.75),
            well("wheel-well-l", (0.62, 0.63, 0.63), 1.70, 2.94, (-0.82, -1.55), (-2.0, -1.12), -0.75),
        ],
        "gear": ["wheel-well-*"],
        "tint": {(0.318, 0.349, 0.427): (0.36, 0.37, 0.38)},
        "flame": ((7.0, -0.74), (-48, 0)),
        "travel": {"rudder": 0.6, "brake": 0.6},
        "heat": {
            "reheat-box": (6.35, 4.9, 1.0, 0.62, -0.72),
            "F119-PW-1": (5.6, 5.0, 1.0, 0.62, -0.72),
            "vector-base-*": (7.2, 6.0, 0.8, 0.62, -0.74),
            "*-vector": (7.35, 6.2, 0.7, 0.62, -0.74),
        },
        "panels": 1.1,
    },
}
