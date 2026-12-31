#!/usr/bin/env python3
"""Draw the detailed X-29, X-31, X-32, Yak-141, F-47, F/A-XX and our own XR-10, for which no open model was found.

Lofted from published dimensions with the drawing tools of make_a7_model.py;
only the pilot comes from the FlightGear A-10 (see flightgear_aircraft.py).

    python3 tools/make_drawn_models.py x29|x31|x32|yak141 A10_DOWNLOAD_DIR assets/aircraft/models

Lengths are metres aft of the nose, right of the center and above the engine axis.
"""

import argparse
import contextlib
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import make_a7_model as kit
from flightgear_aircraft import PILOT
from import_flightgear import Step, assemble, write

SIDE = 4096
STEEL, LEG = (0.55, 0.56, 0.58), (0.78, 0.79, 0.79)
FRAME = (0.30, 0.32, 0.33)
HOT, METAL = (0.09, 0.08, 0.08), (0.30, 0.29, 0.28)


def canvas(front, length):
    kit.SIDE, kit.FRONT, kit.SCALE = SIDE, front, SIDE / length


# -------------------------------------------------------------------- shapes


@contextlib.contextmanager
def placed(move):
    """What is drawn inside, with its points moved by `move`."""
    first, done = len(kit.meshes), {}
    yield
    for mesh in kit.meshes[first:]:
        if id(mesh.points) not in done:
            done[id(mesh.points)] = (mesh.points, move(np.array(mesh.points, float)))
        mesh.points = done[id(mesh.points)][1]


def loft(name, rows, step=0.12, count=48, bend=None, arc=None, blunt=False, grow=0.0, **more):
    """A body through (x, y, half width, bottom, top, middle, squareness) rows."""
    first, last = rows[0][0], rows[-1][0]
    xs = np.linspace(first, last, max(2, round((last - first) / step) + 1))
    if blunt:
        xs = first + (xs - first) ** 2 / (last - first)
    turn = dict(count=count) if arc is None else dict(count=count, start=arc[0], end=arc[1])
    loops = []
    for x in xs:
        _, y, w, low, high, middle, power = kit.curve(rows, x)
        loop = np.array(kit.ring(x, w + grow, low, high + grow, middle, power, **turn)) + [0, y, 0]
        loops.append(bend(loop) if bend else loop)
    kit.add(name, np.concatenate(loops), [t[::-1] for t in kit.grid(len(xs), count, arc is None)], **more)
    return loops[0]


def mouth(name, loop, depth, lip, thick=0.05):
    """An intake's rounded lip and the duct that turns dark behind it."""
    middle, n = loop.mean(0), len(loop)
    rows = [
        (loop - middle) * k + middle + [x, 0, 0]
        for x, k in ((0, 1.0), (-thick, 0.985), (-thick * 1.3, 0.95), (-thick, 0.915), (0.1, 0.90), (depth, 0.72))
    ]
    kit.add(name + "-lip", np.concatenate(rows[:4]), kit.grid(4, n), texture=None, color=lip)
    kit.add(name + "-duct", np.concatenate(rows[3:]), kit.grid(3, n), texture=None, color=(0.30, 0.31, 0.32))
    back = np.concatenate([rows[-1], [middle + [depth, 0, 0]]])
    kit.add(name + "-fan", back, [(i, (i + 1) % n, n) for i in range(n)], texture=None, color=(0.03, 0.03, 0.035))


def cockpit(rows, split, seat):
    """Windscreen, canopy, their frames, the panel's hood and the seat."""
    rows = [(x, 0, *rest) for x, *rest in rows]
    first, last, arc = rows[0][0], rows[-1][0], (0.0, math.pi)
    cut = lambda a, b: [tuple(kit.curve(rows, x)) for x in np.linspace(a, b, 8)]
    glass = dict(step=0.06, count=25, arc=arc, texture=None, crease=60, material=kit.GLASS)
    loft("windshield", cut(first, split - 0.03), **glass)
    loft("canopy", cut(split + 0.03, last - 0.07), **glass)
    for k, (a, b) in enumerate(((split - 0.045, split + 0.045), (last - 0.09, last))):
        loft(f"frame-{k}", cut(a, b), step=0.03, count=25, arc=arc, grow=0.012, texture=None, color=FRAME)
    for side in (-1, 1):
        edge = [kit.curve(rows, x) for x in np.linspace(first, last, 24)]
        points = [
            (x, side * (w + d), z + h) for x, _, w, _, _, z, _ in edge for d, h in ((0.02, -0.14), (0.012, 0.045), (-0.03, 0.045))
        ]
        t = kit.grid(len(edge), 3, closed=False)
        kit.add(f"sill{side}", points, t if side < 0 else [q[::-1] for q in t], texture=None, color=FRAME)
    _, _, w, _, high, z, _ = kit.curve(rows, split)
    w, hood = w * 0.72, z + (high - z) * 0.42
    kit.plate("hood", [(split - 0.35, -w, hood - 0.10), (split - 0.35, w, hood - 0.10), (split + 0.1, w, hood), (split + 0.1, -w, hood)], 0.10, texture=None, color=(0.04, 0.04, 0.045))
    kit.plate("headup", [(split - 0.1, -0.09, hood), (split - 0.1, 0.09, hood), (split + 0.02, 0.09, hood + 0.2), (split + 0.02, -0.09, hood + 0.2)], 0.01, texture=None, material=kit.GLASS)
    x, top = seat
    kit.plate("seat", [(x, -0.2, top - 0.75), (x, 0.2, top - 0.75), (x + 0.16, 0.16, top), (x + 0.16, -0.16, top)], 0.11, texture=None, color=(0.10, 0.11, 0.10))


def wheels(nose, main, ground, belly):
    """nose: (x, radius, y or 0 for one wheel); main: (x, y, radius, leg root y and z)."""
    x, r, apart = nose
    n = "gear-nose"
    for side in (-1, 1) if apart else (0,):
        kit.wheel(f"{n}{side}", (x, side * apart, ground + r), r, r * 0.55)
    kit.tube(n + "-leg", (x, 0, belly + 0.1), (x, 0, (belly + ground) / 2), 0.065, color=LEG)
    fork = ground + r * (1 if apart else 2.15)
    kit.tube(n + "-ram", (x, 0, (belly + ground) / 2 + 0.05), (x, 0, fork), 0.045, color=STEEL)
    if apart:
        kit.tube(n + "-axle", (x, -apart, ground + r), (x, apart, ground + r), 0.03, color=STEEL)
    else:
        for side in (-1, 1):
            kit.tube(f"{n}-fork{side}", (x, side * 0.03, fork), (x, side * r * 0.36, ground + r), 0.028, color=STEEL)
    kit.tube(n + "-brace", (x + 0.6, 0, belly + 0.05), (x + 0.02, 0, (belly + ground) / 2 + 0.05), 0.032, color=LEG)
    kit.lathe(n + "-lamp", (x - 0.09, 0, (belly + ground) / 2 + 0.1), (-1, 0, 0), [(-0.03, 0.05), (0.04, 0.07), (0.045, 0.01)], count=16, color=(0.9, 0.9, 0.85))
    x, y, r, root_y, root_z = main
    hub = ground + r
    for side in (-1, 1):
        m = f"gear-main{side}"
        knee = np.array((x, side * (y - r * 0.55), hub + (root_z - hub) * 0.42))
        kit.wheel(m, (x, side * y, hub), r, r * 0.62)
        kit.tube(m + "-leg", (x - 0.08, side * root_y, root_z), knee, 0.08, color=LEG)
        kit.tube(m + "-ram", knee + [0, 0, 0.05], (x, side * (y - r * 0.45), hub), 0.052, color=STEEL)
        kit.tube(m + "-axle", (x, side * (y - r * 0.5), hub), (x, side * y, hub), 0.04, color=STEEL)
        kit.tube(m + "-brace", (x - 0.75, side * root_y, root_z), knee + [-0.03, 0, 0.08], 0.036, color=LEG)


def turn(channel, pivot, axis, table):
    axis = np.array(axis, float) / np.linalg.norm(axis)
    return Step("turn", channel, np.array(pivot, float), axis, [(x, math.radians(y)) for x, y in table])


def full(y):
    return [(-1, -y), (0, 0), (1, y)]


def hinged(wing, side, share, a, b):
    """A hinge line along the wing: its inner end and its direction to the right."""
    ends = [
        np.array([lead + (trail - lead) * share, side * y, z])
        for y, lead, trail, z in (wing(a), wing(b))
    ]
    return ends[0], (ends[1] - ends[0]) * side


def gear_steps(nose, main, belly):
    parts = lambda start: [n for m in kit.meshes for n in m.names if n.startswith(start)]
    out = [
        (parts("gear-nose"), "gear"),
        (parts("gear-nose"), turn("gear", (nose[0], 0, belly + 0.2), (0, 1, 0), [(0, -96), (0.35, -96), (1, 0)])),
    ]
    x, _, _, root_y, root_z = main
    for side in (-1, 1):
        names = parts(f"gear-main{side}")
        out += [
            (names, "gear"),
            (names, turn("gear", (x, side * root_y, root_z), (0, 1, 0), [(0, 96), (0.35, 96), (1, 0)])),
            (names, turn("gear", (x, side * root_y, root_z), (1, 0, 0), [(0, side * -28), (0.35, side * -28), (0.8, 0)])),
        ]
    return out


# --------------------------------------------------------------------- paint


def pictures(base, scene, seed):
    """The side, top and bottom pictures. `scene(view, d, at, kind)` paints one:
    kind is left, right, top or bottom, and `at` gives texels for metres. A right
    side is painted nose left like the left one, and lettered after it is turned."""
    s, half = kit.SCALE, SIDE // 2
    out = []
    side = Image.new("RGB", (SIDE, SIDE))
    for right in (False, True):
        view = Image.new("RGB", (SIDE, half), base)
        at = lambda x, z: ((x - kit.FRONT) * s, (3.0 - z) * s)
        letters = scene(view, at, "right" if right else "left") or (lambda *_: None)
        view = kit.wear(view.resize((SIDE, SIDE)), seed + right).resize((SIDE, half))
        if right:
            view = view.transpose(Image.FLIP_LEFT_RIGHT)
        letters(view, (lambda x, z: (SIDE - at(x, z)[0], at(x, z)[1])) if right else at)
        side.paste(view, (0, half if right else 0))
    out.append(side)
    for kind in ("top", "bottom"):
        view = Image.new("RGB", (SIDE, SIDE), base)
        at = lambda x, y: ((x - kit.FRONT) * s, half + y * s)
        letters = scene(view, at, kind) or (lambda *_: None)
        view = kit.wear(view, seed + 2 + (kind == "top"))
        letters(view, at)
        out.append(view)
    return out


def joints(view, lines, tone=(70, 76, 81), strength=120):
    """Panel joints: dark, thin and a little soft."""
    mask = Image.new("L", view.size, 0)
    d = ImageDraw.Draw(mask)
    for points in lines:
        d.line(points, fill=strength, width=3)
    view.paste(tone, (0, 0), mask.filter(ImageFilter.GaussianBlur(0.8)))


def box(at, x, z, w, h):
    return [at(x, z), at(x + w, z), at(x + w, z + h), at(x, z + h), at(x, z)]


def blots(view, at, tone, shapes):
    """Camouflage patches with a slightly soft, wavy edge."""
    mask = Image.new("L", view.size, 0)
    d = ImageDraw.Draw(mask)
    for shape in shapes:
        d.polygon([at(*p) for p in shape], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(0.16 * kit.SCALE)).point(lambda v: 255 if v > 127 else 0)
    view.paste(tone, (0, 0), mask.filter(ImageFilter.GaussianBlur(3)))


def red_star(d, x, y, r):
    for size, tone in ((1.22, (150, 30, 30)), (1.12, (226, 226, 222)), (1.0, (178, 30, 30))):
        points = []
        for i in range(10):
            k = r * size * (1 if i % 2 == 0 else 0.42)
            a = -math.pi / 2 + i * math.pi / 5
            points.append((x + k * math.cos(a), y + k * math.sin(a)))
        d.polygon(points, fill=tone)


def ghost_star(view, x, y, r, ink, paper):
    """The insignia as a grey outline, its bars across the aircraft."""
    d = ImageDraw.Draw(view)
    wide = max(2, int(r * 0.09))
    d.rectangle((x - r * 0.42, y - r * 2, x + r * 0.42, y + r * 2), outline=ink, width=wide)
    d.ellipse((x - r * 1.08, y - r * 1.08, x + r * 1.08, y + r * 1.08), fill=ink)
    points = []
    for i in range(10):
        k = r if i % 2 == 0 else r * 0.382
        a = math.pi + i * math.pi / 5
        points.append((x + k * math.cos(a), y + k * math.sin(a)))
    d.polygon(points, fill=paper)


# ---------------------------------------------------------------------- X-31


class X31:
    ground, belly = -1.85, -1.03
    nose_gear, main_gear = (4.75, 0.25, 0.12), (8.55, 1.12, 0.32, 0.55, -0.72)

    @staticmethod
    def wing(y):
        """A delta with its crank at 1.95."""
        lead = 5.25 + (y - 0.6) * 1.51 if y < 1.95 else 7.29 + (y - 1.95) * 1.0
        return (y, lead, 10.42 - (y - 0.6) * 0.09, -0.46)

    @staticmethod
    def fin(z):
        return (z, 9.05 + (z - 0.7) * 1.2, 11.75 + (z - 0.7) * 0.30, 0)

    def draw(self):
        canvas(-0.8, 14.0)
        chin = loft("body", [
            (3.45, 0, 0.47, -1.00, -0.50, -0.75, 3.6), (3.8, 0, 0.50, -1.03, -0.42, -0.74, 3.6),
            (4.5, 0, 0.56, -1.06, 0.00, -0.60, 3.4), (5.4, 0, 0.61, -1.05, 0.42, -0.45, 3.2),
            (6.4, 0, 0.645, -1.03, 0.70, -0.27, 3.1),
            (7.5, 0, 0.66, -1.00, 0.78, -0.15, 3.0), (9.5, 0, 0.65, -0.90, 0.76, -0.08, 2.8),
            (11.0, 0, 0.58, -0.66, 0.66, 0, 2.3), (12.0, 0, 0.49, -0.49, 0.49, 0, 2.0),
        ], bend=lambda p: p + np.outer(np.clip((4.4 - p[:, 0]) / 0.95, 0, 1) * (p[:, 2] + 0.75) * -0.45, [1, 0, 0]))
        mouth("intake", chin, 2.2, (0.36, 0.38, 0.40))
        loft("nose", [
            (0.0, 0, 0.005, -0.055, -0.045, -0.05, 2), (0.4, 0, 0.10, -0.15, 0.06, -0.05, 2),
            (1.2, 0, 0.26, -0.29, 0.26, -0.03, 2), (2.0, 0, 0.39, -0.39, 0.42, 0.0, 2),
            (2.6, 0, 0.46, -0.44, 0.54, 0.03, 2.1), (3.4, 0, 0.52, -0.47, 0.64, 0.05, 2.2),
            (4.4, 0, 0.57, -0.49, 0.71, 0.05, 2.4), (5.2, 0, 0.58, -0.48, 0.725, 0.05, 2.5),
            (6.1, 0, 0.58, -0.45, 0.73, 0.05, 2.6), (7.2, 0, 0.50, -0.36, 0.60, 0.05, 2.6),
        ], blunt=True, step=0.09)
        kit.tube("probe", (0.12, 0, -0.05), (-0.62, 0, -0.05), 0.028, taper=0.45, color=STEEL)
        loft("spine", [
            (4.60, 0, 0.36, 0.3, 1.02, 0.58, 2.1), (5.5, 0, 0.34, 0.3, 1.00, 0.6, 2.1), (7.0, 0, 0.29, 0.3, 0.95, 0.6, 2.1),
            (9.0, 0, 0.21, 0.3, 0.87, 0.6, 2.0), (11.2, 0, 0.10, 0.3, 0.72, 0.55, 2.0),
        ])
        cockpit([
            (2.20, 0.25, 0.36, 0.475, 0.42, 2), (2.6, 0.345, 0.42, 0.82, 0.48, 2), (3.0, 0.385, 0.46, 1.01, 0.52, 2),
            (3.5, 0.40, 0.48, 1.11, 0.54, 2), (4.1, 0.39, 0.5, 1.10, 0.56, 2), (4.65, 0.355, 0.5, 1.02, 0.57, 2),
        ], 2.85, (3.98, 0.93))
        kit.lathe("nozzle", (12.0, 0, 0), (1, 0, 0), [(-0.05, 0.47), (0.10, 0.455), (0.42, 0.39), (0.43, 0.37), (0.40, 0.36)], color=METAL)
        kit.lathe("burner", (12.0, 0, 0), (1, 0, 0), [(0.40, 0.36), (0, 0.38), (-1.0, 0.37), (-1.0, 0.01)], inside=True, color=HOT)
        # Three paddles steer the jet: two above, beside the fin, and one below.
        for k, angle in enumerate((-90, 35, 145)):
            a = math.radians(angle)
            out, along = np.array([0, math.cos(a), math.sin(a)]), np.array([0, -math.sin(a), math.cos(a)])
            root, tip = np.array([11.95, 0, 0]) + out * 0.53, np.array([12.72, 0, 0]) + out * 0.60
            kit.plate(f"paddle{k}", [root - along * 0.24, root + along * 0.24, tip + along * 0.17, tip - along * 0.17], 0.045, texture=None, color=(0.10, 0.10, 0.11))
            kit.tube(f"paddle{k}-arm", np.array([11.35, 0, 0]) + out * 0.60, np.array([12.1, 0, 0]) + out * 0.57, 0.05, color=(0.42, 0.44, 0.46))
        rows = lambda *ys: [self.wing(y) for y in ys]
        for side, label in ((-1, "l"), (1, "r")):
            slab = lambda name, *a, **more: kit.slab(f"{name}-{label}", *a, side=side, **more)
            slab("wing", rows(0.45, 0.85), 0, 1, 0.72)
            slab("droop-in", rows(0.86, 1.3, 1.94), 0, 0.09, 0.72)
            slab("droop-out", rows(1.96, 2.7, 3.5), 0, 0.13, 0.72)
            slab("wing", rows(0.85, 1.3, 1.949), 0.085, 0.86, 0.72)
            slab("wing", rows(1.951, 2.7, 3.5), 0.125, 0.80, 0.72)
            slab("elevon-in", rows(0.87, 1.3, 1.94), 0.866, 1, 0.72)
            slab("elevon-out", rows(1.97, 2.7, 3.48), 0.808, 1, 0.72)
            slab("wing", rows(3.5, 3.60), 0, 1, 0.7)
            loft(f"rail-{label}", [
                (8.2, side * 3.63, 0.01, -0.48, -0.44, -0.46, 2), (8.45, side * 3.63, 0.05, -0.52, -0.40, -0.46, 2.6),
                (10.2, side * 3.63, 0.05, -0.52, -0.40, -0.46, 2.6), (10.45, side * 3.63, 0.03, -0.49, -0.43, -0.46, 2.6),
            ], count=14)
            slab("canard", [(0.40, 2.25, 3.30, 0.02), (0.9, 2.72, 3.36, 0.02), (1.32, 3.12, 3.42, 0.02)], 0, 1, 0.75)
            kit.plate(f"brake-{label}", [(9.75, side * 0.655, 0.10), (10.75, side * 0.60, 0.10), (10.75, side * 0.545, 0.46), (9.75, side * 0.60, 0.50)][::side], 0.03)
            kit.plate(f"strake-{label}", [(10.5, side * 0.52, -0.38), (11.9, side * 0.42, -0.30), (11.9, side * 0.72, -0.34), (11.2, side * 0.74, -0.40)], 0.03)
            color = (0.75, 0.05, 0.04) if side < 0 else (0.04, 0.55, 0.15)
            kit.lathe(f"light-{label}", (8.7, side * 3.68, -0.46), (0, side, 0), [(-0.02, 0.045), (0.02, 0.04), (0.04, 0.01)], count=12, color=color)
            kit.plate(f"door-nose{side}", [(4.0, side * 0.17, self.belly - 0.02), (5.1, side * 0.17, self.belly - 0.035), (5.1, side * 0.01, self.belly - 0.04), (4.0, side * 0.01, self.belly - 0.025)][::side], 0.02)
            kit.plate(f"door-main{side}", [(7.6, side * 0.62, -0.86), (8.9, side * 0.62, -0.80), (8.9, side * 0.36, -0.94), (7.6, side * 0.36, -1.0)][::side], 0.02)
        kit.slab("fin", [self.fin(z) for z in (0.62, 0.92)], 0, 1, 0.8, upright=True)
        kit.slab("fin", [self.fin(z) for z in (0.92, 1.6, 2.30)], 0, 0.76, 0.8, upright=True)
        kit.slab("rudder", [self.fin(z) for z in (0.93, 1.6, 2.29)], 0.77, 1, 0.8, upright=True)
        kit.slab("fin", [self.fin(z) for z in (2.30, 2.62)], 0, 1, 0.8, upright=True)
        for x, z in ((5.6, 0.99), (1.7, -0.40)):
            s = 1 if z > 0 else -1
            kit.slab("blade", [(z, x, x + 0.28, 0), (z + s * 0.2, x + 0.16, x + 0.27, 0)], 0, 1, 1.4, upright=True)

    def controls(self):
        out = [(["rudder"], turn("rudder", *kit.hinge(lambda z: self.fin(z)[1:3], 0.93, 2.29, 0.77), full(24)))]
        for side, label in ((-1, "l"), (1, "r")):
            for part, share, a, b in (("in", 0.866, 0.87, 1.94), ("out", 0.808, 1.97, 3.48)):
                line = hinged(self.wing, side, share, a, b)
                out += [([f"elevon-{part}-{label}"], turn(c, *line, full(16))) for c in ("elevator", "aileron")]
            for part, share, a, b in (("in", 0.09, 0.86, 1.94), ("out", 0.13, 1.96, 3.5)):
                out.append(([f"droop-{part}-{label}"], turn("flaps", *hinged(self.wing, side, share, a, b), [(0, 0), (1, -24)])))
            out += [
                ([f"brake-{label}"], turn("brake", (9.75, side * 0.63, 0.3), (0, -0.1, 1), [(0, 0), (1, side * 48)])),
                ([f"door-nose{side}"], turn("gear", (4.5, side * 0.17, self.belly), (1, 0, 0), [(0, 0), (0.35, side * 85), (1, side * 85)])),
                ([f"door-main{side}"], turn("gear", (8.2, side * 0.62, -0.83), (1, 0, 0), [(0, 0), (0.35, side * 80), (1, side * 80)])),
            ]
        return out + gear_steps(self.nose_gear, self.main_gear, self.belly)

    def paint(self):
        light, dark, ink = (176, 180, 182), (122, 128, 133), (62, 67, 72)
        ribs = (1.0, 1.75, 2.5, 3.4, 4.7, 5.5, 6.4, 7.3, 8.2, 9.1, 9.9, 10.7, 11.4)

        def scene(view, at, kind):
            d = ImageDraw.Draw(view)
            upright = kind in ("left", "right")
            d.rectangle((*at(-0.8, 3 if upright else -6), *at(0.95, -3 if upright else 6)), fill=(74, 78, 82))
            if upright:
                # Darker above, with a soft edge down the side.
                shade = Image.new("L", view.size)
                ImageDraw.Draw(shade).polygon([at(0.95, 0.22), at(4.5, 0.30), at(12, 0.34), at(14, 3), at(0.95, 3)], fill=255)
                view.paste(dark, (0, 0), shade.filter(ImageFilter.GaussianBlur(14)))
                d = ImageDraw.Draw(view)
                d.rectangle((*at(-0.8, 3), *at(0.95, -3)), fill=(74, 78, 82))
                d.rectangle((*at(11.55, 0.6), *at(13, -0.6)), fill=(96, 97, 98))
                lines = [[at(x, 0.72), at(x, -1.0)] for x in ribs]
                lines += [[at(1.0, 0.04), at(11.5, 0.12)], [at(4.6, 0.45), at(11.4, 0.42)], [at(3.7, -0.78), at(10.8, -0.62)]]
                lines += [box(at, *b) for b in (
                    (1.2, -0.12, 0.45, 0.2), (2.0, -0.2, 0.35, 0.2), (3.6, -0.1, 0.5, 0.28), (5.7, 0.14, 0.5, 0.24), (6.6, -0.2, 0.55, 0.28), (7.6, 0.16, 0.4, 0.22),
                    (8.5, -0.1, 0.45, 0.2), (9.75, 0.10, 1.0, 0.38), (10.9, -0.25, 0.4, 0.3),
                )]
                lines += [[at(9.7, 1.25), at(11.9, 1.28)], [at(10.6, 1.9), at(12.1, 1.94)], [at(10.5, 0.9), at(11.6, 2.35)]]
                joints(view, lines)
                d = ImageDraw.Draw(view)
                # The black and yellow chequers of the original on the fin's tip.
                for i in range(18):
                    for j in range(3):
                        d.rectangle((*at(11.0 + i * 0.1, 2.63 - j * 0.1), *at(11.1 + i * 0.1, 2.53 - j * 0.1)), fill=(214, 178, 40) if (i + j) % 2 else (34, 35, 37))
                d.polygon([at(3.55, -0.42), at(3.64, -0.42), at(3.84, -1.1), at(3.75, -1.1)], fill=(150, 40, 38))
            else:
                if kind == "top":
                    d.rectangle((*at(0.95, -7), *at(14, 7)), fill=dark)
                    d.polygon([at(0.95, -0.10), at(2.4, -0.26), at(2.4, 0.26), at(0.95, 0.10)], fill=(60, 63, 66))
                    d.rectangle((*at(2.2, -0.36), *at(4.62, 0.36)), fill=(38, 39, 41))
                d.rectangle((*at(11.55, -0.6), *at(13, 0.6)), fill=(96, 97, 98))
                lines = [[at(x, -0.64), at(x, 0.64)] for x in ribs]
                for s in (-1, 1):
                    edge = lambda y, k: at(self.wing(y)[1] + (self.wing(y)[2] - self.wing(y)[1]) * k, s * y)
                    lines += [[edge(0.7, k), edge(1.95, k), edge(3.55, k)] for k in (0.30, 0.55, 0.76)]
                    lines += [[edge(y, 0.1), edge(y, 0.8)] for y in (1.2, 1.95, 2.6, 3.1)]
                    lines += [[at(5.0, s * 0.42), at(11.2, s * 0.34)]]
                    if kind == "bottom":
                        lines += [box(at, 7.6, min(s * 0.36, s * 0.62), 1.3, 0.26)]
                joints(view, lines)

            def letters(view, at):
                d = ImageDraw.Draw(view)
                size = lambda m: int(m * kit.SCALE)
                if upright:
                    kit.stamp(view, "X-31", *at(10.95, 1.55), size(0.34), ink)
                    kit.stamp(view, "164584", *at(10.75, 1.05), size(0.14), ink)
                    kit.stamp(view, "31", *at(1.5, 0.02), size(0.24), ink)
                    kit.stamp(view, "RESCUE", *at(3.2, 0.30), size(0.06), (176, 150, 40))
                    kit.stamp(view, "DANGER", *at(4.15, -0.62), size(0.06), (150, 40, 38))
                    kit.star(view, *at(7.0, 0.02), size(0.19))
                else:
                    kit.star(view, *at(9.2, -2.45 if kind == "top" else 2.45), size(0.27))
            return letters

        return pictures(light, scene, 21)

    config = {
        "stem": "f31",
        "extra": [("Models/a10pilot.ac", ["Pilot", "seat"], (0.60, 0, -0.62), -0.45)],
        "fit": (82, -46, 31, -16),
        "flame": ((12.43, 0.0), (-41, 2)),
        "heat": {"burner": (12.4, 11.0, 0.9, 0.0, 0.0), "nozzle": (12.43, 12.0, 0.4, 0.0, 0.0)},
        # Opposite to the elevons.
        "moves": [(["canard-?"], "turn", "elevator", (2.95, 0, 0.02), (0, 1, 0), [(-1, -0.28), (1, 0.28)])],
    }


# ---------------------------------------------------------------------- X-29


def worm(view, at, x, z, long, tall, ink, forward):
    """The agency's old rounded letters, NASA, as strokes around a middle."""
    d = ImageDraw.Draw(view)
    stroke, w, gap = tall * 0.24, long * 0.21, long * 0.053
    flip = 1 if forward else -1
    for k, kind in enumerate("NASA"):
        x0 = -long / 2 + k * (w + gap)
        arc = lambda cx, cz, r, a, b: [(cx + r * math.cos(math.radians(a + (b - a) * i / 10)), cz + r * math.sin(math.radians(a + (b - a) * i / 10))) for i in range(11)]
        r, top, low = w * 0.22, tall / 2, -tall / 2
        if kind == "N":
            path = [(x0, low), (x0, top - r)] + arc(x0 + r, top - r, r, 180, 40) + arc(x0 + w - r, low + r, r, 220, 360) + [(x0 + w, top)]
        elif kind == "A":
            path = [(x0, low)] + arc(x0 + w / 2, top - r * 0.6, r * 0.6, 160, 20) + [(x0 + w, low)]
        else:
            q = tall / 4
            path = [(x0 + w, top)] + arc(x0 + q, top - q, q, 90, 270) + arc(x0 + w - q, low + q, q, 90, -90) + [(x0, low)]
        dots = [at(x + flip * a, z + b) for a, b in path]
        d.line(dots, fill=ink, width=int(stroke * kit.SCALE), joint="curve")


class X29:
    ground, belly = -1.80, -0.80
    nose_gear, main_gear = (4.55, 0.24, 0.0), (9.75, 1.02, 0.33, 0.50, -0.62)

    @staticmethod
    def wing(y):
        """Swept back at the root, then forward to the tip."""
        lead = 8.05 + (y - 0.8) * 1.45 if y < 1.62 else 9.24 - (y - 1.62) * 0.555
        return (y, lead, 11.72 - (y - 0.8) * 0.80, 0.30)

    @staticmethod
    def fin(z):
        return (z, 10.60 + (z - 0.6) * 1.05, 13.72 + (z - 0.6) * 0.27, 0)

    def draw(self):
        canvas(-1.9, 17.2)
        loft("nose", [
            (0.0, 0, 0.005, -0.265, -0.255, -0.26, 2), (0.4, 0, 0.115, -0.36, -0.12, -0.25, 2),
            (1.1, 0, 0.26, -0.50, 0.08, -0.22, 2), (1.9, 0, 0.375, -0.60, 0.26, -0.18, 2.05),
            (2.7, 0, 0.45, -0.68, 0.40, -0.14, 2.15), (3.6, 0, 0.50, -0.73, 0.50, -0.10, 2.3),
            (4.8, 0, 0.53, -0.76, 0.56, -0.08, 2.5), (6.2, 0, 0.56, -0.78, 0.60, -0.05, 2.7),
            (7.6, 0, 0.58, -0.78, 0.62, 0.0, 2.8),
        ], blunt=True, step=0.09)
        kit.tube("probe", (0.12, 0, -0.26), (-1.78, 0, -0.26), 0.035, taper=0.35, color=(0.86, 0.86, 0.85))
        for side in (-1, 1):
            kit.plate(f"vane{side}", [(-1.0, side * 0.03, -0.26), (-0.86, side * 0.03, -0.26), (-0.86, side * 0.17, -0.26), (-0.93, side * 0.17, -0.26)][::side], 0.012, texture=None, color=STEEL)
        loft("body", [
            (6.0, 0, 0.56, -0.76, 0.56, -0.05, 2.7), (7.2, 0, 0.80, -0.78, 0.60, -0.05, 3.2),
            (8.6, 0, 0.86, -0.78, 0.62, -0.02, 3.4), (10.2, 0, 0.80, -0.74, 0.62, 0, 3.0),
            (11.6, 0, 0.67, -0.64, 0.60, 0, 2.5), (12.8, 0, 0.56, -0.55, 0.56, 0, 2.1), (13.85, 0, 0.49, -0.49, 0.49, 0, 2.0),
        ])
        loft("spine", [
            (4.62, 0, 0.35, 0.2, 0.93, 0.46, 2.1), (5.8, 0, 0.35, 0.2, 0.93, 0.46, 2.1), (7.4, 0, 0.33, 0.2, 0.90, 0.46, 2.1),
            (9.6, 0, 0.26, 0.2, 0.82, 0.46, 2.0), (11.6, 0, 0.16, 0.2, 0.71, 0.46, 2.0), (13.6, 0, 0.09, 0.2, 0.55, 0.42, 2.0),
        ])
        cockpit([
            (2.74, 0.22, 0.24, 0.42, 0.34, 2), (3.0, 0.32, 0.30, 0.70, 0.39, 2), (3.35, 0.385, 0.34, 0.97, 0.42, 2),
            (3.8, 0.41, 0.36, 1.11, 0.44, 2), (4.25, 0.39, 0.38, 1.08, 0.46, 2), (4.68, 0.35, 0.4, 0.945, 0.46, 2),
        ], 3.24, (4.26, 0.83))
        kit.lathe("nozzle", (13.8, 0, 0), (1, 0, 0), [(-0.05, 0.475), (0.12, 0.47), (0.50, 0.425), (0.86, 0.35), (0.865, 0.33), (0.82, 0.32)], color=METAL)
        kit.lathe("burner", (13.8, 0, 0), (1, 0, 0), [(0.82, 0.32), (0.4, 0.38), (-0.9, 0.38), (-0.9, 0.01)], inside=True, color=HOT)
        rows = lambda *ys: [self.wing(y) for y in ys]
        for side, label in ((-1, "l"), (1, "r")):
            inlet = loft(f"side-{label}", [
                (5.55, side * 0.63, 0.31, -0.42, 0.40, 0, 2.1), (6.4, side * 0.65, 0.35, -0.49, 0.46, 0, 2.4),
                (7.6, side * 0.68, 0.33, -0.58, 0.52, 0, 2.8), (9.6, side * 0.66, 0.26, -0.58, 0.50, 0, 2.8),
                (11.6, side * 0.50, 0.24, -0.44, 0.42, 0, 2.4), (13.2, side * 0.38, 0.16, -0.28, 0.28, 0, 2.0),
            ], bend=lambda p, side=side: p + np.outer(np.clip((6.4 - p[:, 0]) / 0.85, 0, 1) * (np.abs(p[:, 1]) - 0.57) * 0.55, [1, 0, 0]))
            mouth(f"inlet-{label}", inlet, 1.5, (0.80, 0.80, 0.79), thick=0.035)
            slab = lambda name, *a, **more: kit.slab(f"{name}-{label}", *a, side=side, **more)
            slab("wing", rows(0.55, 0.96), 0, 1, 0.72)
            slab("wing", rows(0.96, 1.3, 1.619, 1.63, 2.4, 3.2, 4.02), 0, 0.745, 0.75)
            slab("flap-in", rows(0.98, 1.6, 2.38), 0.752, 1, 0.75)
            slab("flap-out", rows(2.40, 3.2, 4.0), 0.752, 1, 0.75)
            slab("wing", rows(4.02, 4.10), 0, 1, 0.72)
            for k, y in enumerate((1.35, 2.38, 3.35)):
                _, lead, trail, z = self.wing(y)
                x = lead + (trail - lead) * 0.62
                loft(f"actuator-{k}-{label}", [
                    (x, side * y, 0.01, z - 0.09, z - 0.07, z - 0.08, 2), (x + 0.25, side * y, 0.055, z - 0.17, z, z - 0.08, 2),
                    (x + 0.75, side * y, 0.05, z - 0.15, z, z - 0.07, 2), (x + 1.02, side * y, 0.01, z - 0.07, z - 0.05, z - 0.06, 2),
                ], count=14)
            slab("canard", [(0.90, 5.98, 8.10, 0.27), (1.5, 6.55, 8.26, 0.27), (2.12, 7.13, 8.42, 0.27)], 0, 1, 0.72)
            # The strakes beside the engine and their flaps.
            edge = [(11.0, 0.72), (11.7, 0.98), (13.3, 0.98), (13.3, 0.40), (11.0, 0.50)]
            kit.plate(f"strake-{label}", [(x, side * y, 0.24) for x, y in edge][::side], 0.06)
            kit.plate(f"strakeflap-{label}", [(x, side * y, 0.24) for x, y in ((13.32, 0.98), (14.45, 0.98), (14.45, 0.53), (13.32, 0.53))][::side], 0.05)
            kit.plate(f"brake-{label}", [(11.05, side * 0.755, -0.06), (12.05, side * 0.665, -0.06), (12.05, side * 0.66, 0.18), (11.05, side * 0.75, 0.18)][::side], 0.03)
            color = (0.75, 0.05, 0.04) if side < 0 else (0.04, 0.55, 0.15)
            _, lead, _, z = self.wing(4.10)
            kit.lathe(f"light-{label}", (lead + 0.35, side * 4.11, z), (0, side, 0), [(-0.03, 0.045), (0.02, 0.04), (0.04, 0.01)], count=12, color=color)
            kit.plate(f"door-nose{side}", [(3.75, side * 0.16, -0.735), (4.95, side * 0.16, -0.77), (4.95, side * 0.01, -0.78), (3.75, side * 0.01, -0.745)][::side], 0.02)
            kit.plate(f"door-main{side}", [(8.9, side * 0.62, -0.75), (10.3, side * 0.60, -0.70), (10.3, side * 0.32, -0.75), (8.9, side * 0.34, -0.79)][::side], 0.02)
        kit.slab("fin", [self.fin(z) for z in (0.45, 0.80)], 0, 1, 0.75, upright=True)
        kit.slab("fin", [self.fin(z) for z in (0.80, 1.5, 2.08)], 0, 0.72, 0.75, upright=True)
        kit.slab("rudder", [self.fin(z) for z in (0.81, 1.5, 2.07)], 0.73, 1, 0.75, upright=True)
        kit.slab("fin", [self.fin(z) for z in (2.08, 2.40, 2.46)], 0, 1, 0.75, upright=True)
        kit.lathe("drag-chute", (13.35, 0, 0.62), (1, 0, 0), [(-0.8, 0.02), (-0.45, 0.12), (0.45, 0.13), (0.5, 0.11), (0.5, 0.01)], count=20, color=(0.85, 0.85, 0.84))
        for x, z, s in ((6.9, 0.88, 1), (5.6, -0.76, -1), (7.7, -0.76, -1)):
            kit.slab("blade", [(z, x, x + 0.30, 0), (z + s * 0.22, x + 0.17, x + 0.29, 0)], 0, 1, 1.4, upright=True)

    def controls(self):
        out = [(["rudder"], turn("rudder", *kit.hinge(lambda z: self.fin(z)[1:3], 0.81, 2.07, 0.73), full(24)))]
        for side, label in ((-1, "l"), (1, "r")):
            for part, a, b in (("in", 0.98, 2.38), ("out", 2.40, 4.0)):
                line = hinged(self.wing, side, 0.752, a, b)
                out += [([f"flap-{part}-{label}"], turn(c, *line, table)) for c, table in (("elevator", full(7)), ("aileron", full(16)), ("flaps", [(0, 0), (1, 18)]))]
            out += [
                ([f"strakeflap-{label}"], turn("elevator", (13.32, 0, 0.24), (0, 1, 0), full(20))),
                ([f"brake-{label}"], turn("brake", (11.05, side * 0.75, 0.06), (0, 0, 1), [(0, 0), (1, side * 50)])),
                ([f"door-nose{side}"], turn("gear", (4.4, side * 0.16, -0.76), (1, 0, 0), [(0, 0), (0.35, side * 85), (1, side * 85)])),
                ([f"door-main{side}"], turn("gear", (9.6, side * 0.61, -0.73), (1, 0, 0), [(0, 0), (0.35, side * 80), (1, side * 80)])),
            ]
        return out + gear_steps(self.nose_gear, self.main_gear, self.belly)

    def paint(self):
        white, dark, red, orange, ink = (228, 229, 228), (30, 33, 46), (178, 34, 38), (214, 74, 34), (40, 46, 58)
        ribs = (1.1, 1.9, 2.55, 5.2, 6.3, 7.1, 7.9, 8.8, 9.7, 10.6, 11.5, 12.3, 13.1)

        def scene(view, at, kind):
            d = ImageDraw.Draw(view)
            upright = kind in ("left", "right")
            if upright:
                # The wide stripe from the nose, sweeping up to the tail.
                spots = [(0.7, -0.25, 0.02), (2.0, -0.20, 0.09), (5.2, -0.14, 0.15), (9.2, -0.10, 0.19), (11.2, 0.02, 0.22), (12.8, 0.24, 0.24), (13.9, 0.42, 0.26)]
                for more, tone in ((0.045, red), (0.018, white), (0, dark)):
                    d.polygon([at(x, z + w + more) for x, z, w in spots] + [at(x, z - w - more) for x, z, w in reversed(spots)], fill=tone)
                d.polygon([at(1.0, 0.10), at(2.7, 0.33), at(2.7, 1), at(1.0, 1)], fill=(38, 40, 43))
                d.rectangle((*at(13.3, 0.42), *at(13.9, -0.6)), fill=(150, 150, 150))
                lines = [[at(x, 0.62), at(x, -0.8)] for x in ribs]
                lines += [[at(1.2, 0.02), at(5.4, 0.12)], [at(5.2, 0.56), at(13.2, 0.44)], [at(3.0, -0.56), at(12.8, -0.46)]]
                lines += [box(at, *b) for b in (
                    (1.35, -0.12, 0.4, 0.18), (2.0, -0.1, 0.45, 0.24), (3.2, -0.05, 0.4, 0.22), (4.3, -0.08, 0.5, 0.26), (6.6, 0.05, 0.45, 0.22),
                    (8.1, -0.02, 0.5, 0.2), (9.1, 0.04, 0.4, 0.2), (11.05, -0.06, 1.0, 0.24), (12.3, 0.16, 0.4, 0.18),
                )]
                lines += [[at(11.3, 1.2), at(13.8, 1.24)], [at(12.9, 0.8), at(13.55, 2.08)]]
                joints(view, lines, (110, 114, 118), 105)
            else:
                if kind == "top":
                    d.polygon([at(1.0, -0.16), at(2.8, -0.30), at(2.8, 0.30), at(1.0, 0.16)], fill=(38, 40, 43))
                    # Red edged chevrons behind the white tip.
                    for x, tone in ((0.80, red), (0.86, dark), (1.02, red), (1.07, (38, 40, 43))):
                        d.polygon([at(x, 0), at(x + 0.22, 0.4), at(x + 0.40, 0.4), at(x + 0.18, 0), at(x + 0.40, -0.4), at(x + 0.22, -0.4)], fill=tone)
                    d.rectangle((*at(2.6, -0.34), *at(4.66, 0.34)), fill=(38, 39, 41))
                    for s in (-1, 1):
                        # Walkways of the wing roots.
                        d.polygon([at(8.7, s * 0.95), at(9.35, s * 1.5), at(10.3, s * 1.5), at(10.75, s * 0.95)], fill=(176, 178, 180))
                    # The stripe goes on behind the front edges of both wings.
                    foreplane = lambda y: (5.98 + (y - 0.9) * 0.943, 8.10 + (y - 0.9) * 0.262)
                    for s in (-1, 1):
                        for low, high, tone in ((0.07, 0.29, red), (0.085, 0.275, white), (0.10, 0.26, dark)):
                            for edges, ys in ((lambda y: self.wing(y)[1:3], (1.0, 1.62, 4.2)), (foreplane, (1.0, 2.2))):
                                spot = lambda y, k: at(edges(y)[0] + (edges(y)[1] - edges(y)[0]) * k, s * y)
                                d.polygon([spot(y, low) for y in ys] + [spot(y, high) for y in reversed(ys)], fill=tone)
                d.rectangle((*at(13.3, -0.52), *at(13.9, 0.52)), fill=(150, 150, 150))
                lines = [[at(x, -0.85), at(x, 0.85)] for x in ribs]
                for s in (-1, 1):
                    edge = lambda y, k: at(self.wing(y)[1] + (self.wing(y)[2] - self.wing(y)[1]) * k, s * y)
                    lines += [[edge(y, k) for y in (0.9, 1.62, 4.05)] for k in (0.09, 0.40, 0.735)]
                    lines += [[edge(y, 0.09), edge(y, 0.735)] for y in (1.3, 2.0, 2.7, 3.4)]
                    lines += [[at(5.2, s * 0.40), at(12.6, s * 0.36)]]
                    # Instrument strips across the wing.
                    lines += [[edge(3.0, 0.02), edge(3.0, 0.74)], [edge(3.05, 0.02), edge(3.05, 0.74)]]
                    if kind == "bottom":
                        lines += [box(at, 8.9, min(s * 0.33, s * 0.61), 1.4, 0.28)]
                joints(view, lines, (110, 114, 118), 105)

            def letters(view, at):
                size = lambda m: int(m * kit.SCALE)
                if upright:
                    kit.stamp(view, "049", *at(13.05, 1.12), size(0.24), ink)
                    kit.stamp(view, "X-29", *at(2.0, 0.045 - 0.42), size(0.17), ink)
                    kit.stamp(view, "GRUMMAN  DARPA  NASA  USAF", *at(9.6, -0.09), size(0.15), (236, 236, 234))
                    kit.stamp(view, "RESCUE", *at(3.2, 0.16), size(0.06), (176, 150, 40))
                    worm(view, at, 12.62, 1.62, 1.05, 0.27, orange, kind == "left")
            return letters

        return pictures(white, scene, 61)

    config = {
        "stem": "f29",
        "extra": [("Models/a10pilot.ac", ["Pilot", "seat"], (1.00, 0, -0.71), -0.45)],
        "fit": (100, -68, 42, -27),
        "flame": ((14.6, 0.0), (-68, 0)),
        "heat": {"burner": (14.62, 13.2, 0.9, 0.0, 0.0), "nozzle": (14.67, 14.1, 0.4, 0.0, 0.0)},
        # Opposite to the flaps of the wing.
        "moves": [(["canard-?"], "turn", "elevator", (7.05, 0, 0.27), (0, 1, 0), [(-1, -0.35), (1, 0.35)])],
    }


# ---------------------------------------------------------------------- X-32


class X32:
    """The game's X-32: the canard delta with a lift fan that the ASTOVL studies
    drew before the real aircraft of that number, so shaped after the original."""

    #: `skin`: the nose's underside, where its wheel folds in.
    ground, belly, skin = -1.72, -0.80, -0.50
    nose_gear, main_gear = (3.3, 0.27, 0.0), (10.25, 1.30, 0.37, 1.00, -0.42)
    pivot = 13.50
    bay = (6.05, 9.75, 0.50)

    @staticmethod
    def wing(y):
        """Swept back in front and forward behind, to a short tip."""
        return (y, 7.57 + (y - 1.55) * 0.962, 14.30 - (y - 1.12) * 0.495, -0.02 - (y - 1.4) * 0.025)

    @staticmethod
    def fin(z):
        return (z, 10.95 + (z - 0.42) * 1.126, 13.55 - (z - 0.42) * 0.53, 0)

    #: How far the fins lean out: right of the middle at a height.
    lean = staticmethod(lambda z: 0.42 + (z - 0.42) * 0.91)

    #: Flat, with sharp edges that the wings and foreplanes grow from.
    BODY = [
        (0.0, 0, 0.005, -0.105, -0.095, -0.10, 1.7), (0.5, 0, 0.20, -0.22, 0.07, -0.09, 1.6), (1.06, 0, 0.38, -0.31, 0.21, -0.07, 1.5),
        (2.2, 0, 0.60, -0.43, 0.42, -0.04, 1.4), (3.0, 0, 0.78, -0.48, 0.55, -0.03, 1.3), (3.8, 0, 1.13, -0.50, 0.63, -0.02, 1.12),
        (4.6, 0, 1.54, -0.52, 0.66, -0.02, 1.0), (6.0, 0, 1.53, -0.54, 0.68, -0.02, 1.0), (7.3, 0, 1.46, -0.54, 0.65, -0.02, 1.0),
        (9.0, 0, 1.26, -0.50, 0.58, -0.02, 1.05), (11.0, 0, 1.00, -0.44, 0.48, -0.01, 1.2), (12.5, 0, 0.76, -0.38, 0.40, 0, 1.7),
        (13.5, 0, 0.55, -0.33, 0.34, 0, 3.6),
    ]
    #: The box below it that carries the intakes, the bay and the engine.
    KEEL = [
        (5.0, 0, 0.98, -0.80, -0.02, -0.40, 7), (6.0, 0, 0.98, -0.80, -0.02, -0.40, 7), (9.8, 0, 0.90, -0.80, -0.02, -0.40, 7),
        (11.2, 0, 0.76, -0.66, -0.02, -0.34, 6), (12.4, 0, 0.62, -0.48, -0.02, -0.26, 5), (13.3, 0, 0.50, -0.33, -0.02, -0.18, 4),
    ]

    def draw(self):
        canvas(-0.6, 15.6)
        undercut = lambda p: p + np.outer(np.clip((p[:, 0] - 12.4) / 1.1, 0, 1) * np.minimum(p[:, 2], 0) * 1.2, [1, 0, 0])
        part = lambda rows, a, b: [tuple(kit.curve(rows, x)) for x in np.linspace(a, b, max(2, round((b - a) / 0.25)))]
        first, last, wide = self.bay
        loft("body", part(self.BODY, 0, 6.0)[:1] + part(self.BODY, 0.02, first), count=80, step=0.09)
        # Above the bay only the upper skin; below, the keel around its opening.
        loft("body", part(self.BODY, first, last), arc=(0, math.pi), count=41)
        loft("body", part(self.BODY, last, 13.5), count=80, bend=undercut)
        gap = math.acos((wide / 0.95) ** (7 / 2))
        loft("keel", part(self.KEEL, 5.0, first))
        loft("keel", part(self.KEEL, first, last), arc=(-gap, math.pi + gap), count=64)
        loft("keel", part(self.KEEL, last, 13.3), bend=undercut)
        # The weapon bay.
        z, roof, pale = self.belly + 0.01, -0.28, (0.62, 0.64, 0.64)
        for name, quad in (
            ("roof", [(first, -wide, roof), (first, wide, roof), (last, wide, roof), (last, -wide, roof)]),
            ("fore", [(first, -wide, z), (first, wide, z), (first, wide, roof), (first, -wide, roof)]),
            ("aft", [(last, -wide, z), (last, wide, z), (last, wide, roof), (last, -wide, roof)]),
            ("left", [(first, -wide, z), (last, -wide, z), (last, -wide, roof), (first, -wide, roof)]),
            ("right", [(first, wide, z), (last, wide, z), (last, wide, roof), (first, wide, roof)]),
        ):
            kit.plate(f"bay-{name}", quad, 0.02, texture=None, color=pale)
        for x in np.linspace(first + 0.45, last - 0.45, 7):
            kit.plate(f"bay-rib{x:.1f}", [(x, -wide, roof - 0.04), (x, wide, roof - 0.04), (x + 0.06, wide, roof - 0.04), (x + 0.06, -wide, roof - 0.04)], 0.08, texture=None, color=(0.54, 0.56, 0.56))
        loft("spine", [
            (4.62, 0, 0.42, 0.3, 1.14, 0.58, 2.4), (4.86, 0, 0.45, 0.3, 1.13, 0.57, 5), (6.02, 0, 0.47, 0.3, 1.08, 0.54, 5), (7.0, 0, 0.44, 0.3, 1.00, 0.52, 2.6),
            (9.2, 0, 0.38, 0.3, 0.84, 0.48, 2.3), (11.4, 0, 0.33, 0.2, 0.66, 0.38, 2.3), (13.5, 0, 0.28, 0.05, 0.42, 0.26, 2.3),
        ])
        cockpit([
            (2.25, 0.27, 0.30, 0.42, 0.37, 2), (2.65, 0.385, 0.36, 0.80, 0.44, 2), (3.1, 0.435, 0.42, 1.06, 0.49, 2),
            (3.65, 0.45, 0.45, 1.22, 0.54, 2), (4.2, 0.44, 0.48, 1.22, 0.57, 2), (4.68, 0.42, 0.5, 1.15, 0.58, 2),
        ], 2.75, (4.0, 1.04))
        # The flat nozzle, which turns down through the notch under the tail.
        kit.tube("nozzle-drum", (self.pivot, -0.50, 0), (self.pivot, 0.50, 0), 0.31, count=28, color=METAL)
        loft("nozzle", [
            (13.45, 0, 0.53, -0.32, 0.32, 0, 5), (13.8, 0, 0.51, -0.31, 0.31, 0, 6), (14.1, 0, 0.49, -0.28, 0.28, 0, 7), (14.4, 0, 0.47, -0.23, 0.23, 0, 8),
        ], texture=None, color=METAL)
        inner = [np.array(kit.ring(x, w, -h, h, 0, 7, 48)) for x, w, h in ((14.4, 0.46, 0.225), (14.1, 0.44, 0.25), (13.6, 0.40, 0.25))]
        kit.add("burner", np.concatenate([*inner, [(13.6, 0, 0)]]), kit.grid(3, 48) + [(96 + i, 96 + (i + 1) % 48, 144) for i in range(48)], texture=None, color=HOT)
        for s in (-1, 1):
            kit.plate(f"nozzle-flap{s}", [(13.82, -0.42, s * 0.312), (13.82, 0.42, s * 0.312), (14.38, 0.40, s * 0.242), (14.38, -0.40, s * 0.242)][::s], 0.02, texture=None, color=(0.22, 0.21, 0.21))
        # The lift fan behind the cockpit, under one door that hinges aft.
        top = lambda x: 1.12 - (x - 5.0) * 0.045
        flat = lambda a, b, w, up: [(a, -w, top(a) + up), (a, w, top(a) + up), (b, w, top(b) + up), (b, -w, top(b) + up)]
        kit.plate("lift-well", flat(4.92, 5.95, 0.34, 0.004), 0.02, texture=None, color=(0.05, 0.05, 0.055))
        kit.plate("lift-door", flat(4.86, 6.02, 0.37, 0.034), 0.03)
        blades = [(-0.004, 0.33), (0.004, 0.31), (-0.004, 0.12), (0.008, 0.01)]
        kit.lathe("lift-fan", (5.43, 0, top(5.43) + 0.013), (0, 0, 1), blades, count=28, color=(0.25, 0.25, 0.26))
        kit.lathe("lift-pipe", (5.43, 0, -0.775), (0, 0, -1), [(0, 0.36), (0.012, 0.34), (0.0, 0.30), (0.0, 0.01)], count=28, color=(0.07, 0.07, 0.07))
        rows = lambda *ys: [self.wing(y) for y in ys]
        for side, label in ((-1, "l"), (1, "r")):
            # Under the edges of the body, the upper lip ahead of the lower.
            rake = lambda p: p + np.outer(np.clip((5.6 - p[:, 0]) / 1.2, 0, 1) * ((p[:, 2] + 0.2) * -0.85 + (np.abs(p[:, 1]) - 0.5) * 0.35), [1, 0, 0])
            inlet = loft(f"side-{label}", [
                (4.45, side * 0.52, 0.47, -0.80, -0.16, -0.46, 4), (5.2, side * 0.52, 0.47, -0.81, -0.10, -0.44, 5), (6.0, side * 0.50, 0.44, -0.78, -0.10, -0.42, 5),
            ], bend=rake)
            mouth(f"inlet-{label}", inlet, 1.3, (0.60, 0.48, 0.34), thick=0.03)
            slab = lambda name, *a, **more: kit.slab(f"{name}-{label}", *a, side=side, **more)
            slab("wing", rows(0.60, 1.12, 1.60), 0, 1, 0.42)
            slab("droop", rows(1.62, 3.0, 4.85), 0, 0.09, 0.46)
            slab("wing", rows(1.60, 2.6, 3.7, 4.85), 0.086, 0.83, 0.46)
            slab("elevon-in", rows(1.62, 2.4, 3.18), 0.836, 1, 0.46)
            slab("elevon-out", rows(3.21, 4.0, 4.83), 0.836, 1, 0.46)
            slab("wing", rows(4.85, 5.00), 0, 1, 0.42)
            slab("canard", [(1.30, 4.38, 7.20, 0.0), (2.0, 5.20, 6.78, 0.0), (2.80, 6.13, 6.30, 0.0)], 0, 1, 0.42)

            out = self.lean
            place = lambda p, side=side: p + np.outer(side * out(p[:, 2]), [0, 1, 0])
            with placed(place):
                slab("fin", [self.fin(z) for z in (0.30, 0.55)], 0, 1, 0.5, upright=True)
                slab("fin", [self.fin(z) for z in (0.55, 1.0, 1.58)], 0, 0.80, 0.5, upright=True)
                slab("rudder", [self.fin(z) for z in (0.56, 1.0, 1.57)], 0.81, 1, 0.5, upright=True)
                slab("fin", [self.fin(z) for z in (1.58, 1.86, 1.93)], 0, 1, 0.5, upright=True)
            color = (0.75, 0.05, 0.04) if side < 0 else (0.04, 0.55, 0.15)
            _, lead, _, z = self.wing(5.00)
            kit.lathe(f"light-{label}", (lead + 0.4, side * 5.01, z), (0, side, 0), [(-0.03, 0.045), (0.02, 0.04), (0.04, 0.01)], count=12, color=color)
            kit.plate(f"door-nose{side}", [(2.65, side * 0.19, -0.44), (3.85, side * 0.19, -0.49), (3.85, side * 0.01, -0.52), (2.65, side * 0.01, -0.475)][::side], 0.02)
            kit.plate(f"door-main{side}", [(9.4, side * 1.26, -0.30), (10.9, side * 1.10, -0.28), (10.9, side * 0.80, -0.46), (9.4, side * 0.86, -0.48)][::side], 0.02)
            kit.plate(f"door-lift{side}", [(4.98, side * 0.40, -0.80), (5.88, side * 0.40, -0.82), (5.88, side * 0.01, -0.825), (4.98, side * 0.01, -0.805)][::side], 0.02)
            kit.plate(f"door-bay{side}", [(first, side * wide, self.belly - 0.012), (last, side * wide, self.belly - 0.012), (last, side * 0.006, self.belly - 0.012), (first, side * 0.006, self.belly - 0.012)][::side], 0.025)
        kit.plate("brake", [(9.1, -0.18, 0.80), (9.1, 0.18, 0.80), (10.3, 0.18, 0.71), (10.3, -0.18, 0.71)], 0.05)
        # The gun's port over the right shoulder.
        kit.lathe("gun", (4.55, 0.66, 0.36), (-1, 0, 0), [(0, 0.06), (0.25, 0.055), (0.26, 0.035), (0.05, 0.03), (0.05, 0.01)], count=18, color=(0.12, 0.12, 0.13))

    def controls(self):
        pipe = [n for m in kit.meshes for n in m.names if n.startswith("nozzle")]
        out = [
            ([*pipe, "burner"], turn("nozzle", (self.pivot, 0, 0), (0, 1, 0), [(0, 0), (120, 120)])),
            (["lift-door"], turn("nozzle", (6.02, 0, 1.08), (0, 1, 0), [(0, 0), (8, 0), (45, 62)])),
            (["brake"], turn("brake", (9.1, 0, 0.84), (0, 1, 0), [(0, 0), (1, -48)])),
        ]
        _, _, wide = self.bay
        for side, label in ((-1, "l"), (1, "r")):
            line = lambda share, a, b: hinged(self.wing, side, share, a, b)
            ends = []
            for z in (0.56, 1.57):
                _, lead, trail, _ = self.fin(z)
                ends.append(np.array([lead + (trail - lead) * 0.805, side * self.lean(z), z]))
            out.append(([f"rudder-{label}"], turn("rudder", ends[0], ends[1] - ends[0], full(22))))
            for part, a, b in (("in", 1.62, 3.18), ("out", 3.21, 4.83)):
                out += [([f"elevon-{part}-{label}"], turn(c, *line(0.836, a, b), full(16))) for c in ("elevator", "aileron")]
            out += [
                ([f"droop-{label}"], turn("flaps", *line(0.09, 1.62, 4.85), [(0, 0), (1, -22)])),
                ([f"door-nose{side}"], turn("gear", (3, side * 0.19, -0.46), (1, 0, 0), [(0, 0), (0.35, side * 85), (1, side * 85)])),
                ([f"door-main{side}"], turn("gear", (10, side * 1.18, -0.29), (1, 0, 0), [(0, 0), (0.35, side * 80), (1, side * 80)])),
                ([f"door-lift{side}"], turn("nozzle", (5.4, side * 0.40, -0.81), (1, 0, 0), [(0, 0), (8, 0), (45, side * 88)])),
                ([f"door-bay{side}"], turn("bay", (8, side * wide, self.belly), (1, 0, 0), [(0, 0), (1, side * 95)])),
            ]
        return out + gear_steps(self.nose_gear, self.main_gear, self.skin)

    def paint(self):
        sand, tan, tip, under, line, ink = (222, 186, 136), (204, 160, 104), (190, 132, 88), (92, 97, 109), (44, 46, 52), (112, 84, 56)
        ribs = (1.35, 2.2, 4.8, 6.0, 7.2, 8.4, 9.75, 10.9, 12.0, 12.9)

        def saw(at, x0, y0, x1, y1, tooth=0.05, step=0.12):
            """A joint with the teeth of a radar shy door."""
            a, b = np.array([x0, y0]), np.array([x1, y1])
            count = max(2, round(float(np.linalg.norm(b - a)) / step))
            across = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a) * tooth
            return [at(*(a + (b - a) * i / count + (across if i % 2 else 0))) for i in range(count + 1)]

        def scene(view, at, kind):
            d = ImageDraw.Draw(view)
            if kind in ("left", "right"):
                blots(view, at, tan, [[(5.2, 1.2), (7.0, 1.2), (6.6, 0.25), (5.7, 0.1)], [(8.6, 0.9), (10.4, 0.9), (10.0, -0.3), (9.0, -0.5)], [(12.0, 1.9), (12.9, 1.9), (13.1, 1.2), (12.2, 1.1)]])
                d = ImageDraw.Draw(view)
                d.polygon([at(-0.6, 1), at(0.95, 1), at(1.06, -0.09), at(0.95, -1.2), at(-0.6, -1.2)], fill=tip)
                lines = [[at(x, 0.8), at(x, -0.8)] for x in ribs]
                lines += [[at(5.2, -0.62), at(12.4, -0.40)]]
                lines += [box(at, *b) for b in ((1.7, -0.02, 0.4, 0.16), (6.9, -0.6, 0.55, 0.26), (8.6, -0.55, 0.5, 0.26))]
                joints(view, lines, (120, 92, 62), 110)
                e = lambda z: self.fin(z)[1] + (self.fin(z)[2] - self.fin(z)[1]) * 0.805
                joints(view, [saw(at, e(0.56), 0.56, e(1.57), 1.57)], line, 200)
            elif kind == "top":
                blots(view, at, tan, [
                    [(9.4, 2.3), (10.6, 1.6), (11.9, 2.0), (12.0, 3.0), (11.0, 3.3), (10.0, 3.1)], [(11.0, 4.0), (12.4, 3.7), (12.6, 5.2), (11.4, 5.2)],
                    [(9.8, -3.9), (11.4, -4.3), (12.6, -3.7), (12.8, -2.4), (11.6, -2.0), (10.9, -2.9)], [(8.4, -2.2), (9.6, -2.6), (10.2, -1.6), (9.2, -1.2), (8.5, -1.5)],
                    [(5.6, 1.5), (6.4, 2.6), (6.9, 1.9), (6.4, 1.2)], [(12.9, 1.0), (14.1, 1.0), (13.8, 2.0), (13.0, 2.0)],
                ])
                d = ImageDraw.Draw(view)
                d.polygon([at(-0.6, -1), at(0.95, -1), at(1.06, 0), at(0.95, 1), at(-0.6, 1)], fill=tip)
                d.rectangle((*at(2.25, -0.40), *at(4.66, 0.40)), fill=(38, 40, 42))
                d.polygon([at(1.4, -0.14), at(2.3, -0.28), at(2.3, 0.28), at(1.4, 0.14)], fill=(56, 54, 52))
                lines = [[at(x, -1.4), at(x, 1.4)] for x in ribs]
                for s in (-1, 1):
                    edge = lambda y, k: at(self.wing(y)[1] + (self.wing(y)[2] - self.wing(y)[1]) * k, s * y)
                    lines += [[edge(1.6, k), edge(4.95, k)] for k in (0.09, 0.35, 0.60, 0.83)]
                    lines += [[edge(y, 0.09), edge(y, 0.83)] for y in (2.1, 2.9, 3.7, 4.4)]
                    lines += [saw(at, 6.25, s * 0.5, 6.25, s * 1.3, 0.14, 0.2), [at(4.9, s * 0.95), at(11.0, s * 0.75)]]
                joints(view, lines, (120, 92, 62), 110)
            else:
                d.rectangle((*at(1.0, -9), *at(16, 9)), fill=under)
                d.polygon([at(-0.6, -1), at(0.95, -1), at(1.06, 0), at(0.95, 1), at(-0.6, 1)], fill=tip)
                lines = [[at(x, -1.4), at(x, 1.4)] for x in ribs]
                for s in (-1, 1):
                    edge = lambda y, k: (self.wing(y)[1] + (self.wing(y)[2] - self.wing(y)[1]) * k, s * y)
                    lines += [saw(at, *edge(1.6, 0.83), *edge(4.85, 0.83)), saw(at, 9.4, s * 0.84, 10.9, s * 0.8), saw(at, 9.4, s * 0.84, 9.4, s * 1.26), saw(at, 10.9, s * 0.8, 10.9, s * 1.1)]
                    lines += [saw(at, 5.95, s * 0.55, 9.85, s * 0.55), [at(5.2, s * 0.86), at(12.4, s * 0.6)]]
                joints(view, lines, line, 210)

            def letters(view, at):
                size = lambda m: int(m * kit.SCALE)
                if kind in ("left", "right"):
                    kit.stamp(view, "X-32", *at(12.0, 0.92), size(0.22), ink)
                    kit.stamp(view, "NO STEP", *at(6.6, -0.35), size(0.06), ink)
                elif kind == "top":
                    ghost_star(view, *at(11.0, -3.3), size(0.30), ink, sand)
                else:
                    ghost_star(view, *at(11.0, 3.3), size(0.30), line, under)
            return letters

        return pictures(sand, scene, 81)

    config = {
        "stem": "ast",
        "extra": [("Models/a10pilot.ac", ["Pilot", "seat"], (0.62, 0, -0.51), -0.45)],
        "fit": (82, -60, 19, -13),
        "flame": ((14.4, 0.0), (-59, 0)),
        "heat": {"burner": (14.4, 13.4, 0.9, 0.0, 0.0), "nozzle": (14.42, 13.7, 0.35, 0.0, 0.0)},
        # Opposite to the elevons.
        "moves": [(["canard-?"], "turn", "elevator", (6.0, 0, 0.0), (0, 1, 0), [(-1, -0.28), (1, 0.28)])],
    }


# -------------------------------------------------------------------- Yak-141


class Yak141:
    ground, belly = -1.95, -0.87
    nose_gear, main_gear = (3.15, 0.29, 0.0), (10.65, 1.12, 0.42, 0.72, -0.72)
    pivot = 13.75

    @staticmethod
    def wing(y):
        return (y, 8.55 + (y - 1.75) * 0.80, 12.35 + max(0, y - 3.0) * 0.22, 0.80 - (y - 1.35) * 0.075)

    @staticmethod
    def fin(z):
        return (z, 13.75 + (z - 0.6) * 1.02, 17.0 + (z - 0.6) * 0.22, 0)

    def draw(self):
        canvas(-0.9, 19.4)

        def rake(p):
            share = np.clip((6.3 - p[:, 0]) / 2.0, 0, 1)
            return p + np.outer(share * (p[:, 2] + 0.04) * -0.55, [1, 0, 0])

        def undercut(p):
            # The nozzle swings down through here.
            return p + np.outer(np.clip((p[:, 0] - 11.9) / 1.6, 0, 1) * np.minimum(p[:, 2], 0) * 1.0, [1, 0, 0])

        loft("nose", [
            (0.0, 0, 0.005, -0.125, -0.115, -0.12, 2), (0.45, 0, 0.19, -0.30, 0.07, -0.11, 2), (1.2, 0, 0.41, -0.50, 0.32, -0.08, 2),
            (1.95, 0, 0.545, -0.62, 0.50, -0.05, 2.05), (2.8, 0, 0.62, -0.70, 0.68, 0.0, 2.2), (3.8, 0, 0.66, -0.77, 0.84, 0.0, 2.5),
            (5.0, 0, 0.68, -0.82, 0.93, 0.0, 2.8), (6.5, 0, 0.70, -0.85, 0.96, 0.0, 3.0), (8.0, 0, 0.70, -0.80, 0.90, 0.0, 3.0),
        ], blunt=True, step=0.10)
        kit.tube("probe", (0.12, 0, -0.12), (-0.72, 0, -0.12), 0.03, taper=0.4, color=STEEL)
        loft("body", [
            (5.4, 0, 0.62, -0.78, 0.74, 0, 3.0), (7.0, 0, 0.95, -0.87, 0.90, 0, 4.0), (9.0, 0, 1.00, -0.87, 0.91, 0, 4.0),
            (11.0, 0, 0.95, -0.84, 0.89, 0, 3.4), (12.6, 0, 0.80, -0.76, 0.80, 0, 2.4), (13.55, 0, 0.72, -0.72, 0.72, 0, 2.0),
        ], bend=undercut)
        kit.lathe("casing", (12.85, 0, 0), (1, 0, 0), [(0.65, 0.70), (0.0, 0.70), (0.0, 0.01)], inside=True, color=(0.12, 0.12, 0.12))
        loft("spine", [
            (4.45, 0, 0.375, 0.4, 1.20, 0.66, 2.2), (5.3, 0, 0.37, 0.4, 1.17, 0.66, 2.4), (7.3, 0, 0.35, 0.4, 1.10, 0.66, 2.4),
            (9.5, 0, 0.22, 0.4, 0.98, 0.66, 2.1), (12.4, 0, 0.08, 0.4, 0.82, 0.66, 2.0),
        ])
        cockpit([
            (2.40, 0.27, 0.45, 0.61, 0.53, 2), (2.8, 0.355, 0.5, 0.96, 0.59, 2), (3.2, 0.395, 0.54, 1.18, 0.62, 2),
            (3.7, 0.41, 0.56, 1.29, 0.65, 2), (4.1, 0.40, 0.58, 1.28, 0.66, 2), (4.5, 0.375, 0.6, 1.20, 0.66, 2),
        ], 3.08, (4.02, 1.12))
        # The turning nozzle: a ball in the casing and the tail pipe on it.
        r = 0.665
        ball = [(r * math.sin(a), r * math.cos(a)) for a in np.linspace(-1.569, 0.25, 14)]
        kit.lathe("nozzle-ball", (self.pivot, 0, 0), (1, 0, 0), ball, color=METAL)
        kit.lathe("nozzle", (self.pivot, 0, 0), (1, 0, 0), [ball[-1], (0.42, 0.625), (0.80, 0.56), (0.82, 0.54), (0.79, 0.52)], color=METAL)
        kit.lathe("burner", (self.pivot, 0, 0), (1, 0, 0), [(0.79, 0.52), (0.3, 0.56), (-0.25, 0.54), (-0.25, 0.01)], inside=True, color=HOT)
        for k in (0.18, 0.44):
            kit.lathe(f"nozzle-band{k}", (self.pivot, 0, 0), (1, 0, 0), [(k, 0.64), (k + 0.01, 0.665), (k + 0.05, 0.66), (k + 0.06, 0.62)], color=(0.22, 0.21, 0.21))
        # The lift engines behind the cockpit, under one big door that hinges aft.
        top = lambda x: 1.172 - (x - 5.3) * 0.035
        flat = lambda a, b, w, up: [(a, -w, top(a) + up), (a, w, top(a) + up), (b, w, top(b) + up), (b, -w, top(b) + up)]
        kit.plate("lift-well", flat(5.42, 7.2, 0.27, 0.002), 0.02, texture=None, color=(0.05, 0.05, 0.055))
        kit.plate("lift-door", flat(5.36, 7.26, 0.30, 0.03), 0.035)
        for k in range(8):
            x = 5.52 + 0.215 * k
            kit.plate(f"lift-louvre{k}", [(x, -0.24, top(x) + 0.055), (x, 0.24, top(x) + 0.055), (x + 0.15, 0.24, top(x) + 0.055), (x + 0.15, -0.24, top(x) + 0.055)], 0.012, texture=None, color=(0.34, 0.37, 0.40))
        for x in (5.87, 6.75):
            kit.lathe(f"lift-fan{x}", (x, 0, top(x) + 0.013), (0, 0, 1), [(0, 0.26), (0.012, 0.24), (0.0, 0.10), (0.03, 0.01)], count=24, color=(0.25, 0.25, 0.26))
            kit.lathe(f"lift-pipe{x}", (x, 0, self.belly - 0.012), (0, 0, -1), [(0, 0.27), (0.012, 0.25), (0.0, 0.22), (0.0, 0.01)], count=24, color=(0.07, 0.07, 0.07))
        rows = lambda *ys: [self.wing(y) for y in ys]
        for side, label in ((-1, "l"), (1, "r")):
            inlet = loft(f"side-{label}", [
                (4.30, side * 0.98, 0.42, -0.80, 0.72, -0.04, 9), (6.5, side * 0.98, 0.43, -0.86, 0.82, -0.02, 8),
                (9.0, side * 0.98, 0.44, -0.80, 0.86, 0.02, 6), (11.0, side * 1.06, 0.36, -0.55, 0.86, 0.16, 5),
                (13.5, side * 1.17, 0.23, -0.20, 0.82, 0.30, 4), (16.0, side * 1.20, 0.17, 0.08, 0.72, 0.40, 3.4),
                (17.35, side * 1.20, 0.10, 0.28, 0.60, 0.45, 2.6), (17.65, side * 1.20, 0.02, 0.42, 0.50, 0.46, 2.0),
            ], bend=rake)
            mouth(f"inlet-{label}", inlet, 1.9, (0.42, 0.46, 0.50))
            slab = lambda name, *a, **more: kit.slab(f"{name}-{label}", *a, side=side, **more)
            slab("wing", rows(1.20, 1.76), 0, 1, 0.62)
            # The long root in front of the wing.
            kit.plate(f"root-{label}", [(6.25, side * 1.36, 0.78), (8.62, side * 1.80, 0.765), (9.6, side * 1.80, 0.765), (9.6, side * 1.3, 0.78)][::-side], 0.07)
            slab("droop", rows(1.78, 3.2, 4.90), 0, 0.12, 0.62)
            slab("wing", rows(1.76, 2.4, 3.0, 3.9, 4.90), 0.115, 0.77, 0.62)
            slab("flap", rows(1.78, 2.4, 3.0), 0.776, 1, 0.62)
            slab("aileron", rows(3.03, 3.9, 4.88), 0.776, 1, 0.62)
            slab("wing", rows(4.90, 5.05), 0, 1, 0.6)
            slab("tailplane", [(1.36, 15.15, 17.35, 0.40), (2.3, 15.93, 17.55, 0.40), (3.30, 16.76, 17.75, 0.40)], 0, 1, 0.65)

            def lean(p):
                return p + np.stack([np.zeros(len(p)), side * (1.20 + (p[:, 2] - 0.6) * 0.07), np.zeros(len(p))], 1)

            with placed(lean):
                slab("fin", [self.fin(z) for z in (0.55, 1.0)], 0, 1, 0.75, upright=True)
                slab("fin", [self.fin(z) for z in (1.0, 1.7, 2.45)], 0, 0.74, 0.75, upright=True)
                slab("rudder", [self.fin(z) for z in (1.01, 1.7, 2.44)], 0.75, 1, 0.75, upright=True)
                slab("fin", [self.fin(z) for z in (2.45, 2.8, 3.08)], 0, 1, 0.75, upright=True)
            color = (0.75, 0.05, 0.04) if side < 0 else (0.04, 0.55, 0.15)
            _, lead, _, z = self.wing(5.05)
            kit.lathe(f"light-{label}", (lead + 0.3, side * 5.06, z), (0, side, 0), [(-0.03, 0.05), (0.02, 0.045), (0.04, 0.01)], count=12, color=color)
            kit.plate(f"door-nose{side}", [(2.55, side * 0.17, -0.735), (3.75, side * 0.17, -0.80), (3.75, side * 0.01, -0.81), (2.55, side * 0.01, -0.745)][::side], 0.02)
            kit.plate(f"door-main{side}", [(9.7, side * 0.86, -0.83), (11.1, side * 0.86, -0.78), (11.1, side * 0.44, -0.86), (9.7, side * 0.44, -0.89)][::side], 0.02)
            kit.plate(f"door-lift{side}", [(5.45, side * 0.31, self.belly - 0.035), (7.2, side * 0.31, self.belly - 0.035), (7.2, side * 0.01, self.belly - 0.035), (5.45, side * 0.01, self.belly - 0.035)][::side], 0.02)
        kit.slab("blade", [(1.0, 8.6, 8.95, 0), (1.32, 8.8, 8.98, 0)], 0, 1, 1.3, upright=True)

    def controls(self):
        louvres = [n for m in kit.meshes for n in m.names if n.startswith("lift-louvre")]
        pipe = [n for m in kit.meshes for n in m.names if n.startswith("nozzle")]
        out = [([*pipe, "burner"], turn("nozzle", (self.pivot, 0, 0), (0, 1, 0), [(0, 0), (120, 120)]))]
        out.append((["lift-door", *louvres], turn("nozzle", (7.26, 0, 1.13), (0, 1, 0), [(0, 0), (8, 0), (45, 62)])))
        for side, label in ((-1, "l"), (1, "r")):
            line = lambda share, a, b: hinged(self.wing, side, share, a, b)
            _, lead, trail, _ = self.fin(1.01)
            _, lead2, trail2, _ = self.fin(2.44)
            foot = np.array([lead + (trail - lead) * 0.75, side * 1.23, 1.01])
            head = np.array([lead2 + (trail2 - lead2) * 0.75, side * 1.33, 2.44])
            out += [
                ([f"rudder-{label}"], turn("rudder", foot, head - foot, full(22))),
                ([f"flap-{label}"], turn("flaps", *line(0.776, 1.78, 3.0), [(0, 0), (1, 32)])),
                ([f"aileron-{label}"], turn("aileron", *line(0.776, 3.03, 4.88), full(20))),
                ([f"droop-{label}"], turn("flaps", *line(0.12, 1.78, 4.9), [(0, 0), (1, -22)])),
                ([f"tailplane-{label}"], turn("elevator", (16.7, 0, 0.40), (0, 1, 0), full(15))),
                ([f"tailplane-{label}"], turn("aileron", (16.7, 0, 0.40), (0, 1, 0), full(5))),
                ([f"door-nose{side}"], turn("gear", (3, side * 0.17, -0.77), (1, 0, 0), [(0, 0), (0.35, side * 85), (1, side * 85)])),
                ([f"door-main{side}"], turn("gear", (10, side * 0.86, -0.8), (1, 0, 0), [(0, 0), (0.35, side * 80), (1, side * 80)])),
                ([f"door-lift{side}"], turn("nozzle", (6, side * 0.31, self.belly - 0.03), (1, 0, 0), [(0, 0), (8, 0), (45, side * 88)])),
            ]
        return out + gear_steps(self.nose_gear, self.main_gear, self.belly)

    def paint(self):
        grey, blue, deep, under = (164, 169, 172), (96, 134, 160), (62, 92, 122), (146, 170, 184)
        ribs = (2.6, 3.4, 4.9, 5.7, 6.6, 7.6, 8.6, 9.6, 10.6, 11.6, 12.5)
        above = [
            [(2.6, -2), (4.4, -2), (4.9, -0.3), (4.2, 0.5), (3.3, 0.2)], [(4.6, 0.4), (6.5, 0.1), (7.4, 1.0), (6.9, 2.4), (5.2, 2.4)],
            [(6.6, -2.2), (8.8, -2.6), (9.6, -1.1), (8.3, -0.2), (7.2, -0.7)], [(8.4, 0.5), (10.3, 0.3), (11.6, 1.5), (12.9, 3.2), (11.0, 3.6), (9.3, 2.0)],
            [(10.3, -0.8), (12.4, -0.5), (13.6, -1.6), (13.1, -2.7), (11.2, -2.2)], [(10.0, -3.4), (13.2, -3.9), (13.4, -5.4), (11.0, -5.4)],
            [(13.9, 0.6), (15.4, 0.8), (16.2, 2.4), (15.2, 2.9), (14.2, 1.8)], [(15.8, -0.8), (18.2, -0.8), (18.2, -2.4), (16.4, -2.6)],
            [(11.7, 4.3), (13.3, 4.5), (13.3, 5.5), (12.0, 5.5)], [(16.9, 1.0), (18.2, 1.0), (18.2, 3.5), (17.2, 3.5)],
        ]
        aside = [
            [(2.7, 1.5), (4.4, 1.5), (4.0, 0.1), (3.0, -0.2)], [(5.0, 1.4), (7.3, 1.4), (7.0, 0.2), (6.0, -0.45), (5.2, 0.1)],
            [(8.4, 1.4), (10.6, 1.4), (10.2, 0.3), (9.0, 0.0)], [(12.0, 1.0), (14.4, 1.0), (13.9, 0.3), (12.6, 0.1)],
            [(14.0, 0.9), (15.7, 1.0), (16.6, 1.7), (16.1, 2.4), (14.9, 1.9)], [(16.0, 2.5), (17.9, 2.3), (18.0, 3.3), (16.3, 3.3)],
            [(16.6, 0.9), (17.9, 0.9), (17.9, 0.2), (16.8, 0.2)],
        ]

        def scene(view, at, kind):
            d = ImageDraw.Draw(view)
            size = lambda m: int(m * kit.SCALE)
            upright = kind in ("left", "right")
            if upright:
                blots(view, at, blue, aside)
                blots(view, at, deep, [[(7.1, 1.4), (8.7, 1.4), (8.3, 0.5), (7.4, 0.1)], [(10.4, 1.4), (12.2, 1.4), (11.7, 0.4), (10.9, 0.1)], [(16.5, 1.0), (17.6, 1.0), (17.5, 1.8), (16.9, 2.4)], [(4.2, 1.4), (5.1, 1.4), (4.9, 0.8), (4.4, 0.6)]])
                low = Image.new("L", view.size)
                ImageDraw.Draw(low).polygon([at(-1, -0.28), at(5, -0.42), at(11.0, -0.30), at(18, 0.18), at(18, -4), at(-1, -4)], fill=255)
                view.paste(under, (0, 0), low.filter(ImageFilter.GaussianBlur(10)))
                d = ImageDraw.Draw(view)
                d.rectangle((*at(-0.9, 3), *at(1.95, -3)), fill=(58, 62, 66))
                d.polygon([at(16.0, 3.0), at(16.3, 3.12), at(17.9, 3.12), at(17.9, 2.86), at(16.0, 2.86)], fill=(58, 62, 66))
                lines = [[at(x, 0.9), at(x, -0.85)] for x in ribs]
                lines += [[at(2.0, 0.02), at(4.2, 0.05)], [at(4.4, 0.42), at(13.4, 0.42)], [at(4.6, -0.40), at(12.6, -0.36)], [at(11, 0.12), at(17.3, 0.40)]]
                lines += [box(at, *b) for b in (
                    (2.1, -0.3, 0.4, 0.25), (4.7, -0.1, 0.5, 0.35), (5.4, -0.2, 0.3, 0.2), (6.7, 0.05, 0.6, 0.3), (7.8, -0.3, 0.55, 0.28), (9.0, 0.08, 0.4, 0.26),
                    (9.8, -0.25, 0.6, 0.28), (11.9, 0.1, 0.45, 0.24), (14.0, 0.42, 0.5, 0.2),
                )]
                lines += [[at(14.4, 1.2), at(17.1, 1.24)], [at(15.2, 1.95), at(17.25, 2.0)], [at(14.9, 0.9), at(16.9, 2.8)]]
                joints(view, lines)
            else:
                if kind == "top":
                    blots(view, at, blue, above)
                    blots(view, at, deep, [[(8.2, -0.4), (9.4, -1.3), (10.6, -1.0), (10.1, 0.2), (9.0, 0.5)], [(12.2, 1.2), (13.4, 1.0), (13.4, 2.9), (12.6, 2.9)], [(4.4, -0.2), (5.6, -0.7), (6.4, -1.6), (5.2, -1.8), (4.4, -1.2)], [(10.2, -2.6), (11.6, -2.2), (12.0, -3.4), (10.9, -3.9)], [(10.2, 3.2), (11.4, 3.7), (11.6, 4.6), (10.7, 4.5)], [(15.0, -1.0), (16.0, -0.8), (16.6, -2.0), (15.6, -2.2)]])
                    d = ImageDraw.Draw(view)
                    d.polygon([at(1.95, -0.2), at(2.6, -0.28), at(2.6, 0.28), at(1.95, 0.2)], fill=(70, 75, 79))
                    d.rectangle((*at(2.42, -0.36), *at(4.46, 0.36)), fill=(38, 40, 42))
                else:
                    d.rectangle((*at(1.9, -9), *at(19, 9)), fill=under)
                d.rectangle((*at(-0.9, -2), *at(1.95, 2)), fill=(58, 62, 66))
                lines = [[at(x, -1.4), at(x, 1.4)] for x in ribs]
                for s in (-1, 1):
                    edge = lambda y, k: at(self.wing(y)[1] + (self.wing(y)[2] - self.wing(y)[1]) * k, s * y)
                    lines += [[edge(1.6, k), edge(3.0, k), edge(5.0, k)] for k in (0.13, 0.38, 0.60, 0.765)]
                    lines += [[edge(y, 0.12), edge(y, 0.77)] for y in (2.1, 2.7, 3.4, 4.1, 4.6)]
                    lines += [[at(4.5, s * 0.62), at(13.4, s * 0.62)], [at(11.0, s * 1.02), at(17.3, s * 1.1)]]
                    lines += [[at(16.0, s * 1.5), at(17.3, s * 3.2)], [at(16.9, s * 1.5), at(17.5, s * 3.2)]]
                    if kind == "bottom":
                        lines += [box(at, 9.7, min(s * 0.44, s * 0.86), 1.4, 0.42), box(at, 5.45, min(0, s * 0.31), 1.75, 0.31)]
                joints(view, lines)
                if kind == "bottom":
                    # Scorched behind the lift engines.
                    burnt = Image.new("L", view.size)
                    ImageDraw.Draw(burnt).polygon([at(5.4, -0.3), at(8.6, -0.45), at(8.6, 0.45), at(5.4, 0.3)], fill=90)
                    view.paste((60, 62, 64), (0, 0), burnt.filter(ImageFilter.GaussianBlur(40)))

            def letters(view, at):
                d = ImageDraw.Draw(view)
                if upright:
                    red_star(d, *at(16.0, 1.72), size(0.34))
                    kit.stamp(view, "141", *at(5.75, 0.05), size(0.40), (232, 234, 232))
                    kit.stamp(view, "ЯК-141", *at(14.9, 0.60), size(0.13), (226, 228, 226))
                    kit.stamp(view, "ОПАСНО", *at(4.75, -0.55), size(0.08), (150, 40, 38))
                else:
                    for s in (-1, 1):
                        red_star(d, *at(11.55, s * 4.0), size(0.36))
            return letters

        return pictures(grey, scene, 41)

    config = {
        "stem": "y141",
        "extra": [("Models/a10pilot.ac", ["Pilot", "seat"], (0.62, 0, -0.44), -0.45)],
        "fit": (95, -85, 55, -21),
        "heat": {"burner": (14.5, 13.5, 0.9, 0.0, 0.0), "nozzle": (14.57, 13.9, 0.35, 0.0, 0.0)},
    }


# ---------------------------------------------------------------------- F-47


class F47:
    """The Air Force's next fighter, which nobody outside has seen: shaped after
    the pictures its makers have shown, with sizes, bays and belly of our own."""

    ground, belly, skin = -2.35, -0.95, -0.62
    nose_gear, main_gear = (4.1, 0.31, 0.20), (12.75, 1.72, 0.47, 1.42, -0.86)
    bay = (7.7, 12.1, 0.98)
    #: The exhausts: right of the middle, and up.
    jet = (1.15, 0.24)
    #: The bay's ceiling, the main wheel doors' edges and their height.
    roof, main_door, door_low = -0.22, (12.2, 13.6, 1.62, 1.02), -0.955
    #: Rows of the right intake's box, and how deep its duct shows.
    INLET = [(5.2, 0.98, 0.70, -0.94, -0.12, -0.52, 4), (6.0, 0.98, 0.71, -0.955, -0.06, -0.5, 5), (7.2, 0.95, 0.70, -0.94, -0.06, -0.5, 5)]
    duct = 1.6
    CANOPY = [
        (1.45, 0.24, 0.36, 0.52, 0.47, 2), (1.85, 0.37, 0.45, 0.94, 0.56, 2), (2.35, 0.455, 0.52, 1.29, 0.64, 2),
        (2.95, 0.49, 0.57, 1.52, 0.71, 2), (3.5, 0.485, 0.6, 1.55, 0.75, 2), (4.05, 0.46, 0.6, 1.47, 0.76, 2),
    ]

    @staticmethod
    def wing(y):
        """A broad delta: raked tips, and a rear edge that runs to a point beside the exhausts."""
        lead = 7.2 + (y - 1.5) * 0.95 if y < 6.2 else 11.665 + (y - 6.2) * 3.0
        trail = 17.2 + (y - 1.8) * 0.36 if y < 2.9 else 17.6 - (y - 2.9) * 0.97
        return (y, lead, trail, 0.0 + (y - 1.5) * 0.05)

    BODY = [
        (0.0, 0, 0.005, -0.045, -0.035, -0.04, 1.7), (0.4, 0, 0.21, -0.17, 0.13, -0.03, 1.6), (1.0, 0, 0.44, -0.31, 0.34, -0.01, 1.5),
        (1.7, 0, 0.64, -0.43, 0.54, 0, 1.45), (2.6, 0, 0.84, -0.54, 0.74, 0, 1.35), (3.6, 0, 1.06, -0.63, 0.84, 0, 1.25),
        (4.6, 0, 1.36, -0.69, 0.88, 0, 1.15), (6.0, 0, 1.72, -0.72, 0.87, 0, 1.1), (8.0, 0, 2.2, -0.72, 0.81, 0, 1.15),
        (11.0, 0, 2.6, -0.70, 0.70, 0, 1.2), (14.0, 0, 2.6, -0.58, 0.54, 0, 1.25), (15.9, 0, 2.5, -0.30, 0.22, 0, 1.3),
    ]
    KEEL = [
        (5.9, 0, 1.70, -0.95, -0.05, -0.5, 7), (8.0, 0, 1.70, -0.95, -0.05, -0.5, 7), (12.4, 0, 1.70, -0.95, -0.05, -0.5, 7),
        (13.9, 0, 1.62, -0.88, -0.05, -0.46, 7), (15.2, 0, 1.50, -0.56, -0.05, -0.30, 6), (16.6, 0, 1.36, -0.16, -0.05, -0.10, 5),
    ]

    def draw(self):
        canvas(-0.8, 19.6)
        part = lambda rows, a, b: [tuple(kit.curve(rows, x)) for x in np.linspace(a, b, max(2, round((b - a) / 0.25)))]
        first, last, wide = self.bay
        loft("body", part(self.BODY, 0, first), count=80, step=0.09)
        loft("body", part(self.BODY, first, last), arc=(0, math.pi), count=41)
        loft("body", part(self.BODY, last, 15.9), count=80)
        gap = math.acos((wide / 1.70) ** (7 / 2))
        loft("keel", part(self.KEEL, 5.9, first), count=64)
        loft("keel", part(self.KEEL, first, last), arc=(-gap, math.pi + gap), count=64)
        loft("keel", part(self.KEEL, last, 16.6), count=64)
        z, roof, pale = self.belly + 0.01, self.roof, (0.66, 0.67, 0.67)
        for name, quad in (
            ("roof", [(first, -wide, roof), (first, wide, roof), (last, wide, roof), (last, -wide, roof)]),
            ("fore", [(first, -wide, z), (first, wide, z), (first, wide, roof), (first, -wide, roof)]),
            ("aft", [(last, -wide, z), (last, wide, z), (last, wide, roof), (last, -wide, roof)]),
            ("left", [(first, -wide, z), (last, -wide, z), (last, -wide, roof), (first, -wide, roof)]),
            ("right", [(first, wide, z), (last, wide, z), (last, wide, roof), (first, wide, roof)]),
            ("middle", [(first, 0, z), (last, 0, z), (last, 0, roof), (first, 0, roof)]),
        ):
            kit.plate(f"bay-{name}", quad, 0.02, texture=None, color=pale)
        for x in np.linspace(first + 0.45, last - 0.45, 9):
            kit.plate(f"bay-rib{x:.1f}", [(x, -wide, roof - 0.04), (x, wide, roof - 0.04), (x + 0.06, wide, roof - 0.04), (x + 0.06, -wide, roof - 0.04)], 0.08, texture=None, color=(0.56, 0.58, 0.58))
        loft("spine", [
            (3.98, 0, 0.46, 0.4, 1.47, 0.76, 2.2), (4.7, 0, 0.46, 0.4, 1.38, 0.74, 2.1), (6.0, 0, 0.42, 0.4, 1.20, 0.68, 2.0),
            (8.0, 0, 0.32, 0.4, 1.00, 0.60, 2.0), (10.5, 0, 0.22, 0.4, 0.84, 0.55, 2.0), (13.0, 0, 0.08, 0.3, 0.62, 0.45, 2.0),
        ])
        cockpit(self.CANOPY, 2.0, (3.40, 1.30))
        kit.tube("probe", (0.05, 0, -0.04), (-0.62, 0, -0.04), 0.022, taper=0.4, color=(0.55, 0.57, 0.58))
        # The step between the intakes, under the nose.
        kit.plate("diverter", [(5.6, -0.3, -0.66), (5.6, 0.3, -0.66), (6.0, 0.3, -0.945), (6.0, -0.3, -0.945)], 0.03)
        # The rear deck: a point between the exhausts and a tooth under each.
        for side in (-1, 1):
            deck = [(0.0, 13.6, 18.55, 0.0), (0.52, 13.6, 17.35, 0.0), (1.15, 13.6, 17.95, 0.0), (1.80, 13.6, 17.2, 0.015)]
            for a, b in zip(deck, deck[1:]):
                kit.slab(f"deck{side}", [a, b], 0, 1, 0.55, side=side)
        rows = lambda *ys: [self.wing(y) for y in ys]
        out, up = self.jet
        for side, label in ((-1, "l"), (1, "r")):
            y = side * out
            loft(f"trunk-{label}", [
                (5.6, side * 0.80, 0.30, 0.0, 0.30, 0.15, 1.8), (7.2, side * 0.92, 0.62, 0.0, 0.64, 0.12, 1.7), (9.0, side * 1.08, 0.92, 0.0, 0.86, 0.10, 1.6),
                (11.5, y, 1.12, 0.0, 0.93, 0.08, 1.55), (13.6, y, 1.14, 0.0, 0.84, 0.08, 1.7), (15.0, y, 0.98, 0.0, 0.70, 0.15, 2.4), (16.0, y, 0.80, 0.02, 0.60, 0.31, 4),
            ])
            loft(f"nozzle-{label}", [(15.98, y, 0.79, 0.03, 0.59, 0.31, 4), (16.4, y, 0.77, 0.04, 0.52, 0.29, 5), (16.75, y, 0.74, 0.05, 0.45, up, 6)], texture=None, color=(0.24, 0.24, 0.25))
            inner = [np.array(kit.ring(x, w, up - h, up + h, up, 6, 48)) + [0, y, 0] for x, w, h in ((16.75, 0.72, 0.185), (16.3, 0.70, 0.20), (15.7, 0.60, 0.20))]
            kit.add(f"burner-{label}", np.concatenate([*inner, [(15.7, y, up)]]), kit.grid(3, 48) + [(96 + i, 96 + (i + 1) % 48, 144) for i in range(48)], texture=None, color=HOT)
            # The pointed cover over the jet and the warm trough below it.
            for a, b in ((-0.72, 0.0), (0.0, 0.72)):
                tip = lambda q: 17.45 if q == 0 else 16.72
                kit.plate(f"beak-{label}{a}", [(16.7, y + a, 0.455), (16.7, y + b, 0.455), (tip(b), y + b, 0.40 if b == 0 else 0.45), (tip(a), y + a, 0.40 if a == 0 else 0.45)], 0.03, texture=None, color=(0.27, 0.27, 0.28))
            kit.plate(f"trough-{label}", [(16.6, y - 0.70, 0.09), (16.6, y + 0.70, 0.09), (17.62, y + 0.12, 0.045), (17.62, y - 0.12, 0.045)], 0.03, texture=None, color=(0.42, 0.28, 0.18))
            rake = lambda p: p + np.outer(np.clip((6.4 - p[:, 0]) / 1.2, 0, 1) * ((p[:, 2] + 0.2) * -0.95 + (np.abs(p[:, 1]) - 0.95) * 0.5), [1, 0, 0])
            inlet = loft(f"side-{label}", [(x, side * across, *more) for x, across, *more in self.INLET], bend=rake)
            mouth(f"inlet-{label}", inlet, self.duct, (0.42, 0.44, 0.46), thick=0.03)
            slab = lambda name, *a, **more: kit.slab(f"{name}-{label}", *a, side=side, **more)
            slab("wing", rows(1.5, 1.8, 2.9, 3.0), 0, 1, 0.42)
            slab("droop", rows(3.02, 4.5, 6.1), 0, 0.085, 0.46)
            slab("wing", rows(3.0, 4.0, 5.0, 6.12), 0.081, 0.84, 0.46)
            slab("elevon-in", rows(3.02, 3.8, 4.55), 0.846, 1, 0.46)
            slab("elevon-out", rows(4.58, 5.3, 6.1), 0.846, 1, 0.46)
            slab("wing", rows(6.12, 6.2, 6.45, 6.70), 0, 1, 0.44)
            self.foreplane(slab)
            # Two leaves near the tip that open like a book: rudder and brake.
            for name, off in (("up", 1), ("low", -1)):
                spot = lambda y, k: (lambda w: (w[1] + (w[2] - w[1]) * k, side * y, w[3] + off * (w[2] - w[1]) * (0.0235 - (k - 0.62) * 0.050)))(self.wing(y))
                q = [spot(4.7, 0.62), spot(6.0, 0.62), spot(6.0, 0.835), spot(4.7, 0.835)]
                kit.plate(f"leaf-{name}-{label}", q[::side], 0.02)
            color = (0.75, 0.05, 0.04) if side < 0 else (0.04, 0.55, 0.15)
            _, lead, _, h = self.wing(6.70)
            kit.lathe(f"light-{label}", (lead + 0.3, side * 6.70, h), (0, side, 0), [(-0.03, 0.045), (0.02, 0.04), (0.04, 0.01)], count=12, color=color)
            kit.plate(f"door-nose{side}", [(3.4, side * 0.34, -0.575), (4.75, side * 0.34, -0.64), (4.75, side * 0.01, -0.70), (3.4, side * 0.01, -0.635)][::side], 0.02)
            (fore, aft, wide_out, wide_in), low = self.main_door, self.door_low
            kit.plate(f"door-main{side}", [(fore, side * wide_out, low), (aft, side * (wide_out - 0.04), low + 0.05), (aft, side * wide_in, low + 0.035), (fore, side * wide_in, low - 0.01)][::side], 0.02)
            kit.plate(f"door-bay{side}", [(first, side * wide, self.belly - 0.012), (last, side * wide, self.belly - 0.012), (last, side * 0.006, self.belly - 0.012), (first, side * 0.006, self.belly - 0.012)][::side], 0.025)

    def foreplane(self, slab):
        slab("canard", [(1.0, 4.15, 7.35, 0.02), (2.0, 5.30, 7.25, 0.04), (2.85, 6.28, 7.13, 0.06), (2.95, 6.60, 7.02, 0.06)], 0, 1, 0.42)

    def controls(self):
        out = []
        first, last, wide = self.bay
        for side, label in ((-1, "l"), (1, "r")):
            line = lambda share, a, b: hinged(self.wing, side, share, a, b)
            for part, a, b in (("in", 3.02, 4.55), ("out", 4.58, 6.1)):
                out += [([f"elevon-{part}-{label}"], turn(c, *line(0.846, a, b), full(17))) for c in ("elevator", "aileron")]
            for name, way in (("up", -1), ("low", 1)):
                hinge = line(0.62, 4.7, 6.0)
                out += [
                    ([f"leaf-{name}-{label}"], turn("rudder", *hinge, [(-1, 0), (0, 0), (1, way * 42)] if side > 0 else [(-1, way * 42), (0, 0), (1, 0)])),
                    ([f"leaf-{name}-{label}"], turn("brake", *hinge, [(0, 0), (1, way * 50)])),
                ]
            out += [
                ([f"droop-{label}"], turn("flaps", *line(0.085, 3.02, 6.1), [(0, 0), (1, -20)])),
                ([f"door-nose{side}"], turn("gear", (4, side * 0.34, -0.61), (1, 0, 0), [(0, 0), (0.35, side * 88), (1, side * 88)])),
                ([f"door-main{side}"], turn("gear", ((self.main_door[0] + self.main_door[1]) / 2, side * (self.main_door[2] - 0.01), self.door_low + 0.025), (1, 0, 0), [(0, 0), (0.35, side * 85), (1, side * 85)])),
                ([f"door-bay{side}"], turn("bay", (9, side * wide, self.belly), (1, 0, 0), [(0, 0), (1, side * 95)])),
            ]
        return out + gear_steps(self.nose_gear, self.main_gear, self.skin)

    def paint(self):
        grey, dark, under, line, ink = (146, 152, 158), (112, 119, 127), (128, 134, 141), (70, 75, 81), (84, 90, 97)
        ribs = (1.0, 4.6, 5.8, 7.2, 8.6, 10.0, 11.4, 12.8, 14.2, 15.5)

        def saw(at, x0, y0, x1, y1, tooth=0.06, step=0.18):
            a, b = np.array([x0, y0]), np.array([x1, y1])
            count = max(2, round(float(np.linalg.norm(b - a)) / step))
            across = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a) * tooth
            return [at(*(a + (b - a) * i / count + (across if i % 2 else 0))) for i in range(count + 1)]

        def scene(view, at, kind):
            d = ImageDraw.Draw(view)
            if kind in ("left", "right"):
                blots(view, at, dark, [[(1.6, 0.35), (3.2, 0.62), (3.6, 0.1), (2.2, -0.25)]])
                lines = [[at(x, 1.1), at(x, -0.95)] for x in ribs]
                lines += [box(at, *b) for b in ((0.95, -0.12, 0.35, 0.16), (2.4, -0.22, 0.45, 0.2), (3.6, -0.15, 0.4, 0.2))]
                joints(view, lines, line, 110)
            else:
                if kind == "top":
                    blots(view, at, dark, [
                        [(8.6, 2.6), (10.4, 2.3), (12.4, 3.0), (12.9, 4.6), (11.6, 5.4), (10.4, 4.2)], [(13.6, 1.9), (15.6, 2.2), (15.4, 3.6), (14.0, 3.9)],
                        [(8.9, -2.9), (10.6, -2.2), (12.0, -3.2), (11.8, -4.9), (10.7, -4.8)], [(13.0, -2.4), (15.2, -2.0), (16.0, -3.2), (14.2, -4.6), (13.2, -3.8)],
                        [(4.2, 0.5), (5.8, 1.0), (6.2, 0.2), (5.2, -0.4)], [(7.4, -0.3), (9.4, -0.9), (10.4, -0.2), (9.0, 0.6)], [(5.6, 1.7), (6.9, 2.0), (6.8, 2.8), (6.2, 2.4)], [(11.4, 0.6), (13.4, 1.4), (13.9, 0.3), (12.2, -0.2)],
                    ])
                    d = ImageDraw.Draw(view)
                    d.rectangle((*at(1.45, -0.44), *at(4.03, 0.44)), fill=(38, 40, 42))
                    d.polygon([at(0.75, -0.15), at(1.5, -0.27), at(1.5, 0.27), at(0.75, 0.15)], fill=(58, 60, 63))
                    for s in (-1, 1):
                        # Slots of the small upper intakes.
                        for k in range(3):
                            d.polygon([at(5.5 + k * 0.42, s * 0.62), at(5.72 + k * 0.42, s * 0.62), at(5.98 + k * 0.42, s * 1.05), at(5.76 + k * 0.42, s * 1.05)], fill=(48, 51, 55))
                else:
                    d.rectangle((*at(0.3, -9), *at(19, 9)), fill=under)
                lines = [[at(x, -1.7), at(x, 1.7)] for x in ribs]
                for s in (-1, 1):
                    edge = lambda y, k: (self.wing(y)[1] + (self.wing(y)[2] - self.wing(y)[1]) * k, s * y)
                    lines += [[at(*edge(2.4, k)), at(*edge(6.2, k))] for k in (0.085, 0.36)]
                    lines += [[at(*edge(y, 0.085)), at(*edge(y, 0.62))] for y in (3.3, 4.7, 6.0)]
                    lines += [saw(at, *edge(2.0, 0.60), *edge(4.6, 0.60)), saw(at, 6.9, s * 0.95, 14.5, s * 2.1)]
                    lines += [[at(17.2, s * 1.8), at(14.2, s * 1.9)]]
                    if kind == "bottom":
                        lines += [saw(at, 7.65, s * 1.0, 12.15, s * 1.0), saw(at, 7.65, 0, 7.65, s * 1.0), saw(at, 12.15, 0, 12.15, s * 1.0), saw(at, 12.2, s * 1.02, 13.6, s * 1.02), box(at, 8.2, min(s * 1.15, s * 1.55), 2.6, 0.40)]
                joints(view, lines, line, 130 if kind == "top" else 190)

            def letters(view, at):
                size = lambda m: int(m * kit.SCALE)
                if kind in ("left", "right"):
                    kit.stamp(view, "001", *at(4.35, 0.42), size(0.20), ink)
                    kit.stamp(view, "RESCUE", *at(2.6, 0.12), size(0.06), ink)
                elif kind == "top":
                    ghost_star(view, *at(11.9, -4.75), size(0.36), (74, 80, 87), grey)
                else:
                    ghost_star(view, *at(11.9, 4.75), size(0.36), (84, 90, 97), under)
            return letters

        return pictures(grey, scene, 47)

    config = {
        "stem": "f47",
        "extra": [("Models/a10pilot.ac", ["Pilot", "seat"], (0.02, 0, -0.25), -0.45)],
        "fit": (115, -72, 24, -23),
        "flame": ((16.8, 0.24), (-48, 0)),
        "heat": {
            "burner": (16.75, 15.7, 0.95, 1.15, 0.24), "nozzle": (16.8, 16.0, 0.35, 1.15, 0.24),
            "beak": (17.3, 16.6, 0.2, 1.15, 0.3), "trough": (17.4, 16.5, 0.3, 1.15, 0.1),
        },
        # Opposite to the elevons.
        "moves": [(["canard-?"], "turn", "elevator", (6.1, 0, 0.03), (0, 1, 0), [(-1, -0.24), (1, 0.24)])],
    }


# ------------------------------------------------------------------ F/A-XX


class Faxx(F47):
    """The Navy's next fighter: Boeing's pictures show a very broad jet without
    tails, its raised wings growing out of a chine round a shorter nose than the
    F-47's, trapezoid intakes low on the sides and stout legs with twin nose
    wheels. Sizes, belly, bay, hook and wing fold are our own guess."""

    nose_gear, main_gear = (4.2, 0.36, 0.25), (13.0, 2.42, 0.56, 1.95, -0.10)
    #: Long and wide enough for all the F-22N's bay stores, whose places it keeps.
    bay = (6.85, 14.3, 1.42)
    roof, main_door, door_low = -0.005, (12.3, 13.9, 2.28, 1.72), -0.19
    INLET = [(5.45, 1.13, 0.60, -0.94, -0.02, -0.5, 3.4), (6.1, 1.11, 0.62, -0.955, -0.02, -0.5, 4.5), (6.85, 1.05, 0.64, -0.945, -0.04, -0.5, 6)]
    duct = 0.9
    #: A tall one-piece bubble.
    CANOPY = [
        (1.40, 0.22, 0.36, 0.52, 0.46, 2), (1.85, 0.40, 0.45, 1.03, 0.56, 2), (2.35, 0.50, 0.52, 1.44, 0.64, 2),
        (2.95, 0.54, 0.57, 1.66, 0.71, 2), (3.5, 0.52, 0.6, 1.64, 0.75, 2), (4.05, 0.46, 0.6, 1.47, 0.76, 2),
    ]

    @staticmethod
    def wing(y):
        """More swept than the F-47's, raised, its rear edge a shallow W."""
        lead = 6.9 + (y - 1.5) * 1.22 if y < 6.2 else 12.634 + (y - 6.2) * 2.6
        trail = 17.3 + (y - 1.8) * 0.20 if y < 2.9 else 17.52 - (y - 2.9) * 0.56
        return (y, lead, trail, (y - 1.5) * 0.085)

    BODY = [
        (0.0, 0, 0.005, -0.075, -0.065, -0.07, 1.7), (0.35, 0, 0.22, -0.20, 0.13, -0.05, 1.4), (0.9, 0, 0.47, -0.36, 0.36, -0.04, 1.2),
        (1.6, 0, 0.75, -0.50, 0.58, -0.02, 1.08), (2.6, 0, 1.10, -0.64, 0.82, 0, 0.98), (3.6, 0, 1.42, -0.72, 0.95, 0, 0.94),
        (4.6, 0, 1.70, -0.76, 0.98, 0, 0.94), (6.0, 0, 1.98, -0.76, 0.93, 0, 1.0), (8.0, 0, 2.2, -0.72, 0.82, 0, 1.15),
        (11.0, 0, 2.6, -0.70, 0.70, 0, 1.2), (14.0, 0, 2.6, -0.58, 0.54, 0, 1.25), (15.9, 0, 2.5, -0.30, 0.22, 0, 1.3),
    ]
    KEEL = [
        (5.9, 0, 1.70, -0.95, -0.02, -0.5, 7), (14.4, 0, 1.70, -0.95, -0.02, -0.5, 7), (15.2, 0, 1.62, -0.72, -0.02, -0.38, 6),
        (16.6, 0, 1.36, -0.16, -0.05, -0.10, 5),
    ]

    def foreplane(self, slab):
        # No foreplane: the chine runs out into the wing's root.
        slab("root", [(1.4, 3.7, 9.0, 0.0), (1.7, 4.9, 9.0, 0.0), (1.9, 6.2, 9.0, 0.02), (2.3, 7.75, 9.2, 0.065)], 0, 1, 0.20)

    def draw(self):
        super().draw()
        kit.meshes[:] = [m for m in kit.meshes if "frame-0" not in m.names]
        for mesh in kit.meshes:
            if "hood" in mesh.names or "headup" in mesh.names:
                mesh.points = np.array(mesh.points, float) + [0.26, 0, -0.14]
        kit.tube("hook", (14.9, 0, -0.74), (16.9, 0, -0.10), 0.045, color=(0.86, 0.86, 0.84))
        kit.tube("hook", (16.82, 0, -0.10), (17.02, 0, -0.20), 0.07, color=(0.25, 0.25, 0.26))

    def controls(self):
        return super().controls() + [(["hook"], turn("hook", (14.9, 0, -0.74), (0, 1, 0), [(0, 0), (1, 46)]))]

    def paint(self):
        grey, dark, under, line, ink = (152, 158, 162), (128, 135, 141), (168, 173, 176), (88, 93, 98), (92, 98, 104)
        ribs = (1.0, 4.6, 5.9, 7.4, 8.9, 10.4, 11.9, 13.4, 14.9, 15.7)

        def scene(view, at, kind):
            d = ImageDraw.Draw(view)
            if kind in ("left", "right"):
                lines = [[at(x, 1.1), at(x, -0.95)] for x in ribs]
                lines += [box(at, *b) for b in ((0.95, -0.2, 0.35, 0.16), (2.4, -0.3, 0.45, 0.2), (3.6, -0.25, 0.4, 0.2))]
                joints(view, lines, line, 110)
            else:
                tone = grey if kind == "top" else under
                d.rectangle((*at(-0.8, -9), *at(19.5, 9)), fill=tone)
                # Darker coatings: the nose, the edges and the walkways.
                d.rectangle((*at(-0.8, -2), *at(0.95, 2)), fill=dark)
                for s in (-1, 1):
                    edge = lambda y, k: (self.wing(y)[1] + (self.wing(y)[2] - self.wing(y)[1]) * k, s * y)
                    d.polygon([at(3.3, s * 1.5), at(6.9, s * 2.2), at(*edge(6.2, 0)), at(*edge(6.7, 0)), at(*edge(6.7, 0.12)), at(*edge(6.1, 0.085)), at(*edge(2.2, 0.05)), at(3.3, s * 1.28)], fill=dark)
                if kind == "top":
                    d.rectangle((*at(1.45, -0.44), *at(4.03, 0.44)), fill=(38, 40, 42))
                    d.polygon([at(0.75, -0.15), at(1.5, -0.27), at(1.5, 0.27), at(0.75, 0.15)], fill=(58, 60, 63))
                lines = [[at(x, -1.7), at(x, 1.7)] for x in ribs]
                for s in (-1, 1):
                    edge = lambda y, k: (self.wing(y)[1] + (self.wing(y)[2] - self.wing(y)[1]) * k, s * y)
                    lines += [[at(*edge(2.4, k)), at(*edge(6.2, k))] for k in (0.085, 0.36, 0.62)]
                    lines += [[at(*edge(y, 0.085)), at(*edge(y, 0.84))] for y in (3.3, 6.0)]
                    # The fold: a double seam and its hinge covers.
                    fold = [[at(*edge(y, 0.02)), at(*edge(y, 0.84))] for y in (4.54, 4.60)]
                    lines += fold + fold
                    lines += [box(at, edge(4.57, k)[0], s * 4.57 - 0.13, 0.5, 0.26) for k in (0.2, 0.42, 0.66)]
                    if kind == "bottom":
                        first, last, wide = self.bay
                        lines += [box(at, first, min(0, s * wide), last - first, wide), box(at, 12.3, min(s * 1.72, s * 2.28), 1.6, 0.56)]
                joints(view, lines, line, 130 if kind == "top" else 190)

            def letters(view, at):
                size = lambda m: int(m * kit.SCALE)
                if kind in ("left", "right"):
                    kit.stamp(view, "100", *at(2.3, -0.24), size(0.24), ink)
                    kit.stamp(view, "RESCUE", *at(2.6, 0.12), size(0.06), ink)
                    kit.stamp(view, "NAVY", *at(9.6, 0.36), size(0.30), ink)
                elif kind == "top":
                    ghost_star(view, *at(13.4, -3.65), size(0.36), (84, 90, 97), grey)
                else:
                    ghost_star(view, *at(13.4, 3.65), size(0.36), (100, 106, 112), under)
            return letters

        return pictures(grey, scene, 53)

    config = {**F47.config, "stem": "faxx", "glass_color": (0.30, 0.25, 0.13)}
    config.pop("moves")


# ----------------------------------------------------------- XR-10 Nightjar


class Nightjar:
    """Our own Mach 10 research jet: a slim wave rider with drooped wingtips, a
    single wedge of a fin and a scramjet box under the body. No real or film
    aircraft is copied."""

    ground, belly, skin = -2.55, -1.22, -0.50
    nose_gear, main_gear = (7.2, 0.30, 0.19), (15.6, 1.78, 0.42, 1.62, -0.22)

    @staticmethod
    def wing(y):
        """A long root, a steep delta, and tips bent down from 3.7."""
        lead = 7.0 + (y - 1.0) * 2.65 if y < 3.7 else 14.155 + (y - 3.7) * 1.9
        return (y, lead, 21.9 - (y - 1.0) * 0.32, -0.02 if y < 3.7 else -0.02 - (y - 3.7) * 0.62)

    @staticmethod
    def fin(z):
        return (z, 16.4 + (z - 0.7) * 1.22, 22.1 + (z - 0.7) * 0.18, 0)

    BODY = [
        (0.0, 0, 0.004, -0.025, -0.015, -0.02, 1.6), (0.7, 0, 0.13, -0.10, 0.07, -0.02, 1.5), (2.0, 0, 0.36, -0.24, 0.25, -0.01, 1.4),
        (4.0, 0, 0.70, -0.40, 0.52, 0, 1.3), (5.5, 0, 0.94, -0.48, 0.72, 0, 1.3), (7.0, 0, 1.18, -0.54, 0.86, 0, 1.3),
        (9.0, 0, 1.45, -0.58, 0.95, 0, 1.35), (12.0, 0, 1.70, -0.58, 0.97, 0, 1.4), (16.0, 0, 1.75, -0.50, 0.90, 0, 1.45),
        (19.0, 0, 1.62, -0.34, 0.74, 0, 1.5), (21.9, 0, 1.35, -0.03, 0.42, 0.05, 1.6),
    ]

    def draw(self):
        canvas(-0.4, 23.6)
        loft("body", self.BODY, count=80, step=0.12, blunt=False)
        kit.plate("stern", [(21.89, -1.2, 0.0), (21.89, 1.2, 0.0), (21.89, 0.8, 0.32), (21.89, -0.8, 0.32)], 0.02, texture=None, color=(0.10, 0.10, 0.11))
        loft("spine", [
            (7.24, 0, 0.39, 0.4, 1.17, 0.74, 2.2), (8.5, 0, 0.38, 0.4, 1.16, 0.72, 2.1), (11.0, 0, 0.32, 0.4, 1.12, 0.70, 2.0),
            (15.0, 0, 0.22, 0.4, 1.04, 0.66, 2.0), (18.5, 0, 0.16, 0.3, 0.88, 0.56, 2.0), (21.9, 0, 0.12, 0.1, 0.52, 0.32, 2.0),
        ])
        cockpit([
            (4.95, 0.20, 0.50, 0.68, 0.60, 2), (5.5, 0.33, 0.56, 0.93, 0.66, 2), (6.0, 0.39, 0.6, 1.10, 0.71, 2),
            (6.6, 0.41, 0.62, 1.19, 0.75, 2), (7.3, 0.39, 0.62, 1.17, 0.76, 2),
        ], 5.7, (6.70, 1.00))
        # The scramjet: a box whose roof is the body, cut off square at the back.
        sweep = lambda p: p + np.outer(np.clip((10.6 - p[:, 0]) / 1.6, 0, 1) * (p[:, 2] + 0.4) * -1.5, [1, 0, 0])
        for side, label in ((-1, "l"), (1, "r")):
            y = side * 0.60
            inlet = loft(f"side-{label}", [
                (9.0, y, 0.60, -1.20, -0.36, -0.8, 8), (11.0, y, 0.60, -1.22, -0.30, -0.8, 8), (15.5, y, 0.60, -1.20, -0.25, -0.75, 8), (17.8, y, 0.60, -1.08, -0.22, -0.65, 8),
            ], bend=sweep)
            mouth(f"inlet-{label}", inlet, 1.5, (0.16, 0.16, 0.17), thick=0.02)
            loft(f"nozzle-{label}", [(17.78, y, 0.60, -1.08, -0.20, -0.64, 8), (18.4, y, 0.585, -1.02, -0.19, -0.60, 8)], texture=None, color=(0.20, 0.19, 0.19))
            inner = [np.array(kit.ring(x, w, -0.60 - h, -0.60 + h, -0.60, 8, 48)) + [0, y, 0] for x, w, h in ((18.4, 0.56, 0.385), (17.8, 0.54, 0.38), (17.0, 0.50, 0.34))]
            kit.add(f"burner-{label}", np.concatenate([*inner, [(17.0, y, -0.60)]]), kit.grid(3, 48) + [(96 + i, 96 + (i + 1) % 48, 144) for i in range(48)], texture=None, color=HOT)
            # The tail's underside is the upper half of the nozzle.
            kit.plate(f"ramp-{label}", [(18.3, side * 0.02, -0.40), (18.3, side * 1.16, -0.34), (21.88, side * 1.10, -0.02), (21.88, side * 0.02, -0.05)][::side], 0.03, texture=None, color=(0.30, 0.25, 0.22))
            rows = lambda *ys: [self.wing(y) for y in ys]
            slab = lambda name, *a, **more: kit.slab(f"{name}-{label}", *a, side=side, **more)
            slab("wing", rows(0.95, 1.80), 0, 1, 0.30)
            slab("wing", rows(1.79, 2.7, 3.66), 0, 0.868, 0.30)
            slab("elevon-in", rows(1.82, 2.70), 0.874, 1, 0.30)
            slab("elevon-out", rows(2.73, 3.64), 0.874, 1, 0.30)
            slab("wing", rows(3.66, 3.70), 0, 1, 0.30)
            slab("tip", rows(3.70, 4.4, 5.15, 5.25), 0, 1, 0.32)
            color = (0.75, 0.05, 0.04) if side < 0 else (0.04, 0.55, 0.15)
            _, lead, _, h = self.wing(5.25)
            kit.lathe(f"light-{label}", (lead + 0.5, side * 5.26, h), (0, side, 0), [(-0.03, 0.045), (0.02, 0.04), (0.04, 0.01)], count=12, color=color)
            kit.plate(f"brake-{label}", [(17.0, side * 0.30, 0.835), (18.6, side * 0.27, 0.735), (18.6, side * 0.80, 0.50), (17.0, side * 0.90, 0.565)][::-side], 0.03)
            kit.plate(f"door-nose{side}", [(6.5, side * 0.31, -0.43), (7.9, side * 0.31, -0.47), (7.9, side * 0.01, -0.565), (6.5, side * 0.01, -0.53)][::side], 0.02)
            kit.plate(f"door-main{side}", [(14.9, side * 1.98, -0.19), (16.5, side * 1.98, -0.19), (16.5, side * 1.36, -0.27), (14.9, side * 1.36, -0.27)][::side], 0.02)
        kit.slab("fin", [self.fin(z) for z in (0.45, 0.95)], 0, 1, 0.55, upright=True)
        kit.slab("fin", [self.fin(z) for z in (0.95, 1.9, 2.75)], 0, 0.74, 0.55, upright=True)
        kit.slab("rudder", [self.fin(z) for z in (0.97, 1.9, 2.74)], 0.75, 1, 0.55, upright=True)
        kit.slab("fin", [self.fin(z) for z in (2.75, 3.0, 3.06)], 0, 1, 0.55, upright=True)

    def controls(self):
        out = [(["rudder"], turn("rudder", *kit.hinge(lambda z: self.fin(z)[1:3], 0.97, 2.74, 0.75), full(18)))]
        for side, label in ((-1, "l"), (1, "r")):
            for part, a, b in (("in", 1.82, 2.70), ("out", 2.73, 3.64)):
                line = hinged(self.wing, side, 0.874, a, b)
                out += [([f"elevon-{part}-{label}"], turn(c, *line, table)) for c, table in (("elevator", full(15)), ("aileron", full(12)), ("flaps", [(0, 0), (1, 10)]))]
            out += [
                ([f"brake-{label}"], turn("brake", (17.0, 0, 0.70), (0, 1, 0), [(0, 0), (1, -38)])),
                ([f"door-nose{side}"], turn("gear", (7, side * 0.31, -0.45), (1, 0, 0), [(0, 0), (0.35, side * 85), (1, side * 85)])),
                ([f"door-main{side}"], turn("gear", (15.5, side * 1.98, -0.19), (1, 0, 0), [(0, 0), (0.35, side * 85), (1, side * 85)])),
            ]
        return out + gear_steps(self.nose_gear, self.main_gear, self.skin)

    def paint(self):
        bone, black, tile, orange, ink = (216, 213, 204), (38, 39, 42), (58, 59, 63), (206, 92, 36), (44, 46, 52)
        ribs = (1.6, 3.0, 4.6, 7.6, 9.4, 11.2, 13.0, 14.8, 16.6, 18.4, 20.2)

        def scene(view, at, kind):
            d = ImageDraw.Draw(view)
            lines, tiles = [], []
            if kind in ("left", "right"):
                # Bone above, heat tiles below, an orange line between them.
                d.polygon([at(-0.4, 3), at(1.5, 3), at(2.1, -0.02), at(24, -0.02), at(24, -9), at(-0.4, -9)], fill=black)
                d.polygon([at(1.5, 3), at(1.9, 0.13), at(7.6, 0.13), at(8.2, -0.02), at(2.1, -0.02)], fill=black)
                d.polygon([at(8.0, -0.02), at(24, -0.02), at(24, 0.05), at(7.9, 0.05)], fill=orange)
                front = lambda z: self.fin(z)[1]
                d.polygon([at(front(1.0) - 0.1, 1.0), at(front(3.1) - 0.1, 3.1), at(front(3.1) + 0.30, 3.1), at(front(1.0) + 0.45, 1.0)], fill=black)
                d.rectangle((*at(16, 2.56), *at(24, 2.44)), fill=orange)
                lines = [[at(x, 1.3), at(x, 0.05)] for x in ribs]
                tiles = [[at(x, -0.05), at(x, -1.3)] for x in np.arange(1.5, 23, 0.42)] + [[at(1, z), at(23, z)] for z in (-0.25, -0.5, -0.75, -1.0)]
            elif kind == "top":
                for s in (-1, 1):
                    # The front edges take the heat.
                    edge = [(0.0, 0.0), (2.0, 0.36), (4.0, 0.70), (7.0, 1.18), (7.6, 1.23)] + [(self.wing(y)[1], y) for y in (1.7, 3.7, 5.3)]
                    inner = [(x + 0.95 if x > 3 else x + 1.0, max(0.0, y - 0.10)) for x, y in edge]
                    d.polygon([at(-0.4, 0)] + [at(x - 0.1, s * (y + 0.1)) for x, y in edge] + [at(x, s * y) for x, y in reversed(inner)], fill=black)
                    d.line([at(x + 0.05, s * y) for x, y in inner], fill=orange, width=max(2, int(0.06 * kit.SCALE)))
                    k = lambda y, share: at(self.wing(y)[1] + (self.wing(y)[2] - self.wing(y)[1]) * share, s * y)
                    lines += [[k(1.8, share), k(3.7, share), k(5.2, share)] for share in (0.45, 0.70)]
                    lines += [[k(y, 0.14), k(y, 0.87)] for y in (2.3, 3.0)] + [[k(3.7, 0.1), k(3.7, 1)]]
                d.rectangle((*at(4.9, -0.38), *at(7.28, 0.38)), fill=(34, 35, 38))
                d.polygon([at(0.0, -0.4), at(1.5, -0.4), at(1.5, 0.4), at(0.0, 0.4)], fill=black)
                lines += [[at(x, -1.6), at(x, 1.6)] for x in ribs]
            else:
                d.rectangle((0, 0, SIDE, SIDE), fill=black)
                tiles = [[at(x, -5.3), at(x, 5.3)] for x in np.arange(1.5, 23, 0.42)] + [[at(1, y), at(23, y)] for y in np.arange(-5.1, 5.2, 0.42)]
            joints(view, lines, (112, 110, 104), 120)
            joints(view, tiles, tile, 150)

            def letters(view, at):
                size = lambda m: int(m * kit.SCALE)
                if kind in ("left", "right"):
                    kit.stamp(view, "XR-10", *at(20.1, 1.72), size(0.42), ink)
                    kit.stamp(view, "NIGHTJAR", *at(9.3, 0.42), size(0.22), ink)
                    kit.star(view, *at(11.8, 0.40), size(0.17))
                    kit.stamp(view, "RESCUE", *at(5.4, 0.36), size(0.06), orange)
            return letters

        return pictures(bone, scene, 90)

    config = {
        "stem": "xr10",
        "extra": [("Models/a10pilot.ac", ["Pilot", "seat"], (3.32, 0, -0.55), -0.45)],
        "fit": (128, -108, 30, -25),
        "flame": ((18.5, -0.60), (-48, 0)),
        "heat": {"burner": (18.4, 17.0, 0.95, 0.60, -0.60), "nozzle": (18.45, 17.6, 0.4, 0.60, -0.60), "ramp": (18.3, 21.5, 0.35, 0.60, -0.3)},
    }


PLANES = {"x29": ("X-29", X29), "x31": ("X-31", X31), "x32": ("X-32", X32), "yak141": ("Yak-141", Yak141), "f47": ("F-47", F47), "faxx": ("F/A-XX", Faxx), "xr10": ("XR-10 Nightjar", Nightjar)}


def main():
    args = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    args.add_argument("aircraft", choices=tuple(PLANES))
    args.add_argument("source", type=Path)
    args.add_argument("out", type=Path)
    args = args.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    name, make = PLANES[args.aircraft]
    plane = make()
    plane.draw()
    wheels(plane.nose_gear, plane.main_gear, plane.ground, getattr(plane, "skin", plane.belly))
    config = {
        "credit": [f"Jane's ATF revival, {name}, GPL-3.0", PILOT],
        "skins": ["side", "top", "bottom"],
        "skin_files": plane.paint(),
        "paint": kit.paints,
        "scale": 9.843,
        "glass_color": (0.16, 0.17, 0.17),
        "panels": 0.4,
        **plane.config,
    }
    parts = assemble(config, args.source, list(kit.MATERIALS), kit.meshes, plane.controls())
    write(config, parts, args.source, args.out)


if __name__ == "__main__":
    main()
