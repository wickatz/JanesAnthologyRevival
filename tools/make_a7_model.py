#!/usr/bin/env python3
"""Draw the detailed A-7E Corsair II, for which no open model was found.

Everything is lofted here from the aircraft's published dimensions; only the
pilot comes from the FlightGear A-10 (see flightgear_aircraft.py).

    python3 tools/make_a7_model.py A10_DOWNLOAD_DIR assets/aircraft/models

Lengths are metres aft of the nose, right of the center and above the engine axis.
"""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from flightgear_aircraft import PILOT
from import_flightgear import Mesh, Step, Surface, assemble, write

SIDE = 2048
SPAN = 5.9
#: Texels a metre and the pictures' first metre, nose to tail.
SCALE, FRONT = SIDE / 14.6, -0.2
PAINT, PLAIN, GLASS = 0, 1, 2
MATERIALS = [((1, 1, 1), 0), ((1, 1, 1), 0), ((1, 1, 1), 0.8)]
meshes, paints = [], []


# ------------------------------------------------------------------ surfaces


def add(name, points, triangles, texture="paint", crease=35.0, material=PAINT, color=None, solid=False):
    """One object. Painted triangles look up the side, top or bottom picture by
    the way they face; a solid's triangles are turned to face out."""
    points = np.asarray(points, float)
    if solid:
        a, b, c = np.moveaxis((points - points.mean(0))[np.array(triangles)], 1, 0)
        if np.sum(a * np.cross(b, c)) < 0:
            triangles = [t[::-1] for t in triangles]
    groups = {}
    for t in triangles:
        p = points[list(t)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        size = np.linalg.norm(n)
        if size < 1e-10:
            continue
        s = Surface()
        s.points, s.smooth, s.material = np.array(t), True, material
        n, x = n / size, (p[:, 0] - FRONT) * SCALE
        if texture != "paint":
            skin, s.uv = None, np.zeros((3, 2))
        elif abs(n[2]) > 0.62:
            skin = "top" if n[2] > 0 else "bottom"
            s.uv = np.stack([x, SIDE / 2 + p[:, 1] * SCALE], 1)
        else:
            skin = "side"
            row = (3.0 - p[:, 2]) * SCALE + (SIDE / 2 if n[1] > 0 else 0)
            s.uv = np.stack([SIDE - x if n[1] > 0 else x, row], 1)
        s.uv = s.uv / SIDE * [1, -1] + [0, 1]
        groups.setdefault(skin, []).append(s)
    for skin, surfaces in groups.items():
        meshes.append(Mesh([name], skin, crease, points, surfaces))
    if color is not None:
        paints.append(([name], color))


def curve(stations, x):
    """Smooth values between rows of stations (first column: where)."""
    s = np.array(stations, float)
    at = np.clip(np.searchsorted(s[:, 0], x, side="right") - 1, 0, len(s) - 2)
    slope = np.gradient(s, s[:, 0], axis=0)
    h = s[at + 1, 0] - s[at, 0]
    t = np.clip((x - s[at, 0]) / h, 0, 1)
    return (
        s[at] * (1 + 2 * t) * (1 - t) ** 2
        + slope[at] * h * t * (1 - t) ** 2
        + s[at + 1] * t * t * (3 - 2 * t)
        - slope[at + 1] * h * t * t * (1 - t)
    )


def grid(rows, columns, closed=True):
    """Triangles of a rows x columns sheet of points."""
    out = []
    for r in range(rows - 1):
        for c in range(columns if closed else columns - 1):
            a, b = r * columns + c, r * columns + (c + 1) % columns
            out += [(a, a + columns, b), (b, a + columns, b + columns)]
    return out


def ring(x, w, low, high, middle, power, count=48, start=0.0, end=2 * math.pi):
    """A rounded box cross section."""
    out = []
    for i in range(count):
        a = start + (end - start) * i / (count if end - start > 6.28 else count - 1)
        c, s = math.cos(a), math.sin(a)
        y = w * math.copysign(abs(c) ** (2 / power), c)
        tall = (high - middle) if s > 0 else (middle - low)
        out.append((x, y, middle + tall * math.copysign(abs(s) ** (2 / power), s)))
    return out


def body(name, stations, step=0.12, count=48, blunt=False, **more):
    """A loft through (x, half width, bottom, top, middle, squareness) stations."""
    first, last = stations[0][0], stations[-1][0]
    xs = np.linspace(first, last, max(2, round((last - first) / step) + 1))
    if blunt:
        # Closer together where the front end rounds off.
        xs = first + (xs - first) ** 2 / (last - first)
    points = [p for x in xs for p in ring(x, *curve(stations, x)[1:], count=count)]
    # Counted so that the outside faces out.
    add(name, points, [t[::-1] for t in grid(len(xs), count)], **more)


def tube(name, a, b, radius, count=14, ends=True, taper=1.0, **more):
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, [0.31, 0.9, 0.27])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    points = [
        end + (u * math.cos(t) + v * math.sin(t)) * r
        for end, r in ((a, radius), (b, radius * taper))
        for t in (2 * math.pi * i / count for i in range(count))
    ]
    triangles = [t[::-1] for t in grid(2, count)]
    if ends:
        triangles += [(0, i + 1, i) for i in range(1, count - 1)]
        triangles += [(count, count + i, count + i + 1) for i in range(1, count - 1)]
    add(name, points, triangles, texture=None, solid=True, **more)


def lathe(name, center, axis, profile, count=32, inside=False, **more):
    """Turned about `axis` (out along it, radius)."""
    axis = np.array(axis, float) / np.linalg.norm(axis)
    u = np.cross(axis, [0.2, 0.1, 0.97])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    points = [
        np.array(center) + axis * out + (u * math.cos(t) + v * math.sin(t)) * r
        for out, r in profile
        for t in (2 * math.pi * i / count for i in range(count))
    ]
    first = len(meshes)
    add(name, points, grid(len(profile), count), texture=None, solid=True, **more)
    if inside:
        for surface in (s for mesh in meshes[first:] for s in mesh.surfaces):
            surface.points = surface.points[::-1]


def plate(name, corners, thick, **more):
    """A flat panel with a little thickness."""
    c = np.array(corners, float)
    n = np.cross(c[1] - c[0], c[2] - c[0])
    n = n / np.linalg.norm(n) * thick / 2
    k = len(c)
    triangles = [(0, i, i + 1) for i in range(1, k - 1)]
    triangles += [(k, k + i + 1, k + i) for i in range(1, k - 1)]
    triangles += [
        t for i in range(k) for t in ((i, k + i, (i + 1) % k), ((i + 1) % k, k + i, k + (i + 1) % k))
    ]
    add(name, np.concatenate([c + n, c - n]), triangles, solid=True, **more)


def section(chord):
    """Half thickness of a NACA 65A007-like section, as a share of the chord."""
    c = np.clip(chord, 0, 1)
    return 5 * 0.07 * (
        0.2969 * np.sqrt(c) - 0.1260 * c - 0.3516 * c**2 + 0.2843 * c**3 - 0.1036 * c**4
    )


def slab(name, stations, front, back, thick=1.0, side=1, upright=False, tip=False, count=11):
    """A piece of a flying surface between two shares of the chord. Stations:
    (across, leading edge, trailing edge, height)."""
    share = front + (back - front) * (1 - np.cos(np.linspace(0, math.pi, count))) / 2
    points = []
    for across, lead, trail, height in stations:
        chord = trail - lead
        half = section(share) * chord * thick
        x = lead + share * chord
        loop = [(a, h) for a, h in zip(x, half)]
        if front > 0:
            # A rounded nose for hinged pieces.
            loop = [(x[0] - half[0] * 0.75, 0.0), *loop]
        loop += [(a, -h) for a, h in zip(x[::-1], half[::-1])]
        for a, h in loop:
            points.append((a, h * side, across) if upright else (a, across * side, height + h))
    wide = len(points) // len(stations)
    triangles = grid(len(stations), wide)
    for first, flip in ((0, True), ((len(stations) - 1) * wide, False)):
        for i in range(1, wide - 1):
            t = (first, first + i, first + i + 1)
            triangles.append(t[::-1] if flip else t)
    add(name, points, triangles, crease=40, solid=True)


# ------------------------------------------------------------------- airframe

#: x, half width, bottom, top, middle, squareness
TRUNK = [
    (1.05, 0.63, -1.10, -0.24, -0.68, 2.5), (1.35, 0.68, -1.15, -0.12, -0.64, 2.6),
    (2.0, 0.725, -1.18, 0.30, -0.50, 2.8), (2.6, 0.745, -1.18, 0.62, -0.35, 2.9),
    (3.5, 0.75, -1.18, 0.80, -0.20, 3.0), (5.0, 0.75, -1.18, 0.93, -0.10, 3.2),
    (7.0, 0.75, -1.15, 0.97, -0.10, 3.2), (8.5, 0.74, -1.07, 0.96, -0.05, 3.0),
    (10.0, 0.69, -0.90, 0.91, 0.0, 2.7), (11.5, 0.60, -0.70, 0.79, 0.03, 2.4),
    (12.8, 0.51, -0.53, 0.60, 0.02, 2.1), (13.6, 0.45, -0.44, 0.46, 0.01, 2.0),
]
NOSE = [
    (0.0, 0.005, 0.045, 0.055, 0.05, 2.0), (0.03, 0.095, -0.045, 0.145, 0.05, 2.0),
    (0.12, 0.185, -0.135, 0.235, 0.05, 2.0), (0.45, 0.335, -0.27, 0.40, 0.05, 2.0),
    (1.0, 0.465, -0.38, 0.55, 0.06, 2.0), (1.6, 0.55, -0.435, 0.69, 0.08, 2.1),
    (2.2, 0.61, -0.45, 0.80, 0.10, 2.2), (2.9, 0.66, -0.45, 0.86, 0.10, 2.4),
    (4.2, 0.68, -0.45, 0.88, 0.10, 2.6),
]
SPINE = [
    (4.02, 0.45, 0.30, 1.47, 0.62, 2.1), (4.5, 0.44, 0.30, 1.41, 0.62, 2.1),
    (5.2, 0.39, 0.30, 1.27, 0.62, 2.1), (6.0, 0.30, 0.30, 1.09, 0.62, 2.0),
    (6.9, 0.18, 0.30, 0.94, 0.62, 2.0),
]
CANOPY = [
    (2.12, 0.30, 0.55, 0.82, 0.66, 2.0), (2.45, 0.41, 0.55, 1.10, 0.68, 2.0),
    (2.85, 0.465, 0.55, 1.36, 0.70, 2.0), (3.25, 0.485, 0.55, 1.50, 0.72, 2.0),
    (3.65, 0.48, 0.55, 1.53, 0.72, 2.0), (4.04, 0.455, 0.55, 1.475, 0.70, 2.0),
]


def wing_at(across, notch=0.0):
    """Leading and trailing edge and height of the wing `across` from the center."""
    share = across / SPAN
    return (across, 4.10 + 5.20 * share - notch, 8.85 + 1.72 * share, 0.90 - 0.46 * share)


def airframe():
    body("trunk", TRUNK)
    body("nose", NOSE, step=0.07, blunt=True)
    body("spine", SPINE)
    # The intake: a rounded lip and a duct that turns dark.
    lip = [(1.05, 1.0), (0.985, 0.985), (0.965, 0.955), (0.985, 0.925), (1.1, 0.905), (2.6, 0.80)]
    base = np.array(ring(0, *TRUNK[0][1:], count=48))
    middle = np.array([0, 0, -0.67])
    rows = [(base - middle) * k + middle + [x, 0, 0] for x, k in lip]
    add("lip", np.concatenate(rows[:4]), grid(4, 48), texture=None, color=(0.62, 0.10, 0.08))
    add("duct", np.concatenate(rows[3:]), grid(3, 48), texture=None, color=(0.42, 0.42, 0.41))
    back = np.concatenate([rows[-1], [middle + [2.6, 0, 0]]])
    add("fan", back, [(i, (i + 1) % 48, 48) for i in range(48)], texture=None, color=(0.05, 0.05, 0.055))
    lathe("spinner", (2.6, 0, -0.67), (-1, 0, 0), [(0.18, 0.01), (0.11, 0.11), (0, 0.17)], color=(0.16, 0.16, 0.17))

    glass = dict(texture=None, crease=60, material=GLASS)
    arc = dict(count=25, start=0.0, end=math.pi)

    def dome(name, first, last, grow=0.0, **more):
        xs = np.linspace(first, last, max(2, round((last - first) / 0.06) + 1))
        points = []
        for x in xs:
            _, w, low, high, mid, power = curve(CANOPY, x)
            points += ring(x, w + grow, low, high + grow, mid, power, **arc)
        add(name, points, [t[::-1] for t in grid(len(xs), 25, closed=False)], **more)

    dome("windshield", 2.12, 2.74, **glass)
    dome("canopy", 2.80, 3.98, **glass)
    dome("frame-a", 2.72, 2.82, 0.012, color=(0.50, 0.52, 0.53))
    dome("frame-b", 3.94, 4.06, 0.012, color=(0.50, 0.52, 0.53))
    for side in (-1, 1):
        rail = [(x, *curve(CANOPY, x)[[1, 4]]) for x in np.linspace(2.12, 4.04, 20)]
        points = [(x, side * (w + d), z + h) for x, w, z in rail for d, h in ((0.02, -0.12), (0.012, 0.05), (-0.03, 0.05))]
        t = grid(len(rail), 3, closed=False)
        add(f"sill{side}", points, t if side < 0 else [q[::-1] for q in t], texture=None, color=(0.50, 0.52, 0.53))
        # The flat windscreen's posts.
        tube(f"post{side}", (2.16, side * 0.17, 0.80), (2.73, side * 0.26, 1.18), 0.017, color=(0.50, 0.52, 0.53))
    plate("glareshield", [(2.5, -0.3, 0.92), (2.5, 0.3, 0.92), (2.85, 0.3, 1.0), (2.85, -0.3, 1.0)], 0.12, texture=None, color=(0.04, 0.04, 0.045))
    plate("headup", [(2.62, -0.09, 1.0), (2.62, 0.09, 1.0), (2.75, 0.09, 1.25), (2.75, -0.09, 1.25)], 0.01, texture=None, material=GLASS)
    plate("seat", [(3.56, -0.2, 0.7), (3.56, 0.2, 0.7), (3.74, 0.17, 1.40), (3.74, -0.17, 1.40)], 0.10, texture=None, color=(0.10, 0.11, 0.10))

    # Jet pipe, hot inside.
    lathe("pipe", (13.6, 0, 0.01), (1, 0, 0), [(-0.05, 0.455), (0.10, 0.44), (0.32, 0.405), (0.34, 0.39), (0.32, 0.375)], color=(0.23, 0.22, 0.22))
    lathe("burner", (13.6, 0, 0.01), (1, 0, 0), [(0.32, 0.375), (0, 0.37), (-0.6, 0.36), (-1.3, 0.34), (-1.3, 0.01)], inside=True, color=(0.09, 0.08, 0.08))

    for side in (-1, 1):
        wings(side)
    # Fin with its rudder let in low down, and the flat tip.
    fin = lambda z: (z, 9.55 + (z - 0.8) * 1.12, 13.12 + (z - 0.8) * 0.12, 0)
    slab("fin", [fin(z) for z in (0.70, 0.95)], 0, 1, 0.95, upright=True)
    slab("fin", [fin(z) for z in (0.95, 1.5, 2.05)], 0, 0.72, 0.95, upright=True)
    slab("rudder", [fin(z) for z in (0.96, 1.5, 2.04)], 0.735, 1, 0.95, upright=True)
    slab("fin", [fin(z) for z in (2.05, 2.4, 2.62)], 0, 1, 0.95, upright=True)
    body("fin-tip", [(11.55, 0.01, 2.60, 2.62, 2.61, 2), (11.9, 0.06, 2.56, 2.70, 2.63, 2), (12.9, 0.07, 2.56, 2.72, 2.64, 2), (13.45, 0.02, 2.62, 2.67, 2.645, 2)], count=16)


def wings(side):
    label = "r" if side > 0 else "l"
    root, fold, tip = 0.0, 3.55, SPAN
    # The outer panel's leading edge stands forward: the saw tooth.
    def rows(a, b, notch=0.0, count=4):
        return [wing_at(y, notch) for y in np.linspace(a, b, count)]

    droop, hinge = 0.13, 0.74
    for name, a, b, notch, flap in (("in", root, fold, 0.0, True), ("out", fold, tip, 0.22, False)):
        edge = 5.35 if not flap else b
        inner = 0.80 if flap else a
        slab(f"wing-{label}", rows(a, inner + 0.001, notch, 2) if flap else rows(edge, tip, notch, 2), 0, 1, side=side)
        slab(f"wing-{label}", rows(inner, edge, notch), droop, hinge - 0.012, side=side)
        slab(f"droop-{name}-{label}", rows(inner, edge, notch), 0, droop + 0.004, side=side)
        slab(f"{'flap' if flap else 'aileron'}-{label}", rows(inner + 0.01, edge - 0.02, notch), hinge, 1, side=side)
    # The tip, rounded off.
    a, lead, trail, height = wing_at(SPAN, 0.22)
    slab(f"wing-{label}", [(a, lead, trail, height), (a + 0.05, lead + 0.22, trail - 0.05, height)], 0, 1, 0.6, side=side)
    # All-moving tailplane, with a little dihedral.
    tail = lambda y: (y, 11.15 + (y - 0.4) * 1.05, 13.45 + (y - 0.4) * 0.32, 0.02 + (y - 0.4) * 0.09)
    slab(f"tailplane-{label}", [tail(y) for y in np.linspace(0.42, 2.76, 6)], 0, 1, 0.85, side=side)
    # Cheek rails for the Sidewinders, wing fences of the fold, lights.
    plate(f"rail-{label}", [(4.7, side * 0.74, 0.20), (4.7, side * 0.96, 0.20), (6.5, side * 0.96, 0.20), (6.7, side * 0.74, 0.20)], 0.10)
    color = (0.75, 0.05, 0.04) if side < 0 else (0.04, 0.55, 0.15)
    lathe(f"light-{label}", (wing_at(SPAN, 0.22)[1] + 0.28, side * (SPAN + 0.04), 0.44), (0, side, 0), [(-0.05, 0.05), (0.02, 0.045), (0.05, 0.01)], color=color)


def details():
    metal, white = (0.45, 0.45, 0.46), (0.80, 0.80, 0.79)
    # Blades, scoops, the probe and the gun on the left cheek.
    blade = lambda name, x, z, long, tall: slab(name, [(z, x, x + long, 0), (z + tall, x + abs(tall) * 0.8, x + long * 0.9, 0)], 0, 1, 1.4, upright=True)
    blade("blade-a", 5.0, 1.27, 0.34, 0.26)
    blade("blade-b", 7.9, 0.95, 0.30, 0.22)
    plate("blade-c", [(3.4, 0, -1.17), (3.7, 0, -1.17), (3.72, 0, -1.40), (3.55, 0, -1.40)], 0.025)
    tube("pitot", (0.75, 0.36, 0.20), (0.35, 0.47, 0.20), 0.013, color=metal)
    tube("pitot", (0.75, -0.36, 0.20), (0.35, -0.47, 0.20), 0.013, color=metal)
    plate("gun-port", [(1.75, -0.722, -0.36), (2.6, -0.752, -0.36), (2.6, -0.752, -0.26), (1.75, -0.700, -0.26)], 0.03, texture=None, color=(0.03, 0.03, 0.03))
    tube("gun", (2.3, -0.735, -0.31), (1.72, -0.72, -0.31), 0.045, color=(0.08, 0.08, 0.085))
    for side in (-1, 1):
        body(f"scoop{side}", [(9.0, 0.07, 0.62, 0.78, 0.70, 2), (9.35, 0.07, 0.58, 0.82, 0.70, 2), (9.9, 0.01, 0.64, 0.68, 0.66, 2)], count=14)
        meshes[-1].points = meshes[-1].points + [0, side * 0.60, 0]
        meshes[-2].points = meshes[-1].points
        meshes[-3].points = meshes[-1].points
    lathe("beacon", (7.2, 0, 0.97), (0, 0, 1), [(0, 0.06), (0.06, 0.05), (0.09, 0.01)], count=14, color=(0.7, 0.06, 0.04))
    # The big brake under the belly and the hook.
    plate("brake", [(5.55, -0.42, -1.185), (5.55, 0.42, -1.185), (7.0, 0.42, -1.165), (7.0, -0.42, -1.165)], 0.03)
    plate("brake-well", [(5.6, -0.38, -1.165), (5.6, 0.38, -1.165), (6.95, 0.38, -1.145), (6.95, -0.38, -1.145)], 0.02, texture=None, color=(0.55, 0.12, 0.10))
    tube("hook", (10.0, 0, -0.90), (12.3, 0, -0.60), 0.035, color=white)
    tube("hook", (12.22, 0, -0.60), (12.42, 0, -0.68), 0.055, color=metal)


def wheel(name, center, radius, wide):
    out = (0, 1, 0)
    w, r = wide / 2, radius
    tread = [(-w * 0.75, r * 0.62), (-w, r * 0.80), (-w * 0.8, r * 0.95), (-w * 0.4, r), (w * 0.4, r), (w * 0.8, r * 0.95), (w, r * 0.80), (w * 0.75, r * 0.62)]
    lathe(name + "-tyre", center, out, tread, color=(0.045, 0.045, 0.05))
    hub = [(-w * 0.5, 0.01), (-w * 0.62, r * 0.2), (-w * 0.35, r * 0.28), (-w * 0.35, r * 0.5), (-w * 0.78, r * 0.62), (w * 0.78, r * 0.62), (w * 0.35, r * 0.5), (w * 0.35, r * 0.28), (w * 0.62, r * 0.2), (w * 0.5, 0.01)]
    lathe(name + "-hub", center, out, hub, color=(0.78, 0.78, 0.77))


def undercarriage():
    white = (0.80, 0.80, 0.79)
    steel = (0.55, 0.56, 0.58)
    n = "gear-nose"
    for side in (-1, 1):
        wheel(f"{n}{side}", (2.42, side * 0.17, GROUND + 0.28), 0.28, 0.15)
    tube(n + "-leg", (2.42, 0, -1.09), (2.42, 0, -1.62), 0.075, color=white)
    tube(n + "-ram", (2.42, 0, -1.6), (2.42, 0, GROUND + 0.28), 0.048, color=steel)
    tube(n + "-axle", (2.42, -0.2, GROUND + 0.28), (2.42, 0.2, GROUND + 0.28), 0.03, color=steel)
    tube(n + "-brace", (3.2, 0, -1.12), (2.45, 0, -1.6), 0.035, color=white)
    tube(n + "-tow", (2.38, 0, -1.72), (2.05, 0, GROUND + 0.2), 0.03, color=white)
    lathe(n + "-lamp", (2.36, 0.10, -1.45), (-1, 0, 0), [(-0.03, 0.05), (0.04, 0.07), (0.045, 0.01)], count=16, color=(0.9, 0.9, 0.85))
    for side in (-1, 1):
        d = f"door-nose{side}"
        plate(d, [(1.95, side * 0.30, -1.178), (3.25, side * 0.30, -1.187), (3.25, side * 0.01, -1.187), (1.95, side * 0.01, -1.178)][:: side], 0.02)
        m = f"gear-main{side}"
        wheel(m, (7.12, side * 1.32, GROUND + 0.36), 0.36, 0.26)
        tube(m + "-leg", (7.0, side * 0.55, -0.92), (7.10, side * 1.05, -1.72), 0.085, color=white)
        tube(m + "-ram", (7.09, side * 1.02, -1.66), (7.12, side * 1.14, GROUND + 0.36), 0.055, color=steel)
        tube(m + "-axle", (7.12, side * 1.10, GROUND + 0.36), (7.12, side * 1.42, GROUND + 0.36), 0.04, color=steel)
        tube(m + "-brace", (6.15, side * 0.52, -1.0), (7.06, side * 0.98, -1.6), 0.04, color=white)
        tube(m + "-strut", (7.35, side * 0.25, -1.02), (7.10, side * 0.98, -1.58), 0.035, color=white)
        d = f"door-main{side}"
        plate(d, [(6.35, side * 0.70, -0.98), (7.65, side * 0.70, -0.96), (7.65, side * 0.44, -1.150), (6.35, side * 0.44, -1.165)][:: side], 0.02)


# ---------------------------------------------------------------------- paint

GREY, WHITE, INK = (166, 171, 172), (222, 223, 219), (38, 40, 44)
RED, BLUE = (178, 34, 30), (24, 44, 92)


def font(size):
    for name in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def stamp(picture, text, x, y, size, color=INK, turn=0):
    """Lettering centered on a texel."""
    f = font(size)
    box = f.getbbox(text)
    mask = Image.new("L", (box[2] - box[0] + 8, box[3] - box[1] + 8))
    ImageDraw.Draw(mask).text((4 - box[0], 4 - box[1]), text, fill=255, font=f)
    if turn:
        mask = mask.rotate(turn, expand=True)
    picture.paste(color, (int(x - mask.width / 2), int(y - mask.height / 2)), mask)


def star(picture, x, y, r):
    """The national insignia."""
    d = ImageDraw.Draw(picture)
    d.rectangle((x - 2.05 * r, y - 0.56 * r, x + 2.05 * r, y + 0.56 * r), fill=BLUE)
    d.rectangle((x - 1.92 * r, y - 0.44 * r, x + 1.92 * r, y + 0.44 * r), fill=(230, 230, 228))
    d.rectangle((x - 1.92 * r, y - 0.15 * r, x + 1.92 * r, y + 0.15 * r), fill=RED)
    d.ellipse((x - 1.1 * r, y - 1.1 * r, x + 1.1 * r, y + 1.1 * r), fill=BLUE)
    points = []
    for i in range(10):
        k = r if i % 2 == 0 else r * 0.382
        a = -math.pi / 2 + i * math.pi / 5
        points.append((x + k * math.cos(a), y + k * math.sin(a)))
    d.polygon(points, fill=(230, 230, 228))


def wear(picture, seed):
    """Faded paint and stains dragged aft."""
    rng = np.random.default_rng(seed)
    total = np.zeros((SIDE, SIDE))
    for cells, stretch, amount in ((16, 1, 0.05), (90, 6, 0.045), (300, 10, 0.03)):
        noise = Image.fromarray((rng.random((cells, max(2, cells // stretch))) * 255).astype(np.uint8))
        total += (np.asarray(noise.resize((SIDE, SIDE), Image.BICUBIC)) / 255.0 - 0.5) * 2 * amount
    return Image.fromarray(np.clip(np.asarray(picture) * (1 + total[..., None]), 0, 255).astype(np.uint8))


def paint():
    side = Image.new("RGB", (SIDE, SIDE), GREY)
    for right in (False, True):
        view = Image.new("RGB", (SIDE, SIDE // 2), GREY)
        d = ImageDraw.Draw(view)
        at = lambda x, z: ((x - FRONT) * SCALE, (3.0 - z) * SCALE)
        # White belly with a soft edge.
        belly = Image.new("L", view.size)
        ImageDraw.Draw(belly).rectangle((*at(-0.2, -0.42), *at(14.4, -4.2)), fill=255)
        view.paste(WHITE, (0, 0), belly.filter(ImageFilter.GaussianBlur(9)))
        d.polygon([at(-0.2, 3), at(0.98, 3), at(0.98, -0.5), at(-0.2, -0.5)], fill=(58, 60, 63))
        # Intake warning.
        d.polygon([at(1.0, -0.2), at(1.16, -0.2), at(1.16, -0.55), at(1.62, -0.66), at(1.16, -0.77), at(1.16, -1.3), at(1.0, -1.3)], fill=RED)
        # Tail stripes.
        fin = Image.new("L", view.size)
        f = ImageDraw.Draw(fin)
        for low, high in ((2.16, 2.32), (2.40, 2.9)):
            f.rectangle((*at(9.0, high), *at(14, low)), fill=255)
        view.paste(BLUE, (0, 0), fin)
        if right:
            view = view.transpose(Image.FLIP_LEFT_RIGHT)
        place = lambda x, z: (SIDE - at(x, z)[0], at(x, z)[1]) if right else at(x, z)
        stamp(view, "AC", *place(12.2, 1.74), 74, INK)
        stamp(view, "NAVY", *place(9.0, 0.30), 62)
        stamp(view, "VA-46", *place(10.85, 0.36), 26)
        stamp(view, "157435", *place(11.9, 0.16), 24)
        stamp(view, "300", *place(1.45, 0.14), 42)
        stamp(view, "USS JOHN F KENNEDY", *place(8.8, -0.18), 20)
        stamp(view, "RESCUE", *place(3.4, 0.34), 15, RED)
        stamp(view, "DANGER  JET INTAKE", *place(2.35, -0.66), 13, RED)
        star(view, *place(7.35, 0.02), 42)
        side.paste(view, (0, SIDE // 2 if right else 0))
    planes = []
    for up in (True, False):
        view = Image.new("RGB", (SIDE, SIDE), GREY if up else WHITE)
        d = ImageDraw.Draw(view)
        at = lambda x, y: ((x - FRONT) * SCALE, SIDE / 2 + y * SCALE)
        d.rectangle((0, 0, at(0.98, 0)[0], SIDE), fill=(58, 60, 63))
        if up:
            # Anti-glare panel, cockpit tub, walkways and the white control surfaces.
            d.polygon([at(0.9, -0.25), at(2.3, -0.36), at(2.3, 0.36), at(0.9, 0.25)], fill=(52, 54, 56))
            d.rectangle((*at(2.25, -0.40), *at(4.05, 0.40)), fill=(38, 39, 40))
            for s in (-1, 1):
                a, b = wing_at(0.8), wing_at(5.35)
                cut = lambda w, k: w[1] + (w[2] - w[1]) * k
                d.polygon([at(cut(a, 0.732), s * 0.8), at(a[2] + 0.1, s * 0.8), at(b[2] + 0.1, s * 5.35), at(cut(b, 0.732), s * 5.35)], fill=WHITE)
                d.rectangle((*at(11.0, min(s * 0.64, s * 2.9)), *at(14.4, max(s * 0.64, s * 2.9))), fill=WHITE)
                d.line([at(5.0, s * 0.95), at(8.4, s * 0.95)], fill=(120, 124, 126), width=2)
        view = wear(view, 5 + up)
        star(view, *at(8.05, -3.6 if up else 3.6), 56)
        # Read from behind above, and from ahead below.
        if up:
            stamp(view, "300", *at(8.0, 3.5), 90, turn=-90)
        else:
            stamp(view, "NAVY", *at(8.0, -3.4), 84, turn=90)
        planes.append(view)
    side = wear(side, 3)
    # Oil and exhaust under the engine bay.
    stain = Image.new("L", (SIDE, SIDE), 255)
    d = ImageDraw.Draw(stain)
    rng = np.random.default_rng(9)
    for _ in range(90):
        x, y = rng.uniform(5.5, 12), rng.normal(0, 0.28)
        a, b = (x - FRONT) * SCALE, SIDE / 2 + y * SCALE
        d.line((a, b, a + rng.uniform(40, 260), b), fill=int(rng.uniform(150, 225)), width=int(rng.integers(1, 5)))
    stain = stain.filter(ImageFilter.GaussianBlur(2.5))
    planes[1] = ImageChops.multiply(planes[1], Image.merge("RGB", [stain] * 3))
    return [side, *planes]


# ------------------------------------------------------------------- controls


def controls():
    turn = lambda channel, pivot, axis, table: Step(
        "turn", channel, np.array(pivot, float), np.array(axis, float) / np.linalg.norm(axis),
        [(x, math.radians(y)) for x, y in table],
    )
    full = lambda y: [(-1, -y), (0, 0), (1, y)]
    out = [
        (["rudder"], turn("rudder", *hinge(lambda z: (9.55 + (z - 0.8) * 1.12, 13.12 + (z - 0.8) * 0.12), 0.96, 2.04), full(24))),
        (["brake"], turn("brake", (5.55, 0, -1.18), (0, 1, 0), [(0, 0), (1, 50)])),
        (["hook"], turn("hook", (10.0, 0, -0.90), (0, 1, 0), [(0, 0), (1, 42)])),
    ]
    for side, label in ((-1, "l"), (1, "r")):
        def line(share, notch, a=0.8, b=5.3):
            ends = []
            for y in (a, b):
                _, lead, trail, height = wing_at(y, notch)
                ends.append(np.array([lead + (trail - lead) * share, side * y, height]))
            return ends[0], (ends[1] - ends[0]) * side

        # About an axis to the right, a positive turn takes a trailing edge down.
        out += [
            ([f"flap-{label}"], turn("flaps", *line(0.74, 0), [(0, 0), (1, 38)])),
            ([f"aileron-{label}"], turn("aileron", *line(0.74, 0.22), full(22))),
            ([f"droop-in-{label}"], turn("flaps", *line(0.13, 0), [(0, 0), (1, -28)])),
            ([f"droop-out-{label}"], turn("flaps", *line(0.13, 0.22), [(0, 0), (1, -28)])),
            ([f"tailplane-{label}"], turn("elevator", (12.55, 0, 0.02), (0, 1, 0), full(14))),
            ([f"tailplane-{label}"], turn("aileron", (12.55, 0, 0.02), (0, 1, 0), full(4))),
        ]
        main = [n for m in meshes for n in m.names if n.startswith(f"gear-main{side}")]
        out += [
            (main, "gear"),
            # Up and forward into the belly.
            (main, turn("gear", (7.0, side * 0.55, -0.92), (0, 1, 0), [(0, 98), (0.35, 98), (1, 0)])),
            (main, turn("gear", (7.0, side * 0.55, -0.92), (1, 0, 0), [(0, side * -30), (0.35, side * -30), (0.8, 0)])),
            ([f"door-main{side}"], turn("gear", (7, side * 0.70, -0.97), (1, 0, 0), [(0, 0), (0.35, side * 80), (1, side * 80)])),
            ([f"door-nose{side}"], turn("gear", (2.6, side * 0.30, -1.18), (1, 0, 0), [(0, 0), (0.35, side * 88), (1, side * 88)])),
        ]
    nose = [n for m in meshes for n in m.names if n.startswith("gear-nose")]
    out += [
        (nose, "gear"),
        (nose, turn("gear", (2.42, 0, -1.0), (0, 1, 0), [(0, -96), (0.35, -96), (1, 0)])),
    ]
    return out


def hinge(edges, low, high, share=0.735):
    ends = []
    for z in (low, high):
        lead, trail = edges(z)
        ends.append(np.array([lead + (trail - lead) * share, 0, z]))
    return ends[0], ends[1] - ends[0]


GROUND = -2.42


def main():
    args = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    args.add_argument("source", type=Path)
    args.add_argument("out", type=Path)
    args = args.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    airframe()
    details()
    undercarriage()
    config = {
        "stem": "a7",
        "credit": ["Jane's ATF revival, A-7E, GPL-3.0", PILOT],
        "skins": ["side", "top", "bottom"],
        "skin_files": paint(),
        "extra": [("Models/pilot.ac", ["Pilot"], (0.30, 0, -0.26), 0.15)],
        "paint": paints,
        "fit": (69, -71, 57, -25),
        "heat": {"burner": (14.0, 12.6, 0.8, 0.0, 0.01), "pipe": (14.0, 13.6, 0.4, 0.0, 0.01)},
        "panels": 1.0,
    }
    parts = assemble(config, args.source, list(MATERIALS), meshes, controls())
    write(config, parts, args.source, args.out)


if __name__ == "__main__":
    main()
