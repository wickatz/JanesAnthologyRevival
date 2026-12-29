#!/usr/bin/env python3
"""Build the detailed Rafale C from an open mesh, with our own wings, wheels and paint.

The body, fin, canopy and nozzles come from andertan's "Dassault Rafale"
(CC BY 4.0) as cut into pieces by Benjamin Petit for "Atlas avions interactif".
Its pictures are not used: the paint is drawn here. The rest uses the drawing
tools of make_a7_model.py.

    python3 tools/make_rafale_model.py DOWNLOAD_DIR assets/aircraft/models

DOWNLOAD_DIR holds rafale.glb and Models/a10pilot.ac (see flightgear_aircraft.py).
Lengths are metres aft of the nose, right of the center and above the engine axis.
"""

import argparse
import json
import math
import re
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import make_a7_model as kit
from flightgear_aircraft import PILOT
from import_flightgear import Step, assemble, write

SIDE = 4096
kit.SIDE, kit.FRONT = SIDE, -0.15
kit.SCALE = SCALE = SIDE / 15.6
GROUND = -1.92
GREY, METAL = (118, 126, 133), (0.30, 0.29, 0.28)
SHELL = (0.44, 0.47, 0.50)


def read_glb(path):
    """Name and corners (triangles x 3 x aft, right, up) of every piece."""
    data = path.read_bytes()
    size = struct.unpack("<I", data[12:16])[0]
    top, body = json.loads(data[20 : 20 + size]), data[28 + size :]

    def values(index):
        a = top["accessors"][index]
        view = top["bufferViews"][a["bufferView"]]
        kind = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[a["componentType"]]
        wide = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(body, kind, a["count"] * wide, start).reshape(-1, wide)

    for node in top["nodes"]:
        if "mesh" not in node:
            continue
        for i, piece in enumerate(top["meshes"][node["mesh"]]["primitives"]):
            p = values(piece["attributes"]["POSITION"]).astype(float)
            p = np.stack([p[:, 0], -(p[:, 2] + 0.05), p[:, 1] - 1.9], 1)
            yield node["name"], i, p[values(piece["indices"]).reshape(-1, 3)]


def soup(name, corners, **more):
    """Loose triangles, joined where they meet so that they shade smoothly."""
    flat = np.round(corners.reshape(-1, 3), 4)
    points, index = np.unique(flat, axis=0, return_inverse=True)
    kit.add(name, points, [tuple(t) for t in index.reshape(-1, 3)], **more)


def outward(corners):
    """Every connected piece turned to face away from the body's middle line:
    the source draws both faces and does not mind which is the front."""
    flat = np.round(corners.reshape(-1, 3), 4)
    index = np.unique(flat, axis=0, return_inverse=True)[1].reshape(-1, 3)
    edges = {}
    for t, (a, b, c) in enumerate(index):
        for m, n in ((a, b), (b, c), (c, a)):
            edges.setdefault((min(m, n), max(m, n)), []).append((t, m < n))
    beside = [[] for _ in index]
    for both in edges.values():
        if len(both) == 2:
            (s, up), (t, down) = both
            beside[s].append((t, up == down))
            beside[t].append((s, up == down))
    turned, out = [None] * len(index), corners.copy()
    for first in range(len(index)):
        if turned[first] is not None:
            continue
        turned[first], piece = False, [first]
        for t in piece:
            for other, flip in beside[t]:
                if turned[other] is None:
                    turned[other] = turned[t] ^ flip
                    piece.append(other)
        over = [t for t in piece if turned[t]]
        out[over] = out[over][:, ::-1]
        p = out[piece]
        middle = p.reshape(-1, 3)[:, 2]
        away = p.mean(1) - [0, 0, (middle.min() + middle.max()) / 2]
        away[:, 0] = 0
        if (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * away).sum() < 0:
            out[piece] = out[piece][:, ::-1]
    return out


def wing(y):
    """Leading and trailing edge and height of the wing, `y` from the center."""
    return (y, 6.86 + (y - 1.2) * 1.022, 12.92 - (y - 1.2) * 0.045, -0.13 - (y - 1.2) * 0.012)


def airframe(source):
    glass = dict(texture=None, crease=70, material=kit.GLASS)
    body, fin = [], []
    for name, i, t in read_glb(source / "rafale.glb"):
        t = outward(t)
        if re.match("fuselage|radome|perche", name):
            body.append(t)
        elif name in ("derive", "gouverne_direction"):
            fin.append(("fin" if name == "derive" else "rudder", t))
        elif name == "verriere":
            # One seat: behind it the cover is the back's own skin.
            back = t[..., 0].mean(1) > 4.62
            soup("canopy", t[~back], **glass)
            body.append(t[back])
        elif name.startswith("int_conduit"):
            soup("duct", t, texture=None, color=(0.40, 0.41, 0.42))
        elif name == "int_poste_pilotage" and i in (0, 4, 6, 7):
            soup("tub", t, texture=None, color=(0.055, 0.06, 0.06))
        elif name.startswith("tuyeres") and i == 3:
            # Without its insides, which close off one engine and not the other.
            reach = lambda p: np.hypot(np.abs(p[..., 1]) - 0.5, p[..., 2])
            soup("nozzle", t[(reach(t).min(1) > 0.36) & (reach(t.mean(1)) > 0.385)], texture=None, color=METAL, crease=30)
    body = np.concatenate(body)
    # The source's skin ends inside our jet pipes: move that out to their casing.
    center = np.sign(body[..., 1]) * 0.5
    reach = np.hypot(body[..., 1] - center, body[..., 2])
    push = np.where((reach < 0.41) & (body[..., 0] > 12.7), 0.41 / np.maximum(reach, 1e-3), 1)
    body = np.stack([body[..., 0], center + (body[..., 1] - center) * push, body[..., 2] * push], -1)
    soup("body", body, crease=50)
    for name, t in fin:
        soup(name, t, crease=45)
    for side in (-1, 1):
        label = "r" if side > 0 else "l"
        lathe = lambda name, rows, **more: kit.lathe(f"{name}-{label}", (13.7, side * 0.5, 0), (1, 0, 0), rows, **more)
        lathe("shroud", [(-0.95, 0.40), (-0.02, 0.43), (0.25, 0.42), (0.62, 0.365), (0.63, 0.345), (0.60, 0.335)], color=METAL)
        lathe("burner", [(0.60, 0.335), (0, 0.36), (-0.9, 0.36), (-0.9, 0.01)], inside=True, color=(0.09, 0.08, 0.08))
        rows = lambda a, b, count=5: [wing(y) for y in np.linspace(a, b, count)]
        slab = lambda name, *a, **more: kit.slab(f"{name}-{label}", *a, side=side, **more)
        slab("wing", rows(0.95, 1.45, 2), 0, 1, 0.52)
        slab("slat", rows(1.45, 4.98), 0, 0.075, 0.52)
        slab("wing", rows(1.45, 4.98), 0.07, 0.865, 0.52)
        slab("elevon-in", rows(1.47, 3.18, 3), 0.872, 1, 0.52)
        slab("elevon-out", rows(3.21, 4.95, 3), 0.872, 1, 0.52)
        slab("wing", rows(4.98, 5.03, 2), 0, 1, 0.5)
        # The rail on the wingtip.
        kit.body(
            f"rail-{label}",
            [(10.35, 0.01, -0.02, 0.02, 0, 2), (10.6, 0.05, -0.06, 0.06, 0, 2.6), (12.7, 0.05, -0.06, 0.06, 0, 2.6), (12.95, 0.03, -0.03, 0.03, 0, 2.6)],
            count=14,
        )
        for mesh in {id(m.points): m for m in kit.meshes if m.names == [f"rail-{label}"]}.values():
            moved = mesh.points + [0, side * 5.08, -0.175]
            for other in kit.meshes:
                if other.names == mesh.names and other is not mesh:
                    other.points = moved
            mesh.points = moved
        slab("canard", [(0.86, 4.85, 6.30, 0.29), (1.5, 5.52, 6.60, 0.29), (2.22, 6.28, 6.86, 0.29)], 0, 1, 0.65)
        color = (0.75, 0.05, 0.04) if side < 0 else (0.04, 0.55, 0.15)
        kit.lathe(f"light-{label}", (10.62, side * 5.13, -0.175), (0, side, 0), [(-0.02, 0.045), (0.02, 0.04), (0.04, 0.01)], count=12, color=color)
        # Sill and canopy frame.
        kit.tube(f"frame-{label}", (3.02, side * 0.30, 0.55), (3.05, side * 0.02, 0.80), 0.02, color=(0.2, 0.21, 0.22))
    kit.plate("glareshield", [(2.62, -0.24, 0.42), (2.62, 0.24, 0.42), (3.0, 0.27, 0.50), (3.0, -0.27, 0.50)], 0.10, texture=None, color=(0.04, 0.04, 0.045))
    kit.plate("headup", [(2.80, -0.10, 0.52), (2.80, 0.10, 0.52), (2.95, 0.10, 0.74), (2.95, -0.10, 0.74)], 0.01, texture=None, material=kit.GLASS)


def undercarriage():
    white, steel = (0.74, 0.75, 0.75), (0.55, 0.56, 0.58)
    n, x = "gear-nose", 4.30
    for side in (-1, 1):
        kit.wheel(f"{n}{side}", (x, side * 0.15, GROUND + 0.275), 0.275, 0.16)
    kit.tube(n + "-leg", (x - 0.02, 0, -0.60), (x, 0, -1.28), 0.075, color=white)
    kit.tube(n + "-ram", (x, 0, -1.25), (x, 0, GROUND + 0.275), 0.045, color=steel)
    kit.tube(n + "-axle", (x, -0.18, GROUND + 0.275), (x, 0.18, GROUND + 0.275), 0.03, color=steel)
    kit.tube(n + "-brace", (x - 0.75, 0, -0.62), (x - 0.03, 0, -1.18), 0.035, color=white)
    kit.lathe(n + "-lamp", (x - 0.10, 0, -1.12), (-1, 0, 0), [(-0.03, 0.05), (0.04, 0.07), (0.045, 0.01)], count=16, color=(0.9, 0.9, 0.85))
    for side in (-1, 1):
        kit.plate(f"door-nose{side}", [(4.0, side * 0.20, -0.705), (5.3, side * 0.20, -0.755), (5.3, side * 0.01, -0.765), (4.0, side * 0.01, -0.715)][::side], 0.02)
        m, x = f"gear-main{side}", 9.45
        kit.wheel(m, (x, side * 1.33, GROUND + 0.39), 0.39, 0.25)
        kit.tube(m + "-leg", (x - 0.12, side * 0.72, -0.62), (x - 0.02, side * 1.06, -1.32), 0.085, color=white)
        kit.tube(m + "-ram", (x - 0.03, side * 1.04, -1.28), (x, side * 1.14, GROUND + 0.39), 0.055, color=steel)
        kit.tube(m + "-axle", (x, side * 1.10, GROUND + 0.39), (x, side * 1.44, GROUND + 0.39), 0.045, color=steel)
        kit.tube(m + "-brace", (x - 0.95, side * 0.62, -0.72), (x - 0.06, side * 0.98, -1.2), 0.04, color=white)
        kit.tube(m + "-strut", (x + 0.2, side * 0.32, -0.76), (x - 0.04, side * 0.98, -1.2), 0.035, color=white)
        kit.plate(f"door-main{side}", [(8.35, side * 0.86, -0.785), (9.75, side * 0.86, -0.765), (9.75, side * 0.40, -0.845), (8.35, side * 0.40, -0.855)][::side], 0.02)


# ---------------------------------------------------------------------- paint


def roundel(d, x, y, r):
    for share, tone in ((1.0, (168, 34, 36)), (0.68, (222, 224, 222)), (0.36, (30, 52, 104))):
        d.ellipse((x - r * share, y - r * share, x + r * share, y + r * share), fill=tone)


def lined(view, lines):
    """Panel joints: dark, thin and a little soft."""
    mask = Image.new("L", view.size, 0)
    d = ImageDraw.Draw(mask)
    for points in lines:
        d.line(points, fill=120, width=3)
    view.paste((70, 76, 81), (0, 0), mask.filter(ImageFilter.GaussianBlur(0.8)))


def paint():
    size = lambda metres: metres * SCALE
    side = Image.new("RGB", (SIDE, SIDE), GREY)
    ribs = (1.85, 2.55, 3.35, 4.75, 5.55, 6.6, 7.5, 8.35, 9.3, 10.2, 11.1, 12.0, 12.9, 13.5)
    for right in (False, True):
        view = Image.new("RGB", (SIDE, SIDE // 2), GREY)
        d = ImageDraw.Draw(view)
        at = lambda x, z: ((x + 0.15) * SCALE, (3.0 - z) * SCALE)
        d.polygon([at(-0.2, 3), at(1.85, 3), at(1.85, -3), at(-0.2, -3)], fill=(104, 111, 117))
        d.rectangle((*at(13.55, 0.62), *at(15, -1)), fill=(94, 95, 95))
        lines = [[at(x, 1.0), at(x, -0.85)] for x in ribs]
        lines += [[at(1.9, 0.02), at(5.4, 0.12)], [at(5.6, 0.35), at(13.5, 0.40)], [at(5.6, -0.42), at(13.4, -0.38)], [at(6.0, 0.62), at(13.0, 0.62)]]
        # Boxes: access panels low on the body and the fin's own joints.
        for x, z, w, h in ((2.0, -0.35, 0.4, 0.22), (3.5, -0.38, 0.6, 0.25), (7.7, -0.2, 0.45, 0.3), (9.6, 0.05, 0.5, 0.25), (11.3, -0.3, 0.55, 0.3), (6.8, 0.1, 0.5, 0.22)):
            lines.append([at(x, z), at(x + w, z), at(x + w, z + h), at(x, z + h), at(x, z)])
        lines += [[at(11.9, 1.45), at(14.9, 1.62)], [at(12.9, 2.2), at(15.0, 2.3)], [at(12.6, 1.2), at(14.0, 3.0)]]
        lined(view, lines)
        d = ImageDraw.Draw(view)
        # The intake's warning edge and the gun's blast plate.
        d.polygon([at(5.22, 0.3), at(5.30, 0.3), at(5.38, -0.8), at(5.30, -0.8)], fill=(150, 40, 38))
        if right:
            d.rectangle((*at(5.75, 0.02), *at(7.2, -0.06)), fill=(66, 68, 70))
            view = view.transpose(Image.FLIP_LEFT_RIGHT)
        d = ImageDraw.Draw(view)
        place = lambda x, z: (SIDE - at(x, z)[0], at(x, z)[1]) if right else at(x, z)
        roundel(d, *place(6.12, -0.12), size(0.24))
        flag = [place(14.02, 2.42), place(14.62, 2.42), place(14.62, 2.72), place(14.02, 2.72)]
        for k, tone in enumerate(((30, 52, 104), (222, 224, 222), (168, 34, 36))):
            a, b = 14.0 + 0.2 * k, 14.2 + 0.2 * k
            xs = sorted((place(a, 0)[0], place(b, 0)[0]))
            d.rectangle((xs[0], place(0, 1.98)[1], xs[1], place(0, 1.68)[1]), fill=tone)
        ink = (64, 69, 74)
        kit.stamp(view, "27", *place(3.75, -0.18), int(size(0.30)), ink)
        kit.stamp(view, "ARMÉE DE L'AIR", *place(10.4, 0.17), int(size(0.11)), ink)
        kit.stamp(view, "RAFALE C", *place(13.75, 1.38), int(size(0.11)), ink)
        kit.stamp(view, "DANGER", *place(5.75, 0.22), int(size(0.055)), (150, 40, 38))
        kit.stamp(view, "SIÈGE ÉJECTABLE", *place(3.45, 0.18), int(size(0.045)), (150, 40, 38))
        side.paste(kit.wear(view.resize((SIDE, SIDE)), 11 + right).resize((SIDE, SIDE // 2)), (0, SIDE // 2 if right else 0))
    planes = []
    for up in (True, False):
        view = Image.new("RGB", (SIDE, SIDE), GREY)
        d = ImageDraw.Draw(view)
        at = lambda x, y: ((x + 0.15) * SCALE, SIDE / 2 + y * SCALE)
        d.rectangle((0, 0, at(1.85, 0)[0], SIDE), fill=(104, 111, 117))
        d.rectangle((*at(13.55, -1), *at(15, 1)), fill=(94, 95, 95))
        if up:
            # Dark ahead of the windscreen and around the seat.
            d.polygon([at(1.9, -0.10), at(2.45, -0.20), at(2.45, 0.20), at(1.9, 0.10)], fill=(74, 79, 84))
        lines = [[at(x, -1.12), at(x, 1.12)] for x in ribs]
        for s in (-1, 1):
            edge = lambda y, share: at(wing(y)[1] + (wing(y)[2] - wing(y)[1]) * share, s * y)
            lines += [[edge(1.3, k), edge(4.95, k)] for k in (0.09, 0.32, 0.58, 0.855)]
            lines += [[edge(y, 0.09), edge(y, 0.855)] for y in (1.75, 2.45, 3.2, 3.95, 4.5)]
            lines += [[at(6.9, s * 1.15), at(13.4, s * 1.15)], [at(6.0, s * 0.45), at(13.4, s * 0.45)]]
            if not up:
                lines += [[at(8.35, s * 0.4), at(9.75, s * 0.4), at(9.75, s * 0.86), at(8.35, s * 0.86), at(8.35, s * 0.4)]]
        lined(view, lines)
        view = kit.wear(view, 5 + up)
        d = ImageDraw.Draw(view)
        for s in (-1, 1):
            roundel(d, *at(11.25, s * 4.05), size(0.36))
        planes.append(view)
    return [side, *planes]


# ------------------------------------------------------------------- controls


def controls():
    def turn(channel, pivot, axis, table):
        axis = np.array(axis, float) / np.linalg.norm(axis)
        return Step("turn", channel, np.array(pivot, float), axis, [(x, math.radians(y)) for x, y in table])

    full = lambda y: [(-1, -y), (0, 0), (1, y)]
    out = [(["rudder"], turn("rudder", (13.70, 0, 1.2), (1.06, 0, 1.45), full(20)))]
    for side, label in ((-1, "l"), (1, "r")):
        # About an axis to the right, a positive turn takes a trailing edge down.
        ends = [np.array([lead + (trail - lead) * 0.872, side * y, h]) for y, lead, trail, h in (wing(1.47), wing(4.95))]
        front = [np.array([lead + (trail - lead) * 0.075, side * y, h]) for y, lead, trail, h in (wing(1.47), wing(4.95))]
        for name in (f"elevon-in-{label}", f"elevon-out-{label}"):
            out += [
                ([name], turn("elevator", ends[0], (ends[1] - ends[0]) * side, full(-16))),
                ([name], turn("aileron", ends[0], (ends[1] - ends[0]) * side, full(16))),
            ]
        out += [
            ([f"slat-{label}"], turn("flaps", front[0], (front[1] - front[0]) * side, [(0, 0), (1, -18)])),
            ([f"door-main{side}"], turn("gear", (9, side * 0.86, -0.78), (1, 0, 0), [(0, 0), (0.35, side * 80), (1, side * 80)])),
            ([f"door-nose{side}"], turn("gear", (4.6, side * 0.20, -0.73), (1, 0, 0), [(0, 0), (0.35, side * 85), (1, side * 85)])),
        ]
        main = [n for m in kit.meshes for n in m.names if n.startswith(f"gear-main{side}")]
        out += [
            (main, "gear"),
            (main, turn("gear", (9.33, side * 0.72, -0.62), (0, 1, 0), [(0, 96), (0.35, 96), (1, 0)])),
            (main, turn("gear", (9.33, side * 0.72, -0.62), (1, 0, 0), [(0, side * -32), (0.35, side * -32), (0.8, 0)])),
        ]
    nose = [n for m in kit.meshes for n in m.names if n.startswith("gear-nose")]
    out += [(nose, "gear"), (nose, turn("gear", (4.28, 0, -0.45), (0, 1, 0), [(0, -96), (0.35, -96), (1, 0)]))]
    return out


def main():
    args = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    args.add_argument("source", type=Path)
    args.add_argument("out", type=Path)
    args = args.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    airframe(args.source)
    undercarriage()
    config = {
        "stem": "raf",
        "credit": [
            "andertan, Dassault Rafale, CC BY 4.0, cut into pieces by Benjamin Petit, changed here",
            "Jane's ATF revival, wings, wheels and paint, GPL-3.0",
            PILOT,
        ],
        "skins": ["side", "top", "bottom"],
        "skin_files": paint(),
        "extra": [("Models/a10pilot.ac", ["Pilot", "seat"], (0.42, 0, -0.86), -0.45)],
        "paint": kit.paints,
        "fit": (99, -51, 54, -24),
        "flame": ((14.33, 0.0, 0.5), (-51, -0.5, 4.75)),
        "scale": 9.843,
        "heat": {
            "burner-*": (14.3, 13.0, 0.9, 0.5, 0.0), "shroud-*": (14.33, 13.7, 0.4, 0.5, 0.0),
        },
        # Opposite to the elevons, and both on edge as an air brake.
        "moves": [
            (["canard-?"], "turn", "elevator", (5.95, 0, 0.29), (0, 1, 0), [(-1, -0.24), (1, 0.24)]),
            (["canard-?"], "turn", "brake", (5.95, 0, 0.29), (0, 1, 0), [(0, 0), (1, 0.8)]),
        ],
        "glass_color": (0.16, 0.17, 0.17),
        "panels": 0.4,
    }
    parts = assemble(config, args.source, list(kit.MATERIALS), kit.meshes, controls())
    write(config, parts, args.source, args.out)


if __name__ == "__main__":
    main()
