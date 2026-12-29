#!/usr/bin/env python3
"""Turn a FlightGear aircraft into a detailed exterior model.

FlightGear's aircraft are open source (GPL); see assets/aircraft/models/CREDITS.md.
The files are downloaded separately. This tool reads the AC3D mesh and the XML
that moves it, fits both over the imported aircraft's size and writes
`<stem>.hdm` with its skins (docs/spec/detailed-models.md).

    python3 tools/import_flightgear.py a4 DOWNLOAD_DIR assets/aircraft/models

Needs numpy and Pillow. What each aircraft uses is in flightgear_aircraft.py.
"""

import argparse
import fnmatch
import math
import os
import re
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

# Thousands of tiny products: threads only get in each other's way.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from PIL import Image

from flightgear_aircraft import AIRCRAFT

FEET = 3.28084
CONTROLS = [
    (r"gear/gear(\[\d+\])?/position-norm", "gear"),
    (r"surface-positions/((left|right)-)?(flaps?|slats?)-pos-norm", "flaps"),
    (r"surface-positions/(left|right)-aileron-pos-norm", "aileron"),
    (r"surface-positions/((left|right)-)?elevator-pos-norm", "elevator"),
    (r"controls/flight/elevator", "elevator"),
    (r"surface-positions/((left|right)-)?rudder-pos-norm", "rudder"),
    (r"surface-positions/speedbrake-pos-norm", "brake"),
    (r"gear/tailhook/position-norm", "hook"),
]


def channel_of(name, extra):
    name = (name or "").strip().lstrip("/")
    for pattern, channel in [*extra, *CONTROLS]:
        if re.fullmatch(pattern, name):
            return channel
    return None


# ---------------------------------------------------------------- AC3D meshes


class Surface:
    __slots__ = ("points", "uv", "smooth", "material")


class Mesh:
    """One AC3D object in the model's frame: aft, right, up in metres."""

    def __init__(self, names, texture, crease, points, surfaces):
        self.names = names
        self.texture = texture
        self.crease = crease
        self.points = points
        self.surfaces = surfaces


def read_ac(path):
    """Every mesh of an AC3D file and its materials."""
    lines = path.read_text(errors="replace").split("\n")
    if not lines[0].startswith("AC3D"):
        raise SystemExit(f"{path} is not an AC3D file")
    at = 1
    materials, meshes = [], []

    def quoted(text):
        found = re.search(r'"([^"]*)"', text)
        return found.group(1) if found else text.strip()

    def node(names, matrix):
        nonlocal at
        name, texture, crease = None, None, 61.0
        repeat, offset = np.ones(2), np.zeros(2)
        rotation, location = np.eye(3), np.zeros(3)
        points, surfaces = np.zeros((0, 3)), []
        while True:
            line = lines[at]
            at += 1
            word, _, rest = line.strip().partition(" ")
            if word == "name":
                name = quoted(rest)
            elif word == "data":
                size = int(rest)
                while size > 0:
                    size -= len(lines[at]) + 1
                    at += 1
            elif word == "texture":
                texture = quoted(rest)
            elif word == "texrep":
                repeat = np.array(rest.split()[:2], float)
            elif word == "texoff":
                offset = np.array(rest.split()[:2], float)
            elif word == "rot":
                rotation = np.array(rest.split()[:9], float).reshape(3, 3).T
            elif word == "loc":
                location = np.array(rest.split()[:3], float)
            elif word == "crease":
                crease = float(rest)
            elif word == "numvert":
                count = int(rest)
                rows = [lines[at + i].split()[:3] for i in range(count)]
                points = np.array(rows, float).reshape(-1, 3)
                at += count
            elif word == "numsurf":
                for _ in range(int(rest)):
                    flags, material = 0, 0
                    while True:
                        word, _, rest = lines[at].strip().partition(" ")
                        at += 1
                        if word == "SURF":
                            flags = int(rest, 0)
                        elif word == "mat":
                            material = int(rest)
                        elif word == "refs":
                            count = int(rest)
                            rows = np.array(
                                [lines[at + i].split()[:3] for i in range(count)], float
                            ).reshape(-1, 3)
                            at += count
                            break
                    if flags & 0xF == 0 and count >= 3:
                        s = Surface()
                        s.points = rows[:, 0].astype(int)
                        s.uv = rows[:, 1:] * repeat + offset
                        s.smooth = bool(flags & 0x10)
                        s.material = material
                        surfaces.append(s)
            elif word == "kids":
                inner = np.eye(4)
                inner[:3, :3], inner[:3, 3] = rotation, location
                matrix = matrix @ inner
                names = [*names, name] if name else names
                if surfaces:
                    p = points @ matrix[:3, :3].T + matrix[:3, 3]
                    p = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)
                    meshes.append(Mesh(names, texture, crease, p, surfaces))
                for _ in range(int(rest)):
                    while not lines[at].startswith("OBJECT"):
                        at += 1
                    at += 1
                    node(names, matrix)
                return
            elif word and word != "url" and not word.startswith(("subdiv", "hidden", "locked", "folded")):
                raise SystemExit(f"{path}:{at}: {line!r} is not understood")

    while at < len(lines):
        line = lines[at]
        at += 1
        if line.startswith("MATERIAL"):
            numbers = re.sub(r'MATERIAL\s+"[^"]*"', "", line).split()
            value = lambda key, n: [float(v) for v in numbers[numbers.index(key) + 1 :][:n]]
            materials.append((value("rgb", 3), value("trans", 1)[0]))
        elif line.startswith("OBJECT"):
            node([], np.eye(4))
    return materials, meshes


# ------------------------------------------------------------ XML animations


class Step:
    """A turn or slide by one control, in the model's frame."""

    def __init__(self, kind, channel, pivot, axis, table):
        self.kind, self.channel = kind, channel
        self.pivot, self.axis, self.table = pivot, axis, table

    def amount(self, value):
        xs, ys = zip(*self.table)
        return float(np.interp(value, xs, ys))

    def matrix(self, value):
        out = np.eye(4)
        amount = self.amount(value)
        if self.kind == "slide":
            out[:3, 3] = self.axis * amount
            return out
        x, y, z = self.axis
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        turn = np.eye(3) + math.sin(amount) * cross + (1 - math.cos(amount)) * cross @ cross
        out[:3, :3] = turn
        out[:3, 3] = self.pivot - turn @ self.pivot
        return out

    def flipped(self):
        return Step(
            self.kind, self.channel, self.pivot, self.axis, [(x, -y) for x, y in self.table]
        )


def number(node, path, default=0.0):
    text = node.findtext(path)
    return float(text.replace(",", ".")) if text and text.strip() else default


def read_animations(path, extra):
    """Object names, steps and gear conditions, in file order."""
    out, groups = [], {}
    for a in ElementTree.fromstring(path.read_text(errors="replace")).iter("animation"):
        names = [n.text.strip() for n in a.findall("object-name") if n.text]
        # A name for several objects, which later animations use.
        names += [n for group in names for n in groups.get(group, [])]
        if a.find("type") is None and a.findtext("name"):
            groups[a.findtext("name").strip()] = names
        kind = (a.findtext("type") or "").strip()
        if kind == "select":
            conditions = [p.text for c in a.findall("condition") for p in c.iter("property")]
            if any(channel_of(p, extra) == "gear" for p in conditions):
                out.append((names, "gear"))
            continue
        if kind not in ("rotate", "translate"):
            continue
        channel = channel_of(a.findtext("property"), extra)
        first = np.array([number(a, f"axis/{c}1-m") for c in "xyz"])
        second = np.array([number(a, f"axis/{c}2-m") for c in "xyz"])
        if a.find("axis/x1-m") is not None:
            pivot, axis = (first + second) / 2, second - first
        else:
            pivot = np.array([number(a, f"center/{c}-m") for c in "xyz"])
            axis = np.array([number(a, f"axis/{c}") for c in "xyz"])
        if not axis.any():
            continue
        axis = axis / np.linalg.norm(axis)
        entries = [
            (float(e.findtext("ind")), float(e.findtext("dep")))
            for e in a.iter("entry")
        ]
        unit = "-deg" if kind == "rotate" else "-m"
        if entries:
            table = sorted(entries)
        else:
            factor, offset = number(a, "factor", 1.0), number(a, "offset" + unit)
            low = number(a, "min" + unit, -math.inf)
            high = number(a, "max" + unit, math.inf)
            # Where a limit is met, the table bends.
            bends = [(v - offset) / factor for v in (low, high) if factor and math.isfinite(v)]
            xs = sorted({-1.0, 0.0, 1.0, *(x for x in bends if -1 < x < 1)})
            table = [(x, min(max(x * factor + offset, low), high)) for x in xs]
            if channel in ("gear", "flaps", "brake", "hook", "bay", None):
                table = [p for p in table if p[0] >= 0]
        if channel is None:
            xs, ys = zip(*table)
            table = [(0.0, float(np.interp(0, xs, ys)))]
            if table[0][1] == 0:
                continue
        if kind == "rotate":
            table = [(x, math.radians(y)) for x, y in table]
        table = [p for i, p in enumerate(table) if i == 0 or p[0] > table[i - 1][0]]
        out.append(
            (names, Step("turn" if kind == "rotate" else "slide", channel, pivot, axis, table))
        )
    return out


def direct(step, center, side):
    """The step with the sign the game's control needs, by where it takes `center`."""
    if step.channel not in ("aileron", "elevator", "rudder") or step.kind != "turn":
        return step
    moved = step.matrix(1.0) @ np.append(center, 1)
    travel = moved[:3] - center
    wanted = {"aileron": travel[2] * side, "elevator": travel[2], "rudder": travel[1]}
    return step if wanted[step.channel] >= 0 else step.flipped()


# ------------------------------------------------------------------ the model


def triangulate(points, ring):
    """Ear clipping, for the concave outlines AC3D allows."""
    p = points[ring]
    normal = np.zeros(3)
    for a, b in zip(p, np.roll(p, -1, 0)):
        normal += np.cross(a, b)
    if len(ring) == 3 or not normal.any():
        return [(0, i, i + 1) for i in range(1, len(ring) - 1)]
    keep = [i for i in range(3) if i != int(np.argmax(np.abs(normal)))]
    q = p[:, keep]
    turn = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(q, np.roll(q, -1, 0)))
    sign = 1 if area > 0 else -1
    left, out = list(range(len(ring))), []
    while len(left) > 3:
        for k in range(len(left)):
            a, b, c = left[k - 1], left[k], left[(k + 1) % len(left)]
            if turn(q[a], q[b], q[c]) * sign <= 1e-12:
                continue
            if any(
                turn(q[a], q[b], q[i]) * sign >= 0
                and turn(q[b], q[c], q[i]) * sign >= 0
                and turn(q[c], q[a], q[i]) * sign >= 0
                for i in left
                if i not in (a, b, c)
            ):
                continue
            out.append((a, b, c))
            del left[k]
            break
        else:
            out += [(left[0], left[i], left[i + 1]) for i in range(1, len(left) - 1)]
            return out
    return [*out, tuple(left)]


def corners(mesh):
    """Triangle corners of a mesh: positions, crease-smoothed normals, texture
    coordinates and materials, each (triangles, 3, ...)."""
    index, uv, smooth, material = [], [], [], []
    for s in mesh.surfaces:
        for t in triangulate(mesh.points, s.points):
            index.append(s.points[list(t)])
            uv.append(s.uv[list(t)])
            smooth.append(s.smooth)
            material.append(s.material)
    index = np.array(index)
    p = mesh.points[index]
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    size = np.linalg.norm(face, axis=1)
    keep = size > 1e-12
    index, p, face, size = index[keep], p[keep], face[keep], size[keep]
    uv, smooth, material = (np.array(v)[keep] for v in (uv, smooth, material))
    unit = face / size[:, None]
    # Corners at the same place smooth together, however the file split them.
    _, place = np.unique(np.round(mesh.points, 5), axis=0, return_inverse=True)
    place = place.reshape(-1)
    around = [[] for _ in range(place.max() + 1)]
    for t, corner in enumerate(place[index]):
        for v in corner:
            around[v].append(t)
    limit = math.cos(math.radians(min(mesh.crease, 180)))
    normals = np.repeat(unit[:, None], 3, 1)
    for t, corner in enumerate(place[index]):
        if smooth[t]:
            for c, v in enumerate(corner):
                near = [n for n in around[v] if unit[n] @ unit[t] >= limit and smooth[n]]
                total = face[near].sum(0)
                length = np.linalg.norm(total)
                if length > 0:
                    normals[t, c] = total / length
    return p, normals, uv, material


def visibility(points, normals, occluders, rng):
    """How open to the sky each point is, 0 to 1, from depth maps of the
    occluding triangles seen from many directions."""
    side = 384
    low, high = occluders.reshape(-1, 3).min(0), occluders.reshape(-1, 3).max(0)
    center, radius = (low + high) / 2, np.linalg.norm(high - low) / 2 * 1.02
    texel = 2 * radius / side
    area = np.linalg.norm(
        np.cross(occluders[:, 1] - occluders[:, 0], occluders[:, 2] - occluders[:, 0]), axis=1
    )
    samples = np.ceil(area / texel**2 * 4).astype(int) + 2
    owner = np.repeat(np.arange(len(occluders)), samples)
    a, b = rng.random((2, len(owner)))
    fold = a + b > 1
    a[fold], b[fold] = 1 - a[fold], 1 - b[fold]
    t = occluders[owner]
    cloud = t[:, 0] + (t[:, 1] - t[:, 0]) * a[:, None] + (t[:, 2] - t[:, 0]) * b[:, None]
    open_sky, total = np.zeros(len(points)), np.zeros(len(points))
    count = 96
    for i in range(count):
        z = 1 - (2 * i + 1) / count
        turn = i * math.pi * (3 - math.sqrt(5))
        d = np.array(
            [math.sqrt(1 - z * z) * math.cos(turn), math.sqrt(1 - z * z) * math.sin(turn), z]
        )
        u = np.cross(d, [0.3, 0.9, 0.2])
        u /= np.linalg.norm(u)
        frame = np.stack([u, np.cross(d, u)])
        cell = lambda p: np.clip(
            ((p - center) @ frame.T / texel + side / 2).astype(int), 0, side - 1
        ) @ [side, 1]
        depth = np.full(side * side, -np.inf)
        np.maximum.at(depth, cell(cloud), (cloud - center) @ d)
        facing = normals @ d
        up = facing > 0.05
        start = points[up] + normals[up] * texel * 1.5
        clear = (start - center) @ d + texel * 2 >= depth[cell(start)]
        open_sky[up] += facing[up] * clear
        total[up] += facing[up]
    return open_sky / np.maximum(total, 1e-6)


def rehinged(step, points):
    """The step turning about the front edge of `points`: some meshes were
    reshaped after their hinge lines were measured."""
    p = points.reshape(-1, 3)
    along = p @ step.axis
    low, high = along.min(), along.max()
    ends = [
        p[near][np.argmin(p[near][:, 0])]
        for near in (along < low + 0.12 * (high - low), along > high - 0.12 * (high - low))
    ]
    axis = ends[1] - ends[0]
    return Step(step.kind, step.channel, ends[0], axis / np.linalg.norm(axis), step.table)


def match(names, patterns):
    return any(fnmatch.fnmatchcase(n, p) for n in names for p in patterns)


def build(config, source):
    materials, meshes = read_ac(source / config["mesh"])
    animations = read_animations(source / config["animations"], config.get("controls", []))
    # Files that stand in the same frame, each with its own animations.
    for mesh_file, animation_file in config.get("more", []):
        more, added = read_ac(source / mesh_file)
        for mesh in added:
            for surface in mesh.surfaces:
                surface.material += len(materials)
        meshes += added
        materials += more
        if animation_file:
            animations += read_animations(
                source / animation_file, config.get("controls", [])
            )
    return assemble(config, source, materials, meshes, animations)


def split(mesh, name, planes):
    """Takes what lies on the inner side of every plane (normal, distance) out
    of a mesh, cutting through its surfaces: a control the source has in one
    piece with the wing. Returns it as a mesh of its own."""
    points = [tuple(p) for p in mesh.points]
    left, taken = [], []

    def keep(corners, like, where):
        if len(corners) < 3:
            return
        s = Surface()
        s.points = np.arange(len(points), len(points) + len(corners))
        s.uv = np.array([c[3:] for c in corners])
        s.smooth, s.material = like.smooth, like.material
        points.extend(tuple(c[:3]) for c in corners)
        where.append(s)

    for surface in mesh.surfaces:
        whole = np.c_[mesh.points[surface.points], surface.uv]
        inner = whole
        pieces = []
        for normal, distance in planes:
            side = inner[:, :3] @ np.array(normal, float) - distance
            parts = ([], [])
            for k in range(len(inner)):
                a, b, da, db = inner[k], inner[(k + 1) % len(inner)], side[k], side[(k + 1) % len(inner)]
                if da >= -1e-9:
                    parts[0].append(a)
                if da <= 1e-9:
                    parts[1].append(a)
                if da * db < -1e-18:
                    for part in parts:
                        part.append(a + (b - a) * (da / (da - db)))
            # A corner on the plane is in both; a piece of them alone is no piece.
            inner = np.array(parts[0]) if (side > 1e-6).any() else np.zeros((0, 5))
            if (side < -1e-6).any():
                pieces.append(parts[1])
            if len(inner) < 3:
                break
        if len(inner) < 3:
            left.append(surface)
            continue
        for piece in pieces:
            keep(piece, surface, left)
        keep(inner, surface, taken)
    mesh.points, mesh.surfaces = np.array(points), left
    return Mesh([name], mesh.texture, mesh.crease, mesh.points, taken)


def assemble(config, source, materials, meshes, animations):
    """The meshes sorted into parts that move together."""
    # Reshapes the source into a sister aircraft, before anything is added.
    warp = config.get("warp")
    if warp:
        for mesh in meshes:
            mesh.points = warp(mesh.names, mesh.points)
    # Such as a pilot from another aircraft, moved into this one's seat.
    for name, keep, offset, *floor in config.get("extra", []):
        more, added = read_ac(source / name)
        for mesh in added:
            if match(mesh.names, keep):
                mesh.points = mesh.points + np.array(offset)
                if floor:
                    # Whatever would hang out below the cockpit is left off.
                    high = mesh.points[:, 2] >= floor[0]
                    mesh.surfaces = [s for s in mesh.surfaces if high[s.points].all()]
                for surface in mesh.surfaces:
                    surface.material += len(materials)
                meshes.append(mesh)
        materials += more
    # Such as four engines from one: file, name of the copy, object names, offset.
    # A fifth entry scales the moved copy about that offset, aft, right and up,
    # or is a function that moves its points, such as one blade of a rotor.
    for name, copy, keep, offset, *size in config.get("copies", []):
        more, added = read_ac(source / name)
        for mesh in added:
            if match(mesh.names, keep):
                mesh.names = [f"{copy}/{n}" for n in mesh.names]
                if size and callable(size[0]):
                    mesh.points = size[0](mesh.points)
                elif size:
                    middle, factors, target = map(np.array, size[0])
                    mesh.points = (mesh.points - middle) * factors + target
                mesh.points = mesh.points + np.array(offset)
                for surface in mesh.surfaces:
                    surface.material += len(materials)
                meshes.append(mesh)
        materials += more
    for name, tone, points, faces in config.get("added", []):
        surfaces = []
        for face in faces:
            s = Surface()
            s.points, s.smooth, s.material = np.array(face), True, len(materials)
            s.uv = np.zeros((len(face), 2))
            surfaces.append(s)
        meshes.append(Mesh([name], None, 40.0, np.array(points, float), surfaces))
        materials.append((tone, 0))
    tint = config.get("tint", {})
    near = lambda c: next((v for k, v in tint.items() if np.allclose(k, c, atol=0.004)), c)
    materials = [(near(c), t) for c, t in materials]
    order = config["skins"]
    parts = {}
    for patterns, name, planes in config.get("split", []):
        for mesh in [m for m in meshes if match(m.names, patterns)]:
            meshes.append(split(mesh, name, planes))
    if "choose" in config:
        meshes = [m for i, m in enumerate(meshes) if config["choose"](i, m)]
    for mesh in meshes:
        mesh.crease = next(
            (c for k, c in config.get("creases", []) if match(mesh.names, k)), mesh.crease
        )
    if "crease" in config:
        # Files without smooth shading: every edge flatter than this is round.
        for mesh in meshes:
            mesh.crease = config["crease"]
            for surface in mesh.surfaces:
                surface.smooth = True
    for mesh in meshes:
        if match(mesh.names, config.get("drop", [])) or (
            "keep" in config and not match(mesh.names, config["keep"])
        ):
            continue
        # Whatever of a larger mesh lies wholly inside a box is left out.
        for patterns, low, high in config.get("cut", []):
            if match(mesh.names, patterns):
                inside = ((mesh.points >= low) & (mesh.points <= high)).all(1)
                mesh.surfaces = [s for s in mesh.surfaces if not inside[s.points].all()]
        p, n, uv, material = corners(mesh)
        if not len(p):
            continue
        center = p.reshape(-1, 3).mean(0)
        side = 1 if center[1] > 0 else -1
        steps, shown = [], match(mesh.names, config.get("gear", []))
        for names, step in animations:
            if not set(names) & set(mesh.names):
                continue
            if step == "gear":
                shown = True
            else:
                if step.channel != "gear" and match(mesh.names, config.get("hinge", [])):
                    step = rehinged(step, p)
                if step.channel in config.get("without", []):
                    continue
                # The source's settings of a control, as this game's.
                if step.channel in config.get("curves", {}):
                    theirs, ours = config["curves"][step.channel]
                    table = sorted((float(np.interp(x, theirs, ours)), y) for x, y in step.table)
                    step = Step(step.kind, step.channel, step.pivot, step.axis, table)
                # The control's own range in the source, where it is not 0 to 1.
                if step.channel in config.get("ranges", {}):
                    low, high = config["ranges"][step.channel]
                    table = [((x - low) / (high - low), y) for x, y in step.table]
                    step = Step(step.kind, step.channel, step.pivot, step.axis, table)
                share = config.get("travel", {}).get(step.channel, 1)
                if share != 1:
                    table = [(x, y * share) for x, y in step.table]
                    step = Step(step.kind, step.channel, step.pivot, step.axis, table)
                if warp:
                    pivot = warp(mesh.names, step.pivot[None])[0]
                    step = Step(step.kind, step.channel, pivot, step.axis, step.table)
                steps.append(direct(step, center, side))
        for patterns, channel, pivot, axis, table in config.get("steps", []):
            if match(mesh.names, patterns):
                # Written for the right side; the left one is its mirror image.
                pivot = np.array(pivot) * [1, side, 1]
                axis = np.array(axis, float) * [side, 1, side]
                table = [(x, math.radians(y)) for x, y in table]
                steps.append(Step("turn", channel, pivot, axis, table))
        # Moves written for one place on the aircraft, in radians and metres.
        for patterns, kind, channel, pivot, axis, table in config.get("moves", []):
            if match(mesh.names, patterns):
                axis = np.array(axis, float)
                axis = axis / np.linalg.norm(axis)
                steps.append(Step(kind, channel, np.array(pivot, float), axis, table))
        # Outermost of all, in this order: such as a nacelle and the rotor on it.
        first = []
        for patterns, kind, channel, pivot, axis, table in config.get("outer", []):
            if match(mesh.names, patterns):
                first.append(Step(kind, channel, np.array(pivot, float), np.array(axis, float), table))
        steps = first + steps
        # Before all others: such as legs that must reach the same ground.
        for patterns, channel, rise in config.get("lift", []):
            if match(mesh.names, patterns):
                up = np.array([0.0, 0.0, 1.0])
                steps.insert(0, Step("slide", channel, np.zeros(3), up, [(0.0, 0.0), (1.0, rise)]))
        # A pose nothing drives needs no part of its own.
        while steps and steps[-1].channel is None:
            matrix = steps.pop().matrix(0.0)
            p = p @ matrix[:3, :3].T + matrix[:3, 3]
            n = n @ matrix[:3, :3].T
        texture = Path(mesh.texture).name if mesh.texture else None
        skin = order.index(texture) if texture in order else -1
        clear = np.array([m[1] > 0.02 for m in materials])[material]
        if match(mesh.names, config.get("glass", [])):
            clear[:] = True
        color = np.array([m[0] for m in materials])[material]
        coat = next((c for k, c in config.get("paint", []) if match(mesh.names, k)), None)
        if coat is not None:
            color, skin = np.tile(coat, (len(p), 1)), -1
        color = np.where(clear[:, None], config.get("glass_color", (0.45, 0.48, 0.50)), color)
        heat = config.get("heat", {})
        hot = next((v for k, v in heat.items() if match(mesh.names, [k])), None)
        if hot is not None:
            # Finer, so that the glow can fade from the middle outward.
            for _ in range(2 if len(p) < 400 else 0):
                p, n, uv = (quarters(v) for v in (p, n, uv))
                color, clear = np.tile(color, (4, 1)), np.tile(clear, 4)
                skin = np.tile(skin, 4) if np.ndim(skin) else skin
        warmth = np.zeros(p.shape[:2])
        if hot is not None:
            # Hottest deep inside, cooling toward the lip, and only on the faces
            # that look at the jet's own axis.
            aft, deep, amount, out, up = hot
            warmth = np.clip((aft - p[..., 0]) / max(aft - deep, 1e-6), 0, 1) * amount
            # Some meshes hold both engines.
            sides = np.where(p[..., 1].mean(1, keepdims=True) > 0, 1, -1)
            inward = np.stack([p[..., 1] - sides * out, p[..., 2] - up], -1)
            facing = -(n[..., 1:] * inward).sum(-1)
            back = np.abs(n[..., 0]) > 0.8
            wide = np.linalg.norm(inward, axis=-1)
            warmth = warmth * np.where(back, np.clip(1.1 - (wide / 0.5) ** 2, 0.25, 1), 1)
            warmth = np.where((facing > 0) | back, warmth, 0)
        smear = next((r for k, r in config.get("smears", []) if match(mesh.names, k)), None)
        if smear is not None:
            clear[:] = True
            color, skin = np.tile(smear[0], (len(p), 1)), -1
            warmth = smear[1](p)
        ranges = [("gear", 0.001, 1)] if shown else []
        ranges += [r for k, *r in config.get("shows", []) if match(mesh.names, k)]
        key = (tuple(id_of(s) for s in steps), tuple(map(tuple, ranges)))
        # Half a skin more marks paint that gets the game's own panel lines.
        plain = shown or skin < 0 or match(mesh.names, config.get("smooth", []))
        skin = np.where(clear | plain, skin, skin + 0.5)
        parts.setdefault(key, (steps, ranges, []))[2].append(
            (p, n, uv, skin, color, clear, warmth)
        )
    if not parts:
        raise SystemExit("nothing is left of the model")
    return [(s, g, [np.concatenate(c) for c in zip(*pieces)]) for s, g, pieces in parts.values()]


def quarters(corners):
    """Each triangle's corner values split into four smaller triangles'."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
    split = ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
    return np.concatenate([np.stack(t, 1) for t in split])


def id_of(step):
    return (
        step.kind,
        step.channel,
        tuple(np.round(step.pivot, 5)),
        tuple(np.round(step.axis, 5)),
        tuple(np.round(np.array(step.table), 5).ravel()),
    )


def posed(part, values):
    """A part's corners and normals with the controls at `values`."""
    steps, _, data = part
    matrix = np.eye(4)
    for s in steps:
        matrix = matrix @ s.matrix(values.get(s.channel, 0.0))
    p = data[0] @ matrix[:3, :3].T + matrix[:3, 3]
    return p, data[1] @ matrix[:3, :3].T


def unwrapped(parts, slot, side=2048):
    """Where on the aircraft each texel of a skin lies, its normal, and which
    texels are used at all: paint can then be laid on in the model's frame."""
    place, facing = np.zeros((side, side, 3)), np.zeros((side, side, 3))
    used = np.zeros((side, side), bool)
    for _, _, data in parts:
        p, n, uv, skin, _, clear, _ = data
        for t in np.flatnonzero((np.floor(skin) == slot) & ~clear):
            corner = uv[t] * [side, -side] + [0, side]
            low = np.maximum(np.floor(corner.min(0)).astype(int) - 1, 0)
            high = np.minimum(np.ceil(corner.max(0)).astype(int) + 2, side)
            if (high <= low).any():
                continue
            a, b = corner[1] - corner[0], corner[2] - corner[0]
            area = a[0] * b[1] - a[1] * b[0]
            if abs(area) < 1e-9:
                continue
            x, y = np.meshgrid(np.arange(low[0], high[0]) + 0.5, np.arange(low[1], high[1]) + 0.5)
            dx, dy = x - corner[0, 0], y - corner[0, 1]
            v = (dx * b[1] - dy * b[0]) / area
            w = (dy * a[0] - dx * a[1]) / area
            inside = (v >= -1e-6) & (w >= -1e-6) & (v + w <= 1 + 1e-6)
            weight = np.stack([1 - v - w, v, w], -1)[inside]
            window = slice(low[1], high[1]), slice(low[0], high[0])
            place[window][inside] = weight @ p[t]
            facing[window][inside] = weight @ n[t]
            used[window] |= inside
    return place, facing, used


def write(config, parts, source, out):
    rng = np.random.default_rng(1)
    down = {"gear": 1.0}
    placed = [posed(part, down) for part in parts]
    body = np.concatenate([p[0] for p, part in zip(placed, parts) if not part[1]])
    everything = np.concatenate([p[0] for p in placed])
    # The imported aircraft: nose, tail, half span and lowest wheel in its units.
    nose, tail, span, ground = config["fit"]
    low, high = body.reshape(-1, 3).min(0), body.reshape(-1, 3).max(0)
    by_length = (nose - tail) / (high[0] - low[0])
    by_span = 2 * span / (high[1] - low[1])
    scale = config.get("scale") or (by_length + by_span) / 2
    middle = (nose + tail) / 2 + scale * (low[0] + high[0]) / 2
    if "middle" in config:
        middle = config["middle"]
    lowest = everything[..., 2].min()
    if config.get("rotors_low"):
        # Rotors can reach below the wheels.
        geared = lambda part: part[1] or any(s.channel == "gear" for s in part[0])
        lowest = min(p[0][..., 2].min() for p, part in zip(placed, parts) if geared(part))
    lift = ground - scale * lowest
    print(
        f"scale {scale:.3f} a metre (length wants {by_length:.3f}, span {by_span:.3f}, "
        f"true size {3 * FEET:.3f}), moved forward {middle:.1f} and up {lift:.1f}"
    )
    turn = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
    move = np.array([0, middle, lift])
    place = lambda p: scale * p @ turn.T + move

    # Retracted wheels must not darken the belly, nor doors their own wells.
    dark = [None] * len(parts)

    def shade_parts(chosen, poses, occluders):
        if chosen:
            points, normals = (
                np.concatenate([poses[k][what].reshape(-1, 3) for k in chosen]) for what in (0, 1)
            )
            ends = np.cumsum([poses[k][0].size // 3 for k in chosen])[:-1]
            open_sky = np.split(visibility(points, normals, occluders, rng), ends)
            for k, share in zip(chosen, open_sky):
                dark[k] = share

    # Wheel doors are seen closed for most of a flight: shade them that way.
    door = lambda part: not part[1] and any(s.channel == "gear" for s in part[0])
    pick = lambda wanted: [k for k, part in enumerate(parts) if wanted(part)]
    shade_parts(pick(lambda part: part[1]), placed, everything)
    shade_parts(pick(lambda part: not part[1] and not door(part)), placed, body)
    closed = [posed(part, {}) for part in parts]
    shut = np.concatenate([p[0] for p, part in zip(closed, parts) if not part[1]])
    shade_parts(pick(door), closed, shut)
    vertices, indices, header = [], [], []
    count = 0
    for (steps, shown, data), open_sky in zip(parts, dark):
        p, n, uv, skin, color, clear, warmth = data
        shade = np.clip(0.30 + 0.70 * open_sky.reshape(-1, 3) ** 0.8, 0, 1)
        rgb = color[:, None] * shade[..., None] ** 0.5
        table = np.zeros((len(p) * 3, 10), np.float32)
        table[:, 0:3] = place(p.reshape(-1, 3))
        table[:, 3:6] = n.reshape(-1, 3) @ turn.T
        table[:, 6:8] = uv.reshape(-1, 2) * [1, -1] + [0, 1]
        table[:, 8] = np.repeat(skin, 3)
        paint = np.concatenate([rgb.reshape(-1, 3), warmth.reshape(-1, 1)], 1)
        paint = np.round(np.clip(paint, 0, 1) * 255).astype(np.uint8)
        table[:, 9] = np.frombuffer(paint.tobytes(), np.float32)
        raw = table.view(np.uint32)
        raw = np.where(raw == 0x80000000, 0, raw)
        unique, inverse = np.unique(raw, axis=0, return_inverse=True)
        triangles = inverse.reshape(-1, 3) + count
        count += len(unique)
        vertices.append(unique.astype("<u4").tobytes())
        at = sum(len(i) for i in indices)
        solid, glass = triangles[~clear].ravel(), triangles[clear].ravel()
        indices += [solid, glass]
        header.append(
            f"part p{len(header)} {at} {at + len(solid)} "
            f"{at + len(solid)} {at + len(solid) + len(glass)}"
        )
        header += [f"show {c} {low:g} {high:g}" for c, low, high in shown]
        for s in steps:
            channel = s.channel or "gear"
            axis = turn @ s.axis
            # A constant pose still takes a table of two.
            table = s.table if len(s.table) > 1 else [*s.table, (s.table[0][0] + 1, s.table[0][1])]
            points = " ".join(
                f"{x:g}:{y * (scale if s.kind == 'slide' else 1):.5g}" for x, y in table
            )
            words = " ".join(f"{v:.6g}" for v in axis)
            if s.kind == "turn":
                pivot = " ".join(f"{v:.6g}" for v in place(s.pivot))
                header.append(f"turn {channel} {pivot} {words} {points}")
            else:
                header.append(f"slide {channel} {words} {points}")
    order = np.concatenate(indices).astype("<u4")
    stem = config["stem"]
    side = config.get("side", 2048)
    top = ["torehd 2", *(f"credit {c}" for c in config["credit"])]
    for i, (name, where) in enumerate(zip(config["skins"], config["skin_files"])):
        image = where if isinstance(where, Image.Image) else Image.open(source / where)
        image = image.convert("RGB")
        if image.size != (side, side):
            image = image.resize((side, side), Image.LANCZOS)
        if i in config.get("adjust", {}):
            image = config["adjust"][i](image)
        if i in config.get("bake", {}):
            image = config["bake"][i](image, *unwrapped(parts, i, side))
        image.save(out / f"{stem}_{i}.jpg", quality=92, subsampling=0)
        top.append(f"skin {stem}_{i}.jpg")
    top.append(f"panels {config.get('panels', 0.0):g}")
    if "flame" in config:
        # From where the game's flame starts to this model's nozzles.
        (aft, up, *side), (start, height, *was) = config["flame"]
        outward = scale * side[0] - was[0] if side else 0
        top.append(f"flame {outward:.4g} {middle - scale * aft - start:.4g} {scale * up + lift - height:.4g}")
    top += [f"mesh {count} {len(order)}", *header, "end\n"]
    data = "\n".join(top).encode() + b"".join(vertices) + order.tobytes()
    (out / f"{stem}.hdm").write_bytes(data)
    print(f"{stem}: {len(order) // 3} triangles, {count} vertices, {len(parts)} parts")


def main():
    args = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    args.add_argument("aircraft", choices=sorted(AIRCRAFT))
    args.add_argument("source", type=Path)
    args.add_argument("out", type=Path)
    args = args.parse_args()
    sys.setrecursionlimit(10000)
    args.out.mkdir(parents=True, exist_ok=True)
    config = AIRCRAFT[args.aircraft]
    write(config, build(config, args.source), args.source, args.out)


if __name__ == "__main__":
    main()
