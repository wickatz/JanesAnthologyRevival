#!/usr/bin/env python3
"""Draw the detailed weapons, tanks, pylons and racks every aircraft shares.

All of them are drawn here from published dimensions (the same table the game
sizes stores by, crates/tore-sim/src/combat/store_sizes.rs); nothing comes from
another model. Writes `stores.hdm` and its one skin (docs/spec/detailed-models.md).

    python3 tools/make_stores.py assets/aircraft/models

A store's part is named after the shape the game draws for it. Its units are
feet: right, forward and up from the middle of its body.
"""

import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIDE, ROWS = 2048, 28
AROUND = 20
SIZES = Path(__file__).parents[1] / "crates/tore-sim/src/combat/store_sizes.rs"

# Paints, sRGB.
WHITE, PALE, GREY = (206, 208, 206), (178, 182, 184), (142, 148, 152)
STEEL, DARK, BLACK = (120, 122, 122), (62, 65, 68), (34, 35, 37)
OLIVE, GREEN, SAND = (84, 90, 62), (98, 112, 92), (170, 160, 132)
YELLOW, BROWN, RED = (206, 172, 40), (110, 70, 42), (170, 52, 40)
BLUE, NAVY = (44, 82, 160), (40, 62, 84)
BRONZE, FRENCH, TEAL = (118, 88, 52), (142, 160, 170), (62, 96, 112)
GLASS, RADOME = (28, 30, 36), (188, 184, 168)
BLUEGREY = (134, 146, 154)
FRAME = (150, 155, 158)


def linear(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class Mesh:
    def __init__(self):
        self.parts, self.rows, self.indices = [], [], []

    def part(self, name):
        self.parts.append([name, len(self.indices)])

    def face(self, points, normals, uv=None, color=None):
        """A convex polygon; without a color it shows the skin at `uv`."""
        first = len(self.rows)
        shade = (255, 255, 255) if color is None else np.sqrt(linear(color)) * 255
        paint = np.array([*np.round(shade), 0], np.uint8)
        for k, (p, n) in enumerate(zip(points, normals)):
            t = (0.5, 0.5) if uv is None else uv[k]
            self.rows.append((*p, *n, *t, -1.0 if color is not None else 0.0, paint.tobytes()))
        for k in range(1, len(points) - 1):
            self.indices += [first, first + k, first + k + 1]

    def flat(self, points, color, normal=None):
        if normal is None:
            a, b, c = (np.array(points[i], float) for i in (0, 1, 2))
            normal = np.cross(b - a, c - a)
            normal = normal / max(np.linalg.norm(normal), 1e-9)
        self.face(points, [normal] * len(points), color=color)

    def box(self, low, high, color):
        """An upright box between two corners."""
        c = [low, high]
        for axis in range(3):
            i, j = [k for k in range(3) if k != axis]
            for end in (0, 1):
                quad = []
                for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = [0, 0, 0]
                    p[axis], p[i], p[j] = c[end][axis], c[a][i], c[b][j]
                    quad.append(p)
                normal = [0, 0, 0]
                normal[axis] = 2 * end - 1
                self.flat(quad, color, normal)

    def write(self, out, credit):
        ends = [p[1] for p in self.parts[1:]] + [len(self.indices)]
        lines = ["torehd 2", f"credit {credit}", "skin stores_0.jpg", "panels 0"]
        lines.append(f"mesh {len(self.rows)} {len(self.indices)}")
        lines += [f"part {n} {a} {b} {b} {b}" for (n, a), b in zip(self.parts, ends)]
        mesh = b"".join(np.array(r[:9], "<f4").tobytes() + r[9] for r in self.rows)
        order = np.array(self.indices, "<u4").tobytes()
        text = "\n".join(lines) + "\nend\n"
        (out / "stores.hdm").write_bytes(text.encode() + mesh + order)


mesh = Mesh()
skin = Image.new("RGB", (SIDE, SIDE), GREY)
draw = ImageDraw.Draw(skin)
slots = iter(range(2 * ROWS))
random = np.random.default_rng(3)


def nose(kind, length, radius, steps=7):
    """The rows (distance aft, radius) of a nose."""
    t = np.linspace(0, 1, steps)
    if kind == "dome":
        a = t * math.pi / 2
        return [(length * (1 - math.cos(x)), radius * math.sin(x)) for x in a]
    if kind == "cone":
        return [(0, 0.0), (length, radius)]
    r = (radius**2 + length**2) / (2 * radius)
    curve = [math.sqrt(max(r**2 - (length - length * x) ** 2, 0)) + radius - r for x in t]
    if kind == "blunt":  # An ogive with a rounded seeker window in front.
        curve = [max(c, 0.42 * radius * math.sin(min(x * 4, 1) * math.pi / 2)) for x, c in zip(t, curve)]
    return [(length * x, max(c, 0.0)) for x, c in zip(t, curve)]


def tube(length, profile, base, bands=(), seams=(), marks=(), at=(0, 0), caps=BLACK, count=AROUND):
    """A round body with its own strip of the skin. Distances run aft from the nose."""
    slot = next(slots)
    left, high = slot // ROWS * (SIDE // 2), slot % ROWS * (SIDE // ROWS)
    wide, tall = SIDE // 2, SIDE // ROWS
    # A little above and below, so that smaller copies of the skin do not mix.
    draw.rectangle([left, high, left + wide - 1, high + tall - 1], fill=tuple(base))
    x = lambda f: left + 6 + f / length * (wide - 12)
    for start, end, color in bands:
        a = left if start <= 0 else x(start)
        b = left + wide - 1 if end >= length else x(end)
        draw.rectangle([a, high, b, high + tall - 1], fill=tuple(color))
    under = lambda f: skin.getpixel((int(min(x(f), left + wide - 1)), high + 1))
    for f in seams:
        tone = tuple(int(c * 0.62) for c in under(f))
        draw.line([x(f), high, x(f), high + tall], fill=tone, width=2)
        for k in range(6):
            y = high + (k + 0.5) * tall / 6
            draw.point([x(f) + 4, y], fill=tone)
    for f, turn in marks:  # Lines of small stencil lettering.
        tone = tuple(int(c * 0.45) for c in under(f))
        y = high + 5 + turn * (tall - 10)
        for k in range(3):
            for w in range(6 - k):
                a = x(f) + w * 7
                draw.line([a, y + k * 3, a + 4, y + k * 3], fill=tone)
    middle = length / 2
    rows = [(f, max(r, 0.0)) for f, r in profile]
    angle = [k * math.tau / count for k in range(count + 1)]
    slope = []
    for k in range(len(rows)):
        a, b = rows[max(k - 1, 0)], rows[min(k + 1, len(rows) - 1)]
        slope.append(math.atan2(b[1] - a[1], max(b[0] - a[0], 1e-6)))

    def corner(k, i, lean):
        f, r = rows[k]
        c, s = math.cos(angle[i]), math.sin(angle[i])
        n = (math.cos(lean) * c, math.sin(lean), math.cos(lean) * s)
        uv = ((x(f)) / SIDE, (high + 5 + (tall - 10) * i / count) / SIDE)
        return (at[0] + r * c, middle - f, at[1] + r * s), n, uv

    for k in range(len(rows) - 1):
        own = math.atan2(rows[k + 1][1] - rows[k][1], max(rows[k + 1][0] - rows[k][0], 1e-6))
        # Edges sharper than 25 degrees stay sharp.
        lean = [s if abs(s - own) < 0.44 else own for s in (slope[k], slope[k + 1])]
        for i in range(count):
            quad = [corner(k, i, lean[0]), corner(k, i + 1, lean[0])]
            quad += [corner(k + 1, i + 1, lean[1]), corner(k + 1, i, lean[1])]
            if rows[k][1] == 0:
                quad = quad[1:]
            elif rows[k + 1][1] == 0:
                quad = quad[:3]
            mesh.face(*zip(*quad))
    for (f, r), ahead in ((rows[0], 1), (rows[-1], -1)):
        if r > 0 and caps is not None:
            disc((at[0], middle - f, at[1]), r, caps, ahead, count)


def disc(center, radius, color, ahead=1, count=8):
    x, y, z = center
    points = [
        (x + radius * math.cos(a), y, z + radius * math.sin(a))
        for a in (k * math.tau / count for k in range(count))
    ]
    mesh.flat(points, color, (0, ahead, 0))


def fins(length, plan, inner, span, color, thick=0.05, angles=(45, 135, 225, 315), edge=None):
    """Flat fins: `plan` is where root and tip begin and end, aft of the nose."""
    root0, root1, tip0, tip1 = plan
    for a in angles:
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        side = np.array([-s, 0, c])
        out = lambda r, f, w: np.array([r * c, length / 2 - f, r * s]) + side * w
        inside, tip = inner * 0.85, span / 2
        h = thick / 2
        shape = [(inside, root0), (tip, tip0), (tip, tip1), (inside, root1)]
        # Thinner toward the tip, sharpened ahead and behind.
        chord = lambda k: (shape[3][1] - shape[0][1]) if k in (0, 3) else (shape[2][1] - shape[1][1])
        bevel = lambda k: min(0.22 * chord(k), 0.25)
        core = [
            (shape[0][0], shape[0][1] + bevel(0)), (shape[1][0], shape[1][1] + bevel(1)),
            (shape[2][0], shape[2][1] - bevel(2)), (shape[3][0], shape[3][1] - bevel(3)),
        ]
        taper = [1, 0.5, 0.5, 1]
        for sign in (1, -1):
            top = [out(r, f, sign * h * t) for (r, f), t in zip(core, taper)]
            rim = [out(r, f, 0) for r, f in shape]
            mesh.flat(top, color, side * sign)
            for i, j in ((0, 1), (2, 3)):
                quad = [rim[i], rim[j], top[j], top[i]]
                n = np.cross(quad[1] - quad[0], quad[3] - quad[0])
                n = n / max(np.linalg.norm(n), 1e-9)
                n = n if n @ side * sign > 0 else -n
                mesh.flat(quad, edge or color, n)
        mesh.flat([out(tip, tip0, 0), out(tip, tip0 + bevel(1), h / 2), out(tip, tip1 - bevel(2), h / 2),
                   out(tip, tip1, 0), out(tip, tip1 - bevel(2), -h / 2), out(tip, tip0 + bevel(1), -h / 2)],
                  color, (c, 0, s))


def sizes():
    text = SIZES.read_text()
    found = {}
    for m in re.finditer(r'\("(\w+)\.SH", real\(([\d.]+), ([\d.]+), ([\d.]+)\)\)', text):
        found[m[1]] = tuple(float(v) for v in m.groups()[1:])
    found["SNAKE"] = (7.4, 0.9, 1.27)
    found["AAML"] = (20.0, 1.1, 4.4)  # A fictional one, drawn to the game's proportions.
    return found


SIZE = sizes()
LEVEL = (0, 180)


def missile(name, front, base, wings, bands=(), seams=(), marks=((0.45, 0.2), (0.6, 0.7)),
            tail=None, window=GLASS, belts=True, waist=(), more=None):
    """`front` is the nose's kind, length and its window's length; `wings` rows of
    (root begin, end, tip begin, end, span or None for the full one, color)."""
    length, diameter, span = SIZE[name]
    r = diameter / 2
    mesh.part(name + ".SH")
    kind, long, glass = front
    profile = nose(kind, long, r)
    for f, k in waist:
        profile.append((f * length, k * r))
    end = tail or [(length - 0.02, 0.96), (length, 0.86)]
    profile += [(length * 0.5, r)] if not waist else []
    profile += [(f, r * k) for f, k in end]
    paint = [(0, glass, window)] if glass else []
    if belts:  # Live warhead and motor.
        paint += [(0.36 * length, 0.36 * length + 0.12, YELLOW), (0.60 * length, 0.60 * length + 0.12, BROWN)]
    tube(length, profile, base, [*bands, *paint], [long, *(s * length for s in seams)],
         [(f * length, t) for f, t in marks])
    disc((0, -length / 2 - 0.004, 0), r * 0.62, (16, 15, 15), -1, 12)
    for root0, root1, tip0, tip1, reach, color, *angles in wings:
        plan = [v * length for v in (root0, root1, tip0, tip1)]
        fins(length, plan, r, reach or span, color, min(0.06, 0.12 * diameter + 0.02),
             *([angles[0]] if angles else []))
    if more:
        more(length, r)


def bomb(name, base, front, tail_from, shapes, bands=(), seams=(), glass=None, window=GLASS,
         lugs=True, rear=0.45, more=None, part=None):
    length, diameter, span = SIZE[name]
    r = diameter / 2
    mesh.part(part or name + ".SH")
    kind, long = front
    profile = nose(kind, long, r, 9)
    profile += [(tail_from * length, r)]
    # The body narrows into the tail cone.
    for t in (0.35, 0.7, 1.0):
        f = tail_from + (1 - tail_from) * t
        profile.append((f * length, r * (1 - (1 - rear) * t**1.3)))
    paint = [(0, glass, window)] if glass else []
    tube(length, profile, base, [*bands, *paint], [s * length for s in seams], [(0.42 * length, 0.3), (0.5 * length, 0.8)])
    if lugs:
        for f in (0.36, 0.36 + 1.17 / length):
            y = length / 2 - f * length - 0.6
            mesh.box((-0.03, y - 0.06, r * 0.96), (0.03, y + 0.06, r + 0.05), STEEL)
    for root0, root1, tip0, tip1, reach, color, *angles in shapes:
        plan = [v * length for v in (root0, root1, tip0, tip1)]
        fins(length, plan, r * 0.6 if root0 > 0.55 else r, reach or span, color, 0.05,
             *([angles[0]] if angles else []))
    if more:
        more(length, r)


def box_tail(color, start=0.86, reach=None):
    """The ring or box round a bomb's fins."""
    def shape(length, r):
        half = (reach or r * 1.25) * math.sqrt(0.5)
        for a in range(4):
            c, s = math.cos(a * math.pi / 2), math.sin(a * math.pi / 2)
            at = lambda u, w, f: (c * w - s * u, length / 2 - f * length, s * w + c * u)
            quad = [at(-half, half, start), at(half, half, start), at(half, half, 1), at(-half, half, 1)]
            mesh.flat(quad, color, (c, 0, s))
    return shape


def lattice(at, span):
    """The R-77's four tail fins: frames of crossed blades, face on to the wind."""
    def shape(length, r):
        y, deep, wide = length / 2 - at * length, 0.11, 0.30
        tip = span / 2
        root = r * 0.9
        for a in (45, 135, 225, 315):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            out, side = np.array([c, 0, s]), np.array([-s, 0, c])
            blade = lambda p, q, thick: strip(out * p[0] + side * p[1], out * q[0] + side * q[1], thick)

            def strip(p, q, thick):
                along = (q - p) / np.linalg.norm(q - p)
                n = np.cross(along, [0, 1, 0]) * thick / 2
                up = np.array([0, deep, 0])
                base = np.array([0, y, 0])
                box = [base + e + k * n + j * up for e in (p, q) for k in (-1, 1) for j in (-1, 1)]
                for i in ((0, 1, 5, 4), (2, 3, 7, 6), (1, 3, 7, 5), (0, 2, 6, 4)):
                    quad = [box[k] for k in i]
                    face = np.mean(quad, 0) - np.mean(box, 0)
                    mesh.flat(quad, BRONZE, face / np.linalg.norm(face))

            start = root + 0.14
            blade((root, 0), (start, 0), 0.10)
            for edge in (-wide, wide):
                blade((start, edge), (tip, edge), 0.035)
            for end in (start, tip):
                blade((end, -wide), (end, wide), 0.035)
            cells = 3
            step = (tip - start) / cells
            for k in range(cells):
                low = start + k * step
                blade((low, -wide), (low + step, wide), 0.02)
                blade((low, wide), (low + step, -wide), 0.02)
                blade((low, 0), (low + step / 2, wide), 0.02)
                blade((low, 0), (low + step / 2, -wide), 0.02)
                blade((low + step / 2, wide), (low + step, 0), 0.02)
                blade((low + step / 2, -wide), (low + step, 0), 0.02)
    return shape


def weapons():
    W, P, G = WHITE, PALE, GREY
    # ---- Sidewinders: canards, then wings with rollerons.
    missile("SIDEM", ("blunt", 0.62, 0.2), P, [(0.115, 0.185, 0.165, 0.187, 1.25, G), (0.79, 0.985, 0.865, 0.985, None, P)],
            bands=[(2.8, 3.1, RED)], seams=(0.2, 0.23, 0.36, 0.42))
    missile("SIDEB", ("dome", 0.22, 0.2), W, [(0.10, 0.185, 0.165, 0.187, 1.25, W), (0.80, 0.985, 0.86, 0.985, None, W)],
            seams=(0.06, 0.2, 0.29, 0.42))
    missile("AM9X", ("blunt", 0.55, 0.2), P, [(0.13, 0.17, 0.15, 0.172, 1.15, G), (0.91, 0.985, 0.95, 0.99, None, G)],
            bands=[(0.85, 1.1, BLUE)], seams=(0.18, 0.36, 0.42))
    missile("STGR", ("dome", 0.12, 0.09), OLIVE, [(0.10, 0.13, 0.11, 0.13, None, DARK), (0.95, 0.99, 0.965, 0.995, None, DARK)],
            belts=False)
    # ---- Radar missiles.
    missile("AMRAM", ("ogive", 1.7, 1.55), G, [(0.40, 0.505, 0.485, 0.505, None, G), (0.875, 0.955, 0.925, 0.965, None, G)],
            window=RADOME, seams=(0.24, 0.41, 0.8))
    missile("SPAR", ("ogive", 1.75, 1.6), P, [(0.375, 0.50, 0.485, 0.505, None, P), (0.87, 0.985, 0.955, 0.985, 2.6, P)],
            window=RADOME, bands=[(3.7, 4.3, RED), (8.0, 8.35, DARK)], seams=(0.25, 0.36, 0.52))
    missile("PHENX", ("ogive", 2.1, 1.75), W, [(0.44, 0.86, 0.80, 0.865, None, W), (0.90, 0.985, 0.93, 0.985, None, W)],
            window=RADOME, bands=[(3.7, 4.2, BLUE)], seams=(0.22, 0.4, 0.62, 0.88))
    missile("MICA", ("ogive", 1.35, 0.55), FRENCH, [(0.40, 0.82, 0.45, 0.82, 1.45, TEAL), (0.865, 0.96, 0.875, 0.96, None, TEAL)],
            window=RADOME, seams=(0.3, 0.36, 0.84))
    missile("M55", ("blunt", 0.6, 0.18), P, [(0.10, 0.15, 0.12, 0.15, 1.1, DARK), (0.17, 0.225, 0.20, 0.23, 1.45, G), (0.80, 0.985, 0.93, 0.99, None, P)],
            seams=(0.24, 0.4))
    missile("M53", ("ogive", 1.9, 1.5), FRENCH, [(0.44, 0.82, 0.60, 0.82, 1.9, TEAL), (0.865, 0.95, 0.875, 0.95, None, TEAL)],
            window=RADOME, seams=(0.24, 0.42, 0.86))
    # ---- Soviet missiles.
    missile("APHID", ("blunt", 0.5, 0.15), W, bands=[(0.2, 0.45, RED)], wings= [(0.10, 0.13, 0.11, 0.13, 0.75, W), (0.16, 0.225, 0.20, 0.23, 1.2, W), (0.76, 0.96, 0.90, 0.985, None, W)],
            seams=(0.25, 0.42))
    for name in ("ARCHR", "AA11B"):
        missile(name, ("blunt", 0.75, 0.18), W, [(0.10, 0.125, 0.11, 0.128, 0.95, W), (0.17, 0.235, 0.205, 0.24, 1.6, W), (0.83, 0.94, 0.90, 0.95, None, W), (0.955, 0.995, 0.965, 0.995, 1.3, DARK)],
                seams=(0.26, 0.42, 0.8))
    missile("ALAMO", ("ogive", 2.3, 1.9), W, [(0.17, 0.20, 0.18, 0.20, 1.1, W), (0.415, 0.45, 0.365, 0.48, None, W), (0.77, 0.985, 0.88, 0.985, 2.75, W)],
            window=RADOME, seams=(0.27, 0.5, 0.52, 0.84))
    missile("AMSKI", ("ogive", 1.6, 1.35), W, [(0.40, 0.76, 0.52, 0.76, 1.25, W)],
            window=RADOME, seams=(0.2, 0.38, 0.85), more=lattice(0.935, SIZE["AMSKI"][2]))
    missile("ATOLL", ("dome", 0.22, 0.2), W, bands=[(3.2, 3.6, NAVY), (7.0, 7.25, NAVY)], wings=[(0.10, 0.185, 0.165, 0.187, 1.25, W), (0.80, 0.985, 0.86, 0.985, None, W)],
            seams=(0.06, 0.2, 0.42))
    missile("ACRID", ("ogive", 3.6, 3.0), P, [(0.21, 0.31, 0.29, 0.312, 2.3, P), (0.55, 0.88, 0.80, 0.90, None, P)],
            window=RADOME, seams=(0.33, 0.5, 0.92))
    missile("AMOS", ("ogive", 2.4, 1.9), W, [(0.40, 0.83, 0.62, 0.83, 2.0, W), (0.88, 0.97, 0.90, 0.975, None, W)],
            window=RADOME, seams=(0.26, 0.38, 0.86))
    missile("AAML", ("ogive", 4.2, 0), P, [(0.83, 0.96, 0.89, 0.985, None, P)], [(9.2, 9.8, BLUE), (10.7, 11.3, BLUE), (19.4, 20, DARK)],
            seams=(0.32, 0.6, 0.8), belts=False)
    # ---- Air to ground.
    missile("MAVRK", ("dome", 0.42, 0.36), P, [(0.37, 0.93, 0.83, 0.93, None, P), (0.94, 0.995, 0.95, 0.995, None, P)],
            bands=[(2.4, 2.65, BLUE)],
            seams=(0.12, 0.33, 0.6))
    missile("HARM", ("ogive", 1.8, 1.55), P, [(0.40, 0.58, 0.50, 0.585, None, P), (0.86, 0.985, 0.93, 0.985, 2.6, P)],
            window=RADOME, bands=[(8.6, 8.95, RED)], seams=(0.2, 0.38, 0.62))

    def scoop(length, r):  # The engine's flush intake under the body.
        y = -0.12 * length
        mesh.box((-0.28, y - 1.0, -r - 0.10), (0.28, y, -r * 0.8), W)
        mesh.flat([(-0.24, y + 0.004, -r - 0.07), (0.24, y + 0.004, -r - 0.07), (0.24, y + 0.004, -r), (-0.24, y + 0.004, -r)], BLACK, (0, 1, 0))

    missile("HARPN", ("dome", 1.0, 0.9), W, [(0.42, 0.60, 0.53, 0.60, None, W), (0.89, 0.97, 0.93, 0.975, 2.5, W)],
            window=RADOME, seams=(0.2, 0.4, 0.62, 0.82), more=scoop)
    missile("SLAM", ("dome", 0.7, 0.45), W, [(0.45, 0.61, 0.55, 0.61, None, W), (0.89, 0.97, 0.93, 0.975, 2.5, W)],
            seams=(0.14, 0.3, 0.42, 0.62, 0.82), more=scoop)
    missile("KERRY", ("ogive", 1.5, 0.35), G, [(0.10, 0.16, 0.14, 0.162, 1.6, G), (0.52, 0.95, 0.72, 0.95, None, G)],
            seams=(0.2, 0.46, 0.7))
    missile("KEDGE", ("blunt", 1.6, 0.4), GREEN, [(0.10, 0.15, 0.12, 0.155, 1.9, G), (0.50, 0.90, 0.72, 0.90, None, GREEN), (0.92, 0.985, 0.94, 0.985, 2.6, G)],
            seams=(0.2, 0.44, 0.66))
    missile("KIKBK", ("ogive", 3.2, 2.7), P, [(0.45, 0.62, 0.58, 0.62, 2.7, P), (0.86, 0.97, 0.94, 0.98, None, P)],
            window=RADOME, seams=(0.24, 0.42, 0.8))
    missile("AS12", ("ogive", 1.1, 0), SAND, [(0.62, 0.93, 0.84, 0.95, None, SAND)], seams=(0.2, 0.45, 0.6))
    missile("AS30", ("ogive", 2.0, 0.4), P, [(0.42, 0.68, 0.62, 0.68, None, P), (0.87, 0.97, 0.93, 0.97, 2.2, P)],
            seams=(0.2, 0.4, 0.72))
    missile("EXO", ("ogive", 2.2, 1.8), W, [(0.45, 0.68, 0.60, 0.68, None, W), (0.87, 0.95, 0.91, 0.955, 2.5, W)],
            window=RADOME, seams=(0.2, 0.42, 0.72))
    missile("SWATR", ("ogive", 0.7, 0), OLIVE, [(0.84, 0.97, 0.90, 0.985, None, DARK)], belts=False, seams=(0.3, 0.7))

    # ---- Bombs.
    slick = lambda c: [(0.72, 0.985, 0.86, 1.0, None, c)]
    belt = lambda n, f: [(f * SIZE[n][0], f * SIZE[n][0] + 0.18, YELLOW)]
    for name in ("MK82", "MK82A"):
        bomb(name, OLIVE, ("ogive", 2.7), 0.62, slick(OLIVE), belt(name, 0.13), (0.37, 0.7))
    snake = [(0.70, 0.985, 0.72, 0.99, None, OLIVE)]
    bomb("SNAKE", OLIVE, ("ogive", 2.7), 0.64, snake, belt("SNAKE", 0.13), (0.37, 0.7))
    bomb("SNAKE", OLIVE, ("ogive", 2.7), 0.64, [(0.70, 0.76, 0.79, 0.85, 4.0, STEEL)], belt("SNAKE", 0.13), (0.37, 0.7), part="SNAKE.SH:OPEN")
    bomb("MK84", OLIVE, ("ogive", 4.2), 0.60, slick(OLIVE), belt("MK84", 0.13), (0.4, 0.7))
    bomb("MK20", W, ("ogive", 1.9), 0.72, [(0.78, 0.98, 0.84, 0.995, None, W)], belt("MK20", 0.2), (0.25, 0.5, 0.75), rear=0.6)
    for name in ("CB87", "CB89"):
        bomb(name, OLIVE, ("ogive", 1.4), 0.78, [(0.82, 0.98, 0.87, 0.99, None, OLIVE)], belt(name, 0.16), (0.19, 0.5, 0.79), rear=0.7)

    # ---- Guided bombs: a seeker, canards, the bomb, folding wings.
    def paveway(name, body, seeker, wing, canard, swivel):
        length, diameter, span = SIZE[name]
        r = diameter / 2
        mesh.part(name + ".SH")
        s = seeker * length
        neck = 0.36 * r if swivel else 0.5 * r
        front = ([(0, 0.24 * r), (0.02 * length, 0.62 * r), (0.055 * length, 0.62 * r), (0.06 * length, 0.3 * r), (0.09 * length, 0.42 * r)]
                 if swivel else [*nose("dome", 0.35 * r, 0.5 * r, 5), (0.08 * length, 0.5 * r)])
        profile = [*front, (0.7 * s, 0.55 * r), (s, 0.60 * r), (s + 0.4 * r, 0.8 * r), (s + 1.6 * r, r),
                   (0.66 * length, r), (0.76 * length, 0.80 * r), (0.98 * length, 0.72 * r), (length, 0.6 * r)]
        tube(length, profile, body, [(0, 0.012 * length, GLASS), (0.012 * length, s, G), (s + 1.7 * r, s + 1.7 * r + 0.18, YELLOW), (0.77 * length, length, G)],
             [s, 0.45 * length, 0.76 * length], [(0.5 * length, 0.3)])
        a = 0.62 * s
        fins(length, (a, s, a + 0.4 * (s - a), s), 0.55 * r, min(canard, span), G)
        fins(length, [v * length for v in wing], 0.72 * r, span, G)

    paveway("PAVE", OLIVE, 0.24, (0.79, 0.97, 0.86, 0.985), 2.7, True)
    paveway("GB12", OLIVE, 0.27, (0.78, 0.96, 0.86, 0.985), 1.9, True)
    paveway("GB16", OLIVE, 0.26, (0.78, 0.96, 0.86, 0.985), 2.2, True)
    paveway("GB27", OLIVE, 0.23, (0.78, 0.96, 0.86, 0.985), 2.4, False)
    paveway("GB28", OLIVE, 0.17, (0.86, 0.96, 0.89, 0.97), 2.0, False)
    bomb("GB38", OLIVE, ("ogive", 2.7), 0.62, [(0.80, 0.985, 0.88, 0.995, None, G), (0.33, 0.60, 0.36, 0.58, 1.12, G)],
         [*belt("GB38", 0.13), (0.70 * 7.7, 7.7, G)], (0.33, 0.6, 0.7), rear=0.6)

    # ---- Soviet bombs, their fins in a ring.
    for name, blunt in (("F250", 0.9), ("F500", 1.1), ("F1000", 1.6), ("RBK2", 0.9), ("RBK5", 1.2)):
        cluster = name.startswith("RBK")
        length, _, span = SIZE[name]
        bomb(name, G if cluster else GREEN, ("dome" if cluster else "ogive", blunt), 0.60 if not cluster else 0.74,
             [(0.72, 0.98, 0.82, 1.0, None, G if cluster else GREEN)], [] if cluster else [(0.10 * length, 0.13 * length, STEEL)],
             (0.3, 0.6), more=box_tail(G if cluster else GREEN, 0.86, span / 2 * 0.98))


def round_pod(name, length, diameter, base, tubes, hole, front=0.0, seams=(0.2, 0.5, 0.8), aft=0.8):
    r = diameter / 2
    mesh.part(name)
    start = [(0, 0.93 * r), (0.06, r)] if not front else [(0, 0.62 * r), (front * 0.5, 0.88 * r), (front, r)]
    face = 0.93 if not front else 0.62
    tube(length, [*start, (0.72 * length, r), (length, aft * r)], base, [(0.32 * length, 0.32 * length + 0.12, YELLOW)],
         [s * length for s in seams], [(0.4 * length, 0.3), (0.6 * length, 0.8)], caps=DARK, count=24)
    for x, z in tubes:
        for y, ahead, part in ((length / 2 + 0.006, 1, face), (-length / 2 - 0.006, -1, aft * 0.97)):
            disc((x * r * part, y, z * r * part), hole * part / face, (12, 12, 13), ahead)


def circle(count, radius, turn=0.0):
    return [(radius * math.cos(math.tau * (k + turn) / count), radius * math.sin(math.tau * (k + turn) / count)) for k in range(count)]


def tanks_and_pods():
    # 300 US gallons; the game stretches it to what a tank holds.
    mesh.part("TANK")
    r, length = 1.0, 13.0
    profile = [*nose("ogive", 4.0, r, 9), (8.2, r), (9.6, 0.93 * r), (10.9, 0.74 * r), (12.1, 0.42 * r), (12.8, 0.16 * r), (13.0, 0.0)]
    tube(length, profile, PALE, [(0, 0.12, STEEL)], (4.0, 6.1, 8.2), ((4.6, 0.15), (6.6, 0.4), (4.6, 0.62)), count=24)
    for y in (0.9, -0.5):
        mesh.box((-0.05, y - 0.07, 0.97), (0.05, y + 0.07, 1.05), STEEL)
    mesh.box((-0.14, 0.1, 0.96), (0.14, 0.34, 1.02), STEEL)
    # The F-104's 170 gallon wingtip tank: slim, two level fins and one upright.
    mesh.part("TIPTANK")
    r, length = 0.775, 16.7
    profile = [*nose("ogive", 5.6, r, 10), (10.4, r), (12.2, 0.90 * r), (14.0, 0.66 * r), (15.6, 0.36 * r), (16.6, 0.12 * r), (16.7, 0.0)]
    tube(length, profile, PALE, [(0, 0.15, STEEL)], (3.2, 5.6, 8.0, 10.4, 13.6), ((6.2, 0.15), (8.6, 0.4), (6.2, 0.62)), count=24)
    fins(length, (14.0, 16.0, 14.7, 16.3), 0.35, 3.3, PALE, 0.07, (*LEVEL, 90))
    # Rocket and gun pods.
    nineteen = [(0, 0), *circle(6, 0.40), *circle(12, 0.78, 0.5)]
    round_pod("LAU61", 5.5, 1.38, OLIVE, nineteen, 0.115)
    round_pod("LAU10", 8.3, 1.25, WHITE, circle(4, 0.52, 0.5), 0.215, 0.9)
    round_pod("B8", 8.9, 1.71, BLUEGREY, [*circle(7, 0.40), *circle(13, 0.78)], 0.135)
    round_pod("B13", 11.7, 1.35, BLUEGREY, circle(5, 0.60), 0.20)
    mesh.part("SUU16")
    r, length = 0.9, 15.7
    tube(length, [(0, 0.34), (0.3, 0.40), (2.2, 0.8), (3.6, r), (12.0, r), (14.6, 0.62), (length, 0.25)], PALE,
         [(0, 0.35, DARK)], (3.6, 7.5, 12.0), ((5, 0.2), (9, 0.6)), caps=BLACK, count=24)
    for x, z in circle(6, 0.17):
        mesh.box((x - 0.04, 7.85, z - 0.04), (x + 0.04, 8.15, z + 0.04), DARK)


def pylons():
    """Unit parts the game stretches: half a unit either way right and forward,
    and from 0 at the foot up to 1. Their normals allow for the usual stretch."""
    usual = np.array([0.35, 5.0, 1.3])

    def lofted(rings, color):
        """Closed outlines from the foot up, each a list of (right, forward)."""
        for (low, z0), (high, z1) in zip(rings, rings[1:]):
            n = len(low)
            for k in range(n):
                a, b = low[k], low[(k + 1) % n]
                c, d = high[(k + 1) % n], high[k]
                quad = np.array([[*a, z0], [*b, z0], [*c, z1], [*d, z1]])
                real = quad * usual
                normal = np.cross(real[1] - real[0], real[3] - real[0])
                middle = real.mean(0) * [1, 1, 0]
                if normal @ middle < 0:
                    normal = -normal
                mesh.flat(quad, color, unstretched(normal, usual))
        for (ring, z), up in ((rings[0], -1), (rings[-1], 1)):
            mesh.flat([[*p, z] for p in ring], color, (0, 0, up))

    # A streamlined blade, its leading edge swept.
    mesh.part("PYLON")
    side = [(0.0, 0.5), (0.5, 0.36), (0.5, -0.30), (0.0, -0.5)]
    outline = lambda front, back: [
        (x, y * (front if y > 0 else back)) for x, y in [*side, (-0.5, -0.30), (-0.5, 0.36)]
    ]
    lofted([(outline(0.80, 0.94), 0.0), (outline(0.84, 0.95), 0.12), (outline(1.0, 1.0), 1.0)], FRAME)
    # The rack's beam with an ejector arm at each end and in the middle.
    mesh.part("RACK")
    beam = [(0.13, 0.42), (0.13, -0.42), (0.05, -0.5), (-0.05, -0.5), (-0.13, -0.42), (-0.13, 0.42), (-0.05, 0.5), (0.05, 0.5)]
    lofted([(beam, -0.1), (beam, 1.0)], FRAME)
    for y in (-0.27, 0.27):
        mesh.box((-0.5, y - 0.055, 0.2), (0.5, y + 0.055, 0.8), STEEL)
    # A missile's launch rail.
    mesh.part("LAUNCHER")
    rail = [(0.0, 0.5), (0.5, 0.40), (0.5, -0.46), (0.3, -0.5), (-0.3, -0.5), (-0.5, -0.46), (-0.5, 0.40)]
    lofted([(rail, 0.0), (rail, 1.0)], FRAME)


def unstretched(normal, usual):
    """A normal that comes out right once a part has its usual stretch."""
    n = np.asarray(normal, float) / np.maximum(usual, 1e-9)
    return n / max(np.linalg.norm(n), 1e-9)


def main():
    out = Path(sys.argv[1])
    weapons()
    tanks_and_pods()
    pylons()
    # Wear: faint streaks along the bodies.
    noise = random.normal(0, 1, (SIDE, SIDE // 16))
    streaks = Image.fromarray(np.clip(noise * 16 + 128, 0, 255).astype(np.uint8)).resize((SIDE, SIDE), Image.BICUBIC)
    streaks = np.asarray(streaks.filter(ImageFilter.GaussianBlur(1)), float)[..., None] / 128 - 1
    pixels = np.clip(np.asarray(skin, float) * (1 + 0.16 * streaks), 0, 255).astype(np.uint8)
    mesh.write(out, "T.O.R.E-Fighters, drawn from published dimensions")
    Image.fromarray(pixels).save(out / "stores_0.jpg", quality=92, subsampling=0)
    print(f"{len(mesh.parts)} parts, {len(mesh.indices) // 3} triangles, {len(mesh.rows)} vertices")


if __name__ == "__main__":
    main()
