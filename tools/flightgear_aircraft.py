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
from PIL import Image, ImageDraw, ImageFilter, ImageFont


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


def lathe(name, color, start, direction, rows, sides=16):
    """A round body along `direction` from `start`; rows of (distance, radius)."""
    d = np.array(direction, float) / np.linalg.norm(direction)
    u = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    turn = [2 * math.pi * i / sides for i in range(sides)]
    points = [
        tuple(np.array(start) + d * along + radius * (u * math.cos(a) + v * math.sin(a)))
        for along, radius in rows
        for a in turn
    ]
    faces = [
        (r * sides + i, r * sides + (i + 1) % sides, (r + 1) * sides + (i + 1) % sides, (r + 1) * sides + i)
        for r in range(len(rows) - 1)
        for i in range(sides)
    ]
    return name, color, points, [f[::-1] for f in faces]


def ring(name, center, axis, inner, outer, sides=64):
    """A flat ring for the smear of turning blades."""
    d = np.array(axis, float) / np.linalg.norm(axis)
    u = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    points, steps = [], 5
    for k in range(steps):
        r = inner + (outer - inner) * k / (steps - 1)
        for i in range(sides):
            a = 2 * math.pi * i / sides
            points.append(tuple(np.array(center) + r * (u * math.cos(a) + v * math.sin(a))))
    faces = [
        (k * sides + i, k * sides + (i + 1) % sides, (k + 1) * sides + (i + 1) % sides, (k + 1) * sides + i)
        for k in range(steps - 1)
        for i in range(sides)
    ]
    return name, (0.1, 0.1, 0.1), points, faces


def smeared(centers, axis, blades, thin, thick):
    """Opacity of a ring's corners: a faint disc, darker close behind each of
    the blades, which turn forward about `axis` by the right hand."""
    d = np.array(axis, float) / np.linalg.norm(axis)
    u = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)

    def opacity(p):
        middle = p.reshape(-1, 3).mean(0)
        center = min(centers, key=lambda c: np.linalg.norm(np.array(c) - middle))
        out = p - np.array(center)
        turn = np.arctan2(out @ v, out @ u)
        # A triangle across the full turn must not see its ends as far apart.
        turn = turn[:, :1] + (turn - turn[:, :1] + math.pi) % (2 * math.pi) - math.pi
        share = 2 * math.pi / blades
        behind = np.minimum(-turn % share, 0.999 * share) / share
        return thin + (thick - thin) * np.where(behind < 0.02, 1, np.exp(-3.5 * behind))

    return opacity


def gun_moves(names, slot, pivot):
    """Turns a barrel drawn pointing straight left with the game's gun mount."""
    half = math.pi / 2
    return [
        (names, "turn", f"gun-heading-{slot}", pivot, (0, 0, 1), [(-math.pi, half), (math.pi, -3 * half)]),
        (names, "turn", f"gun-elevation-{slot}", pivot, (1, 0, 0), [(-half, half), (half, -half)]),
    ]


def spun(names, channel, pivot, axis):
    return names, "turn", channel, pivot, axis, [(0.0, 0.0), (1.0, 2 * math.pi)]


def star(draw, x, y, r, tone):
    """The low-visibility American marking, one color."""
    tip = lambda i, size: (
        x + size * math.sin(math.pi * i / 5), y - size * math.cos(math.pi * i / 5)
    )
    for side in (-1, 1):
        a, b = sorted((x + side * r * 0.98, x + side * r * 2.0))
        draw.rectangle((a, y - r * 0.33, b, y + r * 0.17), outline=tone, width=max(2, int(r * 0.13)))
    draw.ellipse((x - r, y - r, x + r, y + r), fill=tone)
    return [tip(i, r * (0.97 if i % 2 == 0 else 0.37)) for i in range(10)]


def erased(image, boxes):
    """`image` with the boxes filled in from their edges."""
    p = np.asarray(image.convert("RGB")).astype(float).copy()
    noise = np.random.default_rng(3)
    for x0, y0, x1, y1 in boxes:
        w, h = x1 - x0, y1 - y0
        s = np.linspace(0, 1, w)[None, :, None]
        t = np.linspace(0, 1, h)[:, None, None]
        edge = lambda a, axis: np.median(a, axis=axis, keepdims=True)
        left, right = edge(p[y0:y1, x0 - 4 : x0], 1), edge(p[y0:y1, x1 : x1 + 4], 1)
        top, bottom = edge(p[y0 - 4 : y0, x0:x1], 0), edge(p[y1 : y1 + 4, x0:x1], 0)
        fill = (left * (1 - s) + right * s + top * (1 - t) + bottom * t) / 2
        p[y0:y1, x0:x1] = fill + noise.normal(0, 1.2, (h, w, 1))
    return Image.fromarray(p.clip(0, 255).astype(np.uint8))


C130_MARKS = [
    (698, 38, 740, 82), (281, 205, 324, 248), (140, 382, 183, 426), (625, 380, 669, 424),
    (578, 54, 640, 73), (386, 226, 447, 244), (564, 393, 624, 411), (182, 524, 242, 542),
    (498, 622, 528, 644), (634, 622, 664, 644), (298, 68, 337, 158), (678, 236, 717, 326),
    (654, 450, 862, 494),
]


def c130_paint(image):
    """The French transport's markings removed."""
    k = image.size[0] // 1024
    image = erased(image, [tuple(v * k for v in box) for box in C130_MARKS])
    p = np.asarray(image).astype(float)
    # The rescue marks' red, but not the navigation light's.
    red = np.clip((p[..., 0] - p[..., 1]) / 40, 0, 1)
    red[int(620 * k) :] = 0
    red = np.asarray(Image.fromarray((red * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) / 255
    small = image.resize((256, 256)).filter(ImageFilter.MedianFilter(9))
    around = np.asarray(small.resize(image.size, Image.BILINEAR)).astype(float)
    return Image.fromarray((p + (around - p) * red[..., None]).clip(0, 255).astype(np.uint8))


def dark_blades(image):
    """Black propeller blades that keep their yellow tips."""
    p = np.asarray(image).astype(float)
    grey = (np.ptp(p, axis=-1) < 40)[..., None]
    return Image.fromarray(np.where(grey, p * 0.35, p).astype(np.uint8))


def b747_wing(image):
    """Without the Dutch registration under the wing."""
    k = image.size[0] // 1024
    return erased(image, [tuple(v * k for v in (325, 170, 505, 275))])


def ramp(low, high, x):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def av8_shape(names, points):
    """The GR3's shape turned into the AV-8B's: a raised cockpit, a longer tail,
    a wider wing, and outriggers in the middle of the wing instead of its tips."""
    p = points.copy()
    x, y, z = points.T
    name = names[-1]
    outrigger = name[1:] in ("GearHouse", "Strut", "Tire", "DStrut", "UStrut")
    if outrigger:
        p[:, 1] -= np.sign(y) * 0.62
        p[:, 2] += 0.17
        p[:, 0] -= 0.10
        return p
    wing = (x < -8.2) & (x > -13.0)
    if name != "Elevators":
        out = np.maximum(np.abs(y) - 1.25, 0)
        p[:, 1] += np.where(wing, np.sign(y) * out * 0.27, 0)
    if name.startswith("Pylon") and np.abs(y).mean() > 2.4:
        p[:, 1] += np.sign(y) * 0.30
        p[:, 2] -= 0.10
    # Cockpit and spine up by eleven inches.
    p[:, 2] += 0.28 * ramp(-17.3, -16.0, x) * (1 - ramp(-14.3, -11.8, x)) * ramp(-6.25, -5.75, z)
    # The laser nose becomes a short, slightly drooped one.
    ahead = np.maximum(-16.87 - x, 0)
    p[:, 0] += 0.32 * ahead
    p[:, 0] += 0.45 * ramp(-8.9, -7.4, x)
    return p


def fa2_nose(x):
    """The Sea Harrier FA2's nose: half width, bottom and top at `x`, metres
    aft. The radome is a short, full cone with rounded sides."""
    s = np.clip((-16.87 - x) / 1.42, 0, 1)
    round_ = (1 - s**2) ** 0.75
    middle = -6.275 - 0.01 * s
    aft = np.array([-16.87, -16.50, -16.00, -15.50])
    behind = [np.interp(x, aft, v) for v in ((0.445, 0.455, 0.475, 0.480), (-6.785, -6.780, -6.770, -6.750), (-5.765, -5.690, -5.600, -5.550))]
    ahead = 0.445 * round_, middle - 0.51 * round_, middle + 0.51 * round_
    return tuple(np.where(x < -16.87, a, b) for a, b in zip(ahead, behind))


def seah_shape(names, points):
    """The GR3's shape turned into the Sea Harrier FA2's: a raised cockpit, a
    full nose with a big blunt radome, and a longer tail."""
    p = points.copy()
    x, y, z = points.T
    p[:, 2] += 0.28 * ramp(-17.3, -16.0, x) * (1 - ramp(-14.3, -11.8, x)) * ramp(-6.25, -5.75, z)
    p[:, 0] += 0.35 * ramp(-8.9, -7.4, x)
    if names[-1] == "Nose":
        t = np.clip((-16.87 - x) / 1.23, 0, 1)
        # Its middle line and radii now, and the way round of each point.
        middle = -6.36 - 0.045 * t
        turn = np.arctan2(z - middle, y)
        was = np.hypot(y, z - middle)
        skin = np.interp(t, [0, 0.33, 0.6, 0.85, 1], [0.31, 0.29, 0.24, 0.19, 0.15])
        cap = np.clip(was / skin, 0, 1)
        # The glass at its tip becomes the last of the round end.
        end = t > 0.985
        cap = np.where(end, np.clip(was / max(was[end].max(), 1e-3) if end.any() else 1, 0, 1), 1)
        share = np.where(end, 0.965 + 0.035 * (1 - cap**2) ** 0.5, 0.965 * np.minimum(t / 0.985, 1))
        aft = -16.87 - 1.42 * share
        wide, low, high = fa2_nose(aft)
        p[:, 0] = aft
        p[:, 1] = np.cos(turn) * wide
        p[:, 2] = (low + high) / 2 + np.sin(turn) * (high - low) / 2
    elif names[-1] == "Fuselage":
        # The skin ahead of the cockpit fills out to meet it.
        k = 1 - ramp(-16.4, -15.6, x)
        aft = [-16.87, -16.76, -16.645, -16.52, -16.37, -15.6]
        was = [np.interp(x, aft, v) for v in (
            (0.324, 0.352, 0.375, 0.392, 0.420, 0.475), (-6.668, -6.677, -6.685, -6.693, -6.703, -6.750), (-6.054, -6.006, -5.952, -5.915, -5.910, -5.850),
        )]
        wide, low, high = fa2_nose(np.maximum(x, -16.87))
        p[:, 1] = y * (1 + k * (wide / was[0] - 1))
        p[:, 2] = p[:, 2] * (1 - k) + k * (low + (z - was[1]) / (was[2] - was[1]) * (high - low))
    return p


def seah_paint(image):
    """The RAF's green and grey pattern in the Royal Navy's one dark sea grey."""
    k = image.size[0] / 1400
    p = np.asarray(image.convert("RGB")).astype(float)
    level = p.mean(-1)
    spread = np.ptp(p, axis=-1)
    red, blue = p[..., 0], p[..., 2]
    green = (p[..., 1] - blue > 25) & (p[..., 1] >= red - 12)
    yellow = (red - blue > 60) & (p[..., 1] - blue > 60)
    plain = (spread < 22) & (level > 105) & (level < 190)
    base = np.array([105, 114, 118.0])
    shade = np.where(green, level / 65, level / 139)[..., None].clip(0.55, 1.12)
    out = np.where((green | yellow | plain)[..., None], base * np.where(yellow[..., None], 1, shade), p)
    # Markings toned down.
    hot = (red - blue > 90) & (red - p[..., 1] > 90)
    cold = (blue - red > 50) & (blue - p[..., 1] > 40)
    out = np.where(hot[..., None], (158, 112, 116), out)
    out = np.where(cold[..., None], (72, 84, 112), out)

    def over(box, only=None):
        x0, y0, x1, y1 = (int(v * k) for v in box)
        part = out[y0:y1, x0:x1]
        part[:] = base if only is None else np.where(only[y0:y1, x0:x1, None], base, part)

    # The serials, the walkway and the fin's number.
    for box in (
        (262, 66, 368, 106), (1038, 286, 1142, 326), (222, 668, 320, 734), (172, 732, 320, 798),
        (536, 668, 680, 734), (536, 732, 628, 798), (930, 572, 974, 606), (1062, 572, 1108, 606),
        # The laser's window and glass.
        (1282, 22, 1300, 64), (1264, 72, 1282, 112), (1350, 84, 1388, 114),
        # The RAF squadron's badges.
        (1218, 152, 1290, 180), (112, 372, 184, 402),
    ):
        over(box)
    near = np.asarray(Image.fromarray(red - blue > 25).convert("L").filter(ImageFilter.MaxFilter(7))) > 0
    over((360, 985, 492, 1262), near)
    # The bright markings give way to the small pale ones of the 1990s.
    marked = Image.fromarray(hot | cold).convert("L").filter(ImageFilter.MaxFilter(9))
    marked = np.asarray(marked) > 0
    places = ((124, 778), (724, 778), (146, 1229), (705, 1229), (904, 812), (1324, 812))
    for x, y in places:
        over((x - 48, y - 48, x + 48, y + 48), marked)
    over((900, 600, 1130, 668), marked)
    # The radome is dark.
    for box in ((1164, 2, 1300, 80), (1264, 48, 1400, 128)):
        x0, y0, x1, y1 = (int(v * k) for v in box)
        out[y0:y1, x0:x1] = (54, 57, 62)
    image = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for n, (x, y) in enumerate(places):
        size = 14 if n > 3 else 24
        for share, tone in ((1, (104, 128, 160)), (0.42, (176, 128, 132))):
            q = size * share
            draw.ellipse([v * k for v in (x - q, y - q, x + q, y + q)], fill=tone)
    pale = (196, 201, 203)
    for text, high, spots in (("ROYAL NAVY", 14, ((950, 655), (1089, 655))), ("713", 24, ((968, 112), (440, 335)))):
        font = ImageFont.load_default(high * k)
        for x, y in spots:
            draw.text((x * k, y * k), text, font=font, fill=pale, anchor="mm")
    return image


def av8_root(side):
    """The leading edge extension between intake and wing."""
    points = [
        (-13.4, 1.10, -5.56), (-12.7, 1.36, -5.55), (-12.1, 1.62, -5.555), (-11.7, 1.66, -5.53), (-11.7, 1.0, -5.50),
    ]
    top = [(x, side * y, z + 0.02) for x, y, z in points]
    low = [(x, side * y, z - 0.03) for x, y, z in points]
    n = len(points)
    faces = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
    faces += [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)]
    if side > 0:
        faces = [f[::-1] for f in faces]
    return f"root{side}", (0.31, 0.33, 0.35), top + low, faces


GR3_MARKS = [
    (228, 60, 314, 90), (892, 246, 980, 278), (975, 98, 1008, 132), (196, 286, 230, 320),
    (1038, 100, 1106, 160), (100, 290, 164, 346), (118, 384, 136, 404), (96, 438, 116, 458),
    (150, 572, 272, 688), (460, 572, 584, 688), (64, 624, 148, 710), (578, 624, 662, 710),
    (84, 1012, 166, 1094), (562, 1012, 646, 1094), (743, 662, 808, 730), (1102, 662, 1168, 730),
    (310, 843, 420, 1084), (774, 488, 846, 574), (900, 488, 972, 574),
]


def av8_paint(image):
    """The RAF's green and grey pattern in the Marines' two greys."""
    k = image.size[0] / 1200
    p = np.asarray(image).astype(float)
    level = p.mean(-1)
    green = (p[..., 1] - p[..., 2] > 25) & (p[..., 1] > p[..., 0])
    # The primer yellow on the fin and the rescue arrows too.
    green |= (p[..., 0] - p[..., 2] > 60) & (p[..., 1] - p[..., 2] > 60)
    paint = green | ((np.ptp(p, axis=-1) < 22) & (level > 105) & (level < 190))
    # Lighting and panel lines stay; only the paint under them changes.
    dark, light = np.array([98, 104, 110.0]), np.array([128, 134, 139.0])
    shade = np.where(green, level / 65, level / 139)[..., None].clip(0.5, 1.1)
    out = np.where(paint[..., None], np.where(green[..., None], dark, light) * shade, p)
    for box in GR3_MARKS:
        x0, y0, x1, y1 = (int(v * k) for v in box)
        part = green[y0:y1, x0:x1]
        plain = np.where(part[..., None], dark, light)
        marks = ~paint[y0:y1, x0:x1] | (np.abs(shade[y0:y1, x0:x1, 0] - 1) > 0.12)
        marks = np.asarray(Image.fromarray(marks).convert("L").filter(ImageFilter.MaxFilter(9))) > 0
        # Under a marking, whichever of the two greys is common beside it.
        most = dark if part[~marks].mean() > 0.5 else light
        out[y0:y1, x0:x1] = np.where(marks[..., None], most, out[y0:y1, x0:x1])
    # Formation lights at the wing tips, toned down.
    for x0, y0, x1, y1 in ((33, 1068, 45, 1087), (685, 1068, 697, 1087)):
        out[int(y0 * k) : int(y1 * k), int(x0 * k) : int(x1 * k)] = (90, 96, 102)
    # The sensor window in the nose.
    y0, y1, x0 = int(15 * k), int(98 * k), int(1084 * k)
    window = out[y0:y1, x0 : int(1116 * k)]
    window[window.min(-1) > 200] = (48, 50, 54)
    image = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for x, y, tone in ((775, 696, 62), (1135, 696, 62), (125, 1053, 62), (620, 667, 72)):
        points = star(draw, x * k, y * k, 13 * k, (tone, tone + 4, tone + 8))
        draw.polygon(points, fill=(128, 134, 139))
    font = ImageFont.load_default(20 * k)
    for x, y in ((271, 76), (936, 262)):
        draw.text((x * k, y * k), "MARINES", font=font, fill=(58, 62, 66), anchor="mm")
    return image


def ac130_paint(image):
    image = c130_paint(image)
    k = image.size[0] // 1024
    p = np.asarray(image).astype(float)
    # Gunship grey over the airframe's own blue-grey.
    paint = (p[..., 1] > p[..., 0] + 3) & (np.ptp(p, axis=-1) < 30)
    p = np.where(paint[..., None], p * [0.80, 0.755, 0.80], p)
    image = Image.fromarray(p.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for x, y in ((719, 60), (302, 227), (161, 404)):
        points = star(draw, x * k, y * k, 13 * k, (52, 56, 60))
        draw.polygon(points, fill=(96, 101, 106))
    return image


def noise(side, cell, seed):
    """Smooth random blotches, about 0 to 1."""
    rough = np.random.default_rng(seed).random((side // cell + 1,) * 2)
    image = Image.fromarray((rough * 255).astype(np.uint8)).resize((side, side), Image.BICUBIC)
    return np.asarray(image.filter(ImageFilter.GaussianBlur(cell / 6))) / 255


def green_c130_paint(image):
    """The transport in the wraparound greens of its day."""
    image = c130_paint(image)
    side = image.size[0]
    k = side // 1024
    p = np.asarray(image).astype(float)
    paint = (p[..., 1] > p[..., 0] + 3) & (np.ptp(p, axis=-1) < 30)
    level = p.mean(-1)
    shade = (level / np.median(level[paint])).clip(0.55, 1.15)[..., None]
    tones = np.array([[62, 74, 54], [84, 92, 62], [70, 73, 70]], float)
    first, second = noise(side, 150 * k, 11), noise(side, 170 * k, 5)
    pick = np.where(first > 0.56, 1, np.where(second > 0.60, 2, 0))
    soft = [
        np.asarray(Image.fromarray(((pick == i) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2 * k))) / 255
        for i in range(3)
    ]
    coat = sum(s[..., None] * t for s, t in zip(soft, tones)) / sum(soft)[..., None]
    image = Image.fromarray(np.where(paint[..., None], coat * shade, p).clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for x, y in ((719, 60), (302, 227), (161, 404)):
        points = star(draw, x * k, y * k, 12 * k, (30, 33, 30))
        draw.polygon(points, fill=(74, 84, 60))
    return image


def ch47_paint(image):
    """A lighter olive, and the Army's name on both sides."""
    p = np.asarray(image).astype(float)
    image = Image.fromarray((p * 1.45 + 4).clip(0, 255).astype(np.uint8))
    k = image.size[0] / 1024
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(25 * k)
    for x, y in ((480, 172), (540, 503)):
        draw.text((x * k, y * k), "UNITED STATES ARMY", font=font, fill=(14, 15, 13), anchor="mm")
    return image


# The seat and crew of the A-10, moved to where another aircraft's sit.
def crew(aft, right, up):
    return [("Models/pilot.ac", ["Pilot", "seat"], (aft, side * right, up)) for side in (-1, 1)]


SENTRY_GREY = (188, 190, 190)


def sentry_paint(image):
    """One grey overall: the source leaves control surfaces and tips white."""
    p = np.asarray(image).astype(float)
    pale = np.clip((p.min(-1) - 198) / 40, 0, 1)[..., None]
    return Image.fromarray((p + (np.array(SENTRY_GREY) - p) * pale).astype(np.uint8))


def sentry_roof(image):
    """The refuelling guide marks in dark grey: bright red reads as stray lines."""
    p = np.asarray(image).astype(float)
    red = np.clip((p[..., 0] - p[..., 1]) / 200, 0, 1)[..., None]
    return Image.fromarray((p + (np.array((120, 122, 123)) - p) * red).clip(0, 255).astype(np.uint8))


def sentry_dish(image):
    """The white band with straight edges, without the unfinished lines beside it."""
    p = np.asarray(image).copy()
    side = p.shape[1]
    p[:, : int(0.389 * side)] = (12, 12, 13)
    p[:, int(0.600 * side) :] = (12, 12, 13)
    return Image.fromarray(p)


HAWKEYE_PROPS = [(-4.08, y, 0.0406) for y in (-3.3438, 3.3438)]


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
C130_PROPS = [(-5.348, y, -1.429) for y in (-9.821, -4.926, 4.926, 9.821)]
C130_CREDIT = "Emmanuel Baranger and others, C-130 for FlightGear, GPL (version 2 text supplied)"
# What the AC-130U and the C-130 share.
C130 = {
    "mesh": "Models/c130.ac",
    "animations": "Models/c130.xml",
    # The long fillet in front of the fin, shaded as one curve.
    "smooth": ["derive"],
    "creases": [(["derive"], 70.0)],
    "skins": ["texture.png", "propeller.png"],
    "skin_files": ["Models/texture.png", "Models/Propellers/propeller.png"],
    "drop": ["HDRvitres", "cables"],
    "copies": [
        ("Models/Propellers/propeller.ac", f"prop{i}", ["pal?", "bol"], at)
        for i, at in enumerate(C130_PROPS)
    ],
    "moves": [
        spun([f"prop{i}/*", f"blur{i}", f"tips{i}"], "propeller", at, (-1, 0, 0))
        for i, at in enumerate(C130_PROPS)
    ],
    "shows": [(["prop?/pal?"], "power", 0, 0.5), (["blur?", "tips?"], "power", 0.5, 2)],
    "smears": [
        (["blur?"], ((0.10, 0.10, 0.11), smeared(C130_PROPS, (-1, 0, 0), 4, 0.10, 0.50))),
        (["tips?"], ((0.55, 0.45, 0.12), smeared(C130_PROPS, (-1, 0, 0), 4, 0.10, 0.50))),
    ],
    "added": [
        *(
            r
            for i, at in enumerate(C130_PROPS)
            for r in (ring(f"blur{i}", at, (-1, 0, 0), 0.40, 1.94), ring(f"tips{i}", at, (-1, 0, 0), 1.94, 2.06))
        ),
        # A dark cabin, or daylight shows through the windows on both sides.
        lathe("cabin", (0.03, 0.03, 0.035), (-10.6, 0, -3.0), (1, 0, 0), [(0, 0.004), (0, 1.85), (12.4, 1.85), (12.4, 0.004)], 20),
    ],
    "glass_color": (0.10, 0.11, 0.12),
}
# The game's gun pivots in this model's metres, and the barrels' lengths.
AC130_GUNS = [(-8.39, -1.93, -4.33), (-1.08, -2.24, -4.13), (2.58, -1.83, -4.23)]
STEEL = (0.13, 0.13, 0.14)


def ac130_guns():
    """The 25 mm, 40 mm and 105 mm guns and the sensor ball, left side."""
    out = []
    left = (0, -1, 0)
    shapes = [
        [(-0.5, 0.004), (-0.5, 0.14), (0.35, 0.14), (0.40, 0.085), (1.42, 0.085), (1.42, 0.10), (1.49, 0.10), (1.49, 0.004)],
        [(-0.5, 0.004), (-0.5, 0.12), (0.45, 0.12), (0.50, 0.065), (1.30, 0.045), (1.34, 0.075), (1.55, 0.095), (1.55, 0.004)],
        [(-0.5, 0.004), (-0.5, 0.19), (0.75, 0.19), (0.80, 0.105), (2.61, 0.080), (2.61, 0.004)],
    ]
    for slot, (pivot, rows) in enumerate(zip(AC130_GUNS, shapes)):
        out.append(lathe(f"gun{slot}", STEEL, pivot, left, rows))
        x, y, z = pivot
        # The mount fills the opening in the fuselage side.
        out.append(lathe(f"port{slot}", (0.04, 0.04, 0.045), (x, y + 0.5, z), left, [(0, 0.42), (0.52, 0.42), (0.60, 0.36), (0.60, 0.004)], 20))
    ball = [(0.32 - 0.32 * math.cos(a), max(0.004, 0.32 * math.sin(a))) for a in np.linspace(0, math.pi, 13)]
    out.append(lathe("sensor", (0.09, 0.09, 0.10), (-4.73, -1.60, -4.42), (0, 0, -1), ball, 24))
    return out


def ah64_parts(index, mesh):
    """The Apache file holds a whole cockpit panel of switches and a second canopy."""
    if index in (1216, 1217):
        return False
    low, high = mesh.points.min(0), mesh.points.max(0)
    # The missiles on their rails: the game hangs its own weapons there.
    if low[0] > 4.2 and high[0] < 5.6 and low[2] > 0.7 and high[2] < 1.24:
        return False
    cockpit = low[0] > 1.3 and high[0] < 4.5 and low[2] > 1.4 and high[2] < 2.75
    return not (cockpit and (high - low).max() < 0.25)


def blade(degrees, stretch=1.0, upright=False):
    """One blade of a rotor, turned from the aft position it was drawn in;
    `upright` stands the rotor on the fin's left side."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    if upright:
        turn = turn @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    return lambda p: (p * [stretch, 1, 1]) @ turn


def hornet_wing(names, points):
    """The game's wingtip missiles stay where its own, shorter wing ends."""
    p = np.array(points, float)
    if any(n.endswith(("Wing", "WingBit")) for n in names):
        y = np.abs(p[:, 1])
        p[:, 1] = np.where(y > 1.2, np.sign(p[:, 1]) * (1.2 + (y - 1.2) * 0.927), p[:, 1])
    return p


def starfighter_wing(names, points):
    """The source's wing is a third of a metre short of the real one."""
    p = np.array(points, float)
    if names[0] in ("ailes", "aileronD", "aileronG", "slatD", "slatG", "voletD", "voletG", "trous"):
        y = np.abs(p[:, 1])
        p[:, 1] = np.where(y > 0.95, np.sign(p[:, 1]) * (0.95 + (y - 0.95) * 1.22), p[:, 1])
    return p


def strut(name, color, foot, head, chord, thick):
    """A flat-sided leg from `foot` to `head`, `chord` long and `thick` wide."""
    points = [
        (end[0] + dx * chord / 2, end[1] + dy * thick / 2, end[2])
        for end in (foot, head)
        for dx, dy in ((-1, 0), (-0.5, 1), (0.6, 0.7), (1, 0), (0.6, -0.7), (-0.5, -1))
    ]
    return name, color, points, [(i, (i + 1) % 6, 6 + (i + 1) % 6, 6 + i) for i in range(6)]


def tyre(name, x, y, z, radius, wide):
    """A wheel lying along y: rubber, then its two hubs."""
    h, r = wide / 2, radius
    rows = [(0, 0.55 * r), (0.02, 0.86 * r), (0.25 * wide, r), (0.75 * wide, r), (wide - 0.02, 0.86 * r), (wide, 0.55 * r)]
    yield lathe(f"{name}.tyre", (0.05, 0.05, 0.055), (x, y - h, z), (0, 1, 0), rows, 28)
    hub = [(0, 0.001), (0, 0.2 * r), (0.04, 0.3 * r), (0.03, 0.55 * r)]
    yield lathe(f"{name}.hub0", (0.55, 0.56, 0.58), (x, y - h, z), (0, 1, 0), hub, 20)
    yield lathe(f"{name}.hub1", (0.55, 0.56, 0.58), (x, y + h, z), (0, -1, 0), hub, 20)


def rod(name, a, b, radius, color=(0.62, 0.63, 0.65)):
    along = np.subtract(b, a)
    size = float(np.linalg.norm(along))
    return lathe(name, color, a, along, [(0, 0.001), (0, radius), (size, radius), (size, 0.001)], 14)


def swept_control(channel, name, side, inner, outer, travel, low=None):
    """A control cut out of a wing behind a straight hinge between two points
    (aft, right, up): the planes round it, and its turn. Positive is down."""
    (a0, y0, z0), (a1, y1, z1) = inner, outer
    k = (a1 - a0) / (y1 - y0)
    planes = [((0, side, 0), y0), ((0, -side, 0), -y1), ((1, -k * side, 0), a0 - k * y0), *(low or [])]
    axis = np.array([(a1 - a0) * side, y1 - y0, (z1 - z0) * side])
    label = f"{name}{side}"
    return (["node17_lod_400"], label, planes), ([label], "turn", channel, (a0, side * y0, z0), axis, travel)


def a310_controls():
    even = lambda degrees: [(-1, -math.radians(degrees)), (1, math.radians(degrees))]
    ahead = [((-1, 0, 0), -8)]
    for side in (-1, 1):
        down = [(0, 0), (1, math.radians(32))]
        yield swept_control("flaps", "flap-in", side, (-1.55, 3.0, -1.38), (-1.50, 8.2, -0.52), down, ahead)
        yield swept_control("flaps", "flap-out", side, (-1.30, 8.5, -0.45), (0.75, 13.5, 0.07), down, ahead)
        yield swept_control("aileron", "aileron", side, (1.25, 14.1, 0.12), (4.35, 20.4, 0.72), even(-18 * side), ahead)
        yield swept_control("elevator", "elevator", side, (18.9, 1.4, 1.65), (21.95, 7.5, 2.52), even(-18))
    # Behind a line up the fin.
    k = (22.05 - 17.85) / (10.6 - 3.3)
    yield (
        (["node16_lod_400"], "rudder", [((0, 0, 1), 3.3), ((0, 0, -1), -10.6), ((1, 0, -k), 17.85 - k * 3.3)]),
        (["rudder"], "turn", "rudder", (17.85, 0, 3.3), (k, 0, 1), even(20)),
    )


def a310_gear():
    """The wheels the supplied model lacks: two in front, a bogie of four each side."""
    ground = -4.90
    for side in (-1, 1):
        n, y, axle = f"main{side}", side * 4.80, ground + 0.58
        yield rod(f"{n}.leg", (-0.55, y, -1.55), (-0.55, y, -3.2), 0.19)
        yield rod(f"{n}.piston", (-0.55, y, -3.2), (-0.55, y, axle), 0.12, (0.74, 0.75, 0.77))
        yield rod(f"{n}.beam", (-1.30, y, axle), (0.20, y, axle), 0.13)
        yield rod(f"{n}.brace", (-0.55, y, -2.9), (-0.55, side * 3.1, -1.75), 0.09)
        yield rod(f"{n}.link", (-0.25, y, -3.05), (-0.10, y, axle + 0.1), 0.05)
        yield strut(f"{n}.door", (0.80, 0.81, 0.81), (-0.55, y + side * 0.32, -3.35), (-0.55, y + side * 0.32, -1.5), 1.1, 0.05)
        for x in (-1.25, 0.15):
            yield rod(f"{n}.axle{x}", (x, y - 0.5, axle), (x, y + 0.5, axle), 0.08)
            for w in (-0.46, 0.46):
                yield from tyre(f"{n}.wheel{x}{w}", x, y + w, axle, 0.58, 0.42)
    axle = ground + 0.50
    yield rod("nose.leg", (-16.76, 0, -1.9), (-16.76, 0, -3.5), 0.12)
    yield rod("nose.piston", (-16.76, 0, -3.5), (-16.76, 0, axle), 0.08, (0.74, 0.75, 0.77))
    yield rod("nose.brace", (-16.76, 0, -3.1), (-17.75, 0, -2.05), 0.06)
    yield rod("nose.axle", (-16.76, -0.4, axle), (-16.76, 0.4, axle), 0.06)
    for w in (-0.27, 0.27):
        yield from tyre(f"nose.wheel{w}", -16.76, w, axle, 0.50, 0.31)


def hind_wingtip(side):
    """Closes the end of the stub wing, open where the missile rail stood."""
    loop = [
        (-1.569, 3.767, -0.959), (-1.560, 3.769, -0.933), (-1.544, 3.769, -0.917), (-1.510, 3.767, -0.902),
        (-1.449, 3.762, -0.901), (-1.385, 3.755, -0.910), (-1.195, 3.731, -0.971), (-1.039, 3.707, -1.059),
        (-0.868, 3.677, -1.192), (-0.889, 3.682, -1.166), (-1.055, 3.702, -1.117), (-1.179, 3.719, -1.070),
        (-1.301, 3.734, -1.037), (-1.417, 3.747, -1.014), (-1.515, 3.756, -1.013), (-1.547, 3.760, -1.005),
    ]
    points = [(x, side * y, z) for x, y, z in loop] + [(-1.40, side * 3.80, -0.96)]
    faces = [(i, (i + 1) % len(loop), len(loop)) for i in range(len(loop))]
    return f"tip{side}", (0.20, 0.16, 0.07), points, faces + [f[::-1] for f in faces]


def rocket_pod(side):
    """The UB-32 pod under each stub wing, which the imported Mi-24 always carries."""
    at = (-2.15, side * 2.72, -1.555)
    shell = [(0.0, 0.10), (0.0, 0.17), (0.10, 0.215), (0.24, 0.24), (1.45, 0.24), (1.80, 0.17), (1.80, 0.02)]
    yield lathe(f"pod{side}", (0.29, 0.33, 0.35), at, (1, 0, 0), shell, 24)
    for k, (count, radius) in enumerate([(5, 0.06), (11, 0.125), (16, 0.195)]):
        for i in range(count):
            turn = 2 * math.pi * i / count
            away = -0.004 if radius < 0.17 else 0.055
            start = (at[0] + away, at[1] + radius * math.cos(turn), at[2] + radius * math.sin(turn))
            yield lathe(f"tube{side}.{k}.{i}", (0.015, 0.015, 0.016), start, (1, 0, 0), [(0, 0.001), (0, 0.019)], 6)
    yield lathe(f"front{side}", (0.10, 0.11, 0.12), (at[0], at[1], at[2]), (1, 0, 0), [(0, 0.001), (0, 0.11)], 24)


def navigator_glass(points):
    """The windows in the chin alone, for the radar plane's closed nose."""
    p = np.array(points, float)
    p[p[:, 2] > -2.75] = (-20.5, 0, -3.5)
    return p


def darker(share):
    return lambda image: image.convert("RGB").point(lambda v: int(v * share))


HIND_ROTOR = (-2.407, 0, 1.302)
HIND_TAIL = (7.795, -0.803, 1.534)
MAINSTAY_DISH = (1.4, 0, 3.05)


MAIN_ROTOR = (5.612, -0.128, 3.70)
TAIL_ROTOR = (15.472, -0.93, 3.205)
OLIVE = (0.27, 0.28, 0.21)


def plain_skin():
    """Paint is in the material colors; the format needs a skin all the same."""
    return Image.new("RGB", (64, 64), (255, 255, 255))


def spirit_back(image):
    """The B-2's back without the source's own joke badges and serials."""
    image = image.convert("RGB")
    base = image.getpixel((8, 8))
    k = image.size[0] / 490
    draw = ImageDraw.Draw(image)
    for left, top, right, bottom in ((136, 198, 160, 220), (136, 268, 160, 292), (255, 214, 300, 278)):
        draw.rectangle([v * k for v in (left, top, right, bottom)], fill=base)
    return image


def one_pilot(aft, up):
    """The A-10's pilot and seat, in another aircraft's cockpit."""
    return ("Models/a10pilot.ac", ["Pilot", "seat"], (aft, 0, up))


def spread(p, known, reach):
    """Grow the known paint into the rest by up to `reach` pixels."""
    for _ in range(reach):
        total, count = np.zeros_like(p), np.zeros(known.shape)
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            beside = np.roll(known, step, axis)
            total += np.roll(p, step, axis) * beside[..., None]
            count += beside
        new = ~known & (count > 0)
        p[new] = total[new] / count[new][:, None]
        known = known | new
    return known


def lettered(image, boxes, text, fill):
    """New letters over a livery's old ones: each box is left, top, right, bottom of 2048."""
    k = image.size[0] / 2048
    for left, top, right, bottom in boxes:
        box = [int(v * k) for v in (left, top, right, bottom)]
        beside = image.crop((box[0] - (box[2] - box[0]) // 3, box[1], box[0], box[3]))
        ground = tuple(int(v) for v in np.median(np.asarray(beside).reshape(-1, 3), axis=0))
        draw = ImageDraw.Draw(image)
        draw.rectangle(box, fill=ground)
        font = ImageFont.load_default((box[3] - box[1]) * 0.95)
        draw.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), text, font=font, fill=fill, anchor="mm")
    return image


def weasel_paint(image):
    """The Wild Weasels' tail code, and wings in one grey out to the tips."""
    p = np.asarray(image).astype(float)
    k = len(p) / 2048
    wings = p[int(760 * k) : int(1370 * k)]
    pale = np.clip((wings.mean(-1) - 118) / 14, 0, 1)[..., None]
    match = np.median(wings[pale[..., 0] == 0], axis=0) / np.median(wings[pale[..., 0] == 1], axis=0)
    wings += (wings * match - wings) * pale
    image = Image.fromarray(p.clip(0, 255).astype(np.uint8))
    return lettered(image, F4_CODES, "WW", (74, 76, 80))


F4_CODES = [(1800, 92, 1904, 158), (134, 388, 238, 456)]


def desert_paint(image):
    """Sand, brown and pale green, from the source's green camouflage."""
    p = np.asarray(image).astype(float)
    # The source's own tail code goes; the new coats spread over it.
    for left, top, right, bottom in F4_CODES:
        k = len(p) / 2048
        box = np.s_[int(top * k) : int(bottom * k), int(left * k) : int(right * k)]
        part, letters = p[box], p[box].mean(-1) > 125
        for _ in range(3):
            letters[1:] |= letters[:-1]
            letters[:-1] |= letters[1:]
            letters[:, 1:] |= letters[:, :-1]
            letters[:, :-1] |= letters[:, 1:]
        spread(part, ~letters, 40)
    level = p.mean(-1, keepdims=True)
    warm = p[..., 0] - p[..., 2]
    olive = np.clip(1 - np.abs(level[..., 0] - 82) / 26, 0, 1) * np.clip((warm - 8) / 8, 0, 1)
    rust = np.clip((warm - 48) / 30, 0, 1) * (p[..., 1] - p[..., 2] < 60)
    # Only the airframe: the bottom rows hold wheels, engines and lamps.
    olive[int(0.86 * len(p)) :] = 0
    rust[int(0.86 * len(p)) :] = 0
    even = lambda mask: np.asarray(
        Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(len(p) / 400)), float
    ) / 255
    rust = np.clip(even(rust > 0.1) * 6 - 2.5, 0, 1)
    olive = (olive > 0.15) * (1 - rust)
    out = p + (np.array((206, 180, 141)) * (level / 84) ** 0.6 - p) * olive[..., None]
    out += (np.array((146, 110, 80)) * (level / 140) ** 0.6 - out) * rust[..., None]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def eagle_paint(image):
    """Seams that sample the sheet's white background take the paint beside them."""
    p = np.asarray(image).astype(float)
    nose = p[int(len(p) * 0.18) : int(len(p) * 0.351), int(len(p) * 0.396) : int(len(p) * 0.698)]
    grey = np.median(nose[nose.min(-1) < 150], axis=0)
    nose[nose.min(-1) > grey.min() + 12] = grey  # the radome is one plain colour
    known = p.min(-1) < 198
    for _ in range(4):  # the soft edge of the white too
        known[1:] &= known[:-1]
        known[:-1] &= known[1:]
        known[:, 1:] &= known[:, :-1]
        known[:, :-1] &= known[:, 1:]
    known = spread(p, known, 16)
    p[~known] = (148, 151, 153)
    return Image.fromarray(p.astype(np.uint8))


F4 = {
    "mesh": "Models/f4.ac",
    "animations": "Models/f4.xml",
    "skins": ["texture.png"],
    "drop": ["HDR*", "pylons", "catap", "lampes?"],
    "extra": [one_pilot(-8.73, -1.14), one_pilot(-7.08, -1.10)],
    "controls": [(r"sim/multiplay/generic/float\[17\]", "flaps")],
    "heat": {"postcomb": (3.95, 3.2, 1.0, 0.53, -0.85)},
    "added": [
        lathe(f"nozzle{y}", (0.20, 0.19, 0.18), (3.75, y, -0.85), (1, 0, -0.06), [(0, 0.46), (0.62, 0.40), (0.62, 0.375), (0, 0.43)], 32)
        for y in (-0.53, 0.53)
    ],
    "smooth": ["nozzle*"],
    "glass_color": (0.16, 0.18, 0.18),
    "panels": 0.8,
}
F4_CREDIT = [
    "Emmanuel Baranger, Paolo Amoroso and Manuel Ace, F-4 for FlightGear, GPL (version 2 text supplied)",
    PILOT,
]


FRESCO_MAINS = [f"polySurface79_lambert1_0.0{i}" for i in (*range(40, 52), 53, 54, 55, 56)]
FRESCO_NOSE_WHEEL = [f"polySurface79_lambert1_0.0{i}" for i in ("07", "08", "52", "57", "58")]


def fresco_shape(names, points):
    """The MiG-15bis into the MiG-17: the body 0.9 m longer behind the wing,
    the wing swept ten degrees further and a little shorter, its trailing edge
    kinked where the longer root ends."""
    p = np.array(points, float)
    if names[-1].startswith("CP_") or not len(p):
        return p
    y = np.abs(p[:, 1])
    if names[-1] in FRESCO_MAINS:
        p[:, 0] += 0.36 * 1.1
        return p
    longer = 0.9 * np.clip((p[:, 0] - 4.2) / 3.9, 0, 1)
    wing = (y > 0.72) & (p[:, 2] < 0.6)
    outboard = np.where(wing, y - 0.72, 0)
    p[:, 0] += longer * np.clip(1 - outboard / 1.8, 0, 1) + 0.36 * outboard
    p[:, 1] = np.where(wing, np.sign(p[:, 1]) * (0.72 + outboard * 0.95), p[:, 1])
    return p


def plate(name, color, outline, y, thick=0.012):
    """A thin upright sheet such as a fence: `outline` in aft and up."""
    count = len(outline)
    points = [(x, y + side * thick / 2, z) for side in (-1, 1) for x, z in outline]
    around = [(i, (i + 1) % count, count + (i + 1) % count, count + i) for i in range(count)]
    return name, color, points, [tuple(range(count)), tuple(range(2 * count - 1, count - 1, -1)), *around]


def vane(name, color, root, tip, thick):
    """A small wing: `root` and `tip` are (front, back, right, up), `thick` its
    greatest thickness at the root. Sharp behind, round in front."""
    rows = [(0.0, 0.0), (0.03, 0.45), (0.12, 0.8), (0.35, 1.0), (0.7, 0.6), (1.0, 0.03)]
    loop = [(t, h) for t, h in rows] + [(t, -h) for t, h in rows[:0:-1]]
    count, points = len(loop), []
    for share, (front, back, y, z) in ((1.0, root), (0.45, tip)):
        points += [(front + t * (back - front), y, z + h * thick / 2 * share) for t, h in loop]
    turn = 1 if tip[2] > root[2] else -1
    faces = [(i, (i + 1) % count, count + (i + 1) % count, count + i)[::-turn] for i in range(count)]
    faces.append(tuple(range(count, 2 * count))[::-turn])
    return name, color, points, faces


def flanker_e(names, points):
    """The Su-27 into the first Su-35: taller fins with a square top."""
    p = np.array(points, float)
    fin = (np.abs(p[:, 1]) > 2.0) & (np.abs(p[:, 1]) < 2.35) & (p[:, 2] > 0.6) & (p[:, 0] > 13.5)
    p[:, 2] += np.where(fin, (p[:, 2] - 0.6) * 0.11, 0)
    return p


def stamp(paint, art, where, across, up, width, detail=1.0):
    """Lays a badge twice as wide as high on the skin where `where` holds:
    `across` and `up` are metres from its middle, as one looks at it."""
    u, v = across / width * 1024 + 512, 256 - up / width * 1024
    on = where & (u >= 0) & (u < 1024) & (v >= 0) & (v < 512)
    color = np.asarray(art).astype(float)[v[on].astype(int), u[on].astype(int)]
    share = color[:, 3:] / 255
    shade = np.broadcast_to(detail, where.shape)[on][:, None]
    paint[on] = paint[on] * (1 - share) + color[:, :3] * shade * share


def fulcrum_c(names, points):
    """The fuller back of the MiG-29's Fulcrum-C, over the earlier one's."""
    p = np.array(points, float)
    x, z = p[:, 0], p[:, 2]
    along = np.clip((x + 1.83) / 1.3, 0, 1) * np.clip((4.6 - x) / 3.4, 0, 1)
    along = along * along * (3 - 2 * along)
    back = (np.abs(p[:, 1]) < 0.6) & (x > -1.83) & (x < 4.6) & (z > 0.45)
    p[:, 2] += np.where(back, 0.24 * along * np.clip((z - 0.45) / 0.25, 0, 1), 0)
    return p


def fulcrum_stars(image, place, facing, used):
    """The red stars painted on: in the source they are cut out by transparency."""
    p = np.asarray(image).astype(float)
    x, y, z = (place[..., i] for i in range(3))
    art = Image.new("RGBA", (1024, 512), (0, 0, 0, 0))
    draw = ImageDraw.Draw(art)
    for size, tone in ((250, (236, 236, 232, 255)), (214, (196, 26, 24, 255))):
        draw.polygon(
            [
                (512 + r * math.sin(i * math.pi / 5), 266 - r * math.cos(i * math.pi / 5))
                for i in range(10)
                for r in [size if i % 2 == 0 else size * 0.385]
            ],
            fill=tone,
        )
    for s in (-1, 1):
        stamp(p, art, used & (np.abs(facing[..., 2]) > 0.7) & (z < 0.2), y - s * 4.62, 3.76 - x, 1.6)
        stamp(p, art, used & (facing[..., 1] * s > 0.7) & (z > 0.8), (5.9 - x) * s, z - 1.35, 1.5)
    return Image.fromarray(p.clip(0, 255).astype(np.uint8))


def fresco_paint(image, place, facing, used):
    """Vietnamese green and brown over the MiG-15's bare metal, laid on in the
    model's own frame because the skin is cut into hundreds of pieces."""
    p = np.asarray(image).astype(float)
    x, y, z = (place[..., i] for i in range(3))
    # What the bare skin shows: seams, rivets, stains. Its red paint goes.
    light = p.mean(-1)
    red = p[..., 0] > p[..., 1] * 1.25
    light[red] = 128
    detail = np.clip(light / 132, 0.62, 1.15)
    warp = np.sin(1.7 * y + 0.9 * z) + 0.6 * np.sin(2.9 * x - 1.3 * y + 2)
    field = np.sin(2.1 * x + 1.1 * warp + 1.6 * z) + 0.8 * np.sin(2.6 * y - 1.4 * x + 0.8 * warp)
    fine = 0.35 * np.sin(9 * x + 4 * y + 3 * z) + 0.35 * np.sin(7 * y - 8 * z + 5 * x + 1)
    # All green around the number, or the red is hard to read.
    field -= 3 * np.clip((0.95 - np.abs(x - 1.75)) / 0.25, 0, 1)
    brown = np.clip((field + fine - 0.35) / 0.25, 0, 1)[..., None]
    top = np.array([78, 92, 52.0]) * (1 - brown) + np.array([104, 80, 56.0]) * brown
    # Pale blue below, with a soft edge low on the body.
    below = np.clip((-0.25 - facing[..., 2] - 0.15 * np.sin(3 * x)) / 0.2, 0, 1)[..., None]
    paint = (top * (1 - below) + np.array([138, 156, 164.0]) * below) * detail[..., None]
    side = 512
    badge = Image.new("RGBA", (2 * side, side), (0, 0, 0, 0))
    draw = ImageDraw.Draw(badge)
    draw.rectangle((0, 176, 1023, 336), fill=(222, 190, 40, 255))
    draw.rectangle((18, 194, 1005, 318), fill=(186, 34, 30, 255))
    draw.ellipse((312, 56, 712, 456), fill=(222, 190, 40, 255))
    draw.ellipse((330, 74, 694, 438), fill=(186, 34, 30, 255))
    points = [
        (512 + r * math.sin(i * math.pi / 5), 256 - r * math.cos(i * math.pi / 5))
        for i in range(10)
        for r in [165 if i % 2 == 0 else 63]
    ]
    draw.polygon(points, fill=(228, 196, 44, 255))
    number = Image.new("RGBA", (2 * side, side), (0, 0, 0, 0))
    font = ImageFont.load_default(430)
    ImageDraw.Draw(number).text((512, 256), "2047", font=font, fill=(206, 34, 28, 255), anchor="mm", stroke_width=14, stroke_fill=(226, 206, 150, 255))

    up, right = facing[..., 2], facing[..., 1]
    for s in (-1, 1):
        wing = (np.abs(up) > 0.7) & (z < 0.3)
        stamp(paint, badge, used & wing, y - s * 3.75, 6.55 - x, 1.25, detail)
        flank = right * s > 0.5
        stamp(paint, badge, used & flank & (np.abs(y) < 0.8), (6.9 - x) * s, z - 0.12, 1.15, detail)
        stamp(paint, number, used & flank & (x < 3.2), (1.75 - x) * s, z - 0.12, 1.0, detail)
    # Rubber, soot and the insides stay as they were.
    dark = np.clip((light - 32) / 12, 0, 1)[..., None]
    dark[(np.abs(facing[..., 2]) > 0.7) & (np.abs(y) > 0.75) & (z > -0.2)] = 1
    out = np.where(used[..., None], p * (1 - dark) + paint * dark, 0)
    spread(out, used, 6)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def flogger_petal(i):
    """One of the MiG-23's 24 nozzle petals, drawn once at the top."""
    a, tilt = math.radians(15 * i), math.radians(13)
    x_tilt = np.array([[math.cos(tilt), 0, -math.sin(tilt)], [0, 1, 0], [math.sin(tilt), 0, math.cos(tilt)]])
    roll = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    offset = (6.40, 0.542 * math.sin(a), 0.542 * math.cos(a) - 0.10)
    return "Models/Nozzle/tile.ac", f"petal{i}", ["tile"], offset, lambda p: p @ x_tilt @ roll


# What the Su-27 and the Su-35 share.
FLANKER = {
    "mesh": "Models/Su-27.ac",
    "animations": "Models/SU-27.xml",
    "skins": ["Su-27_Flanker_P01.png", "su-27gears.png"],
    "scale": 9.843,
    "drop": ["Pylon-*", "object.001"],
    # The game draws its own pylons under the wings.
    "cut": [
        (["HULL_Hull_Upper.001"], (14.4, side * 6.48 - 0.1, 0.0), (16.4, side * 6.48 + 0.1, 0.37)) for side in (-1, 1)
    ] + [
        (["HULL_Hull_Upper.001"], (13.1, side * 4.85 - 0.1, -0.2), (15.7, side * 4.85 + 0.1, 0.36)) for side in (-1, 1)
    ],
    "lift": [(["UC_Nose_*"], "gear", -0.10), (["UC_Main_*"], "gear", 0.12)],
    "extra": [one_pilot(2.45, -0.16)],
    "glass": ["canopy.glass"],
    "glass_color": (0.16, 0.18, 0.18),
    "heat": {"EngineBlocks": (18.9, 18.2, 1.0, 1.27, -0.19)},
    "panels": 0.2,
}
FLANKER_CREDIT = ["FGUK team and yanes19, Su-27SK for FlightGear, GPL (version 2 text supplied)", PILOT]


def f35c_shape(names, points):
    """The carrier version's wider and deeper wing and larger tailplanes."""
    p = points.copy()
    x, y, z = points.T
    out = np.maximum(np.abs(y) - 1.7, 0) * (1 - ramp(0.62, 0.9, z))
    p[:, 1] += np.sign(y) * out * 0.302
    p[:, 0] += (x - 2.6) * 0.16 * np.minimum(out / 0.9, 1) * (1 - ramp(4.7, 5.2, x)) * ramp(-1.5, 0.0, x)
    return p


def navy_grey(image):
    """The test squadron's near white, as the grey of the fleet."""
    p = np.asarray(image.convert("RGB")).astype(float)
    bright = (np.ptp(p, axis=-1) < 24)[..., None]
    return Image.fromarray(np.where(bright, p * 0.70, p).astype(np.uint8))


def f35_skins(paint):
    return [f"Models/Liveries/{name}.png" for name in (paint, "Engine", "Gear")]


F35 = {
    "credit": ["Petar Jedvaj, Detlef Faber, F-GTUX, Stuart Cassie and Gary Brown, F-35B for FlightGear, GPL (version 3 text supplied)", PILOT],
    "mesh": "Models/F-35B.ac",
    "animations": "Models/F-35B.xml",
    "more": [("Models/Gear.ac", "Models/Gear.xml"), ("Models/Engine.ac", "Models/Engine.xml")],
    "skins": ["Default.png", "Engine.png", "Gear.png"],
    "skin_files": f35_skins("Default"),
    "controls": [(r"baydoors/position-norm", "bay"), (r"controls/engines/engine/mixture", "nozzle")],
    # Its doors open first, and then the nozzle turns down.
    "curves": {"nozzle": ([0, 0.5, 1], [95, 8, 0])},
    "fit": (76, -78, 52.5, -13),
    "scale": 9.843,
    "drop": ["pylons", "lights", "fuel *", "antennas"],
    "extra": [one_pilot(-7.55, -0.12)],
    "glass": ["canopy"],
    "glass_color": (0.42, 0.34, 0.18),
    "panels": 0.2,
}



FLANKER_NOZZLE = (19.22, -0.19, 1.27)
TILTING = ["moteur?", "moteur?_turbine", "trous[DG]", "glassmoteur?", "pale??", "piedpale??", "bol?"]

AIRCRAFT = {
    "f4": {
        **F4,
        "stem": "f4",
        "flame": ((4.1, -0.88, 0.53), (-50, -1, 8.25)),
        "credit": F4_CREDIT,
        "skin_files": ["Models/Liveries/2048x2048/moderngrey.png"],
        "adjust": {0: weasel_paint},
        "fit": (90, -78, 58.5, -21),
    },
    "f4e": {
        **F4,
        "stem": "f4e",
        "flame": ((4.1, -0.88, 0.53), (-42, -2, 8)),
        "credit": F4_CREDIT,
        "skin_files": ["Models/Liveries/2048x2048/USAFcamo.png"],
        "adjust": {0: desert_paint},
        "fit": (94, -69, 57, -21),
    },
    "f4j": {
        **F4,
        "stem": "f4j",
        "flame": ((4.1, -0.88, 0.53), (-56, -3.5, 6)),
        "credit": F4_CREDIT,
        "skin_files": ["Models/Liveries/2048x2048/Navy2.png"],
        "fit": (94, -92, 63, -20),
    },
    "f14": {
        "stem": "f14",
        "flame": ((8.2, -1.255, 1.485), (-14, 0, 4)),
        "credit": ["Richard Harrison, Enrique Laso, Flying Toaster and others, F-14 for FlightGear, GPL", PILOT],
        "mesh": "Models/f-14b.ac",
        "animations": "Models/f-14b.xml",
        "skins": [
            "side1.nasa.png", "side2.nasa.png", "topbottom1.nasa.png", "topbottom2.nasa.png",
            "f-14b-all-atlas-0.jpg",
        ],
        "skin_files": [
            *(f"Models/Liveries/{n}.VF-2_Bounty Hunters.png" for n in ("side1", "side2", "topbottom1", "topbottom2")),
            "Models/f-14b-all-atlas-0.jpg",
        ],
        "fit": (29, -16, 22.73, -6),
        "drop": [
            "mm_stores-model", "mm_f14-fx", "grip", "lock-shoot-lights", "Ladder*", "*Inside", "gear-indexer*",
            "LandingLight-on", "pilot-handle", "CatBar*",
        ],
        "extra": [one_pilot(-8.23, -1.18), one_pilot(-6.73, -1.14)],
        "controls": [
            (r"sim/multiplay/generic/float\[0\]", "sweep"),
            (r"sim/multiplay/generic/float\[[23]\]", "flaps"),
            (r"sim/multiplay/generic/float\[[45]\]", "elevator"),
        ],
        "ranges": {"sweep": (0.294117647, 1.0)},
        "shows": [
            (["CanvasSeal", "CanvasSeal.005"], "sweep", -2, -1),
            (["CanvasSeal.001", "CanvasSeal.004"], "sweep", -1, 0.434),
            (["CanvasSeal.002", "CanvasSeal.003"], "sweep", 0.434, 2),
        ],
        "glass": ["Canopy_0", "Windshield_0"],
        "glass_color": (0.16, 0.18, 0.18),
        "heat": {"Reheat?": (8.2, 6.8, 1.0, 1.485, -1.255), "InNozzle*": (8.6, 7.4, 0.6, 1.485, -1.255)},
        "panels": 0.4,
    },
    "f15": {
        "stem": "f15",
        "flame": ((7.9, 0.07, 0.71), (-60, -0.5, 8.5)),
        "credit": ["Richard Harrison, Enrico Castaldi and others, F-15C for FlightGear, GPL", PILOT],
        "mesh": "Models/f15c.ac",
        "animations": "Models/f15c.xml",
        "more": [("Models/nozzleL.ac", "Models/nozzle-L.xml"), ("Models/nozzleR.ac", "Models/nozzle-R.xml")],
        "skins": ["livery.AF80-0007.jpg", "common.png"],
        "skin_files": ["Models/Liveries/livery.AF83-0018.jpg", "Models/common.png"],
        "adjust": {0: eagle_paint},
        "fit": (118, -71, 68, -27),
        "drop": [
            "aim-*", "mk-84", "rails", "tanks", "f15d-canopy", "CFT*", "aircraft-ladder", "*Fasteners",
            "CanopyMirrors", "StandbyCompass", "CanopyWire", "Canopy*Light", "CanopyGlassInside",
            "WindscreenGlassInside", "canopy-outside-handle", "Fan?HighSpeed*", "convexhull", "*Bulb",
        ],
        "extra": [one_pilot(-8.15, -0.07)],
        "paint": [(["CanopyBackCover"], DARK)],
        "controls": [
            (r"sim/multiplay/generic/float\[1\]", "rudder"),
            (r"sim/multiplay/generic/float\[[23]\]", "aileron"),
            (r"sim/multiplay/generic/float\[[45]\]", "elevator"),
        ],
        # The big brake on the back, held up by its ram.
        "moves": [(["Airbrake", "AirbrakeInside"], "turn", "brake", (-0.7927, 0, 1.1368), (0, -1, 0), [(0, 0), (1, 0.62)])],
        "glass": ["CanopyGlass", "WindscreenGlass"],
        "glass_color": (0.16, 0.18, 0.18),
        "heat": {"Afterburner?": (7.5, 6.0, 1.0, 0.71, 0.07), "Turbine?": (7.0, 5.9, 1.0, 0.71, 0.07)},
        "panels": 0.3,
    },
    "f18": {
        "stem": "f18",
        "flame": ((7.86, 0.065, 0.49), (-60, -1.0, 5.5)),
        "credit": [
            "Mathias Froehlich, StuartC and FGUK, F-18D for FlightGear, paint by Gary Brown, "
            "NO LICENCE STATED: do not distribute",
            PILOT,
        ],
        "mesh": "Models/fa-18d.ac",
        "animations": "Models/FA-18D_Hornet.xml",
        "skins": ["fuselage.jpg", "wing-stab.jpg", "rudder.jpg"],
        "skin_files": [f"Models/Liveries/VFMA224/{n}.jpg" for n in ("fuselage", "wing-stab", "rudder")],
        "adjust": {0: darker(0.80), 1: darker(0.80), 2: darker(0.80)},
        "fit": (102, -66, 58, -21),
        "scale": 9.843,
        "warp": hornet_wing,
        "drop": [
            "SingleSeat", "CenterlineCarrier", "?*CarrierInner", "?*CarrierOuter", "?*OuterWing_1",
            "*LightOn", "*LightOff", "*Light2On", "*Light2Off",
            "*TopDownside",
        ],
        "paint": [(["TUBE-PAR*"], (0.20, 0.20, 0.21))],
        "tint": {(0.482353, 0.478431, 0.121569): (0.42, 0.44, 0.46)},
        "added": [
            lathe(
                f"nozzle{y}", (0.19, 0.18, 0.18), (7.34, y, 0.065), (1, 0, 0),
                [(0, 0.475), (0.22, 0.45), (0.54, 0.35), (0.54, 0.33), (0, 0.43)], 32,
            )
            for y in (-0.49, 0.49)
        ],
        "extra": [one_pilot(-7.10, -0.25), one_pilot(-5.55, -0.10)],
        "smooth": ["nozzle*"],
        "glass": ["CanopyGlas*"],
        "glass_color": (0.16, 0.18, 0.18),
        "heat": {"EndPipe": (7.3, 6.3, 1.0, 0.49, 0.065)},
        "panels": 0.2,
    },
    "f104": {
        "stem": "f104",
        "flame": ((6.90, -0.41), (-61, 1.5)),
        "credit": ["Emmanuel Baranger, F-104 for FlightGear, GPL (version 2 text supplied)", PILOT],
        "mesh": "Models/nf104a.ac",
        "animations": "Models/nf104a.xml",
        "skins": ["texture.png"],
        "skin_files": ["Models/texture.png"],
        "fit": (92, -73, 36, -13),
        "scale": 9.843,
        # The rocket and fin of the NF-104 trainer, and the tanks on the tips.
        "drop": ["HDR*", "fusee", "trousfusee", "direction", "tip-tanks", "probe", "lampe*"],
        "warp": starfighter_wing,
        "added": [
            lathe("nozzle", (0.17, 0.16, 0.16), (5.95, 0, -0.50), (1, 0, 0), [(0, 0.385), (0.75, 0.385), (1.0, 0.36), (1.0, 0.34), (0, 0.365)], 32),
        ],
        "smooth": ["nozzle"],
        "extra": [one_pilot(-6.78, -1.62)],
        "glass": ["vitres", "canopytrans"],
        "glass_color": (0.16, 0.18, 0.18),
        "heat": {"turbine": (6.2, 5.7, 1.0, 0, -0.50), "protege": (6.3, 5.8, 0.8, 0, -0.50)},
        "panels": 0.3,
    },
    "hind": {
        "stem": "hind",
        "credit": ["Emmanuel Baranger, Mi-24 for FlightGear, GPL (version 2 text supplied)", PILOT],
        "mesh": "Models/mi24.ac",
        "animations": "Models/mi24.xml",
        "skins": ["texture.png", "mainrotor.png", "tailrotor.png"],
        "skin_files": [
            "Models/Liveries/2048x2048/Soviet.png",
            "Models/Externals/MainRotor/mainrotor.png", "Models/Externals/TailRotor/tailrotor.png",
        ],
        "fit": (76, -132, 88, -30),
        "scale": 9.843,
        # The twin cannon of the later P.
        # Its pylons, wingtip plates and missile rails stay, as on the imported one.
        "drop": ["HDR*", "gsh30*", "lampe*", "supportslampes"],
        "extra": [one_pilot(-10.0, -2.5), one_pilot(-8.80, -2.08)],
        # The source paints a cat's eyes on the intake covers.
        "paint": [(["cachesentrees"], (0.33, 0.27, 0.14))],
        "copies": [
            ("Models/Externals/MainRotor/mainrotor.ac", "main", ["rotor"], HIND_ROTOR),
            *(
                (
                    "Models/Externals/MainRotor/blade.ac", f"main{i}",
                    ["attache*", "bielle*", "blade?"], HIND_ROTOR, blade(72 * i, 1.18),
                )
                for i in range(5)
            ),
            ("Models/Externals/TailRotor/tailrotor.ac", "tail", ["*"], HIND_TAIL, blade(0, 1, True)),
            *(
                ("Models/Externals/TailRotor/blade.ac", f"tail{i}", ["blade"], HIND_TAIL, blade(120 * i, 1, True))
                for i in range(3)
            ),
        ],
        "moves": [
            (["main/*", "main?/*"], "turn", "rotor-right", HIND_ROTOR, (-1, 0, 0), [(-1.0, -1.0), (1.0, 1.0)]),
            (["main/*", "main?/*"], "turn", "rotor-forward", HIND_ROTOR, (0, 1, 0), [(-1.0, 1.0), (1.0, -1.0)]),
            spun(["main/*", "main?/*"], "rotor", HIND_ROTOR, (0, 0, -1)),
            spun(["tail/*", "tail?/*", "blur"], "tail-rotor", HIND_TAIL, (0, 1, 0)),
        ],
        "added": [ring("blur", HIND_TAIL, (0, 1, 0), 0.30, 1.75), hind_wingtip(-1), hind_wingtip(1), *rocket_pod(-1), *rocket_pod(1)],
        "shows": [(["blur"], "power", 0.4, 9)],
        "smears": [(["blur"], ((0.06, 0.06, 0.06), smeared([HIND_TAIL], (0, 1, 0), 3, 0.05, 0.30)))],
        "smooth": ["main*", "tail/*", "tail?/*", "pod*"],
        "glass": ["vitre*"],
        "glass_color": (0.12, 0.14, 0.14),
        "panels": 0.3,
    },
    "il76": {
        "stem": "il76",
        "credit": ["Emmanuel Baranger, IL-76 for FlightGear, GPL (version 2 text supplied)"],
        "mesh": "Models/il76.ac",
        "animations": "Models/il76.xml",
        "skins": ["texture.png"],
        "skin_files": ["Models/Liveries/2048x2048/RuAF.png"],
        "fit": (97, -129, 123, -25),
        "scale": 4.921,
        "drop": ["HDR*"],
        # The game's is the radar plane made from the transport: its dish stands
        # on two legs behind the wing.
        "added": [
            lathe(
                "dish", (0.62, 0.64, 0.66), np.add(MAINSTAY_DISH, (0, 0, -0.95)), (0, 0, 1),
                [(0, 0.01), (0, 2.0), (0.18, 3.2), (0.55, 4.2), (0.95, 4.5), (1.35, 4.2), (1.72, 3.2), (1.9, 2.0), (1.9, 0.01)],
                64,
            ),
            *(
                strut(f"leg{y}", (0.62, 0.64, 0.66), (1.6, y * 1.5, -1.6), (1.4, y * 0.9, 2.5), 2.0, 0.34)
                for y in (-1, 1)
            ),
        ],
        "copies": [("Models/il76.ac", "nose", ["vitres"], (0.02, 0, 0), navigator_glass)],
        "paint": [(["nose/vitres"], (0.60, 0.63, 0.67))],
        "moves": [spun(["dish"], "radar", MAINSTAY_DISH, (0, 0, 1))],
        "glass": ["vitres"],
        "glass_color": (0.05, 0.06, 0.07),
        "panels": 0.25,
    },
    "f16": {
        "stem": "f16",
        "flame": ((5.1, 0), (-59, 0.5)),
        "credit": [
            "Erik Hofman, J Maverick 16, Nikolai V. Chr., Richard Harrison and others, "
            "F-16 for FlightGear, GPL version 2 or later",
            PILOT,
        ],
        "mesh": "Models/f16.ac",
        "animations": "Models/F-16.xml",
        "skins": ["f16.png", "nozzle-GE.png"],
        "skin_files": ["Models/Liveries/Block50/91-0352.png", "Models/nozzle-GE.png"],
        "fit": (88, -59, 51, -21),
        "drop": [
            "?WStation?", "RNLAF_Tailroot", "Chute", "FlashLightProtector", "Afetrburner", "FanSpinning",
            "FanRHighSpeed*", "Lights", "Logos", "Canopy*Inside", "NozzleRing", "PW_nozzle",
        ],
        "copies": [
            (
                "Models/nozzle-GE.ac", "nozzle", ["*"], (0, 0, 0),
                ((7.72, 1.485, -1.255), (1, 0.82, 0.82), (4.61, 0, 0)),
            ),
        ],
        "extra": [one_pilot(-7.15, -0.67)],
        "controls": [
            (r"sim/multiplay/generic/float\[4\]", "elevator"),
            (r"sim/multiplay/generic/float\[[56]\]", "aileron"),
            (r"surface-positions/flap-pos-norm", None),
        ],
        "steps": [
            (["*UpperFlap", "*LowerFlap"], "flaps", (1.54, 2.35, 0.12), (0.150157, 0.987872, -0.039515), [(0, 0), (1, 20)]),
            (["*UpperLef", "*LowerLef"], "flaps", (0.24, 3.0, 0.035), (0.550908, 0.834232, -0.02361), [(0, 0), (1, -18)]),
        ],
        "travel": {"elevator": 0.4},
        "glass": ["Canopy*Outside"],
        "glass_color": (0.30, 0.25, 0.14),
        "heat": {"Turbine": (4.0, 2.9, 1.0, 0, 0), "nozzle/InNozzle*": (5.4, 4.4, 0.6, 0, 0)},
        "panels": 0.3,
    },
    "mig17": {
        "stem": "m17",
        "flame": ((9.12, 0.0), (-43, -0.5)),
        "credit": ["Lee Elliott, Victor Slavutinskiy, MiG-15bis for FlightGear, GPL (version 2 text supplied), reshaped into a MiG-17F", PILOT],
        "mesh": "Models/MiG-15bis.ac",
        "animations": "Models/MiG-15bis.xml",
        "skins": ["MiG-15bis.png"],
        "skin_files": ["Models/MiG-15bis.png"],
        "bake": {0: fresco_paint},
        "warp": fresco_shape,
        "fit": (44, -64, 47, -14),
        "scale": 9.843,
        "drop": ["CP_L*", "CP_RB*", "CP_RH*", "CP_RL*"],
        "extra": [one_pilot(-0.80, -0.70)],
        "gear": [*FRESCO_MAINS, *FRESCO_NOSE_WHEEL, "polySurface79_lambert1_0.002", "polySurface79_lambert1_0.059"],
        "moves": [
            (FRESCO_NOSE_WHEEL, "turn", "gear", (1.02, 0, -0.20), (0, -1, 0), [(0, -math.pi / 2), (1, 0)]),
            *(
                ([f"polySurface79_lambert1_0.0{i}" for i in legs], "turn", "gear", (4.2, y, -0.12), (1, 0, 0), [(0, turn), (1, 0)])
                for legs, y, turn in (
                    ((40, 42, 46, 48, 53, 55), 2.05, -math.pi / 2),
                    ((41, 43, 47, 49, 54, 56), -2.05, math.pi / 2),
                )
            ),
        ],
        # The braces reach inward of the hinge: they go before the legs do.
        "shows": [(["polySurface79_lambert1_0.044", "polySurface79_lambert1_0.045"], "gear", 0.8, 2)],
        "travel": {"aileron": 0.27, "elevator": 0.6},
        "added": [
            *(
                plate(f"fence{y}", (0.33, 0.33, 0.22), [(5.55, -0.10), (5.62, 0.02), (6.75, 0.05), (6.95, -0.08)], y)
                for y in (-3.75, 3.75)
            ),
            plate("keel", (0.52, 0.58, 0.61), [(7.75, -0.32), (8.05, -0.55), (8.85, -0.50), (8.95, -0.15)], 0, 0.03),
        ],
        "paint": [(["CP_FCFrame*", "CP_RCFrame*"], (0.31, 0.35, 0.21)), (["polySurface79_lambert1_0.003"], (0.20, 0.19, 0.18))],
        "glass": ["CP_FCGlass", "CP_RCGlass"],
        "glass_color": (0.16, 0.18, 0.18),
        "heat": {
            "polySurface79_lambert1_0.003": (9.3, 8.0, 0.8, 0, 0.09), "FUS_JPOne": (8.9, 7.0, 0.9, 0, 0.09),
            "FUS_Laminator": (8.0, 6.0, 1.0, 0, 0.09), "FUS_Turbine": (8.0, 5.0, 1.0, 0, 0.09),
        },
        "panels": 0.2,
    },
    "mig21": {
        "stem": "mig21",
        "flame": ((5.95, 0.19), (-56, -1.5)),
        "credit": [
            "Petar Jedvaj, David Culp, Raptor, Stuart Cassie, Gary Brown, pinto and others, MiG-21bis for FlightGear, GPL version 3",
            PILOT,
        ],
        "mesh": "Models/MiG-21bis.ac",
        "animations": "Models/MiG-21bis.xml",
        "skins": ["Default.png"],
        "skin_files": ["Models/Liveries/USSR.png"],
        "fit": (77, -67, 41.5, -18),
        "scale": 9.843,
        "drop": ["pylons", "canopyFrontInside", "canopyInside", "gear-box", "lamp"],
        # Springs as they stand on level ground, all three wheels touching.
        "lift": [
            (["front_strut", "frontd_strut", "nose_wheel"], "gear", -0.16),
            (["left_wheel", "right_wheel", "leftd_strut", "rightd_strut", "*_scissor"], "gear", 0.10),
        ],
        "extra": [one_pilot(-6.72, -0.46)],
        "controls": [(r"fdm/jsbsim/fcs/speedbrake-.*-pos-norm", "brake")],
        "glass": ["canopyGlass", "canopyFrontGlass"],
        "glass_color": (0.16, 0.18, 0.18),
        "heat": {"heat": (5.2, 4.8, 1.0, 0, 0.19), "choke": (5.2, 4.7, 0.8, 0, 0.19), "nozzle": (5.9, 4.9, 0.9, 0, 0.19)},
        "panels": 0.2,
    },
    "mig23": {
        "stem": "mig23",
        "flame": ((6.75, -0.10), (-29, -0.5)),
        "credit": [
            "Tim Samedov, Daniel Overbeck, Sergei Salyshka, Renaud Roquefort, MiG-23 for FlightGear, GPL version 3",
            PILOT,
        ],
        "mesh": "Models/model.ac",
        "animations": "Models/MiG-23.xml",
        "skins": ["55_white_VVS.png", "nab.png"],
        "skin_files": ["Models/LiveriesMLD/2786_SyAAF.png", "Models/nab.png"],
        "fit": (44, -33, 30.15, -10),
        "scale": 4.921,
        # What only the later MLD carries.
        "drop": ["leadingEdge", "vortexGenerator", "cfd", "glass1I", "glass2I"],
        "lift": [
            (["noseGear5", "noseWheels"], "gear", 0.22),
            (["leftGear?", "rightGear?", "leftWheel", "rightWheel"], "gear", -0.24),
        ],
        "extra": [one_pilot(-7.88, -1.13)],
        "copies": [flogger_petal(i) for i in range(24)],
        "paint": [(["petal*"], (0.24, 0.23, 0.22))],
        "controls": [(r"sim/multiplay/generic/float\[1\]", "sweep")],
        "glass": ["glass1E", "glass2E"],
        "glass_color": (0.16, 0.18, 0.18),
        "heat": {"OBJ0087": (5.3, 4.7, 1.0, 0, -0.10), "petal*": (6.76, 6.0, 0.7, 0, -0.10)},
        "panels": 0.2,
    },
    "mig29": {
        "stem": "mig29",
        "flame": ((7.0, -0.40, 0.84), (-41, -3, 9.75)),
        "credit": ["Sergey Salov, Enrique Laso Leon, MiG-29 for FlightGear, GPL version 3", PILOT],
        "mesh": "Models/MiG-29.ac",
        "animations": "Models/MiG-29.xml",
        "skins": ["MiG-29_1.png", "MiG-29_2.png"],
        "skin_files": ["Models/MiG-29_1.png", "Models/MiG-29_2.png"],
        "fit": (114, -54, 61, -20),
        "scale": 9.843,
        "warp": fulcrum_c,
        "bake": {0: fulcrum_stars, 1: fulcrum_stars},
        "paint": [(["fuselage.piece*"], (0.25, 0.26, 0.27))],
        "drop": ["MiG-29.BN*", "FP-8.G?", "FPK-250.G", "Insignia"],
        "extra": [one_pilot(-6.33, -0.46)],
        "controls": [
            (r"mig29/systems/CS/Stabilator/(left|right)-pos-norm", "elevator"),
            (r"fdm/jsbsim/fcs/LERX-pos-norm", "flaps"),
        ],
        "travel": {"elevator": 0.6},
        "glass": ["CanopyGlass", "FrontGlass"],
        "glass_color": (0.16, 0.18, 0.18),
        "heat": {
            "forstabs": (5.7, 5.5, 1.0, 0.84, -0.40), "engtun": (6.1, 5.4, 0.8, 0.84, -0.40),
            "Nozzle[LR]I*": (7.1, 6.0, 0.8, 0.84, -0.40),
        },
        "panels": 0.5,
    },
    "su25": {
        "stem": "su25",
        "credit": ["Petar Jedvaj, Stuart Cassie, Raptor and Gary Brown, Su-25 for FlightGear, GPL version 3", PILOT],
        "mesh": "Models/Su-25.ac",
        "animations": "Models/Su-25.xml",
        "skins": ["Default.png"],
        "skin_files": ["Models/Liveries/Russia.png"],
        "fit": (84, -66, 77, -23),
        "scale": 9.843,
        # The game draws its own pylons with the weapons.
        "drop": ["Pylon*", "Ladder", "LadderExtract"],
        "extra": [one_pilot(-6.45, 1.17)],
        "glass": ["CanopyGlass", "FrontGlass"],
        "glass_color": (0.16, 0.18, 0.18),
        "panels": 0.2,
    },
    "su27c": {
        "stem": "su27c",
        "credit": ["Emmanuel Baranger, Su-33 for FlightGear, GPL (version 2 text supplied)", PILOT],
        "mesh": "Models/su33.ac",
        "animations": "Models/su33.xml",
        "skins": ["texture.png"],
        "skin_files": ["Models/texture.png"],
        "fit": (138, -75, 79, -23),
        "scale": 9.843,
        "flame": ((8.73, -0.996, 1.198), (-60, -5.5, 13)),
        # The game draws its own pylons with the weapons.
        "drop": ["HDR*", "supports*", "*light"],
        "extra": [one_pilot(-8.05, -0.75)],
        "glass": ["vitres*"],
        "glass_color": (0.16, 0.18, 0.18),
        "panels": 0.2,
    },
    "f117": {
        "stem": "f117",
        "credit": ["Gijs de Rooy, F-117 for FlightGear, GPL (FGAddon)"],
        "mesh": "Models/F-117.ac",
        "animations": "Models/F-117.xml",
        "skins": ["F_117_color_1.png", "F-117_wheel.png", "grid.png", "F_117_wheel_lines.png"],
        "skin_files": ["Models/F_117_color_1.png", "Models/F-117_wheel.png", "Models/grid.png", "Models/F_117_wheel_lines.png"],
        "controls": [(r"controls/baydoors/position-norm", "bay")],
        "fit": (93, -96, 85, -21),
        "scale": 9.843,
        "extra": [one_pilot(-2.75, 0.45)],
        "glass": ["CanopyGlass"],
        "glass_color": (0.12, 0.11, 0.07),
        "paint": [
            (["*Wheel_0", "*Wheel_1"], (0.05, 0.05, 0.05)),
            (["*Strut", "Mesh1[45]", "Mesh[45]"], (0.30, 0.31, 0.32)),
        ],
        "panels": 0.35,
    },
    "b2": {
        "stem": "b2",
        "credit": ["Markus Zojer, B-2 Spirit for FlightGear, GPL (FGAddon)"],
        "mesh": "Models/spirit.ac",
        "animations": "Models/b2-spirit.xml",
        "skins": [
            "spirit_tex.rgb", "spirit_d.rgb", "cockpit.rgb", "spirit_hightex.rgb", "spirit_tex_adv.rgb", "spirit_dl_sp.rgb",
        ],
        # The lettered doors get the plain paint, the back loses its cartoons.
        "skin_files": [
            "Models/spirit_tex.rgb", "Models/spirit_d.rgb", "Models/cockpit.rgb",
            "Models/spirit_hightex.rgb", "Models/spirit_tex_adv.rgb", "Models/spirit_d.rgb",
        ],
        "adjust": {3: spirit_back},
        "controls": [(r"sim/model/doors/bombbay/position-norm", "bay")],
        "fit": (107, -87, 258, -33),
        "scale": 9.843,
        "drop": ["la_light*", "navlight*", "fuel_valve"],
        "panels": 0.25,
    },
    "su27": {
        **FLANKER,
        "stem": "su27",
        "credit": FLANKER_CREDIT,
        "skin_files": ["Models/Liveries/USSRGv689IAP.png", "Models/su-27gears.png"],
        "fit": (138, -75, 79, -23),
        "flame": (FLANKER_NOZZLE, (-60, -5.5, 12.75)),
    },
    "su35": {
        **FLANKER,
        "stem": "su35",
        "credit": FLANKER_CREDIT,
        "skin_files": ["Models/Liveries/RusAF871FR.png", "Models/su-27gears.png"],
        "fit": (132, -81, 74, -22),
        "flame": (FLANKER_NOZZLE, (-59, -3.5, 12.5)),
        "warp": flanker_e,
        "added": [
            vane(f"canard{side}", (0.30, 0.31, 0.37), (8.0, 9.75, side * 1.05, 0.30), (9.45, 10.15, side * 3.2, 0.30), 0.12)
            for side in (-1, 1)
        ],
        "steps": [(["canard*"], "elevator", (9.1, 1.0, 0.30), (0, 1, 0), [(-1, -12), (1, 12)])],
    },
    "v22": {
        "stem": "v22",
        "credit": [
            "Emmanuel Baranger, Maik Justus, Detlef Faber, Oliver Thurau, V-22 for FlightGear, GPL (version 2 text supplied)",
            PILOT,
        ],
        "mesh": "Models/v22.ac",
        "animations": "Models/v22.xml",
        "skins": ["texture.png"],
        "skin_files": ["Models/Liveries/2048x2048/high.png"],
        "fit": (116, -139, 95, -39),
        # Its own size: the original was drawn half as large again.
        "scale": 9.843,
        "rotors_low": True,
        "drop": ["propblur*", "propdisc*"],
        "extra": crew(-9.6, 0.50, -2.35),
        # The nacelles stand upright in the source; the rotors turn on them.
        "outer": [
            (TILTING, "turn", "nacelle", (-1.880, 0, 0.520), (0, 1, 0), [(0, -math.pi / 2), (97.5, math.radians(7.5))]),
            *(
                spun([f"pale{s}?", f"piedpale{s}?", f"bol{s}"], "rotor", (-1.574, y, 2.252), (0, 0, turn))
                for s, y, turn in (("G", -7.041, -1), ("D", 7.041, 1))
            ),
        ],
        "glass": ["vitres", "vitreporteH", "glassspots"],
        "glass_color": (0.07, 0.08, 0.08),
        "panels": 0.3,
    },
    "apa": {
        "stem": "apa",
        "credit": ["Alex Park, AH-64 for FlightGear, GPL"],
        "mesh": "Models/apachemodel/apache.ac",
        "animations": "Models/apachemodel/apache-model.xml",
        "skins": ["plain"],
        "skin_files": [plain_skin()],
        "side": 64,
        "fit": (65, -109, 60, -23),
        "scale": 9.843,
        "choose": ah64_parts,
        "crease": 32.0,
        "drop": [
            # The game hangs its own weapons on the stub wings.
            "Mesh69 Group7*", "Mesh70 Group8*",
            # Its pylons: the game draws its own with the weapons.
            "Mesh8[5679] Model*", "Mesh86 *",
            # The Longbow radar: this is an A model.
            "Mesh68 Group6*",
        ],
        "copies": [
            ("Models/mainrotor/mainrotor.ac", "main", ["Mesh[1345679] *", "Mesh8 *", "Mesh10 *"], (0, 0, 0)),
            ("Models/mainrotor/mainrotor.ac", "mast", ["Mesh1[1-6] *"], (0, 0, 0)),
            (
                "Models/tailrotor/tailrotor.ac", "tail",
                ["Mesh1 *", "Mesh2 *", "Mesh[3-9] tailrotor*"], (0, 0, 0),
            ),
        ],
        "moves": [
            (["main/*"], "turn", "rotor-right", MAIN_ROTOR, (-1, 0, 0), [(-1.0, -1.0), (1.0, 1.0)]),
            (["main/*"], "turn", "rotor-forward", MAIN_ROTOR, (0, 1, 0), [(-1.0, 1.0), (1.0, -1.0)]),
            spun(["main/*"], "rotor", MAIN_ROTOR, (0, 0, 1)),
            spun(["tail/*", "blur"], "tail-rotor", TAIL_ROTOR, (0, 1, 0)),
        ],
        "added": [ring("blur", TAIL_ROTOR, (0, 1, 0), 0.30, 1.52)],
        "shows": [(["blur"], "power", 0.4, 9)],
        "smears": [(["blur"], ((0.06, 0.06, 0.06), smeared([TAIL_ROTOR], (0, 1, 0), 2, 0.05, 0.30)))],
        "tint": {
            (0.14, 0.14, 0.14): OLIVE,
            (0.0, 0.0, 0.0): (0.05, 0.05, 0.05),
            # The sensor windows in the nose.
            (0.498, 0.749, 1.0): (0.03, 0.045, 0.06),
            (1.0, 1.0, 1.0): (0.10, 0.10, 0.10),
            (0.78, 0.78, 0.78): (0.20, 0.21, 0.16),
            (0.8, 0.8, 0.8): (0.10, 0.10, 0.10),
        },
        "smooth": ["main/*", "tail/*", "mast/*"],
        "glass_color": (0.09, 0.115, 0.105),
        "panels": 0.8,
    },
    "seah": {
        "stem": "seah",
        "credit": [
            "Petar Jedvaj, Andy Ross, Gary Brown and others, Harrier GR3 for FlightGear, GPL version 3, reshaped here into the Sea Harrier FA2",
            PILOT,
        ],
        "mesh": "Models/Harrier-GR3.ac",
        "animations": "Models/Harrier-GR3.xml",
        "warp": seah_shape,
        "hinge": ["?Aileron", "?Flap"],
        "skins": ["Default.png"],
        "skin_files": ["Models/Liveries/Default.png"],
        "adjust": {0: seah_paint},
        "added": [
            rod(f"leg{side}", (-9.22, side * 3.38, -5.95), (-9.22, side * 3.38, -6.36), 0.075, (0.40, 0.42, 0.45))
            for side in (-1, 1)
        ],
        "shows": [(["leg*"], "gear", 0.4, 1.1)],
        "drop": ["Antenna", "Seat", "Pylon?"],
        "extra": [("Models/pilot.ac", ["Pilot", "seat"], (-18.35, 0, -6.62))],
        "moves": [
            (["?FNozzle"], "turn", "nozzle", (-12.74, 0, -6.047), (0, 1, 0), [(0.0, math.radians(-90)), (120.0, math.radians(30))]),
            (["?RNozzle"], "turn", "nozzle", (-10.763, 0, -6.129), (0, 1, 0), [(0.0, math.radians(-90)), (120.0, math.radians(30))]),
        ],
        # The source stands nose high, on compressed springs.
        "lift": [
            (["FrontTire", "Front*Strut", "FLandLight"], "gear", 0.23),
            (["MiddleTires", "MStrut", "MAxle"], "gear", -0.22),
            (["?Strut", "?DStrut", "?UStrut", "?Tire"], "gear", -0.24),
        ],
        "fit": (62, -88, 42, -21),
        "scale": 9.843,
        "glass_color": (0.42, 0.45, 0.47),
        "panels": 0.8,
    },
    "av8": {
        "stem": "av8",
        "credit": [
            "Petar Jedvaj, Andy Ross, Gary Brown and others, Harrier GR3 for FlightGear, GPL version 3, reshaped here into the AV-8B",
            PILOT,
        ],
        "mesh": "Models/Harrier-GR3.ac",
        "animations": "Models/Harrier-GR3.xml",
        "warp": av8_shape,
        "hinge": ["?Aileron", "?Flap"],
        "skins": ["Default.png"],
        "skin_files": ["Models/Liveries/Default.png"],
        "adjust": {0: av8_paint},
        "drop": ["Antenna", "Seat", "Pylon?"],
        "extra": [("Models/pilot.ac", ["Pilot", "seat"], (-18.35, 0, -6.62))],
        "added": [av8_root(1), av8_root(-1)],
        "paint": [(["root*"], (0.31, 0.33, 0.35))],
        "moves": [
            (["?FNozzle"], "turn", "nozzle", (-12.74, 0, -6.047), (0, 1, 0), [(0.0, math.radians(-90)), (120.0, math.radians(30))]),
            (["?RNozzle"], "turn", "nozzle", (-10.763, 0, -6.129), (0, 1, 0), [(0.0, math.radians(-90)), (120.0, math.radians(30))]),
        ],
        # The source stands nose high, on compressed springs.
        "lift": [
            (["FrontTire", "Front*Strut", "FLandLight"], "gear", 0.23),
            (["MiddleTires", "MStrut", "MAxle"], "gear", -0.22),
            (["?Strut", "?DStrut", "?UStrut", "?Tire"], "gear", -0.24),
        ],
        "fit": (61, -89, 49, -21),
        "scale": 9.843,
        "glass_color": (0.42, 0.45, 0.47),
        "panels": 0.8,
    },
    "a310": {
        "stem": "a310",
        "credit": [
            "SATA International Airbus A310-300 (https://skfb.ly/pMCVJ) by OUTPISTON, CC BY-NC-SA 4.0",
            "its paint names Boris Le Veve, Heiko Schmidt, Tony Fosler, Craig Ritchie (TFS A310) and Steve Tran",
            "changed: converted, wheels added, controls cut out; this model is CC BY-NC-SA 4.0 too",
        ],
        "mesh": "Models/a310.ac",
        "animations": "Models/a310.xml",
        "skins": ["tfs_a313_t.jpg"],
        # Second skins in the very place of the flaps.
        "drop": ["node6_*", "node299_*", "node302_*", "node305_*", "node308_*"],
        # The left flaps' second skin is in one piece with an engine.
        "cut": [(["node2_*"], (-1.1, -18.1, -1.5), (3.6, -3.0, 0.6))],
        "skin_files": ["Models/tfs_a313_t.jpg"],
        "fit": (87, -133, 115, -21),
        "scale": 4.921,
        # Wheels where the game has them; its own outline is a little out of proportion.
        "middle": -20.3,
        "split": [cut for cut, _ in a310_controls()],
        "added": list(a310_gear()),
        "smooth": ["main*", "nose.*"],
        "moves": [
            *(move for _, move in a310_controls()),
            (["main1.*"], "turn", "gear", (-0.55, 4.80, -1.55), (1, 0, 0), [(0, math.radians(-88)), (1, 0)]),
            (["main-1.*"], "turn", "gear", (-0.55, -4.80, -1.55), (1, 0, 0), [(0, math.radians(88)), (1, 0)]),
            (["nose.*"], "turn", "gear", (-16.76, 0, -1.9), (0, 1, 0), [(0, math.radians(95)), (1, 0)]),
        ],
        "shows": [(["main*", "nose.*"], "gear", 0.02, 1.1)],
        "panels": 0.0,
    },
    "b747": {
        "stem": "b747",
        "credit": ["Gijs de Rooy, Markus Bulik and others, 747-400 for FlightGear, GPL (version 2 text supplied)"],
        "mesh": "Models/747-400_fuselage.ac",
        "animations": "Models/747-400_fuselage.xml",
        "more": [
            ("Models/747-400_wings.ac", "Models/747-400_wings.xml"),
            ("Models/747-400_gear.ac", "Models/747-400_gear.xml"),
        ],
        "copies": [
            ("Models/GE_CF6-80C2B1F.ac", f"engine{i}", ["*"], at)
            for i, at in enumerate(((4.83, -21.23, -1.99), (-2.67, -13.46, -2.60), (-2.67, 13.46, -2.60), (4.83, 21.23, -1.99)))
        ],
        "controls": [
            (r"fdm/jsbsim/fcs/rudder-pos-rad", "rudder"),
            (r"fdm/jsbsim/fcs/elevator\[0\]/pos-rad", "elevator"),
            (r"fdm/jsbsim/fcs/aileron\[\d\]/pos-rad", "aileron"),
            (r"fdm/jsbsim/fcs/spoiler\[\d+\]/pos-deg", "brake"),
            (r"fdm/jsbsim/fcs/flap-pos-norm", "flaps"),
        ],
        # Published in radians and degrees: the share is the largest deflection.
        "travel": {"rudder": 0.40, "elevator": 0.35, "aileron": 0.35, "brake": 45},
        "skins": [
            "BOE.png", "747-400_misc.png", "747-400_engine.png",
            "747-400_wingtop.png", "747-400_wingbottom.png",
        ],
        "skin_files": [
            "Models/BOE.png", "Models/747-400_misc.png", "Models/747-400_engine.png",
            "Models/747-400_wingtop.png", "Models/747-400_wingbottom.png",
        ],
        "adjust": {4: b747_wing},
        "fit": (151, -197, 157, -30),
        "scale": 4.921,
        # Everything inside: cabin, lavatories, flight deck seats and panels.
        "drop": ["cockpitdoor", "lav?door*", "*iper*", "enginefire*", "fueldump*"],
        "paint": [
            (["GearNoseWheels*", "?lg.??"], (0.09, 0.09, 0.10)),
            (["Gear*", "?lg_*_main*", "?lg_*_strut*", "?lg_*_poly*"], (0.62, 0.63, 0.65)),
            (["engine_chrome"], (0.70, 0.71, 0.73)),
        ],
        "glass_color": (0.06, 0.07, 0.08),
        "panels": 0.25,
    },
    "ac130": {
        **C130,
        "stem": "ac130",
        "credit": [C130_CREDIT],
        "fit": (62, -94, 99, -20),
        "scale": 4.921,
        "middle": -12.3,
        "adjust": {0: ac130_paint, 1: dark_blades},
        "added": [*C130["added"], *ac130_guns()],
        "moves": [
            *C130["moves"],
            *(m for i, at in enumerate(AC130_GUNS) for m in gun_moves([f"gun{i}"], i, at)),
        ],
        "panels": 0.5,
    },
    "c130": {
        **C130,
        "stem": "c130",
        "credit": [C130_CREDIT],
        "fit": (68, -76, 99, -21),
        "scale": 4.921,
        "adjust": {0: green_c130_paint, 1: dark_blades},
        "panels": 0.5,
    },
    "ch47": {
        "stem": "ch47",
        "credit": ["Melchior Franz, Maik Justus, Syd Adams, AndersG, CH-47 for FlightGear, GPL (no text supplied)", PILOT],
        "mesh": "Models/ch47.ac",
        "animations": "Models/CH47.xml",
        "skins": ["paint1.png"],
        "skin_files": ["Models/paint2.png"],
        "adjust": {0: ch47_paint},
        "fit": (135, -113, 68, -29),
        "scale": 9.843,
        "middle": 12.0,
        # The instrument panels: too small to see through the windows.
        "drop": [
            "CDU.screen", "Cube.002", "Ebrake.lever", "FirePull", "LHpanel", "RHpanel*", "OHpanel",
            "RadAlt*", "Sphere*", "canted.panel", "center.panel", "toggle*",
        ],
        "extra": crew(-9.0, 0.53, -1.02),
        "paint": [
            (["Cockpit", "Panel", "glareshield"], (0.10, 0.10, 0.10)),
            (["Lengine.002"], (0.24, 0.23, 0.22)),
        ],
        "moves": [
            spun(["Hub1", "Blade.1?", "pitchlink.1?"], "rotor", (-5.782, 0, 2.438), (0, 0, 1)),
            spun(["Hub2", "Blade.2?", "pitchlink.2?"], "rotor", (6.045, 0, 3.496), (0, 0, -1)),
        ],
        "smooth": ["Blade*", "*tire*"],
        "glass_color": (0.07, 0.08, 0.08),
        "panels": 0.5,
    },
    "e2c": {
        "stem": "e2c",
        "credit": ["Alexis Bory, E-2C for FlightGear, GPL version 2", PILOT],
        "mesh": "Models/E-2C-model.ac",
        "animations": "Models/E-2C-Hawkeye.xml",
        "skins": ["E-2C-texture-1.png", "E-2C-texture-2.png"],
        "skin_files": ["Models/E-2C-texture-1.png", "Models/E-2C-texture-2.png"],
        "fit": (38, -45, 60, -14),
        "scale": 4.921,
        "drop": [
            "Prplr-disk-?", "cylinder",
            # Bolts, cables and rods of the gear, too small to see.
            "UC-N-detail*", "UC-*Spring", "UC-*Cable", "UC-*Crank", "UC-*RotationRod*", "UC-NWowCisors*",
            "UC-N-steering*", "UC-*Gimbal", "UC-NAft*", "UC-NDownLockGear", "UC-*WowCisors*", "windshield-wiper*",
            "AXIS-*",
        ],
        "extra": [(name, ["Pilot"], at) for name, _, at in crew(-10.1, 0.42, -1.72)],
        "moves": [
            *(
                spun([f"Prplr-{n}", f"blur{n}", f"tips{n}"], "propeller", at, (-1, 0, 0))
                for n, at in zip("LR", HAWKEYE_PROPS)
            ),
            spun(["Rotodome"], "radar", (1.069, 0, 2.36), (0.0188, 0, 1)),
        ],
        "shows": [(["blade-*"], "power", 0, 0.5), (["blur?", "tips?"], "power", 0.5, 2)],
        "smears": [
            (["blur?"], ((0.10, 0.10, 0.11), smeared(HAWKEYE_PROPS, (-1, 0, 0), 4, 0.10, 0.50))),
            (["tips?"], ((0.60, 0.55, 0.52), smeared(HAWKEYE_PROPS, (-1, 0, 0), 4, 0.10, 0.45))),
        ],
        "added": [
            r
            for n, at in zip("LR", HAWKEYE_PROPS)
            for r in (ring(f"blur{n}", at, (-1, 0, 0), 0.40, 2.0), ring(f"tips{n}", at, (-1, 0, 0), 2.0, 2.10))
        ],
        "glass_color": (0.09, 0.09, 0.08),
        "panels": 0.7,
    },
    "awacs": {
        "stem": "awacs",
        "credit": ["Innis Cunningham, Vivian Meazza, David Culp and Julien Pierru, E-3B for FlightGear, GPL (no text supplied)", PILOT],
        "mesh": "Models/E3B.ac",
        "animations": "Models/E3B.xml",
        "skins": ["E3-1.rgb", "E3-2.rgb", "radome.rgb"],
        "skin_files": ["Models/E3-1.rgb", "Models/E3-2.rgb", "Models/radome.rgb"],
        "fit": (103, -125, 109, -19),
        "scale": 4.921,
        "drop": [
            "console?", "screen*", "fuselage-inner", "fuselage-floor", "aft-bulkhead", "disk",
        ],
        "extra": crew(-21.1, 0.50, -0.35),
        "moves": [spun(["Radome"], "radar", (10.02, 0.05, 6.85), (0, 0, 1))],
        "adjust": {0: sentry_roof, 1: sentry_paint, 2: sentry_dish},
        "paint": [
            (
                [
                    "nose", "lw?", "rw?", "?h?bail", "?h?bflap", "?hsp?", "?hfiletflap", "?hwingtip", "wingtiprh",
                    "?helevator", "panel*", "vertstab-c", "rudder", "leflap", "rhleflap", "*leslat",
                ],
                tuple(v / 255 for v in SENTRY_GREY),
            ),
        ],
        "glass": ["window*", "?eyebrow-window"],
        "glass_color": (0.05, 0.06, 0.07),
        "panels": 0.5,
    },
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
    "f35a": {**F35, "stem": "f35a", "without": ["nozzle"]},
    "f35b": {**F35, "stem": "f35b", "skin_files": f35_skins("VM11")},
    "f35c": {
        **F35,
        "stem": "f35c",
        "skin_files": f35_skins("VX9"),
        "adjust": {0: navy_grey},
        "without": ["nozzle"],
        "warp": f35c_shape,
        "fit": (76, -78, 64.5, -13),
    },
    "sr71": {
        "stem": "sr71",
        "credit": ["Emmanuel Baranger, SR-71 for FlightGear, GPL (version 2 text supplied)", PILOT],
        "mesh": "Models/sr71.ac",
        "animations": "Models/sr71.xml",
        "skins": ["texture.png"],
        "skin_files": ["Models/texture.png"],
        "fit": (150, -160, 83.3, -30),
        "scale": 9.843,
        "drop": ["HDR*", "parachute"],
        "extra": [one_pilot(-13.0, -1.75)],
        "glass": ["vitre*"],
        "glass_color": (0.16, 0.18, 0.18),
        "panels": 0.2,
    },
}
