#!/usr/bin/env python3
"""Generate the detailed F-22A exterior (original work, standard library only).

Units are the game's F-22 source units: 3 per foot, x right, y forward, z up.
usage: make_f22.py OUTPUT_DIRECTORY
Writes f22.hdm (mesh, text) and f22.ppm (skin, RGB).
"""
import math, os, random, sys

S = 5                       # skin pixels per unit
TW, TH = 2048, 1024
Y0 = 119                    # y of the skin's top row
TOP, BOT = 320, 960         # skin column of x = 0 in the top and bottom views
RIGHT, LEFT = 1530, 1790    # skin column of z = 0 in the side views


def lerp(a, b, t): return a + (b - a) * t
def mix(p, q, t): return tuple(lerp(a, b, t) for a, b in zip(p, q))
def sub(a, b): return [a[i] - b[i] for i in range(3)]
def cross(a, b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def unit(a):
    n = math.sqrt(dot(a, a))
    return [v / n for v in a] if n > 1e-9 else [0., 0., 0.]


def smooth(points, n, closed_ends=True):
    """Catmull-Rom through equal-length tuples, n samples per span."""
    out = []
    for i in range(len(points) - 1):
        p = [points[max(i-1, 0)], points[i], points[i+1], points[min(i+2, len(points)-1)]]
        for k in range(n):
            t = k / n
            out.append(tuple(0.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3)
                             for a, b, c, d in zip(*p)))
    out.append(tuple(points[-1]))
    return out


class Mesh:
    def __init__(self):
        self.tris = []      # part, three points, view, crease degrees
        self.joints = []

    def tri(self, part, a, b, c, view=None, crease=32, out=None):
        if out and dot(cross(sub(c, a), sub(b, a)), out) < 0: b, c = c, b
        if dot(cross(sub(b, a), sub(c, a)), cross(sub(b, a), sub(c, a))) > 1e-9:
            self.tris.append((part, (a, c, b), view, crease))

    def quad(self, part, a, b, c, d, **k):
        self.tri(part, a, b, c, **k)
        self.tri(part, a, c, d, **k)

    def grid(self, part, rows, both=True, flip=False, **k):
        """Rows run aft, columns run so that the outside is seen winding right."""
        for r, s in zip(rows, rows[1:]):
            for i in range(len(r) - 1):
                q = [r[i], r[i+1], s[i+1], s[i]]
                if flip: q.reverse()
                self.quad(part.replace('*', 'r'), *q, **k)
                if both:
                    m = [(-p[0], p[1], p[2]) for p in reversed(q)]
                    if k.get('out'): self.quad(part.replace('*', 'l'), *m, **{**k, 'out': (-k['out'][0], *k['out'][1:])})
                    else: self.quad(part.replace('*', 'l'), *m, **k)


M = Mesh()

# ---- forebody: chined diamond blending into the spine -----------------------
# y, bottom z, chine x, chine z, top z
FORE = [(117.0, -1.05, 0.05, -1.0, -0.95), (114, -2.0, 1.3, -.95, .15), (109, -3.3, 2.7, -.7, 1.6),
        (102, -4.7, 4.3, -.35, 3.3), (94, -5.9, 5.8, 0., 4.9), (86, -6.7, 7.2, .3, 6.2),
        (78, -7.3, 8.3, .6, 7.3), (70, -7.7, 9.1, .8, 8.3), (62, -8.0, 9.6, 1., 9.6),
        (54, -8.1, 9.8, 1.2, 11.0), (44, -8.1, 9.8, 1.6, 10.6), (36, -8.0, 9.6, 2., 9.0)]
rows_low, rows_up = [], []
for y, zb, xc, zc, zt in smooth(FORE, 4):
    low, up = [], []
    for k in range(9):
        a = k / 8 * math.pi / 2
        low.append((xc * math.sin(a) ** .92, y, zc + (zb - zc) * math.cos(a) ** 1.25))
        up.append((xc * math.cos(a) ** 1.12, y, zc + (zt - zc) * math.sin(a) ** 1.2))
    rows_low.append(low); rows_up.append(up)
M.grid('body', rows_low, flip=True)
M.grid('body', rows_up, flip=True)

# ---- centre and aft fuselage ------------------------------------------------
# y, bottom z, bottom corner x, edge x, edge z, then four top points
MAIN = [
    (50, -8.2, 8.8, 17.9, 1.0, 14.0, 2.3, 9.0, 5.2, 4.6, 9.0, 11.4),
    (38, -8.3, 9.2, 18.2, 1.0, 14.2, 2.9, 9.2, 5.1, 4.8, 8.0, 9.9),
    (22, -8.3, 9.4, 18.4, 1.0, 14.6, 3.2, 9.8, 5.0, 5.0, 6.9, 8.2),
    (4, -8.3, 9.6, 18.5, 1.0, 14.8, 3.5, 10.0, 4.9, 5.0, 6.1, 6.9),
    (-12, -8.3, 9.8, 18.6, 1.0, 14.8, 3.6, 10.0, 4.7, 5.0, 5.4, 5.7),
    (-26, -7.7, 10.2, 18.6, .9, 14.4, 3.2, 9.8, 4.2, 5.0, 4.4, 4.2),
    (-36, -5.4, 11.6, 18.6, .8, 14.0, 2.8, 9.6, 3.6, 5.0, 3.6, 2.9),
    (-45, -2.7, 12.6, 18.5, .7, 13.6, 2.3, 9.6, 2.8, 5.0, 2.7, 1.7)]
low, side, up = [], [], []
for y, zb, xb, xe, ze, x1, z1, x2, z2, x3, z3, zt in smooth(MAIN, 5):
    low.append([(xb * k / 5, y, zb) for k in range(6)])
    # A faceted lower corner with a small radius, then the flat nacelle side.
    side.append([(xb, y, zb), (xb + (xe-xb)*.10, y, zb + (ze-zb)*.05),
                 (lerp(xb, xe, .4), y, lerp(zb, ze, .36)), (lerp(xb, xe, .72), y, lerp(zb, ze, .70)),
                 (xe, y, ze)])
    up.append([(p[0], y, p[1]) for p in
               smooth([(xe, ze), (x1, z1), (x2, z2), (x3, z3), (0, zt)], 3)])

# Main bay doors are cut from the flat belly: rows between the bay ends.
BAY_AFT, BAY_FORE, HINGE, KEEL = -23.5, 50, 7.4, 1.0
ys = [r[0][1] for r in low]
flat = [(y, r[0][2]) for y, r in zip(ys, low)]
def belly(y):
    for (a, za), (b, zb) in zip(flat, flat[1:]):
        if b <= y <= a: return lerp(za, zb, (a - y) / (a - b))
    return flat[-1][1]
bay_rows = [BAY_FORE - (BAY_FORE - BAY_AFT) * k / 14 for k in range(15)]
def corner(y):
    for a, b in zip(low, low[1:]):
        if b[0][1] <= y <= a[0][1]:
            return lerp(a[-1][0], b[-1][0], (a[0][1] - y) / (a[0][1] - b[0][1]))
    return low[-1][-1][0]
M.grid('body', [[(0, y, belly(y)), (KEEL, y, belly(y))] for y in bay_rows], flip=True)
M.grid('body', [[(HINGE, y, belly(y)), (corner(y), y, belly(y))] for y in bay_rows], flip=True)
MID = (KEEL + HINGE) / 2
M.grid('bay_in_*', [[(KEEL, y, belly(y)), (MID, y, belly(y))] for y in bay_rows], flip=True)
M.grid('bay_out_*', [[(MID, y, belly(y)), (HINGE, y, belly(y))] for y in bay_rows], flip=True)
aft_rows = [BAY_AFT] + [y for y in ys if y < BAY_AFT]
M.grid('body', [[(corner(y) * k / 5, y, belly(y)) for k in range(6)] for y in aft_rows], flip=True)
# Bay interior.
roof = -1.5
M.grid('bay_roof', [[(KEEL, y, roof), (HINGE, y, roof)] for y in (BAY_FORE, BAY_AFT)], out=(0, 0, -1), view='dark')
for x, d in ((KEEL, 1), (HINGE, -1)):
    M.grid('bay_roof', [[(x, y, roof), (x, y, -8.2)] for y in (BAY_FORE, BAY_AFT)], out=(d, 0, 0), view='dark')
for y, d in ((BAY_FORE, -1), (BAY_AFT, 1)):
    M.grid('bay_roof', [[(KEEL, y, z), (HINGE, y, z)] for z in (roof, -8.2)], out=(0, d, 0), view='dark')
M.grid('body', side, flip=True)
M.grid('body', up, flip=True)

# ---- caret intakes ----------------------------------------------------------
lip = [(2.6, 55.5, -8.2), (8.8, 55.5, -8.2), (9.7, 56.2, -7.7), (12.5, 58.2, -4.7),
       (15.4, 60.4, -1.7), (17.6, 62.0, 1.0), (9.2, 57.2, 2.8)]
back = [(2.6, 50, -8.2), (8.8, 50, -8.2), side[0][1], side[0][2], side[0][3], side[0][4], (9.9, 50, 1.0)]
M.grid('body', [lip[:6], back[:6]], flip=True)
M.grid('body', [[lip[5], mix(lip[5], lip[6], .5), lip[6]],
                [up[0][0], (14.0, 50, 2.3), (9.0, 50, 5.2)]], flip=True, crease=60)
ring = lip + [lip[0]]
cx, cy, cz = 9.0, 57, -3.4
inner = [(lerp(cx, p[0], .90), p[1] - .25, lerp(cz, p[2], .90)) for p in ring]
deep = [(lerp(cx, p[0], .74) - 1.2, 41, lerp(cz, p[2], .74)) for p in ring]
M.grid('body', [ring, inner], view='edge')
M.grid('body', [inner, deep], view='duct')
for a, b in zip(deep, deep[1:]):
    M.tri('body', a, b, (cx - 1.2, 41, cz), view='black', out=(0, 1, 0))
    M.tri('body', *[(-p[0], p[1], p[2]) for p in (a, b, (cx - 1.2, 41, cz))], view='black', out=(0, 1, 0))

# ---- lifting surfaces -------------------------------------------------------
def profile(t):
    """Half thickness of a thin supersonic section, 1 at its thickest."""
    return (4 * t * (1 - t)) ** .72 * (1.12 - .24 * t) if 0 < t < 1 else 0.

def panel(part, stations, point, ranges, cut=(), **k):
    """Closed skin over spanwise stations between two chord fractions."""
    for sign in (1, -1):
        rows = []
        for s in stations:
            a, b = ranges(s)
            rows.append([point(s, lerp(a, b, j / 8), sign) for j in range(9)])
        M.grid(part, rows, flip=sign > 0, **k)
    for end in (0, 1):
        if end in cut:
            M.grid(part, [[point(s, ranges(s)[end], g) for s in stations] for g in (1, -1)], out=(0, 1 - 2 * end, 0), **k)
    way = sub(point(stations[-1], .5, 0), point(stations[0], .5, 0))
    for s, d in ((stations[0], -1), (stations[-1], 1)):
        a, b = ranges(s)
        M.grid(part, [[point(s, lerp(a, b, j / 8), g) for j in range(9)] for g in (1, -1)], out=[d * v for v in way], **k)

def interp(table, x):
    for (a, u), (b, v) in zip(table, table[1:]):
        if x <= b: return lerp(u, v, (x - a) / (b - a))
    return table[-1][1]
LE = [(17, 36.5), (18.5, 34.6), (63, -10.0)]
TE = [(17, -32.0), (24, -38.0), (59, -27.6), (63, -23.8)]
HG = [(17, -25.5), (24, -24.6), (42, -20.8), (59, -24.2), (63, -23.0)]
def wing(x, t, sign):
    a, b = interp(LE, x), interp(TE, x)
    half = lerp(1.75, .32, (x - 17) / 46)
    drop = -1.5 * ((x - 17) / 46) + (.25 if t < .0 else 0)
    return (x, lerp(a, b, t), 1.0 + drop + sign * half * profile(t))
def hinge(x): return (interp(LE, x) - interp(HG, x)) / (interp(LE, x) - interp(TE, x))
span = lambda a, b, n: [lerp(a, b, k / n) for k in range(n + 1)]
panel('body', [17, 18.5, 21, 24] + span(28, 42, 4) + span(46, 58.6, 4), wing, lambda x: (0, hinge(x) - .002), cut=(1,))
panel('body', span(58.6, 62.6, 3) + [63], wing, lambda x: (0, 1))
panel('flap_*', [18.9, 21, 24] + span(28, 41.94, 4), wing, lambda x: (hinge(x) + .002, 1), cut=(0,))
panel('aileron_*', span(42.06, 58.5, 5), wing, lambda x: (hinge(x) + .002, 1), cut=(0,))

STL = [(17.5, -31.5), (47, -56.2)]
STT = [(17.5, -69.5), (20, -71.2), (47, -61.6)]
def stab(x, t, sign):
    half = lerp(1.05, .22, (x - 17.5) / 29.5)
    return (x, lerp(interp(STL, x), interp(STT, x), t), .7 + sign * half * profile(t))
panel('tail_*', [18.7, 20] + span(23, 47, 6), stab, lambda x: (0, 1))

def fin(h, t, sign):
    """h is 0 at the root and 1 at the tip; the fin leans out 27 degrees."""
    a, b = lerp(-9.0, -24.5, h), lerp(-52.5, -37.0, h)
    if h > .88: a -= (h - .88) * 22                      # raked tip
    y, z = lerp(a, b, t), lerp(2.0, 35.5, h)
    half = lerp(1.15, .3, h) * profile(t) * sign
    return (13.0 + (z - 2) * .5 - half * .89, y, z + half * .45)
rud = lambda h: lerp(.66, .60, h)
levels = span(0, .80, 6)
panel('body', levels, fin, lambda h: (0, rud(h) - .005), cut=(1,), view='fin')
panel('body', [.80, .88, 1], fin, lambda h: (0, 1), view='fin')
panel('body', [0, .07], fin, lambda h: (rud(h) - .005, 1), view='fin')
panel('rudder_*', span(.072, .798, 5), fin, lambda h: (rud(h) + .005, 1), cut=(0,), view='fin')

# ---- tail booms and thrust-vectoring nozzles --------------------------------
BOOM = [(-43, 13.0, 18.6, -2.8, 2.4), (-50, 13.5, 18.6, -1.6, 2.1), (-58, 14.6, 18.5, -.6, 1.7), (-64, 16.4, 18.3, .2, 1.1)]
rows = []
for y, x0, x1, z0, z1 in smooth(BOOM, 3):
    rows.append([(x0, y, z0), (x1, y, lerp(z0, z1, .45)), (x1, y, lerp(z0, z1, .75)), (x0, y, z1), (x0, y, z0)])
M.grid('body', rows, flip=True)
M.tri('body', *rows[-1][:3]); M.tri('body', rows[-1][0], rows[-1][2], rows[-1][3])
for p in ((0, 1, 2), (0, 2, 3)):
    M.tri('body', *[(-rows[-1][i][0], rows[-1][i][1], rows[-1][i][2]) for i in reversed(p)])
for sign in (1, -1):
    outer, lining = [], []
    for f in (0, .35, .7, 1):
        o, l = [], []
        for k in range(9):
            u = k / 8
            tooth = 5.2 * (1 - abs(2 * u - 1))           # chevron trailing edge
            y = -45 - f * (3.6 + tooth)
            z = lerp(2.55 if sign > 0 else 2.65, .95, f ** 1.2) * sign
            o.append((lerp(.7, 12.9, u), y, z))
            l.append((lerp(.9, 12.7, u), y + .05, z - sign * lerp(.55, .06, f)))
        outer.append(o); lining.append(l)
    M.grid('nozzle_*', outer, flip=sign < 0, view='nozzle')
    M.grid('nozzle_*', lining, flip=sign > 0, view='duct')
for x, d in ((.7, -1), (12.9, 1)):
    M.grid('nozzle_*', [[(x, -45, 2.55), (x, -45, -2.65)], [(x, -48.6, 1.0), (x, -48.6, -1.0)]], out=(d, 0, 0), view='nozzle')
AFT_X = [0, 2.5, 5, 7.3, 9.6, 12.5]
def interp_top(x):
    pts = sorted((p[0], p[2]) for p in up[-1])
    return interp(pts, x)
M.grid('body', [[(.7, -45.2, 2.5), (12.9, -45.2, 2.5)], [(.7, -45.2, -2.6), (12.9, -45.2, -2.6)]], out=(0, -1, 0), view='black')
# Close the aft end of the body around the nozzles.
M.grid('body', [[(x, -45, interp_top(x)) for x in AFT_X], [(x, -45, -2.7) for x in AFT_X]], out=(0, -1, 0), view='black')

# ---- canopy, seat and pilot -------------------------------------------------
CAN = [(84.5, .3, 6.5, 6.7), (81, 2.3, 6.2, 8.7), (76, 3.8, 6.2, 11.6), (70, 4.7, 6.5, 14.0), (64, 5.0, 6.9, 15.1),
       (58, 4.8, 7.6, 15.0), (52, 4.2, 8.6, 14.0), (46, 3.2, 9.6, 12.4), (41, 1.4, 9.9, 10.7)]
def skin_height(x, y):
    """The body's upper surface over a point, from the forebody and spine."""
    best = -99.
    for sheet in (rows_up, up):
        for a, b in zip(sheet, sheet[1:]):
            if b[0][1] <= y <= a[0][1]:
                t = (a[0][1] - y) / (a[0][1] - b[0][1])
                za, zb_ = (interp(sorted((p[0], p[2]) for p in r), x) for r in (a, b))
                best = max(best, lerp(za, zb_, t))
    return best
rows, sill = [], []
for y, w, _, zt in smooth(CAN, 6):
    # The glass stands in a raised sill, so its edge is clean at any angle.
    zb = min(skin_height(w, y) + .35, zt - .1)
    sill.append([(w - .15, y, zb - 1.2), (w - .15, y, zb + .12), (w + .2, y, zb + .1),
                 (w + .75, y, skin_height(w + .75, y) - .12)])
    rows.append([(w * math.cos(k / 8 * math.pi / 2) ** .85, y, zb + (zt - zb) * math.sin(k / 8 * math.pi / 2)) for k in range(9)])
M.grid('canopy', rows, flip=True)
M.grid('body', [list(reversed(r)) for r in sill], flip=True, view='edge', crease=50)
for end, d in ((sill[0], 1), (sill[-1], -1)):
    M.grid('body', [end, [(0, *p[1:]) for p in end]], out=(0, d, .5), view='edge')
def ball(part, c, r, view):
    rr = [[(c[0] + r[0]*math.sin(a)*math.cos(b), c[1] + r[1]*math.sin(a)*math.sin(b), c[2] + r[2]*math.cos(a))
           for b in [math.pi * 2 * j / 10 for j in range(11)]] for a in [math.pi * i / 6 for i in range(7)]]
    M.grid(part, rr, both=False, view=view, crease=80)
def box(part, a, b, view):
    p = [(x, y, z) for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])]
    for q in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        M.quad(part, *[p[i] for i in q], view=view)
box('body', (-1.9, 59.2, 7.5), (1.9, 60.8, 13.2), 'black')
box('body', (-1.8, 60.8, 7.5), (1.8, 64.2, 10.3), 'suit')
box('body', (-2.2, 72.5, 7.0), (2.2, 75.0, 9.6), 'black')
ball('body', (0, 62.2, 12.5), (1.05, 1.15, 1.2), 'helmet')

# Joints: pivot, axis, then channel=radians pairs. The left side mirrors it.
def joint(name, pivot, axis, *drive):
    M.joints.append((name + '_r', pivot, unit(axis), drive))
    M.joints.append((name + '_l', (-pivot[0], pivot[1], pivot[2]), unit((axis[0], -axis[1], -axis[2])),
                     tuple((c, -v if c in ('aileron',) else v) for c, v in drive)))
joint('flap', (30, -23.3, .5), (18, 3.8, -.6), ('flaps', .4))
joint('aileron', (50, -22.5, -.1), (17, -3.4, -.5), ('aileron', -.2))
joint('tail', (18, -48, .7), (1, 0, 0), ('elevator', -.3), ('aileron', -.1))
joint('nozzle', (7, -45, 0), (1, 0, 0), ('elevator', -.12))
top, bottom = fin(.8, rud(.8), 1), fin(0, rud(0), 1)
M.joints.append(('rudder_r', bottom, unit(sub(top, bottom)), (('rudder', .35),)))
mir = lambda p: (-p[0], p[1], p[2])
M.joints.append(('rudder_l', mir(bottom), unit(sub(mir(top), mir(bottom))), (('rudder', .35),)))
zb = belly(20)
joint('bay_out', (HINGE, 0, zb), (0, 1, 0), ('bay', -1.55))
joint('bay_in', (KEEL, 0, zb), (0, 1, 0), ('bay', 1.55))
# The mirrored axis already reverses the left doors.

# ---- skin -------------------------------------------------------------------
random.seed(22)       # the same skin every time
LIGHT, DARK = (142, 142, 142), (106, 106, 106)  # near the game palette's greys
px = [[LIGHT] * TW for _ in range(TH)]
def put(c, r, rgb, a=1.):
    c, r = int(c), int(r)
    if 0 <= c < TW and 0 <= r < TH: px[r][c] = mix(px[r][c], rgb, a)
def stroke(p, q, rgb, a=.55):
    n = int(max(abs(p[0]-q[0]), abs(p[1]-q[1]))) + 1
    for k in range(n + 1):
        put(lerp(p[0], q[0], k / n), lerp(p[1], q[1], k / n), rgb, a)
def row(y): return (Y0 - y) * S
def plan(pts, views=(TOP, BOT), a=.5, rgb=(84, 88, 94)):
    for v in views:
        for m in (1, -1):
            for p, q in zip(pts, pts[1:]):
                stroke((v + m * p[0] * S, row(p[1])), (v + m * q[0] * S, row(q[1])), rgb, a)
def saw(x0, x1, y, n=5, d=1.6, **k):
    plan([(lerp(x0, x1, i / (2 * n)), y - (d if i % 2 else 0)) for i in range(2 * n + 1)], **k)

# Two-tone disruptive grey: soft-edged dark patches on a lighter base.
def blob(cx, cy, rx, ry, turn=0.):
    c, s = math.cos(turn), math.sin(turn)
    ph = [random.uniform(0, 6.28) for _ in range(3)]
    R = int(max(rx, ry) * 1.35)
    for r in range(max(0, int(cy - R)), min(TH, int(cy + R))):
        for q in range(max(0, int(cx - R)), min(TW, int(cx + R))):
            dx, dy = q - cx, r - cy
            u, v = (dx * c + dy * s) / rx, (-dx * s + dy * c) / ry
            ang = math.atan2(v, u)
            edge = 1 + .12 * math.sin(3 * ang + ph[0]) + .08 * math.sin(5 * ang + ph[1])
            t = (edge - math.hypot(u, v)) / .13
            if t > 0: px[r][q] = mix(px[r][q], DARK, min(1, t) * .92)
for m in (1, -1):
    for x, y, rx, ry, t in ((36, -8, 15, 9, .7), (24, 20, 7, 14, .3), (52, -18, 7, 6, .4), (31, -52, 11, 7, .5), (11, -32, 9, 11, 0)):
        blob(TOP + m * x * S, row(y), rx * S, ry * S, m * t)
blob(TOP, row(18), 9 * S, 17 * S)
for v in (RIGHT, LEFT):
    for y, z, ry, rz in ((22, -3, 15, 6), (-25, 25, 7, 9), (-43, 10, 9, 7)):
        blob(v + z * S, row(y), rz * S, ry * S)

# Lighter radar-absorbent edge bands, panel joints, bays and access doors.
band = (150, 150, 150)
for off in range(0, 9):
    e = off / S
    plan([(18.5, 34.6 - e*1.5), (63, -10 - e*1.5)], a=.75, rgb=band)
    plan([(17.5, -31.5 - e*1.5), (47, -56.2 - e*1.5)], a=.75, rgb=band)
    plan([(24, -38 + e), (59, -27.6 + e)], a=.6, rgb=band)
plan([(18.5, 28), (59, -13), (59, -24)]); plan([(24, 22), (24, -24)]); plan([(42, 5), (42, -21)])
plan([(33, 12), (33, -22)], a=.3); plan([(18.6, 5), (46, -9)], a=.3); plan([(18.6, -10), (55, -17)], a=.3)
plan([(17, -25.5), (24, -24.6), (42, -20.8), (59, -24.2)], a=.85)
plan([(21, -44), (40, -58)], a=.35)
for y in (108, 30, -14): saw(0, 9.5, y, 3, 2, a=.35)
for y in (30, -14): saw(9.5, 18.3, y, 3, 2, a=.35)
plan([(9.5, 48), (9.7, 6), (10, -44)], a=.4); plan([(4.2, 40), (4.2, -43)], a=.3)
plan([(3, 20), (7, 20), (7, 12), (3, 12), (3, 20)], (TOP,), a=.5)
for x in (KEEL, MID, HINGE): plan([(x, BAY_FORE), (x, BAY_AFT)], (BOT,), a=.85)
saw(KEEL, HINGE, BAY_FORE, 3, a=.8, views=(BOT,)); saw(KEEL, HINGE, BAY_AFT + 1.6, 3, a=.8, views=(BOT,))
plan([(11, 6), (17, 6), (17, -12), (11, -12), (11, 6)], (BOT,), a=.7)      # main gear doors
plan([(0, 78), (2.6, 76), (2.6, 60), (0, 58)], (BOT,), a=.7)
for v in (RIGHT, LEFT):
    side_line = lambda pts, a=.5: [stroke((v + p[1]*S, row(p[0])), (v + q[1]*S, row(q[0])), (84, 88, 94), a) for p, q in zip(pts, pts[1:])]
    side_line([(108, -4), (109.6, -1), (108, 2)], .7); side_line([(86, -7), (87.6, 0), (86, 6)])
    side_line([(46, -7), (46, -3), (-18, -3), (-18, -7)], .6)               # side bay door
    side_line([(-13, 6), (-26, 32)], .3); side_line([(-37.7, 3), (-32, 29)], .85); side_line([(-24, 29), (-37, 29)], .6)
    for k in range(9): stroke((v + (2 + k*3.7)*S, row(-10.4 - k*1.72)), (v + (5.7 + k*3.7)*S, row(-12.1 - k*1.72)), band, .8)

# Dark cockpit tub under the canopy.
for r in range(int(row(84)), int(row(41))):
    y = Y0 - r / S
    w = next((lerp(a[1], b[1], (a[0]-y)/(a[0]-b[0])) for a, b in zip(CAN, CAN[1:]) if b[0] <= y <= a[0]), 0) * S
    for q in range(int(TOP - w), int(TOP + w) + 1): px[r][q] = (38, 40, 44)

# National insignia: upper left and lower right wing, both nacelles.
def star(cx, cy, r, turn=0., mirror=1):
    ink = (70, 74, 80)
    def inside(u, v):
        a, d = math.atan2(u, v) % (2*math.pi/5), math.hypot(u, v)
        a = min(a, 2*math.pi/5 - a)
        return d * math.sin(a + math.radians(18)) < r * math.sin(math.radians(18)) if d < r else False
    for i in range(int(-2.2*r), int(2.2*r) + 1):
        for j in range(int(-1.2*r), int(1.2*r) + 1):
            u, v = i, j
            d = math.hypot(u, v)
            bar = abs(v) < r * .32 and abs(u) < r * 1.95
            rim = bar and (abs(v) > r * .22 or abs(u) > r * 1.85 or abs(v) < r * .06)
            if d < r * 1.06 and not inside(u, -v) or d >= r * 1.06 and rim:
                c, s = math.cos(turn), math.sin(turn)
                put(cx + (u*c - v*s) * mirror, cy + u*s + v*c, ink, .8)
star(TOP - 40*S, row(-2), 4.0*S)
star(BOT - 40*S, row(-2), 4.0*S)
star(RIGHT - 2.0*S, row(34), 2.1*S, math.pi/2)
star(LEFT - 2.0*S, row(34), 2.1*S, math.pi/2)

LET = {'A': ['01110', '10001', '10001', '11111', '10001', '10001', '10001'], 'F': ['11111', '10000', '10000', '11110', '10000', '10000', '10000'],
       'T': ['11111'] + ['00100'] * 6, '0': ['01110', '10001', '10001', '10001', '10001', '10001', '01110'],
       '2': ['01110', '10001', '00001', '00110', '01000', '10000', '11111'], '4': ['00010', '00110', '01010', '10010', '11111', '00010', '00010']}
def text(word, v, y, z, size, forward):
    """Side-view lettering read with up = +z; forward is the reading direction in y."""
    for n, ch in enumerate(word):
        for j, bits in enumerate(LET[ch]):
            for i, bit in enumerate(bits):
                if bit == '1':
                    for p in range(int(size*S) + 1):
                        for q in range(int(size*S) + 1):
                            yy = y + forward * ((n * 6 + i) * size + p / S)
                            put(v + (z - j * size) * S - q, row(yy), (62, 66, 72), .85)
text('AF', RIGHT, -33.6, 17, .75, 1); text('AF', LEFT, -25.3, 17, .75, -1)
text('4022', RIGHT, -34.6, 9.5, .42, 1); text('4022', LEFT, -24.9, 9.5, .42, -1)

# Solid material swatches in the unused right-hand columns.
SWATCH = {'dark': (170, 172, 170), 'black': (22, 22, 24), 'duct': (58, 60, 64), 'edge': (150, 153, 156),
          'nozzle': (92, 90, 88), 'suit': (72, 78, 66), 'helmet': (150, 152, 154), 'glass': (52, 46, 34)}
for i, rgb in enumerate(SWATCH.values()):
    for r in range(i * 32, i * 32 + 32):
        for c in range(TW - 40, TW): px[r][c] = rgb
def uv(part, p, n, view):
    if part == 'canopy': view = 'glass'
    if view in SWATCH: return (TW - 20, list(SWATCH).index(view) * 32 + 16)
    if view == 'fin' or abs(n[2]) < .5:
        return ((RIGHT if (n[0] if abs(n[0]) > .05 else p[0]) > 0 else LEFT) + p[2] * S, row(p[1]))
    return ((TOP if n[2] > 0 else BOT) + p[0] * S, row(p[1]))

# ---- write ------------------------------------------------------------------
def write(folder):
    os.makedirs(folder, exist_ok=True)
    key = lambda p: tuple(round(v * 500) for v in p)
    normals, around = [], {}
    for i, (part, pts, _, _) in enumerate(M.tris):
        n = cross(sub(pts[1], pts[0]), sub(pts[2], pts[0]))
        normals.append((n, unit(n)))
        for p in pts: around.setdefault((part, key(p)), []).append(i)
    verts, index, parts = [], {}, {}
    for i, (part, pts, view, crease) in enumerate(M.tris):
        limit, own, out = math.cos(math.radians(crease)), normals[i][1], []
        for p in pts:
            total = [0., 0., 0.]
            for j in around[part, key(p)]:
                if dot(normals[j][1], own) > limit:
                    total = [a + b for a, b in zip(total, normals[j][0])]
            n = unit(total)
            v = tuple(round(x, 3) for x in (*p, *n, *uv(part, p, own, view)))
            out.append(index.setdefault(v, len(verts)))
            if out[-1] == len(verts): verts.append(v)
        parts.setdefault(part, []).append(out)
    with open(os.path.join(folder, 'f22.hdm'), 'w') as f:
        f.write('torehd 1\nskin f22.ppm %d %d\n' % (TW, TH))
        for name, pivot, axis, drive in M.joints:
            f.write('joint %s %s %s %s\n' % (name, ' '.join('%.4f' % v for v in pivot), ' '.join('%.5f' % v for v in axis),
                                              ' '.join('%s=%g' % d for d in drive)))
        for v in verts: f.write('v ' + ' '.join('%g' % x for x in v) + '\n')
        for name, tris in parts.items():
            f.write('part %s\n' % name)
            for t in tris: f.write('t %d %d %d\n' % tuple(t))
    with open(os.path.join(folder, 'f22.ppm'), 'wb') as f:
        f.write(b'P6\n%d %d\n255\n' % (TW, TH) + bytes(int(v + .5) for r in px for c in r for v in c))
    print(len(M.tris), 'triangles', len(verts), 'vertices', {k: len(v) for k, v in parts.items()})

if __name__ == '__main__':
    write(sys.argv[1])
