#!/usr/bin/env python3
"""Turn a binary FBX aircraft (nose along +y, z up, metres) into the AC3D file
import_flightgear.py reads. Every object keeps its name.

    python3 tools/fbx_to_ac.py MODEL.fbx TEXTURE_NAME OUT.ac
"""

import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

SIMPLE = {"Y": "<h", "C": "<?", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}
ARRAYS = {"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "?"}


def read(path):
    """The top nodes of the file: (name, properties, children)."""
    data = Path(path).read_bytes()
    if not data.startswith(b"Kaydara FBX Binary"):
        raise SystemExit(f"{path} is not a binary FBX file")
    head = "<QQQ" if struct.unpack_from("<I", data, 23)[0] >= 7500 else "<III"

    def node(at):
        end, count, _ = struct.unpack_from(head, data, at)
        at += struct.calcsize(head)
        name = data[at + 1 : at + 1 + data[at]].decode()
        at += 1 + data[at]
        if end == 0:
            return None, at
        values, inside = [], []
        for _ in range(count):
            kind = chr(data[at])
            at += 1
            if kind in SIMPLE:
                values.append(struct.unpack_from(SIMPLE[kind], data, at)[0])
                at += struct.calcsize(SIMPLE[kind])
            elif kind in ARRAYS:
                length, packed, size = struct.unpack_from("<III", data, at)
                raw = data[at + 12 : at + 12 + size]
                values.append(np.frombuffer(zlib.decompress(raw) if packed else raw, ARRAYS[kind], length))
                at += 12 + size
            else:
                size = struct.unpack_from("<I", data, at)[0]
                values.append(data[at + 4 : at + 4 + size])
                at += 4 + size
        while at < end:
            child, at = node(at)
            if child is None:
                break
            inside.append(child)
        return (name, values, inside), end

    at, nodes = 27, []
    while at < len(data):
        found, at = node(at)
        if found is None:
            return nodes
        nodes.append(found)
    return nodes


def child(node, name):
    return next((n for n in node[2] if n[0] == name), None)


def turned(degrees):
    x, y, z = np.radians(degrees)
    c, s = math.cos, math.sin
    return (
        np.array([[c(z), -s(z), 0], [s(z), c(z), 0], [0, 0, 1]])
        @ np.array([[c(y), 0, s(y)], [0, 1, 0], [-s(y), 0, c(y)]])
        @ np.array([[1, 0, 0], [0, c(x), -s(x)], [0, s(x), c(x)]])
    )


def main():
    source, texture, out = sys.argv[1:]
    top = {n[0]: n for n in read(source)}
    models, shapes, parent, drawn = {}, {}, {}, []
    for n in top["Objects"][2]:
        if n[0] == "Geometry":
            shapes[n[1][0]] = n
        elif n[0] == "Model":
            own = {p[1][0].decode(): p[1][4:] for p in child(n, "Properties70")[2]}
            place = np.eye(4)
            place[:3, :3] = turned(own.get("Lcl Rotation", [0] * 3)) * own.get("Lcl Scaling", [1] * 3)
            place[:3, 3] = own.get("Lcl Translation", [0] * 3)
            models[n[1][0]] = (n[1][1].split(b"\0")[0].decode(), place)
    for n in top["Connections"][2]:
        a, b = n[1][1:3]
        if a in models:
            parent[a] = b
        elif a in shapes and b in models:
            drawn.append((b, shapes[a]))

    def world(model):
        up = parent.get(model)
        return (world(up) if up in models else np.eye(4)) @ models[model][1]

    lines = ["AC3Db", 'MATERIAL "paint" rgb 1 1 1  amb 1 1 1  emis 0 0 0  spec 0 0 0  shi 0  trans 0']
    lines += ["OBJECT world", f"kids {len(drawn)}"]
    for model, shape in drawn:
        points = child(shape, "Vertices")[1][0].reshape(-1, 3)
        points = (np.c_[points, np.ones(len(points))] @ world(model).T)[:, :3]
        corners = child(shape, "PolygonVertexIndex")[1][0]
        layer = child(shape, "LayerElementUV")
        uv, order = child(layer, "UV")[1][0].reshape(-1, 2), child(layer, "UVIndex")
        order = order[1][0] if order else np.arange(len(corners))
        lines += ["OBJECT poly", f'name "{models[model][0]}"', f'texture "{texture}"', "crease 40"]
        lines.append(f"numvert {len(points)}")
        lines += [f"{-y:.5f} {z:.5f} {-x:.5f}" for x, y, z in points]
        ends = np.flatnonzero(corners < 0)
        lines.append(f"numsurf {len(ends)}")
        first = 0
        for end in ends:
            lines += ["SURF 0x30", "mat 0", f"refs {end + 1 - first}"]
            for k in range(first, end + 1):
                at = corners[k] if corners[k] >= 0 else ~corners[k]
                lines.append(f"{at} {uv[order[k]][0]:.5f} {uv[order[k]][1]:.5f}")
            first = end + 1
        lines.append("kids 0")
    Path(out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
