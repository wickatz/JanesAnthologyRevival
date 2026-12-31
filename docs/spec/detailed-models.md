# Detailed exterior models

Provenance: **opinionated**, a graphics addition of the Jane's ATF revival fork.
It changes no gameplay, collision, hardpoint or damage numbers.

An aircraft may have one detailed exterior in `assets/aircraft/models/`:
`<shape stem>.hdm` and the JPEG skins it names. When present it replaces the
imported exterior within 12000 ft of the camera
(fitted), and when smooth weather is on. Engine flames still come from the
imported shape, as do distant aircraft. A destroyed aircraft keeps its detailed
model, whole, until it hits the ground or bursts; the imported damaged body and
its broken-off piece show only where no detailed model does (Adam, 2026-12-31).
The F-22N uses the F-22A's model when it has none. Without the files the
imported exterior is drawn as before.

Models hold no retail data. Those in use are FlightGear aircraft, converted by
`tools/import_flightgear.py` (the A-7E by `tools/make_a7_model.py`); credits and licences are in the header of each file
and in [assets/aircraft/models/CREDITS.md](../../assets/aircraft/models/CREDITS.md).

## Drawing

The mesh and skins are uploaded once per aircraft type (`model_renderer.rs`,
`model.wgsl`). Each frame the aircraft's vertex stream carries only one placement
triangle a visible part: three vertices on one point, layer -11, whose spare
floats hold the part number, its matrix and the engine heat. They sit at the
corners of the model's box, so culling and shadow bounds still see its extent.
Imported faces stay in the stream with layer -12 while the spotting aid could
outline the aircraft; every other pass collapses them.

Stores hang from the model that is drawn. A pylon and its stores move, up to
4 ft up or down, to the detailed model's underside over the station, and up to
2.5 ft inboard when its wing is shorter than the imported one. This changes the
picture only: a release still starts at the simulated station. Wingtip rails stay
where they are, and a model must not carry pylons of its own.

Bay stores of the B-2 and F-117A move into the detailed model's bays the same
way (`pylons::bay_shift`, fitted): the simulated bays follow the imported
shapes, whose bellies are elsewhere. Upstream's drawn doors and bay linings are
part of the imported shape, so they do not show over a detailed model.

Skins are full color. The weather's palette effects are applied as the straight
line through what they do to a dark and a light palette grey. Baked shade and an
engine heat share come from the vertices. Paint marked for it gets panel seams,
fasteners and wear drawn by the shader, which fade below a pixel.

## File

A text header, then the mesh. Positions are the shape's source units: right,
forward, up. The first line is `torehd 2`, the last `end`.

- `credit TEXT`: author and licence.
- `skin FILE`: a JPEG in the same folder, square, a power of two, all alike.
- `panels STRENGTH`: of the shader's panel lines.
- `flame OUTWARD FORWARD UP`: moves the imported engine flames to this model's nozzles,
  those on the left mirrored.
- `mesh VERTICES INDICES`: counts.
- `part NAME OPAQUE_START OPAQUE_END GLASS_START GLASS_END`: index ranges. The
  lines after it, up to the next part, move it, outermost first:
  - `turn CONTROL PIVOT(3) AXIS(3) VALUE:RADIANS...`
  - `slide CONTROL DIRECTION(3) VALUE:UNITS...`
  - `show CONTROL LOW HIGH`: drawn only in this range.

Controls are `flaps`, `aileron`, `elevator`, `rudder`, `brake`, `gear`, `bay`,
`hook` and `exhaust`. Tables are interpolated and hold their ends. Also:

- `power`: 1 while the engines run, or a rotorcraft's rotor speed as a share.
- `propeller`, `rotor`, `tail-rotor`: blade angle in turns, 0 to 1. Propellers
  are drawn at two turns a second (fitted), rotors at their simulated angle.
- `sweep`: swing wings, 0 spread to 1 fully back, by the imported wings' rule.
- `radar`: a radar dish's angle in turns, six turns a minute.
- `rotor-forward`, `rotor-right`: the main rotor disk's lean, radians.
- `nozzle`: vectored nozzles, degrees down from straight aft.
- `nacelle`: a tiltrotor's nacelles, degrees up from straight ahead.
- `gun-heading-N`, `gun-elevation-N`: AC-130 mounts 0 to 2, radians.

A vertex is 40 little-endian bytes: position and normal (three floats each),
texture coordinate (two), skin number (one; -1 for none, a half more for panel
lines), then four bytes: the square root of the shade in red, green and blue, and
the share of engine heat, or on glass the opacity of a turning blade's smear
(0 for real glass). Indices are 32 bit. Limits: 2^20 vertices, 2^22
indices, 512 parts, 8 skins.

## Looking at a model

    TORE_MODEL_PREVIEW="assets/aircraft/models a10" \
    TORE_MODEL_VIEWS="/tmp/a10 215 -20 120 gear=1" \
    cargo test -p tore-app -- --ignored gpu_model_preview

draws it with the game's own renderer over plain ground, without retail data, to
`/tmp/a10.ppm`: yaw, pitch and distance in feet, then controls.

## Weapons, tanks and pylons

`stores.hdm` is one model for every aircraft, drawn by `tools/make_stores.py`.
Its parts are named after the imported weapon shapes (`SIDEM.SH`), the pod
records (`LAU61`, `LAU10`, `B8`, `B13`, `SUU16`) and `TANK`, `TIPTANK`,
`PYLON`, `RACK` and `LAUNCHER`; a name with `:OPEN` is the shape after release.
Its units are feet from the middle of the store's body. The last three are unit
parts (half a unit either way right and forward, 0 to 1 up) that the game
stretches between a store and the wing. They are placed on layer -13 of the
vertex stream, where and at the size the simulation says
([stores-on-pylons.md](stores-on-pylons.md)). A name the model lacks, or no
model, leaves the imported or fitted shape.

A fuel tank on a wingtip is the F-104's `TIPTANK`: it keeps its own size and
closes on the detailed wingtip, as the imported F-104's own tanks do. It goes
when the tank is dropped.

A lone store on a fuselage, centreline or tunnel station lies as close to the
detailed body as to the imported one, never inside it (`pylons::rest`, over cuts
through the model along the store). The detailed Mi-24's missiles hang under the
rails of its own wingtip launchers. All of this only moves the picture: stores
still leave from the simulation's points.
