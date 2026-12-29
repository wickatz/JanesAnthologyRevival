//! Optional detailed exterior models, loaded as data beside the imported art.
//!
//! A model is `assets/aircraft/models/<stem>.hdm` (a text header with the
//! moving parts, then the mesh) and its JPEG skins. None of it is retail data.
//! An aircraft without one keeps its imported exterior.
//! See docs/spec/detailed-models.md for the format.
use crate::{AppResult, flight::State};
use std::{ops::Range, path::Path, sync::Arc};

const MAX_VERTICES: usize = 1 << 20;
const MAX_INDICES: usize = 1 << 22;
const MAX_PARTS: usize = 512;
const MAX_FILE: u64 = 128 * 1024 * 1024;
const MAX_SKINS: usize = 8;
/// Position, normal, texture coordinate, skin, then shade and heat as bytes.
pub const VERTEX_BYTES: usize = 40;
/// The layer of a triangle that places a model part instead of being drawn.
/// Its three vertices share one position, so every pass skips it.
pub const PLACEMENT_LAYER: f32 = -11.;
/// The same for a part of the shared stores model (weapons, tanks, pylons).
pub const STORE_LAYER: f32 = -13.;
/// The layer of imported geometry that only the spotting aid outlines while a
/// detailed exterior is drawn in its place (terrain.wgsl collapses it).
pub const OUTLINE_LAYER: f32 = -12.;
/// The floats of a vertex a placement can use: all but position and layer.
const FREE: [usize; 6] = [3, 4, 6, 7, 8, 9];

/// Rows of a 3 by 4 matrix.
pub type Matrix = [[f32; 4]; 3];
const IDENTITY: Matrix = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Channel {
    Flaps,
    Aileron,
    Elevator,
    Rudder,
    Brake,
    Gear,
    Bay,
    Hook,
    Exhaust,
    /// Whether propellers turn, or a rotorcraft's rotor speed.
    Power,
    /// Blade angles in turns, 0 to 1.
    Propeller,
    Rotor,
    TailRotor,
    /// A radar dish's angle in turns, 0 to 1.
    Radar,
    /// Swing wings, 0 spread to 1 fully back.
    Sweep,
    /// The main rotor disk's lean in radians: forward, then right.
    RotorTilt(usize),
    /// Vectored nozzles, degrees down from straight aft.
    Nozzle,
    /// A tiltrotor's nacelles, degrees up from straight ahead.
    Nacelle,
    /// A gunship mount's heading and elevation in radians.
    GunHeading(usize),
    GunElevation(usize),
}
/// The drawn speed of propellers, turns a second (fitted): slow enough for the
/// smear of their blades to be seen turning at any frame rate.
const PROPELLER_TURNS: f64 = 2.;
/// A radar dish's speed: the E-2C's and E-3's six turns a minute.
const RADAR_TURNS: f64 = 0.1;
/// Where a gunship's guns point without a mount pose: left and a little down.
const GUN_REST: [f64; 2] = [-0.5, -0.2];
fn gun(name: &str) -> Option<usize> {
    let slot = name.parse().ok()?;
    (slot < 3).then_some(slot)
}
impl Channel {
    fn parse(name: &str) -> Option<Self> {
        if let Some(slot) = name.strip_prefix("gun-heading-") {
            return gun(slot).map(Self::GunHeading);
        }
        if let Some(slot) = name.strip_prefix("gun-elevation-") {
            return gun(slot).map(Self::GunElevation);
        }
        Some(match name {
            "power" => Self::Power,
            "propeller" => Self::Propeller,
            "rotor" => Self::Rotor,
            "tail-rotor" => Self::TailRotor,
            "radar" => Self::Radar,
            "sweep" => Self::Sweep,
            "rotor-forward" => Self::RotorTilt(0),
            "rotor-right" => Self::RotorTilt(1),
            "nozzle" => Self::Nozzle,
            "nacelle" => Self::Nacelle,
            "flaps" => Self::Flaps,
            "aileron" => Self::Aileron,
            "elevator" => Self::Elevator,
            "rudder" => Self::Rudder,
            "brake" => Self::Brake,
            "gear" => Self::Gear,
            "bay" => Self::Bay,
            "hook" => Self::Hook,
            "exhaust" => Self::Exhaust,
            _ => return None,
        })
    }
    fn value(self, s: &State) -> f32 {
        use crate::variety_rotors::{RotorSpin, SINGLE_ROTOR_TILT_LIMIT};
        use std::f64::consts::{FRAC_PI_2, PI, TAU};
        let turning = s.engine && s.fuel > 0.;
        let aim = |slot: usize| {
            if s.gun_aim[slot] == [0.; 2] {
                GUN_REST
            } else {
                s.gun_aim[slot]
            }
        };
        (match self {
            Self::Power if s.is_rotorcraft() => s.lift_controls.drive.rotor_speed,
            Self::Power => f64::from(turning),
            Self::Propeller if turning => {
                (s.ticks as f64 * crate::flight::DT * PROPELLER_TURNS).rem_euclid(1.)
            }
            Self::Propeller => 0.,
            Self::Sweep => crate::additional_animation::sweep(s) / 48f64.to_radians(),
            Self::Radar => (s.ticks as f64 * crate::flight::DT * RADAR_TURNS).rem_euclid(1.),
            Self::Rotor => RotorSpin::of(s).map_or(0., |spin| spin.main_angle(s) / TAU),
            Self::TailRotor => RotorSpin::of(s).map_or(0., |spin| spin.tail_angle(s) / TAU),
            Self::RotorTilt(axis) => {
                let limit = SINGLE_ROTOR_TILT_LIMIT[axis];
                s.lift_controls.rotors[0].tilt[axis].clamp(-limit, limit)
            }
            Self::Nozzle => s.nozzle_degrees(),
            Self::Nacelle => s.nacelle_degrees(),
            Self::GunHeading(slot) => aim(slot)[0] * PI,
            Self::GunElevation(slot) => aim(slot)[1] * FRAC_PI_2,
            Self::Flaps => s.flaps,
            Self::Aileron => s.aileron,
            Self::Elevator => s.elevator,
            Self::Rudder => s.rudder,
            Self::Brake => s.brake,
            Self::Gear => s.gear,
            Self::Bay => s.bay,
            Self::Hook => s.hook,
            Self::Exhaust => s.exhaust,
        }) as f32
    }
}
/// How far in from its outermost point a wingtip's height is measured, source units.
const TIP_DEPTH: f32 = 1.5;
enum Motion {
    /// Radians about a unit axis through a point.
    Turn { pivot: [f32; 3], axis: [f32; 3] },
    /// Source units along a direction.
    Slide { direction: [f32; 3] },
}
struct Move {
    channel: Channel,
    motion: Motion,
    /// Control value and amount, by rising control value.
    table: Vec<[f32; 2]>,
}
impl Move {
    fn matrix(&self, s: &State) -> Matrix {
        let amount = interpolate(&self.table, self.channel.value(s));
        match self.motion {
            Motion::Turn { pivot, axis } => turn(pivot, axis, amount),
            Motion::Slide { direction } => {
                let mut out = IDENTITY;
                for (row, d) in out.iter_mut().zip(direction) {
                    row[3] = d * amount;
                }
                out
            }
        }
    }
}
pub struct Part {
    name: String,
    pub opaque: Range<u32>,
    pub glass: Range<u32>,
    /// Outermost first.
    moves: Vec<Move>,
    /// Its rearmost and foremost points.
    ends: [[f32; 3]; 2],
    /// Drawn only while every control lies in its range.
    shown: Vec<(Channel, Range<f32>)>,
}
/// One decoded skin and its side in texels.
pub struct Skins {
    pub side: u32,
    /// Four bytes a texel, one skin after another.
    pub pixels: Vec<u8>,
    pub count: u32,
}
pub struct Model {
    pub vertices: Vec<u8>,
    pub indices: Vec<u8>,
    pub parts: Vec<Part>,
    pub skins: Skins,
    /// Two neutral greys of the game palette, dark and light. The renderer
    /// reads the weather's effect on paint from what it does to them.
    pub greys: [u8; 2],
    /// Strength of the panel lines drawn over paint whose skin number has a half.
    pub panels: f32,
    /// From the imported engine flames to this model's nozzles: outward, forward, up.
    pub flame: [f32; 3],
    corners: [[f32; 3]; 8],
}

impl Model {
    /// How far one face of the imported engine flames moves. Flames on the left
    /// move the other way sideways, so a pair closes in or spreads evenly.
    pub fn flame_shift(&self, face: &[[f32; 3]]) -> [f32; 3] {
        let [outward, forward, up] = self.flame;
        let left = face.iter().map(|p| p[0]).sum::<f32>() < 0.;
        [if left { -outward } else { outward }, forward, up]
    }
    /// Move the imported `flames` to a nozzle this far outward, forward and up
    /// (source units), for a model whose header does not say.
    pub fn aim_flame<'a>(
        &mut self,
        flames: impl Iterator<Item = &'a tore_formats::shape::Face>,
        nozzle: [f32; 3],
    ) {
        if self.flame != [0.; 3] {
            return;
        }
        // One side's flame, or all of a single one: its middle and its root.
        let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for p in flames.flat_map(|f| &f.positions) {
            let p = [if nozzle[0] == 0. { p[0] } else { p[0].abs() }, p[1], p[2]];
            for i in 0..3 {
                low[i] = low[i].min(p[i]);
                high[i] = high[i].max(p[i]);
            }
        }
        if low[0] <= high[0] {
            let middle = |i: usize| (low[i] + high[i]) / 2.;
            let outward = if nozzle[0] == 0. {
                0.
            } else {
                nozzle[0] - middle(0)
            };
            self.flame = [outward, nozzle[1] - high[1], nozzle[2] - middle(2)];
        }
    }
    /// The installed model for an aircraft, or `None` when no asset folder has
    /// one.
    pub fn load(stem: &str, palette: &[[u8; 3]; 256]) -> AppResult<Option<Arc<Self>>> {
        for root in crate::engine_material::asset_roots()? {
            let folder = root.join("aircraft/models");
            if let Some(model) = Self::read_from(&folder, stem, palette)? {
                return Ok(Some(model));
            }
        }
        Ok(None)
    }
    /// The model of weapons, tanks and pylons every aircraft shares, read once.
    /// Without one they keep their imported or fitted shapes.
    pub fn stores(palette: &[[u8; 3]; 256]) -> Option<Arc<Self>> {
        static STORES: std::sync::OnceLock<Option<Arc<Model>>> = std::sync::OnceLock::new();
        STORES
            .get_or_init(|| {
                Self::load("stores", palette).unwrap_or_else(|error| {
                    log::warn!("Detailed stores unavailable: {error}");
                    None
                })
            })
            .clone()
    }
    /// Add the placement of one part by name (the stores model's), its matrix
    /// taking the part's units (right, forward, up) to the position the
    /// batch's vertices use. False when the model has no such part.
    pub fn place_part(&self, name: &str, matrix: &Matrix, out: &mut Vec<f32>) -> bool {
        let Some(id) = self
            .parts
            .iter()
            .position(|part| part.name.eq_ignore_ascii_case(name))
        else {
            return false;
        };
        // At both ends, so the batch keeps its true extent.
        let [low, high] = self.parts[id].ends;
        placement(out, STORE_LAYER, apply(matrix, high), id as f32, matrix, 0.);
        placement(out, STORE_LAYER, apply(matrix, low), -1., matrix, 0.);
        true
    }
    pub fn read_from(
        folder: &Path,
        stem: &str,
        palette: &[[u8; 3]; 256],
    ) -> AppResult<Option<Arc<Self>>> {
        let name = stem.to_ascii_lowercase();
        let Some(bytes) = read(&folder.join(format!("{name}.hdm")))? else {
            return Ok(None);
        };
        let (mut model, names) = Self::parse(&bytes)?;
        for name in names {
            let jpeg = read(&folder.join(&name))?
                .ok_or_else(|| format!("detailed model skin {name} is missing"))?;
            model.skins.add(&jpeg)?;
        }
        model.greys = greys(palette);
        Ok(Some(Arc::new(model)))
    }
    /// The mesh and the file names of its skins.
    fn parse(bytes: &[u8]) -> AppResult<(Self, Vec<String>)> {
        const END: &[u8] = b"\nend\n";
        let end = bytes
            .windows(END.len())
            .position(|w| w == END)
            .ok_or("detailed model has no header")?;
        let mut lines = std::str::from_utf8(&bytes[..end])?.lines();
        if lines.next() != Some("torehd 2") {
            return Err("unsupported detailed model version".into());
        }
        let (mut skins, mut parts) = (Vec::new(), Vec::<Part>::new());
        let (mut vertices, mut indices, mut panels) = (0, 0, 0.);
        let mut flame = [0.; 3];
        for (number, line) in lines.enumerate() {
            let bad = || format!("detailed model line {}: {line}", number + 2);
            let words: Vec<_> = line.split_whitespace().collect();
            match words.as_slice() {
                [] | ["credit", ..] => {}
                ["skin", file]
                    if !file.contains(['/', '\\', ':'])
                        && !file.starts_with('.')
                        && skins.len() < MAX_SKINS =>
                {
                    skins.push((*file).to_string());
                }
                ["panels", strength] => {
                    [panels] = numbers(&[strength]).ok_or_else(bad)?;
                }
                ["flame", shift @ ..] => flame = numbers(shift).ok_or_else(bad)?,
                ["mesh", v, i] => (vertices, indices) = (v.parse()?, i.parse()?),
                ["part", name, a, b, c, d] if parts.len() < MAX_PARTS => {
                    let range = |from: &str, to: &str| -> AppResult<Range<u32>> {
                        let (from, to): (u32, u32) = (from.parse()?, to.parse()?);
                        if from > to
                            || to as usize > indices
                            || !from.is_multiple_of(3)
                            || !to.is_multiple_of(3)
                        {
                            return Err(bad().into());
                        }
                        Ok(from..to)
                    };
                    parts.push(Part {
                        name: (*name).to_string(),
                        opaque: range(a, b)?,
                        glass: range(c, d)?,
                        moves: Vec::new(),
                        ends: [[0.; 3]; 2],
                        shown: Vec::new(),
                    });
                }
                ["show", channel, low, high] => {
                    let [low, high] = numbers(&[low, high]).ok_or_else(bad)?;
                    let channel = Channel::parse(channel).ok_or_else(bad)?;
                    let part = parts.last_mut().ok_or_else(bad)?;
                    part.shown.push((channel, low..high));
                }
                [kind @ ("turn" | "slide"), channel, rest @ ..] => {
                    let axes = if *kind == "turn" { 6 } else { 3 };
                    if rest.len() < axes + 2 {
                        return Err(bad().into());
                    }
                    let (v, points) = rest.split_at(axes);
                    let motion = if *kind == "turn" {
                        let v = numbers::<6>(v).ok_or_else(bad)?;
                        let axis = [v[3], v[4], v[5]];
                        if (length(axis) - 1.).abs() > 0.01 {
                            return Err(bad().into());
                        }
                        Motion::Turn {
                            pivot: [v[0], v[1], v[2]],
                            axis,
                        }
                    } else {
                        Motion::Slide {
                            direction: numbers(v).ok_or_else(bad)?,
                        }
                    };
                    let table: Vec<[f32; 2]> = points
                        .iter()
                        .map(|p| {
                            let (at, amount) = p.split_once(':')?;
                            numbers(&[at, amount])
                        })
                        .collect::<Option<_>>()
                        .ok_or_else(bad)?;
                    if table.windows(2).any(|w| w[0][0] >= w[1][0]) {
                        return Err(bad().into());
                    }
                    parts.last_mut().ok_or_else(bad)?.moves.push(Move {
                        channel: Channel::parse(channel).ok_or_else(bad)?,
                        motion,
                        table,
                    });
                }
                _ => return Err(bad().into()),
            }
        }
        if !(3..=MAX_VERTICES).contains(&vertices)
            || !(3..=MAX_INDICES).contains(&indices)
            || skins.is_empty()
            || parts.is_empty()
        {
            return Err("detailed model is empty or too large".into());
        }
        let data = &bytes[end + END.len()..];
        if data.len() != vertices * VERTEX_BYTES + indices * 4 {
            return Err("detailed model mesh has the wrong length".into());
        }
        let (mesh, order) = data.split_at(vertices * VERTEX_BYTES);
        if order
            .as_chunks()
            .0
            .iter()
            .any(|i| u32::from_le_bytes(*i) as usize >= vertices)
        {
            return Err("detailed model index is out of range".into());
        }
        let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for vertex in mesh.chunks_exact(VERTEX_BYTES) {
            let v: [f32; 9] = std::array::from_fn(|i| {
                f32::from_le_bytes(std::array::from_fn(|b| vertex[i * 4 + b]))
            });
            if v.iter().any(|v| !v.is_finite()) || !(-1. ..skins.len() as f32).contains(&v[8]) {
                return Err("detailed model vertex is invalid".into());
            }
            for i in 0..3 {
                low[i] = low[i].min(v[i]);
                high[i] = high[i].max(v[i]);
            }
        }
        for part in &mut parts {
            let (from, to) = (part.opaque.start as usize, part.opaque.end as usize);
            let points = order.as_chunks::<4>().0[from..to].iter().map(|i| {
                let at = u32::from_le_bytes(*i) as usize * VERTEX_BYTES;
                std::array::from_fn::<f32, 3, _>(|k| {
                    f32::from_le_bytes(std::array::from_fn(|b| mesh[at + k * 4 + b]))
                })
            });
            for (i, p) in points.enumerate() {
                if i == 0 || p[1] < part.ends[0][1] {
                    part.ends[0] = p;
                }
                if i == 0 || p[1] > part.ends[1][1] {
                    part.ends[1] = p;
                }
            }
        }
        let model = Self {
            vertices: mesh.to_vec(),
            indices: order.to_vec(),
            parts,
            skins: Skins {
                side: 0,
                pixels: Vec::new(),
                count: 0,
            },
            greys: [0; 2],
            panels,
            flame,
            corners: std::array::from_fn(|c| {
                std::array::from_fn(|i| if c >> i & 1 == 0 { low[i] } else { high[i] })
            }),
        };
        Ok((model, skins))
    }
    /// The triangles that can hold a store: not wheels, rotors or whatever
    /// shows only sometimes.
    fn carrying(&self) -> impl Iterator<Item = [[f32; 3]; 3]> + '_ {
        let index = |i: u32| {
            let at = i as usize * 4;
            u32::from_le_bytes(std::array::from_fn(|b| self.indices[at + b]))
        };
        let point = move |i: u32| -> [f32; 3] {
            let at = index(i) as usize * VERTEX_BYTES;
            std::array::from_fn(|k| {
                f32::from_le_bytes(std::array::from_fn(|b| self.vertices[at + k * 4 + b]))
            })
        };
        let carries = |part: &&Part| {
            part.shown.is_empty()
                && part.moves.iter().all(|m| {
                    !matches!(
                        m.channel,
                        Channel::Gear | Channel::Rotor | Channel::TailRotor | Channel::Propeller
                    )
                })
        };
        self.parts
            .iter()
            .filter(carries)
            .flat_map(|part| part.opaque.clone().step_by(3))
            .map(move |first| [point(first), point(first + 1), point(first + 2)])
    }
    /// The right wingtip (source units) between two places fore and aft and no
    /// more than `reach` above or below `height`: how far out it is, and the
    /// middle of its height and of its length there.
    pub fn tip(&self, forward: [f32; 2], height: f32, reach: f32) -> Option<[f32; 3]> {
        let edges = || {
            self.carrying()
                .flat_map(|[a, b, c]| [[a, b], [b, c], [c, a]])
                .filter_map(|[a, b]| {
                    // The part of the edge between the two places.
                    let along = b[1] - a[1];
                    let [mut from, mut to] = [0f32, 1.];
                    if along.abs() > 1e-6 {
                        let ends = forward.map(|f| (f - a[1]) / along);
                        from = from.max(ends[0].min(ends[1]));
                        to = to.min(ends[0].max(ends[1]));
                    } else if a[1] < forward[0] || a[1] > forward[1] {
                        return None;
                    }
                    (from <= to)
                        .then(|| [from, to].map(|t| [0, 2, 1].map(|k| a[k] + (b[k] - a[k]) * t)))
                })
                .flatten()
                .filter(|p| (p[1] - height).abs() <= reach)
        };
        let out = edges().map(|p| p[0]).reduce(f32::max)?;
        let middle = |k: usize| {
            let (low, high) = edges()
                .filter(|p| p[0] > out - TIP_DEPTH)
                .fold((f32::MAX, f32::MIN), |(l, h), p| (l.min(p[k]), h.max(p[k])));
            (low + high) / 2.
        };
        Some([out, middle(1), middle(2)])
    }
    /// Where the plane across `forward` cuts the model (source units): each
    /// line's two ends, right and up, and which way its face looks.
    pub fn section(&self, forward: f32) -> Vec<[[f32; 2]; 3]> {
        self.carrying()
            .filter_map(|t| {
                let mut ends = [[0f32; 2]; 2];
                let mut found = 0;
                for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    if (a[1] < forward) != (b[1] < forward) {
                        let share = (forward - a[1]) / (b[1] - a[1]);
                        ends[found.min(1)] = [0, 2].map(|k| a[k] + (b[k] - a[k]) * share);
                        found += 1;
                    }
                }
                let [u, v]: [[f32; 3]; 2] =
                    [1, 2].map(|i| std::array::from_fn(|k| t[i][k] - t[0][k]));
                let out = [u[1] * v[2] - u[2] * v[1], u[0] * v[1] - u[1] * v[0]];
                (found == 2).then_some([ends[0], ends[1], out])
            })
            .collect()
    }
    /// The height (source units) of the underside nearest `height`, no more
    /// than `reach` away, over the point `right` and `forward`: where a pylon
    /// meets this model. Wheels, rotors and whatever shows only sometimes do
    /// not carry stores.
    pub fn underside(&self, [right, forward]: [f32; 2], height: f32, reach: f32) -> Option<f32> {
        let mut found: Option<f32> = None;
        for [a, b, c] in self.carrying() {
            // Twice the triangle's area seen from above; below zero when
            // it faces down.
            let cross = |p: [f32; 3], q: [f32; 3], x: f32, y: f32| {
                (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])
            };
            let area = cross(a, b, c[0], c[1]);
            if area > -1e-4 {
                continue;
            }
            let share = [
                cross(b, c, right, forward) / area,
                cross(c, a, right, forward) / area,
                cross(a, b, right, forward) / area,
            ];
            if share.iter().any(|s| *s < 0.) {
                continue;
            }
            let at = share[0] * a[2] + share[1] * b[2] + share[2] * c[2];
            let away = (at - height).abs();
            if away <= reach && found.is_none_or(|f| away < (f - height).abs()) {
                found = Some(at);
            }
        }
        found
    }
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 12
    }
    /// Add the placement triangles that make the renderer draw this model in
    /// the state's pose: one a visible part, each at a corner of the model's
    /// box so the batch keeps its true extent. `root` takes source units
    /// (right, forward, up) to the position the batch's vertices use.
    pub fn place(&self, s: &State, root: &Matrix, out: &mut Vec<f32>) {
        let heat = if s.exhaust > 0. {
            crate::engine_material::heat(s)
        } else {
            // A dull glow deep inside engines running without afterburner.
            0.5 * crate::engine_material::heat(s)
        };
        let visible = self.parts.iter().enumerate().filter(|(_, part)| {
            part.shown.iter().all(|(channel, range)| {
                let value = channel.value(s);
                range.start <= value && value <= range.end
            })
        });
        let mut corner = 0;
        let mut push = |id: f32, matrix: &Matrix| {
            let at = apply(root, self.corners[corner % 8]);
            corner += 1;
            placement(out, PLACEMENT_LAYER, at, id, matrix, heat);
            corner
        };
        let mut placed = 0;
        for (id, part) in visible {
            let matrix = part
                .moves
                .iter()
                .fold(*root, |matrix, step| multiply(&matrix, &step.matrix(s)));
            placed = push(id as f32, &matrix);
        }
        while placed < 8 {
            placed = push(-1., root);
        }
    }
}

/// One placement triangle, its corners all at `at`.
fn placement(out: &mut Vec<f32>, layer: f32, at: [f32; 3], id: f32, matrix: &Matrix, heat: f32) {
    let mut free = [0.; 18];
    free[..12].copy_from_slice(matrix.as_flattened());
    free[12] = id;
    free[13] = heat;
    for values in free.chunks_exact(6) {
        let mut vertex = [at[0], at[1], at[2], 0., 0., layer, 0., 0., 0., 0.];
        for (slot, value) in FREE.into_iter().zip(values) {
            vertex[slot] = *value;
        }
        out.extend_from_slice(&vertex);
    }
}

/// A model part to draw, read back from a placement triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    pub part: usize,
    pub matrix: Matrix,
    pub heat: f32,
}
/// The parts a batch of ten-float vertices places on one layer:
/// [`PLACEMENT_LAYER`] or [`STORE_LAYER`].
pub fn placements(vertices: &[f32], layer: f32) -> impl Iterator<Item = Placement> {
    vertices
        .chunks_exact(30)
        .filter(move |t| t[5] == layer)
        .filter_map(|t| {
            let free: [f32; 18] = std::array::from_fn(|i| t[i / 6 * 10 + FREE[i % 6]]);
            (free[12] >= 0.).then(|| Placement {
                part: free[12] as usize,
                matrix: std::array::from_fn(|r| std::array::from_fn(|c| free[r * 4 + c])),
                heat: free[13],
            })
        })
}

impl Skins {
    fn add(&mut self, jpeg: &[u8]) -> AppResult<()> {
        use zune_jpeg::JpegDecoder;
        use zune_jpeg::zune_core::bytestream::ZCursor;
        use zune_jpeg::zune_core::colorspace::ColorSpace;
        use zune_jpeg::zune_core::options::DecoderOptions;
        let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(jpeg), options);
        let pixels = decoder.decode().map_err(|error| error.to_string())?;
        let info = decoder
            .info()
            .ok_or("detailed model skin has no dimensions")?;
        let side = u32::from(info.width);
        if info.width != info.height
            || !side.is_power_of_two()
            || !(4..=4096).contains(&side)
            || pixels.len() != side as usize * side as usize * 4
            || self.count > 0 && side != self.side
        {
            return Err("unsupported detailed model skin size".into());
        }
        self.side = side;
        self.count += 1;
        self.pixels.extend_from_slice(&pixels);
        Ok(())
    }
}

fn read(path: &Path) -> AppResult<Option<Vec<u8>>> {
    use std::io::Read;
    match std::fs::File::open(path) {
        Ok(file) => {
            let mut bytes = Vec::new();
            file.take(MAX_FILE + 1).read_to_end(&mut bytes)?;
            if bytes.len() as u64 > MAX_FILE {
                return Err(format!("{} is too large", path.display()).into());
            }
            Ok(Some(bytes))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}
fn numbers<const N: usize>(words: &[&str]) -> Option<[f32; N]> {
    let mut out = [0.; N];
    if words.len() != N {
        return None;
    }
    for (value, word) in out.iter_mut().zip(words) {
        *value = word.parse().ok().filter(|v: &f32| v.is_finite())?;
    }
    Some(out)
}
fn length(v: [f32; 3]) -> f32 {
    v.iter().map(|c| c * c).sum::<f32>().sqrt()
}
fn interpolate(table: &[[f32; 2]], at: f32) -> f32 {
    let next = table.partition_point(|p| p[0] <= at);
    match (next.checked_sub(1).map(|i| table[i]), table.get(next)) {
        (Some(a), Some(b)) => a[1] + (b[1] - a[1]) * (at - a[0]) / (b[0] - a[0]),
        (Some(a), None) => a[1],
        (None, Some(b)) => b[1],
        (None, None) => 0.,
    }
}
fn turn(pivot: [f32; 3], a: [f32; 3], angle: f32) -> Matrix {
    let (sin, cos) = angle.sin_cos();
    let cross = [[0., -a[2], a[1]], [a[2], 0., -a[0]], [-a[1], a[0], 0.]];
    let mut out = [[0.; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let same = if i == j { cos } else { 0. };
            out[i][j] = same + cross[i][j] * sin + a[i] * a[j] * (1. - cos);
        }
        out[i][3] = pivot[i] - (0..3).map(|j| out[i][j] * pivot[j]).sum::<f32>();
    }
    out
}
fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (0..3).map(|k| a[i][k] * b[k][j]).sum::<f32>() + if j == 3 { a[i][3] } else { 0. }
        })
    })
}
fn apply(m: &Matrix, p: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| (0..3).map(|j| m[i][j] * p[j]).sum::<f32>() + m[i][3])
}
/// The palette entries nearest a dark and a light neutral grey. Entries below
/// 0x40 are private to cockpit art, and the weather replaces those from 192.
fn greys(palette: &[[u8; 3]; 256]) -> [u8; 2] {
    [70, 170].map(|grey: i32| {
        (0x40..192_u8)
            .min_by_key(|i| {
                palette[usize::from(*i)]
                    .iter()
                    .map(|c| (i32::from(*c) - grey).pow(2))
                    .sum::<i32>()
            })
            .unwrap_or(0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const HEADER: &str = "torehd 2\ncredit test\nskin test.jpg\nmesh 3 6\n\
        part body 0 3 3 3\n\
        part flap 3 6 6 6\nshow gear 0 0.5\n\
        turn flaps 0 -2 0 1 0 0 0:0 1:0.5\nslide bay 0 0 1 0:0 1:4\nend\n";
    fn bytes(header: &str) -> Vec<u8> {
        let mut out = header.as_bytes().to_vec();
        for p in [[0f32, 0., 0.], [1., 0., 0.], [0., -4., 2.]] {
            for v in [p[0], p[1], p[2], 0., 0., 1., 0.5, 0.5, 0.] {
                out.extend(v.to_le_bytes());
            }
            out.extend([255; 4]);
        }
        for i in [0u32, 1, 2, 0, 1, 2] {
            out.extend(i.to_le_bytes());
        }
        out
    }
    fn state() -> State {
        State::new(&tore_world::test_support::profile(), [0.; 3]).unwrap()
    }
    #[test]
    fn placed_parts_follow_their_controls_and_survive_the_vertex_stream() {
        let (model, skins) = Model::parse(&bytes(HEADER)).unwrap();
        assert_eq!((skins.len(), model.triangle_count()), (1, 2));
        let mut s = state();
        (s.flaps, s.bay, s.gear) = (1., 0.5, 0.);
        let mut root = IDENTITY;
        root[1][3] = 100.;
        // A neighbouring ordinary triangle is left alone.
        let mut out = vec![0.; 30];
        model.place(&s, &root, &mut out);
        assert_eq!(out.len(), 9 * 30);
        // The placements span the model's box.
        let high = out[30..].chunks_exact(10).map(|v| v[2]).fold(0., f32::max);
        assert_eq!(high, 2.);
        let placed: Vec<_> = placements(&out, PLACEMENT_LAYER).collect();
        assert_eq!(placed.len(), 2);
        assert_eq!((placed[0].part, placed[0].matrix), (0, root));
        // Two units of slide, then half a radian about the hinge.
        let tip = apply(&placed[1].matrix, [0., -4., -2.]);
        assert!((tip[1] - (98. - 2. * 0.5f32.cos())).abs() < 1e-4);
        assert!((tip[2] + 2. * 0.5f32.sin()).abs() < 1e-4);
        s.gear = 1.;
        out.clear();
        model.place(&s, &root, &mut out);
        assert_eq!(placements(&out, PLACEMENT_LAYER).count(), 1);
    }
    #[test]
    fn stores_are_placed_by_name_on_their_own_layer() {
        let (model, _) = Model::parse(&bytes(HEADER)).unwrap();
        let mut root = IDENTITY;
        root[0][3] = 7.;
        let mut out = Vec::new();
        assert!(!model.place_part("tank", &root, &mut out) && out.is_empty());
        assert!(model.place_part("FLAP", &root, &mut out));
        // Its two ends hold the batch's extent; only one draws.
        assert_eq!((out[0], out[1], out[30], out[31]), (7., 0., 7., -4.));
        let placed: Vec<_> = placements(&out, STORE_LAYER).collect();
        assert_eq!(
            (placed.len(), placed[0].part, placed[0].matrix),
            (1, 1, root)
        );
        assert_eq!(placements(&out, PLACEMENT_LAYER).count(), 0);
    }
    #[test]
    fn propellers_turn_with_the_engine_and_guns_follow_their_mounts() {
        let mut s = state();
        (s.engine, s.fuel) = (true, 100.);
        // An eighth of a second at two turns a second, and every half second alike.
        for ticks in [15, 75] {
            s.ticks = ticks;
            assert!((Channel::Propeller.value(&s) - 0.25).abs() < 1e-6);
        }
        assert_eq!(Channel::Power.value(&s), 1.);
        s.fuel = 0.;
        assert_eq!(Channel::Power.value(&s), 0.);
        assert_eq!(Channel::Propeller.value(&s), 0.);
        let heading = Channel::parse("gun-heading-2").unwrap();
        assert_eq!(heading.value(&s), -std::f32::consts::FRAC_PI_2);
        s.gun_aim[2] = [-0.25, 0.];
        assert_eq!(heading.value(&s), -std::f32::consts::FRAC_PI_4);
        assert_eq!(Channel::parse("gun-heading-3"), None);
        assert_eq!(Channel::parse("gun-elevation-"), None);
    }
    #[test]
    fn nacelles_follow_the_tiltrotors_own_angle() {
        let nacelle = Channel::parse("nacelle").unwrap();
        assert_eq!(nacelle.value(&state()), 0.);
        let profile =
            tore_world::test_support::powered_profile(tore_formats::aircraft::AircraftId::V22);
        let mut s = State::new(&profile, [0.; 3]).unwrap();
        s.lift_controls.conversion_actual = 90. / 97.5;
        assert!((nacelle.value(&s) - 90.).abs() < 1e-4);
    }
    #[test]
    fn undersides_are_found_near_a_height_and_face_down() {
        let (mut model, _) = Model::parse(&bytes(HEADER)).unwrap();
        // A wing's top at 5 and bottom at 4 over a belly at 0.
        let mut vertices = Vec::new();
        for (height, down) in [(5., false), (4., true), (0., true)] {
            let mut corners = [[0., 0.], [10., 0.], [0., 10.]];
            if down {
                corners.swap(1, 2);
            }
            for [x, y] in corners {
                let mut row = [0f32; VERTEX_BYTES / 4];
                row[..3].copy_from_slice(&[x, y, height]);
                vertices.extend(row.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        model.vertices = vertices;
        model.indices = (0..9u32).flat_map(u32::to_le_bytes).collect();
        model.parts.truncate(1);
        model.parts[0].opaque = 0..9;
        model.parts[0].moves.clear();
        model.parts[0].shown.clear();
        assert_eq!(model.underside([2., 2.], 6., 3.), Some(4.));
        assert_eq!(model.underside([2., 2.], 1., 3.), Some(0.));
        assert_eq!(model.underside([2., 2.], 9., 3.), None);
        assert_eq!(model.underside([8., 8.], 4., 3.), None);
        // The tip between two places is the slanted edge at the nearer one.
        assert_eq!(model.tip([2., 6.], 4.5, 1.), Some([8., 4.5, 2.]));
        assert_eq!(model.tip([2., 6.], 20., 1.), None);
        model.parts[0].shown.push((Channel::Gear, 0.5..1.));
        assert_eq!(model.underside([2., 2.], 4., 3.), None);
        assert_eq!(model.tip([2., 6.], 4.5, 1.), None);
    }
    #[test]
    fn a_pair_of_flames_moves_evenly_to_the_nozzles() {
        let header = HEADER.replace("mesh 3 6", "flame -1 2 3\nmesh 3 6");
        let (model, _) = Model::parse(&bytes(&header)).unwrap();
        assert_eq!(
            model.flame_shift(&[[3., 0., 0.], [5., 0., 0.]]),
            [-1., 2., 3.]
        );
        assert_eq!(
            model.flame_shift(&[[-3., 0., 0.], [-5., 0., 0.]]),
            [1., 2., 3.]
        );
    }
    #[test]
    fn tables_hold_their_ends() {
        let table = [[0., 1.], [0.5, 3.], [1., 0.]];
        for (at, expected) in [(-1., 1.), (0.25, 2.), (0.5, 3.), (0.75, 1.5), (2., 0.)] {
            assert_eq!(interpolate(&table, at), expected);
        }
    }
    #[test]
    fn malformed_models_are_refused() {
        for (from, to) in [
            ("torehd 2", "torehd 1"),
            ("skin test.jpg", "skin ../test.jpg"),
            ("mesh 3 6", "mesh 3 7"),
            ("mesh 3 6", "mesh 4 6"),
            ("body 0 3", "body 0 9"),
            ("body 0 3", "body 1 3"),
            ("flaps", "wings"),
            ("0:0 1:0.5", "1:0 0:0.5"),
            ("1 0 0 0:0", "1 1 0 0:0"),
            ("1:0.5", "1:nan"),
            ("\nend\n", "\n"),
        ] {
            assert!(Model::parse(&bytes(&HEADER.replace(from, to))).is_err());
        }
        let mut wrong = bytes(HEADER);
        *wrong.last_mut().unwrap() = 1;
        assert!(Model::parse(&wrong).is_err());
    }
    #[test]
    fn weather_probes_are_neutral_and_public() {
        let mut palette = [[0, 0, 200]; 256];
        palette[3] = [70; 3];
        palette[0x50] = [80; 3];
        palette[0xa0] = [160; 3];
        assert_eq!(greys(&palette), [0x50, 0xa0]);
    }
}
