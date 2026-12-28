//! Optional detailed exterior models, loaded as data beside the imported art.
//!
//! A model is project artwork, never retail data: `assets/aircraft/models/`
//! holds `<stem>.hdm` (mesh and hinges, text) and its skin (binary PPM). An
//! aircraft without one keeps its imported exterior.
//! See docs/spec/detailed-models.md for the format.
use crate::{AppResult, flight::State};
use std::{collections::BTreeMap, path::Path};
use tore_formats::Pic;

const MAX_VERTICES: usize = 1 << 16;
const MAX_TRIANGLES: usize = 16_384;
const MAX_FILE: u64 = 32 * 1024 * 1024;
/// The first palette entry a skin may use. Lower ones are private to cockpit art.
const FIRST_COLOR: usize = 0x40;

/// One mesh corner in source units: right, forward, up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// Texel position in the shared aircraft atlas, normalized once installed.
    pub uv: [f32; 2],
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Channel {
    Flaps,
    Aileron,
    Elevator,
    Rudder,
    Bay,
}
impl Channel {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "flaps" => Self::Flaps,
            "aileron" => Self::Aileron,
            "elevator" => Self::Elevator,
            "rudder" => Self::Rudder,
            "bay" => Self::Bay,
            _ => return None,
        })
    }
    fn value(self, s: &State) -> f64 {
        match self {
            Self::Flaps => s.flaps,
            Self::Aileron => s.aileron,
            Self::Elevator => s.elevator,
            Self::Rudder => s.rudder,
            Self::Bay => s.bay,
        }
    }
}
struct Joint {
    pivot: [f32; 3],
    axis: [f32; 3],
    /// Radians at full travel for each control that drives the joint.
    drive: Vec<(Channel, f64)>,
}
struct Part {
    name: String,
    joint: Option<Joint>,
    triangles: Vec<[usize; 3]>,
}
pub struct Model {
    vertices: Vec<Vertex>,
    parts: Vec<Part>,
}
/// One posed triangle and whether it is cockpit glazing.
pub struct Triangle {
    pub corners: [Vertex; 3],
    pub glass: bool,
}

impl Model {
    /// The installed model for an aircraft, with its skin added to `atlas`, or
    /// `None` when no asset folder has one.
    pub fn load(stem: &str, atlas: &mut Pic, palette: &[[u8; 3]; 256]) -> AppResult<Option<Self>> {
        let name = stem.to_ascii_lowercase();
        for root in crate::engine_material::asset_roots()? {
            let folder = root.join("aircraft/models");
            let Some(text) = read(&folder.join(format!("{name}.hdm")))? else {
                continue;
            };
            let (mut model, skin) = Self::parse(std::str::from_utf8(&text)?)?;
            let pixels = read(&folder.join(&skin))?
                .ok_or_else(|| format!("detailed model skin {skin} is missing"))?;
            model.install(&Skin::parse(&pixels)?, atlas, palette)?;
            return Ok(Some(model));
        }
        Ok(None)
    }
    /// The mesh and the file name of its skin.
    fn parse(text: &str) -> AppResult<(Self, String)> {
        let mut lines = text.lines();
        if lines.next() != Some("torehd 1") {
            return Err("unsupported detailed model version".into());
        }
        let mut skin = None;
        let mut joints = BTreeMap::new();
        let mut vertices = Vec::new();
        let mut parts: Vec<Part> = Vec::new();
        let mut triangles = 0;
        for (number, line) in lines.enumerate() {
            let bad = || format!("detailed model line {}: {line}", number + 2);
            let mut words = line.split_whitespace();
            let Some(kind) = words.next() else { continue };
            let words: Vec<_> = words.collect();
            match (kind, words.as_slice()) {
                ("skin", [file, ..]) if !file.contains(['/', '\\']) => {
                    skin = Some((*file).to_string());
                }
                ("joint", [name, rest @ ..]) if rest.len() > 6 => {
                    let v = numbers::<6>(&rest[..6]).ok_or_else(bad)?;
                    let axis = [v[3], v[4], v[5]];
                    if (length(axis) - 1.).abs() > 0.01 {
                        return Err(bad().into());
                    }
                    let mut drive = Vec::new();
                    for word in &rest[6..] {
                        let (channel, angle) = word.split_once('=').ok_or_else(bad)?;
                        let angle: f64 = angle.parse()?;
                        if !angle.is_finite() {
                            return Err(bad().into());
                        }
                        drive.push((Channel::parse(channel).ok_or_else(bad)?, angle));
                    }
                    let joint = Joint {
                        pivot: [v[0], v[1], v[2]],
                        axis,
                        drive,
                    };
                    joints.insert((*name).to_string(), joint);
                }
                ("v", words) if words.len() == 8 && vertices.len() < MAX_VERTICES => {
                    let v = numbers::<8>(words).ok_or_else(bad)?;
                    vertices.push(Vertex {
                        position: [v[0], v[1], v[2]],
                        normal: [v[3], v[4], v[5]],
                        uv: [v[6], v[7]],
                    });
                }
                ("part", [name]) => parts.push(Part {
                    name: (*name).to_string(),
                    joint: joints.remove(*name),
                    triangles: Vec::new(),
                }),
                ("t", [a, b, c]) if triangles < MAX_TRIANGLES => {
                    let corners = [a.parse()?, b.parse()?, c.parse()?];
                    if corners.iter().any(|i| *i >= vertices.len()) {
                        return Err(bad().into());
                    }
                    parts.last_mut().ok_or_else(bad)?.triangles.push(corners);
                    triangles += 1;
                }
                _ => return Err(bad().into()),
            }
        }
        if triangles == 0 {
            return Err("detailed model has no triangles".into());
        }
        if let Some(name) = joints.keys().next() {
            return Err(format!("detailed model joint {name} moves no part").into());
        }
        let skin = skin.ok_or("detailed model names no skin")?;
        Ok((Self { vertices, parts }, skin))
    }
    /// Append the skin below the imported atlas, matched to the game palette so
    /// weather, night and haze treat it like imported artwork.
    fn install(&mut self, skin: &Skin, atlas: &mut Pic, palette: &[[u8; 3]; 256]) -> AppResult<()> {
        let old = [atlas.width, atlas.height];
        let width = old[0].max(skin.width);
        let height = old[1] + skin.height;
        if width > 8192 || height > 8192 {
            return Err("detailed model skin exceeds the supported atlas size".into());
        }
        let mut pixels = vec![255; width * height];
        let mut mask = vec![false; width * height];
        for y in 0..old[1] {
            let (to, from) = (y * width, y * old[0]);
            pixels[to..to + old[0]].copy_from_slice(&atlas.pixels[from..from + old[0]]);
            mask[to..to + old[0]].copy_from_slice(&atlas.mask[from..from + old[0]]);
        }
        let mut matched = BTreeMap::new();
        for (i, rgb) in skin.pixels.iter().enumerate() {
            let at = (old[1] + i / skin.width) * width + i % skin.width;
            pixels[at] = *matched
                .entry(*rgb)
                .or_insert_with(|| nearest(*rgb, palette));
            mask[at] = true;
        }
        atlas.width = width;
        atlas.height = height;
        atlas.pixels = pixels;
        atlas.mask = mask;
        for v in &mut self.vertices {
            v.uv = [
                v.uv[0] / width as f32,
                (v.uv[1] + old[1] as f32) / height as f32,
            ];
        }
        Ok(())
    }
    pub fn triangle_count(&self) -> usize {
        self.parts.iter().map(|p| p.triangles.len()).sum()
    }
    /// Every triangle with its control surface or door moved to the state.
    pub fn posed<'a>(&'a self, s: &'a State) -> impl Iterator<Item = Triangle> + 'a {
        self.parts
            .iter()
            // The bay interior is sealed behind its doors until they move.
            .filter(|part| s.bay > 0. || part.name != "bay_roof")
            .flat_map(move |part| {
                let turn = part.joint.as_ref().map(|joint| {
                    let angle: f64 = joint.drive.iter().map(|(c, a)| c.value(s) * a).sum();
                    (joint, (angle as f32).sin_cos())
                });
                let place = move |index: usize| {
                    let mut v = self.vertices[index];
                    if let Some((joint, (sin, cos))) = turn {
                        let arm = std::array::from_fn(|i| v.position[i] - joint.pivot[i]);
                        let arm = rotate(arm, joint.axis, sin, cos);
                        v.position = std::array::from_fn(|i| joint.pivot[i] + arm[i]);
                        v.normal = rotate(v.normal, joint.axis, sin, cos);
                    }
                    v
                };
                part.triangles.iter().map(move |t| Triangle {
                    corners: t.map(place),
                    glass: part.name == "canopy",
                })
            })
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
    for (value, word) in out.iter_mut().zip(words) {
        *value = word.parse().ok().filter(|v: &f32| v.is_finite())?;
    }
    Some(out)
}
fn length(v: [f32; 3]) -> f32 {
    v.iter().map(|c| c * c).sum::<f32>().sqrt()
}
fn rotate(p: [f32; 3], axis: [f32; 3], sin: f32, cos: f32) -> [f32; 3] {
    let dot: f32 = axis.iter().zip(p).map(|(a, b)| a * b).sum();
    let cross = [
        axis[1] * p[2] - axis[2] * p[1],
        axis[2] * p[0] - axis[0] * p[2],
        axis[0] * p[1] - axis[1] * p[0],
    ];
    std::array::from_fn(|i| p[i] * cos + cross[i] * sin + axis[i] * dot * (1. - cos))
}
fn nearest(rgb: [u8; 3], palette: &[[u8; 3]; 256]) -> u8 {
    let distance = |i: usize| -> i32 {
        (0..3)
            .map(|c| (i32::from(palette[i][c]) - i32::from(rgb[c])).pow(2))
            .sum()
    };
    // 255 is the transparent index.
    (FIRST_COLOR..255)
        .min_by_key(|i| distance(*i))
        .map_or(0, |i| i as u8)
}

struct Skin {
    width: usize,
    height: usize,
    pixels: Vec<[u8; 3]>,
}
impl Skin {
    /// Binary PPM with the plain header the model tools write (no comments).
    fn parse(bytes: &[u8]) -> AppResult<Self> {
        let mut fields = bytes.splitn(4, |b| *b == b'\n');
        let mut field = || fields.next().ok_or("truncated detailed model skin");
        if field()? != b"P6" {
            return Err("detailed model skin is not a binary PPM".into());
        }
        let size = std::str::from_utf8(field()?)?;
        let (width, height) = size.split_once(' ').ok_or("invalid skin size")?;
        let (width, height): (usize, usize) = (width.parse()?, height.parse()?);
        if field()? != b"255" || !(1..=4096).contains(&width) || !(1..=4096).contains(&height) {
            return Err("unsupported detailed model skin".into());
        }
        let data = field()?;
        if data.len() != width * height * 3 {
            return Err("detailed model skin has the wrong length".into());
        }
        let pixels = data.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
        Ok(Self {
            width,
            height,
            pixels,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const TEXT: &str = "torehd 1\nskin test.ppm 2 1\n\
        joint flap_r 0 -2 0 1 0 0 flaps=0.5\n\
        v 0 0 0 0 0 1 0.5 0.5\nv 1 0 0 0 0 1 1.5 0.5\nv 0 -4 0 0 0 1 0.5 0.5\n\
        part canopy\nt 0 1 2\npart flap_r\nt 0 1 2\npart bay_roof\nt 0 1 2\n";
    fn state() -> State {
        State::new(&tore_world::test_support::profile(), [0.; 3]).unwrap()
    }
    #[test]
    fn joints_turn_their_own_part_and_leave_the_rest() {
        let (model, skin) = Model::parse(TEXT).unwrap();
        assert_eq!((skin.as_str(), model.triangle_count()), ("test.ppm", 3));
        let mut s = state();
        s.flaps = 1.;
        s.bay = 0.;
        let posed: Vec<_> = model.posed(&s).collect();
        // The closed bay hides its interior.
        assert_eq!(posed.len(), 2);
        assert!(posed[0].glass && !posed[1].glass);
        assert_eq!(posed[0].corners[2].position, [0., -4., 0.]);
        let tip = posed[1].corners[2].position;
        assert!((tip[1] - (-2. - 2. * 0.5f32.cos())).abs() < 1e-5);
        assert!((tip[2] + 2. * 0.5f32.sin()).abs() < 1e-5);
        assert!((length(posed[1].corners[2].normal) - 1.).abs() < 1e-5);
        s.bay = 1.;
        assert_eq!(model.posed(&s).count(), 3);
    }
    #[test]
    fn skin_extends_the_atlas_without_moving_imported_texels() {
        let mut palette = [[0; 3]; 256];
        palette[10] = [200; 3];
        palette[0x99] = [150; 3];
        palette[255] = [200; 3];
        palette[0x92] = [210; 3];
        let mut atlas = Pic {
            width: 1,
            height: 2,
            pixels: vec![7, 8],
            mask: vec![true; 2],
            palette: Vec::new(),
            glyphs: Vec::new(),
        };
        let (mut model, _) = Model::parse(TEXT).unwrap();
        let skin = Skin::parse(b"P6\n2 1\n255\n\x96\x96\x96\xc8\xc8\xc8").unwrap();
        model.install(&skin, &mut atlas, &palette).unwrap();
        assert_eq!((atlas.width, atlas.height), (2, 3));
        // Private cockpit colors and the transparent index are never chosen.
        assert_eq!(atlas.pixels, [7, 255, 8, 255, 0x99, 0x92]);
        assert_eq!(atlas.mask, [true, false, true, false, true, true]);
        assert_eq!(model.vertices[1].uv, [0.75, 2.5 / 3.]);
    }
    #[test]
    fn malformed_models_are_refused() {
        for text in [
            "torehd 2\n",
            "torehd 1\nskin a.ppm\n",
            "torehd 1\nskin ../a.ppm\n",
            "torehd 1\nskin a.ppm\npart body\nt 0 1 2\n",
            "torehd 1\nskin a.ppm\nv 0 0 0 0 0 nan 0 0\n",
            &TEXT.replace("part flap_r", "part flap_x"),
            &TEXT.replace("flaps=", "wings="),
        ] {
            assert!(Model::parse(text).is_err(), "{text}");
        }
        assert!(Skin::parse(b"P6\n2 1\n255\n123").is_err());
    }
}
