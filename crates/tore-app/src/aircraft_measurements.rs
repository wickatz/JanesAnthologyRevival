//! `--aircraft-measurements OUT.json`: the imported exteriors' extents, for
//! fitting detailed models over them (docs/spec/detailed-models.md). It writes
//! measurements only, no retail geometry.
use crate::{AppResult, aircraft::Airframe, flight::State};
use std::{collections::BTreeMap, path::Path};
use tore_formats::{aircraft::AircraftId, shape::Face};

/// Lowest and highest right, forward and up of some points, source units.
fn bounds<'a>(points: impl Iterator<Item = &'a [f32; 3]>) -> Option<[[f32; 3]; 2]> {
    points.fold(None, |all, p| {
        let [low, high] = all.unwrap_or([*p; 2]);
        Some([
            std::array::from_fn(|i| low[i].min(p[i])),
            std::array::from_fn(|i| high[i].max(p[i])),
        ])
    })
}
/// The bounds of each group of faces `after` has and `before` does not.
fn added(before: &[Face], after: &[Face]) -> Vec<[[f32; 3]; 2]> {
    let mut boxes: Vec<[[f32; 3]; 2]> = Vec::new();
    for face in after {
        if before.iter().any(|f| f.address == face.address) {
            continue;
        }
        let Some(mut bound) = bounds(face.positions.iter()) else {
            continue;
        };
        while let Some(i) = boxes
            .iter()
            .position(|b| (0..3).all(|k| b[0][k] <= bound[1][k] && bound[0][k] <= b[1][k]))
        {
            let other = boxes.swap_remove(i);
            bound = [
                std::array::from_fn(|k| bound[0][k].min(other[0][k])),
                std::array::from_fn(|k| bound[1][k].max(other[1][k])),
            ];
        }
        boxes.push(bound);
    }
    boxes
}

pub fn run(data: &BTreeMap<String, Vec<u8>>, out: &Path) -> AppResult<()> {
    let mut all = serde_json::Map::new();
    for id in AircraftId::ALL {
        let airframe = Airframe::load(data, id)?;
        let mut neutral = State::new(&airframe.profile, [0.; 3])?;
        neutral.exhaust = 0.;
        neutral.gear = 0.;
        neutral.flaps = 0.;
        neutral.brake = 0.;
        neutral.hook = 0.;
        neutral.bay = 0.;
        neutral.elevator = 0.;
        neutral.rudder = 0.;
        neutral.aileron = 0.;
        let base = airframe.animation_faces(&neutral);
        let device = |set: fn(&mut State)| {
            let mut s = neutral.clone();
            set(&mut s);
            added(&base, &airframe.animation_faces(&s))
        };
        // Outline: the bounds of every ten-unit slice from tail to nose.
        let mut slices: BTreeMap<i32, Vec<[f32; 3]>> = BTreeMap::new();
        for p in base.iter().flat_map(|f| &f.positions) {
            slices
                .entry((p[1] / 10.).floor() as i32)
                .or_default()
                .push(*p);
        }
        let entry = serde_json::json!({
            "label": airframe.profile.id.label(),
            "units_per_foot": 1. / airframe.animation_scale(),
            "faces": base.len(),
            "body": bounds(base.iter().flat_map(|f| &f.positions)),
            "slices": slices.values().map(|p| bounds(p.iter())).collect::<Vec<_>>(),
            "gear": device(|s| s.gear = 1.),
            "flame": device(|s| s.exhaust = 1.),
            "brake": device(|s| s.brake = 1.),
            "hook": device(|s| s.hook = 1.),
            "bay": device(|s| s.bay = 1.),
            "hardpoints": airframe.profile.hardpoints.iter().map(|h| h.position).collect::<Vec<_>>(),
        });
        all.insert(airframe.profile.shape.clone(), entry);
    }
    std::fs::write(out, serde_json::to_vec(&all)?)?;
    println!("Measured {} aircraft", all.len());
    Ok(())
}
