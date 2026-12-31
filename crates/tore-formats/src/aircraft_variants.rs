//! Aircraft the original never had, built at run time from a donor's record:
//! the F-35A, F-35B and F-35C from the X-32's, the SR-71 from the F-4E's, the
//! F-47 and our own XR-10 Nightjar from the F-22's.
//! The donor supplies the cockpit, HUD, sounds, damage art and every field not
//! replaced here. Which numbers are published, fitted or our choice, with
//! their sources: docs/spec/f35-sr71.md and docs/spec/f47-xr10.md. No retail value is written here.
use super::{Aircraft, AircraftId, Envelope, Hardpoint, Token};
use crate::{Result, invalid};
use std::collections::BTreeMap;

/// Names of a runtime variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    pub donor: AircraftId,
    /// Its selection key, which is also its detailed model's file name.
    pub key: &'static str,
    /// Short and long names.
    pub names: (&'static str, &'static str),
}

/// The variant `id` is, or none for an aircraft with its own record. The
/// F/A-XX predates this table and keeps its own rules.
pub fn of(id: AircraftId) -> Option<Variant> {
    use AircraftId::*;
    let (donor, key, names) = match id {
        F35a => (X32, "f35a", ("F-35A", "F-35A Lightning II")),
        F35b => (X32, "f35b", ("F-35B", "F-35B Lightning II")),
        F35c => (X32, "f35c", ("F-35C", "F-35C Lightning II")),
        Sr71 => (F4E, "sr71", ("SR-71", "SR-71A Blackbird")),
        F47 => (F22, "f47", ("F-47", "F-47 NGAD")),
        Xr10 => (F22, "xr10", ("XR-10", "XR-10 Nightjar")),
        _ => return None,
    };
    Some(Variant { donor, key, names })
}

/// Where the detailed model's nozzles are, feet out to the right, forward and
/// up, for models that do not move the donor's flames themselves (read from
/// the models).
pub fn nozzle(id: AircraftId) -> Option<[f32; 3]> {
    use AircraftId::*;
    Some(match id {
        F35a | F35b | F35c => [0., -19.8, 2.94],
        Sr71 => [13.82, -44.5, -1.25],
        F47 | Faxx => [3.77, -16.3, 0.79],
        Xr10 => [1.97, -20.1, -1.97],
        _ => return None,
    })
}

/// The imported shape that stands for `store` on `id`, where the store's own
/// does not fit: the game draws its JDAMs as wide-winged laser bombs, longer
/// than an F-35's bay. The Mk 84's body is a GBU-31's; the small JDAM's is
/// the nearest to a GBU-32's.
pub fn store_shape(id: AircraftId, store: &str) -> Option<&'static str> {
    if of(id)?.donor != AircraftId::X32 {
        return None;
    }
    match store {
        "GBU29.JT" | "GBU29P.JT" => Some("MK84.SH"),
        "GBU30.JT" => Some("GB38.SH"),
        _ => None,
    }
}

const KNOT: f64 = 1.68781;

/// Air density as a share of sea level's, standard atmosphere to 105,000 ft.
fn density_ratio(feet: f64) -> f64 {
    if feet <= 36_089. {
        (1. - 6.875_59e-6 * feet).powf(4.2559)
    } else if feet <= 65_617. {
        0.297_076 * (-(feet - 36_089.) / 20_806.).exp()
    } else {
        (0.978_261 + feet / 659_515.).powf(-35.163_2)
    }
}
/// The speed of sound, feet a second.
fn sound(feet: f64) -> f64 {
    let kelvin = if feet <= 36_089. {
        288.15 - 0.001_981_2 * feet
    } else if feet <= 65_617. {
        216.65
    } else {
        216.65 + 0.000_304_8 * (feet - 65_617.)
    };
    65.77 * kelvin.sqrt()
}

/// A speed envelope from the figures that define one.
struct Limits {
    /// Slowest level flight at empty weight and 1 G, knots equivalent.
    stall: f64,
    /// Fastest, knots equivalent.
    pressure: f64,
    /// Fastest Mach number against height, straight lines between.
    mach: &'static [(f64, f64)],
}
impl Limits {
    fn mach(&self, feet: f64) -> f64 {
        let after = self.mach.partition_point(|(h, _)| *h <= feet);
        if after == 0 {
            return self.mach[0].1;
        }
        let (h0, m0) = self.mach[after - 1];
        self.mach
            .get(after)
            .map_or(m0, |(h1, m1)| m0 + (m1 - m0) * (feet - h0) / (h1 - h0))
    }
    /// The row of `g`: its slow side going up, then its fast side coming down.
    fn row(&self, g: i32, ceiling: f64) -> Envelope {
        const STEPS: i32 = 8;
        let heights: Vec<f64> = (0..=STEPS)
            .map(|k| (ceiling * f64::from(k) / f64::from(STEPS)).round())
            .collect();
        // Zero G needs less lift than level flight, but never none here.
        let load = if g == 0 {
            0.7
        } else {
            f64::from(g.abs()).sqrt()
        };
        let true_speed = |knots: f64, h: f64| knots * KNOT / density_ratio(h).sqrt();
        let slow = heights
            .iter()
            .map(|&h| [true_speed(self.stall * load, h).round(), h]);
        let fast = heights.iter().rev().map(|&h| {
            let top = true_speed(self.pressure, h).min(self.mach(h) * sound(h));
            [top.round(), h]
        });
        Envelope {
            g,
            points: slow.chain(fast).collect(),
        }
    }
}

fn set(map: &mut BTreeMap<String, Token>, key: &str, value: i32) -> Result<()> {
    let token = map
        .get_mut(key)
        .ok_or_else(|| invalid(&format!("variant donor lacks {key}")))?;
    token.value = value.to_string();
    if token.number()? != value {
        return Err(invalid(&format!("variant {key} does not fit its field")));
    }
    Ok(())
}

fn row(
    location: u8,
    flags: i32,
    position: [i32; 3],
    store: Option<&str>,
    count: i32,
    weight_class: i32,
) -> Hardpoint {
    Hardpoint {
        location,
        flags,
        position,
        store: store.map(Into::into),
        count,
        weight_class,
        slew: [0; 4],
    }
}
/// A fixed sensor, jammer or gun.
fn fixed(position: [i32; 3], store: &str, count: i32) -> Hardpoint {
    row(1, 8, position, Some(store), count, 0)
}

/// Rows of the F-35's stores, after its sensors.
pub const F35_BOMBS: usize = 4;
pub const F35_MISSILES: usize = 5;
pub const F35_RAILS: usize = 6;
pub const F35_INNER: usize = 7;
pub const F35_MIDDLE: usize = 8;

/// Two sides; missiles of every guidance, bombs, pods.
const ALL_STORES: i32 = 0x5e4;
/// Two sides; active radar missiles.
const ACTIVE_RADAR: i32 = 0x24;
/// Two sides; infrared missiles.
const INFRARED: i32 = 0x84;

/// `donor`, already carrying the variant's identity, given its own figures.
pub(super) fn apply(mut a: Aircraft) -> Result<Aircraft> {
    let Some(variant) = of(a.id) else {
        return Ok(a);
    };
    a.name = variant.names.0.into();
    match a.id {
        AircraftId::Sr71 => blackbird(&mut a)?,
        AircraftId::F47 => penetrator(&mut a)?,
        AircraftId::Xr10 => nightjar(&mut a)?,
        _ => lightning(&mut a)?,
    }
    Ok(a)
}

fn lightning(a: &mut Aircraft) -> Result<()> {
    use AircraftId::{F35a, F35b, F35c};
    // Empty weight, internal fuel, largest takeoff weight, G limit, stall.
    let (empty, fuel, takeoff, g_limit, stall) = match a.id {
        F35a => (29_300, 18_250, 70_000, 9, 110.),
        F35b => (32_300, 13_500, 60_000, 7, 114.),
        _ => (34_800, 19_750, 70_000, 7, 102.),
    };
    for (key, value) in [("weight", empty), ("hitPoints", 116), ("sigs[3]", 12)] {
        set(&mut a.object, key, value)?;
    }
    for (key, value) in [
        ("internalFuel", fuel),
        ("maxTakeoffWeight", takeoff),
        ("thrust", 28_000),
        ("aftThrust", 43_000),
        ("fuelConsumption", 3),
        ("aftFuelConsumption", 21),
        ("envMax", g_limit),
    ] {
        set(&mut a.fields, key, value)?;
    }
    if a.id == F35b {
        set(&mut a.fields, "vtLimitDown", -95)?;
    } else {
        for key in ["vtLimitUp", "vtLimitDown", "vtSpeed"] {
            set(&mut a.fields, key, 0)?;
        }
    }
    if a.id == F35c {
        let flags = a.fields["flags"].number()?;
        set(&mut a.fields, "flags", flags | 2)?;
    }
    let limits = Limits {
        stall,
        pressure: 700.,
        mach: &[(0., 1.06), (36_000., 1.6)],
    };
    // The donor's own ceilings at each G, brought down to 50,000 ft at 1 G.
    let top = |e: &Envelope| e.points.iter().map(|p| p[1]).fold(0., f64::max);
    let level = a
        .envelopes
        .iter()
        .find(|e| e.g == 1)
        .map(top)
        .filter(|h| *h > 0.)
        .ok_or_else(|| invalid("variant donor lacks a 1 G envelope"))?;
    a.envelopes = a
        .envelopes
        .iter()
        .filter(|e| e.g <= g_limit)
        .map(|e| limits.row(e.g, top(e) / level * 50_000.))
        .collect();
    let mut rows = vec![
        fixed([0, 0, 0], "VIS340.SEE", 1),
        fixed([0, 0, 0], "F22R.SEE", 1),
        fixed([0, 0, -50], "F22.ECM", 1),
        fixed([0, 0, 0], "AV8IR.SEE", 1),
    ];
    let jump = a.id == F35b;
    let (bomb, bay_class) = if jump {
        ("GBU30.JT", 14)
    } else {
        ("GBU29.JT", 25)
    };
    rows.extend([
        row(3, ALL_STORES, [11, 0, 0], Some(bomb), 2, bay_class),
        row(3, ACTIVE_RADAR, [6, 2, 0], Some("AIM120.JT"), 2, 4),
        row(4, INFRARED, [40, 10, -20], Some("AIM9X.JT"), 2, 3),
        row(4, ALL_STORES, [23, 9, -14], None, 2, 50),
        row(
            4,
            ALL_STORES,
            [31, 10, -18],
            None,
            2,
            if jump { 15 } else { 25 },
        ),
    ]);
    if a.id == F35a {
        rows.push(fixed([-13, 15, 22], "GAU12.JT", 180));
    }
    a.hardpoints = rows;
    Ok(())
}

fn blackbird(a: &mut Aircraft) -> Result<()> {
    for (key, value) in [
        ("weight", 67_500),
        ("hitPoints", 160),
        ("maxVisDist", 500),
        ("sigs[0]", 170),
        ("sigs[1]", 170),
        ("sigs[2]", 250),
        ("sigs[3]", 60),
    ] {
        set(&mut a.object, key, value)?;
    }
    for (key, value) in [
        ("internalFuel", 80_285),
        ("maxTakeoffWeight", 172_000),
        ("thrust", 50_000),
        ("aftThrust", 68_000),
        ("fuelConsumption", 6),
        ("aftFuelConsumption", 15),
        ("loadedDrag", 10),
        ("envMin", -1),
        ("envMax", 3),
        ("_brv.x.min", -60),
        ("_brv.x.max", 60),
        ("_brv.x.acc", 60),
        ("_brv.x.dacc", 120),
    ] {
        set(&mut a.fields, key, value)?;
    }
    let limits = Limits {
        stall: 130.,
        pressure: 500.,
        mach: &[(0., 3.4)],
    };
    a.envelopes = [
        (-1, 50_000.),
        (0, 87_000.),
        (1, 87_000.),
        (2, 76_000.),
        (3, 50_000.),
    ]
    .map(|(g, ceiling)| limits.row(g, ceiling))
    .into();
    a.hardpoints = vec![
        fixed([0, 0, 0], "VIS340.SEE", 1),
        fixed([0, 0, -100], "F18.ECM", 1),
    ];
    Ok(())
}

/// The F-47. Only its speed class, reach and stealth are published; every
/// number is our guess.
fn penetrator(a: &mut Aircraft) -> Result<()> {
    set(&mut a.object, "weight", 42_000)?;
    for (key, value) in [
        ("internalFuel", 30_000),
        ("maxTakeoffWeight", 86_000),
        ("thrust", 62_000),
        ("aftThrust", 88_000),
        ("fuelConsumption", 7),
        ("aftFuelConsumption", 42),
        ("_brv.x.min", -220),
        ("_brv.x.max", 220),
        ("_brv.x.acc", 300),
        ("_brv.x.dacc", 600),
    ] {
        set(&mut a.fields, key, value)?;
    }
    let limits = Limits {
        stall: 115.,
        pressure: 780.,
        mach: &[(0., 1.18), (36_000., 2.3)],
    };
    let ceiling = |g: i32| match g {
        ..=1 => 65_000.,
        _ => 65_000. - 5_250. * f64::from(g - 1),
    };
    a.envelopes = (-3..=9).map(|g| limits.row(g, ceiling(g))).collect();
    a.hardpoints = vec![
        fixed([0, 0, 0], "VIS340.SEE", 1),
        fixed([0, 0, 0], "F22R.SEE", 1),
        fixed([0, 0, -50], "F22.ECM", 1),
        fixed([0, 0, 0], "AV8IR.SEE", 1),
        row(3, ACTIVE_RADAR, [5, -4, 11], Some("AIM120.JT"), 2, 4),
        row(3, ALL_STORES, [8, -7, 11], Some("AIM120.JT"), 2, 14),
        fixed([11, 3, 50], "M61.JT", 480),
    ];
    Ok(())
}

/// The XR-10 Nightjar, our own unarmed research jet. Every number is ours.
fn nightjar(a: &mut Aircraft) -> Result<()> {
    for (key, value) in [("weight", 40_000), ("maxVisDist", 500), ("sigs[2]", 250)] {
        set(&mut a.object, key, value)?;
    }
    for (key, value) in [
        ("internalFuel", 50_000),
        ("maxTakeoffWeight", 95_000),
        ("thrust", 60_000),
        ("aftThrust", 150_000),
        ("fuelConsumption", 6),
        ("aftFuelConsumption", 30),
        ("envMin", -1),
        ("envMax", 4),
        ("_brv.x.min", -90),
        ("_brv.x.max", 90),
        ("_brv.x.acc", 90),
        ("_brv.x.dacc", 180),
    ] {
        set(&mut a.fields, key, value)?;
    }
    let limits = Limits {
        stall: 125.,
        pressure: 960.,
        mach: &[(0., 1.35), (30_000., 2.8), (60_000., 7.), (80_000., 10.8)],
    };
    a.envelopes = [
        (-1, 80_000.),
        (0, 97_000.),
        (1, 97_000.),
        (2, 92_000.),
        (3, 86_000.),
        (4, 60_000.),
    ]
    .map(|(g, ceiling)| limits.row(g, ceiling))
    .into();
    a.hardpoints = vec![
        fixed([0, 0, 0], "VIS340.SEE", 1),
        fixed([0, 0, -80], "F22.ECM", 1),
    ];
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVERY: [AircraftId; 6] = AircraftId::VARIANTS;

    #[test]
    fn a_variant_has_a_donor_a_key_and_names_of_its_own() {
        let mut keys = std::collections::BTreeSet::new();
        for id in AircraftId::SELECTABLE {
            assert!(keys.insert(id.selection_key()), "{id:?} key");
            assert_eq!(of(id).is_some(), EVERY.contains(&id), "{id:?}");
        }
        for id in EVERY {
            let variant = of(id).unwrap();
            assert!(AircraftId::ALL.contains(&variant.donor));
            assert!(!AircraftId::ALL.contains(&id));
            assert_eq!(id.source(), variant.donor);
            assert_eq!(id.pt(), variant.donor.pt());
            assert_eq!(id.stem(), variant.donor.stem());
            assert_eq!(id.model_stem(), variant.key);
            assert_eq!(AircraftId::parse(variant.key).unwrap(), id);
            assert_ne!(id.label(), variant.donor.label());
            assert!(nozzle(id).is_some());
        }
        assert_eq!(AircraftId::X32.model_stem(), AircraftId::X32.stem());
        assert!(AircraftId::F35b.is_powered_lift());
        assert!(!AircraftId::F35a.is_powered_lift() && !AircraftId::F35c.is_powered_lift());
        assert_eq!(AircraftId::F35a.gun(), Some("GAU12.JT"));
        assert!(AircraftId::F35b.guns().is_empty() && AircraftId::Sr71.guns().is_empty());
        assert_eq!(AircraftId::Sr71.radar(), None);
    }

    #[test]
    fn the_air_is_the_standard_atmosphere() {
        for (feet, ratio, speed) in [
            (0., 1., 1116.4),
            (20_000., 0.5328, 1036.9),
            (36_089., 0.2971, 968.1),
            (60_000., 0.0941, 968.1),
            (80_000., 0.0355, 978.),
        ] {
            assert!((density_ratio(feet) / ratio - 1.).abs() < 0.01, "{feet}");
            assert!((sound(feet) / speed - 1.).abs() < 0.005, "{feet}");
        }
    }

    #[test]
    fn a_row_encloses_level_flight_and_keeps_both_speed_limits() {
        let limits = Limits {
            stall: 130.,
            pressure: 500.,
            mach: &[(0., 3.4)],
        };
        let row = limits.row(1, 87_000.);
        let (slow, fast) = row.speeds(0.).unwrap();
        assert!((slow / KNOT - 130.).abs() < 1. && (fast / KNOT - 500.).abs() < 1.);
        for feet in [10_000., 40_000., 80_000., 86_000.] {
            let (slow, fast) = row.speeds(feet).unwrap();
            assert!(slow < fast, "{feet}");
            assert!(fast <= 3.42 * sound(feet), "{feet}");
        }
        let mach = |h: f64| row.speeds(h).unwrap().1 / sound(h);
        assert!(mach(80_000.) > 3.2 && mach(30_000.) < 1.6);
        assert!(row.speeds(88_000.).is_none());
        // More G needs more speed, at a lower ceiling.
        let hard = limits.row(3, 50_000.);
        assert!(hard.speeds(20_000.).unwrap().0 > row.speeds(20_000.).unwrap().0);
    }

    #[test]
    fn only_the_f35s_draw_their_bombs_with_another_shape() {
        assert_eq!(store_shape(AircraftId::F35a, "GBU29.JT"), Some("MK84.SH"));
        assert_eq!(store_shape(AircraftId::F35b, "GBU30.JT"), Some("GB38.SH"));
        assert_eq!(store_shape(AircraftId::F35a, "AIM120.JT"), None);
        assert_eq!(store_shape(AircraftId::B2, "GBU29.JT"), None);
        assert_eq!(store_shape(AircraftId::Sr71, "GBU29.JT"), None);
    }
}
