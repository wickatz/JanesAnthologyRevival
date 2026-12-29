# Su-33, F-117A, B-2, X-29, Sea Harrier and X-32

> **T.O.R.E: Tasteful Opinionated Reverse Engineered.**
> The thing being reverse engineered is the *experience*, not the executable. We
> trace what a player does and what the game does back, down to the numbers they
> would notice. How the original code achieved it is history: useful evidence,
> never a blueprint. If a sentence below reads like an instruction to reproduce
> the original's internals, it is out of date.
> <!-- tore-header v2 -->

Implementation contract, 2026-12-29. The project owner asked for the aircraft of Advanced
Tactical Fighters that the roster lacked. All six have complete records in the
Fighters Anthology library. Each uses its own PT record through the
[variety flight contract](variety-flight.md); nothing is copied from a similar
aircraft. Values below are `spec-derived` unless marked. Every fit is an agent
decision and says so.

Update, 2026-12-29: the original project added its own F-117A and B-2 before this
work was merged with it. Their flight fits, control surfaces and weapon bays are
now the ones used, and everything below about those two aircraft is history,
except the detailed models. Saved numbers were changed to follow the original
project's; recordings of these aircraft from before the merge do not replay.

## Source records

| Aircraft | PT | Shape | HUD | Cockpit art | Saved number |
| --- | --- | --- | --- | --- | ---: |
| Su-33 Flanker-D | `SU33.PT` | `SU27C.SH` | `SU33CC.HUD` | `~SU33H.PIC` | 72 |
| F-117A Nighthawk | `F117.PT` | `F117.SH` | `F117.HUD` | `~F117H.PIC` | 49 |
| B-2 Spirit | `B2.PT` | `B2.SH` | `B2.HUD` | `~B2H.PIC` | 48 |
| X-29 FSW | `F29.PT` | `F29.SH` | `F29.HUD` | `~F29H.PIC` | 73 |
| Sea Harrier FRS.2 | `SEAHAR.PT` | `SEAH.SH` | `SEAHAR_C.HUD` | `~SEAH.PIC` | 74 |
| X-32 ASTOVL | `ASTOVL.PT` | `AST.SH` | `ASTOVL.HUD` | `~ASTH.PIC` | 75 |

`SU33.PT` names the shape `SU27C.SH`; there is no `SU33.SH`. A detailed model's
file therefore starts with `su27c`. Four PT records leave the HUD name empty
(F-117A, B-2, X-29, X-32); the HUD with the aircraft's own cockpit names is
used, as for the F/A-18D.

## Flight values

| Aircraft | Empty lb | Fuel lb | Max takeoff lb | Military lbf | Burner lbf | G | Roll limit / acceleration / release |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Su-33 | 36,000 | 22,000 | 60,000 | 40,755 | 59,510 | -4 to 9 | 225 / 286 / 571 |
| F-117A | 29,500 | 18,500 | 54,000 | 21,600 | 0 | -3 to 6 | 180 / 214 / 427 |
| B-2 | 100,000 | 180,000 | 400,000 | 114,000 | 0 | -1 to 3 | 45 / 31 / 63 |
| X-29 | 15,980 | 8,120 | 33,600 | 17,687 | 32,000 | -4 to 9 | 225 / 286 / 571 |
| Sea Harrier | 13,000 | 5,060 | 26,200 | 21,500 | 0 | -4 to 7 | 225 / 286 / 571 |
| X-32 | 14,750 | 7,600 | 36,850 | 23,000 | 32,000 | -4 to 9 | 225 / 286 / 571 |

Ground clearance comes from each original shape's lowest wheel at 1/3 ft a
unit: 23/3, 7, 11, 9, 7 and 13/3 ft in the order above.

Fitted: the B-2 turns its nose at the transports' 0.4 a second and settles at
96 percent of its top speed at full power. The other five use the fighters'
values.

The Sea Harrier and the X-32 fly as vectored-thrust jets with the PT's 100 and
120 degree nozzle travel and its 50, 20 and 20 degree a second hover rates.

| Fit | Sea Harrier | X-32 | Reason |
| --- | ---: | ---: | --- |
| Vertical efficiency | 0.92 | 1.0 | Hovers clean with full internal fuel at sea level, 9.5 and 3 percent to spare |
| Gyration radii, ft | 4.3, 8.3, 9.2 | 4.7, 10, 11 | Between the AV-8B and the Yak-141 |
| Span, ft | 25.25 (published) | 32.7 (shape) | Wing in ground effect and roll |
| Half track, ft | 12 | 5 | The shape's outriggers; the X-32's wheels are 1.7 ft out, too close to stand on |

The X-32's record names no lift engine, so none is added: with a full load, or
high up, it needs forward speed. Neither jet hovers with its full default load.

## Stations and equipment

Feet right, forward and up of the reference point, from the PT.

| Aircraft | Station | Default |
| --- | --- | --- |
| Su-33 | gun 3.3, 20, 1.7 | GSh-301, 150 |
| | tunnel | AA-12 x2 |
| | intakes, wings | empty |
| | wingtips 28, -5.3, -2.7 | AA-11 x2 |
| F-117A | bays 3.3 each side, -0.7, -7.3 | Paveway III x1 each |
| B-2 | front bays 5, 11.5, -12.7 | Mk 82 x32 each |
| | rear bays 5, 2.2, -12.7 | Paveway III x4 each |
| X-29 | gun 1.7, 20.3, -2.3 | M61, 720 |
| | centreline 0, 0, -8.3 | 150 gal tank |
| | wings 7.7, -6.3, -5 | AIM-120 x4 |
| | wingtips 20, 1.3, -0.7 | AIM-9X x2 |
| Sea Harrier | body 5, -4.7, -0.7 | ADEN gun pod x2 |
| | centreline | empty, one tank |
| | wings 7.7, -6.7, -4 | AIM-9M x4 |
| | outer wings 11, -8.3, -4 | AIM-120 x2 |
| X-32 | gun 0, 20.7, -1.7 | GAU-13, 385 |
| | bay 0, 0, -9 | AGM-65G x4, LAU-10 x4 |
| | bay 0, 8.3, -9 | AIM-120 x2, AIM-9X x2 |

The Su-33's rows 5 to 7 take the Su-27's station moves
([stores on pylons](stores-on-pylons.md)); its wing is the same (fitted). The
F-117A has no gun and no radar. `SEAHARR.SEE` and `SEAHAR.ECM` hold the same
values as the AV-8B's records and take the same radar and jammer groups.

The ADEN pod follows the SUU-16's rules: it hangs outside, its 500 lb stay
until it is dropped, and its 200 rounds count per pod. Its drawn size, 11 by
1.4 ft, is fitted. A gun pod loads only on an aircraft that owns that pod.

## Drawing

The original shapes use the generic device rig of
[variety animation](variety-animation.md): gear, brake, hook, flame and rudder
where the shape switches them. The F-117A and B-2 also switch their bay doors,
so both join the F-22
family's bay rules: a trigger press opens the doors and the weapon leaves when
they are open. The X-32's two weapon rows are bay rows, so it follows the same
rules (fitted); `AST.SH` itself draws no moving doors.
The Sea Harrier's nose and body wheels
are always drawn; only its outriggers switch.

`B2.SH` compares its split elevon word with strictly-above and strictly-below
tests, which the shape reader now accepts.

### Weapons in the bays

The records put the F-117A's, B-2's and X-32's bay weapons below the belly.
They now hang inside the bays of the detailed models, are drawn while the doors
are open, and leave from there. All places are fitted from the models and are
agent decisions, 2026-12-29. Feet right, up and forward.

| Aircraft, rows | Place | How they hang |
| --- | --- | --- |
| F-117A 4, 5 | 1.35 each side, 0.05, 1.25 | One bomb a side |
| B-2 5, 6 | bay middle 3.75 each side, ceiling -0.9, 14.2 | 32 Mk 82 in rows |
| B-2 7, 8 | the same, 2.6 forward | Four Paveway III in rows |
| X-32 5 to 8 | -1.1, -0.25, 1, -0.1 across, up to 0.05 | One store shown a row |

The B-2's rows fill from the ceiling, each in the gaps of the one above, and the
lowest bomb leaves first. The X-32's bay is about 3.6 ft wide and 1.75 ft deep:
its default load cannot fit, so each row shows only the next store to leave.

### Wingtips and gun pods

The original X-29 shape is drawn about a third too wide. The detailed model has
the true span, so its tip missiles are drawn at that model's tips, 1.5 ft
forward of the shared rail place (fitted). They are still released from the
record's place, 20 ft out. The Sea Harrier's two ADEN pods hang under the belly
1.9 ft each side of its middle, 3 ft aft of the reference point (fitted; the
record is 5 ft out, beside the body).

The gunsight glass outlines and mirror places are fitted to the imported
cockpit art. The B-2's cockpit has no glass: its HUD shows through the whole
windscreen.

## Not included

- Split elevon drag rudders on the B-2, and moving flaps and slats.
- A lift fan or lift engine on the X-32.
- Lower radar visibility for the F-117A and B-2 beyond their records.
