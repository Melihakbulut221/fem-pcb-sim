# The project file

A project is one JSON file next to the board. `fempcb init board` writes a
starting point; `fempcb run project.json` runs it. Lengths are millimetres,
temperatures degrees Celsius, everything else SI.

```json
{
  "name": "motor driver rev C",
  "board": "driver.kicad_pcb",
  "pitch_mm": 0.2,
  "stackup": [ ... ],
  "limits": { "drop_percent": 3.0, "current_density_a_mm2": 15.0, "via_current_a": 1.0,
              "board_temp_c": 100.0, "junction_temp_c": 125.0 },
  "rails": [ ... ],
  "thermal": { ... },
  "impedance": { ... },
  "channels": [ ... ],
  "crosstalk": { ... },
  "timing": [ ... ],
  "clearance": { ... },
  "return_vias": { ... },
  "pdn": [ ... ]
}
```

Only `board` is required. A section that is left out is not run. The file is
checked before anything runs: a key that is not known (with the nearest one
that is), a value that cannot be meant (a negative current or power, a limit
of zero, a board with no way to lose heat) and a project that asks for no
check at all end the run with exit code 2, so a typing error cannot turn
into a pass. Keys that start with `_`, and `comment` or `note`, are free for
remarks.

Places in the report, the JSON output and `thermal.mounts` are in millimetres
as the layout file counts them: for a KiCad board y grows downwards, as in
the KiCad editor, so a place can be typed in as it is printed. The single
commands (`retvia`, `clearance`, `netsp`) print y upwards for every format.

Less common keys: `copper_temp_c` (project or rail, copper temperature for
the resistance, default 20), `plating_um` (rail, barrel plating of vias,
default 25), `thermal.transient_steps` (time steps of the warm-up curve),
`limits.impedance_tolerance_percent` (tolerance of impedance targets that
give none of their own).

## `stackup`

Files that carry no stackup (a Gerber set without a job file, some ODB++ and
IPC-2581 exports) are read with an evenly spaced FR-4 guess, and the report
says so. Put the real one in the project. A list is a whole stackup from top
to bottom, the copper layers in the order of the board:

```json
"stackup": [ { "copper_um": 35 },
             { "dielectric_um": 110, "eps_r": 4.1, "tand": 0.018 },
             { "copper_um": 35 },
             { "dielectric_um": 1200, "eps_r": 4.5, "tand": 0.018 },
             { "copper_um": 35 },
             { "dielectric_um": 110, "eps_r": 4.1, "tand": 0.018 },
             { "copper_um": 35 } ]
```

An object adjusts what the file gave instead:
`{ "copper_um": 70, "eps_r": 3.7, "tand": 0.005, "board_thickness_mm": 1.0 }`
(`copper_um` may also be a map by layer name; `board_thickness_mm` scales the
dielectrics to that total).

## Changing a value for one run

`fempcb run project.json --set thermal.ambient_c=70 --set rails.0.sinks.0.current=3`
runs the project with those values changed and leaves the file alone: the
same board at another corner, or a what-if, without a second project file.

## Naming pads

`"U3"` is every pad of U3 that is on the rail's net, `"U3.2"` one pad,
`"J1.1,2,3"` several. A source ties its pads together at the set voltage; a
load draws its current equally through its pads.

## `rails`

```json
{ "net": "+3V3",
  "sources": [ { "pads": "U3.2", "voltage": 3.3, "r_series": 0.0 } ],
  "sinks":   [ { "pads": "U1", "current": 1.2 }, { "pads": "U7.4", "current": 0.3, "name": "radio" } ],
  "return":  "GND",
  "limits":  { "drop_mv": 50 } }
```

`r_series` is an optional output resistance of the source in ohms. Checks per
rail: worst load voltage drop (`drop_percent`, and `drop_mv` when given),
current density averaged over 1 mm (`current_density_a_mm2`), and the largest
current in one via or plated hole (`via_current_a`). `limits` inside a rail
override the project's for that rail.

Add `"return": "GND"` (or `true` for the board's ground net) to a rail and the
return path is solved as well: the same currents flow back through the ground
copper from the ground pads of the loads to the ground pads of the source
part. The report then has a second block, `GND (return of +3V3)`, with the
ground rise at each load, the sum of supply and return drop against the drop
limit, and the current density and via currents of the ground side. Each
rail's return is solved on its own; where the returns of several rails share
a neck, their current densities add.

## `thermal`

```json
{ "ambient_c": 40.0,
  "h_top": 10.0, "h_bot": 10.0,
  "airflow_m_s": null,
  "emissivity": 0.9,
  "components": [
    { "ref": "U1", "power_w": 1.2, "theta_jb": 8.0, "theta_jc": 15.0, "limit_c": 105.0 },
    { "ref": "Q3", "power_w": 0.6 } ],
  "edge_sinks": [ { "side": "left", "temperature_c": 55.0, "r_per_length": 0.3 } ],
  "mounts": [ { "x_mm": 5.0, "y_mm": 5.0, "temperature_c": 45.0, "resistance": 4.0 } ],
  "couple_joule": true,
  "transient_s": 900 }
```

- `h_top`, `h_bot`: convection coefficients in W/m²K. About 10 is still air
  on an open board. `airflow_m_s` replaces both with a flat-plate forced
  convection value for that air speed.
- A component with `theta_jb` (K/W) gets its own junction node; with
  `theta_jc` as well, its case also loses heat to the air. Without either,
  its power goes straight into the board under its outline and its
  "junction" is the hottest board point under it. `theta_sa` puts
  a heat sink on the case: its resistance to the air in K/W, interface
  included, in place of the bare case surface (needs `theta_jb`).
- `edge_sinks` clamp a board edge (`left`, `right`, `top`, `bottom`) to a
  chassis temperature through a contact resistance in K·m/W, as a wedge lock
  does. `mounts` are screws: a position, a temperature and a resistance in K/W.
  A contact is shared between the layers by the copper each has at that place.
  Positions are in the frame of the report's figures.
- With `couple_joule` (the default) the copper loss of every rail heats the
  board and the copper resistance follows the temperature.

- `transient_s` adds a warm-up run from ambient with everything switched on
  at t = 0 for that many seconds: the report gets the curves and the time to
  90 % of the rise to the steady temperature (and, when the steady state is over the board limit, the
  time until the limit is crossed).

Checks: hottest point of the board (`board_temp_c`) and each junction
(`limit_c`, or `junction_temp_c`). When one of them fails, the board is solved
again with air blown over it and the report names the lowest air speed (0.5
to 8 m/s) at which every thermal limit is met, or says that air alone is not
enough (`"suggest": false` turns this off).

## `impedance`

```json
{ "targets": [
    { "nets": ["USB_P", "USB_N"], "zdiff": 90.0, "tolerance_percent": 10.0, "yield_min_percent": 99.0 },
    { "nets": "DDR_*", "z0": 40.0 } ],
  "scan_all": false }
```

`nets` are names or shell patterns. Each matching net is checked for the
deviation of its impedance from the target over its whole routed length, for
length with no reference plane (`max_unreferenced_mm`, default 2) and for
length over a split in its reference (`max_plane_gap_mm`, default 0).
`yield_min_percent` adds the manufacturing analysis of the net's main run;
its tolerances (3-sigma) can be set with
`"tolerances": {"width_um": 20, "height_percent": 10, "eps_percent": 5, "copper_percent": 15}`.
`scan_all` scans every routed net and lists them in the report.

## `channels`

```json
[ { "net": "CLK", "from": "U2.6", "to": "U7.3", "f_max_hz": 3e9,
    "max_insertion_loss_db": 1.5, "min_return_loss_db": 15.0, "max_delay_ps": 500 },
  { "net": "USB_P", "partner": "USB_N", "from": "J2.1", "to": "U2.4", "z_ref": 90,
    "f_max_hz": 2.5e9, "max_insertion_loss_db": 1.5, "max_skew_ps": 5 } ]
```

The route of the net between the two pads is followed along its tracks and
vias and turned into S-parameters (50 ohm reference). Checks, each optional:
the largest insertion loss and the smallest return loss up to `f_max_hz`, and
the delay. A via is a short coaxial line between the layers the route uses
(anti-pad assumed 0.2 mm larger than the via pad all round); the rest of its
barrel is an open stub, and the quarter-wave resonance of the longest stub must
stay above `min_stub_resonance_hz` (default three times `f_max_hz`). With `partner` the entry is a differential pair: the route of `net` is
followed, a piece that runs beside the partner carries the odd mode of the
coupled pair, and the result is Sdd referred to `z_ref` (default 100 ohm
differential, 50 ohm for a single net). The skew is the delay of the route
minus that of the partner's, between the pads of the same two parts (or
`from_n`, `to_n`). Vias of a pair are still single vias. The route must be made of tracks; a net that is connected through
a copper pour is refused.

With `"bitrate_gbps": 5` an entry also gets an eye diagram: a PRBS7 pattern
with Gaussian edges (`rise_time_ps`, default a quarter of the bit period) is
sent through the S-parameters of the route and the received wave is folded
at the bit period. `min_eye_height_percent` checks the inner opening as a
share of the swing, `min_eye_width_ui` its width at the middle level. It is
the eye of the route alone: matched driver and receiver, no package, no
crosstalk, no jitter, no equalisation. `fempcb netsp ... --bitrate 5 --eye
eye.png` does the same from the command line.

## `crosstalk`

```json
{ "nets": ["CLK", "USB_*"], "rise_time_ps": 200, "max_percent": 5,
  "max_gap_mm": 0.5, "min_length_mm": 1.0 }
```

Tracks of other nets that run parallel to the named nets (default: every
routed net) on the same layer, within `max_gap_mm` edge to edge, are solved
with them as a coupled line on the board's stackup. For each pair of nets the
couplings along the route add up to a near-end and a far-end noise, as a share
of the aggressor's swing, for an aggressor edge of `rise_time_ps` on a matched
victim. The ten worst victims are each checked against `max_percent`; the
report lists the twenty strongest pairs with their place on the board. A victim with several
aggressors also gets the sum, the bound for all of them switching together. The two
nets of a differential pair are not aggressors of each other. Runs with no
reference plane under them are left out and counted in a warning.

## `return_vias`

```json
{ "nets": ["CLK", "DDR_*", "USB_*"], "max_distance_mm": 3.0 }
```

Every via where one of the named nets changes layer is looked at. If the
tracks on both layers see the same plane, nothing is needed. If they see two
planes of the same net, the return current has to change plane as well: the
distance from the signal via to the nearest via (or plated hole) of that net
that joins the two planes is checked against `max_distance_mm`, the worst
via of each net. If the two planes belong to different nets, a via cannot
help; those layer changes are counted and listed so that a capacitor can be
put beside them. Name signal nets here: for a supply net the check has no
meaning. `fempcb retvia board --nets 'DDR_*'` prints the list.

## `clearance`

```json
{ "voltages": { "VBUS": 400, "SW_*": 400, "PGND": 0 },
  "others_v": 0,
  "outer": "coated",
  "min_mm": null }
```

`voltages` gives the peak voltage of nets by name or pattern. Every pair of
nets with a voltage between them is measured on each copper layer: the
smallest copper-to-copper distance, against the spacing of IPC-2221B table
6-1 for that voltage (column B1 on inner layers; on outer layers B4 under
solder mask with `"outer": "coated"`, B2 with `"uncoated"`). `others_v` puts
every net that is not named at one voltage, so a high-voltage net is checked
against the whole board; without it only the named nets are compared.
`min_mm` replaces the table with one spacing. The ten closest pairs become
checks, each with its place on the board. Only spacing on a layer is
measured: not creepage across a slot and not the distance through the
dielectric between layers. `fempcb clearance board --net VBUS=400 --others 0`
prints the same list.

## `timing`

```json
[ { "name": "DDR byte 0", "nets": ["DDR_DQ[0-7]", "DDR_DQS0_*"], "max_skew_ps": 10 },
  { "name": "USB", "nets": ["USB_P", "USB_N"], "max_skew_ps": 5 } ]
```

Each entry is a group of nets that must arrive together. The delay of a net
is added up over its routed tracks, every segment at the speed of its own
cross-section (an outer-layer track is faster than an inner one, so equal
lengths are not equal delays), plus the via barrels between the layers its
tracks change on. The check is the spread between the slowest and the fastest
net of the group against `max_skew_ps`; without a limit the spread is only
reported. The report lists every net with its delay and the length of track
on its main layer that would bring it level with the slowest. The whole
routed copper of a net is counted, so a net with branches or more than two
pads is named in a warning. `fempcb match board --nets 'DDR_DQ*'` prints the
same table without a project.

## `pdn`

```json
[ { "net": "+3V3", "port": "U1", "f_min_hz": 1e5, "f_max_hz": 2e8,
    "target_mohm": 150,
    "default_esr_mohm": 15,
    "decaps": { "C12": "10u", "C13": 4.7e-6 } } ]
```

The impedance seen at `port` (a part or pad, or a list) is checked up to
`f_max_hz` against `target_mohm`. Instead of a target, `"transient_a": 1.0`
with `"ripple_percent": 5` derives it from the rail voltage as
`V · ripple / I`. Capacitor values come from the component values in the board
file (`100n`, `4u7`, `0.1uF`); `decaps` overrides or completes them.

The loop inductance of each capacitor is worked out from how it is mounted:
the body over the nearest plane, the copper from each pad to its via, and
the pair of vias down to the plane pair (closer vias and planes nearer the
part give less). The report lists the pieces for every capacitor. A pad with
no via to its plane is named in a warning and 3 nH is assumed. To use one
number for all of them instead, give `"default_esl_nh": 0.8`.

When the target is missed, the check names capacitors that would meet it:
values from the E3 series between 1 nF and 100 µF are added one at a time
beside the port, each time the one that lowers the worst point of the band
most, each mounted like the better ones already on the board (the lower
quartile of their loop inductances, or `default_esl_nh`) with a typical
series resistance for its value. The curve with them is drawn dashed in the report.
If twelve are not enough, the check says so: the inductance of the mounting
or the spacing of the planes is then the limit, not the capacitance.

## Outputs

| Flag | File |
|---|---|
| `--report x.html` (default `<project>.html`) | the page, figures embedded |
| `--json x.json` | every number, including the |Z| curve and the busiest vias |
| `--junit x.xml` | one test case per check, for CI dashboards |

The JSON holds `checks` (each with `group`, `name`, `value`, `limit`, `unit`,
`status` of pass / fail / warn / info, `detail`, and `bound`: `"max"` when
the value may not go over the limit, `"min"` when it may not go under it),
`warnings`, `fempcb_version`, `date`, and `inputs`, a short digest of what the
run was told (board file, limits, load current of each rail, ambient,
dissipation). The sections of the report follow under `rails`, `thermal`
(with `board_as_block`: the board's conductivity in the plane and through
it and the copper coverage of each layer), `impedance`, `plane_impedance`
and `tolerance`.

Exit code: 0 all checks pass, 1 a check failed, 2 the input was wrong. The
single commands `match`, `retvia` and `clearance` follow the same rule when
they are given a limit; a run on a board file instead of a project writes
its starter project as `<board>.fempcb.json` beside the board.

### In CI

```yaml
- run: pip install "fempcb[plot] @ git+https://github.com/Melihakbulut221/fem-pcb-sim"
- run: fempcb run hardware/board.fempcb.json --junit fempcb.xml
- uses: actions/upload-artifact@v4
  if: always()
  with: { name: fempcb-report, path: hardware/board.fempcb.html }
```
