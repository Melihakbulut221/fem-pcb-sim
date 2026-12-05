# fempcb — finite-element checks for a routed PCB

Open a board from **KiCad, Altium, ODB++, IPC-2581, Gerber X2 or HyperLynx**, say where the power
comes in and where it goes, and get one report that answers:

| Question | What is solved | What you get |
|---|---|---|
| Does each rail arrive with enough voltage? | DC conduction on every copper layer of the net, layers joined by the via barrels; the ground return on request | drop at each load, current density map, current in every via, copper loss |
| How hot does the board get? | layered heat conduction through the real copper of each layer, convection, radiation, chassis contacts | temperature maps, junction temperatures; copper loss and temperature solved together |
| Are the tracks the impedance they should be? | 2-D field solve of the cross-section each track really has, from the board's own stackup | Z0 / Zdiff per net, delay, length with no reference plane, length over a plane split |
| Will the impedance survive manufacturing? | response to etch, dielectric, permittivity and copper tolerances | 3-sigma range and yield |
| What does a routed net do to a signal? | every piece of the route as a transmission line with its own cross-section, vias as coaxial sections with their open stubs, cascaded | insertion loss, return loss, delay, via stub resonance, Touchstone `.s2p`; differential pairs as their odd mode, with the skew inside the pair; the eye diagram at a bit rate |
| Do the nets of a bus arrive together? | delay of each net over its tracks, each segment at the speed of its own layer, plus the via barrels | spread of the group against a limit, and the track each fast net needs |
| Which tracks disturb each other? | parallel runs of different nets found on every layer, each solved as a coupled line on the stackup | near-end and far-end noise per victim for a given rise time |
| Does the return current follow the signal through its vias? | the reference plane of the tracks on both sides of every layer change | distance to the nearest via that joins the two planes; layer changes onto a plane of another net |
| Are high-voltage nets far enough from the rest? | smallest copper-to-copper distance between nets with a voltage between them, on every layer | spacing against IPC-2221B table 6-1, with the place of each shortfall |
| Is the power plane quiet? | 2-D Helmholtz cavity of the plane pair with the decoupling capacitors | impedance against frequency, anti-resonances, check against a target, and the capacitors that would meet it |

Every number is checked against a limit and the run ends in **PASS / FAIL**, as a
self-contained HTML page, JSON, and JUnit XML for CI.

![DC drop of the demo board](docs/img/demo_dc.png)

The solvers, the mesher and the file readers are all in this repository, in
Python on NumPy and SciPy. No commercial kernel, no account, nothing leaves
your computer.

## Download

**Standalone program** (no Python needed): get the file for your system from the
[latest release](https://github.com/Melihakbulut221/fem-pcb-sim/releases/latest).

| System | File | First start |
|---|---|---|
| Windows | `fempcb-windows-x86_64.zip` | extract it, then double-click `fempcb\fempcb.exe`; SmartScreen may ask once because the file is not signed |
| macOS (Apple silicon) | `fempcb-macos-arm64.tar.gz` | `tar -xzf fempcb-macos-arm64.tar.gz && xattr -dr com.apple.quarantine fempcb`, then run `fempcb/fempcb` (keep the folder together) |
| Linux | `fempcb-linux-x86_64.tar.gz` | `tar -xzf fempcb-linux-x86_64.tar.gz`, then run `fempcb/fempcb` |

Started without arguments it opens the browser interface. From a terminal it
is the same `fempcb` command described below. The program is a folder
rather than a single file, and the folder has to stay together: a one-file
program unpacks itself at every start. On the build machines that cost 3 s
on Windows and 1.5 s on Linux against 0.4 s for the folder; on a real Mac,
which checks every freshly unpacked library again, it was about 20 seconds
at every start. As a folder, the first start on that Mac still takes that
long once (18 s measured) and every start after it 0.2 s.

**With Python** (3.10 or newer):

```bash
pip install "fempcb[plot] @ git+https://github.com/Melihakbulut221/fem-pcb-sim"
```

**KiCad plugin**: `fempcb-kicad-plugin.zip` from the release adds a toolbar
button that opens the board you are editing (Plugin and Content Manager →
Install from File). It is a launcher and needs the program above. It has not
been tried inside KiCad on all platforms yet; see [status](#status).

## Try it in two minutes

```bash
fempcb demo .
```

```bash
fempcb run demo.fempcb.json --open
```

The demo is a 60 × 40 mm four-layer board with faults planted in it. The
report finds them:

```text
fempcb demo board: FAIL (18 of 27 limits met, 10 values without a limit)
  rail +3V3
    [PASS] voltage drop at U3: 0.1598 % (limit 3 %) - 5.3 mV of 3.3 V
    [FAIL] current density: 23.98 A/mm2 (limit 15 A/mm2) - on F.Cu at (19.6, 31.9) mm; the copper there needs at least 1.6x the cross-section (wider, thicker, or a parallel layer; more where the current crowds into a via, a pad or the mouth of a neck)
    [FAIL] via current: 1.025 A (limit 1 A) - via at (20.0, 32.0) mm, drill 0.30 mm; 1 barrel over the limit, add about 1 via beside it (in proportion to their currents)
  rail GND (return of +3V3)
    [PASS] supply plus return drop at U3: 0.2596 % (limit 3 %) - 8.6 mV of 3.3 V
    [FAIL] current density: 31.88 A/mm2 (limit 15 A/mm2) - on In1.Cu at (14.0, 26.8) mm; the copper there needs at least 2.2x the cross-section (wider, thicker, or a parallel layer; more where the current crowds into a via, a pad or the mouth of a neck)
    [FAIL] via current: 3 A (limit 1 A) - via at (14.0, 26.8) mm, drill 0.30 mm; 3 barrels over the limit, add about 5 vias beside them (in proportion to their currents)
  rail +5V
    [PASS] voltage drop at U1.1: 0.04385 % (limit 3 %) - 2.2 mV of 5 V
    [FAIL] current density: 19.23 A/mm2 (limit 15 A/mm2) - on F.Cu at (5.5, 31.3) mm; the copper there needs at least 1.3x the cross-section (wider, thicker, or a parallel layer; more where the current crowds into a via, a pad or the mouth of a neck)
  thermal
    [PASS] hottest point of the board: 85.89 C (limit 100 C) - ambient 40 C
    [PASS] junction of U1: 93.94 C (limit 125 C) - 0.9 W, board under it 83.1 C on average
    [PASS] junction of U2: 92.3 C (limit 105 C) - 1.2 W, board under it 83.1 C on average
    [PASS] junction of U3: 87.74 C (limit 105 C) - 0.4 W, board under it 79.7 C on average
  impedance
    [PASS] USB_N differential, target 90 ohm: 3.338 % off (limit 10 % off) - Zdiff 93.0 ohm with USB_P
    [PASS] USB_P differential, target 90 ohm: 3.338 % off (limit 10 % off) - Zdiff 93.0 ohm with USB_N
    [PASS] CLK, target 50 ohm: 1.7 % off (limit 10 % off) - Z0 49.2 .. 49.2 ohm over 69.8 mm
    [FAIL] CLK length over a plane gap: 2.452 mm (limit 0 mm)
    [FAIL] USB_P manufacturing yield: 97.33 % (at least 99 %) - 3-sigma range 84.3 .. 102.0 ohm on F.Cu
  channel CLK
    [PASS] insertion loss up to 3 GHz: 0.8477 dB (limit 1.5 dB) - U2.6 to U3.3, 69.8 mm
    [PASS] return loss up to 3 GHz: 39.46 dB (at least 15 dB)
    [PASS] eye height at 2 Gbit/s: 96.32 % (at least 70 %) - share of the swing, 150 ps edges, channel alone
  channel USB_P
    [PASS] skew inside the pair: 0.5268 ps (limit 5 ps) - USB_P is +0.10 mm against USB_N
    [PASS] insertion loss up to 2.5 GHz: 0.3965 dB (limit 1.5 dB) - J2.1 to U2.4, 39.8 mm
    [PASS] return loss up to 2.5 GHz: 27.6 dB (at least 15 dB)
    [PASS] eye height at 0.48 Gbit/s: 99.26 % (at least 80 %) - share of the swing, 521 ps edges, channel alone
  crosstalk
    [FAIL] CLK from RST: 2.856 % (limit 2 %) - near end, 11.2 mm side by side at 0.20 mm on F.Cu; about 1.2x the centre spacing would meet the limit
  timing
    [PASS] USB: delay spread: 0.5619 ps (limit 5 ps) - USB_P 224.3 ps, USB_N 223.8 ps
  plane impedance +3V3
    [FAIL] |Z| at U2 up to 200 MHz: 710.6 mohm (limit 165 mohm) - worst at 196 MHz; 1 x 22 nF, 1 x 10 nF, 3 x 4.7 nF, 2 x 2.2 nF, 2 x 1 nF beside U2 would bring it to 160 mohm (each with 1.8 nH of loop, at the pins: every millimetre away adds plane inductance, so place them first and run again)
```

The report marks every failed check that has a place on the board:

![failed checks on the demo board](docs/img/demo_findings.png)

The full page it writes: [docs/demo_report.html](docs/demo_report.html)
(download and open it; it is one file with the figures inside).

| | |
|---|---|
| ![temperature](docs/img/demo_thermal.png) | ![plane impedance](docs/img/demo_pdn.png) |
| ![track impedance](docs/img/demo_zscan.png) | ![tolerance](docs/img/demo_tolerance.png) |
| ![warm-up](docs/img/demo_transient.png) | ![routed net](docs/img/demo_channel.png) |
| ![eye diagram](docs/img/demo_eye.png) | ![ground return](docs/img/demo_return.png) |

## Your own board

**In the browser:**

```bash
fempcb gui my_board.kicad_pcb
```

Drop a board on the page, edit the project it proposes (or add rails, heat
sources and impedance targets from the lists), press *Run checks*. The server
listens on this machine only.

![browser interface](docs/img/gui.jpg)

**From the command line:**

```bash
fempcb init my_board.kicad_pcb
```

writes `my_board.fempcb.json` with the rails it could guess (nets named like
supplies or drawn as pours; connectors and inductors as sources, ICs and
transistors as loads). The voltages, currents and powers in it are
placeholders. Put in the real ones, then

```bash
fempcb run my_board.fempcb.json --junit result.xml
```

The exit code is 0 when every check passes, 1 when one fails and 2 when the
input was wrong (a misspelt key, an impossible value, a file that cannot be
read: one line says which), so the same line
works as a CI gate on the board file. `fempcb run my_board.kicad_pcb --open`
does both steps at once on the guessed values, to see what a report of the
board looks like before any number is filled in. The project format is described in
[docs/project-file.md](docs/project-file.md); a workflow that gates a board in GitHub Actions is in
[docs/ci.md](docs/ci.md).

**One question at a time:**

| Command | Does |
|---|---|
| `fempcb info board` | stackup, counts, likely power rails; `--nets` lists every net |
| `fempcb dcdrop board --net +3V3 --source U3.2=3.3 --sink U1=1.5` | DC drop of one net |
| `fempcb heat board --power U1=1.2 --power Q3=0.8 --airflow 1.5` | board temperature |
| `fempcb zscan board --nets 'USB_*' --csv z.csv` | impedance of routed tracks |
| `fempcb synth board --layer In2.Cu --zdiff 100 --gap 0.15 --tolerance` | width for a target impedance on this stackup, with the manufacturing spread |
| `fempcb netsp board --net CLK --from U2.6 --to U7.3 --out clk.s2p` | S-parameters of the route of a net between two pads; `--partner USB_N` for a differential pair (Sdd, skew) |
| `fempcb xtalk board --nets 'USB_*' --rise 200` | crosstalk from tracks that run beside the named nets |
| `fempcb retvia board --nets 'DDR_*' --max 3` | signal vias whose return current has no via nearby |
| `fempcb clearance board --net VBUS=400 --others 0` | spacing of high-voltage nets against IPC-2221B |
| `fempcb match board --nets 'DDR_DQ*' --max-skew 10` | delay of each net of a group and the spread between them |
| `fempcb pdnz board --net +3V3 --port U1` | plane impedance with the capacitors on the net |
| `fempcb props board` | copper coverage of each layer and the board's equivalent thermal conductivity along and through it, the numbers a compact board in an airflow (CFD) model wants |
| `fempcb compare old.json new.json` | what changed between two runs (two board revisions); exit code 1 if a check got worse |
| `fempcb convert board out.hyp` | write HyperLynx `.hyp` or Altium `.PcbDoc` |
| `fempcb microstrip`, `fempcb stripline` | a single cross-section: see [docs/cross-section.md](docs/cross-section.md) |

**From Python:**

```python
from fempcb.layout import read_layout
from fempcb.pdn import DCAnalysis

board = read_layout("my_board.kicad_pcb")
rail = DCAnalysis(board, "+3V3")
rail.add_source("U3.2", 3.3)          # regulator output pad
rail.add_sink("U1", 1.5)              # amperes, shared by the part's pads on the net
result = rail.solve()
print(result.summary())
```

`fempcb.boardthermal.ThermalAnalysis`, `fempcb.zscan.ImpedanceScan`,
`fempcb.planepair.plane_pair`, `fempcb.design` and `fempcb.project.run_project`
follow the same pattern.

## File formats

| Format | Read | Write | Notes |
|---|---|---|---|
| KiCad `.kicad_pcb` | yes | | versions 6 to 10; zones are read as filled, so refill before saving |
| IPC-2581 `.xml` / `.cvg` | yes | | revisions A to C; the neutral route out of Allegro, OrCAD, Xpedition, PADS, Altium |
| ODB++ job: `.zip`, `.tgz` or folder | yes | | matrix, stackup attributes, copper features with standard symbols, nets from `eda/data`, components and pins, profile; `.Z`-compressed files inside; negative plane layers are read as solid copper. The fabrication export of Altium, Allegro, Xpedition, PADS and KiCad |
| Gerber X2 with Excellon drills: folder, `.zip`, `.gbrjob` or one file of the set | yes | | needs the X2 net attributes (KiCad writes them by default; in other tools tick "netlist attributes" or "X2"). Layers from `TF.FileFunction`, stackup from the `.gbrjob` job file when there is one, parts rebuilt from the pin attributes of the pads. Clear polarity, step-and-repeat and block apertures are left out with a warning |
| Altium `.PcbDoc` | yes | yes | binary and ASCII; tracks, arcs, pads, vias, fills, regions, polygons, stackup. Plane layers are read as solid copper |
| HyperLynx `.hyp` | yes | yes | the BoardSim format most tools can export |

The readers were cross-checked on eight real boards of 4 to 12 layers (up to
2,100 tracks and 2,900 vias): each KiCad board was exported to IPC-2581 by
KiCad itself and written as `.hyp` and `.PcbDoc` (binary and ASCII) by this
project, and all four were read back. Every format gave the same nets and
the same copper area per layer within 1.5 %. For ODB++ all 24 boards at hand
were exported by KiCad 10 and read back: the same nets, tracks, vias, pads and
components as the KiCad file, copper area per layer within 0.4 %, and the
same DC drop on a rail within 6 %. ODB++ jobs written by other tools have not
been tried. The same 24 boards were plotted as Gerber X2 with drill files by
KiCad 10 and read back: the same nets, tracks and stackup, copper area per
layer within 1.5 %, the DC drop of a rail within 6 % (parts without copper
pads are not in a Gerber set, and two vias stacked on one spot come back as
one). Gerber files of other tools have not been tried either. The Altium
reader was checked on one board saved by Altium Designer, the SiFive HiFive1
rev B (`HiFive1.B01.PcbDoc` from the test data of the KiCad sources), against
KiCad 10's own Altium importer: the same 78 nets, 1156 tracks and 247 vias,
431 pads with the same net, size, shape, drill and place, the same pours per
net, copper area per layer within 2 %. That board also showed a fault that is
now fixed: poured copper came out without a net. One real board is not many:
if a `.PcbDoc` reads wrongly, please open an issue with the file, or export
ODB++ or IPC-2581 from Altium in the meantime. The `.hyp` reader was checked
on three small boards exported by Eagle (the samples of hyp2mat): outline,
stackup, pads, pours and their voids agree with the text of the files.

## How the answers are made

**One equation.** Every solver discretises `−∇·(k ∇u) + c u = f` with linear
triangles ([`fempcb/fem.py`](fempcb/fem.py)); only the meaning of `k` and `c`
changes.

**DC drop.** Each copper layer of the net becomes a sheet whose conductance is
`σ · thickness · copper fraction` cell by cell, so thin tracks and hatched
areas are handled by the same mesh. Vias and plated holes are resistors
between the layers, from their drill and plating. Sources hold their pads at
the set voltage, loads draw their current from theirs.

**Temperature.** One conduction sheet per copper layer with the in-plane
conductivity of its real copper pattern, coupled through the dielectric and
through via barrels; convection on both faces (natural, or forced from an air
speed), radiation with the full fourth-power law, edges clamped to a chassis
through a contact resistance (wedge locks), mounting screws, and an optional
warm-up in time with the heat capacity of copper and laminate. Components are
heat sources under their footprint or two-resistor models (θJB, θJC). Copper
loss from the DC solution is a heat source and the copper resistivity follows
the temperature, iterated to convergence.

**Impedance.** For every track segment the scan looks for the planes actually
present above and below it, builds that cross-section from the stackup and
solves it with the 2-D quasi-TEM field solver; equal cross-sections are solved
once. Pairs are recognised by net name. The same solver gives the width for a
target impedance and the response to tolerances.

**Routed nets.** The tracks of a net are followed from pad to pad (through
T junctions and vias); each piece gets the line parameters of its own
cross-section and the ABCD matrices are cascaded.

**Plane impedance.** Between two close planes the voltage obeys a 2-D
Helmholtz equation. It is solved on the real outline of the power shape with
skin and dielectric loss; capacitors are series R-L-C branches at their
position.

## Validation

`pytest` runs 132 tests. Those with a closed-form reference:

| Case | Reference | Agreement |
|---|---|---|
| Stripline and edge-coupled stripline | exact conformal map (Cohn) | better than 0.4 % |
| Microstrip, w/h = 0.5 to 4 | Hammerstad–Jensen | better than 1 % |
| Parallel-plate line: C, L, skin-effect R | exact | 1e-9 |
| Copper strip between two pads, from a layout | ρ L / (W t) | better than 3 % at 0.25 mm pitch |
| 0.2 and 0.5 mm tracks at 0°, 30°, 45°, two grid pitches | ρ L / (W t) | 5 % |
| 1 mm wide poured strip at 0°, 30°, 45°, three grid pitches | ρ L / (W t) | 4 % |
| KiCad 7 file, the same in KiCad 10 syntax, and its IPC-2581 and ODB++ exports by KiCad | same nets, pads, stackup; DC drop of a routed track with a via against ρ L / (W t) | 6 % |
| Loop inductance of a capacitor with its vias in the pads | body over the plane plus the two-wire line of the via pair | exact (same formula, geometry taken from the board) |
| Eye height of a single-pole channel at 1 Gbit/s | 1 − 2·exp(−T/τ) | 0.02 of the swing |
| Delay of a net through a via against the same net on one layer | barrel length at the dielectric's speed | 5 % |
| Near-end and far-end crosstalk coefficients of a coupled microstrip | the four-port modal solution of the same pair at slow edges | 3 % |
| Differential route of a pair (Sdd21) | S31 − S41 of the four-port coupled line | 0.02 in magnitude |
| Via stub notch in the insertion loss of a route | quarter-wave frequency c / (4 l √εr) | 1 % |
| Supply plus return drop of two equal strips | 2 ρ L / (W t) | 4 % |
| Two layers joined by two vias | current shared equally, total conserved | 2 % |
| Board with one heat source | energy balance; mean rise = P / (h A) | 1e-6; 15 % |
| Radiation | energy balance with the T⁴ law | 0.3 % |
| Two-resistor component on a clamped board | Tj − Tboard = P · θJB | 2 % |
| Warm-up after switch-on | ends at the steady solution; monotonic | 0.05 K |
| Track over a plane, from a layout | the cross-section solver itself | 3 % |
| Routed net over one cross-section | the single line of the same length; reciprocity; passivity | 0.02 in \|S21\| |
| Rectangular plane pair | 1/(ωC) at low frequency; first cavity mode c/(2a√εr) | 0.1 %; 1 % |
| Cooling fin, slab, trace with copper tempco | closed forms | 0.1 % or better |
| S-parameters | reciprocity, passivity, matched delay | 1e-9 |
| Warm-up time constant of an isothermal board | 63 % at τ, 90 % at 2.303 τ, 100 steps | 1 %; 2.5 % |
| Chassis screw as the only way out | T at the contact = T chassis + P · R, one of four layers poured | 0.5 K |
| Board as one block (`props`) | thickness-weighted sum in the plane, series through it | exact |

**Against measurement.** `validation/megtron7_microstrip.py` compares the
cross-section solver with two measured microstrips on Megtron 7 (94 µm and
209 µm wide on 48 µm of laminate; public raw multiline-TRL data of Hatab et
al., 5 to 60 GHz). The prediction uses nominal drawing dimensions, datasheet
Dk 3.03 and Df 0.00244 and 58 MS/m copper; nothing is fitted.

| | 94 µm line | 209 µm line |
|---|---|---|
| effective permittivity | 1.9 to 2.3 % low | 2.8 to 4.7 % low |
| loss, smooth copper | 14 to 22 % low | 22 to 31 % low |
| loss, Hammerstad with an assumed Rq of 0.4 µm | −5 to +32 % | −16 to +19 % |

So the phase is good to a few percent from drawing values, and the loss of
smooth copper is a lower bound: the missing fifth to third is what copper
roughness and the real laminate add, neither of which the drawing gives. The
Hammerstad correction closes the gap at 10 to 20 GHz and overshoots above
40 GHz.

There is no comparison with a commercial solver in this repository, and no
measured board for the DC drop or thermal checks yet.

## Limits

- The board is rasterised (default about 0.15 to 0.5 mm). Tracks and pours
  are painted by area coverage, so a track narrower than a cell keeps its
  resistance at any angle, but two such tracks of one net closer than a cell
  merge, and a neck narrower than about three cells can be 10 % off. Current
  crowding at a sharp corner is averaged over 1 mm for the density check.
- DC drop is per net. Return current in ground is a second run with the
  ground net.
- Temperature uses uniform convection coefficients (steady state, plus an
  optional warm-up from ambient with constant powers). There is
  no airflow solution: for a board in an enclosure the coefficients are yours
  to choose. Components conduct through their footprint only.
- Impedance is quasi-TEM and per segment: no bends, no frequency-dependent
  reference. In the S-parameters of a route a via is a coaxial line inside an
  assumed anti-pad, with the unused barrel as an open stub; pad capacitance
  and coupling to neighbouring nets are left out. Reference planes are found from the copper
  under the track; a pair is recognised by `_P/_N`, `+/-` or `DP/DM` names.
- Clearance is spacing on a layer only: no creepage across slots, no distance
  through the dielectric, and the IPC-2221B columns B1, B2 and B4 only.
- The eye diagram is that of the route alone: linear, matched at both ends,
  PRBS7, no package, crosstalk, jitter or equalisation.
- Crosstalk is the first-order sum over parallel runs on one layer, for a
  matched victim and one aggressor at a time: no broadside coupling between
  layers, no reflections, no summing of several aggressors.
- Plane impedance uses the layer pair with the largest capacitance of the net
  and one loop inductance for every capacitor (from its mounting, unless set). A routed
  rail with no pour is outside the model and is flagged.
- A decoupling capacitor joins the plane model at one cell, so the spreading
  inductance of the plane around it depends a little on the raster (small for
  thin plane dielectrics, larger for a 1 mm core).
- A via stub resonates in the mean permittivity of the board, not in that of its own
  layers, and has no pad capacitance: on a mixed stackup the notch can be 10 % off.
- With a source `r_series`, the drop is counted from the source pad, after that
  resistance.
- Conductors are rectangles; the etch angle is not modelled.
- The warm-up curve is stepped at second order in time (BDF2 after a first
  backward-Euler step): at the default 100 steps over ten time constants the
  time to 90 % is within about 1 %; with radiation the coefficient lags one step.
- Two parts with `theta_jc` whose outlines overlap each cool over their full
  outline, so the shared area convects twice.
- A cooled edge is exact to within one raster pitch of its length.
- `fempcb compare` names inputs that changed between the two runs (board file,
  limits, load currents, ambient, dissipation) but still lists every difference;
  it cannot tell which of them the board caused.
- The impedance map colours a pair by the impedance of each track alone; the
  differential value is in the table.

## Status

Version 0.11. Written and tested on macOS and in CI on Linux, Windows and
macOS; the macOS programs of releases 0.11.4 and 0.11.6 were downloaded and run on a Mac
(demo, full run, report, browser interface: the same results as the source).
What has *not* been verified yet: more than one board saved by Altium
Designer, ODB++ and Gerber sets of tools other than KiCad, the Windows and
Linux programs outside CI, the button of the KiCad plugin clicked in KiCad's window (the plugin
itself is run under the Python of KiCad 10 with a loaded board), measured
boards for DC drop and temperature. The numbers are first-pass engineering estimates of the kind a
pre-layout calculator or a DC-drop screen gives, not sign-off.

How this compares with other tools, and where the ideas came from:
[docs/landscape.md](docs/landscape.md).

## Develop

```bash
pip install -e ".[dev]"
```

```bash
pytest
```

## License

MIT
