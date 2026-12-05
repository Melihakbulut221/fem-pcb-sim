fempcb checks a routed board straight from its layout file: DC drop and via
currents of each rail with the ground return, board temperature, the impedance
of every track, crosstalk between neighbours, the loss of routed nets and
pairs, the impedance of power planes, each against a limit, in one HTML
report that marks the failures on the board.

**Downloads**

| File | For |
|---|---|
| `fempcb-windows-x86_64.zip` | Windows: extract it and double-click `fempcb\fempcb.exe` for the browser interface, or use it from a terminal |
| `fempcb-macos-arm64.tar.gz` | macOS on Apple silicon: `tar -xzf fempcb-macos-arm64.tar.gz && xattr -dr com.apple.quarantine fempcb`, then run `fempcb/fempcb` |
| `fempcb-linux-x86_64.tar.gz` | Linux: `tar -xzf fempcb-linux-x86_64.tar.gz`, then run `fempcb/fempcb` |
| `fempcb-kicad-plugin.zip` | KiCad: Plugin and Content Manager → Install from File (needs the program above) |
| `fempcb-0.11.7-py3-none-any.whl` | Python 3.10+: `pip install fempcb-0.11.7-py3-none-any.whl matplotlib` |
| `fempcb-demo-report.html` | what a report looks like |

The programs are not code-signed, so Windows and macOS ask before the first
start.

**New in 0.11.7**

- The Windows and Linux programs are folders too (`fempcb-windows-x86_64.zip`, `fempcb-linux-x86_64.tar.gz`), like the macOS one since 0.11.6: they start in 0.4 s on the build machines instead of 3 s and 1.5 s. The single files `fempcb-windows-x86_64.exe` and `fempcb-linux-x86_64` are no longer published; a CI job that fetched the Linux file needs the new lines of `docs/ci.md`

**New in 0.11.6**

- The macOS program starts at once: it is now a folder in a `.tar.gz` instead of a single file. The single file unpacked itself at every start and macOS checked every library again, about 20 seconds each time on a real Mac. The KiCad plugin also finds the unpacked folder

**New in 0.11.5**

- Altium `.PcbDoc`: poured copper now takes the net of its polygon. On a board saved by Altium Designer every pour used to come out without a net, so rails that run through pours were reported as broken. Found on the SiFive HiFive1 rev B, which now reads the same as through KiCad's own Altium importer (nets, tracks, vias, pads, pours)
- The `.hyp` reader was checked on boards exported by Eagle, and the macOS program of 0.11.4 was run on a Mac; the README says what was and was not verified, and that the one-file program needs about 20 seconds to start

**New in 0.11.4**

- The KiCad plugin did not load at all: a quoting mistake in its help text was a syntax error. Found by running it under the Python of KiCad 10 with a board loaded; it now registers and starts fempcb on the open board, and a test parses it for Python 3.9
- First comparison with measurement (`validation/`, README): two Megtron 7 microstrips from public multiline-TRL data to 60 GHz. Effective permittivity 2 to 5 % low from drawing values; loss with smooth copper 14 to 31 % low

**New in 0.11.3**

- The warm-up curve is stepped at second order in time: the time to 90 % was about 5 % long at the default 100 steps and is now within about 1 %

**New in 0.11.2**

- The JSON result carries a short digest of the inputs (board file, limits, load current of each rail, ambient, dissipation), and `fempcb compare` names the ones that differ between the two runs, so a hotter ambient is not read as a worse board

**New in 0.11.1**

- The thermal section of the report and the JSON (`thermal.board_as_block`) carry the board as one block: conductivity in the plane and through it, and the copper coverage of each layer

**New in 0.11.0**

- `fempcb props board`: copper coverage and in-plane conductivity of every layer, and the equivalent conductivity of the whole board along and through it (via barrels included), for the compact board of an airflow (CFD) model such as Simcenter Flotherm or Icepak; `--json` writes the numbers to a file

**New in 0.10.9**

- A part whose outline lies mostly or wholly off the board is named in a warning (its heat used to go into the nearest board edge without a word)
- The eye figure gives the width with the same figures as the check

**New in 0.10.8**

- The HTML report ends with the inputs of the run: the project file, every limit and whether it is the default, the sources and loads of each rail, ambient, convection and the dissipation of each part
- The tiles at the top count limits met, failures, checks that could not be evaluated and values without a limit, the same way as the terminal
- Current-density maps: the colour scale ends where 99.5 % of the copper lies below and names the peak in the title, so one crowded corner no longer turns the rest of the layer black
- Anti-resonances of a plane are listed in ohm

**New in 0.10.7**

- `fempcb compare` follows a worst-load check whose worst load moved to another part (it used to show one line gone and one new, and a failure there counted as a new one); temperature changes are given in kelvin instead of percent
- The JSON result carries the fempcb version and the date of the run
- A via current that is numerical dust (a rail whose current does not go through its vias) is no longer listed as a check

**New in 0.10.6**

The thermal model checked against closed forms, and the outputs against each other:

- Copper temperature was counted twice when a rail with `copper_temp_c` was solved together with the temperature; the loss came out up to a third too high
- A mount or cooled edge now presses on the copper that is there: its resistance holds when only some layers are poured at the contact (it was split evenly over the layers, which doubled or tripled it)
- Contacts that overlap each keep their own temperature (the last one given used to win); the two corner nodes of a cooled edge count half a pitch each
- The warm-up with `couple_joule: false` no longer includes copper loss, and "time to 90 %" is measured against the steady temperature, not against where the run happened to end
- `theta_jb: 0` is refused with a clear message, `theta_sa: 0` is a perfect heat sink and no longer "no heat sink"
- A part without `theta_jb` reports the hottest board point under it (it used to report the mean, which could lie below the board's hottest point at the same place)
- Reports: a check knows whether its limit is a minimum or a maximum (`"bound"` in the JSON, "at least" in the text, the right wording in JUnit); the first line counts limits met apart from values without a limit; values keep four figures in the HTML
- A run on starter guesses and a stackup that is still the guess of `fempcb init` are flagged at the top of every output, not only in the terminal
- The ground-return table names the ground pads and shows the rise as a positive voltage; timing differences have the same sign in the HTML and the JSON

**New in 0.10.5**

The advice of a failed check, tried out by doing what it says and running again:

- Via current: the number of vias to add is worked out place by place with a margin; pooled over all places it was too small when several were over the limit
- Air speed: a side of the board that is closed off stays closed in the search (it used to blow over both)
- Crosstalk: no more "1.0x the spacing"; far-end failures get a spacing and a longest run
- Timing: every net that needs track is named with its length, not only the fastest
- Current density: the factor is rounded up and no longer calls every hot spot a neck
- New advice: a failed drop names the resistance factor, a failed impedance the `synth` call that gives the width; the capacitor proposal says that it holds at the pins
- A value exactly at its limit passes

HyperLynx `.hyp` reader, against the format as other exporters write it (hand-made files): perimeter arcs and polygon curves run counter-clockwise, layer names in any case, oblong pads, inline vias, voids listed before their polygon, closed polylines, copper weight in metric files, files without a stackup; pins with an unknown pad stack and plane layers with no copper drawn are reported

**In 0.10.4**

Impedance scan, found by checking it against closed forms:

- A stack with equal dielectric sheets above a track (every evenly spaced board) lost all but the first sheet to air: Z0 came out about 5 % high and the delay about 5 % short on such inner layers. Fixed; a stripline in a uniform stack now has the dielectric's own permittivity
- The gap of a pair is measured to the partner's copper, not between segment midpoints: a partner that is shorter or drawn in more pieces no longer reads as a wider pair or as no pair
- A track is cut where its reference planes change. A void under the middle of a track is that length without reference, not the whole track; a plane that ends before the track does is found. A short interruption (under 3 mm) between two runs on the same plane stays a gap in that plane

KiCad reader, checked against KiCad's own Gerber output of hand-made boards:

- Tracks and shapes with a solder-mask opening (KiCad 9 and later write `layers` for them) no longer stop the reading
- Board outlines with bezier curves and with arcs inside footprints; a drawing on Edge.Cuts that does not close is reported instead of silently dropped
- Pad copper offset from its hole, custom pads made of circles, lines, rectangles and arcs, the stroke width of filled shapes, dielectrics made of several sheets, `F&B.Cu` on through-hole pads, full-radius rounded pads
- Warnings for zones that are not filled (one by one), text on copper, pads and vias with other sizes on inner layers; KiCad 5 files are named as such

Also: every other comparison of this round agreed (via barrels, current sharing, current density, temperature coefficient, power balance, microstrip and stripline against Hammerstad-Jensen and Wheeler, pair impedance against Cohn, synthesis, tolerance, crosstalk coefficients, line loss, mismatch ripple, mixed-mode conversion).

**In 0.10.3**

- Thermal: the radiation solve no longer drifts away on hot boards. Above about 180 °C in still air, or about 105 °C with radiation as the only cooling (vacuum, conduction-cooled cards), earlier versions could report a temperature far too low. It now meets the energy balance within 1 % in those cases and warns if it ever stops short of convergence. Found by checking the solvers against closed-form results; the other eight comparisons (IPC-2221B table, capacitor mounting inductance, plane cavity, eye diagram, delay, return vias, convection, cooling suggestion, drop with return) agreed
- Places in the report and the JSON output are printed as the KiCad editor counts them (y downwards) for KiCad boards
- `init` names the likely rails it could not guess a source and load for
- Plane impedance refuses a net that is routed rather than poured, instead of printing a meaningless figure

**In 0.10.2**

Found by trying the program the way a first user would:

- A project is checked before it runs. A misspelt key is named with the nearest known one, a value that cannot be meant (negative current or power, a limit of zero, a board with no way to lose heat) is refused, and a project that asks for no check is an error instead of a pass. `--set` on an unknown key is refused the same way
- Every error of the command line ends in one line and exit code 2; a traceback no longer looks like "a check failed". Negative or zero options, a raster pitch too fine to solve, a layer that is not on the board each say what is wrong
- Browser interface: requests from pages of other sites are refused, a bad run request no longer blocks later runs, uploads are limited to 256 MB and removed on exit
- `xtalk` and `retvia` warn when a net pattern matches nothing

**In 0.10.1**

Readers checked against what other layout tools write (by review with hand-made files; still no sample from those tools):

- IPC-2581: every pad of a pin that has several, negative sets and layers left out instead of read as copper, pad stacks placed in the step, pad shapes written in place or made of several pieces, nets from `LogicalNet`, `No Net`, stackup groups that number their own layers, a board step behind a panel step, `Xform` scale, dictionary units for line widths, unfilled outlines
- ODB++: user symbols take their size from the symbol's own drawing, text after the net list keeps no net, pins without feature references are found by their place, oblong pads drawn as a stroke, a board step beside a panel step, zip files with backslash paths
- Altium: arcs in the board outline, split lines on plane layers are no longer conductors, split planes are named in a warning instead of imported solid on a made-up net, damaged region records are skipped, hatched pours no longer raise the repour warning
- Clearance: pairs of nets that touch are named as such

**In 0.10**

- Plane impedance uses the loop inductance of each capacitor as it is mounted: body over the nearest plane, copper from the pads to the vias, the via pair down to the planes. The report lists the pieces; capacitors without a via to their plane are named
- The demo board's capacitors have their vias
- Gerber and Excellon as other tools write them: several commands in one block, modal operation codes, trailing-zero formats, single-quadrant arcs, drill files with kept leading zeros, `FILE_FORMAT`, mixed plating, slots, repeats and routing moves
- Net names with brackets (`D[0]`) are matched as names; short track pieces count in the delay of a net; a via in the middle of a track counts as a layer change

**In 0.9**

- A hot board gets a way out: when a thermal check fails, the report names the air speed that would meet every thermal limit, or says that air alone is not enough
- `stackup` in the project file replaces or adjusts the stackup of the board file, for formats that carry none; the starter project of such a file lists the guess so it can be corrected
- `fempcb run project.json --set thermal.ambient_c=70` changes a value for one run (corners, what-ifs); `docs/ci.md` shows a GitHub Actions gate

**In 0.8**

- Clearance: the smallest spacing between nets at different voltages on every layer, against IPC-2221B table 6-1 or a spacing of your own (`clearance` in the project file, `fempcb clearance`)
- Return vias: where a signal changes layer and its reference plane with it, the distance to the nearest via that joins the two planes is checked; changes onto a plane of another net are listed (`return_vias`, `fempcb retvia`)

**In 0.7**

- Gerber X2 sets are read (folder, `.zip`, `.gbrjob` or one file of the set, with Excellon drill files): nets and pins from the X2 attributes, stackup from the job file. Checked against the KiCad files of 24 boards plotted by KiCad 10

**In 0.6**

- Eye diagram of a routed net or pair: give a channel a bit rate and the report shows the eye of the route for a PRBS7 pattern, with eye height and width as checks (`bitrate_gbps` in `channels`, `fempcb netsp --bitrate`)
- Delay matching: groups of nets that must arrive together, each segment at the speed of its own layer, via barrels included; the report says how much track the fast nets need (`timing` in the project file, `fempcb match`)

**In 0.5**

- A power plane that misses its target impedance gets a suggestion: which capacitors beside the part would meet it (0.5.1)
- ODB++ jobs are read (`.zip`, `.tgz` or the job folder), checked against the KiCad files of 24 boards exported by KiCad 10
- The report shows where the failed checks are: numbered marks on the board, the same numbers in the table; the JSON result carries the position of each check
- `fempcb run board.kicad_pcb` works without a project file: it writes the starter project beside the board and runs it
- KiCad custom-shaped pads keep their drawn copper (they could leave a part unconnected before)
- Differential pairs in the routed-net S-parameters: Sdd of the pair as drawn, skew inside the pair (`partner` in `channels`, `fempcb netsp --partner`)
- Heat sink on a component (`theta_sa`)
- Browser interface: "add a check" menu for the ground return, crosstalk and the warm-up run
- The USB pair of the demo board is drawn as a proper pair

**In 0.4**

- Crosstalk: tracks of different nets that run side by side are found and solved as coupled lines; near-end and far-end noise per victim against a limit (`crosstalk` in the project file, `fempcb xtalk`)
- Vias in the S-parameters of a route are coaxial sections with the unused barrel as an open stub; the quarter-wave resonance of the longest stub is checked
- The demo board has two more planted faults (ground via of the regulator, reset line beside the clock)

**In 0.3**

- Return path: `"return": "GND"` on a rail solves the ground side too and checks supply plus return drop
- Warm-up run: board temperature against time after power-on, time to reach a limit
- S-parameters of a routed net between two pads (`fempcb netsp`, `channels` in the project file), insertion and return loss checks
- `fempcb compare old.json new.json`: what changed between two runs of a board
- Tracks and pours are painted by area coverage, so copper resistance no longer depends on the grid (thin and angled tracks were off by 20–50 %, now 1–3 %)
- A load that is not connected to its source is reported as a failed check instead of stopping the run
- Browser interface: board preview, rail / heat source / impedance suggestions read from the board
- HyperLynx reader keeps net names with parentheses; KiCad 7–10 and IPC-2581 fixtures in the tests
- Thermal solve about 7 times faster

**In 0.2**

- Board import: KiCad `.kicad_pcb`, IPC-2581, Altium `.PcbDoc` (binary and ASCII), HyperLynx `.hyp`
- Multilayer DC drop with via currents; layered board temperature with radiation, chassis edges and two-resistor components; the two solved together
- Impedance scan of every routed track with reference-plane and plane-gap detection
- Width for a target impedance on the board's stackup; manufacturing tolerance and yield
- Power-plane impedance with decoupling capacitors
- Project file, PASS/FAIL report as HTML, JSON and JUnit XML; exit code for CI
- Browser interface (`fempcb gui`), demo board (`fempcb demo`)

Not verified yet: Altium files saved by Altium Designer itself, the KiCad
plugin inside a running KiCad, comparison with measurement.
