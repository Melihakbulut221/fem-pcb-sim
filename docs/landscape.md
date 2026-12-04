# Where fempcb sits

Notes from reading the public documentation of the tools people use for these
questions (December 2026), and what was taken from them. They describe the
other tools only as far as their own documentation does; nothing here was
measured against them.

## Commercial tools that set the expectations

**Siemens HyperLynx (PI, SI, Thermal).** The reference for what a board-level
check looks like. Its DC-drop analysis takes voltage sources and current sinks
on pins, solves the copper of all layers with the vias, and reports voltage
drop, current density and via current against limits. The example limits in
its material — 15 A/mm² in copper, 1 A in a via, 50 mV or 5 % drop — are the
defaults here. Its thermal solver takes component power with θJC and θSA, air
speed and direction, wedge locks as an edge resistance with a sink
temperature, and screws as conductances; it co-simulates with DC drop so that
copper loss heats the board and temperature raises resistance. The same set
of inputs is the shape of fempcb's `thermal` section. Its signal-integrity
side screens a routed board before any detailed simulation: impedance per
net, coupled lengths and crosstalk estimates per victim, via stubs,
differential skew. fempcb's impedance scan, crosstalk scan, stub-resonance
and skew checks answer the same screening questions with a field solver on
the board's own stackup. Its board format, the `.hyp` BoardSim file, is plain
text that most layout tools can export, which is why fempcb reads and writes
it. The usual way boards reach these tools from other vendors' layout
programs is ODB++, which fempcb reads as well. Its design-rule checker
(HyperLynx DRC) adds the geometric rules a field solver does not see: a
signal via that changes reference plane with no stitching via nearby,
nets that are too close for the voltage between them, length and delay
matching of buses. fempcb's `return_vias`, `clearance` (against IPC-2221B)
and `timing` sections are the same three rules. Its decoupling analysis
helps choose capacitors for a plane that misses its target impedance;
fempcb ends a failed plane check with a proposal of its own (capacitor
values beside the part) and a failed thermal check with the air speed that
would be enough.
Where HyperLynx simulates a net with IBIS driver and receiver models, fempcb
stops at the channel: S-parameters of the route and the eye of the route
alone for a bit pattern, with matched ends.

**Siemens Simcenter Flotherm, Flotherm PCB and Flotherm XT.** The thermal
side of the same vendor: 3-D CFD of the air around the board. What matters
for a 2-D tool is how they represent the board itself, in increasing
fidelity: one block with orthotropic conductivity; one conductivity per layer
from its copper coverage; a conductivity map per layer taken from the layer
artwork; and fully explicit copper. fempcb uses the third (a map per layer
from the rasterised copper). Their component models are the two-resistor
model (θJC, θJB) and DELPHI networks; fempcb implements the two-resistor
model. What they have and fempcb does not is the air: fempcb takes convection
coefficients as inputs and cannot predict the flow in an enclosure. For
the first two levels it hands over the numbers instead: `fempcb props`
prints the copper coverage and conductivity of each layer and the
equivalent conductivity of the whole board along and through it, ready to
type into a compact board of an airflow model.

**Ansys SIwave / Icepak, Cadence Sigrity / Celsius, Keysight PIPro, Altium's
PDN Analyzer, Zuken, Polar Si9000.** The same questions with different
front-ends: DC IR drop with via currents, plane resonance and decoupling
analysis, electro-thermal co-simulation, impedance calculators with etch
factor and tolerance. The plane-pair cavity model and target-impedance check
in fempcb follow the standard treatment these tools popularised; the
field-solver-based impedance scan of a routed board follows the per-segment
reports of SI screening tools.

## Open tools

| Tool | What it does | Difference here |
|---|---|---|
| KiCad's built-in calculator | closed-form impedance and track current | fempcb solves the real cross-section of each routed track |
| KiPI and similar KiCad PDN plugins | FEM DC and AC analysis of a net inside KiCad | fempcb is KiCad-independent, also reads ODB++ / IPC-2581 / Gerber X2 / Altium / HyperLynx, and has no non-commercial-licensed mesher inside |
| Fill-resistance plugins | resistance of a zone by finite differences | one net at a time, no vias-with-current report or limits |
| Z0 / impedance plugins | impedance of selected tracks from formulas | no reference-plane detection or plane-gap check |
| Copper thermal plugins | early-stage board heating estimates | no layered model, radiation, chassis contacts or coupling to DC loss |
| openEMS, Elmer, FEniCS, Palace | general field solvers | far more capable, but the user builds the model; fempcb goes from the board file to a verdict |

## What fempcb adds

- **File in, verdict out.** A project file, limits, PASS/FAIL, an exit code,
  JUnit XML. A board can be gated in CI like code.
- **One model for drop and heat.** The same raster carries the DC solution and
  the temperature, so the coupling costs nothing extra.
- **Impedance of the board as routed.** Every track against the planes
  actually under it, with the lengths that have none.
- **Yield, not only nominal.** Tolerances go through the field solver.
- **Neutral formats.** ODB++, IPC-2581, Gerber X2 and `.hyp` reach every
  major layout tool without a per-vendor reader.
- **A way out with the verdict.** A failed check says what would pass: vias
  to add beside an overloaded barrel, capacitors beside a noisy plane, the
  air speed for a hot board, the track a short net of a bus needs, the
  spacing a crosstalk victim needs.
- **Supply and return.** The ground side of a rail is solved with the same
  currents, and the check is on the drop the load really sees.
- **Checked against closed forms**, with the comparisons in the test suite.

## What it does not replace

Airflow (CFD), full-wave effects (via fields, bends, radiation), power cycling
profiles, signal-integrity simulation with driver and receiver models (IBIS,
equalisation, jitter, several aggressors at once), creepage across slots and
through the dielectric, and any kind of sign-off. See the limits in the README.
