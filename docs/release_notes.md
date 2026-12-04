fempcb checks a routed board straight from its layout file: DC drop and via
currents of each rail, board temperature, the impedance of every track, the
impedance of power planes, each against a limit, in one HTML report.

**Downloads**

| File | For |
|---|---|
| `fempcb-windows-x86_64.exe` | Windows: double-click for the browser interface, or use from a terminal |
| `fempcb-macos-arm64` | macOS on Apple silicon: `chmod +x` it and clear quarantine with `xattr -d com.apple.quarantine fempcb-macos-arm64` |
| `fempcb-linux-x86_64` | Linux: `chmod +x` it |
| `fempcb-kicad-plugin.zip` | KiCad: Plugin and Content Manager → Install from File (needs the program above) |
| `fempcb-0.2.0-py3-none-any.whl` | Python 3.10+: `pip install fempcb-0.2.0-py3-none-any.whl matplotlib` |
| `fempcb-demo-report.html` | what a report looks like |

The programs are not code-signed, so Windows and macOS ask before the first
start.

**New in 0.2**

- Board import: KiCad `.kicad_pcb`, IPC-2581, Altium `.PcbDoc` (binary and ASCII), HyperLynx `.hyp`
- Multilayer DC drop with via currents; layered board temperature with radiation, chassis edges and two-resistor components; the two solved together
- Impedance scan of every routed track with reference-plane and plane-gap detection
- Width for a target impedance on the board's stackup; manufacturing tolerance and yield
- Power-plane impedance with decoupling capacitors
- Project file, PASS/FAIL report as HTML, JSON and JUnit XML; exit code for CI
- Browser interface (`fempcb gui`), demo board (`fempcb demo`)

Not verified yet: Altium files saved by Altium Designer itself, the KiCad
plugin inside a running KiCad, comparison with measurement.
