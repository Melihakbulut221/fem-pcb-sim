# Checking a board in CI

`fempcb run` exits with 0 when every check passes and 1 otherwise, and writes
JUnit XML, so a board file can be gated like code. Keep the project file
(`board.fempcb.json`) next to the board in the repository.

## GitHub Actions

```yaml
name: board checks
on:
  push:
    paths: ["hardware/**"]
  pull_request:
    paths: ["hardware/**"]

jobs:
  fempcb:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Get fempcb
        run: |
          curl -L -o fempcb https://github.com/Melihakbulut221/fem-pcb-sim/releases/latest/download/fempcb-linux-x86_64
          chmod +x fempcb
      - name: Run the checks
        run: ./fempcb run hardware/board.fempcb.json --report report.html --json result.json --junit result.xml
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: fempcb-report
          path: |
            report.html
            result.json
            result.xml
```

The HTML report is self-contained: download the artifact and open it. Most CI
systems can show `result.xml` as a test report, one test per check, named
`group: check`.

## Corners

`--set` changes a value of the project for one run, so the same project can
be run at several corners without copies:

```bash
fempcb run board.fempcb.json --set thermal.ambient_c=70 --junit hot.xml
fempcb run board.fempcb.json --set rails.0.sinks.0.current=3.5 --junit peak.xml
```

## Comparing two revisions

`fempcb compare old.json new.json` reads two JSON results (`--json`) and
prints what changed between them: checks that started or stopped failing and
the values that moved. A worst-load check is followed when the worst load
moves to another part, and inputs that differ between the two runs (limits,
load currents, ambient, dissipation, the board file) are named first, so a
hotter ambient is not read as a worse board. Exit code 1 means a check went
from passing to failing.

## With pip instead of the program

```bash
pip install https://github.com/Melihakbulut221/fem-pcb-sim/releases/latest/download/fempcb-0.11.4-py3-none-any.whl matplotlib
fempcb run hardware/board.fempcb.json
```
