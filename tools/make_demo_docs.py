"""Regenerate docs/demo_report.html and the figures in docs/img from the demo."""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, "..")
sys.path.insert(0, root)

from fempcb.project import run_project                     # noqa: E402
from fempcb.report import figures, html_report             # noqa: E402

res = run_project(os.path.join(root, "examples", "demo", "demo.fempcb.json"), progress=print)
figs = figures(res)
print(sorted(figs))
names = {"dc_+3V3": "demo_dc", "dc_GND (return of +3V3)": "demo_return", "thermal": "demo_thermal",
         "impedance": "demo_zscan", "transient": "demo_transient", "layers": "demo_layers", "findings": "demo_findings"}
for key, png in figs.items():
    name = names.get(key)
    if name is None:
        for prefix, n in (("pdn", "demo_pdn"), ("tol", "demo_tolerance"), ("chan_0", "demo_channel"), ("eye_0", "demo_eye")):
            if key.startswith(prefix):
                name = n
    if name:
        with open(os.path.join(root, "docs", "img", name + ".png"), "wb") as f:
            f.write(png)
with open(os.path.join(root, "docs", "demo_report.html"), "w", encoding="utf-8") as f:
    f.write(html_report(res, figs))
print(res.summary())

# the excerpt in the README: the same summary without the informative lines
lines = [l for l in res.summary().splitlines() if "[INFO]" not in l and not l.strip().startswith("warning")]
readme = os.path.join(root, "README.md")
with open(readme, encoding="utf-8") as f:
    text = f.read()
a = text.index("```text\nfempcb demo board:")
b = text.index("```", a + 8)
with open(readme, "w", encoding="utf-8") as f:
    f.write(text[:a] + "```text\n" + "\n".join(lines) + "\n" + text[b:])
