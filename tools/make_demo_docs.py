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
