"""Build the demo board used by the examples and the tests.

A 60 x 40 mm four-layer board: a 5 V input connector J1, a regulator U1 that
makes 3.3 V, two loads U2 and U3 fed through a copper pour with a neck, a
ground plane with a slot, a 90 ohm differential pair and one clock track
that crosses the slot.  Run it to regenerate ``demo_board.hyp``.
"""
import os

import numpy as np

from fempcb.layout import Component, Layout, Pad, Polygon, StackLayer, Track, Via, write_layout

MM = 1e-3


def rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) * MM


def demo_board():
    lay = Layout("demo_board")
    lay.stackup = [
        StackLayer("F.Cu", "copper", 35e-6),
        StackLayer("prepreg 1", "dielectric", 0.11e-3, 4.1, 0.018, "2116"),
        StackLayer("In1.Cu", "copper", 35e-6),
        StackLayer("core", "dielectric", 1.2e-3, 4.5, 0.018, "FR-4"),
        StackLayer("In2.Cu", "copper", 35e-6),
        StackLayer("prepreg 2", "dielectric", 0.11e-3, 4.1, 0.018, "2116"),
        StackLayer("B.Cu", "copper", 35e-6),
    ]
    lay.outline = [rect(0, 0, 60, 40)]

    # ground plane on In1 with a slot, solid ground on B.Cu
    slot = rect(34, 8, 35.2, 20)
    lay.polygons.append(Polygon("In1.Cu", "GND", rect(0.5, 0.5, 59.5, 39.5), holes=[slot]))
    lay.polygons.append(Polygon("B.Cu", "GND", rect(0.5, 0.5, 59.5, 39.5)))
    # 3.3 V: pour on In2 and a shape on top with a 1 mm neck
    lay.polygons.append(Polygon("In2.Cu", "+3V3", rect(18, 22, 58, 38)))
    lay.polygons.append(Polygon("F.Cu", "+3V3", np.array(
        [[16, 27], [24, 27], [24, 29.5], [30, 29.5], [30, 27], [56, 27], [56, 35], [30, 35],
         [30, 30.5], [24, 30.5], [24, 33], [16, 33]]) * MM))
    lay.polygons.append(Polygon("F.Cu", "+5V", rect(2, 26, 12, 34)))

    def part(ref, x, y, w, h, pads, value=""):
        c = Component(ref, value, "", x * MM, y * MM, 0.0, "top",
                      ((x - w / 2) * MM, (y - h / 2) * MM, (x + w / 2) * MM, (y + h / 2) * MM))
        lay.components[ref] = c
        for num, net, dx, dy, pw, ph in pads:
            p = Pad(net, ("F.Cu",), (x + dx) * MM, (y + dy) * MM, "rect", pw * MM, ph * MM, 0.0, 0.0, ref, num)
            lay.pads.append(p)
            c.pads.append(p)

    part("J1", 4, 30, 5, 8, [("1", "+5V", 0, 2, 2, 2), ("2", "GND", 0, -2, 2, 2)], "5 V in")
    part("U1", 14, 30, 4, 6, [("1", "+5V", -2.5, 0, 1.5, 3), ("2", "+3V3", 2.5, 0, 1.5, 3),
                             ("3", "GND", 0, -3.2, 2, 1)], "regulator")
    part("U2", 38, 31, 8, 8, [("1", "+3V3", -2, 2, 1.5, 1.5), ("2", "+3V3", 2, 2, 1.5, 1.5),
                             ("3", "GND", 0, -2, 3, 1.5), ("4", "USB_P", -4.3, -1.0, 0.8, 0.2),
                             ("5", "USB_N", -4.3, -1.29, 0.8, 0.2), ("6", "CLK", 4.3, -3, 0.8, 0.3),
                             ("7", "RST", 4.3, -3.8, 0.8, 0.3)], "SoC")
    part("U3", 52, 31, 5, 5, [("1", "+3V3", 0, 1.5, 3, 1.2), ("2", "GND", 0, -1.5, 3, 1.2),
                             ("3", "CLK", -2.9, -4, 0.8, 0.3)], "radio")
    part("J2", 6, 12, 6, 8, [("1", "USB_P", 3.3, 0.3, 0.8, 0.2), ("2", "USB_N", 3.3, 0.01, 0.8, 0.2),
                            ("3", "GND", 0, -3, 3, 1)], "USB")
    for k, (x, y, val) in enumerate(((33, 33.5, "100n"), (43, 33.5, "100n"), (46, 33.5, "4u7"),
                                     (52, 34.2, "100n"), (26, 33.5, "10u")), start=1):
        part(f"C{k}", x, y, 1.6, 0.8, [("1", "+3V3", -0.5, 0, 0.5, 0.6), ("2", "GND", 0.5, 0, 0.5, 0.6)], val)
        # each capacitor has its ground via in the pad; all but C4 have the supply via there too
        lay.vias.append(Via("GND", (x + 0.5) * MM, y * MM, 0.45e-3, 0.2e-3, ("F.Cu", "B.Cu")))
        if k != 4:
            lay.vias.append(Via("+3V3", (x - 0.5) * MM, y * MM, 0.45e-3, 0.2e-3, ("F.Cu", "In2.Cu")))
    lay.polygons.append(Polygon("F.Cu", "+3V3", rect(23.5, 32.5, 26.5, 34)))
    lay.tracks.append(Track("F.Cu", "+5V", 4 * MM, 32 * MM, 11.5 * MM, 30 * MM, 1.5e-3))

    # vias that tie the top 3.3 V shape to the inner pour, and ground stitching
    for x in (20, 22, 34, 36, 40, 42, 50, 52, 54):
        lay.vias.append(Via("+3V3", x * MM, 32 * MM, 0.6e-3, 0.3e-3, ("F.Cu", "In2.Cu")))
    for x, y in ((4, 28), (14, 26.8), (37.2, 29), (38.8, 29), (52, 29.5), (6, 9)):     # in the ground pads
        lay.vias.append(Via("GND", x * MM, y * MM, 0.6e-3, 0.3e-3, ("F.Cu", "B.Cu")))

    # USB pair: 0.16 mm tracks, 0.13 mm gap, over the In1 ground plane
    w = 0.16e-3
    routes = {"USB_P": [(9.3, 12.3), (26, 12.3), (30, 16.3), (30, 30.0), (33.7, 30.0)],
              "USB_N": [(9.3, 12.01), (26.12, 12.01), (30.29, 16.18), (30.29, 29.71), (33.7, 29.71)]}   # 0.29 mm beside
    for net, pts in routes.items():
        for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
            lay.tracks.append(Track("F.Cu", net, xa * MM, ya * MM, xb * MM, yb * MM, w))
    # clock: 0.2 mm track that crosses the ground slot at x = 34 .. 35.2
    for (xa, ya), (xb, yb) in (((42.3, 28), (44, 28)), ((44, 28), (44, 14)), ((44, 14), (30, 14)),
                               ((30, 14), (30, 10)), ((30, 10), (49.1, 10)), ((49.1, 10), (49.1, 27))):
        lay.tracks.append(Track("F.Cu", "CLK", xa * MM, ya * MM, xb * MM, yb * MM, 0.2e-3))
    # reset: runs 11 mm beside the clock with a 0.2 mm gap
    part("TP1", 40, 16, 1.5, 1.5, [("1", "RST", 0, 0, 1.0, 1.0)], "reset")
    for (xa, ya), (xb, yb) in (((42.3, 27.2), (43.6, 27.2)), ((43.6, 27.2), (43.6, 16)), ((43.6, 16), (40, 16))):
        lay.tracks.append(Track("F.Cu", "RST", xa * MM, ya * MM, xb * MM, yb * MM, 0.2e-3))
    return lay


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    for out in (os.path.join(here, "demo_board.hyp"),
                os.path.join(here, "..", "..", "fempcb", "data", "demo_board.hyp")):   # copy shipped in the wheel
        write_layout(demo_board(), out)
        print(f"wrote {os.path.normpath(out)}")
