"""Board layout import: KiCad, Altium, IPC-2581, HyperLynx."""
import os

from .altium import read_altium
from .altium_write import write_altium_ascii, write_altium_binary
from .hyp import read_hyp, write_hyp
from .ipc2581 import read_ipc2581
from .kicad import read_kicad
from .model import Component, Layout, Pad, Polygon, StackLayer, Track, Via

_READERS = {".kicad_pcb": read_kicad, ".pcbdoc": read_altium, ".hyp": read_hyp,
            ".xml": read_ipc2581, ".cvg": read_ipc2581, ".ipc": read_ipc2581}
_WRITERS = {".hyp": write_hyp, ".pcbdoc": write_altium_binary}


def read_layout(path):
    """Read any supported board file; the format is chosen by extension and,
    failing that, by content."""
    ext = os.path.splitext(path)[1].lower()
    if ext in _READERS:
        return _READERS[ext](path)
    with open(path, "rb") as fh:
        head = fh.read(4096)
    if head.startswith(b"\xd0\xcf\x11\xe0") or b"RECORD=" in head.upper():
        return read_altium(path)
    if b"(kicad_pcb" in head:
        return read_kicad(path)
    if b"IPC-2581" in head:
        return read_ipc2581(path)
    if b"{VERSION" in head.upper() or b"{BOARD" in head.upper():
        return read_hyp(path)
    raise ValueError(f"unrecognised board file: {path} (supported: .kicad_pcb, .PcbDoc, "
                     "IPC-2581 .xml/.cvg, HyperLynx .hyp)")


def write_layout(layout, path):
    """Write a layout as HyperLynx ``.hyp`` or Altium ``.PcbDoc``."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in _WRITERS:
        raise ValueError("can write .hyp and .PcbDoc only")
    _WRITERS[ext](layout, path)


__all__ = ["Component", "Layout", "Pad", "Polygon", "StackLayer", "Track", "Via", "read_altium",
           "read_hyp", "read_ipc2581", "read_kicad", "read_layout", "write_altium_ascii",
           "write_altium_binary", "write_hyp", "write_layout"]
