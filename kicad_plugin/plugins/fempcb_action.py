"""KiCad action plugin: open the board that is being edited in fempcb.

The plugin itself is a launcher.  It looks for the fempcb program in this
order: the FEMPCB_EXE environment variable, a copy (or the unpacked ``fempcb``
folder) placed next to this file, the PATH and the usual install folders, and finally a fempcb package
importable by KiCad's own Python.
"""
import os
import shutil
import subprocess
import sys
import threading

import pcbnew
import wx

HERE = os.path.dirname(os.path.abspath(__file__))
HELP = ("fempcb was not found.\n\n"
        "Download the fempcb program for your system from\n"
        "https://github.com/Melihakbulut221/fem-pcb-sim/releases\n"
        "and unpack it. Then either copy the unpacked fempcb folder next\n"
        "to this plugin ({here}), put that folder on your PATH, or point\n"
        "the FEMPCB_EXE environment variable at the program inside it.\n\n"
        'With Python:  pip install "fempcb[plot] @ git+https://github.com/Melihakbulut221/fem-pcb-sim"')


def find_program():
    names = ["fempcb.exe", "fempcb"] if os.name == "nt" else ["fempcb"]
    cands = [os.environ.get("FEMPCB_EXE")]
    cands += [os.path.join(HERE, n) for n in names]
    cands += [shutil.which(n) for n in names]
    home = os.path.expanduser("~")
    cands += [os.path.join(HERE, "fempcb", n) for n in names]      # the unpacked folder of the download
    places = [os.path.join(home, ".local", "bin"), "/usr/local/bin", "/opt/homebrew/bin", "/opt",
              os.path.join(home, "Applications"), "/Applications", os.path.join(home, "bin"), home]
    places += [os.environ[k] for k in ("LOCALAPPDATA", "ProgramFiles") if os.environ.get(k)]
    for folder in places:
        cands += [os.path.join(folder, n) for n in names]
        cands += [os.path.join(folder, "fempcb", n) for n in names]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


class FempcbAction(pcbnew.ActionPlugin):
    def defaults(self):
        self.name = "fempcb: check this board"
        self.category = "Analysis"
        self.description = "DC drop, temperature and impedance checks of the saved board with fempcb"
        self.show_toolbar_button = True
        self.icon_file_name = os.path.join(HERE, "icon.png")

    def Run(self):
        path = pcbnew.GetBoard().GetFileName()
        if not path or not os.path.exists(path):
            wx.MessageBox("Save the board first: fempcb reads the file on disk.", "fempcb")
            return
        exe = find_program()
        if exe:
            subprocess.Popen([exe, "gui", path])
            return
        try:
            from fempcb.gui import serve
        except Exception:
            wx.MessageBox(HELP.format(here=HERE), "fempcb")
            return
        threading.Thread(target=serve, args=(path,), daemon=True).start()
