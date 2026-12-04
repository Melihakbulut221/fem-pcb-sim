"""Pack kicad_plugin/ into the zip that KiCad's Plugin and Content Manager
installs with "Install from File..."."""
import os
import sys
import zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = os.path.join(ROOT, "kicad_plugin")


def build(out):
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for folder, _, files in os.walk(SRC):
            for name in sorted(files):
                if name.endswith(".pyc"):
                    continue
                full = os.path.join(folder, name)
                z.write(full, os.path.relpath(full, SRC))
    return out


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "dist", "fempcb-kicad-plugin.zip")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    print("wrote", build(out))
