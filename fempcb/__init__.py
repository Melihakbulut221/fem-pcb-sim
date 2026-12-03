"""fempcb - a small finite-element PCB simulator.

* transmission-line cross-sections: impedance, RLGC, crosstalk, S-parameters
* DC IR-drop in copper shapes
* steady-state board temperature, with electro-thermal coupling

All quantities are SI; multiply by :data:`mm`, :data:`um` or :data:`mil` to
enter dimensions in the usual PCB units.
"""
from . import analytic, presets
from .board import Board
from .dc import PlaneDC
from .mesh import TriMesh, tensor_mesh
from .thermal import ThermalBoard, effective_k, solve_electrothermal
from .tline import TLine, write_touchstone
from .xsection import CrossSection

mm = 1e-3
um = 1e-6
mil = 25.4e-6
oz = 34.8e-6  # thickness of 1 oz/ft^2 copper

__version__ = "0.1.0"
__all__ = ["Board", "CrossSection", "PlaneDC", "TLine", "ThermalBoard", "TriMesh",
           "analytic", "effective_k", "mil", "mm", "oz", "presets",
           "solve_electrothermal", "tensor_mesh", "um", "write_touchstone"]
