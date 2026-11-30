"""Loads the compiled `erforce_sim` module (pybind11 wrapper of the ER-Force simulator).

Search order:
  1. already importable (e.g. installed / on PYTHONPATH)
  2. $ERFORCE_SIM_PATH
  3. <repo>/simulator/build-py/python  (default build dir, see README)
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

_DEFAULT_BUILD = Path(__file__).resolve().parents[2] / "simulator" / "build-py" / "python"


def _load():
    try:
        return importlib.import_module("erforce_sim")
    except ImportError:
        pass
    for p in (os.environ.get("ERFORCE_SIM_PATH"), str(_DEFAULT_BUILD)):
        if p and Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)
    try:
        return importlib.import_module("erforce_sim")
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "erforce_sim module not found. Build it with:\n"
            "  cmake -S simulator -B simulator/build-py -DBUILD_PYTHON_BINDINGS=ON\n"
            "  cmake --build simulator/build-py --target erforce_sim -j\n"
            "or point ERFORCE_SIM_PATH to the directory containing erforce_sim*.so"
        ) from e


erforce_sim = _load()
SimCore = erforce_sim.SimCore

# column indices of SimCore.robots()
R_ID, R_X, R_Y, R_TH, R_VX, R_VY, R_W, R_TOUCH, R_IR, R_CHARGED = range(10)
# indices of SimCore.ball()
B_X, B_Y, B_Z, B_VX, B_VY, B_VZ = range(6)
