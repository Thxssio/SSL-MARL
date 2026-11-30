"""Small 2D helpers (vectorised with numpy)."""
from __future__ import annotations

import numpy as np


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def to_local(dx, dy, theta):
    """Rotate a global vector (dx, dy) into the frame of a robot with orientation theta.
    Returns (forward, left)."""
    c, s = np.cos(theta), np.sin(theta)
    return c * dx + s * dy, -s * dx + c * dy


def to_global(f, l, theta):
    c, s = np.cos(theta), np.sin(theta)
    return c * f - s * l, s * f + c * l
