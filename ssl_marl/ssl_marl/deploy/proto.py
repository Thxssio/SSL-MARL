"""Python classes for the SSL protocols (vision, simulation control), generated on demand.

The .proto files live in simulator/src/protobuf/protobuf; protoc writes the *_pb2.py into
`_gen/` (git-ignored) the first time they are needed.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]            # repo root (…/TCC)
PROTO_ROOT = _ROOT / "simulator" / "src" / "protobuf"
GEN = Path(__file__).resolve().parent / "_gen"
FILES = [
    "protobuf/ssl_gc/state/ssl_gc_common.proto",
    "protobuf/ssl_vision/ssl_detection.proto",
    "protobuf/ssl_vision/ssl_geometry.proto",
    "protobuf/ssl_vision/ssl_wrapper.proto",
    "protobuf/ssl_sim/ssl_simulation_config.proto",
    "protobuf/ssl_sim/ssl_simulation_error.proto",
    "protobuf/ssl_sim/ssl_simulation_control.proto",
    "protobuf/ssl_sim/ssl_simulation_robot_control.proto",
    "protobuf/ssl_sim/ssl_simulation_robot_feedback.proto",
]


def _generate():
    GEN.mkdir(exist_ok=True)
    cmd = ["protoc", f"-I{PROTO_ROOT}", "-I/usr/include", f"--python_out={GEN}", *FILES]
    subprocess.run(cmd, check=True)


def load():
    if not (GEN / "protobuf" / "ssl_sim" / "ssl_simulation_robot_control_pb2.py").exists():
        _generate()
    if str(GEN) not in sys.path:
        sys.path.insert(0, str(GEN))
    from protobuf.ssl_sim import (ssl_simulation_control_pb2 as control,  # noqa: E402
                                  ssl_simulation_robot_control_pb2 as robot_control,
                                  ssl_simulation_robot_feedback_pb2 as robot_feedback)
    from protobuf.ssl_vision import ssl_wrapper_pb2 as wrapper  # noqa: E402
    return wrapper, control, robot_control, robot_feedback
