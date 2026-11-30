from __future__ import annotations

import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field as dc_field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QSurfaceFormat,
    QWheelEvent,
)
from PyQt6.QtWidgets import QSizePolicy, QWidget

from .robot_faces import RobotFaceAtlas


def tr(text):  # TAURA's i18n hook; labels stay untranslated here
    return text

try:
    from PyQt6.QtOpenGLWidgets import QOpenGLWidget

    _QT_OPENGL_AVAILABLE = True
except Exception:
    QOpenGLWidget = QWidget  # type: ignore[misc,assignment]
    _QT_OPENGL_AVAILABLE = False

try:
    import pyqtgraph as pg

    _PYQTGRAPH_AVAILABLE = True
except Exception:
    pg = None  # type: ignore[assignment]
    _PYQTGRAPH_AVAILABLE = False

_BACKEND_ENV = os.getenv("TAURA_VISUALIZER_BACKEND", "").strip().lower()
_PATH_OVERLAY_ENV = os.getenv("TAURA_PATH_OVERLAY_BACKEND", "").strip().lower()
_PROFILE_AUTO = "auto"
_PROFILE_SSL = "ssl"
_PROFILE_V3S = "v3s"
_PROFILE_RENDER_CHOICES = (_PROFILE_AUTO, _PROFILE_SSL, _PROFILE_V3S)


def _in_container() -> bool:
    return os.path.exists("/.dockerenv") or bool(os.getenv("container"))


def _has_nvidia_runtime() -> bool:
    value = os.getenv("NVIDIA_VISIBLE_DEVICES", "").strip().lower()
    return value not in ("", "none", "void")


def _has_dri_device() -> bool:
    return os.path.exists("/dev/dri/renderD128") or os.path.exists("/dev/dri/card0")


def _glx_is_usable() -> bool:
    display = str(os.getenv("DISPLAY", "")).strip()
    if not display:
        return False

    glxinfo = shutil.which("glxinfo")
    if not glxinfo:
        # If probe tool is unavailable, keep conservative behavior in containers.
        return not _in_container()

    try:
        result = subprocess.run(
            [glxinfo, "-B"],
            check=False,
            capture_output=True,
            text=True,
            timeout=1.5,
        )
    except Exception:
        return False

    if result.returncode != 0:
        return False

    out = f"{result.stdout}\n{result.stderr}".lower()
    known_failures = (
        "failed to create dri3 screen",
        "failed to create drawable",
        "failed to load driver",
        "error:",
    )
    if any(token in out for token in known_failures):
        return False

    return "opengl renderer string" in out


def _should_use_opengl_auto() -> bool:
    if not _QT_OPENGL_AVAILABLE:
        return False
    # In containers, only consider OpenGL when GPU runtime is exposed.
    if _in_container() and not (_has_nvidia_runtime() or _has_dri_device()):
        return False
    return _glx_is_usable()


_FORCE_QPAINTER = _BACKEND_ENV in ("qpainter", "raster", "software", "cpu")
_FORCE_OPENGL = _BACKEND_ENV in ("opengl", "gl")

if _FORCE_QPAINTER:
    _FIELD_WIDGET_BACKEND = "qpainter"
elif _FORCE_OPENGL and _QT_OPENGL_AVAILABLE:
    _FIELD_WIDGET_BACKEND = "opengl"
else:
    # Default to QPainter for stability. OpenGL remains available only when
    # explicitly requested via TAURA_VISUALIZER_BACKEND=opengl.
    _FIELD_WIDGET_BACKEND = "qpainter"

_FieldWidgetQtBase = QOpenGLWidget if _FIELD_WIDGET_BACKEND == "opengl" else QWidget


def should_enable_global_opengl() -> bool:
    return _FIELD_WIDGET_BACKEND == "opengl"

if _PATH_OVERLAY_ENV in ("pyqtgraph", "pg"):
    _PATH_OVERLAY_BACKEND = "pyqtgraph" if _PYQTGRAPH_AVAILABLE else "qpainter"
elif _PATH_OVERLAY_ENV in ("qpainter", "paint", "native"):
    _PATH_OVERLAY_BACKEND = "qpainter"
else:
    # Default to QPainter for stability. The pyqtgraph overlay can stall visual updates
    # on some Qt/driver combinations while world state keeps updating in ROS.
    _PATH_OVERLAY_BACKEND = "qpainter"


class TeamColor(Enum):
    kYellow = 1
    kBlue = 2


@dataclass
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0


@dataclass
class RobotState:
    id: int = 0
    pose: Pose2D = dc_field(default_factory=Pose2D)
    team_color: TeamColor | None = None


@dataclass
class BallState:
    visible: bool = True
    pose: Pose2D = dc_field(default_factory=Pose2D)


@dataclass
class FieldGeom:
    length: float = 0.0
    width: float = 0.0
    boundary_width: float = 0.0
    goal_width: float = 0.0
    goal_depth: float = 0.0
    penalty_area_depth: float = 0.0
    penalty_area_width: float = 0.0


@dataclass
class PathPoint:
    x: float
    y: float


# Goal threats seen by the goalkeeper (behavior /<team>/goalkeeper_threats), by hypothesis kind.
GOAL_THREAT_COLORS = {
    "shot_in_flight": (244, 67, 54),
    "ball_carrier": (255, 152, 0),
    "pass_receiver": (171, 71, 188),
    "pass_in_flight": (233, 30, 99),
    "loose_ball": (0, 188, 212),
}
GOAL_THREAT_DEFAULT_COLOR = (255, 235, 59)


@dataclass
class GoalThreatPreview:
    kind: str
    origin: PathPoint
    goal_x: float
    open_intervals: List[Tuple[float, float]]
    aim_y: Optional[float]
    weight: float
    time_to_goal_sec: float
    pass_from: Optional[PathPoint] = None   # where the pass that feeds this shot starts

    def color(self) -> Tuple[int, int, int]:
        return GOAL_THREAT_COLORS.get(self.kind, GOAL_THREAT_DEFAULT_COLOR)

    def label(self) -> str:
        return f"{self.kind} w {self.weight:.2f} t {self.time_to_goal_sec:.2f}s"


# OMPL search tree (navigation /<team>/planner_trees): tree grown from the robot, tree grown from the target.
PLANNER_TREE_START_COLOR = (102, 187, 106)
PLANNER_TREE_GOAL_COLOR = (255, 112, 67)
PLANNER_TREE_ALPHA = 110


@dataclass
class PlannerTreePreview:
    # Segment endpoints in pairs: (xs[2i], ys[2i]) -> (xs[2i+1], ys[2i+1]).
    start_xs: List[float] = dc_field(default_factory=list)
    start_ys: List[float] = dc_field(default_factory=list)
    goal_xs: List[float] = dc_field(default_factory=list)
    goal_ys: List[float] = dc_field(default_factory=list)

    def segments(self) -> List[Tuple[Tuple[int, int, int], List[float], List[float]]]:
        return [
            (PLANNER_TREE_START_COLOR, self.start_xs, self.start_ys),
            (PLANNER_TREE_GOAL_COLOR, self.goal_xs, self.goal_ys),
        ]


@dataclass
class PathPreviewItem:
    robot_id: int = -1
    team_color: str = "blue"
    path: List[PathPoint] = dc_field(default_factory=list)
    direct: List[PathPoint] = dc_field(default_factory=list)
    goal_threats: List["GoalThreatPreview"] = dc_field(default_factory=list)
    planner_tree: Optional[PlannerTreePreview] = None


@dataclass
class WorldState:
    # Local monotonic ROS receipt time, never a camera observation timestamp.
    friendly_color: TeamColor = TeamColor.kYellow
    friendly_defends_positive_x: bool = False
    blue_defends_positive_x: bool = False
    field: FieldGeom = dc_field(default_factory=FieldGeom)
    friendly: List[RobotState] = dc_field(default_factory=list)
    opponent: List[RobotState] = dc_field(default_factory=list)
    ball: BallState = dc_field(default_factory=BallState)
    received_at: float | None = None



def HomeColor() -> QColor:
    return QColor(100, 181, 246)

def AwayColor() -> QColor:
    return QColor(239, 154, 154)

def FieldColor() -> QColor:
    return QColor(24, 58, 34)

def FieldLineColor() -> QColor:
    return QColor(232, 232, 232)

def BackgroundColor() -> QColor:
    return QColor(6, 8, 7)

def BallColor() -> QColor:
    return QColor(255, 180, 60)

kDefaultFieldLength = 9.0
kDefaultFieldWidth = 6.0
kDefaultBoundary = 0.5
kDefaultGoalWidth = 1.0
kDefaultGoalDepth = 0.18
kDefaultCenterCircle = 0.5
kDefaultRobotRadius = 0.09
kDefaultBallRadius = 0.0215
kDefaultPenaltyDepth = 0.5
kDefaultPenaltyWidth = 1.35
kBlockedGoalAreaMargin = 0.0

kV3SFieldLength = 1.5
kV3SFieldWidth = 1.3
kV3SBoundary = 0.05
kV3SGoalWidth = 0.6
kV3SGoalDepth = 0.08
kV3SCenterCircle = 0.2
kV3SRobotRadius = 0.045
kV3SPenaltyDepth = 0.2
kV3SPenaltyWidth = 0.6
kV3SCornerChamfer = 0.07

TAG_BLUE = QColor(0, 64, 255)
TAG_YELLOW = QColor(250, 218, 94)
TAG_GREEN = QColor(57, 220, 20)
TAG_RED = QColor(151, 21, 0)
TAG_PURPLE = QColor(102, 51, 153)
V3S_FIELD_FILL = QColor(20, 20, 20)
V3S_ROBOT_BODY = QColor(20, 20, 20)
V3S_ROBOT_STROKE = QColor(160, 160, 160)


def draw_dragged_ball(p: QPainter, center: QPointF, radius: float) -> None:
    p.save()
    p.setOpacity(0.7)
    p.setPen(QPen(Qt.GlobalColor.black, 1))
    p.setBrush(BallColor())
    p.drawEllipse(center, radius, radius)
    p.restore()


def draw_dragged_robot(
    p: QPainter,
    icon: QPixmap,
    color: QColor,
    radius: float,
    direction: float,
    center: QPointF,
) -> None:
    p.save()
    p.setOpacity(0.7)
    if not icon.isNull():
        p.translate(center)
        angle_deg = (-direction * 180.0 / math.pi - 90.0)
        p.rotate(angle_deg)
        center_point = QPointF(-icon.width() / 2.0, -icon.height() / 2.0)
        p.drawPixmap(center_point, icon)
    else:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawEllipse(center, radius, radius)
    p.restore()


@dataclass
class ActiveDrag:
    is_ball: bool
    robot_id: int
    is_yellow: bool
    dir: float
    button: object = Qt.MouseButton.LeftButton


@dataclass
class DragPreview:
    is_ball: bool = False
    robot_id: int = -1
    is_yellow: bool = False
    dir: float = 0.0
    world_pos: QPointF = dc_field(default_factory=QPointF)


class FieldWidget(_FieldWidgetQtBase):

    DragReleased = pyqtSignal(bool, int, bool, float, QPointF, object)
    DragMoved = pyqtSignal(bool, int, bool, float, QPointF, object)
    FieldClicked = pyqtSignal(QPointF, object, object)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._render_backend = _FIELD_WIDGET_BACKEND
        if self._render_backend != "opengl":
            self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
            self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAutoFillBackground(False)
        if self._render_backend == "opengl":
            self._configure_opengl_surface()

        self.world: Optional[WorldState] = None
        self.show_path: bool = False
        self.show_direct_path: bool = False
        self.show_planner_tree: bool = False
        self.show_quadrant_grid: bool = False
        self.quadrant_grid_rows: int = 3
        self.quadrant_grid_cols: int = 4
        self.quadrant_local_rows: int = 6
        self.quadrant_local_cols: int = 6
        self.show_blocked_goal_area: bool = False
        self.blocked_goal_area_margin: float = kBlockedGoalAreaMargin
        self.path_preview: List[PathPreviewItem] = []
        self._render_profile: str = "auto"  # auto | ssl | v3s

        self.left_side_label: str = ""
        self.right_side_label: str = ""

        self.active_drag: Optional[ActiveDrag] = None
        self.drag_preview: Optional[DragPreview] = None
        self._pending_drag_preview: Optional[DragPreview] = None
        self._pending_drag_started_at: float = 0.0
        self._pending_drag_ttl_sec: float = 0.85
        self._drag_effect_world_pos: Optional[QPointF] = None
        self._drag_effect_anchor_world: Optional[QPointF] = None
        self._drag_effect_started_at: float = 0.0

        self._view_zoom: float = 1.0
        self._view_zoom_min: float = 1.0
        self._view_zoom_max: float = 18.0
        self._view_center_world: QPointF = QPointF(0.0, 0.0)
        self._pan_active: bool = False
        self._pan_last_pos: Optional[QPointF] = None

        self._face_atlas = RobotFaceAtlas()
        self._overlay_backend = _PATH_OVERLAY_BACKEND
        self._path_overlay_widget = None
        self._overlay_last_rect: Optional[tuple[int, int, int, int]] = None
        self._overlay_last_signature: Optional[tuple[object, ...]] = None
        self._overlay_geometry_signature: Optional[tuple[object, ...]] = None
        self._overlay_sync_min_interval_sec: float = 1.0 / 120.0
        self._overlay_last_sync_ts: float = 0.0
        self._overlay_sync_pending: bool = False
        self._drag_emit_min_interval_sec: float = 1.0 / 120.0
        self._drag_repaint_min_interval_sec: float = 1.0 / 120.0
        self._last_drag_emit_ts: float = 0.0
        self._last_drag_repaint_ts: float = 0.0
        if self._overlay_backend == "pyqtgraph":
            self._init_path_overlay()

    def _configure_opengl_surface(self) -> None:
        if not _QT_OPENGL_AVAILABLE:
            return
        try:
            fmt = QSurfaceFormat()
            fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
            fmt.setSwapBehavior(QSurfaceFormat.SwapBehavior.DoubleBuffer)
            fmt.setSwapInterval(1)
            fmt.setSamples(4)
            self.setFormat(fmt)
        except Exception:
            pass
        try:
            # We repaint the whole scene on every frame, so preserving
            # partial contents provides no benefit and is more prone to
            # stale-frame issues on some Qt/driver combinations.
            self.setUpdateBehavior(QOpenGLWidget.UpdateBehavior.NoPartialUpdate)
        except Exception:
            pass

    def render_backend(self) -> str:
        return self._render_backend

    def overlay_backend(self) -> str:
        return self._overlay_backend

    def _init_path_overlay(self) -> None:
        if not _PYQTGRAPH_AVAILABLE or pg is None:
            return

        overlay = pg.PlotWidget(self)
        overlay.setObjectName("pathOverlay")
        overlay.setBackground(None)
        overlay.hideAxis("left")
        overlay.hideAxis("bottom")
        overlay.setMenuEnabled(False)
        overlay.setMouseEnabled(x=False, y=False)
        overlay.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        overlay.setStyleSheet("background: transparent; border: 0px;")
        view_box = overlay.getViewBox()
        view_box.setMenuEnabled(False)
        view_box.setMouseEnabled(x=False, y=False)
        view_box.disableAutoRange()
        view_box.setDefaultPadding(0.0)
        view_box.setLimits(minXRange=0.01, minYRange=0.01)
        self._path_overlay_widget = overlay
        overlay.hide()

    def _sync_path_overlay(self) -> None:
        if self._path_overlay_widget is None:
            return

        widget = self._path_overlay_widget
        if (
            not (self.show_path or self.show_direct_path or self.show_planner_tree)
            or self.world is None
            or not self.path_preview
        ):
            if widget.isVisible():
                widget.clear()
                widget.hide()
            self._overlay_last_rect = None
            self._overlay_last_signature = None
            self._overlay_sync_pending = False
            return

        now = time.monotonic()
        if (
            (now - self._overlay_last_sync_ts) < self._overlay_sync_min_interval_sec
            and self.active_drag is not None
        ):
            self._overlay_sync_pending = True
            return

        scale, offset_x, offset_y = self.compute_field_transform()
        length = self.field_length()
        width = self.field_width()
        geom = QRectF(offset_x, offset_y, length * scale, width * scale)
        geom_tuple = (
            int(round(geom.x())),
            int(round(geom.y())),
            max(1, int(round(geom.width()))),
            max(1, int(round(geom.height()))),
        )
        if geom_tuple != self._overlay_last_rect:
            widget.setGeometry(*geom_tuple)
            self._overlay_last_rect = geom_tuple
        widget.show()

        signature_parts: List[object] = [
            int(self.show_path), int(self.show_direct_path), int(self.show_planner_tree)
        ]
        for item in self.path_preview:
            entry: List[object] = [
                str(getattr(item, "team_color", "")),
                int(item.robot_id),
                len(item.path),
                len(item.direct),
            ]
            if self.show_path and item.path:
                sample_count = min(6, len(item.path))
                for i in range(sample_count):
                    idx = int(round(i * (len(item.path) - 1) / max(1, sample_count - 1)))
                    pt = item.path[idx]
                    entry.append((round(float(pt.x), 3), round(float(pt.y), 3)))
            if self.show_path:
                for threat in item.goal_threats:
                    entry.append((
                        "T", threat.kind, round(float(threat.origin.x), 3), round(float(threat.origin.y), 3),
                        round(float(threat.weight), 2),
                        tuple((round(low, 3), round(high, 3)) for low, high in threat.open_intervals),
                    ))
            if self.show_planner_tree and item.planner_tree is not None:
                # A new tree every message: identity is enough to redraw it.
                entry.append(("R", id(item.planner_tree)))
            if self.show_direct_path and item.direct:
                sample_count = min(4, len(item.direct))
                for i in range(sample_count):
                    idx = int(round(i * (len(item.direct) - 1) / max(1, sample_count - 1)))
                    pt = item.direct[idx]
                    entry.append((round(float(pt.x), 3), round(float(pt.y), 3)))
            signature_parts.append(tuple(entry))
        signature = tuple(signature_parts)

        vb = widget.getViewBox()
        half_length = length / 2.0
        half_width = width / 2.0
        vb.setRange(
            xRange=(-half_length, half_length),
            yRange=(-half_width, half_width),
            padding=0.0,
            disableAutoRange=True,
        )
        if signature == self._overlay_last_signature:
            self._overlay_sync_pending = False
            self._overlay_last_sync_ts = now
            return

        widget.clear()
        def path_color(item: PathPreviewItem) -> tuple[int, int, int]:
            team = str(getattr(item, "team_color", "")).strip().lower()
            robot_id = max(0, int(getattr(item, "robot_id", 0)))
            if team == "yellow":
                palette = ((255, 214, 77), (255, 235, 59), (255, 183, 77), (255, 245, 157))
            else:
                palette = ((84, 180, 255), (0, 188, 212), (41, 121, 255), (128, 216, 255))
            return palette[robot_id % len(palette)]

        def direct_color(item: PathPreviewItem) -> tuple[int, int, int]:
            team = str(getattr(item, "team_color", "")).strip().lower()
            return (255, 202, 40) if team == "yellow" else (60, 150, 255)

        for idx, item in enumerate(self.path_preview):
            color = path_color(item)
            team_prefix = "Y" if str(getattr(item, "team_color", "")).lower() == "yellow" else "B"
            if self.show_planner_tree and item.planner_tree is not None:
                # Drawn first, under the path; one item per tree with connect="pairs".
                for tree_color, xs, ys in item.planner_tree.segments():
                    if len(xs) >= 2:
                        widget.plot(
                            xs,
                            ys,
                            pen=pg.mkPen(color=(*tree_color, PLANNER_TREE_ALPHA), width=1),
                            connect="pairs",
                            antialias=False,
                        )
            if self.show_path:
                if len(item.path) >= 2:
                    xs = [float(pt.x) for pt in item.path]
                    ys = [float(pt.y) for pt in item.path]
                    widget.plot(
                        xs,
                        ys,
                        pen=pg.mkPen(color=color, width=2),
                        connect="all",
                        antialias=True,
                    )
                    label = pg.TextItem(
                        text=f"{team_prefix}{int(item.robot_id)}",
                        color=(230, 230, 230),
                        anchor=(0, 1),
                    )
                    label.setPos(xs[0], ys[0])
                    widget.addItem(tr(label))
                elif len(item.path) == 1:
                    pt = item.path[0]
                    px = float(pt.x)
                    py = float(pt.y)
                    widget.plot(
                        [px],
                        [py],
                        pen=None,
                        symbol="o",
                        symbolSize=8,
                        symbolPen=pg.mkPen(color=color, width=1),
                        symbolBrush=pg.mkBrush(color=color),
                    )
                    label = pg.TextItem(
                        text=f"{team_prefix}{int(item.robot_id)}",
                        color=(230, 230, 230),
                        anchor=(0, 1),
                    )
                    label.setPos(px, py)
                    widget.addItem(tr(label))

            if self.show_path:
                for threat in item.goal_threats:
                    # Cone from the shot origin to each open part of the goal mouth.
                    alpha = int(60 + 160 * max(0.0, min(threat.weight, 1.0)))
                    pen = pg.mkPen(color=(*threat.color(), alpha), width=2)
                    ox, oy = float(threat.origin.x), float(threat.origin.y)
                    if threat.pass_from is not None:
                        widget.plot(
                            [float(threat.pass_from.x), ox],
                            [float(threat.pass_from.y), oy],
                            pen=pg.mkPen(color=(*threat.color(), alpha), width=1, style=Qt.PenStyle.DashLine),
                            antialias=True,
                        )
                    for low, high in threat.open_intervals:
                        widget.plot(
                            [ox, threat.goal_x, threat.goal_x, ox],
                            [oy, low, high, oy],
                            pen=pen,
                            antialias=True,
                        )
                    if threat.aim_y is not None:
                        widget.plot(
                            [threat.goal_x],
                            [threat.aim_y],
                            pen=None,
                            symbol="x",
                            symbolSize=12,
                            symbolPen=pg.mkPen(color=threat.color(), width=2),
                        )
                    label = pg.TextItem(text=threat.label(), color=threat.color(), anchor=(0, 1))
                    label.setPos(ox, oy)
                    widget.addItem(label)

            if self.show_direct_path and len(item.direct) >= 2:
                xs = [float(pt.x) for pt in item.direct]
                ys = [float(pt.y) for pt in item.direct]
                widget.plot(
                    xs,
                    ys,
                    pen=pg.mkPen(color=direct_color(item), width=1, style=Qt.PenStyle.DashLine),
                    connect="all",
                    antialias=True,
                )
        self._overlay_last_signature = signature
        self._overlay_sync_pending = False
        self._overlay_last_sync_ts = now

    def _current_overlay_geometry_signature(self) -> tuple[object, ...]:
        return (
            round(float(self.field_length()), 5),
            round(float(self.field_width()), 5),
            round(float(self.boundary_width()), 5),
            str(self._render_profile),
        )

    def set_render_profile(self, profile: str) -> None:
        normalized = str(profile).strip().lower()
        if normalized in _PROFILE_RENDER_CHOICES:
            self._render_profile = normalized
        else:
            self._render_profile = _PROFILE_AUTO
        self._overlay_geometry_signature = None
        self._sync_path_overlay()
        self.update()

    def set_world(self, world_state: Optional[WorldState]) -> None:
        self.world = world_state
        # A gesture/teleport preview must not outlive its real robot detection.
        for name in ("active_drag", "drag_preview", "_pending_drag_preview"):
            preview = getattr(self, name)
            if preview is None:
                continue
            if world_state is None:
                setattr(self, name, None)
            elif not preview.is_ball:
                friendly_yellow = world_state.friendly_color == TeamColor.kYellow
                robots = (world_state.friendly if preview.is_yellow == friendly_yellow
                          else world_state.opponent)
                if not any(int(robot.id) == int(preview.robot_id) for robot in robots):
                    setattr(self, name, None)
        if self._path_overlay_widget is not None:
            geometry_signature = self._current_overlay_geometry_signature()
            if geometry_signature != self._overlay_geometry_signature:
                self._overlay_geometry_signature = geometry_signature
                self._overlay_last_rect = None
                self._sync_path_overlay()
            elif self._overlay_sync_pending:
                self._sync_path_overlay()
        self.update()

    def set_show_path(self, enabled: bool) -> None:
        self.show_path = enabled
        self._sync_path_overlay()
        self.update()

    def set_show_direct_path(self, enabled: bool) -> None:
        self.show_direct_path = enabled
        self._sync_path_overlay()
        self.update()

    def set_show_planner_tree(self, enabled: bool) -> None:
        self.show_planner_tree = enabled
        self._sync_path_overlay()
        self.update()

    def set_quadrant_grid(
        self,
        enabled: bool,
        rows: int,
        cols: int,
        local_rows: int = 6,
        local_cols: int = 6,
    ) -> None:
        self.show_quadrant_grid = bool(enabled)
        self.quadrant_grid_rows = max(1, int(rows))
        self.quadrant_grid_cols = max(1, int(cols))
        self.quadrant_local_rows = max(1, int(local_rows))
        self.quadrant_local_cols = max(1, int(local_cols))
        self.update()

    def set_show_blocked_goal_area(self, enabled: bool) -> None:
        self.show_blocked_goal_area = enabled
        self.update()

    def set_blocked_goal_area_margin(self, margin: float) -> None:
        self.blocked_goal_area_margin = max(0.0, float(margin))
        self.update()

    def set_path_preview(self, paths: List[PathPreviewItem]) -> None:
        self.path_preview = paths
        self._sync_path_overlay()
        self.update()

    def set_side_labels(self, left: str, right: str) -> None:
        self.left_side_label = left
        self.right_side_label = right
        self.update()

    def reset_view_transform(self) -> None:
        self._view_zoom = 1.0
        self._view_center_world = QPointF(0.0, 0.0)
        self._sync_path_overlay()
        self.update()

    def _set_pending_drag_preview(self, preview: DragPreview) -> None:
        self._pending_drag_preview = preview
        self._pending_drag_started_at = time.monotonic()

    @staticmethod
    def _angle_distance(a: float, b: float) -> float:
        delta = (a - b + math.pi) % (2.0 * math.pi) - math.pi
        return abs(delta)

    def _pending_drag_matches_world(self, preview: DragPreview) -> bool:
        if self.world is None:
            return False

        if preview.is_ball:
            if not self.world.ball.visible:
                return False
            dx = float(self.world.ball.pose.x) - float(preview.world_pos.x())
            dy = float(self.world.ball.pose.y) - float(preview.world_pos.y())
            return math.hypot(dx, dy) <= 0.03

        friendly_is_yellow = (self.world.friendly_color == TeamColor.kYellow)
        team = self.world.friendly if (preview.is_yellow == friendly_is_yellow) else self.world.opponent
        for robot in team:
            if int(robot.id) != int(preview.robot_id):
                continue
            dx = float(robot.pose.x) - float(preview.world_pos.x())
            dy = float(robot.pose.y) - float(preview.world_pos.y())
            if math.hypot(dx, dy) > 0.06:
                return False
            return self._angle_distance(float(robot.pose.theta), float(preview.dir)) <= 0.5
        return False

    def _active_pending_drag_preview(self) -> Optional[DragPreview]:
        preview = self._pending_drag_preview
        if preview is None:
            return None

        if (time.monotonic() - self._pending_drag_started_at) > self._pending_drag_ttl_sec:
            self._pending_drag_preview = None
            return None

        if self._pending_drag_matches_world(preview):
            self._pending_drag_preview = None
            return None

        return preview

    def set_pending_ball_teleport(self, point: QPointF) -> None:
        preview = DragPreview(
            is_ball=True,
            robot_id=-1,
            is_yellow=False,
            dir=0.0,
            world_pos=QPointF(float(point.x()), float(point.y())),
        )
        self._set_pending_drag_preview(preview)
        self.update()

    def _is_v3s_profile(self) -> bool:
        if self._render_profile == _PROFILE_V3S:
            return True
        if self._render_profile == _PROFILE_SSL:
            return False
        # auto: infer from field size when available
        if self.world is not None and self.world.field.length > 0.0:
            return self.world.field.length < 3.0
        return False

    def _paint_scene(self) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        self.draw_field(painter)
        self._draw_quadrant_grid(painter)
        self.draw_ball(painter)
        self._draw_ball_prediction(painter)
        target = getattr(self, 'manual_pass_target', None)
        if target is not None:
            painter.save()
            painter.setPen(QPen(QColor(100, 245, 190), 2, Qt.PenStyle.DashLine))
            end = self.world_to_screen(*target)
            if self.world is not None and self.world.ball.visible:
                painter.drawLine(self.world_to_screen(self.world.ball.pose.x,
                                                       self.world.ball.pose.y), end)
            painter.drawEllipse(end, 9., 9.)
            painter.drawText(end + QPointF(12., -8.), tr('Pass'))
            painter.restore()

        if (
            self._path_overlay_widget is None
            and (self.show_path or self.show_direct_path or self.show_planner_tree)
            and self.world is not None
            and self.path_preview
        ):
            def path_color(item: PathPreviewItem) -> QColor:
                team = str(getattr(item, "team_color", "")).strip().lower()
                if team == "yellow":
                    return QColor(255, 214, 77)
                return QColor(84, 180, 255)

            def direct_color(item: PathPreviewItem) -> QColor:
                team = str(getattr(item, "team_color", "")).strip().lower()
                return QColor(255, 202, 40) if team == "yellow" else QColor(60, 150, 255)

            painter.save()
            if self.show_planner_tree:
                for item in self.path_preview:
                    if item.planner_tree is None:
                        continue
                    for tree_color, xs, ys in item.planner_tree.segments():
                        painter.setPen(QPen(QColor(*tree_color, PLANNER_TREE_ALPHA), 1))
                        painter.drawLines([
                            QLineF(self.world_to_screen(xs[i], ys[i]), self.world_to_screen(xs[i + 1], ys[i + 1]))
                            for i in range(0, len(xs) - 1, 2)
                        ])
            for idx, item in enumerate(self.path_preview):
                if self.show_path and len(item.path) >= 2:
                    painter.setPen(
                        QPen(path_color(item), 2, Qt.PenStyle.SolidLine)
                    )
                    prev = self.world_to_screen(item.path[0].x, item.path[0].y)
                    for pt in item.path[1:]:
                        nxt = self.world_to_screen(pt.x, pt.y)
                        painter.drawLine(prev, nxt)
                        prev = nxt

                if self.show_path:
                    for threat in item.goal_threats:
                        # Cone from the shot origin to each open part of the goal mouth.
                        weight = max(0.0, min(threat.weight, 1.0))
                        line_color = QColor(*threat.color(), int(60 + 160 * weight))
                        fill_color = QColor(*threat.color(), int(15 + 60 * weight))
                        origin = self.world_to_screen(threat.origin.x, threat.origin.y)
                        if threat.pass_from is not None:
                            painter.setPen(QPen(line_color, 1, Qt.PenStyle.DashLine))
                            painter.drawLine(self.world_to_screen(threat.pass_from.x, threat.pass_from.y), origin)
                        painter.setPen(QPen(line_color, 2))
                        painter.setBrush(fill_color)
                        for low, high in threat.open_intervals:
                            painter.drawPolygon(QPolygonF([
                                origin,
                                self.world_to_screen(threat.goal_x, low),
                                self.world_to_screen(threat.goal_x, high),
                            ]))
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        if threat.aim_y is not None:
                            aim = self.world_to_screen(threat.goal_x, threat.aim_y)
                            r = 5.0
                            painter.setPen(QPen(QColor(*threat.color()), 2))
                            painter.drawLine(aim + QPointF(-r, -r), aim + QPointF(r, r))
                            painter.drawLine(aim + QPointF(-r, r), aim + QPointF(r, -r))
                        painter.setPen(QPen(QColor(*threat.color()), 1))
                        painter.drawText(origin + QPointF(8.0, -8.0), threat.label())

                if self.show_direct_path and len(item.direct) >= 2:
                    painter.setPen(QPen(direct_color(item), 1, Qt.PenStyle.DashLine))
                    prev = self.world_to_screen(item.direct[0].x, item.direct[0].y)
                    for pt in item.direct[1:]:
                        nxt = self.world_to_screen(pt.x, pt.y)
                        painter.drawLine(prev, nxt)
                        prev = nxt
            painter.restore()

        self.draw_robots(painter)
        self._draw_drag_effect(painter)

        preview = self.drag_preview if self.drag_preview is not None else self._active_pending_drag_preview()
        if preview is not None:
            scale, offx, offy = self.compute_field_transform()
            _ = (offx, offy)
            center = self.world_to_screen(preview.world_pos.x(), preview.world_pos.y())
            if preview.is_ball:
                r = self.ball_radius() * scale
                draw_dragged_ball(painter, center, r)
            else:
                r = self.robot_radius() * scale
                friendly = False
                if self.world is not None:
                    friendly_is_yellow = (self.world.friendly_color == TeamColor.kYellow)
                    friendly = (preview.is_yellow == friendly_is_yellow)
                if self._is_v3s_profile():
                    self.draw_dragged_v3s_robot(
                        painter,
                        center,
                        r,
                        preview.dir,
                        friendly,
                        int(preview.robot_id),
                    )
                else:
                    dummy = RobotState(id=int(preview.robot_id), pose=Pose2D(theta=preview.dir))
                    diameter = max(1, int(r * 2.0))
                    icon = self.robot_icon(dummy, friendly, diameter) if self.world is not None else QPixmap()
                    color = HomeColor() if friendly else AwayColor()
                    draw_dragged_robot(painter, icon, color, r, preview.dir, center)
        self._draw_seen_ball(painter)
        painter.end()

    def _current_drag_anchor_world(self) -> Optional[QPointF]:
        if self.active_drag is None or self.world is None:
            return self._drag_effect_anchor_world

        if self.active_drag.is_ball:
            if self.world.ball.visible:
                return QPointF(float(self.world.ball.pose.x), float(self.world.ball.pose.y))
            return self._drag_effect_anchor_world

        target_is_yellow = bool(self.active_drag.is_yellow)
        friendly_is_yellow = (self.world.friendly_color == TeamColor.kYellow)
        team = self.world.friendly if (target_is_yellow == friendly_is_yellow) else self.world.opponent
        for robot in team:
            if int(robot.id) != int(self.active_drag.robot_id):
                continue
            return QPointF(float(robot.pose.x), float(robot.pose.y))
        return self._drag_effect_anchor_world

    def _drag_effect_color(self) -> QColor:
        if self.active_drag is None:
            return QColor(120, 200, 255, 200)
        if self.active_drag.is_ball:
            color = QColor(BallColor())
            color.setAlpha(220)
            return color
        if self.world is None:
            return QColor(120, 200, 255, 220)

        friendly_is_yellow = (self.world.friendly_color == TeamColor.kYellow)
        friendly = bool(self.active_drag.is_yellow) == bool(friendly_is_yellow)
        if self._is_v3s_profile():
            base = TAG_YELLOW if (friendly_is_yellow == friendly) else TAG_BLUE
        else:
            base = HomeColor() if friendly else AwayColor()
        color = QColor(base)
        color.setAlpha(220)
        return color

    def _draw_drag_effect(self, painter: QPainter) -> None:
        if self.active_drag is None or self._drag_effect_world_pos is None:
            return

        follow_drag_active = (
            (self.active_drag.button == Qt.MouseButton.RightButton)
            and (not self.active_drag.is_ball)
        )
        if not follow_drag_active:
            return

        anchor_world = self._current_drag_anchor_world()
        if anchor_world is None:
            return

        scale, _, _ = self.compute_field_transform()
        anchor = self.world_to_screen(float(anchor_world.x()), float(anchor_world.y()))
        cursor = self.world_to_screen(
            float(self._drag_effect_world_pos.x()),
            float(self._drag_effect_world_pos.y()),
        )
        color = self._drag_effect_color()

        elapsed = max(0.0, time.monotonic() - float(self._drag_effect_started_at))
        pulse = 0.5 + 0.5 * math.sin(elapsed * 8.0)
        outer_radius = max(10.0, (self.robot_radius() * scale * 1.35) * (0.9 + 0.25 * pulse))
        inner_radius = max(4.0, outer_radius * 0.33)

        painter.save()
        line_color = QColor(color)
        line_color.setAlpha(max(90, min(220, int(120 + 80 * pulse))))
        line_pen = QPen(line_color, max(1.8, scale * 0.012), Qt.PenStyle.DashLine)
        line_pen.setDashPattern([6.0, 4.0])
        painter.setPen(line_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawLine(anchor, cursor)

        ring_color = QColor(color)
        ring_color.setAlpha(max(120, min(255, int(150 + 90 * pulse))))
        painter.setPen(QPen(ring_color, max(1.5, scale * 0.01)))
        painter.drawEllipse(cursor, outer_radius, outer_radius)

        core_color = QColor(color)
        core_color.setAlpha(220)
        painter.setPen(QPen(core_color, max(1.0, scale * 0.008)))
        painter.drawEllipse(cursor, inner_radius, inner_radius)
        painter.restore()

    def _draw_ball_prediction(self, painter: QPainter) -> None:
        """Dashed line from the ball to where the decision node predicts it stops."""
        prediction = getattr(self, 'ball_prediction', None)
        if not prediction or self.world is None or not self.world.ball.visible:
            return
        # Decision snapshots stopped arriving: do not leave a frozen marker.
        if time.monotonic() - prediction.get('received_at', 0.0) > 0.5:
            return
        ball = self.world_to_screen(self.world.ball.pose.x, self.world.ball.pose.y)
        end = self.world_to_screen(prediction['x'], prediction['y'])
        scale, _, _ = self.compute_field_transform()
        radius = self.ball_radius() * scale
        # Translucent "ghost" ball where it stops. Line/outline: ball colour when
        # the deceleration was fitted, grey while still using the default.
        fitted = prediction['source'] == 'fit'
        line_color = QColor(BallColor()) if fitted else QColor(170, 170, 170)
        line_color.setAlpha(200)
        ghost = QColor(BallColor())
        ghost.setAlpha(90)
        painter.save()
        painter.setPen(QPen(line_color, 2, Qt.PenStyle.DashLine))
        painter.drawLine(ball, end)
        painter.setPen(QPen(line_color, 1))
        painter.setBrush(ghost)
        painter.drawEllipse(end, radius, radius)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawText(end + QPointF(radius + 6., -radius - 4.),
                         f"{prediction['stop_time_s']:.1f}s ({prediction['source']})")
        painter.restore()

    def _draw_seen_ball(self, painter: QPainter) -> None:
        """ssl_marl addition: ghost of the ball as the policy perceives it.

        `self.seen_ball` = {"x", "y", "detected"} in world metres, or None. Drawn on top of
        the robots. Solid ring while vision detects the ball, dashed grey ring while the
        tracker only predicts it (ball missing / hidden behind a robot).
        """
        seen = getattr(self, "seen_ball", None)
        if not seen or self.world is None:
            return
        scale, _, _ = self.compute_field_transform()
        r = max(self.ball_radius() * scale, 5.0)
        at = self.world_to_screen(seen["x"], seen["y"])
        real = self.world_to_screen(self.world.ball.pose.x, self.world.ball.pose.y)
        detected = bool(seen.get("detected", True))
        color = QColor(255, 120, 230) if detected else QColor(190, 190, 190)
        painter.save()
        line = QColor(color)
        line.setAlpha(170)
        painter.setPen(QPen(line, 1.2, Qt.PenStyle.DashLine))
        painter.drawLine(real, at)
        fill = QColor(color)
        fill.setAlpha(70)
        painter.setBrush(fill)
        painter.setPen(QPen(color, 2.0, Qt.PenStyle.SolidLine if detected else Qt.PenStyle.DashLine))
        painter.drawEllipse(at, r, r)
        if not detected:
            painter.setPen(QPen(color, 1))
            painter.drawText(at + QPointF(r + 4.0, -r - 2.0), "?")
        painter.restore()

    def paintEvent(self, event) -> None:
        if self._render_backend == "opengl":
            super().paintEvent(event)
            return
        _ = event
        self._paint_scene()

    def paintGL(self) -> None:
        if self._render_backend != "opengl":
            return
        self._paint_scene()

    def resizeEvent(self, event) -> None:
        self._sync_path_overlay()
        super().resizeEvent(event)


    def draw_field(self, painter: QPainter) -> None:
        if self._is_v3s_profile():
            self._draw_field_v3s(painter)
        else:
            self._draw_field_ssl(painter)

    def _draw_blocked_goal_areas(self, painter: QPainter) -> None:
        if not self.show_blocked_goal_area:
            return

        penalty_depth = self.penalty_depth()
        penalty_width = self.penalty_width()
        if penalty_depth <= 0.0 or penalty_width <= 0.0:
            return

        half_length = self.field_length() / 2.0
        half_field_width = self.field_width() / 2.0
        blocked_depth = min(self.field_length(), penalty_depth + self.blocked_goal_area_margin)
        blocked_half_width = min(half_field_width, penalty_width / 2.0 + self.blocked_goal_area_margin)
        if blocked_depth <= 0.0 or blocked_half_width <= 0.0:
            return

        scale = self.compute_field_transform()[0]
        fill = QColor(220, 78, 58, 92)
        outline = QColor(235, 130, 110, 165)
        outline_w = max(1.0, scale * 0.005)

        painter.save()
        painter.setBrush(fill)
        painter.setPen(QPen(outline, outline_w))

        def draw_world_rect(x_min: float, x_max: float) -> None:
            top_left = self.world_to_screen(x_min, blocked_half_width)
            bottom_right = self.world_to_screen(x_max, -blocked_half_width)
            painter.drawRect(QRectF(top_left, bottom_right).normalized())

        draw_world_rect(-half_length, -half_length + blocked_depth)
        draw_world_rect(half_length - blocked_depth, half_length)
        painter.restore()

    def _draw_quadrant_grid(self, painter: QPainter) -> None:
        if not self.show_quadrant_grid:
            return

        rows = max(1, int(self.quadrant_grid_rows))
        cols = max(1, int(self.quadrant_grid_cols))
        if rows == 1 and cols == 1:
            return

        length = self.field_length()
        width = self.field_width()
        if length <= 0.0 or width <= 0.0:
            return

        half_length = length / 2.0
        half_width = width / 2.0
        scale = self.compute_field_transform()[0]
        line_pen = QPen(QColor(255, 255, 255, 82), max(1.0, scale * 0.003))
        border_pen = QPen(QColor(255, 220, 90, 122), max(1.2, scale * 0.004))

        painter.save()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(line_pen)

        for col in range(1, cols):
            x = -half_length + (length * float(col) / float(cols))
            painter.drawLine(
                self.world_to_screen(x, half_width),
                self.world_to_screen(x, -half_width),
            )

        for row in range(1, rows):
            y = -half_width + (width * float(row) / float(rows))
            painter.drawLine(
                self.world_to_screen(-half_length, y),
                self.world_to_screen(half_length, y),
            )

        painter.setPen(border_pen)
        painter.drawRect(
            QRectF(
                self.world_to_screen(-half_length, half_width),
                self.world_to_screen(half_length, -half_width),
            ).normalized()
        )

        if self.world is not None:
            cell_w = length / float(cols)
            cell_h = width / float(rows)
            local_w = min(length, cell_w * float(max(1, self.quadrant_local_cols)))
            local_h = min(width, cell_h * float(max(1, self.quadrant_local_rows)))
            local_fill = QColor(80, 180, 255, 28)
            local_outline = QPen(QColor(80, 180, 255, 135), max(1.2, scale * 0.004))
            center_fill = QColor(255, 220, 90, 46)
            center_outline = QPen(QColor(255, 220, 90, 150), max(1.0, scale * 0.003))
            local_line_pen = QPen(QColor(80, 180, 255, 95), max(0.8, scale * 0.0024))

            for robot in self.world.friendly:
                x_min = float(robot.pose.x) - local_w * 0.5
                x_max = float(robot.pose.x) + local_w * 0.5
                y_min = float(robot.pose.y) - local_h * 0.5
                y_max = float(robot.pose.y) + local_h * 0.5

                if local_w < length:
                    if x_min < -half_length:
                        x_max += -half_length - x_min
                        x_min = -half_length
                    if x_max > half_length:
                        x_min -= x_max - half_length
                        x_max = half_length
                else:
                    x_min = -half_length
                    x_max = half_length

                if local_h < width:
                    if y_min < -half_width:
                        y_max += -half_width - y_min
                        y_min = -half_width
                    if y_max > half_width:
                        y_min -= y_max - half_width
                        y_max = half_width
                else:
                    y_min = -half_width
                    y_max = half_width

                local_rect = QRectF(
                    self.world_to_screen(x_min, y_max),
                    self.world_to_screen(x_max, y_min),
                ).normalized()
                painter.fillRect(local_rect, local_fill)
                painter.setPen(local_outline)
                painter.drawRect(local_rect)

                local_rows = max(1, int(self.quadrant_local_rows))
                local_cols = max(1, int(self.quadrant_local_cols))
                painter.setPen(local_line_pen)
                for local_col in range(1, local_cols):
                    x = x_min + ((x_max - x_min) * float(local_col) / float(local_cols))
                    painter.drawLine(
                        self.world_to_screen(x, y_max),
                        self.world_to_screen(x, y_min),
                    )
                for local_row in range(1, local_rows):
                    y = y_min + ((y_max - y_min) * float(local_row) / float(local_rows))
                    painter.drawLine(
                        self.world_to_screen(x_min, y),
                        self.world_to_screen(x_max, y),
                    )

                center_w = min(local_w, cell_w * 2.0)
                center_h = min(local_h, cell_h * 2.0)
                center_x_min = max(x_min, min(x_max - center_w, float(robot.pose.x) - center_w * 0.5))
                center_y_min = max(y_min, min(y_max - center_h, float(robot.pose.y) - center_h * 0.5))
                center_rect = QRectF(
                    self.world_to_screen(center_x_min, center_y_min + center_h),
                    self.world_to_screen(center_x_min + center_w, center_y_min),
                ).normalized()
                painter.fillRect(center_rect, center_fill)
                painter.setPen(center_outline)
                painter.drawRect(center_rect)
        painter.restore()

    def _draw_field_ssl(self, painter: QPainter) -> None:
        painter.fillRect(self.rect(), BackgroundColor())
        scale, offset_x, offset_y = self.compute_field_transform()
        length = self.field_length()
        width = self.field_width()
        boundary = self.boundary_width()

        background_rect = QRectF(
            offset_x - boundary * scale,
            offset_y - boundary * scale,
            (length + 2 * boundary) * scale,
            (width + 2 * boundary) * scale,
        )
        painter.fillRect(background_rect, FieldColor())

        field_rect = QRectF(offset_x, offset_y, length * scale, width * scale)
        painter.fillRect(field_rect, FieldColor())
        self._draw_blocked_goal_areas(painter)

        painter.setPen(QPen(FieldLineColor(), max(2.0, scale * 0.01)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(field_rect)

        mid_x = field_rect.left() + field_rect.width() / 2.0
        painter.drawLine(QPointF(mid_x, field_rect.top()), QPointF(mid_x, field_rect.bottom()))

        circle_r = self.center_circle_radius() * scale
        painter.drawEllipse(QPointF(mid_x, field_rect.center().y()), circle_r, circle_r)

        goal_width = self.goal_width()
        goal_depth = self.goal_depth()

        blue_goal_on_right = bool(
            self.world.blue_defends_positive_x if self.world is not None else False
        )

        def goal_color(left: bool) -> QColor:
            blue_on_left = not blue_goal_on_right
            return TAG_BLUE if blue_on_left == left else TAG_YELLOW

        def draw_goal(left: bool) -> None:
            base_x = field_rect.left() if left else field_rect.right()
            goal_y = field_rect.center().y()
            goal_rect = QRectF(
                base_x + (-goal_depth * scale if left else 0.0),
                goal_y - (goal_width / 2.0) * scale,
                goal_depth * scale,
                goal_width * scale,
            )
            painter.setPen(QPen(goal_color(left), max(2.0, scale * 0.01)))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(goal_rect)

        draw_goal(True)
        draw_goal(False)

        painter.save()
        side_font = QFont(painter.font())
        side_font.setBold(True)
        side_font.setPointSizeF(max(8.0, min(14.0, field_rect.height() * 0.035)))
        painter.setFont(side_font)
        painter.setPen(QColor(238, 238, 238))

        margin = max(6.0, field_rect.width() * 0.015)
        label_h = side_font.pointSizeF() + 8.0
        left_rect = QRectF(
            field_rect.left() + margin,
            field_rect.top() + margin,
            field_rect.width() * 0.42,
            label_h,
        )
        right_rect = QRectF(
            field_rect.right() - margin - (field_rect.width() * 0.42),
            field_rect.top() + margin,
            field_rect.width() * 0.42,
            label_h,
        )
        if self.left_side_label:
            painter.drawText(
                left_rect,
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                tr(self.left_side_label),
            )
        if self.right_side_label:
            painter.drawText(
                right_rect,
                int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                tr(self.right_side_label),
            )
        painter.restore()

        penalty_depth = self.penalty_depth()
        penalty_width = self.penalty_width()
        if penalty_depth > 0.0 and penalty_width > 0.0:
            # Keep penalty box lines in default field color.
            painter.setPen(QPen(FieldLineColor(), max(2.0, scale * 0.01)))
            penalty_h_px = penalty_width * scale
            penalty_d_px = penalty_depth * scale

            def draw_penalty(left: bool) -> None:
                rect_x = field_rect.left() if left else field_rect.right() - penalty_d_px
                rect_y = field_rect.center().y() - penalty_h_px / 2.0
                painter.drawRect(QRectF(rect_x, rect_y, penalty_d_px, penalty_h_px))

            draw_penalty(True)
            draw_penalty(False)

    def _draw_field_v3s(self, painter: QPainter) -> None:
        painter.fillRect(self.rect(), QColor(0, 0, 0))
        scale, _, _ = self.compute_field_transform()
        length = self.field_length()
        width = self.field_width()
        half_l = length / 2.0
        half_w = width / 2.0
        corner = min(kV3SCornerChamfer, min(half_l, half_w) * 0.45)

        # V3S chamfered field body
        field_pts_world = [
            QPointF(half_l - corner, half_w),
            QPointF(half_l, half_w - corner),
            QPointF(half_l, -half_w + corner),
            QPointF(half_l - corner, -half_w),
            QPointF(-half_l + corner, -half_w),
            QPointF(-half_l, -half_w + corner),
            QPointF(-half_l, half_w - corner),
            QPointF(-half_l + corner, half_w),
        ]
        field_poly = QPolygonF([self.world_to_screen(pt.x(), pt.y()) for pt in field_pts_world])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(V3S_FIELD_FILL)
        painter.drawPolygon(field_poly)
        self._draw_blocked_goal_areas(painter)

        painter.setPen(QPen(FieldLineColor(), max(2.0, scale * 0.01)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolygon(field_poly)

        # Center line and circle
        painter.drawLine(self.world_to_screen(0.0, half_w), self.world_to_screen(0.0, -half_w))
        center_r = self.center_circle_radius() * scale
        painter.drawEllipse(self.world_to_screen(0.0, 0.0), center_r, center_r)

        # Penalty boxes
        penalty_depth = self.penalty_depth()
        penalty_width = self.penalty_width()
        if penalty_depth > 0.0 and penalty_width > 0.0:
            x_penalty = half_l - penalty_depth
            y_penalty = penalty_width / 2.0
            painter.drawLine(self.world_to_screen(half_l, y_penalty), self.world_to_screen(x_penalty, y_penalty))
            painter.drawLine(self.world_to_screen(x_penalty, y_penalty), self.world_to_screen(x_penalty, -y_penalty))
            painter.drawLine(self.world_to_screen(x_penalty, -y_penalty), self.world_to_screen(half_l, -y_penalty))

            painter.drawLine(self.world_to_screen(-half_l, y_penalty), self.world_to_screen(-x_penalty, y_penalty))
            painter.drawLine(self.world_to_screen(-x_penalty, y_penalty), self.world_to_screen(-x_penalty, -y_penalty))
            painter.drawLine(self.world_to_screen(-x_penalty, -y_penalty), self.world_to_screen(-half_l, -y_penalty))

        # Goals
        goal_depth = self.goal_depth()
        goal_width = self.goal_width()
        y_goal = goal_width / 2.0
        x_goal = half_l + goal_depth

        blue_goal_on_right = bool(
            self.world.blue_defends_positive_x if self.world is not None else False
        )
        right_goal_color = TAG_BLUE if blue_goal_on_right else TAG_YELLOW
        left_goal_color = TAG_YELLOW if blue_goal_on_right else TAG_BLUE

        painter.setPen(QPen(right_goal_color, max(2.0, scale * 0.01)))
        painter.drawLine(self.world_to_screen(half_l, y_goal), self.world_to_screen(x_goal, y_goal))
        painter.drawLine(self.world_to_screen(x_goal, y_goal), self.world_to_screen(x_goal, -y_goal))
        painter.drawLine(self.world_to_screen(x_goal, -y_goal), self.world_to_screen(half_l, -y_goal))

        painter.setPen(QPen(left_goal_color, max(2.0, scale * 0.01)))
        painter.drawLine(self.world_to_screen(-half_l, y_goal), self.world_to_screen(-x_goal, y_goal))
        painter.drawLine(self.world_to_screen(-x_goal, y_goal), self.world_to_screen(-x_goal, -y_goal))
        painter.drawLine(self.world_to_screen(-x_goal, -y_goal), self.world_to_screen(-half_l, -y_goal))

    def _presentation_team(self, friendly):
        presentation = getattr(self, "vision_presentation", None)
        if presentation is None:
            return self.world.friendly if friendly else self.world.opponent
        color = self.world.friendly_color
        if not friendly:
            color = TeamColor.kBlue if color == TeamColor.kYellow else TeamColor.kYellow
        return presentation.robots(color, field_only=True)

    def _begin_presented_robot(self, painter, robot):
        painter.save()
        presentation = getattr(self, "vision_presentation", None)
        if presentation is not None:
            painter.setOpacity(presentation.opacity(robot))

    def _end_presented_robot(self, painter, robot, center, radius):
        painter.restore()
        if not getattr(robot, "detected", True):
            painter.save()
            painter.setPen(QColor(200, 200, 200))
            painter.drawText(QPointF(center.x() + radius, center.y() - radius), tr(robot.status))
            painter.restore()

    def draw_robots(self, painter: QPainter) -> None:
        if self._is_v3s_profile():
            self._draw_robots_v3s(painter)
        else:
            self._draw_robots_ssl(painter)

    def _draw_robot_id_label(
        self,
        painter: QPainter,
        center: QPointF,
        radius_px: float,
        robot_id: int,
        outline_width: float = 1.0,
    ) -> None:
        painter.save()
        font = QFont(painter.font())
        font.setBold(True)
        font.setPointSizeF(max(8.0, radius_px * 0.7))
        painter.setFont(font)

        text = str(int(robot_id))
        text_rect = QRectF(
            center.x() + radius_px * 0.2,
            center.y() - radius_px * 1.1,
            radius_px,
            radius_px,
        )
        align = int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)

        painter.setPen(QPen(Qt.GlobalColor.black, outline_width))
        painter.drawText(text_rect.translated(1, 1), align, tr(text))
        painter.setPen(Qt.GlobalColor.white)
        painter.drawText(text_rect, align, tr(text))
        painter.restore()

    def _draw_robots_ssl(self, painter: QPainter) -> None:
        if self.world is None:
            return

        scale, _, _ = self.compute_field_transform()
        radius = self.robot_radius() * scale
        pending_preview = self._active_pending_drag_preview()

        def is_dragged(robot: RobotState, friendly: bool) -> bool:
            if self.drag_preview is None or self.drag_preview.is_ball:
                if pending_preview is None or pending_preview.is_ball:
                    return False
                robot_is_yellow = (
                    self.world.friendly_color == TeamColor.kYellow
                ) if friendly else (self.world.friendly_color != TeamColor.kYellow)
                return (
                    int(pending_preview.robot_id) == int(robot.id)
                    and bool(pending_preview.is_yellow) == bool(robot_is_yellow)
                )
            robot_is_yellow = (self.world.friendly_color == TeamColor.kYellow) if friendly else (self.world.friendly_color != TeamColor.kYellow)
            return (self.drag_preview.robot_id == int(robot.id)) and (self.drag_preview.is_yellow == robot_is_yellow)

        def draw_team(robots: List[RobotState], friendly: bool) -> None:
            for robot in robots:
                if is_dragged(robot, friendly):
                    continue

                self._begin_presented_robot(painter, robot)
                center = self.world_to_screen(robot.pose.x, robot.pose.y)
                drew_sprite = False

                diameter = max(1, int(radius * 2.0))
                pix = self.robot_icon(robot, friendly, diameter)
                if not pix.isNull():
                    painter.save()
                    painter.translate(center)
                    angle_deg = (-robot.pose.theta * 180.0 / math.pi - 90.0)
                    painter.rotate(angle_deg)
                    top_left = QPointF(-pix.width() / 2.0, -pix.height() / 2.0)
                    painter.drawPixmap(top_left, pix)
                    painter.restore()
                    drew_sprite = True
                else:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(HomeColor() if friendly else AwayColor())
                    painter.drawEllipse(center, radius, radius)

                self._draw_robot_id_label(
                    painter=painter,
                    center=center,
                    radius_px=radius,
                    robot_id=int(robot.id),
                    outline_width=2.0 if drew_sprite else 1.0,
                )

                self._end_presented_robot(painter, robot, center, radius)

        draw_team(self._presentation_team(True), True)
        draw_team(self._presentation_team(False), False)

    def _v3s_id_color(self, robot_id: int) -> QColor:
        palette = [TAG_GREEN, TAG_PURPLE, TAG_RED]
        if robot_id < 0:
            return TAG_GREEN
        return palette[robot_id % len(palette)]

    def _draw_v3s_robot_marker(
        self,
        painter: QPainter,
        center: QPointF,
        theta: float,
        radius_px: float,
        scale: float,
        team_color: QColor,
        id_color: QColor,
    ) -> None:
        size = radius_px * 2.0
        tag_w = 0.03 * scale
        tag_h = 0.065 * scale
        tag_offset = (0.065 / 4.0) * scale

        painter.save()
        painter.translate(center)
        painter.rotate(-theta * 180.0 / math.pi)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(25, 25, 25))
        painter.drawRect(QRectF(-size / 2.0, -size / 2.0, size, size))

        painter.setBrush(team_color)
        painter.drawRect(QRectF(tag_offset - tag_w / 2.0, -tag_h / 2.0, tag_w, tag_h))

        painter.setBrush(id_color)
        painter.drawRect(QRectF(-tag_offset - tag_w / 2.0, -tag_h / 2.0, tag_w, tag_h))
        painter.restore()

    def _draw_robots_v3s(self, painter: QPainter) -> None:
        if self.world is None:
            return

        scale, _, _ = self.compute_field_transform()
        radius = self.robot_radius() * scale
        friendly_is_yellow = (self.world.friendly_color == TeamColor.kYellow)
        pending_preview = self._active_pending_drag_preview()

        def is_dragged(robot: RobotState, friendly: bool) -> bool:
            if self.drag_preview is None or self.drag_preview.is_ball:
                if pending_preview is None or pending_preview.is_ball:
                    return False
                robot_is_yellow = friendly_is_yellow if friendly else (not friendly_is_yellow)
                return (
                    int(pending_preview.robot_id) == int(robot.id)
                    and bool(pending_preview.is_yellow) == bool(robot_is_yellow)
                )
            robot_is_yellow = friendly_is_yellow if friendly else (not friendly_is_yellow)
            return (
                self.drag_preview.robot_id == int(robot.id)
                and self.drag_preview.is_yellow == robot_is_yellow
            )

        def draw_team(robots: List[RobotState], friendly: bool) -> None:
            for robot in robots:
                if is_dragged(robot, friendly):
                    continue
                self._begin_presented_robot(painter, robot)
                center = self.world_to_screen(robot.pose.x, robot.pose.y)
                team_color = TAG_YELLOW if (friendly_is_yellow == friendly) else TAG_BLUE
                self._draw_v3s_robot_marker(
                    painter=painter,
                    center=center,
                    theta=robot.pose.theta,
                    radius_px=radius,
                    scale=scale,
                    team_color=team_color,
                    id_color=self._v3s_id_color(int(robot.id)),
                )
                self._draw_robot_id_label(
                    painter=painter,
                    center=center,
                    radius_px=radius,
                    robot_id=int(robot.id),
                    outline_width=1.0,
                )

                self._end_presented_robot(painter, robot, center, radius)

        draw_team(self._presentation_team(True), True)
        draw_team(self._presentation_team(False), False)

    def draw_dragged_v3s_robot(
        self,
        painter: QPainter,
        center: QPointF,
        radius_px: float,
        theta: float,
        friendly: bool,
        robot_id: int,
    ) -> None:
        if self.world is None:
            team_color = TAG_BLUE if friendly else TAG_YELLOW
        else:
            friendly_is_yellow = (self.world.friendly_color == TeamColor.kYellow)
            team_color = TAG_YELLOW if (friendly_is_yellow == friendly) else TAG_BLUE
        painter.save()
        painter.setOpacity(0.75)
        self._draw_v3s_robot_marker(
            painter=painter,
            center=center,
            theta=theta,
            radius_px=radius_px,
            scale=self.compute_field_transform()[0],
            team_color=team_color,
            id_color=self._v3s_id_color(robot_id),
        )
        painter.restore()
        self._draw_robot_id_label(
            painter=painter,
            center=center,
            radius_px=radius_px,
            robot_id=int(robot_id),
            outline_width=1.0,
        )

    def draw_ball(self, painter: QPainter) -> None:
        if self.world is None or not self.world.ball.visible:
            return
        pending_preview = self._active_pending_drag_preview()
        if self.drag_preview is not None and self.drag_preview.is_ball:
            return
        if pending_preview is not None and pending_preview.is_ball:
            return

        scale, _, _ = self.compute_field_transform()
        radius = self.ball_radius() * scale
        center = self.world_to_screen(self.world.ball.pose.x, self.world.ball.pose.y)
        painter.setPen(QPen(Qt.GlobalColor.black, 1))
        painter.setBrush(BallColor())
        painter.drawEllipse(center, radius, radius)


    def world_to_screen(self, x: float, y: float) -> QPointF:
        scale, offset_x, offset_y = self.compute_field_transform()
        length = self.field_length()
        width = self.field_width()
        sx = offset_x + (x + length / 2.0) * scale
        sy = offset_y + (width / 2.0 - y) * scale
        return QPointF(sx, sy)

    def compute_field_transform(self) -> Tuple[float, float, float]:
        length = self.field_length()
        width = self.field_width()
        boundary = self.boundary_width()

        total_length = length + 2 * boundary
        total_width = width + 2 * boundary

        available_w = max(1.0, float(self.width()))
        available_h = max(1.0, float(self.height()))
        outer_padding = max(6.0, min(28.0, min(available_w, available_h) * 0.04))
        safe_w = max(1.0, available_w - 2.0 * outer_padding)
        safe_h = max(1.0, available_h - 2.0 * outer_padding)

        base_scale = min(safe_w / total_length, safe_h / total_width)
        scale = max(1e-6, base_scale * float(self._view_zoom))
        center_x = available_w / 2.0
        center_y = available_h / 2.0
        center_world_x = float(self._view_center_world.x())
        center_world_y = float(self._view_center_world.y())

        offset_x = center_x - center_world_x * scale - (length / 2.0) * scale
        offset_y = center_y + center_world_y * scale - (width / 2.0) * scale
        return scale, offset_x, offset_y

    def screen_to_world(self, point: QPointF) -> Optional[QPointF]:
        scale, offset_x, offset_y = self.compute_field_transform()
        length = self.field_length()
        width = self.field_width()
        # Keep mapping valid even outside field bounds so drag teleport can target
        # the black area (out-of-field placements).
        wx = (point.x() - offset_x) / scale - length / 2.0
        wy = width / 2.0 - (point.y() - offset_y) / scale
        return QPointF(wx, wy)


    def mousePressEvent(self, event: QMouseEvent) -> None:
        if getattr(self, 'manual_pass_pick_active', False):
            # Consume before pick_object: selecting a destination over a robot
            # or the ball must never start a teleport/target drag.
            self.active_drag = None
            event.accept()
            return
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_active = True
            self._pan_last_pos = QPointF(
                float(event.position().x()),
                float(event.position().y()),
            )
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        self.active_drag = self.pick_object(event.position())
        if self.active_drag is not None and self.world is not None:
            self._last_drag_emit_ts = 0.0
            self._last_drag_repaint_ts = 0.0
            self.active_drag.button = event.button()
            self._pending_drag_preview = None
            initial_world_pos: Optional[QPointF] = None
            is_follow_drag_mode = (
                self.active_drag.button == Qt.MouseButton.RightButton
                and not self.active_drag.is_ball
            )

            if self.active_drag.is_ball:
                initial_world_pos = QPointF(
                    float(self.world.ball.pose.x),
                    float(self.world.ball.pose.y),
                )
            else:
                target_is_yellow = self.active_drag.is_yellow
                friendly_is_yellow = (self.world.friendly_color == TeamColor.kYellow)
                team = self.world.friendly if (target_is_yellow == friendly_is_yellow) else self.world.opponent
                for r in team:
                    if int(r.id) == self.active_drag.robot_id:
                        initial_world_pos = QPointF(float(r.pose.x), float(r.pose.y))
                        self.active_drag.dir = float(r.pose.theta)
                        break

            if initial_world_pos is None:
                fallback = self.screen_to_world(event.position())
                if fallback is not None:
                    initial_world_pos = QPointF(float(fallback.x()), float(fallback.y()))

            if initial_world_pos is not None:
                self._drag_effect_anchor_world = QPointF(
                    float(initial_world_pos.x()),
                    float(initial_world_pos.y()),
                )
                self._drag_effect_world_pos = QPointF(
                    float(initial_world_pos.x()),
                    float(initial_world_pos.y()),
                )
            else:
                self._drag_effect_anchor_world = None
                self._drag_effect_world_pos = None
            self._drag_effect_started_at = time.monotonic()

            if is_follow_drag_mode:
                # For right-drag target-follow mode, keep only the real robot pose visible.
                self.drag_preview = None
                self.update()
                super().mousePressEvent(event)
                return

            preview = DragPreview()
            preview.is_ball = self.active_drag.is_ball
            preview.robot_id = self.active_drag.robot_id
            preview.is_yellow = self.active_drag.is_yellow
            preview.dir = self.active_drag.dir
            if initial_world_pos is not None:
                preview.world_pos = QPointF(
                    float(initial_world_pos.x()),
                    float(initial_world_pos.y()),
                )
            self.drag_preview = preview
            self.update()

        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if getattr(self, 'manual_pass_pick_active', False):
            point = self.screen_to_world(event.position())
            if point is not None:
                self.FieldClicked.emit(point, event.button(), event.modifiers())
            event.accept()
            return
        if self._pan_active and event.button() == Qt.MouseButton.MiddleButton:
            self._pan_active = False
            self._pan_last_pos = None
            self.unsetCursor()
            event.accept()
            return

        world_pt = self.screen_to_world(event.position())
        if self.active_drag is not None and world_pt is not None:
            drag_button = (
                self.active_drag.button
                if self.active_drag.button is not None
                else event.button()
            )
            is_follow_drag_mode = (
                drag_button == Qt.MouseButton.RightButton
                and not self.active_drag.is_ball
            )
            preview = DragPreview(
                is_ball=bool(self.active_drag.is_ball),
                robot_id=int(self.active_drag.robot_id),
                is_yellow=bool(self.active_drag.is_yellow),
                dir=float(self.active_drag.dir),
                world_pos=QPointF(float(world_pt.x()), float(world_pt.y())),
            )
            if not is_follow_drag_mode:
                self._set_pending_drag_preview(preview)
            self.DragReleased.emit(
                self.active_drag.is_ball,
                self.active_drag.robot_id,
                self.active_drag.is_yellow,
                self.active_drag.dir,
                world_pt,
                drag_button,
            )
        elif world_pt is not None:
            self.FieldClicked.emit(world_pt, event.button(), event.modifiers())

        self.active_drag = None
        self.drag_preview = None
        self._drag_effect_world_pos = None
        self._drag_effect_anchor_world = None
        self._drag_effect_started_at = 0.0
        self._last_drag_emit_ts = 0.0
        self._last_drag_repaint_ts = 0.0
        self.update()
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pan_active:
            current = QPointF(float(event.position().x()), float(event.position().y()))
            previous = self._pan_last_pos
            self._pan_last_pos = current
            if previous is not None:
                dx = float(current.x() - previous.x())
                dy = float(current.y() - previous.y())
                if abs(dx) > 0.0 or abs(dy) > 0.0:
                    scale, _, _ = self.compute_field_transform()
                    if scale > 1e-6:
                        self._view_center_world.setX(
                            float(self._view_center_world.x()) - (dx / scale)
                        )
                        self._view_center_world.setY(
                            float(self._view_center_world.y()) + (dy / scale)
                        )
                        self._sync_path_overlay()
                        self.update()
            event.accept()
            return

        if self.active_drag is None:
            super().mouseMoveEvent(event)
            return

        world_pt = self.screen_to_world(event.position())
        if world_pt is not None:
            now = time.monotonic()
            drag_button = (
                self.active_drag.button
                if self.active_drag.button is not None
                else event.button()
            )
            show_drag_preview = not (
                drag_button == Qt.MouseButton.RightButton
                and not self.active_drag.is_ball
            )
            if show_drag_preview:
                if self.drag_preview is None:
                    self.drag_preview = DragPreview(
                        is_ball=self.active_drag.is_ball,
                        robot_id=self.active_drag.robot_id,
                        is_yellow=self.active_drag.is_yellow,
                        dir=self.active_drag.dir,
                    )
                self.drag_preview.world_pos = world_pt
            elif self.drag_preview is not None:
                self.drag_preview = None
            self._drag_effect_world_pos = QPointF(
                float(world_pt.x()),
                float(world_pt.y()),
            )
            if (now - self._last_drag_emit_ts) >= self._drag_emit_min_interval_sec:
                self._last_drag_emit_ts = now
                self.DragMoved.emit(
                    self.active_drag.is_ball,
                    self.active_drag.robot_id,
                    self.active_drag.is_yellow,
                    self.active_drag.dir,
                    world_pt,
                    drag_button,
                )

            if (
                (now - self._last_drag_repaint_ts) >= self._drag_repaint_min_interval_sec
                or self._last_drag_repaint_ts <= 0.0
            ):
                self._last_drag_repaint_ts = now
                self.update()

        super().mouseMoveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            super().wheelEvent(event)
            return

        delta_y = int(event.angleDelta().y())
        if delta_y == 0:
            event.accept()
            return

        steps = float(delta_y) / 120.0
        zoom_multiplier = math.pow(1.15, steps)
        current_zoom = float(self._view_zoom)
        target_zoom = max(
            self._view_zoom_min,
            min(self._view_zoom_max, current_zoom * zoom_multiplier),
        )
        if abs(target_zoom - current_zoom) <= 1e-9:
            event.accept()
            return

        anchor_screen = QPointF(
            float(event.position().x()),
            float(event.position().y()),
        )
        anchor_world_before = self.screen_to_world(anchor_screen)
        self._view_zoom = target_zoom

        if anchor_world_before is not None:
            anchor_world_after = self.screen_to_world(anchor_screen)
            if anchor_world_after is not None:
                self._view_center_world.setX(
                    float(self._view_center_world.x())
                    + float(anchor_world_before.x() - anchor_world_after.x())
                )
                self._view_center_world.setY(
                    float(self._view_center_world.y())
                    + float(anchor_world_before.y() - anchor_world_after.y())
                )

        self._sync_path_overlay()
        self.update()
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_R and event.modifiers() in (
            Qt.KeyboardModifier.NoModifier,
            Qt.KeyboardModifier.ShiftModifier,
        ):
            self.reset_view_transform()
            event.accept()
            return
        super().keyPressEvent(event)


    def pick_object(self, point: QPointF) -> Optional[ActiveDrag]:
        if self.world is None:
            return None

        scale, _, _ = self.compute_field_transform()
        best_dist2 = float("inf")
        best: Optional[ActiveDrag] = None

        if self.world.ball.visible:
            center = self.world_to_screen(self.world.ball.pose.x, self.world.ball.pose.y)
            r = self.ball_radius() * scale * 1.6
            dx = center.x() - point.x()
            dy = center.y() - point.y()
            d2 = dx * dx + dy * dy
            if d2 <= r * r and d2 < best_dist2:
                best = ActiveDrag(is_ball=True, robot_id=-1, is_yellow=False, dir=0.0)
                best_dist2 = d2

        def consider_team(robots: List[RobotState], is_yellow_team: bool) -> None:
            nonlocal best, best_dist2
            for robot in robots:
                presentation = getattr(self, "vision_presentation", None)
                color = TeamColor.kYellow if is_yellow_team else TeamColor.kBlue
                if presentation is not None and not presentation.is_current(color, robot.id):
                    continue
                center = self.world_to_screen(robot.pose.x, robot.pose.y)
                r = self.robot_radius() * scale * 1.4
                dx = center.x() - point.x()
                dy = center.y() - point.y()
                d2 = dx * dx + dy * dy
                if d2 <= r * r and d2 < best_dist2:
                    best = ActiveDrag(
                        is_ball=False,
                        robot_id=int(robot.id),
                        is_yellow=is_yellow_team,
                        dir=robot.pose.theta,
                    )
                    best_dist2 = d2

        friendly_is_yellow = (self.world.friendly_color == TeamColor.kYellow)
        consider_team(self.world.friendly, friendly_is_yellow)
        consider_team(self.world.opponent, not friendly_is_yellow)

        return best


    def field_length(self) -> float:
        if self.world is not None and self.world.field.length > 0:
            return self.world.field.length
        return kV3SFieldLength if self._is_v3s_profile() else kDefaultFieldLength

    def field_width(self) -> float:
        if self.world is not None and self.world.field.width > 0:
            return self.world.field.width
        return kV3SFieldWidth if self._is_v3s_profile() else kDefaultFieldWidth

    def boundary_width(self) -> float:
        if self.world is not None and self.world.field.boundary_width > 0:
            return self.world.field.boundary_width
        return kV3SBoundary if self._is_v3s_profile() else kDefaultBoundary

    def goal_width(self) -> float:
        if self.world is not None and self.world.field.goal_width > 0:
            return self.world.field.goal_width
        return kV3SGoalWidth if self._is_v3s_profile() else kDefaultGoalWidth

    def goal_depth(self) -> float:
        if self.world is not None and self.world.field.goal_depth > 0:
            return self.world.field.goal_depth
        return kV3SGoalDepth if self._is_v3s_profile() else kDefaultGoalDepth

    def penalty_depth(self) -> float:
        if self.world is not None and self.world.field.penalty_area_depth > 0:
            return self.world.field.penalty_area_depth
        return kV3SPenaltyDepth if self._is_v3s_profile() else kDefaultPenaltyDepth

    def penalty_width(self) -> float:
        if self.world is not None and self.world.field.penalty_area_width > 0:
            return self.world.field.penalty_area_width
        return kV3SPenaltyWidth if self._is_v3s_profile() else kDefaultPenaltyWidth

    def center_circle_radius(self) -> float:
        return kV3SCenterCircle if self._is_v3s_profile() else kDefaultCenterCircle

    def robot_radius(self) -> float:
        return kV3SRobotRadius if self._is_v3s_profile() else kDefaultRobotRadius

    def ball_radius(self) -> float:
        return kDefaultBallRadius


    def robot_icon(self, robot: RobotState, friendly: bool, diameter_px: Optional[int] = None) -> QPixmap:
        if self._is_v3s_profile():
            return QPixmap()
        if diameter_px is None:
            diameter_px = int(max(1.0, self.robot_radius() * 2.0 * self.compute_field_transform()[0]))
        if diameter_px <= 0:
            return QPixmap()
        friendly_is_yellow = True
        if self.world is not None:
            friendly_is_yellow = (self.world.friendly_color == TeamColor.kYellow)
        team_is_yellow = friendly_is_yellow if friendly else (not friendly_is_yellow)
        return self._face_atlas.pixmap(int(robot.id), team_is_yellow, diameter_px)
