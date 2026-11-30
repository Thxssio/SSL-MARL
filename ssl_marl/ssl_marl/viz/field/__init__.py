"""SSL field / robot rendering widget (PyQt6).

Vendored from TAURA-Framework `src/visualizer_package/visualizer_package`
(field_widget.py @ a990761, robot_faces.py, teams/*.json) so ssl_marl does not depend on
TAURA or ROS. Changes: the `i18n.tr` import was replaced by an identity function, and
`_draw_seen_ball` (ghost of the ball as the policy perceives it) was added.
"""
from .field_widget import (BallState, FieldGeom, FieldWidget, Pose2D, RobotState, TeamColor,
                           WorldState)

__all__ = ["BallState", "FieldGeom", "FieldWidget", "Pose2D", "RobotState", "TeamColor", "WorldState"]
