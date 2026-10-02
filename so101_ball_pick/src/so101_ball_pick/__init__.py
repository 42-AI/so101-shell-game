"""so101_ball_pick — pick-and-place déterministe pour bras LeRobot SO-101.

Pipeline: caméra overhead -> OpenCV -> homographie -> pose robot -> IK/MoveIt
-> pick & place -> vérification visuelle.

Unités internes obligatoires: mètres, radians, secondes.
"""

__version__ = "1.0.0"

from .types import (  # noqa: F401
    BallDetection,
    CalibrationReport,
    CycleResult,
    FailureReason,
    Pose6D,
    StableDetection,
    TablePoint,
    VerificationStatus,
)
