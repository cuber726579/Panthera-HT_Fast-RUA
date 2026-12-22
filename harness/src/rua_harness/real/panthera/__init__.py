"""HighTorque Panthera-HT 6-DoF real-robot adapter for Fast-RUA (rua_harness)."""

from .config import (
    FrictionCompConfig,
    ImpedanceWritingConfig,
    PantheraRobotConfig,
    WritingPlaneConfig,
    fit_3d_writing_plane,
    load_panthera_config,
)
from .kinematics import PantheraKinematics, extract_urdf_d405_extrinsic

__all__ = [
    "FrictionCompConfig",
    "ImpedanceWritingConfig",
    "PantheraKinematics",
    "PantheraRobotConfig",
    "WritingPlaneConfig",
    "extract_urdf_d405_extrinsic",
    "fit_3d_writing_plane",
    "load_panthera_config",
]
