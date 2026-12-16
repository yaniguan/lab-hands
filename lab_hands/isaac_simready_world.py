"""NVIDIA Isaac Sim SimReady Wet-Lab Manipulation, Microduck Handoff SIL & Replicator Generator.

Implements the three-stage Isaac Sim / OpenUSD virtual wet-lab manipulation workflow for `lab-hands`:
1. **Step 1 -- Robot Articulation Import -> OpenUSD (`#usda 1.0`)**:
   - Parses URDF kinematic, inertial, joint-limit, drive, wrist RGB-D camera, and 6-axis F/T
     wrench sensor specifications for both the **Microduck Courier Dock Robot** (carrying a
     dorsal 4-vial rack backpack) and the **Bimanual 6-DoF UR5e Wet-Lab Pipetting/Gripper
     Manipulator** into a unified OpenUSD (`#usda 1.0`) stage (`PhysicsArticulationRootAPI`,
     `PhysicsDriveAPI`, `Camera`, and 6-axis F/T joint sensor schemas).
   - Performs Isaac Sim **"Snap-to-Limits"** joint-limit verification and deterministic clamping
     (`verify_and_snap_joint_limits`), catching inverted URDF limits and out-of-range initial or
     commanded configurations prior to physics stepping.
2. **Step 2 -- SimReady Wet-Lab Bench Scene**:
   - Populates the OpenUSD stage with physically calibrated SimReady laboratory assets
     (`corning_96_wellplate`, `screw_cap_sample_vial`, `pipette_p300`, `tip_rack`,
     `centrifuge_bucket`, `obstacle_shield_screen`) carrying `UsdPhysics` mass, inertia,
     static/dynamic friction, box/cylinder collision approximations, PBR `UsdPreviewSurface`
     shaders, and Omniverse Replicator `Semantics.SemanticsAPI` class/instance labels.
3. **Step 3 -- Closed-Loop Stack-in-the-Loop (SIL) Handoff & Replicator Synthetic Data Generator**:
   - Executes closed-loop SIL simulation of **Microduck Arrival & Vial Handoff -> Slosh-Safe
     `SE(3)` Bimanual Pick-and-Place & Pipette Transfer**, enforcing continuous `>= 5.0 mm`
     3D link-capsule-to-AABB and cross-arm clearance (`collision.py`) together with Bond-number
     (`Bo >= 0.8`) cylindrical Bessel `(1, 1)` + `ZVD` input-shaped slosh bounds (`slosh_dynamics.py`).
   - Provides a pure-NumPy vectorized **Omniverse Replicator-compatible synthetic visuomotor data
     generator** that domain-randomizes SimReady labware poses, Kelvin lighting, liquid fill mass,
     and overhead/wrist camera viewpoints, rendering analytical pinhole RGB-D, semantic/instance
     segmentation masks, tight 2D bounding boxes, 3D oriented bounding boxes + 6D poses, and
     `(obs, wrench, delta_se3_action)` **HuggingFace LeRobot / DROID-compatible episodes**.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .calibration import kabsch_umeyama_se3
from .collision import (
    BenchScene3D,
    batch_min_clearance_se3,
    batch_segment_segment_distance_3d,
)
from .kinematics import PoseSE3, wrap_angle
from .kinematics_se3 import (
    GRAVITY_M_S2,
    UR5eArm,
    exp_so3,
    inverse_se3,
    log_so3,
    make_ur5e_arm,
    pose_error_world,
)
from .labware import PlateGeometry, get_plate_geometry
from .slosh_dynamics import (
    LIQUID_CATALOG,
    LabwareSloshSpec,
    NonlinearSloshEval,
    ShaperKind,
    compute_bessel_slosh_omega,
    compute_viscous_slosh_damping,
    design_input_shaper,
    shape_toppra_trajectory,
    simulate_nonlinear_bessel_slosh,
)
from .tactile import ContactWrench3D
from .tactile_observation import WrenchSensor, WrenchSensorSpec
from .toppra import parameterize_toppra
from .trajectory import (
    MIN_GRAVITY_SLOSH_BOND_NUMBER,
    LeRobotFrameTable,
    slosh_bond_number,
    trajectory_to_lerobot_tensors,
    validate_lerobot_frame_tensors,
)

ISAAC_WORLD_SCHEMA_VERSION: str = "lab-hands.isaac-simready-world/v1"
MIN_REQUIRED_CLEARANCE_MM: float = 5.0

REQUIRED_SIMREADY_SEMANTIC_CLASSES: tuple[str, ...] = (
    "corning_96_wellplate",
    "screw_cap_sample_vial",
    "pipette_p300",
    "tip_rack",
    "centrifuge_bucket",
    "obstacle_shield_screen",
)

SEMANTIC_CLASS_TO_ID: dict[str, int] = {
    "background": 0,
    "wetlab_benchtop": 1,
    "microduck_courier": 2,
    "bimanual_manipulator": 3,
    "corning_96_wellplate": 4,
    "screw_cap_sample_vial": 5,
    "pipette_p300": 6,
    "tip_rack": 7,
    "centrifuge_bucket": 8,
    "obstacle_shield_screen": 9,
    "vial_handoff_rack": 10,
}

SEMANTIC_ID_TO_CLASS: dict[int, str] = {v: k for k, v in SEMANTIC_CLASS_TO_ID.items()}

ShapeKind = Literal["box", "cylinder"]


def _rpy_to_rot(rpy: Sequence[float]) -> np.ndarray:
    """Convert `(roll, pitch, yaw)` intrinsic ZYX Euler angles (rad) to a `3x3` `SO(3)` matrix."""
    return PoseSE3(
        xyz=(0.0, 0.0, 0.0), rpy=(float(rpy[0]), float(rpy[1]), float(rpy[2]))
    ).rotation_matrix()


def _rot_to_quat_wxyz(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a `3x3` `SO(3)` rotation matrix into a unit quaternion `(qw, qx, qy, qz)`."""
    R = np.asarray(rot, dtype=np.float64)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    norm_q = float(np.linalg.norm(q))
    if norm_q > 1e-12:
        q /= norm_q
    if q[0] < 0.0:
        q = -q
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _usd_ident(raw: str) -> str:
    """Sanitize a string into a valid OpenUSD identifier (`[A-Za-z_][A-Za-z0-9_]*`)."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(raw).strip())
    if not cleaned:
        return "Prim"
    if cleaned[0].isdigit():
        cleaned = f"P_{cleaned}"
    return cleaned


def _parse_floats(
    attr: str | None, expected: int, default: Sequence[float]
) -> tuple[float, ...]:
    if attr is None or not attr.strip():
        return tuple(float(v) for v in default)
    parts = [float(tok) for tok in attr.strip().split()]
    if len(parts) != expected:
        raise ValueError(
            f"Expected {expected} floats in URDF attribute {attr!r}, got {len(parts)}"
        )
    return tuple(parts)


# ===========================================================================
# Step 1: Robot Articulation URDF Import & Snap-to-Limits -> OpenUSD (#usda 1.0)
# ===========================================================================


@dataclass(frozen=True)
class URDFColliderSpec:
    """Collision geometry attached to a robot link."""

    shape_kind: ShapeKind
    size_xyz_m: tuple[float, float, float] = (0.04, 0.04, 0.04)
    radius_m: float = 0.02
    height_m: float = 0.06
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    origin_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class URDFLinkSpec:
    """Inertial and collision specification of an articulated robot link."""

    name: str
    mass_kg: float
    center_of_mass_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    diagonal_inertia: tuple[float, float, float] = (1e-4, 1e-4, 1e-4)
    collider: URDFColliderSpec | None = None


@dataclass(frozen=True)
class URDFJointSpec:
    """Articulated URDF joint lowered to `UsdPhysics` Joint + `PhysicsDriveAPI`."""

    name: str
    joint_type: Literal["revolute", "prismatic", "fixed"]
    parent_link: str
    child_link: str
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    origin_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis_xyz: tuple[float, float, float] = (0.0, 0.0, 1.0)
    lower_limit: float = -math.pi
    upper_limit: float = math.pi
    effort_limit: float = 150.0
    velocity_limit: float = math.pi
    stiffness: float = 400.0
    damping: float = 40.0


@dataclass(frozen=True)
class WristCameraMountSpec:
    """Eye-in-hand RGB-D camera attached to a robot wrist link."""

    name: str
    parent_link: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    width: int = 80
    height: int = 60
    focal_length_mm: float = 18.0
    horizontal_aperture_mm: float = 20.955
    vertical_aperture_mm: float = 15.716
    clipping_range_m: tuple[float, float] = (0.03, 2.50)


@dataclass(frozen=True)
class WristFTSensorSpec:
    """6-axis wrist force/torque wrench sensor mounted on a fixed tool-flange joint."""

    name: str
    joint_name: str
    parent_link: str
    child_link: str
    wrench_spec: WrenchSensorSpec = field(
        default_factory=lambda: WrenchSensorSpec(
            force_noise_n=0.04,
            moment_noise_nm=0.0018,
            bias_drift_n_per_s=0.005,
            latency_steps=0,
            control_dt_s=0.02,
            samples_per_step=10,
        )
    )


@dataclass(frozen=True)
class ArticulationSpec:
    """Parsed robot articulation ready for OpenUSD (`#usda 1.0`) stage compilation."""

    robot_name: str
    prim_name: str
    semantic_class: str
    root_link: str
    links: tuple[URDFLinkSpec, ...]
    joints: tuple[URDFJointSpec, ...]
    base_pose_world: PoseSE3 = field(
        default_factory=lambda: PoseSE3(xyz=(0.0, 0.0, 0.0))
    )
    wrist_cameras: tuple[WristCameraMountSpec, ...] = ()
    ft_sensors: tuple[WristFTSensorSpec, ...] = ()
    default_joint_positions: Mapping[str, float] = field(default_factory=dict)

    @property
    def actuated_joints(self) -> tuple[URDFJointSpec, ...]:
        return tuple(
            j for j in self.joints if j.joint_type in ("revolute", "prismatic")
        )

    @property
    def total_mass_kg(self) -> float:
        return float(sum(link.mass_kg for link in self.links))


@dataclass(frozen=True)
class SnapToLimitsReport:
    """Isaac Sim URDF Importer 'Snap-to-Limits' preflight verification and clamping certificate."""

    robot_name: str
    originally_within_limits: bool
    snapped_within_limits: bool
    has_inverted_limits: bool
    inverted_limit_joints: tuple[str, ...]
    num_actuated_joints: int
    num_snapped_joints: int
    max_snap_correction: float
    per_joint_violations: dict[str, float]
    q_original: dict[str, float]
    q_snapped: dict[str, float]


def build_microduck_courier_urdf() -> str:
    """Generate canonical URDF XML for the Microduck Courier Dock Robot with 4-vial rack backpack."""
    return """<?xml version="1.0" encoding="utf-8"?>
<robot name="microduck_courier_v1">
  <link name="dock_rail_anchor">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.250"/>
      <inertia ixx="0.0008" ixy="0" ixz="0" iyy="0.0008" iyz="0" izz="0.0010"/>
    </inertial>
  </link>
  <link name="dock_sled_x">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.080"/>
      <inertia ixx="0.0002" ixy="0" ixz="0" iyy="0.0002" iyz="0" izz="0.0002"/>
    </inertial>
  </link>
  <link name="dock_sled_xy">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.080"/>
      <inertia ixx="0.0002" ixy="0" ixz="0" iyy="0.0002" iyz="0" izz="0.0002"/>
    </inertial>
  </link>
  <link name="microduck_pelvis_base">
    <inertial>
      <origin xyz="0 0 0.055" rpy="0 0 0"/>
      <mass value="1.150"/>
      <inertia ixx="0.0042" ixy="0" ixz="0" iyy="0.0046" iyz="0" izz="0.0038"/>
    </inertial>
    <collision>
      <origin xyz="0 0 0.055" rpy="0 0 0"/>
      <geometry><box size="0.135 0.115 0.075"/></geometry>
    </collision>
  </link>
  <link name="left_leg_thigh">
    <inertial>
      <origin xyz="0 0 -0.025" rpy="0 0 0"/>
      <mass value="0.195"/>
      <inertia ixx="0.0003" ixy="0" ixz="0" iyy="0.0003" iyz="0" izz="0.0001"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.025" rpy="0 0 0"/>
      <geometry><cylinder radius="0.016" length="0.050"/></geometry>
    </collision>
  </link>
  <link name="left_leg_foot">
    <inertial>
      <origin xyz="0.01 0 -0.01" rpy="0 0 0"/>
      <mass value="0.120"/>
      <inertia ixx="0.0002" ixy="0" ixz="0" iyy="0.0002" iyz="0" izz="0.0001"/>
    </inertial>
    <collision>
      <origin xyz="0.01 0 -0.01" rpy="0 0 0"/>
      <geometry><box size="0.068 0.044 0.016"/></geometry>
    </collision>
  </link>
  <link name="right_leg_thigh">
    <inertial>
      <origin xyz="0 0 -0.025" rpy="0 0 0"/>
      <mass value="0.195"/>
      <inertia ixx="0.0003" ixy="0" ixz="0" iyy="0.0003" iyz="0" izz="0.0001"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.025" rpy="0 0 0"/>
      <geometry><cylinder radius="0.016" length="0.050"/></geometry>
    </collision>
  </link>
  <link name="right_leg_foot">
    <inertial>
      <origin xyz="0.01 0 -0.01" rpy="0 0 0"/>
      <mass value="0.120"/>
      <inertia ixx="0.0002" ixy="0" ixz="0" iyy="0.0002" iyz="0" izz="0.0001"/>
    </inertial>
    <collision>
      <origin xyz="0.01 0 -0.01" rpy="0 0 0"/>
      <geometry><box size="0.068 0.044 0.016"/></geometry>
    </collision>
  </link>
  <link name="vial_rack_backpack_4slot">
    <inertial>
      <origin xyz="0 0 0.016" rpy="0 0 0"/>
      <mass value="0.240"/>
      <inertia ixx="0.0005" ixy="0" ixz="0" iyy="0.0005" iyz="0" izz="0.0006"/>
    </inertial>
    <collision>
      <origin xyz="0 0 0.014" rpy="0 0 0"/>
      <geometry><box size="0.074 0.074 0.028"/></geometry>
    </collision>
  </link>

  <joint name="dock_slide_x" type="prismatic">
    <parent link="dock_rail_anchor"/>
    <child link="dock_sled_x"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-0.35" upper="0.10" effort="80.0" velocity="0.45"/>
    <dynamics damping="35.0"/>
  </joint>
  <joint name="dock_slide_y" type="prismatic">
    <parent link="dock_sled_x"/>
    <child link="dock_sled_xy"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.10" upper="0.30" effort="80.0" velocity="0.45"/>
    <dynamics damping="35.0"/>
  </joint>
  <joint name="dock_yaw" type="revolute">
    <parent link="dock_sled_xy"/>
    <child link="microduck_pelvis_base"/>
    <origin xyz="0 0 0.015" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14159" upper="3.14159" effort="25.0" velocity="2.5"/>
    <dynamics damping="8.0"/>
  </joint>
  <joint name="left_hip_pitch" type="revolute">
    <parent link="microduck_pelvis_base"/>
    <child link="left_leg_thigh"/>
    <origin xyz="0 0.042 0.045" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.75" upper="0.75" effort="6.0" velocity="6.0"/>
    <dynamics damping="1.8"/>
  </joint>
  <joint name="left_ankle_pitch" type="revolute">
    <parent link="left_leg_thigh"/>
    <child link="left_leg_foot"/>
    <origin xyz="0 0 -0.040" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.65" upper="0.65" effort="5.0" velocity="6.0"/>
    <dynamics damping="1.5"/>
  </joint>
  <joint name="right_hip_pitch" type="revolute">
    <parent link="microduck_pelvis_base"/>
    <child link="right_leg_thigh"/>
    <origin xyz="0 -0.042 0.045" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.75" upper="0.75" effort="6.0" velocity="6.0"/>
    <dynamics damping="1.8"/>
  </joint>
  <joint name="right_ankle_pitch" type="revolute">
    <parent link="right_leg_thigh"/>
    <child link="right_leg_foot"/>
    <origin xyz="0 0 -0.040" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.65" upper="0.65" effort="5.0" velocity="6.0"/>
    <dynamics damping="1.5"/>
  </joint>
  <joint name="vial_backpack_mount_joint" type="fixed">
    <parent link="microduck_pelvis_base"/>
    <child link="vial_rack_backpack_4slot"/>
    <origin xyz="0 0 0.092" rpy="0 0 0"/>
  </joint>
</robot>
"""


def build_bimanual_wetlab_urdf() -> str:
    """Generate canonical URDF XML for the Bimanual 6-DoF UR5e Wet-Lab Gripper/Pipette Manipulator."""
    lines: list[str] = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<robot name="bimanual_ur5e_wetlab_v1">',
        '  <link name="bimanual_pedestal_root">',
        "    <inertial>",
        '      <origin xyz="0 0 0.01" rpy="0 0 0"/>',
        '      <mass value="14.0"/>',
        '      <inertia ixx="0.28" ixy="0" ixz="0" iyy="0.62" iyz="0" izz="0.75"/>',
        "    </inertial>",
        "  </link>",
    ]
    arm_specs = (
        ("left", (-0.42, -0.18, 0.02), "vial_gripper"),
        ("right", (0.42, -0.18, 0.02), "pipette_p300"),
    )
    ur5e_links = (
        ("base_link", 4.0, (0.06, 0.12)),
        ("shoulder_link", 3.7, (0.055, 0.14)),
        ("upper_arm_link", 8.393, (0.042, 0.425)),
        ("forearm_link", 2.275, (0.035, 0.392)),
        ("wrist_1_link", 1.219, (0.028, 0.095)),
        ("wrist_2_link", 1.219, (0.028, 0.095)),
        ("wrist_3_link", 0.188, (0.024, 0.082)),
    )
    ur5e_joints = (
        (
            "shoulder_pan_joint",
            (0.0, 0.0, 0.1625),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            150.0,
        ),
        (
            "shoulder_lift_joint",
            (0.0, 0.0, 0.0),
            (1.5707963, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            150.0,
        ),
        ("elbow_joint", (-0.4250, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 150.0),
        (
            "wrist_1_joint",
            (-0.3922, 0.0, 0.1333),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            28.0,
        ),
        (
            "wrist_2_joint",
            (0.0, -0.0997, 0.0),
            (1.5707963, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            28.0,
        ),
        (
            "wrist_3_joint",
            (0.0, 0.0996, 0.0),
            (-1.5707963, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            28.0,
        ),
    )

    for prefix, base_xyz, tool_kind in arm_specs:
        for lname, mass_kg, (rad, length) in ur5e_links:
            lines.extend(
                [
                    f'  <link name="{prefix}_{lname}">',
                    "    <inertial>",
                    '      <origin xyz="0 0 0" rpy="0 0 0"/>',
                    f'      <mass value="{mass_kg:.3f}"/>',
                    '      <inertia ixx="0.012" ixy="0" ixz="0" iyy="0.012" iyz="0" izz="0.006"/>',
                    "    </inertial>",
                    "    <collision>",
                    '      <origin xyz="0 0 0" rpy="0 0 0"/>',
                    f'      <geometry><cylinder radius="{rad:.4f}" length="{length:.4f}"/></geometry>',
                    "    </collision>",
                    "  </link>",
                ]
            )
        lines.extend(
            [
                f'  <link name="{prefix}_ft_sensor_link">',
                "    <inertial>",
                '      <origin xyz="0 0 0.012" rpy="0 0 0"/>',
                '      <mass value="0.095"/>',
                '      <inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/>',
                "    </inertial>",
                "  </link>",
                f'  <link name="{prefix}_wrist_rgbd_camera_link">',
                "    <inertial>",
                '      <origin xyz="0 0 0" rpy="0 0 0"/>',
                '      <mass value="0.065"/>',
                '      <inertia ixx="0.00005" ixy="0" ixz="0" iyy="0.00005" iyz="0" izz="0.00005"/>',
                "    </inertial>",
                "  </link>",
                f'  <link name="{prefix}_{tool_kind}_ee_link">',
                "    <inertial>",
                '      <origin xyz="0 0 0.045" rpy="0 0 0"/>',
                '      <mass value="0.210"/>',
                '      <inertia ixx="0.0003" ixy="0" ixz="0" iyy="0.0003" iyz="0" izz="0.0002"/>',
                "    </inertial>",
                "    <collision>",
                '      <origin xyz="0 0 0.045" rpy="0 0 0"/>',
                '      <geometry><cylinder radius="0.018" length="0.090"/></geometry>',
                "    </collision>",
                "  </link>",
            ]
        )
        bx, by, bz = base_xyz
        lines.extend(
            [
                f'  <joint name="{prefix}_pedestal_mount_joint" type="fixed">',
                '    <parent link="bimanual_pedestal_root"/>',
                f'    <child link="{prefix}_base_link"/>',
                f'    <origin xyz="{bx:.4f} {by:.4f} {bz:.4f}" rpy="0 0 0"/>',
                "  </joint>",
            ]
        )
        for idx, (jname, o_xyz, o_rpy, ax_xyz, effort) in enumerate(ur5e_joints):
            parent_l = f"{prefix}_{ur5e_links[idx][0]}"
            child_l = f"{prefix}_{ur5e_links[idx + 1][0]}"
            lines.extend(
                [
                    f'  <joint name="{prefix}_{jname}" type="revolute">',
                    f'    <parent link="{parent_l}"/>',
                    f'    <child link="{child_l}"/>',
                    (
                        f'    <origin xyz="{o_xyz[0]:.4f} {o_xyz[1]:.4f} {o_xyz[2]:.4f}" '
                        f'rpy="{o_rpy[0]:.7f} {o_rpy[1]:.7f} {o_rpy[2]:.7f}"/>'
                    ),
                    f'    <axis xyz="{ax_xyz[0]:.1f} {ax_xyz[1]:.1f} {ax_xyz[2]:.1f}"/>',
                    (
                        f'    <limit lower="{-2.0 * math.pi:.6f}" upper="{2.0 * math.pi:.6f}" '
                        f'effort="{effort:.1f}" velocity="{math.pi:.6f}"/>'
                    ),
                    '    <dynamics damping="45.0"/>',
                    "  </joint>",
                ]
            )
        lines.extend(
            [
                f'  <joint name="{prefix}_wrist_ft_sensor_joint" type="fixed">',
                f'    <parent link="{prefix}_wrist_3_link"/>',
                f'    <child link="{prefix}_ft_sensor_link"/>',
                '    <origin xyz="0 0 0.018" rpy="0 0 0"/>',
                "  </joint>",
                f'  <joint name="{prefix}_wrist_camera_mount_joint" type="fixed">',
                f'    <parent link="{prefix}_ft_sensor_link"/>',
                f'    <child link="{prefix}_wrist_rgbd_camera_link"/>',
                '    <origin xyz="0.048 0.0 0.022" rpy="0 0 0"/>',
                "  </joint>",
            ]
        )
        if tool_kind == "vial_gripper":
            lines.extend(
                [
                    f'  <joint name="{prefix}_gripper_finger_joint" type="prismatic">',
                    f'    <parent link="{prefix}_ft_sensor_link"/>',
                    f'    <child link="{prefix}_{tool_kind}_ee_link"/>',
                    '    <origin xyz="0 0 0.025" rpy="0 0 0"/>',
                    '    <axis xyz="1 0 0"/>',
                    '    <limit lower="0.0000" upper="0.0240" effort="35.0" velocity="0.15"/>',
                    '    <dynamics damping="12.0"/>',
                    "  </joint>",
                ]
            )
        else:
            lines.extend(
                [
                    f'  <joint name="{prefix}_pipette_plunger_joint" type="prismatic">',
                    f'    <parent link="{prefix}_ft_sensor_link"/>',
                    f'    <child link="{prefix}_{tool_kind}_ee_link"/>',
                    '    <origin xyz="0 0 0.025" rpy="0 0 0"/>',
                    '    <axis xyz="0 0 1"/>',
                    '    <limit lower="0.0000" upper="0.0180" effort="20.0" velocity="0.08"/>',
                    '    <dynamics damping="10.0"/>',
                    "  </joint>",
                ]
            )

    lines.append("</robot>")
    return "\n".join(lines) + "\n"


def parse_urdf_articulation(
    urdf_xml: str,
    *,
    prim_name: str | None = None,
    semantic_class: str = "bimanual_manipulator",
    base_pose_world: PoseSE3 | None = None,
    default_joint_positions: Mapping[str, float] | None = None,
) -> ArticulationSpec:
    """Parse a URDF XML string into a validated `ArticulationSpec` for OpenUSD compilation."""
    root = ET.fromstring(urdf_xml)
    if root.tag != "robot":
        raise ValueError(f"Expected <robot> root element in URDF, got <{root.tag}>")
    robot_name = str(root.attrib.get("name", "")).strip()
    if not robot_name:
        raise ValueError("URDF <robot> must define a non-empty name attribute")

    links: list[URDFLinkSpec] = []
    link_names: set[str] = set()
    for link_el in root.findall("link"):
        lname = str(link_el.attrib.get("name", "")).strip()
        if not lname or lname in link_names:
            raise ValueError(f"Invalid or duplicate URDF link name {lname!r}")
        link_names.add(lname)

        mass_kg = 0.10
        com_xyz = (0.0, 0.0, 0.0)
        diag_inertia = (1e-4, 1e-4, 1e-4)
        inertial_el = link_el.find("inertial")
        if inertial_el is not None:
            mass_el = inertial_el.find("mass")
            if mass_el is not None and "value" in mass_el.attrib:
                mass_kg = float(mass_el.attrib["value"])
            orig_el = inertial_el.find("origin")
            if orig_el is not None:
                com_xyz = _parse_floats(orig_el.attrib.get("xyz"), 3, (0.0, 0.0, 0.0))  # type: ignore[assignment]
            iner_el = inertial_el.find("inertia")
            if iner_el is not None:
                diag_inertia = (
                    max(1e-8, float(iner_el.attrib.get("ixx", "1e-4"))),
                    max(1e-8, float(iner_el.attrib.get("iyy", "1e-4"))),
                    max(1e-8, float(iner_el.attrib.get("izz", "1e-4"))),
                )
        if mass_kg <= 0.0:
            raise ValueError(
                f"URDF link {lname!r} must have strictly positive mass, got {mass_kg}"
            )

        collider: URDFColliderSpec | None = None
        coll_el = link_el.find("collision")
        if coll_el is not None:
            c_xyz = (0.0, 0.0, 0.0)
            c_rpy = (0.0, 0.0, 0.0)
            c_orig = coll_el.find("origin")
            if c_orig is not None:
                c_xyz = _parse_floats(c_orig.attrib.get("xyz"), 3, (0.0, 0.0, 0.0))  # type: ignore[assignment]
                c_rpy = _parse_floats(c_orig.attrib.get("rpy"), 3, (0.0, 0.0, 0.0))  # type: ignore[assignment]
            geom_el = coll_el.find("geometry")
            if geom_el is not None:
                box_el = geom_el.find("box")
                cyl_el = geom_el.find("cylinder")
                if box_el is not None:
                    sz = _parse_floats(box_el.attrib.get("size"), 3, (0.04, 0.04, 0.04))
                    collider = URDFColliderSpec(
                        shape_kind="box",
                        size_xyz_m=(sz[0], sz[1], sz[2]),
                        origin_xyz=c_xyz,
                        origin_rpy=c_rpy,
                    )
                elif cyl_el is not None:
                    rad = float(cyl_el.attrib.get("radius", "0.02"))
                    length = float(cyl_el.attrib.get("length", "0.06"))
                    collider = URDFColliderSpec(
                        shape_kind="cylinder",
                        radius_m=rad,
                        height_m=length,
                        origin_xyz=c_xyz,
                        origin_rpy=c_rpy,
                    )

        links.append(
            URDFLinkSpec(
                name=lname,
                mass_kg=mass_kg,
                center_of_mass_xyz=com_xyz,
                diagonal_inertia=diag_inertia,
                collider=collider,
            )
        )

    joints: list[URDFJointSpec] = []
    child_links: set[str] = set()
    wrist_cameras: list[WristCameraMountSpec] = []
    ft_sensors: list[WristFTSensorSpec] = []

    for joint_el in root.findall("joint"):
        jname = str(joint_el.attrib.get("name", "")).strip()
        raw_jtype = str(joint_el.attrib.get("type", "fixed")).strip().lower()
        if raw_jtype == "continuous":
            jtype: Literal["revolute", "prismatic", "fixed"] = "revolute"
        elif raw_jtype in ("revolute", "prismatic", "fixed"):
            jtype = raw_jtype  # type: ignore[assignment]
        else:
            raise ValueError(
                f"Unsupported URDF joint type {raw_jtype!r} on joint {jname!r}"
            )

        p_el = joint_el.find("parent")
        c_el = joint_el.find("child")
        if p_el is None or c_el is None:
            raise ValueError(f"URDF joint {jname!r} missing <parent> or <child>")
        parent_l = str(p_el.attrib.get("link", "")).strip()
        child_l = str(c_el.attrib.get("link", "")).strip()
        if parent_l not in link_names or child_l not in link_names:
            raise ValueError(
                f"URDF joint {jname!r} references unknown link ({parent_l!r} -> {child_l!r})"
            )
        if child_l in child_links:
            raise ValueError(
                f"Kinematic tree violation: link {child_l!r} has multiple parent joints"
            )
        child_links.add(child_l)

        o_xyz = (0.0, 0.0, 0.0)
        o_rpy = (0.0, 0.0, 0.0)
        orig_el = joint_el.find("origin")
        if orig_el is not None:
            o_xyz = _parse_floats(orig_el.attrib.get("xyz"), 3, (0.0, 0.0, 0.0))  # type: ignore[assignment]
            o_rpy = _parse_floats(orig_el.attrib.get("rpy"), 3, (0.0, 0.0, 0.0))  # type: ignore[assignment]

        ax_xyz = (0.0, 0.0, 1.0)
        axis_el = joint_el.find("axis")
        if axis_el is not None:
            ax_raw = np.asarray(
                _parse_floats(axis_el.attrib.get("xyz"), 3, (0.0, 0.0, 1.0)),
                dtype=np.float64,
            )
            ax_norm = float(np.linalg.norm(ax_raw))
            if ax_norm < 1e-9:
                raise ValueError(f"Zero-norm joint axis on {jname!r}")
            ax_unit = ax_raw / ax_norm
            ax_xyz = (float(ax_unit[0]), float(ax_unit[1]), float(ax_unit[2]))

        lo, hi, eff, vel = (-math.pi, math.pi, 100.0, math.pi)
        lim_el = joint_el.find("limit")
        if lim_el is not None:
            lo = float(lim_el.attrib.get("lower", str(lo)))
            hi = float(lim_el.attrib.get("upper", str(hi)))
            eff = float(lim_el.attrib.get("effort", str(eff)))
            vel = float(lim_el.attrib.get("velocity", str(vel)))

        damping = 30.0 if jtype == "revolute" else 15.0
        dyn_el = joint_el.find("dynamics")
        if dyn_el is not None and "damping" in dyn_el.attrib:
            damping = max(0.1, float(dyn_el.attrib["damping"]))
        stiffness = damping * 12.0

        joints.append(
            URDFJointSpec(
                name=jname,
                joint_type=jtype,
                parent_link=parent_l,
                child_link=child_l,
                origin_xyz=o_xyz,
                origin_rpy=o_rpy,
                axis_xyz=ax_xyz,
                lower_limit=lo,
                upper_limit=hi,
                effort_limit=eff,
                velocity_limit=vel,
                stiffness=stiffness,
                damping=damping,
            )
        )

        if "ft_sensor" in jname or "ft_sensor" in child_l:
            ft_sensors.append(
                WristFTSensorSpec(
                    name=_usd_ident(f"{jname}_6axis_ft"),
                    joint_name=jname,
                    parent_link=parent_l,
                    child_link=child_l,
                )
            )
        if "rgbd_camera" in child_l or "wrist_camera" in jname:
            wrist_cameras.append(
                WristCameraMountSpec(
                    name=_usd_ident(child_l.replace("_link", "")),
                    parent_link=parent_l,
                    origin_xyz=o_xyz,
                    origin_rpy=o_rpy,
                )
            )

    roots = sorted(link_names - child_links)
    if len(roots) != 1:
        raise ValueError(
            f"URDF {robot_name!r} must have exactly 1 root link, found {roots}"
        )

    eff_defaults: dict[str, float] = {}
    for j in joints:
        if j.joint_type in ("revolute", "prismatic"):
            mid = 0.5 * (j.lower_limit + j.upper_limit)
            default_val = 0.0 if (j.lower_limit <= 0.0 <= j.upper_limit) else mid
            eff_defaults[j.name] = float(default_val)
    if default_joint_positions is not None:
        for k, v in default_joint_positions.items():
            if k in eff_defaults:
                eff_defaults[k] = float(v)

    return ArticulationSpec(
        robot_name=robot_name,
        prim_name=_usd_ident(prim_name or robot_name),
        semantic_class=semantic_class,
        root_link=roots[0],
        links=tuple(links),
        joints=tuple(joints),
        base_pose_world=PoseSE3(xyz=(0.0, 0.0, 0.0))
        if base_pose_world is None
        else base_pose_world,
        wrist_cameras=tuple(wrist_cameras),
        ft_sensors=tuple(ft_sensors),
        default_joint_positions=eff_defaults,
    )


def verify_and_snap_joint_limits(
    articulation: ArticulationSpec,
    joint_positions: Mapping[str, float] | None = None,
    *,
    safety_margin: float = 1e-5,
    fail_on_inverted_limits: bool = True,
) -> SnapToLimitsReport:
    """Run Isaac Sim URDF Importer 'Snap-to-Limits' verification and clamping across all actuated joints."""
    if safety_margin < 0.0:
        raise ValueError(f"safety_margin must be >= 0, got {safety_margin}")

    src_map = dict(articulation.default_joint_positions)
    if joint_positions is not None:
        for k, v in joint_positions.items():
            src_map[str(k)] = float(v)

    inverted: list[str] = []
    q_orig: dict[str, float] = {}
    q_snap: dict[str, float] = {}
    violations: dict[str, float] = {}
    num_snapped = 0
    max_corr = 0.0

    for j in articulation.actuated_joints:
        lo = float(j.lower_limit)
        hi = float(j.upper_limit)
        if lo > hi:
            inverted.append(j.name)
            if fail_on_inverted_limits:
                raise ValueError(
                    f"Inverted URDF joint limits on {articulation.robot_name}.{j.name}: "
                    f"lower={lo:.6f} > upper={hi:.6f}"
                )
            lo, hi = hi, lo

        raw_val = float(src_map.get(j.name, 0.5 * (lo + hi)))
        if not math.isfinite(raw_val):
            raise ValueError(f"Non-finite joint value {raw_val!r} for {j.name}")
        q_orig[j.name] = raw_val

        span = hi - lo
        eff_margin = min(float(safety_margin), 0.25 * span) if span > 0.0 else 0.0
        lo_eff = lo + eff_margin
        hi_eff = hi - eff_margin

        violation = 0.0
        if raw_val < lo:
            violation = lo - raw_val
        elif raw_val > hi:
            violation = raw_val - hi
        violations[j.name] = float(violation)

        clamped = float(np.clip(raw_val, lo_eff, hi_eff))
        corr = abs(clamped - raw_val)
        if violation > 0.0:
            num_snapped += 1
            max_corr = max(max_corr, corr)
        q_snap[j.name] = clamped

    orig_ok = (len(inverted) == 0) and all(v <= 1e-12 for v in violations.values())
    snap_ok = (len(inverted) == 0) and all(
        (j.lower_limit - 1e-12) <= q_snap[j.name] <= (j.upper_limit + 1e-12)
        for j in articulation.actuated_joints
    )

    return SnapToLimitsReport(
        robot_name=articulation.robot_name,
        originally_within_limits=orig_ok,
        snapped_within_limits=snap_ok,
        has_inverted_limits=len(inverted) > 0,
        inverted_limit_joints=tuple(inverted),
        num_actuated_joints=len(articulation.actuated_joints),
        num_snapped_joints=num_snapped,
        max_snap_correction=float(max_corr),
        per_joint_violations=violations,
        q_original=q_orig,
        q_snapped=q_snap,
    )


def _principal_usd_axis(axis_xyz: tuple[float, float, float]) -> str:
    arr = np.abs(np.asarray(axis_xyz, dtype=np.float64))
    idx = int(np.argmax(arr))
    return ("X", "Y", "Z")[idx]


def _compile_articulation_usda_lines(
    articulation: ArticulationSpec,
    *,
    parent_usd_path: str = "/World/Robots",
    snapped_q: Mapping[str, float] | None = None,
) -> list[str]:
    """Emit OpenUSD (`#usda 1.0`) prim lines for an `ArticulationSpec`."""
    snap_report = verify_and_snap_joint_limits(articulation, snapped_q)
    q_target = snap_report.q_snapped
    robot_path = f"{parent_usd_path}/{articulation.prim_name}"
    px, py, pz = articulation.base_pose_world.xyz
    qw, qx, qy, qz = _rot_to_quat_wxyz(articulation.base_pose_world.rotation_matrix())

    lines: list[str] = [
        f'        def Xform "{articulation.prim_name}" (',
        '            prepend apiSchemas = ["PhysicsArticulationRootAPI", "PhysxArticulationAPI", "SemanticsAPI:Semantics"]',
        "        )",
        "        {",
        f'            custom string isaac:urdfRobotName = "{articulation.robot_name}"',
        "            bool physxArticulation:enabledSelfCollisions = 1",
        "            int physxArticulation:solverPositionIterationCount = 32",
        "            int physxArticulation:solverVelocityIterationCount = 8",
        '            uniform token semantic:Semantics:params:semanticType = "class"',
        f'            uniform token semantic:Semantics:params:semanticData = "{articulation.semantic_class}"',
        f"            double3 xformOp:translate = ({px:.6f}, {py:.6f}, {pz:.6f})",
        f"            quatd xformOp:orient = ({qw:.6f}, {qx:.6f}, {qy:.6f}, {qz:.6f})",
        '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
        "",
        '            def Scope "Links"',
        "            {",
    ]

    for link in articulation.links:
        lid = _usd_ident(link.name)
        cx, cy, cz = link.center_of_mass_xyz
        ixx, iyy, izz = link.diagonal_inertia
        lines.extend(
            [
                f'                def Xform "{lid}" (',
                '                    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
                "                )",
                "                {",
                f"                    float physics:mass = {link.mass_kg:.5f}",
                f"                    point3f physics:centerOfMass = ({cx:.5f}, {cy:.5f}, {cz:.5f})",
                f"                    float3 physics:diagonalInertia = ({ixx:.7f}, {iyy:.7f}, {izz:.7f})",
            ]
        )
        if link.collider is not None:
            col = link.collider
            ox, oy, oz = col.origin_xyz
            cqw, cqx, cqy, cqz = _rot_to_quat_wxyz(_rpy_to_rot(col.origin_rpy))
            if col.shape_kind == "box":
                sx, sy, sz = col.size_xyz_m
                lines.extend(
                    [
                        '                    def Cube "CollisionBox" (',
                        '                        prepend apiSchemas = ["PhysicsCollisionAPI"]',
                        "                    )",
                        "                    {",
                        "                        double size = 1.0",
                        '                        uniform token physics:approximation = "boundingCube"',
                        f"                        double3 xformOp:translate = ({ox:.5f}, {oy:.5f}, {oz:.5f})",
                        f"                        quatd xformOp:orient = ({cqw:.6f}, {cqx:.6f}, {cqy:.6f}, {cqz:.6f})",
                        f"                        double3 xformOp:scale = ({sx:.5f}, {sy:.5f}, {sz:.5f})",
                        '                        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]',
                        "                    }",
                    ]
                )
            else:
                lines.extend(
                    [
                        '                    def Cylinder "CollisionCylinder" (',
                        '                        prepend apiSchemas = ["PhysicsCollisionAPI"]',
                        "                    )",
                        "                    {",
                        '                        uniform token axis = "Z"',
                        f"                        double radius = {col.radius_m:.5f}",
                        f"                        double height = {col.height_m:.5f}",
                        '                        uniform token physics:approximation = "convexHull"',
                        f"                        double3 xformOp:translate = ({ox:.5f}, {oy:.5f}, {oz:.5f})",
                        f"                        quatd xformOp:orient = ({cqw:.6f}, {cqx:.6f}, {cqy:.6f}, {cqz:.6f})",
                        '                        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                        "                    }",
                    ]
                )
        lines.append("                }")

    lines.extend(
        [
            "            }",
            "",
            '            def Scope "Joints"',
            "            {",
        ]
    )

    ft_joint_lookup = {ft.joint_name: ft for ft in articulation.ft_sensors}
    for joint in articulation.joints:
        jid = _usd_ident(joint.name)
        p_path = f"{robot_path}/Links/{_usd_ident(joint.parent_link)}"
        c_path = f"{robot_path}/Links/{_usd_ident(joint.child_link)}"
        ox, oy, oz = joint.origin_xyz
        jqw, jqx, jqy, jqz = _rot_to_quat_wxyz(_rpy_to_rot(joint.origin_rpy))
        usd_axis = _principal_usd_axis(joint.axis_xyz)

        if joint.joint_type == "revolute":
            lo_deg = math.degrees(joint.lower_limit)
            hi_deg = math.degrees(joint.upper_limit)
            tgt_deg = math.degrees(q_target[joint.name])
            lines.extend(
                [
                    f'                def PhysicsRevoluteJoint "{jid}" (',
                    '                    prepend apiSchemas = ["PhysicsDriveAPI:angular"]',
                    "                )",
                    "                {",
                    f"                    rel physics:body0 = <{p_path}>",
                    f"                    rel physics:body1 = <{c_path}>",
                    f'                    uniform token physics:axis = "{usd_axis}"',
                    f"                    point3f physics:localPos0 = ({ox:.5f}, {oy:.5f}, {oz:.5f})",
                    f"                    quatf physics:localRot0 = ({jqw:.6f}, {jqx:.6f}, {jqy:.6f}, {jqz:.6f})",
                    "                    point3f physics:localPos1 = (0, 0, 0)",
                    "                    quatf physics:localRot1 = (1, 0, 0, 0)",
                    f"                    float physics:lowerLimit = {lo_deg:.4f}",
                    f"                    float physics:upperLimit = {hi_deg:.4f}",
                    f"                    custom double isaac:lowerLimitRad = {joint.lower_limit:.6f}",
                    f"                    custom double isaac:upperLimitRad = {joint.upper_limit:.6f}",
                    '                    uniform token drive:angular:physics:type = "force"',
                    f"                    float drive:angular:physics:stiffness = {joint.stiffness:.3f}",
                    f"                    float drive:angular:physics:damping = {joint.damping:.3f}",
                    f"                    float drive:angular:physics:maxForce = {joint.effort_limit:.3f}",
                    f"                    float drive:angular:physics:targetPosition = {tgt_deg:.4f}",
                    "                }",
                ]
            )
        elif joint.joint_type == "prismatic":
            tgt_m = q_target[joint.name]
            lines.extend(
                [
                    f'                def PhysicsPrismaticJoint "{jid}" (',
                    '                    prepend apiSchemas = ["PhysicsDriveAPI:linear"]',
                    "                )",
                    "                {",
                    f"                    rel physics:body0 = <{p_path}>",
                    f"                    rel physics:body1 = <{c_path}>",
                    f'                    uniform token physics:axis = "{usd_axis}"',
                    f"                    point3f physics:localPos0 = ({ox:.5f}, {oy:.5f}, {oz:.5f})",
                    f"                    quatf physics:localRot0 = ({jqw:.6f}, {jqx:.6f}, {jqy:.6f}, {jqz:.6f})",
                    "                    point3f physics:localPos1 = (0, 0, 0)",
                    "                    quatf physics:localRot1 = (1, 0, 0, 0)",
                    f"                    float physics:lowerLimit = {joint.lower_limit:.5f}",
                    f"                    float physics:upperLimit = {joint.upper_limit:.5f}",
                    '                    uniform token drive:linear:physics:type = "force"',
                    f"                    float drive:linear:physics:stiffness = {joint.stiffness:.3f}",
                    f"                    float drive:linear:physics:damping = {joint.damping:.3f}",
                    f"                    float drive:linear:physics:maxForce = {joint.effort_limit:.3f}",
                    f"                    float drive:linear:physics:targetPosition = {tgt_m:.5f}",
                    "                }",
                ]
            )
        else:
            ft_spec = ft_joint_lookup.get(joint.name)
            if ft_spec is not None:
                lines.extend(
                    [
                        f'                def PhysicsFixedJoint "{jid}" (',
                        '                    prepend apiSchemas = ["PhysxArticulationJointSensorAPI"]',
                        "                )",
                        "                {",
                        f"                    rel physics:body0 = <{p_path}>",
                        f"                    rel physics:body1 = <{c_path}>",
                        f"                    point3f physics:localPos0 = ({ox:.5f}, {oy:.5f}, {oz:.5f})",
                        f"                    quatf physics:localRot0 = ({jqw:.6f}, {jqx:.6f}, {jqy:.6f}, {jqz:.6f})",
                        "                    point3f physics:localPos1 = (0, 0, 0)",
                        "                    quatf physics:localRot1 = (1, 0, 0, 0)",
                        '                    custom token isaac:sensorType = "ForceTorque6Axis"',
                        f"                    custom double isaac:forceNoiseStdN = {ft_spec.wrench_spec.force_noise_n:.5f}",
                        f"                    custom double isaac:momentNoiseStdNm = {ft_spec.wrench_spec.moment_noise_nm or 0.0018:.6f}",
                        "                    custom int isaac:samplingRateHz = 1000",
                        "                }",
                    ]
                )
            else:
                lines.extend(
                    [
                        f'                def PhysicsFixedJoint "{jid}"',
                        "                {",
                        f"                    rel physics:body0 = <{p_path}>",
                        f"                    rel physics:body1 = <{c_path}>",
                        f"                    point3f physics:localPos0 = ({ox:.5f}, {oy:.5f}, {oz:.5f})",
                        f"                    quatf physics:localRot0 = ({jqw:.6f}, {jqx:.6f}, {jqy:.6f}, {jqz:.6f})",
                        "                    point3f physics:localPos1 = (0, 0, 0)",
                        "                    quatf physics:localRot1 = (1, 0, 0, 0)",
                        "                }",
                    ]
                )

    lines.append("            }")

    if articulation.wrist_cameras:
        lines.extend(
            [
                "",
                '            def Scope "Sensors"',
                "            {",
            ]
        )
        for cam in articulation.wrist_cameras:
            cid = _usd_ident(cam.name)
            ox, oy, oz = cam.origin_xyz
            cqw, cqx, cqy, cqz = _rot_to_quat_wxyz(_rpy_to_rot(cam.origin_rpy))
            c_lo, c_hi = cam.clipping_range_m
            lines.extend(
                [
                    f'                def Camera "{cid}"',
                    "                {",
                    f'                    custom string isaac:parentLink = "{cam.parent_link}"',
                    "                    custom bool isaac:rgbdEnabled = 1",
                    f"                    custom int2 isaac:resolution = ({cam.width}, {cam.height})",
                    f"                    float focalLength = {cam.focal_length_mm:.3f}",
                    f"                    float horizontalAperture = {cam.horizontal_aperture_mm:.3f}",
                    f"                    float verticalAperture = {cam.vertical_aperture_mm:.3f}",
                    f"                    float2 clippingRange = ({c_lo:.3f}, {c_hi:.3f})",
                    f"                    double3 xformOp:translate = ({ox:.5f}, {oy:.5f}, {oz:.5f})",
                    f"                    quatd xformOp:orient = ({cqw:.6f}, {cqx:.6f}, {cqy:.6f}, {cqz:.6f})",
                    '                    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                    "                }",
                ]
            )
        lines.append("            }")

    lines.append("        }")
    return lines


# ===========================================================================
# Step 2: SimReady Wet-Lab Bench Scene & OpenUSD Stage Compiler / Validator
# ===========================================================================


@dataclass(frozen=True)
class PBRMaterialSpec:
    """Physically Based Rendering (`UsdPreviewSurface`) material specification."""

    material_name: str
    diffuse_rgb: tuple[float, float, float]
    roughness: float = 0.25
    metallic: float = 0.0
    ior: float = 1.50
    opacity: float = 1.0


@dataclass(frozen=True)
class UsdPhysicsBodySpec:
    """`UsdPhysics` rigid-body, mass, friction, and restitution calibration."""

    mass_kg: float
    static_friction: float = 0.50
    dynamic_friction: float = 0.42
    restitution: float = 0.06
    is_dynamic: bool = True
    center_of_mass_local: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class SimReadyAsset:
    """Physically calibrated SimReady wet-lab asset with `UsdPhysics`, PBR & Replicator semantics."""

    prim_name: str
    semantic_class: str
    instance_id: int
    shape_kind: ShapeKind
    pose_world: PoseSE3
    physics: UsdPhysicsBodySpec
    material: PBRMaterialSpec
    size_xyz_m: tuple[float, float, float] = (0.05, 0.05, 0.05)
    radius_m: float = 0.015
    height_m: float = 0.050
    is_obstacle_for_planning: bool = True
    liquid_id: str | None = None
    fill_fraction: float = 0.0
    inner_bore_radius_m: float = 0.0
    inner_bore_depth_m: float = 0.0
    max_volume_ul: float = 0.0

    @property
    def semantic_class_id(self) -> int:
        return int(SEMANTIC_CLASS_TO_ID.get(self.semantic_class, 0))

    @property
    def half_extents_local(self) -> np.ndarray:
        if self.shape_kind == "box":
            return 0.5 * np.asarray(self.size_xyz_m, dtype=np.float64)
        return np.array(
            [self.radius_m, self.radius_m, 0.5 * self.height_m], dtype=np.float64
        )

    @property
    def liquid_mass_kg(self) -> float:
        if self.liquid_id is None or self.fill_fraction <= 0.0:
            return 0.0
        liq = LIQUID_CATALOG[self.liquid_id]
        if self.max_volume_ul > 0.0:
            vol_m3 = float(self.fill_fraction) * float(self.max_volume_ul) * 1e-9
        elif self.inner_bore_radius_m > 0.0 and self.inner_bore_depth_m > 0.0:
            vol_m3 = (
                math.pi
                * (self.inner_bore_radius_m**2)
                * (self.fill_fraction * self.inner_bore_depth_m)
            )
        else:
            vol_m3 = 0.0
        return float(liq.density_kg_m3 * vol_m3)

    @property
    def total_mass_kg(self) -> float:
        return float(self.physics.mass_kg + self.liquid_mass_kg)

    def obb_corners_world(self) -> np.ndarray:
        """Return `(8, 3)` 3D oriented bounding box corners in world coordinates."""
        hx, hy, hz = (float(v) for v in self.half_extents_local)
        signs = np.array(
            [
                [-hx, -hy, -hz],
                [+hx, -hy, -hz],
                [+hx, +hy, -hz],
                [-hx, +hy, -hz],
                [-hx, -hy, +hz],
                [+hx, -hy, +hz],
                [+hx, +hy, +hz],
                [-hx, +hy, +hz],
            ],
            dtype=np.float64,
        )
        R = self.pose_world.rotation_matrix()
        p = np.asarray(self.pose_world.xyz, dtype=np.float64)
        return p[None, :] + (signs @ R.T)

    def world_aabb(self) -> tuple[float, float, float, float, float, float]:
        """Return exact world-aligned `(xmin, ymin, zmin, xmax, ymax, zmax)` bounding box."""
        corners = self.obb_corners_world()
        cmin = np.min(corners, axis=0)
        cmax = np.max(corners, axis=0)
        return (
            float(cmin[0]),
            float(cmin[1]),
            float(cmin[2]),
            float(cmax[0]),
            float(cmax[1]),
            float(cmax[2]),
        )

    def diagonal_inertia(self) -> tuple[float, float, float]:
        """Analytical solid box / solid cylinder principal inertia tensor `(Ixx, Iyy, Izz)`."""
        m = max(1e-5, self.total_mass_kg)
        if self.shape_kind == "box":
            lx, ly, lz = self.size_xyz_m
            return (
                m * (ly * ly + lz * lz) / 12.0,
                m * (lx * lx + lz * lz) / 12.0,
                m * (lx * lx + ly * ly) / 12.0,
            )
        r, h = self.radius_m, self.height_m
        ixy = m * (3.0 * r * r + h * h) / 12.0
        iz = 0.5 * m * r * r
        return (ixy, ixy, iz)


@dataclass(frozen=True)
class SimReadyLightSpec:
    """Domain-randomizable Omniverse `UsdLux` directional/dome lighting parameters."""

    name: str
    direction_world: tuple[float, float, float]
    intensity: float = 1.15
    color_temp_kelvin: float = 5400.0
    ambient_intensity: float = 0.28

    def kelvin_rgb(self) -> tuple[float, float, float]:
        """Tanner Helland blackbody approximation mapping `2500..9000 K` -> normalized RGB."""
        temp = float(np.clip(self.color_temp_kelvin, 2500.0, 9000.0)) / 100.0
        if temp <= 66.0:
            r = 1.0
            g = float(
                np.clip(
                    (99.4708025861 * math.log(temp) - 161.1195681661) / 255.0, 0.0, 1.0
                )
            )
            b = (
                0.0
                if temp <= 19.0
                else float(
                    np.clip(
                        (138.5177312231 * math.log(temp - 10.0) - 305.0447927307)
                        / 255.0,
                        0.0,
                        1.0,
                    )
                )
            )
        else:
            r = float(
                np.clip(
                    (329.698727446 * ((temp - 60.0) ** -0.1332047592)) / 255.0, 0.0, 1.0
                )
            )
            g = float(
                np.clip(
                    (288.1221695283 * ((temp - 60.0) ** -0.0755148492)) / 255.0,
                    0.0,
                    1.0,
                )
            )
            b = 1.0
        return (r, g, b)


@dataclass(frozen=True)
class PinholeCameraSpec:
    """Calibrated pinhole RGB-D camera (`+X` right, `+Y` down, `+Z` forward optical axis)."""

    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    T_world_cam: np.ndarray  # (4, 4) SE(3)
    near_m: float = 0.03
    far_m: float = 2.50
    depth_noise_std_m: float = 0.0

    @property
    def intrinsic_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_look_at(
        cls,
        *,
        name: str,
        eye_xyz: Sequence[float],
        target_xyz: Sequence[float],
        up_xyz: Sequence[float] = (0.0, 0.0, 1.0),
        width: int = 80,
        height: int = 60,
        fov_y_deg: float = 48.0,
        near_m: float = 0.03,
        far_m: float = 2.50,
        depth_noise_std_m: float = 0.0,
    ) -> PinholeCameraSpec:
        """Construct an exact right-handed `SO(3)` look-at camera (`det(R) == +1`)."""
        eye = np.asarray(eye_xyz, dtype=np.float64)
        tgt = np.asarray(target_xyz, dtype=np.float64)
        up = np.asarray(up_xyz, dtype=np.float64)
        z_fwd = tgt - eye
        z_norm = float(np.linalg.norm(z_fwd))
        if z_norm < 1e-9:
            raise ValueError("Camera eye_xyz and target_xyz cannot coincide")
        z_fwd = z_fwd / z_norm

        if abs(float(np.dot(z_fwd, up / max(float(np.linalg.norm(up)), 1e-9)))) > 0.995:
            up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_right = np.cross(z_fwd, up)
        x_right = x_right / max(float(np.linalg.norm(x_right)), 1e-12)
        y_down = np.cross(z_fwd, x_right)
        y_down = y_down / max(float(np.linalg.norm(y_down)), 1e-12)

        T = np.eye(4, dtype=np.float64)
        T[:3, 0] = x_right
        T[:3, 1] = y_down
        T[:3, 2] = z_fwd
        T[:3, 3] = eye

        fy = 0.5 * float(height) / math.tan(0.5 * math.radians(float(fov_y_deg)))
        fx = fy
        cx = 0.5 * float(width)
        cy = 0.5 * float(height)
        return cls(
            name=name,
            width=int(width),
            height=int(height),
            fx=float(fx),
            fy=float(fy),
            cx=float(cx),
            cy=float(cy),
            T_world_cam=T,
            near_m=float(near_m),
            far_m=float(far_m),
            depth_noise_std_m=float(depth_noise_std_m),
        )


def make_wrist_rgbd_camera(
    T_world_flange: np.ndarray,
    *,
    name: str = "wrist_cam",
    width: int = 80,
    height: int = 60,
    fov_y_deg: float = 56.0,
    depth_noise_std_m: float = 0.0006,
) -> PinholeCameraSpec:
    """Build an eye-in-hand wrist RGB-D camera looking along the tool approach vector (`-z_tool`)."""
    # In lab_hands PoseSE3 convention, pipette/gripper points downward along -z_tool.
    # Mount camera 55 mm forward (+x_tool) and 30 mm above flange (+z_tool), pitched slightly inward
    # toward the tool tip so the grasped vial/well sits centered in the wrist camera FOV.
    T_flange_cam = np.eye(4, dtype=np.float64)
    pitch_in = math.radians(16.0)
    # Base alignment: z_cam = -z_tool (down toward tool tip), x_cam = y_tool, y_cam = x_tool (det=+1)
    R_align = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    # Tilt optical axis slightly toward -x_tool (toward tool centerline from +x_tool offset)
    R_tilt = exp_so3(np.array([pitch_in, 0.0, 0.0], dtype=np.float64))
    T_flange_cam[:3, :3] = R_align @ R_tilt
    T_flange_cam[:3, 3] = np.array([0.058, 0.0, 0.025], dtype=np.float64)

    T_world_cam = np.asarray(T_world_flange, dtype=np.float64) @ T_flange_cam
    fy = 0.5 * float(height) / math.tan(0.5 * math.radians(float(fov_y_deg)))
    return PinholeCameraSpec(
        name=name,
        width=int(width),
        height=int(height),
        fx=float(fy),
        fy=float(fy),
        cx=0.5 * float(width),
        cy=0.5 * float(height),
        T_world_cam=T_world_cam,
        near_m=0.025,
        far_m=2.00,
        depth_noise_std_m=float(depth_noise_std_m),
    )


@dataclass
class SimReadyWetLabWorld:
    """Unified Isaac Sim OpenUSD wet-lab world combining robots, SimReady assets, lights & cameras."""

    microduck: ArticulationSpec
    bimanual: ArticulationSpec
    left_arm: UR5eArm
    right_arm: UR5eArm
    assets: dict[str, SimReadyAsset]
    plate_geometry: PlateGeometry
    tip_rack_geometry: PlateGeometry
    handoff_station_xy: tuple[float, float]
    microduck_dock_pose: PoseSE3
    lights: tuple[SimReadyLightSpec, ...]
    overhead_camera: PinholeCameraSpec
    microduck_q: dict[str, float] = field(default_factory=dict)
    bimanual_q: dict[str, float] = field(default_factory=dict)

    def vial_backpack_slot_world_xyz(
        self,
        slot_index: int = 0,
        *,
        microduck_pose: PoseSE3 | None = None,
    ) -> tuple[float, float, float]:
        """Compute exact world `(x, y, z_center)` of `vial_slot_{0..3}` on the Microduck backpack."""
        if slot_index not in (0, 1, 2, 3):
            raise ValueError(f"slot_index must be in 0..3, got {slot_index}")
        offsets = (
            (0.015, -0.015),
            (0.015, +0.015),
            (-0.015, -0.015),
            (-0.015, +0.015),
        )
        pose = self.microduck_dock_pose if microduck_pose is None else microduck_pose
        R = pose.rotation_matrix()
        local = np.array(
            [offsets[slot_index][0], offsets[slot_index][1], 0.132], dtype=np.float64
        )
        world = np.asarray(pose.xyz, dtype=np.float64) + R @ local
        return (float(world[0]), float(world[1]), float(world[2]))

    def backpack_fiducials_world(
        self, *, microduck_pose: PoseSE3 | None = None
    ) -> np.ndarray:
        """Return `(4, 3)` 3D fiducial corners on the Microduck dorsal 4-vial rack backpack."""
        local_pts = np.array(
            [
                [+0.034, -0.034, 0.121],
                [+0.034, +0.034, 0.121],
                [-0.034, +0.034, 0.121],
                [-0.034, -0.034, 0.121],
            ],
            dtype=np.float64,
        )
        pose = self.microduck_dock_pose if microduck_pose is None else microduck_pose
        R = pose.rotation_matrix()
        p = np.asarray(pose.xyz, dtype=np.float64)
        return p[None, :] + local_pts @ R.T

    def to_bench_scene_3d(
        self,
        *,
        exclude_asset_names: Sequence[str] = (),
        attached_tip_length_m: float = 0.0,
        margin_m: float = 0.005,
        include_microduck_body: bool = True,
        microduck_pose: PoseSE3 | None = None,
    ) -> BenchScene3D:
        """Compile all active SimReady obstacle AABBs + Microduck chassis into a `BenchScene3D`."""
        excluded = set(exclude_asset_names)
        boxes: list[tuple[float, float, float, float, float, float]] = []
        for name, asset in self.assets.items():
            if name in excluded or not asset.is_obstacle_for_planning:
                continue
            boxes.append(asset.world_aabb())

        if include_microduck_body:
            mpose = (
                self.microduck_dock_pose if microduck_pose is None else microduck_pose
            )
            mx, my, mz = mpose.xyz
            # Microduck pelvis + backpack housing up to z = 0.120 m (vial collars protrude to 0.153 m)
            boxes.append(
                (
                    mx - 0.068,
                    my - 0.068,
                    max(0.0, mz),
                    mx + 0.068,
                    my + 0.068,
                    mz + 0.120,
                )
            )

        return BenchScene3D(
            obstacles_3d=tuple(boxes),
            include_table_slab=True,
            table_z_m=0.0,
            attached_tip_length_m=float(attached_tip_length_m),
            margin_m=float(margin_m),
        )

    def export_openusd_usda(self) -> str:
        """Compile the complete unified robot + SimReady wet-lab scene into OpenUSD (`#usda 1.0`)."""
        m_snap = verify_and_snap_joint_limits(self.microduck, self.microduck_q)
        b_snap = verify_and_snap_joint_limits(self.bimanual, self.bimanual_q)

        lines: list[str] = [
            "#usda 1.0",
            "(",
            '    defaultPrim = "World"',
            '    doc = "NVIDIA Isaac Sim SimReady Wet-Lab Manipulation & Microduck Handoff Stage"',
            "    kilogramsPerUnit = 1.0",
            "    metersPerUnit = 1.0",
            '    upAxis = "Z"',
            ")",
            "",
            'def Xform "World"',
            "{",
            '    def PhysicsScene "PhysicsScene"',
            "    {",
            "        vector3f physics:gravityDirection = (0.0, 0.0, -1.0)",
            f"        float physics:gravityMagnitude = {GRAVITY_M_S2:.5f}",
            "    }",
            "",
            '    def Scope "Looks"',
            "    {",
        ]

        emitted_mats: set[str] = set()
        for asset in self.assets.values():
            mat = asset.material
            mid = _usd_ident(mat.material_name)
            if mid in emitted_mats:
                continue
            emitted_mats.add(mid)
            dr, dg, db = mat.diffuse_rgb
            lines.extend(
                [
                    f'        def Material "{mid}"',
                    "        {",
                    f"            token outputs:surface.connect = </World/Looks/{mid}/PBRShader.outputs:surface>",
                    "",
                    '            def Shader "PBRShader"',
                    "            {",
                    '                uniform token info:id = "UsdPreviewSurface"',
                    f"                color3f inputs:diffuseColor = ({dr:.4f}, {dg:.4f}, {db:.4f})",
                    f"                float inputs:roughness = {mat.roughness:.4f}",
                    f"                float inputs:metallic = {mat.metallic:.4f}",
                    f"                float inputs:ior = {mat.ior:.4f}",
                    f"                float inputs:opacity = {mat.opacity:.4f}",
                    "                token outputs:surface",
                    "            }",
                    "        }",
                ]
            )
        lines.append("    }")
        lines.append("")

        lines.extend(
            [
                '    def Scope "Lights"',
                "    {",
            ]
        )
        for light in self.lights:
            lid = _usd_ident(light.name)
            lr, lg, lb = light.kelvin_rgb()
            dx, dy, dz = light.direction_world
            lines.extend(
                [
                    f'        def DistantLight "{lid}"',
                    "        {",
                    f"            color3f inputs:color = ({lr:.4f}, {lg:.4f}, {lb:.4f})",
                    f"            float inputs:intensity = {light.intensity * 1000.0:.2f}",
                    f"            custom double isaac:colorTempKelvin = {light.color_temp_kelvin:.1f}",
                    f"            custom double3 isaac:directionWorld = ({dx:.4f}, {dy:.4f}, {dz:.4f})",
                    "        }",
                ]
            )
        lines.append("    }")
        lines.append("")

        lines.extend(
            [
                '    def Scope "Robots"',
                "    {",
            ]
        )
        lines.extend(
            _compile_articulation_usda_lines(self.microduck, snapped_q=m_snap.q_snapped)
        )
        lines.append("")
        lines.extend(
            _compile_articulation_usda_lines(self.bimanual, snapped_q=b_snap.q_snapped)
        )
        lines.append("    }")
        lines.append("")

        lines.extend(
            [
                '    def Scope "SimReadyLabware"',
                "    {",
            ]
        )
        for asset in self.assets.values():
            aid = _usd_ident(asset.prim_name)
            mid = _usd_ident(asset.material.material_name)
            px, py, pz = asset.pose_world.xyz
            qw, qx, qy, qz = _rot_to_quat_wxyz(asset.pose_world.rotation_matrix())
            ixx, iyy, izz = asset.diagonal_inertia()
            cx, cy, cz = asset.physics.center_of_mass_local
            schemas = [
                '"PhysicsCollisionAPI"',
                '"PhysicsMaterialAPI"',
                '"MaterialBindingAPI"',
                '"SemanticsAPI:Semantics"',
            ]
            if asset.physics.is_dynamic:
                schemas = ['"PhysicsRigidBodyAPI"', '"PhysicsMassAPI"'] + schemas

            geom_type = "Cube" if asset.shape_kind == "box" else "Cylinder"
            lines.extend(
                [
                    f'        def {geom_type} "{aid}" (',
                    f"            prepend apiSchemas = [{', '.join(schemas)}]",
                    "        )",
                    "        {",
                    f"            rel material:binding = </World/Looks/{mid}>",
                    '            uniform token semantic:Semantics:params:semanticType = "class"',
                    f'            uniform token semantic:Semantics:params:semanticData = "{asset.semantic_class}"',
                    f"            custom int isaac:instanceId = {asset.instance_id}",
                    f"            float physics:staticFriction = {asset.physics.static_friction:.4f}",
                    f"            float physics:dynamicFriction = {asset.physics.dynamic_friction:.4f}",
                    f"            float physics:restitution = {asset.physics.restitution:.4f}",
                ]
            )
            if asset.physics.is_dynamic:
                lines.extend(
                    [
                        f"            float physics:mass = {asset.total_mass_kg:.6f}",
                        f"            point3f physics:centerOfMass = ({cx:.5f}, {cy:.5f}, {cz:.5f})",
                        f"            float3 physics:diagonalInertia = ({ixx:.8f}, {iyy:.8f}, {izz:.8f})",
                    ]
                )
            if asset.liquid_id is not None:
                lines.extend(
                    [
                        f'            custom string isaac:liquidId = "{asset.liquid_id}"',
                        f"            custom double isaac:fillFraction = {asset.fill_fraction:.4f}",
                    ]
                )
            if asset.shape_kind == "box":
                sx, sy, sz = asset.size_xyz_m
                lines.extend(
                    [
                        "            double size = 1.0",
                        '            uniform token physics:approximation = "boundingCube"',
                        f"            double3 xformOp:translate = ({px:.6f}, {py:.6f}, {pz:.6f})",
                        f"            quatd xformOp:orient = ({qw:.6f}, {qx:.6f}, {qy:.6f}, {qz:.6f})",
                        f"            double3 xformOp:scale = ({sx:.6f}, {sy:.6f}, {sz:.6f})",
                        '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]',
                    ]
                )
            else:
                lines.extend(
                    [
                        '            uniform token axis = "Z"',
                        f"            double radius = {asset.radius_m:.6f}",
                        f"            double height = {asset.height_m:.6f}",
                        '            uniform token physics:approximation = "boundingCylinder"',
                        f"            double3 xformOp:translate = ({px:.6f}, {py:.6f}, {pz:.6f})",
                        f"            quatd xformOp:orient = ({qw:.6f}, {qx:.6f}, {qy:.6f}, {qz:.6f})",
                        '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                    ]
                )
            lines.append("        }")
        lines.append("    }")

        # Overhead Replicator camera prim
        ocam = self.overhead_camera
        op = ocam.T_world_cam[:3, 3]
        # Convert OpenCV (+Z forward, +Y down) to USD camera (-Z forward, +Y up)
        R_usd = ocam.T_world_cam[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        oqw, oqx, oqy, oqz = _rot_to_quat_wxyz(R_usd)
        lines.extend(
            [
                "",
                '    def Camera "OverheadReplicatorCamera"',
                "    {",
                f"        custom int2 isaac:resolution = ({ocam.width}, {ocam.height})",
                "        float focalLength = 20.000",
                "        float horizontalAperture = 20.955",
                "        float verticalAperture = 15.716",
                f"        float2 clippingRange = ({ocam.near_m:.3f}, {ocam.far_m:.3f})",
                f"        double3 xformOp:translate = ({op[0]:.6f}, {op[1]:.6f}, {op[2]:.6f})",
                f"        quatd xformOp:orient = ({oqw:.6f}, {oqx:.6f}, {oqy:.6f}, {oqz:.6f})",
                '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                "    }",
                "}",
            ]
        )
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class OpenUSDValidationReport:
    """Structural and schema validation report for an exported `#usda 1.0` stage."""

    valid: bool
    has_usda_header: bool
    balanced_delimiters: bool
    prim_count: int
    articulation_root_count: int
    physics_drive_count: int
    pbr_shader_count: int
    camera_prim_count: int
    ft_sensor_count: int
    semantic_classes_found: tuple[str, ...]
    missing_simready_classes: tuple[str, ...]
    errors: tuple[str, ...]


def validate_openusd_stage(usda_text: str) -> OpenUSDValidationReport:
    """Validate `#usda 1.0` syntax, delimiter balance, `UsdPhysics`, PBR, sensors & Replicator semantics."""
    errors: list[str] = []
    lines = usda_text.splitlines()
    has_header = bool(lines and lines[0].strip() == "#usda 1.0")
    if not has_header:
        errors.append("Missing '#usda 1.0' header on line 1")

    brace_depth = 0
    paren_depth = 0
    bracket_depth = 0
    in_quotes = False
    for ch in usda_text:
        if ch == '"':
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
            elif ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth -= 1
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth -= 1
            if brace_depth < 0 or paren_depth < 0 or bracket_depth < 0:
                errors.append("Negative delimiter nesting encountered in OpenUSD text")
                break
    balanced = (
        (not in_quotes) and brace_depth == 0 and paren_depth == 0 and bracket_depth == 0
    )
    if not balanced:
        errors.append(
            f"Unbalanced OpenUSD delimiters: braces={brace_depth}, parens={paren_depth}, "
            f"brackets={bracket_depth}, unclosed_quote={in_quotes}"
        )

    prim_matches = re.findall(
        r'^\s*def\s+[A-Za-z0-9_]+\s+"([^"]+)"', usda_text, flags=re.MULTILINE
    )
    articulation_count = len(re.findall(r'"PhysicsArticulationRootAPI"', usda_text))
    drive_count = len(re.findall(r'"PhysicsDriveAPI:(?:angular|linear)"', usda_text))
    pbr_count = len(re.findall(r'info:id\s*=\s*"UsdPreviewSurface"', usda_text))
    cam_count = len(re.findall(r'^\s*def\s+Camera\s+"', usda_text, flags=re.MULTILINE))
    ft_count = len(re.findall(r'isaac:sensorType\s*=\s*"ForceTorque6Axis"', usda_text))
    sem_found = sorted(
        set(
            re.findall(
                r'semantic:Semantics:params:semanticData\s*=\s*"([^"]+)"', usda_text
            )
        )
    )
    missing_classes = tuple(
        c for c in REQUIRED_SIMREADY_SEMANTIC_CLASSES if c not in sem_found
    )

    if articulation_count < 2:
        errors.append(
            f"Expected >= 2 PhysicsArticulationRootAPI prims, found {articulation_count}"
        )
    if drive_count < 16:
        errors.append(f"Expected >= 16 PhysicsDriveAPI joints, found {drive_count}")
    if pbr_count < 6:
        errors.append(f"Expected >= 6 UsdPreviewSurface shaders, found {pbr_count}")
    if cam_count < 3:
        errors.append(
            f"Expected >= 3 Camera prims (2 wrist RGB-D + 1 overhead), found {cam_count}"
        )
    if ft_count < 2:
        errors.append(
            f"Expected >= 2 6-axis ForceTorque6Axis sensors, found {ft_count}"
        )
    if missing_classes:
        errors.append(f"Missing required SimReady semantic classes: {missing_classes}")

    return OpenUSDValidationReport(
        valid=len(errors) == 0,
        has_usda_header=has_header,
        balanced_delimiters=balanced,
        prim_count=len(prim_matches),
        articulation_root_count=articulation_count,
        physics_drive_count=drive_count,
        pbr_shader_count=pbr_count,
        camera_prim_count=cam_count,
        ft_sensor_count=ft_count,
        semantic_classes_found=tuple(sem_found),
        missing_simready_classes=missing_classes,
        errors=tuple(errors),
    )


def build_isaac_simready_world(
    *,
    vial_fill_fraction: float = 0.68,
    vial_liquid_id: str = "water",
    camera_width: int = 80,
    camera_height: int = 60,
) -> SimReadyWetLabWorld:
    """Construct the calibrated Microduck + Bimanual UR5e + SimReady Wet-Lab Bench Virtual World."""
    if not (0.05 <= vial_fill_fraction <= 0.92):
        raise ValueError(
            f"vial_fill_fraction must be in [0.05, 0.92], got {vial_fill_fraction}"
        )
    if vial_liquid_id not in LIQUID_CATALOG:
        raise ValueError(
            f"Unknown vial_liquid_id {vial_liquid_id!r}; expected one of {sorted(LIQUID_CATALOG)}"
        )

    left_arm = make_ur5e_arm(base_offset_xyz=(-0.42, -0.18, 0.02), margin_m=0.005)
    right_arm = make_ur5e_arm(base_offset_xyz=(+0.42, -0.18, 0.02), margin_m=0.005)

    microduck_dock_pose = PoseSE3(
        xyz=(-0.380, 0.280, 0.0), rpy=(0.0, 0.0, -0.5 * math.pi)
    )
    microduck = parse_urdf_articulation(
        build_microduck_courier_urdf(),
        prim_name="MicroduckCourier",
        semantic_class="microduck_courier",
        base_pose_world=microduck_dock_pose,
    )

    bimanual_defaults: dict[str, float] = {}
    ur5e_jnames = (
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    )
    for idx, jn in enumerate(ur5e_jnames):
        bimanual_defaults[f"left_{jn}"] = float(left_arm.home_q[idx])
        bimanual_defaults[f"right_{jn}"] = float(right_arm.home_q[idx])
    bimanual_defaults["left_gripper_finger_joint"] = 0.016
    bimanual_defaults["right_pipette_plunger_joint"] = 0.0

    bimanual = parse_urdf_articulation(
        build_bimanual_wetlab_urdf(),
        prim_name="BimanualWetLabManipulator",
        semantic_class="bimanual_manipulator",
        base_pose_world=PoseSE3(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)),
        default_joint_positions=bimanual_defaults,
    )

    # Labware geometries aligned with lab_hands.labware
    plate_origin_xy = (0.130, 0.235)
    plate_geom = get_plate_geometry(
        "corning_96_wellplate_360ul_flat", origin_xy=plate_origin_xy
    )
    plate_cx = plate_origin_xy[0] + 0.5 * (plate_geom.cols - 1) * plate_geom.pitch_x
    plate_cy = plate_origin_xy[1] - 0.5 * (plate_geom.rows - 1) * plate_geom.pitch_y

    tiprack_origin_xy = (0.285, 0.145)
    tiprack_geom = get_plate_geometry(
        "opentrons_96_tiprack_300ul", origin_xy=tiprack_origin_xy
    )
    tip_cx = tiprack_origin_xy[0] + 0.5 * (tiprack_geom.cols - 1) * tiprack_geom.pitch_x
    tip_cy = tiprack_origin_xy[1] - 0.5 * (tiprack_geom.rows - 1) * tiprack_geom.pitch_y

    handoff_xy = (-0.045, 0.220)

    # Materials
    mat_bench = PBRMaterialSpec(
        "BenchtopEpoxyMat", (0.23, 0.25, 0.28), roughness=0.48, metallic=0.05, ior=1.52
    )
    mat_plate = PBRMaterialSpec(
        "CorningPolystyreneMat",
        (0.84, 0.90, 0.96),
        roughness=0.14,
        metallic=0.0,
        ior=1.59,
        opacity=0.82,
    )
    mat_vial = PBRMaterialSpec(
        "BorosilicateSampleVialMat",
        (0.22, 0.58, 0.90),
        roughness=0.16,
        metallic=0.02,
        ior=1.47,
        opacity=0.88,
    )
    mat_pipette = PBRMaterialSpec(
        "PipetteP300GraphiteMat",
        (0.16, 0.20, 0.26),
        roughness=0.34,
        metallic=0.18,
        ior=1.49,
    )
    mat_tiprack = PBRMaterialSpec(
        "OpentronsTipRackAmberMat",
        (0.94, 0.69, 0.16),
        roughness=0.30,
        metallic=0.0,
        ior=1.49,
    )
    mat_centrifuge = PBRMaterialSpec(
        "AnodizedBucketAluminumMat",
        (0.70, 0.74, 0.78),
        roughness=0.22,
        metallic=0.82,
        ior=1.40,
    )
    mat_shield = PBRMaterialSpec(
        "BiohazardPolycarbonateShieldMat",
        (0.34, 0.80, 0.75),
        roughness=0.10,
        metallic=0.0,
        ior=1.58,
        opacity=0.58,
    )
    mat_rack = PBRMaterialSpec(
        "HandoffVialSocketMat",
        (0.32, 0.36, 0.42),
        roughness=0.40,
        metallic=0.25,
        ior=1.50,
    )

    assets: dict[str, SimReadyAsset] = {}

    assets["wetlab_benchtop"] = SimReadyAsset(
        prim_name="WetLabBenchtopSlab",
        semantic_class="wetlab_benchtop",
        instance_id=1,
        shape_kind="box",
        size_xyz_m=(1.30, 0.95, 0.040),
        pose_world=PoseSE3(xyz=(0.0, 0.14, -0.020), rpy=(0.0, 0.0, 0.0)),
        physics=UsdPhysicsBodySpec(
            mass_kg=45.0,
            static_friction=0.65,
            dynamic_friction=0.55,
            restitution=0.04,
            is_dynamic=False,
        ),
        material=mat_bench,
        is_obstacle_for_planning=False,  # Table slab is already included by BenchScene3D.include_table_slab
    )

    assets["corning_96_wellplate"] = SimReadyAsset(
        prim_name="Corning96WellPlate",
        semantic_class="corning_96_wellplate",
        instance_id=2,
        shape_kind="box",
        size_xyz_m=(0.12776, 0.08548, 0.01422),
        pose_world=PoseSE3(xyz=(plate_cx, plate_cy, 0.00711), rpy=(0.0, 0.0, 0.0)),
        physics=UsdPhysicsBodySpec(
            mass_kg=0.054, static_friction=0.45, dynamic_friction=0.38, restitution=0.08
        ),
        material=mat_plate,
        liquid_id=vial_liquid_id,
        fill_fraction=0.10,
        max_volume_ul=96.0 * 360.0,
    )

    assets["tip_rack"] = SimReadyAsset(
        prim_name="Opentrons96TipRack300uL",
        semantic_class="tip_rack",
        instance_id=3,
        shape_kind="box",
        size_xyz_m=(0.12776, 0.08548, 0.06470),
        pose_world=PoseSE3(xyz=(tip_cx, tip_cy, 0.03235), rpy=(0.0, 0.0, 0.0)),
        physics=UsdPhysicsBodySpec(
            mass_kg=0.185, static_friction=0.52, dynamic_friction=0.44, restitution=0.06
        ),
        material=mat_tiprack,
    )

    assets["centrifuge_bucket"] = SimReadyAsset(
        prim_name="SwingRotorCentrifugeBucket",
        semantic_class="centrifuge_bucket",
        instance_id=4,
        shape_kind="cylinder",
        radius_m=0.042,
        height_m=0.088,
        pose_world=PoseSE3(xyz=(0.350, 0.355, 0.044), rpy=(0.0, 0.0, 0.0)),
        physics=UsdPhysicsBodySpec(
            mass_kg=0.320, static_friction=0.48, dynamic_friction=0.40, restitution=0.10
        ),
        material=mat_centrifuge,
    )

    assets["obstacle_shield_screen"] = SimReadyAsset(
        prim_name="BiohazardObstacleShieldScreen",
        semantic_class="obstacle_shield_screen",
        instance_id=5,
        shape_kind="box",
        size_xyz_m=(0.020, 0.210, 0.165),
        pose_world=PoseSE3(xyz=(-0.215, 0.250, 0.0825), rpy=(0.0, 0.0, 0.0)),
        physics=UsdPhysicsBodySpec(
            mass_kg=1.250,
            static_friction=0.65,
            dynamic_friction=0.55,
            restitution=0.05,
            is_dynamic=False,
        ),
        material=mat_shield,
    )

    assets["vial_handoff_rack"] = SimReadyAsset(
        prim_name="BenchtopVialHandoffSocket",
        semantic_class="vial_handoff_rack",
        instance_id=6,
        shape_kind="cylinder",
        radius_m=0.024,
        height_m=0.018,
        pose_world=PoseSE3(
            xyz=(handoff_xy[0], handoff_xy[1], 0.009), rpy=(0.0, 0.0, 0.0)
        ),
        physics=UsdPhysicsBodySpec(
            mass_kg=0.160,
            static_friction=0.60,
            dynamic_friction=0.50,
            restitution=0.04,
            is_dynamic=False,
        ),
        material=mat_rack,
    )

    # P300 electronic micropipette docked in benchtop stand (and tracked dynamically on right_arm in SIL)
    assets["pipette_p300"] = SimReadyAsset(
        prim_name="ElectronicPipetteP300",
        semantic_class="pipette_p300",
        instance_id=7,
        shape_kind="cylinder",
        radius_m=0.015,
        height_m=0.115,
        pose_world=PoseSE3(
            xyz=(0.215, 0.340, 0.080),
            rpy=(0.0, 0.0, 0.0),
        ),
        physics=UsdPhysicsBodySpec(
            mass_kg=0.115, static_friction=0.58, dynamic_friction=0.48, restitution=0.04
        ),
        material=mat_pipette,
        is_obstacle_for_planning=False,  # Carried tool on right_arm
    )

    overhead_cam = PinholeCameraSpec.from_look_at(
        name="overhead_cam",
        eye_xyz=(0.0, -0.32, 0.72),
        target_xyz=(-0.02, 0.22, 0.05),
        up_xyz=(0.0, 0.0, 1.0),
        width=camera_width,
        height=camera_height,
        fov_y_deg=50.0,
    )

    lights = (
        SimReadyLightSpec(
            name="CleanroomKeyLight",
            direction_world=(-0.28, 0.34, -0.898),
            intensity=1.15,
            color_temp_kelvin=5400.0,
            ambient_intensity=0.28,
        ),
        SimReadyLightSpec(
            name="BenchFillLight",
            direction_world=(0.42, -0.25, -0.872),
            intensity=0.45,
            color_temp_kelvin=4600.0,
            ambient_intensity=0.12,
        ),
    )

    world = SimReadyWetLabWorld(
        microduck=microduck,
        bimanual=bimanual,
        left_arm=left_arm,
        right_arm=right_arm,
        assets=assets,
        plate_geometry=plate_geom,
        tip_rack_geometry=tiprack_geom,
        handoff_station_xy=handoff_xy,
        microduck_dock_pose=microduck_dock_pose,
        lights=lights,
        overhead_camera=overhead_cam,
        microduck_q=dict(microduck.default_joint_positions),
        bimanual_q=dict(bimanual.default_joint_positions),
    )

    # Populate 4 screw_cap_sample_vial assets inside the Microduck's 4-vial rack backpack
    for slot_idx in range(4):
        vx, vy, vz = world.vial_backpack_slot_world_xyz(slot_idx)
        key = (
            "screw_cap_sample_vial"
            if slot_idx == 0
            else f"screw_cap_sample_vial_{slot_idx}"
        )
        pname = (
            "ScrewCapSampleVialPrimary"
            if slot_idx == 0
            else f"ScrewCapSampleVialSlot{slot_idx}"
        )
        world.assets[key] = SimReadyAsset(
            prim_name=pname,
            semantic_class="screw_cap_sample_vial",
            instance_id=8 + slot_idx,
            shape_kind="cylinder",
            radius_m=0.0080,
            height_m=0.0440,
            pose_world=PoseSE3(xyz=(vx, vy, vz), rpy=(0.0, 0.0, 0.0)),
            physics=UsdPhysicsBodySpec(
                mass_kg=0.0085,
                static_friction=0.58,
                dynamic_friction=0.48,
                restitution=0.05,
            ),
            material=mat_vial,
            is_obstacle_for_planning=(slot_idx != 0),
            liquid_id=vial_liquid_id,
            fill_fraction=float(vial_fill_fraction),
            inner_bore_radius_m=0.0072,
            inner_bore_depth_m=0.0400,
            max_volume_ul=6500.0,
        )

    return world


# ===========================================================================
# Step 3A: Closed-Loop Stack-in-the-Loop (SIL) Microduck Arrival & Handoff
# ===========================================================================


VIAL_SLOSH_SPEC = LabwareSloshSpec(
    labware_id="screw_cap_sample_vial",
    label="6.5 mL Wide-Mouth Screw-Cap Sample Vial (R_bore=7.20 mm, H=40.0 mm)",
    rows=1,
    cols=1,
    well_radius_m=0.00720,
    well_depth_m=0.04000,
    pitch_m=0.0,
    corner_offsets_xyz=((0.0, 0.0, 0.0),),
)


@dataclass(frozen=True)
class SILHandoffConfig:
    """Configuration for closed-loop Microduck-to-Arm Handoff & Bimanual Pipette SIL simulation."""

    target_well: str = "B3"
    transfer_volume_ul: float = 120.0
    vial_fill_fraction: float = 0.68
    vial_liquid_id: str = "water"
    shaper_kind: ShaperKind = "ZVD"
    enable_obstacle_arch: bool = True
    transit_speed_scale: float = 1.0
    min_required_clearance_mm: float = MIN_REQUIRED_CLEARANCE_MM
    max_slosh_headspace_ratio: float = 0.65
    dt_s: float = 0.02
    seed: int = 42


@dataclass(frozen=True)
class SILTimestepRecord:
    """Per-step closed-loop telemetry logged during Stack-in-the-Loop execution."""

    step_index: int
    timestamp_s: float
    phase: str
    active_arm: Literal["none", "left_arm", "right_arm"]
    q_left: tuple[float, ...]
    q_right: tuple[float, ...]
    left_ee_pose: PoseSE3
    right_ee_pose: PoseSE3
    microduck_pose: PoseSE3
    vial_pose: PoseSE3
    left_gripper_closed: float
    right_plunger_norm: float
    left_wrench_6d: tuple[float, float, float, float, float, float]
    right_wrench_6d: tuple[float, float, float, float, float, float]
    obstacle_clearance_mm: float
    inter_arm_clearance_mm: float
    vial_volume_ul: float
    plate_well_volume_ul: float


@dataclass(frozen=True)
class SILHandoffReport:
    """End-to-end Stack-in-the-Loop certificate covering kinematics, clearance, F/T & Bessel slosh."""

    passed: bool
    config: SILHandoffConfig
    dock_position_error_mm: float
    fiducial_registration_rmse_mm: float
    min_obstacle_clearance_mm: float
    min_inter_arm_clearance_mm: float
    clearance_ok: bool
    joint_limits_ok: bool
    bond_number: float
    slosh_model_status: str
    bessel_omega_11_rad_s: float
    stokes_damping_ratio: float
    courier_slosh_eta_ratio: float
    handoff_slosh_eval: NonlinearSloshEval
    slosh_ok: bool
    volume_conserved: bool
    initial_total_volume_ul: float
    final_total_volume_ul: float
    peak_grasp_fz_n: float
    peak_tip_mount_fz_n: float
    total_duration_s: float
    records: tuple[SILTimestepRecord, ...]


def _inter_arm_min_clearance_m(
    left_arm: UR5eArm,
    q_left: np.ndarray,
    right_arm: UR5eArm,
    q_right: np.ndarray,
    *,
    left_tip_m: float = 0.0,
    right_tip_m: float = 0.0,
) -> float:
    """Compute exact minimum 3D capsule-to-capsule clearance (meters) between `left_arm` and `right_arm`."""
    p0_l, p1_l, r_l = left_arm.link_capsules(q_left, attached_tip_length_m=left_tip_m)
    p0_r, p1_r, r_r = right_arm.link_capsules(
        q_right, attached_tip_length_m=right_tip_m
    )
    # Pairwise (L_left, L_right) segment-segment distances
    a0 = np.broadcast_to(p0_l[:, None, :], (p0_l.shape[0], p0_r.shape[0], 3))
    a1 = np.broadcast_to(p1_l[:, None, :], (p1_l.shape[0], p1_r.shape[0], 3))
    b0 = np.broadcast_to(p0_r[None, :, :], (p0_l.shape[0], p0_r.shape[0], 3))
    b1 = np.broadcast_to(p1_r[None, :, :], (p1_l.shape[0], p1_r.shape[0], 3))
    dists = batch_segment_segment_distance_3d(a0, a1, b0, b1)
    rad_sum = r_l[:, None] + r_r[None, :]
    return (
        float(np.max([0.0, float(np.min(dists - rad_sum))]))
        if dists.size > 0
        else float("inf")
    )


def _solve_waypoint_chain_ik(
    arm: UR5eArm,
    poses: Sequence[PoseSE3],
    *,
    q_start: np.ndarray,
    attached_tip_length_m: float = 0.0,
) -> list[np.ndarray]:
    """Solve sequentially seeded PoE DLS IK across `poses`, verifying strict joint-limit compliance."""
    qs: list[np.ndarray] = [np.asarray(q_start, dtype=np.float64).copy()]
    prev_q = qs[0]
    for idx, pose in enumerate(poses):
        res = arm.dls_ik(
            pose, q_seed=prev_q, attached_tip_length_m=attached_tip_length_m
        )
        if not res.success or not arm.within_joint_limits(res.q):
            raise RuntimeError(
                f"{arm.name} IK failed at waypoint {idx} xyz={pose.xyz}: "
                f"pos_err={res.pos_error_m:.6f} m, rot_err={res.rot_error_rad:.6f} rad"
            )
        qs.append(arm.clamp_joints(res.q, eps=1e-5))
        prev_q = qs[-1]
    return qs


def _compile_joint_segment_c3(
    arm: UR5eArm,
    waypoints_q: Sequence[np.ndarray],
    *,
    dt_s: float,
    speed_scale: float = 1.0,
    shaper_kind: ShaperKind = "none",
    omega_n_rad_s: float = 25.0,
    damping_ratio: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compile a C3-blended TOPP-RA joint trajectory with optional `ZV`/`ZVD`/`EI` path-space shaping."""
    pts = [np.asarray(q, dtype=np.float64) for q in waypoints_q]
    # Remove consecutive near-duplicates
    filtered: list[np.ndarray] = [pts[0]]
    for q in pts[1:]:
        if float(np.linalg.norm(q - filtered[-1])) > 1e-6:
            filtered.append(q)
    if len(filtered) == 1:
        t_hold = np.array([0.0, dt_s], dtype=np.float64)
        q_hold = np.vstack([filtered[0], filtered[0]])
        z_hold = np.zeros_like(q_hold)
        return t_hold, q_hold, z_hold, z_hold

    eff_scale = max(0.05, float(speed_scale))
    traj = parameterize_toppra(
        filtered,
        qd_max=arm.qd_max * min(3.20, 0.42 * eff_scale),
        qdd_max=arm.qdd_max * min(4.80, 0.28 * eff_scale),
        dt_s=float(dt_s),
    )

    if shaper_kind != "none":
        shaper = design_input_shaper(shaper_kind, omega_n_rad_s, damping_ratio)
        traj = shape_toppra_trajectory(traj, shaper)

    return traj.t, traj.q, traj.qd, traj.qdd


def run_microduck_bimanual_handoff_sil(
    world: SimReadyWetLabWorld | None = None,
    config: SILHandoffConfig | None = None,
) -> SILHandoffReport:
    """Run closed-loop SIL simulation of Microduck arrival, vial handoff & slosh-safe bimanual transfer."""
    cfg = SILHandoffConfig() if config is None else config
    sim_world = (
        build_isaac_simready_world(
            vial_fill_fraction=cfg.vial_fill_fraction,
            vial_liquid_id=cfg.vial_liquid_id,
        )
        if world is None
        else world
    )
    rng = np.random.default_rng(cfg.seed)

    liquid = LIQUID_CATALOG[cfg.vial_liquid_id]
    R_bore = VIAL_SLOSH_SPEC.well_radius_m
    H_bore = VIAL_SLOSH_SPEC.well_depth_m
    h_fill = float(cfg.vial_fill_fraction) * H_bore
    bo_val = float(
        slosh_bond_number(
            R_bore,
            surface_tension_n_m=liquid.surface_tension_n_m,
            density_kg_m3=liquid.density_kg_m3,
        )
    )
    slosh_status = (
        "IN_GRAVITY_REGIME"
        if bo_val >= MIN_GRAVITY_SLOSH_BOND_NUMBER
        else "SLOSH_MODEL_OUT_OF_RANGE"
    )
    omega_11 = compute_bessel_slosh_omega(
        R_bore,
        h_fill,
        surface_tension_n_m=liquid.surface_tension_n_m,
        density_kg_m3=liquid.density_kg_m3,
    )
    zeta, _, _ = compute_viscous_slosh_damping(
        liquid.kinematic_viscosity_m2_s,
        R_bore,
        h_fill,
        omega_11=omega_11,
        surface_film_factor=liquid.surface_film_factor,
    )

    vial_asset = sim_world.assets["screw_cap_sample_vial"]
    init_vial_ul = float(cfg.vial_fill_fraction) * float(vial_asset.max_volume_ul)
    init_plate_ul = 0.0
    cur_vial_ul = init_vial_ul
    cur_plate_ul = init_plate_ul

    left_ft = WrenchSensor(sim_world.bimanual.ft_sensors[0].wrench_spec, rng)
    right_ft = WrenchSensor(sim_world.bimanual.ft_sensors[1].wrench_spec, rng)

    records: list[SILTimestepRecord] = []
    dt = float(cfg.dt_s)
    t_cursor = 0.0

    # Safe idle/home postures for both arms
    left_park_pose = PoseSE3(xyz=(-0.360, -0.020, 0.290), rpy=(0.0, 0.0, 0.0))
    right_park_pose = PoseSE3(xyz=(+0.360, -0.020, 0.290), rpy=(0.0, 0.0, 0.0))
    q_left_cur = _solve_waypoint_chain_ik(
        sim_world.left_arm, [left_park_pose], q_start=sim_world.left_arm.home_q
    )[-1]
    q_right_cur = _solve_waypoint_chain_ik(
        sim_world.right_arm, [right_park_pose], q_start=sim_world.right_arm.home_q
    )[-1]

    # -----------------------------------------------------------------------
    # Phase 1: Microduck Courier Arrival, Slosh-Safe Braking & Fiducial Lock
    # -----------------------------------------------------------------------
    dock_goal = sim_world.microduck_dock_pose
    approach_start = np.array(
        [dock_goal.xyz[0] - 0.16, dock_goal.xyz[1] + 0.14, 0.0], dtype=np.float64
    )
    approach_end = np.asarray(dock_goal.xyz, dtype=np.float64)
    n_dock = max(16, round(0.90 / dt))
    t_dock = np.arange(n_dock, dtype=np.float64) * dt
    tau = np.linspace(0.0, 1.0, n_dock)
    # C2 minimum-jerk profile s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5
    s_mj = 10.0 * (tau**3) - 15.0 * (tau**4) + 6.0 * (tau**5)
    sdd_mj = (60.0 * tau - 180.0 * (tau**2) + 120.0 * (tau**3)) / (
        max(t_dock[-1], dt) ** 2
    )
    delta_xy = approach_end - approach_start
    courier_acc = np.zeros((n_dock, 1, 3), dtype=np.float64)
    courier_acc[:, 0, :2] = sdd_mj[:, None] * delta_xy[None, :2]
    courier_slosh = simulate_nonlinear_bessel_slosh(
        courier_acc,
        dt,
        well_radius_m=R_bore,
        well_depth_m=H_bore,
        fill_height_m=h_fill,
        liquid=liquid,
        include_capillary_dispersion=True,
        ringdown_time_s=0.25,
    )

    scene_phase1 = sim_world.to_bench_scene_3d(include_microduck_body=False)
    for k in range(n_dock):
        p_md = approach_start + float(s_mj[k]) * delta_xy
        md_pose = PoseSE3(xyz=(float(p_md[0]), float(p_md[1]), 0.0), rpy=dock_goal.rpy)
        vx, vy, vz = sim_world.vial_backpack_slot_world_xyz(0, microduck_pose=md_pose)
        v_pose = PoseSE3(xyz=(vx, vy, vz), rpy=(0.0, 0.0, 0.0))

        cl_l = float(
            batch_min_clearance_se3(
                q_left_cur[None, :], sim_world.left_arm, scene_phase1
            )[0]
        )
        cl_r = float(
            batch_min_clearance_se3(
                q_right_cur[None, :], sim_world.right_arm, scene_phase1
            )[0]
        )
        cl_inter = _inter_arm_min_clearance_m(
            sim_world.left_arm, q_left_cur, sim_world.right_arm, q_right_cur
        )

        cw_zero = ContactWrench3D(
            force_xyz_n=np.zeros(3, dtype=np.float64),
            moment_xyz_nm=np.zeros(3, dtype=np.float64),
            contact_state="free",
            jammed=False,
            wedged=False,
        )
        wl = left_ft.observe(cw_zero)
        wr = right_ft.observe(cw_zero)

        records.append(
            SILTimestepRecord(
                step_index=len(records),
                timestamp_s=round(t_cursor, 6),
                phase="microduck_dock_approach",
                active_arm="none",
                q_left=tuple(float(v) for v in q_left_cur),
                q_right=tuple(float(v) for v in q_right_cur),
                left_ee_pose=sim_world.left_arm.fk(q_left_cur),
                right_ee_pose=sim_world.right_arm.fk(q_right_cur),
                microduck_pose=md_pose,
                vial_pose=v_pose,
                left_gripper_closed=0.0,
                right_plunger_norm=0.0,
                left_wrench_6d=(
                    float(wl.force_xyz_n[0]),
                    float(wl.force_xyz_n[1]),
                    float(wl.force_xyz_n[2]),
                    float(wl.moment_xyz_nm[0]),
                    float(wl.moment_xyz_nm[1]),
                    float(wl.moment_xyz_nm[2]),
                ),
                right_wrench_6d=(
                    float(wr.force_xyz_n[0]),
                    float(wr.force_xyz_n[1]),
                    float(wr.force_xyz_n[2]),
                    float(wr.moment_xyz_nm[0]),
                    float(wr.moment_xyz_nm[1]),
                    float(wr.moment_xyz_nm[2]),
                ),
                obstacle_clearance_mm=1000.0 * min(cl_l, cl_r),
                inter_arm_clearance_mm=1000.0 * cl_inter,
                vial_volume_ul=cur_vial_ul,
                plate_well_volume_ul=cur_plate_ul,
            )
        )
        t_cursor += dt

    docked_pose = records[-1].microduck_pose
    dock_err_mm = 1000.0 * float(
        np.linalg.norm(np.asarray(docked_pose.xyz) - np.asarray(dock_goal.xyz))
    )

    # Eye-in-hand RGB-D fiducial observation -> Kabsch-Umeyama SE(3) registration
    local_fids = np.array(
        [
            [+0.034, -0.034, 0.121],
            [+0.034, +0.034, 0.121],
            [-0.034, +0.034, 0.121],
            [-0.034, -0.034, 0.121],
        ],
        dtype=np.float64,
    )
    true_fids = sim_world.backpack_fiducials_world(microduck_pose=docked_pose)
    meas_fids = true_fids + rng.normal(0.0, 0.00015, size=true_fids.shape)
    fid_reg = kabsch_umeyama_se3(local_fids, meas_fids, allow_scale=False)
    est_slot0 = fid_reg.transform_points_m(
        np.array([[0.015, -0.015, 0.132]], dtype=np.float64)
    )[0]
    fid_rmse_mm = float(fid_reg.rms_error_mm)

    # -----------------------------------------------------------------------
    # Phase 2: Left-Arm Slosh-Safe SE(3) Vial Extraction & Obstacle-Arch Place
    # -----------------------------------------------------------------------
    # Held vial protrudes 44 mm below left_arm flange (-z_tool) when grasped around its upper collar
    held_vial_tip_len_m = 0.044
    grasp_flange_z = (
        float(est_slot0[2]) + 0.021 + held_vial_tip_len_m
    )  # ~0.197 m (clears 0.120 m backpack by 33 mm!)
    hx, hy = sim_world.handoff_station_xy
    place_flange_z = (
        0.018 + 0.021 + held_vial_tip_len_m
    )  # ~0.083 m -> vial bottom at 0.018 m socket top

    # Approach & grasp (unloaded)
    pre_grasp = PoseSE3(
        xyz=(float(est_slot0[0]), float(est_slot0[1]), 0.275), rpy=(0.0, 0.0, 0.0)
    )
    at_grasp = PoseSE3(
        xyz=(float(est_slot0[0]), float(est_slot0[1]), grasp_flange_z),
        rpy=(0.0, 0.0, 0.0),
    )
    q_approach_wps = _solve_waypoint_chain_ik(
        sim_world.left_arm, [pre_grasp, at_grasp], q_start=q_left_cur
    )
    _, q_app, _, _ = _compile_joint_segment_c3(
        sim_world.left_arm,
        q_approach_wps,
        dt_s=dt,
        speed_scale=cfg.transit_speed_scale,
    )

    scene_unloaded = sim_world.to_bench_scene_3d(
        exclude_asset_names=("screw_cap_sample_vial",),
        attached_tip_length_m=0.0,
    )
    peak_grasp_fz = 0.0
    for k in range(q_app.shape[0]):
        qk = q_app[k]
        cl_l = float(
            batch_min_clearance_se3(qk[None, :], sim_world.left_arm, scene_unloaded)[0]
        )
        cl_r = float(
            batch_min_clearance_se3(
                q_right_cur[None, :], sim_world.right_arm, scene_unloaded
            )[0]
        )
        cl_inter = _inter_arm_min_clearance_m(
            sim_world.left_arm, qk, sim_world.right_arm, q_right_cur
        )
        closing = 1.0 if k >= q_app.shape[0] - 2 else 0.0
        fz_true = 5.40 if closing > 0.5 else 0.0
        cw_l = left_ft.observe(
            ContactWrench3D(
                force_xyz_n=np.array([0.0, 0.0, fz_true], dtype=np.float64),
                moment_xyz_nm=np.zeros(3, dtype=np.float64),
                contact_state="bore_one_point" if closing > 0.5 else "free",
                jammed=False,
                wedged=False,
            )
        )
        peak_grasp_fz = max(peak_grasp_fz, abs(float(cw_l.force_xyz_n[2])))
        cw_r = right_ft.observe(
            ContactWrench3D(
                force_xyz_n=np.zeros(3, dtype=np.float64),
                moment_xyz_nm=np.zeros(3, dtype=np.float64),
                contact_state="free",
                jammed=False,
                wedged=False,
            )
        )
        records.append(
            SILTimestepRecord(
                step_index=len(records),
                timestamp_s=round(t_cursor, 6),
                phase="left_arm_grasp_vial",
                active_arm="left_arm",
                q_left=tuple(float(v) for v in qk),
                q_right=tuple(float(v) for v in q_right_cur),
                left_ee_pose=sim_world.left_arm.fk(qk),
                right_ee_pose=sim_world.right_arm.fk(q_right_cur),
                microduck_pose=docked_pose,
                vial_pose=PoseSE3(
                    xyz=(float(est_slot0[0]), float(est_slot0[1]), float(est_slot0[2])),
                    rpy=(0.0, 0.0, 0.0),
                ),
                left_gripper_closed=closing,
                right_plunger_norm=0.0,
                left_wrench_6d=(
                    float(cw_l.force_xyz_n[0]),
                    float(cw_l.force_xyz_n[1]),
                    float(cw_l.force_xyz_n[2]),
                    float(cw_l.moment_xyz_nm[0]),
                    float(cw_l.moment_xyz_nm[1]),
                    float(cw_l.moment_xyz_nm[2]),
                ),
                right_wrench_6d=(
                    float(cw_r.force_xyz_n[0]),
                    float(cw_r.force_xyz_n[1]),
                    float(cw_r.force_xyz_n[2]),
                    float(cw_r.moment_xyz_nm[0]),
                    float(cw_r.moment_xyz_nm[1]),
                    float(cw_r.moment_xyz_nm[2]),
                ),
                obstacle_clearance_mm=1000.0 * min(cl_l, cl_r),
                inter_arm_clearance_mm=1000.0 * cl_inter,
                vial_volume_ul=cur_vial_ul,
                plate_well_volume_ul=cur_plate_ul,
            )
        )
        t_cursor += dt
    q_left_cur = q_app[-1].copy()

    # Slosh-safe transport of liquid-filled vial over `obstacle_shield_screen` to benchtop socket
    if cfg.enable_obstacle_arch:
        carry_poses = [
            PoseSE3(
                xyz=(float(est_slot0[0]), float(est_slot0[1]), 0.285),
                rpy=(0.0, 0.0, 0.0),
            ),
            PoseSE3(xyz=(-0.215, 0.250, 0.295), rpy=(0.0, 0.0, 0.0)),
            PoseSE3(xyz=(hx, hy, 0.285), rpy=(0.0, 0.0, 0.0)),
            PoseSE3(xyz=(hx, hy, place_flange_z + 0.012), rpy=(0.0, 0.0, 0.0)),
        ]
    else:
        # Unshielded straight-line baseline cutting directly through obstacle_shield_screen (z <= 0.165 m)
        carry_poses = [
            PoseSE3(xyz=(-0.215, 0.250, 0.155), rpy=(0.0, 0.0, 0.0)),
            PoseSE3(xyz=(hx, hy, place_flange_z + 0.012), rpy=(0.0, 0.0, 0.0)),
        ]

    q_carry_wps = _solve_waypoint_chain_ik(
        sim_world.left_arm, carry_poses, q_start=q_left_cur
    )

    # Adaptive slosh-safe speed scaling when ZVD/ZV/EI shaper is active
    eff_speed = float(cfg.transit_speed_scale)
    for _attempt in range(8):
        t_c, q_c, qd_c, qdd_c = _compile_joint_segment_c3(
            sim_world.left_arm,
            q_carry_wps,
            dt_s=dt,
            speed_scale=eff_speed,
            shaper_kind=cfg.shaper_kind,
            omega_n_rad_s=omega_11,
            damping_ratio=zeta,
        )
        well_acc = sim_world.left_arm.multi_well_accelerations_3d(
            t_c,
            q_c,
            qd_c,
            qdd_c,
            well_offsets_xyz=VIAL_SLOSH_SPEC.corner_offsets_xyz,
            attached_tip_length_m=held_vial_tip_len_m,
        )
        handoff_slosh = simulate_nonlinear_bessel_slosh(
            well_acc,
            dt,
            well_radius_m=R_bore,
            well_depth_m=H_bore,
            fill_height_m=h_fill,
            liquid=liquid,
            include_capillary_dispersion=True,
            ringdown_time_s=0.35,
        )
        if (
            cfg.shaper_kind == "none"
            or handoff_slosh.eta_over_headspace <= cfg.max_slosh_headspace_ratio
        ):
            break
        eff_speed *= 0.72

    # Exclude source backpack vials and target receiving socket collar during held-vial placement
    scene_carry = sim_world.to_bench_scene_3d(
        exclude_asset_names=(
            "screw_cap_sample_vial",
            "screw_cap_sample_vial_1",
            "screw_cap_sample_vial_2",
            "screw_cap_sample_vial_3",
            "vial_handoff_rack",
        ),
        attached_tip_length_m=held_vial_tip_len_m,
    )
    vial_mass_kg = vial_asset.total_mass_kg
    for k in range(q_c.shape[0]):
        qk = q_c[k]
        ee_pose = sim_world.left_arm.fk(qk)
        v_center = ee_pose.tip_position(attached_tip_length_m=0.023)
        v_pose = PoseSE3(
            xyz=(float(v_center[0]), float(v_center[1]), float(v_center[2])),
            rpy=ee_pose.rpy,
        )

        cl_l = float(
            batch_min_clearance_se3(
                qk[None, :],
                sim_world.left_arm,
                scene_carry,
                attached_tip_length_m=held_vial_tip_len_m,
            )[0]
        )
        cl_r = float(
            batch_min_clearance_se3(
                q_right_cur[None, :],
                sim_world.right_arm,
                scene_carry,
                attached_tip_length_m=0.0,
            )[0]
        )
        cl_inter = _inter_arm_min_clearance_m(
            sim_world.left_arm,
            qk,
            sim_world.right_arm,
            q_right_cur,
            left_tip_m=held_vial_tip_len_m,
        )

        # Wrist 6-axis F/T sensor measures held vial gravity + 3D inertial acceleration load
        acc_k = well_acc[k, 0]
        f_payload = -vial_mass_kg * (
            acc_k + np.array([0.0, 0.0, GRAVITY_M_S2], dtype=np.float64)
        )
        m_payload = np.cross(np.array([0.0, 0.0, -0.023], dtype=np.float64), f_payload)
        cw_l = left_ft.observe(
            ContactWrench3D(
                force_xyz_n=f_payload,
                moment_xyz_nm=m_payload,
                contact_state="bore_one_point",
                jammed=False,
                wedged=False,
            )
        )
        cw_r = right_ft.observe(
            ContactWrench3D(
                force_xyz_n=np.zeros(3, dtype=np.float64),
                moment_xyz_nm=np.zeros(3, dtype=np.float64),
                contact_state="free",
                jammed=False,
                wedged=False,
            )
        )

        records.append(
            SILTimestepRecord(
                step_index=len(records),
                timestamp_s=round(t_cursor, 6),
                phase="left_arm_vial_handoff",
                active_arm="left_arm",
                q_left=tuple(float(v) for v in qk),
                q_right=tuple(float(v) for v in q_right_cur),
                left_ee_pose=ee_pose,
                right_ee_pose=sim_world.right_arm.fk(q_right_cur),
                microduck_pose=docked_pose,
                vial_pose=v_pose,
                left_gripper_closed=1.0,
                right_plunger_norm=0.0,
                left_wrench_6d=(
                    float(cw_l.force_xyz_n[0]),
                    float(cw_l.force_xyz_n[1]),
                    float(cw_l.force_xyz_n[2]),
                    float(cw_l.moment_xyz_nm[0]),
                    float(cw_l.moment_xyz_nm[1]),
                    float(cw_l.moment_xyz_nm[2]),
                ),
                right_wrench_6d=(
                    float(cw_r.force_xyz_n[0]),
                    float(cw_r.force_xyz_n[1]),
                    float(cw_r.force_xyz_n[2]),
                    float(cw_r.moment_xyz_nm[0]),
                    float(cw_r.moment_xyz_nm[1]),
                    float(cw_r.moment_xyz_nm[2]),
                ),
                obstacle_clearance_mm=1000.0 * min(cl_l, cl_r),
                inter_arm_clearance_mm=1000.0 * cl_inter,
                vial_volume_ul=cur_vial_ul,
                plate_well_volume_ul=cur_plate_ul,
            )
        )
        t_cursor += dt
    q_left_cur = q_c[-1].copy()

    placed_vial_pose = PoseSE3(xyz=(hx, hy, 0.039), rpy=(0.0, 0.0, 0.0))

    # Left arm releases vial and retreats to clear standby park
    retract_poses = [
        PoseSE3(xyz=(hx, hy, 0.250), rpy=(0.0, 0.0, 0.0)),
        left_park_pose,
    ]
    q_ret_wps = _solve_waypoint_chain_ik(
        sim_world.left_arm, retract_poses, q_start=q_left_cur
    )
    _, q_ret, _, _ = _compile_joint_segment_c3(
        sim_world.left_arm, q_ret_wps, dt_s=dt, speed_scale=1.0
    )
    for k in range(q_ret.shape[0]):
        qk = q_ret[k]
        cl_l = float(
            batch_min_clearance_se3(qk[None, :], sim_world.left_arm, scene_unloaded)[0]
        )
        cl_r = float(
            batch_min_clearance_se3(
                q_right_cur[None, :], sim_world.right_arm, scene_unloaded
            )[0]
        )
        cl_inter = _inter_arm_min_clearance_m(
            sim_world.left_arm, qk, sim_world.right_arm, q_right_cur
        )
        cw_l = left_ft.observe(
            ContactWrench3D(
                force_xyz_n=np.zeros(3, dtype=np.float64),
                moment_xyz_nm=np.zeros(3, dtype=np.float64),
                contact_state="free",
                jammed=False,
                wedged=False,
            )
        )
        cw_r = right_ft.observe(
            ContactWrench3D(
                force_xyz_n=np.zeros(3, dtype=np.float64),
                moment_xyz_nm=np.zeros(3, dtype=np.float64),
                contact_state="free",
                jammed=False,
                wedged=False,
            )
        )
        records.append(
            SILTimestepRecord(
                step_index=len(records),
                timestamp_s=round(t_cursor, 6),
                phase="left_arm_release_retract",
                active_arm="left_arm",
                q_left=tuple(float(v) for v in qk),
                q_right=tuple(float(v) for v in q_right_cur),
                left_ee_pose=sim_world.left_arm.fk(qk),
                right_ee_pose=sim_world.right_arm.fk(q_right_cur),
                microduck_pose=docked_pose,
                vial_pose=placed_vial_pose,
                left_gripper_closed=0.0,
                right_plunger_norm=0.0,
                left_wrench_6d=(
                    float(cw_l.force_xyz_n[0]),
                    float(cw_l.force_xyz_n[1]),
                    float(cw_l.force_xyz_n[2]),
                    float(cw_l.moment_xyz_nm[0]),
                    float(cw_l.moment_xyz_nm[1]),
                    float(cw_l.moment_xyz_nm[2]),
                ),
                right_wrench_6d=(
                    float(cw_r.force_xyz_n[0]),
                    float(cw_r.force_xyz_n[1]),
                    float(cw_r.force_xyz_n[2]),
                    float(cw_r.moment_xyz_nm[0]),
                    float(cw_r.moment_xyz_nm[1]),
                    float(cw_r.moment_xyz_nm[2]),
                ),
                obstacle_clearance_mm=1000.0 * min(cl_l, cl_r),
                inter_arm_clearance_mm=1000.0 * cl_inter,
                vial_volume_ul=cur_vial_ul,
                plate_well_volume_ul=cur_plate_ul,
            )
        )
        t_cursor += dt
    q_left_cur = q_ret[-1].copy()

    # -----------------------------------------------------------------------
    # Phase 3: Right-Arm P300 Tip Pickup, Vial Aspiration & 96-Well Dispense
    # -----------------------------------------------------------------------
    tip_xy = sim_world.tip_rack_geometry.well_xy("A1")
    well_xy = sim_world.plate_geometry.well_xy(cfg.target_well)
    mounted_tip_len_m = 0.052

    right_poses = [
        PoseSE3(xyz=(float(tip_xy[0]), float(tip_xy[1]), 0.250), rpy=(0.0, 0.0, 0.0)),
        PoseSE3(xyz=(float(tip_xy[0]), float(tip_xy[1]), 0.145), rpy=(0.0, 0.0, 0.0)),
        PoseSE3(xyz=(float(tip_xy[0]), float(tip_xy[1]), 0.265), rpy=(0.0, 0.0, 0.0)),
        PoseSE3(xyz=(hx, hy, 0.265), rpy=(0.0, 0.0, 0.0)),
        PoseSE3(xyz=(hx, hy, 0.140), rpy=(0.0, 0.0, 0.0)),
        PoseSE3(xyz=(hx, hy, 0.265), rpy=(0.0, 0.0, 0.0)),
        PoseSE3(xyz=(float(well_xy[0]), float(well_xy[1]), 0.265), rpy=(0.0, 0.0, 0.0)),
        PoseSE3(xyz=(float(well_xy[0]), float(well_xy[1]), 0.115), rpy=(0.0, 0.0, 0.0)),
        PoseSE3(xyz=(float(well_xy[0]), float(well_xy[1]), 0.265), rpy=(0.0, 0.0, 0.0)),
    ]
    q_right_wps = _solve_waypoint_chain_ik(
        sim_world.right_arm, right_poses, q_start=q_right_cur
    )
    _, q_pip, _, _ = _compile_joint_segment_c3(
        sim_world.right_arm, q_right_wps, dt_s=dt, speed_scale=1.0
    )

    # Exclude target bores during intentional vertical pipette insertion while preserving shield & centrifuge checks
    scene_pipette = sim_world.to_bench_scene_3d(
        exclude_asset_names=(
            "screw_cap_sample_vial",
            "tip_rack",
            "corning_96_wellplate",
            "vial_handoff_rack",
        ),
        attached_tip_length_m=mounted_tip_len_m,
    )

    n_p = q_pip.shape[0]
    tip_idx = round(0.18 * (n_p - 1))
    asp_idx = round(0.52 * (n_p - 1))
    disp_idx = round(0.86 * (n_p - 1))
    peak_tip_fz = 0.0

    for k in range(n_p):
        qk = q_pip[k]
        has_tip = k >= tip_idx
        eff_tip = mounted_tip_len_m if has_tip else 0.0
        if k == asp_idx:
            cur_vial_ul = max(0.0, init_vial_ul - float(cfg.transfer_volume_ul))
        elif k == disp_idx:
            cur_plate_ul = init_plate_ul + float(cfg.transfer_volume_ul)

        held_ul = (init_vial_ul - cur_vial_ul) - (cur_plate_ul - init_plate_ul)
        plunger_norm = float(np.clip(held_ul / 300.0, 0.0, 1.0))

        cl_l = float(
            batch_min_clearance_se3(
                q_left_cur[None, :],
                sim_world.left_arm,
                scene_pipette,
                attached_tip_length_m=0.0,
            )[0]
        )
        cl_r = float(
            batch_min_clearance_se3(
                qk[None, :],
                sim_world.right_arm,
                scene_pipette,
                attached_tip_length_m=eff_tip,
            )[0]
        )
        cl_inter = _inter_arm_min_clearance_m(
            sim_world.left_arm,
            q_left_cur,
            sim_world.right_arm,
            qk,
            right_tip_m=eff_tip,
        )

        fz_r = (
            6.80
            if abs(k - tip_idx) <= 1
            else (-1e-9 * held_ul * liquid.density_kg_m3 * GRAVITY_M_S2)
        )
        cw_r = right_ft.observe(
            ContactWrench3D(
                force_xyz_n=np.array([0.0, 0.0, fz_r], dtype=np.float64),
                moment_xyz_nm=np.zeros(3, dtype=np.float64),
                contact_state="bore_one_point" if abs(k - tip_idx) <= 1 else "free",
                jammed=False,
                wedged=False,
            )
        )
        peak_tip_fz = max(peak_tip_fz, abs(float(cw_r.force_xyz_n[2])))
        cw_l = left_ft.observe(
            ContactWrench3D(
                force_xyz_n=np.zeros(3, dtype=np.float64),
                moment_xyz_nm=np.zeros(3, dtype=np.float64),
                contact_state="free",
                jammed=False,
                wedged=False,
            )
        )

        records.append(
            SILTimestepRecord(
                step_index=len(records),
                timestamp_s=round(t_cursor, 6),
                phase="right_arm_pipette_transfer",
                active_arm="right_arm",
                q_left=tuple(float(v) for v in q_left_cur),
                q_right=tuple(float(v) for v in qk),
                left_ee_pose=sim_world.left_arm.fk(q_left_cur),
                right_ee_pose=sim_world.right_arm.fk(qk),
                microduck_pose=docked_pose,
                vial_pose=placed_vial_pose,
                left_gripper_closed=0.0,
                right_plunger_norm=plunger_norm,
                left_wrench_6d=(
                    float(cw_l.force_xyz_n[0]),
                    float(cw_l.force_xyz_n[1]),
                    float(cw_l.force_xyz_n[2]),
                    float(cw_l.moment_xyz_nm[0]),
                    float(cw_l.moment_xyz_nm[1]),
                    float(cw_l.moment_xyz_nm[2]),
                ),
                right_wrench_6d=(
                    float(cw_r.force_xyz_n[0]),
                    float(cw_r.force_xyz_n[1]),
                    float(cw_r.force_xyz_n[2]),
                    float(cw_r.moment_xyz_nm[0]),
                    float(cw_r.moment_xyz_nm[1]),
                    float(cw_r.moment_xyz_nm[2]),
                ),
                obstacle_clearance_mm=1000.0 * min(cl_l, cl_r),
                inter_arm_clearance_mm=1000.0 * cl_inter,
                vial_volume_ul=cur_vial_ul,
                plate_well_volume_ul=cur_plate_ul,
            )
        )
        t_cursor += dt

    all_q_left = np.array([r.q_left for r in records], dtype=np.float64)
    all_q_right = np.array([r.q_right for r in records], dtype=np.float64)
    jlim_ok = bool(
        np.all(sim_world.left_arm.batch_within_joint_limits(all_q_left))
        and np.all(sim_world.right_arm.batch_within_joint_limits(all_q_right))
    )

    min_obs_mm = float(min(r.obstacle_clearance_mm for r in records))
    min_inter_mm = float(min(r.inter_arm_clearance_mm for r in records))
    clearance_ok = bool(
        min_obs_mm >= float(cfg.min_required_clearance_mm)
        and min_inter_mm >= float(cfg.min_required_clearance_mm)
    )
    slosh_ok = bool(
        slosh_status == "IN_GRAVITY_REGIME"
        and (not courier_slosh.spilled)
        and (not handoff_slosh.spilled)
        and handoff_slosh.eta_over_headspace <= float(cfg.max_slosh_headspace_ratio)
    )
    init_tot = init_vial_ul + init_plate_ul
    final_tot = cur_vial_ul + cur_plate_ul
    vol_ok = (
        abs(final_tot - init_tot) <= 1e-6
        and abs(cur_plate_ul - float(cfg.transfer_volume_ul)) <= 1e-6
    )

    return SILHandoffReport(
        passed=bool(
            jlim_ok and clearance_ok and slosh_ok and vol_ok and dock_err_mm <= 1.0
        ),
        config=cfg,
        dock_position_error_mm=dock_err_mm,
        fiducial_registration_rmse_mm=fid_rmse_mm,
        min_obstacle_clearance_mm=min_obs_mm,
        min_inter_arm_clearance_mm=min_inter_mm,
        clearance_ok=clearance_ok,
        joint_limits_ok=jlim_ok,
        bond_number=bo_val,
        slosh_model_status=slosh_status,
        bessel_omega_11_rad_s=omega_11,
        stokes_damping_ratio=zeta,
        courier_slosh_eta_ratio=float(courier_slosh.eta_over_headspace),
        handoff_slosh_eval=handoff_slosh,
        slosh_ok=slosh_ok,
        volume_conserved=vol_ok,
        initial_total_volume_ul=init_tot,
        final_total_volume_ul=final_tot,
        peak_grasp_fz_n=peak_grasp_fz,
        peak_tip_mount_fz_n=peak_tip_fz,
        total_duration_s=float(records[-1].timestamp_s),
        records=tuple(records),
    )


# ===========================================================================
# Step 3B: Omniverse Replicator Analytical RGB-D / Seg / BBox / Pose Generator
# ===========================================================================


@dataclass(frozen=True)
class DomainRandomizationConfig:
    """Domain-randomization bounds for SimReady poses, lighting, fill mass & cameras."""

    labware_xy_jitter_m: float = 0.014
    labware_yaw_jitter_rad: float = math.radians(10.0)
    fill_fraction_range: tuple[float, float] = (0.25, 0.80)
    liquid_choices: tuple[str, ...] = ("water", "pbs_surfactant", "glycerol_50pct")
    light_intensity_range: tuple[float, float] = (0.80, 1.45)
    light_kelvin_range: tuple[float, float] = (3400.0, 6500.0)
    camera_eye_jitter_m: float = 0.045
    camera_fov_y_range_deg: tuple[float, float] = (44.0, 56.0)
    depth_noise_std_m: float = 0.0005


@dataclass(frozen=True)
class ReplicatorBBox2D:
    """Omniverse Replicator `bounding_box_2d_tight` annotation entry."""

    instance_id: int
    semantic_class_id: int
    semantic_class: str
    prim_name: str
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    visible_pixels: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "semantic_class_id": self.semantic_class_id,
            "semantic_class": self.semantic_class,
            "prim_name": self.prim_name,
            "x_min": self.x_min,
            "y_min": self.y_min,
            "x_max": self.x_max,
            "y_max": self.y_max,
            "visible_pixels": self.visible_pixels,
        }


@dataclass(frozen=True)
class ReplicatorBBox3DPose6D:
    """Omniverse Replicator `bounding_box_3d` + 6D object pose in world and camera frames."""

    instance_id: int
    semantic_class_id: int
    semantic_class: str
    prim_name: str
    extents_xyz_m: tuple[float, float, float]
    T_world_obj: np.ndarray  # (4, 4)
    T_cam_obj: np.ndarray  # (4, 4)
    quat_world_wxyz: tuple[float, float, float, float]
    quat_cam_wxyz: tuple[float, float, float, float]
    corners_world_m: np.ndarray  # (8, 3)
    corners_cam_m: np.ndarray  # (8, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "semantic_class_id": self.semantic_class_id,
            "semantic_class": self.semantic_class,
            "prim_name": self.prim_name,
            "extents_xyz_m": list(self.extents_xyz_m),
            "T_world_obj": self.T_world_obj.tolist(),
            "T_cam_obj": self.T_cam_obj.tolist(),
            "quat_world_wxyz": list(self.quat_world_wxyz),
            "quat_cam_wxyz": list(self.quat_cam_wxyz),
        }


@dataclass(frozen=True)
class ReplicatorRenderedFrame:
    """Complete Replicator multimodal frame: RGB-D, semantic/instance masks, 2D/3D BBoxes & 6D poses."""

    camera_name: str
    rgb: np.ndarray  # (H, W, 3) uint8
    depth_m: np.ndarray  # (H, W) float32
    semantic_segmentation: np.ndarray  # (H, W) int32
    instance_segmentation: np.ndarray  # (H, W) int32
    id_to_semantic: dict[int, str]
    id_to_instance: dict[int, str]
    bboxes_2d_tight: tuple[ReplicatorBBox2D, ...]
    bboxes_3d_poses_6d: tuple[ReplicatorBBox3DPose6D, ...]


def randomize_simready_world(
    base_world: SimReadyWetLabWorld,
    config: DomainRandomizationConfig,
    rng: np.random.Generator,
) -> SimReadyWetLabWorld:
    """Apply collision-checked SimReady pose, fill-mass, Kelvin lighting, and viewpoint randomization."""
    liq_id = str(
        config.liquid_choices[int(rng.integers(0, len(config.liquid_choices)))]
    )
    fill_frac = float(
        rng.uniform(config.fill_fraction_range[0], config.fill_fraction_range[1])
    )

    new_assets: dict[str, SimReadyAsset] = {}
    jitterable = {
        "corning_96_wellplate",
        "tip_rack",
        "centrifuge_bucket",
        "obstacle_shield_screen",
    }

    # Randomize labware XY/yaw while rejecting inter-asset XY AABB overlap
    placed_xy_boxes: list[tuple[float, float, float, float]] = []
    for key, asset in base_world.assets.items():
        updated = asset
        if asset.liquid_id is not None:
            updated = replace(
                updated,
                liquid_id=liq_id,
                fill_fraction=fill_frac
                if "vial" in key
                else min(0.35, fill_frac * 0.4),
            )

        if key in jitterable:
            best_pose = updated.pose_world
            for _ in range(16):
                dx = float(
                    rng.uniform(-config.labware_xy_jitter_m, config.labware_xy_jitter_m)
                )
                dy = float(
                    rng.uniform(-config.labware_xy_jitter_m, config.labware_xy_jitter_m)
                )
                dyaw = float(
                    rng.uniform(
                        -config.labware_yaw_jitter_rad, config.labware_yaw_jitter_rad
                    )
                )
                cand_pose = PoseSE3(
                    xyz=(
                        updated.pose_world.xyz[0] + dx,
                        updated.pose_world.xyz[1] + dy,
                        updated.pose_world.xyz[2],
                    ),
                    rpy=(
                        updated.pose_world.rpy[0],
                        updated.pose_world.rpy[1],
                        wrap_angle(updated.pose_world.rpy[2] + dyaw),
                    ),
                )
                cand_asset = replace(updated, pose_world=cand_pose)
                x0, y0, _, x1, y1, _ = cand_asset.world_aabb()
                pad = 0.008
                overlap = any(
                    not (
                        x1 + pad < bx0
                        or x0 - pad > bx1
                        or y1 + pad < by0
                        or y0 - pad > by1
                    )
                    for (bx0, by0, bx1, by1) in placed_xy_boxes
                )
                if not overlap:
                    best_pose = cand_pose
                    break
            updated = replace(updated, pose_world=best_pose)
            x0, y0, _, x1, y1, _ = updated.world_aabb()
            placed_xy_boxes.append((x0, y0, x1, y1))
        elif key != "wetlab_benchtop":
            x0, y0, _, x1, y1, _ = updated.world_aabb()
            placed_xy_boxes.append((x0, y0, x1, y1))

        new_assets[key] = updated

    # Sync PlateGeometry origins with randomized plate & tip_rack centers
    p_asset = new_assets["corning_96_wellplate"]
    plate_ox = (
        p_asset.pose_world.xyz[0]
        - 0.5 * (base_world.plate_geometry.cols - 1) * base_world.plate_geometry.pitch_x
    )
    plate_oy = (
        p_asset.pose_world.xyz[1]
        + 0.5 * (base_world.plate_geometry.rows - 1) * base_world.plate_geometry.pitch_y
    )
    new_plate = base_world.plate_geometry.with_origin((plate_ox, plate_oy))

    t_asset = new_assets["tip_rack"]
    tip_ox = (
        t_asset.pose_world.xyz[0]
        - 0.5
        * (base_world.tip_rack_geometry.cols - 1)
        * base_world.tip_rack_geometry.pitch_x
    )
    tip_oy = (
        t_asset.pose_world.xyz[1]
        + 0.5
        * (base_world.tip_rack_geometry.rows - 1)
        * base_world.tip_rack_geometry.pitch_y
    )
    new_tiprack = base_world.tip_rack_geometry.with_origin((tip_ox, tip_oy))

    # Randomize lighting intensity, direction & Kelvin white balance
    new_lights: list[SimReadyLightSpec] = []
    for light in base_world.lights:
        d_raw = np.asarray(light.direction_world, dtype=np.float64) + rng.uniform(
            -0.15, 0.15, size=3
        )
        d_raw[2] = min(-0.55, float(d_raw[2]))
        d_unit = d_raw / max(float(np.linalg.norm(d_raw)), 1e-9)
        new_lights.append(
            SimReadyLightSpec(
                name=light.name,
                direction_world=(float(d_unit[0]), float(d_unit[1]), float(d_unit[2])),
                intensity=float(
                    rng.uniform(
                        config.light_intensity_range[0], config.light_intensity_range[1]
                    )
                ),
                color_temp_kelvin=float(
                    rng.uniform(
                        config.light_kelvin_range[0], config.light_kelvin_range[1]
                    )
                ),
                ambient_intensity=float(rng.uniform(0.18, 0.34)),
            )
        )

    # Randomize overhead camera viewpoint & FOV
    base_eye = base_world.overhead_camera.T_world_cam[:3, 3]
    eye_j = base_eye + rng.uniform(
        -config.camera_eye_jitter_m, config.camera_eye_jitter_m, size=3
    )
    eye_j[2] = max(0.58, float(eye_j[2]))
    fov_y = float(
        rng.uniform(config.camera_fov_y_range_deg[0], config.camera_fov_y_range_deg[1])
    )
    new_cam = PinholeCameraSpec.from_look_at(
        name=base_world.overhead_camera.name,
        eye_xyz=eye_j,
        target_xyz=(-0.02, 0.22, 0.05),
        width=base_world.overhead_camera.width,
        height=base_world.overhead_camera.height,
        fov_y_deg=fov_y,
        depth_noise_std_m=config.depth_noise_std_m,
    )

    return SimReadyWetLabWorld(
        microduck=base_world.microduck,
        bimanual=base_world.bimanual,
        left_arm=base_world.left_arm,
        right_arm=base_world.right_arm,
        assets=new_assets,
        plate_geometry=new_plate,
        tip_rack_geometry=new_tiprack,
        handoff_station_xy=base_world.handoff_station_xy,
        microduck_dock_pose=base_world.microduck_dock_pose,
        lights=tuple(new_lights),
        overhead_camera=new_cam,
        microduck_q=dict(base_world.microduck_q),
        bimanual_q=dict(base_world.bimanual_q),
    )


def _ray_intersect_obb(
    eye_w: np.ndarray,
    dirs_w: np.ndarray,
    T_world_obj: np.ndarray,
    half_extents: np.ndarray,
    near_m: float,
    far_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized analytical ray-OBB intersection parameterized directly by pinhole Z-depth `t = z_cam`."""
    R = T_world_obj[:3, :3]
    p = T_world_obj[:3, 3]
    o_loc = R.T @ (eye_w - p)  # (3,)
    d_loc = dirs_w @ R  # (N, 3)

    inv_d = np.where(
        np.abs(d_loc) > 1e-12, 1.0 / np.where(np.abs(d_loc) > 1e-12, d_loc, 1.0), 1e12
    )
    t1 = (-half_extents[None, :] - o_loc[None, :]) * inv_d
    t2 = (+half_extents[None, :] - o_loc[None, :]) * inv_d

    t_min_c = np.minimum(t1, t2)
    t_max_c = np.maximum(t1, t2)
    t_enter = np.max(t_min_c, axis=-1)
    t_exit = np.min(t_max_c, axis=-1)

    hit = (t_exit >= np.maximum(t_enter, near_m)) & (t_enter <= far_m)
    t_hit = np.where(hit, np.where(t_enter >= near_m, t_enter, t_exit), np.inf)

    win_axis = np.argmax(t_min_c, axis=-1)
    n_loc = np.zeros_like(d_loc)
    idx_n = np.arange(d_loc.shape[0])
    n_loc[idx_n, win_axis] = -np.sign(d_loc[idx_n, win_axis])
    n_world = n_loc @ R.T
    return t_hit, n_world


def _ray_intersect_cylinder(
    eye_w: np.ndarray,
    dirs_w: np.ndarray,
    T_world_obj: np.ndarray,
    radius_m: float,
    height_m: float,
    near_m: float,
    far_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized analytical ray-capped-cylinder intersection parameterized by `t = z_cam`."""
    R = T_world_obj[:3, :3]
    p = T_world_obj[:3, 3]
    o = R.T @ (eye_w - p)  # (3,)
    d = dirs_w @ R  # (N, 3)
    half_h = 0.5 * float(height_m)
    rad = float(radius_m)

    n_rays = d.shape[0]
    t_best = np.full(n_rays, np.inf, dtype=np.float64)
    n_loc = np.zeros((n_rays, 3), dtype=np.float64)

    # 1. Lateral cylindrical wall x^2 + y^2 = rad^2
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    b = 2.0 * (o[0] * d[:, 0] + o[1] * d[:, 1])
    c = float(o[0] ** 2 + o[1] ** 2 - rad * rad)
    disc = b * b - 4.0 * a * c
    valid_q = (a > 1e-14) & (disc >= 0.0)
    sqrt_disc = np.sqrt(np.maximum(0.0, disc))
    safe_2a = np.where(valid_q, 2.0 * a, 1.0)

    for sign in (-1.0, +1.0):
        t_cand = (-b + sign * sqrt_disc) / safe_2a
        z_cand = o[2] + t_cand * d[:, 2]
        ok = (
            valid_q
            & (t_cand >= near_m)
            & (t_cand <= far_m)
            & (np.abs(z_cand) <= half_h)
            & (t_cand < t_best)
        )
        if np.any(ok):
            t_best = np.where(ok, t_cand, t_best)
            px = o[0] + t_cand * d[:, 0]
            py = o[1] + t_cand * d[:, 1]
            inv_r = 1.0 / max(rad, 1e-9)
            cand_n = np.stack([px * inv_r, py * inv_r, np.zeros_like(px)], axis=-1)
            n_loc = np.where(ok[:, None], cand_n, n_loc)

    # 2. Top (+half_h) & bottom (-half_h) circular caps
    valid_dz = np.abs(d[:, 2]) > 1e-12
    safe_dz = np.where(valid_dz, d[:, 2], 1.0)
    for z_cap, nz in ((+half_h, +1.0), (-half_h, -1.0)):
        t_cap = (z_cap - o[2]) / safe_dz
        xc = o[0] + t_cap * d[:, 0]
        yc = o[1] + t_cap * d[:, 1]
        ok = (
            valid_dz
            & (t_cap >= near_m)
            & (t_cap <= far_m)
            & ((xc * xc + yc * yc) <= rad * rad)
            & (t_cap < t_best)
        )
        if np.any(ok):
            t_best = np.where(ok, t_cap, t_best)
            cap_n = np.broadcast_to(
                np.array([0.0, 0.0, nz], dtype=np.float64), (n_rays, 3)
            )
            n_loc = np.where(ok[:, None], cap_n, n_loc)

    return t_best, (n_loc @ R.T)


def render_replicator_frame(
    world: SimReadyWetLabWorld,
    camera: PinholeCameraSpec | None = None,
    *,
    active_vial_pose: PoseSE3 | None = None,
    microduck_pose: PoseSE3 | None = None,
    right_ee_pose: PoseSE3 | None = None,
    rng: np.random.Generator | None = None,
) -> ReplicatorRenderedFrame:
    """Render analytical pinhole RGB-D, semantic/instance masks, tight 2D/3D BBoxes & 6D poses."""
    cam = world.overhead_camera if camera is None else camera
    H, W = cam.height, cam.width
    n_pix = H * W

    us = (np.arange(W, dtype=np.float64) + 0.5 - cam.cx) / cam.fx
    vs = (np.arange(H, dtype=np.float64) + 0.5 - cam.cy) / cam.fy
    grid_u, grid_v = np.meshgrid(us, vs)
    dirs_cam = np.stack([grid_u, grid_v, np.ones_like(grid_u)], axis=-1).reshape(
        n_pix, 3
    )

    R_wc = cam.T_world_cam[:3, :3]
    eye_w = cam.T_world_cam[:3, 3]
    # Because dirs_cam[:, 2] == 1.0, ray point eye_w + z_depth * dirs_w has exact camera Z == z_depth!
    dirs_w = dirs_cam @ R_wc.T
    view_unit_w = -dirs_w / np.maximum(
        np.linalg.norm(dirs_w, axis=-1, keepdims=True), 1e-12
    )

    T_cam_world = inverse_se3(cam.T_world_cam)

    # Assemble active renderable primitives (SimReady assets + Microduck courier chassis)
    render_items: list[SimReadyAsset] = []
    for key, asset in world.assets.items():
        cur = asset
        if key == "screw_cap_sample_vial" and active_vial_pose is not None:
            cur = replace(cur, pose_world=active_vial_pose)
        elif key == "pipette_p300" and right_ee_pose is not None:
            cur = replace(
                cur,
                pose_world=PoseSE3(
                    xyz=(
                        right_ee_pose.xyz[0],
                        right_ee_pose.xyz[1],
                        right_ee_pose.xyz[2] + 0.055,
                    ),
                    rpy=right_ee_pose.rpy,
                ),
            )
        render_items.append(cur)

    md_pose = world.microduck_dock_pose if microduck_pose is None else microduck_pose
    render_items.append(
        SimReadyAsset(
            prim_name="MicroduckCourierChassis",
            semantic_class="microduck_courier",
            instance_id=99,
            shape_kind="box",
            size_xyz_m=(0.135, 0.115, 0.120),
            pose_world=PoseSE3(
                xyz=(md_pose.xyz[0], md_pose.xyz[1], md_pose.xyz[2] + 0.060),
                rpy=md_pose.rpy,
            ),
            physics=UsdPhysicsBodySpec(mass_kg=2.40, is_dynamic=False),
            material=PBRMaterialSpec(
                "MicroduckYellowMat", (0.95, 0.78, 0.14), roughness=0.28, metallic=0.08
            ),
        )
    )

    z_opaque = np.full(n_pix, np.inf, dtype=np.float64)
    rgb_opaque = np.full((n_pix, 3), np.array([0.11, 0.13, 0.16], dtype=np.float64))
    sem_buf = np.zeros(n_pix, dtype=np.int32)
    inst_buf = np.zeros(n_pix, dtype=np.int32)

    z_trans = np.full(n_pix, np.inf, dtype=np.float64)
    rgb_trans = np.zeros((n_pix, 3), dtype=np.float64)
    alpha_trans = np.zeros(n_pix, dtype=np.float64)
    sem_trans = np.zeros(n_pix, dtype=np.int32)
    inst_trans = np.zeros(n_pix, dtype=np.int32)

    id_to_instance: dict[int, str] = {0: "background"}
    bboxes_3d: list[ReplicatorBBox3DPose6D] = []

    def _shade_pbr(
        normals_w: np.ndarray, view_w: np.ndarray, mat: PBRMaterialSpec
    ) -> np.ndarray:
        base_col = np.asarray(mat.diffuse_rgb, dtype=np.float64)[None, :]
        amb = sum(lgt.ambient_intensity for lgt in world.lights)
        color = base_col * min(0.45, amb)
        shininess = max(4.0, 2.0 / max(mat.roughness**4, 1e-3) - 2.0)
        shininess = min(shininess, 128.0)
        spec_tint = (1.0 - mat.metallic) * np.ones(
            (1, 3), dtype=np.float64
        ) + mat.metallic * base_col
        for lgt in world.lights:
            l_dir = -np.asarray(lgt.direction_world, dtype=np.float64)
            l_dir = l_dir / max(float(np.linalg.norm(l_dir)), 1e-12)
            l_rgb = np.asarray(lgt.kelvin_rgb(), dtype=np.float64)[None, :] * float(
                lgt.intensity
            )
            ndotl = np.maximum(0.0, normals_w @ l_dir)[:, None]
            half_v = view_w + l_dir[None, :]
            half_v /= np.maximum(np.linalg.norm(half_v, axis=-1, keepdims=True), 1e-12)
            ndoth = np.maximum(0.0, np.sum(normals_w * half_v, axis=-1, keepdims=True))
            spec = (0.08 + 0.65 * mat.metallic + 0.25 * (1.0 - mat.roughness)) * (
                ndoth**shininess
            )
            color = color + l_rgb * (
                base_col * (1.0 - 0.55 * mat.metallic) * ndotl
                + spec_tint * spec * (ndotl > 0.0)
            )
        return np.clip(color, 0.0, 1.0)

    for item in render_items:
        id_to_instance[item.instance_id] = item.prim_name
        T_wo = item.pose_world.homogeneous_matrix()
        if item.shape_kind == "box":
            t_hit, n_w = _ray_intersect_obb(
                eye_w, dirs_w, T_wo, item.half_extents_local, cam.near_m, cam.far_m
            )
        else:
            t_hit, n_w = _ray_intersect_cylinder(
                eye_w, dirs_w, T_wo, item.radius_m, item.height_m, cam.near_m, cam.far_m
            )

        if item.semantic_class != "wetlab_benchtop":
            T_co = T_cam_world @ T_wo
            c_world = item.obb_corners_world()
            c_cam = (c_world @ T_cam_world[:3, :3].T) + T_cam_world[:3, 3][None, :]
            ext = tuple(float(2.0 * v) for v in item.half_extents_local)
            bboxes_3d.append(
                ReplicatorBBox3DPose6D(
                    instance_id=item.instance_id,
                    semantic_class_id=item.semantic_class_id,
                    semantic_class=item.semantic_class,
                    prim_name=item.prim_name,
                    extents_xyz_m=ext,  # type: ignore[arg-type]
                    T_world_obj=T_wo,
                    T_cam_obj=T_co,
                    quat_world_wxyz=_rot_to_quat_wxyz(T_wo[:3, :3]),
                    quat_cam_wxyz=_rot_to_quat_wxyz(T_co[:3, :3]),
                    corners_world_m=c_world,
                    corners_cam_m=c_cam,
                )
            )

        hit_mask = np.isfinite(t_hit)
        if not np.any(hit_mask):
            continue

        shaded = np.zeros((n_pix, 3), dtype=np.float64)
        shaded[hit_mask] = _shade_pbr(
            n_w[hit_mask], view_unit_w[hit_mask], item.material
        )

        if item.material.opacity >= 0.75:
            closer = hit_mask & (t_hit < z_opaque)
            z_opaque = np.where(closer, t_hit, z_opaque)
            rgb_opaque = np.where(closer[:, None], shaded, rgb_opaque)
            sem_buf = np.where(closer, item.semantic_class_id, sem_buf)
            inst_buf = np.where(closer, item.instance_id, inst_buf)
        else:
            closer_t = hit_mask & (t_hit < z_trans)
            z_trans = np.where(closer_t, t_hit, z_trans)
            rgb_trans = np.where(closer_t[:, None], shaded, rgb_trans)
            alpha_trans = np.where(closer_t, float(item.material.opacity), alpha_trans)
            sem_trans = np.where(closer_t, item.semantic_class_id, sem_trans)
            inst_trans = np.where(closer_t, item.instance_id, inst_trans)

    # Composite translucent foreground surfaces (e.g. obstacle_shield_screen) over opaque background
    front_trans = z_trans < z_opaque
    a_col = alpha_trans[:, None]
    rgb_final = np.where(
        front_trans[:, None], a_col * rgb_trans + (1.0 - a_col) * rgb_opaque, rgb_opaque
    )
    z_final = np.where(front_trans, z_trans, z_opaque)
    sem_final = np.where(front_trans, sem_trans, sem_buf)
    inst_final = np.where(front_trans, inst_trans, inst_buf)

    depth_valid = np.isfinite(z_final)
    depth_out = np.where(depth_valid, z_final, float(cam.far_m)).astype(np.float32)
    if cam.depth_noise_std_m > 0.0 and rng is not None:
        noise = rng.normal(0.0, cam.depth_noise_std_m, size=depth_out.shape).astype(
            np.float32
        )
        depth_out = np.where(
            depth_valid.reshape(depth_out.shape),
            np.maximum(cam.near_m, depth_out + noise),
            depth_out,
        )

    rgb_img = np.clip(np.round(rgb_final.reshape(H, W, 3) * 255.0), 0, 255).astype(
        np.uint8
    )
    depth_img = depth_out.reshape(H, W)
    sem_img = sem_final.reshape(H, W)
    inst_img = inst_final.reshape(H, W)

    # Extract exact Replicator tight 2D bounding boxes from visible instance masks
    item_by_inst = {it.instance_id: it for it in render_items}
    bboxes_2d: list[ReplicatorBBox2D] = []
    for inst_id in sorted({int(v) for v in np.unique(inst_img)} - {0}):
        it = item_by_inst.get(inst_id)
        if it is None or it.semantic_class == "wetlab_benchtop":
            continue
        ys, xs = np.nonzero(inst_img == inst_id)
        if xs.size == 0:
            continue
        bboxes_2d.append(
            ReplicatorBBox2D(
                instance_id=inst_id,
                semantic_class_id=it.semantic_class_id,
                semantic_class=it.semantic_class,
                prim_name=it.prim_name,
                x_min=int(xs.min()),
                y_min=int(ys.min()),
                x_max=int(xs.max()),
                y_max=int(ys.max()),
                visible_pixels=int(xs.size),
            )
        )

    present_sem_ids = sorted({int(v) for v in np.unique(sem_img)})
    id_to_sem = {
        sid: SEMANTIC_ID_TO_CLASS.get(sid, "unknown") for sid in present_sem_ids
    }

    return ReplicatorRenderedFrame(
        camera_name=cam.name,
        rgb=rgb_img,
        depth_m=depth_img,
        semantic_segmentation=sem_img,
        instance_segmentation=inst_img,
        id_to_semantic=id_to_sem,
        id_to_instance=id_to_instance,
        bboxes_2d_tight=tuple(bboxes_2d),
        bboxes_3d_poses_6d=tuple(bboxes_3d),
    )


@dataclass(frozen=True)
class SyntheticVisuomotorEpisode:
    """LeRobot v2.1/v3.0 + DROID-compatible multimodal synthetic manipulation episode."""

    episode_index: int
    liquid_id: str
    vial_fill_fraction: float
    vial_total_mass_kg: float
    sil_passed: bool
    min_clearance_mm: float
    slosh_eta_over_headspace: float
    lerobot_table: LeRobotFrameTable
    overhead_rgb: np.ndarray  # (T, H, W, 3) uint8
    wrist_rgb: np.ndarray  # (T, H, W, 3) uint8
    overhead_depth_m: np.ndarray  # (T, H, W) float32
    wrist_depth_m: np.ndarray  # (T, H, W) float32
    semantic_masks: np.ndarray  # (T, H, W) int32
    instance_masks: np.ndarray  # (T, H, W) int32
    proprio_se3: np.ndarray  # (T, 7) float32 [x, y, z, rx, ry, rz, gripper]
    wrench_6d: np.ndarray  # (T, 6) float32 [Fx, Fy, Fz, Mx, My, Mz]
    delta_se3_action: (
        np.ndarray
    )  # (T, 7) float32 [dx, dy, dz, drx, dry, drz, gripper_next]
    frame_bboxes_2d: tuple[tuple[ReplicatorBBox2D, ...], ...]
    frame_poses_6d: tuple[tuple[ReplicatorBBox3DPose6D, ...], ...]

    def to_droid_lerobot_dict(self) -> dict[str, np.ndarray]:
        """Return canonical LeRobot + DROID `(obs, wrench, delta_se3_action)` tensor dictionary."""
        out = self.lerobot_table.to_dict()
        out.update(
            {
                "observation.images.overhead_rgb": self.overhead_rgb,
                "observation.images.wrist_rgb": self.wrist_rgb,
                "observation.depth.overhead_m": self.overhead_depth_m,
                "observation.depth.wrist_m": self.wrist_depth_m,
                "observation.segmentation.semantic": self.semantic_masks,
                "observation.segmentation.instance": self.instance_masks,
                "observation.proprio_se3": self.proprio_se3,
                "observation.wrench": self.wrench_6d,
                "action.delta_se3": self.delta_se3_action,
            }
        )
        return out


@dataclass(frozen=True)
class ReplicatorVisuomotorDataset:
    """Collection of domain-randomized synthetic visuomotor episodes + OpenUSD stage snapshot."""

    schema_version: str
    episodes: tuple[SyntheticVisuomotorEpisode, ...]
    sample_openusd_usda: str
    id_to_semantic: dict[int, str]


def integrate_delta_se3_step(
    pose_se3_7d: Sequence[float] | np.ndarray,
    delta_se3_7d: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Integrate a world-aligned DROID `delta_se3_action` `[dx, dy, dz, dw_x, dw_y, dw_z, g_cmd]` forward one step."""
    cur = np.asarray(pose_se3_7d, dtype=np.float64)
    act = np.asarray(delta_se3_7d, dtype=np.float64)
    p_next = cur[:3] + act[:3]
    R_cur = exp_so3(cur[3:6])
    R_next = exp_so3(act[3:6]) @ R_cur
    rotvec_next = log_so3(R_next)
    return np.array(
        [
            p_next[0],
            p_next[1],
            p_next[2],
            rotvec_next[0],
            rotvec_next[1],
            rotvec_next[2],
            act[6],
        ],
        dtype=np.float64,
    )


def generate_replicator_visuomotor_dataset(
    *,
    num_episodes: int = 3,
    frames_per_episode: int = 12,
    camera_width: int = 64,
    camera_height: int = 48,
    randomization: DomainRandomizationConfig | None = None,
    seed: int = 2026,
) -> ReplicatorVisuomotorDataset:
    """Generate domain-randomized Replicator RGB-D + Segmentation + LeRobot/DROID handoff episodes."""
    if num_episodes < 1:
        raise ValueError(f"num_episodes must be >= 1, got {num_episodes}")
    if frames_per_episode < 4:
        raise ValueError(f"frames_per_episode must be >= 4, got {frames_per_episode}")

    rng = np.random.default_rng(seed)
    dr_cfg = DomainRandomizationConfig() if randomization is None else randomization
    base_world = build_isaac_simready_world(
        camera_width=camera_width, camera_height=camera_height
    )

    wells_pool = ("A1", "B3", "C5", "D6", "E8", "F10")
    episodes: list[SyntheticVisuomotorEpisode] = []
    sample_usda = ""

    for ep_idx in range(num_episodes):
        ep_world = randomize_simready_world(base_world, dr_cfg, rng)
        if ep_idx == 0:
            sample_usda = ep_world.export_openusd_usda()

        vial_asset = ep_world.assets["screw_cap_sample_vial"]
        target_well = wells_pool[ep_idx % len(wells_pool)]
        sil_cfg = SILHandoffConfig(
            target_well=target_well,
            transfer_volume_ul=110.0 + 10.0 * (ep_idx % 3),
            vial_fill_fraction=vial_asset.fill_fraction,
            vial_liquid_id=vial_asset.liquid_id or "water",
            shaper_kind="ZVD",
            enable_obstacle_arch=True,
            seed=int(rng.integers(0, 1_000_000)),
        )
        sil_rep = run_microduck_bimanual_handoff_sil(ep_world, sil_cfg)
        if not sil_rep.passed:
            raise RuntimeError(
                f"SIL handoff failed during synthetic dataset episode {ep_idx}"
            )

        # Focus visuomotor demonstrations on the active left-arm Microduck-to-benchtop vial handoff
        handoff_recs = [
            r
            for r in sil_rep.records
            if r.phase in ("left_arm_grasp_vial", "left_arm_vial_handoff")
        ]
        sample_idxs = (
            np.linspace(0, len(handoff_recs) - 1, frames_per_episode)
            .round()
            .astype(int)
        )
        chosen = [handoff_recs[int(i)] for i in sample_idxs]

        T_len = len(chosen)
        over_rgb = np.empty((T_len, camera_height, camera_width, 3), dtype=np.uint8)
        wrist_rgb = np.empty((T_len, camera_height, camera_width, 3), dtype=np.uint8)
        over_depth = np.empty((T_len, camera_height, camera_width), dtype=np.float32)
        wrist_depth = np.empty((T_len, camera_height, camera_width), dtype=np.float32)
        sem_masks = np.empty((T_len, camera_height, camera_width), dtype=np.int32)
        inst_masks = np.empty((T_len, camera_height, camera_width), dtype=np.int32)

        q_seq = np.empty((T_len, 6), dtype=np.float64)
        grip_seq = np.empty(T_len, dtype=np.float64)
        ts_seq = np.empty(T_len, dtype=np.float64)
        wrench_seq = np.empty((T_len, 6), dtype=np.float32)
        proprio_seq = np.empty((T_len, 7), dtype=np.float64)
        ee_mats: list[np.ndarray] = []
        bboxes_ep: list[tuple[ReplicatorBBox2D, ...]] = []
        poses_ep: list[tuple[ReplicatorBBox3DPose6D, ...]] = []

        for f_i, rec in enumerate(chosen):
            q_seq[f_i] = np.asarray(rec.q_left, dtype=np.float64)
            grip_seq[f_i] = float(rec.left_gripper_closed)
            ts_seq[f_i] = float(rec.timestamp_s)
            wrench_seq[f_i] = np.asarray(rec.left_wrench_6d, dtype=np.float32)

            T_ee = rec.left_ee_pose.homogeneous_matrix()
            ee_mats.append(T_ee)
            rv = log_so3(T_ee[:3, :3])
            proprio_seq[f_i] = np.array(
                [
                    T_ee[0, 3],
                    T_ee[1, 3],
                    T_ee[2, 3],
                    rv[0],
                    rv[1],
                    rv[2],
                    rec.left_gripper_closed,
                ],
                dtype=np.float64,
            )

            over_frame = render_replicator_frame(
                ep_world,
                ep_world.overhead_camera,
                active_vial_pose=rec.vial_pose,
                microduck_pose=rec.microduck_pose,
                right_ee_pose=rec.right_ee_pose,
                rng=rng,
            )
            w_cam = make_wrist_rgbd_camera(
                T_ee,
                name="left_wrist_cam",
                width=camera_width,
                height=camera_height,
                depth_noise_std_m=dr_cfg.depth_noise_std_m,
            )
            wrist_frame = render_replicator_frame(
                ep_world,
                w_cam,
                active_vial_pose=rec.vial_pose,
                microduck_pose=rec.microduck_pose,
                right_ee_pose=rec.right_ee_pose,
                rng=rng,
            )

            over_rgb[f_i] = over_frame.rgb
            over_depth[f_i] = over_frame.depth_m
            sem_masks[f_i] = over_frame.semantic_segmentation
            inst_masks[f_i] = over_frame.instance_segmentation
            wrist_rgb[f_i] = wrist_frame.rgb
            wrist_depth[f_i] = wrist_frame.depth_m
            bboxes_ep.append(over_frame.bboxes_2d_tight)
            poses_ep.append(over_frame.bboxes_3d_poses_6d)

        delta_se3 = np.zeros((T_len, 7), dtype=np.float64)
        for f_i in range(T_len):
            nxt = min(f_i + 1, T_len - 1)
            err6 = pose_error_world(ee_mats[f_i], ee_mats[nxt])
            delta_se3[f_i, :6] = err6
            delta_se3[f_i, 6] = grip_seq[nxt]

        lerobot_tbl = trajectory_to_lerobot_tensors(
            ts_seq,
            q_seq,
            gripper_or_plunger=grip_seq,
            episode_index=ep_idx,
        )
        validate_lerobot_frame_tensors(lerobot_tbl.to_dict())

        episodes.append(
            SyntheticVisuomotorEpisode(
                episode_index=ep_idx,
                liquid_id=vial_asset.liquid_id or "water",
                vial_fill_fraction=float(vial_asset.fill_fraction),
                vial_total_mass_kg=float(vial_asset.total_mass_kg),
                sil_passed=sil_rep.passed,
                min_clearance_mm=sil_rep.min_obstacle_clearance_mm,
                slosh_eta_over_headspace=sil_rep.handoff_slosh_eval.eta_over_headspace,
                lerobot_table=lerobot_tbl,
                overhead_rgb=over_rgb,
                wrist_rgb=wrist_rgb,
                overhead_depth_m=over_depth,
                wrist_depth_m=wrist_depth,
                semantic_masks=sem_masks,
                instance_masks=inst_masks,
                proprio_se3=proprio_seq.astype(np.float32),
                wrench_6d=wrench_seq,
                delta_se3_action=delta_se3.astype(np.float32),
                frame_bboxes_2d=tuple(bboxes_ep),
                frame_poses_6d=tuple(poses_ep),
            )
        )

    return ReplicatorVisuomotorDataset(
        schema_version=ISAAC_WORLD_SCHEMA_VERSION,
        episodes=tuple(episodes),
        sample_openusd_usda=sample_usda,
        id_to_semantic=dict(SEMANTIC_ID_TO_CLASS),
    )


def export_replicator_dataset_bundle(
    dataset: ReplicatorVisuomotorDataset,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Serialize OpenUSD `#usda 1.0`, Replicator JSON metadata, and LeRobot/DROID `.npz` episodes to disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    usda_path = out / "simready_wetlab_world.usda"
    usda_path.write_text(dataset.sample_openusd_usda, encoding="utf-8")

    labels_path = out / "id_to_labels.json"
    labels_path.write_text(
        json.dumps(
            {str(k): v for k, v in sorted(dataset.id_to_semantic.items())}, indent=2
        ),
        encoding="utf-8",
    )

    annotations_meta: list[dict[str, Any]] = []
    npz_payload: dict[str, np.ndarray] = {}
    for ep in dataset.episodes:
        prefix = f"ep{ep.episode_index:03d}"
        for k, arr in ep.to_droid_lerobot_dict().items():
            npz_payload[f"{prefix}/{k}"] = arr
        annotations_meta.append(
            {
                "episode_index": ep.episode_index,
                "liquid_id": ep.liquid_id,
                "vial_fill_fraction": round(ep.vial_fill_fraction, 5),
                "vial_total_mass_kg": round(ep.vial_total_mass_kg, 6),
                "min_clearance_mm": round(ep.min_clearance_mm, 3),
                "slosh_eta_over_headspace": round(ep.slosh_eta_over_headspace, 5),
                "frame0_bboxes_2d_tight": [b.to_dict() for b in ep.frame_bboxes_2d[0]],
                "frame0_bboxes_3d_poses_6d": [
                    p.to_dict() for p in ep.frame_poses_6d[0]
                ],
            }
        )

    annot_path = out / "replicator_annotations.json"
    annot_path.write_text(json.dumps(annotations_meta, indent=2), encoding="utf-8")

    npz_path = out / "lerobot_droid_episodes.npz"
    np.savez_compressed(npz_path, **npz_payload)

    return {
        "openusd_stage": usda_path,
        "id_to_labels": labels_path,
        "replicator_annotations": annot_path,
        "lerobot_droid_npz": npz_path,
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="NVIDIA Isaac Sim SimReady Wet-Lab Microduck Handoff SIL & Replicator Data Generator"
    )
    parser.add_argument(
        "--episodes", type=int, default=2, help="Number of domain-randomized episodes"
    )
    parser.add_argument(
        "--frames", type=int, default=10, help="Visuomotor frames per episode"
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    parser.add_argument(
        "--export-dir",
        type=str,
        default="",
        help="Optional output directory for bundle export",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    world = build_isaac_simready_world()
    usda = world.export_openusd_usda()
    usd_check = validate_openusd_stage(usda)
    sil_report = run_microduck_bimanual_handoff_sil(world)
    dataset = generate_replicator_visuomotor_dataset(
        num_episodes=args.episodes,
        frames_per_episode=args.frames,
        seed=args.seed,
    )
    exported: dict[str, str] = {}
    if args.export_dir:
        paths = export_replicator_dataset_bundle(dataset, args.export_dir)
        exported = {k: str(v) for k, v in paths.items()}

    summary = {
        "schema_version": ISAAC_WORLD_SCHEMA_VERSION,
        "openusd_valid": usd_check.valid,
        "openusd_prim_count": usd_check.prim_count,
        "articulation_roots": usd_check.articulation_root_count,
        "physics_drives": usd_check.physics_drive_count,
        "semantic_classes": list(usd_check.semantic_classes_found),
        "sil_passed": sil_report.passed,
        "dock_error_mm": round(sil_report.dock_position_error_mm, 4),
        "fiducial_rmse_mm": round(sil_report.fiducial_registration_rmse_mm, 4),
        "min_obstacle_clearance_mm": round(sil_report.min_obstacle_clearance_mm, 3),
        "min_inter_arm_clearance_mm": round(sil_report.min_inter_arm_clearance_mm, 3),
        "bond_number": round(sil_report.bond_number, 4),
        "bessel_omega_11_rad_s": round(sil_report.bessel_omega_11_rad_s, 3),
        "handoff_slosh_eta_over_headspace": round(
            sil_report.handoff_slosh_eval.eta_over_headspace, 4
        ),
        "volume_conserved": sil_report.volume_conserved,
        "num_synthetic_episodes": len(dataset.episodes),
        "frames_per_episode": args.frames,
        "exported_files": exported,
    }
    print(json.dumps(summary, indent=2))
    return 0 if (usd_check.valid and sil_report.passed) else 1


__all__ = [
    "ISAAC_WORLD_SCHEMA_VERSION",
    "MIN_REQUIRED_CLEARANCE_MM",
    "REQUIRED_SIMREADY_SEMANTIC_CLASSES",
    "SEMANTIC_CLASS_TO_ID",
    "SEMANTIC_ID_TO_CLASS",
    "VIAL_SLOSH_SPEC",
    "ArticulationSpec",
    "DomainRandomizationConfig",
    "OpenUSDValidationReport",
    "PBRMaterialSpec",
    "PinholeCameraSpec",
    "ReplicatorBBox2D",
    "ReplicatorBBox3DPose6D",
    "ReplicatorRenderedFrame",
    "ReplicatorVisuomotorDataset",
    "SILHandoffConfig",
    "SILHandoffReport",
    "SILTimestepRecord",
    "SimReadyAsset",
    "SimReadyLightSpec",
    "SimReadyWetLabWorld",
    "SnapToLimitsReport",
    "SyntheticVisuomotorEpisode",
    "URDFColliderSpec",
    "URDFJointSpec",
    "URDFLinkSpec",
    "UsdPhysicsBodySpec",
    "WristCameraMountSpec",
    "WristFTSensorSpec",
    "build_bimanual_wetlab_urdf",
    "build_isaac_simready_world",
    "build_microduck_courier_urdf",
    "export_replicator_dataset_bundle",
    "generate_replicator_visuomotor_dataset",
    "integrate_delta_se3_step",
    "main",
    "make_wrist_rgbd_camera",
    "parse_urdf_articulation",
    "randomize_simready_world",
    "render_replicator_frame",
    "run_microduck_bimanual_handoff_sil",
    "validate_openusd_stage",
    "verify_and_snap_joint_limits",
]

if __name__ == "__main__":
    raise SystemExit(main())
