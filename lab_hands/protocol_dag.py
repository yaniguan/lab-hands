"""Bimanual Action-to-SE(3) Manipulation DAG Compiler, LLM Adapter & Formal Verifier.

Implements `autolab-protocol-dag/v1` for Layer L1 (`lab-hands`):
1. **Bimanual Manipulation Step DAG (`BimanualProtocolDAG`)**:
   - Models `left_arm` (`left_hand`) and `right_arm` (`right_hand`), containers (`cap_state`,
     `volume_ul`, `capacity_ul`, `liquid_id`, `zone_id`), pipettes/tips (`tip_attached`,
     `reagent_taint`), and 3D `workspace_zones` as explicit first-class DAG resources
     (`reads_resources`, `writes_resources`).
   - Synthesizes true concurrent bimanual execution wavefronts (`depth_layers`) across
     fork-join-fork synchronization barriers, transitive reduction, deterministic SHA-256
     digests, and JSON / Mermaid `flowchart TD` / Graphviz DOT exporters.
2. **LLM Non-Standard Manipulation Instruction Compiler (`LLMBimanualDAGCompiler`)**:
   - Pluggable `LLMBimanualBackend` supporting stdlib `urllib.request` HTTPS structured JSON
     calls for OpenAI (`OPENAI_API_KEY`), Gemini (`GEMINI_API_KEY`), and Anthropic
     (`ANTHROPIC_API_KEY`), custom callable hooks for deterministic offline tests, a rich
     discourse-aware natural-language bimanual parser, and a **CEGAR verifier-feedback
     repair loop** (`max_repairs=3`) with strict fail-closed rejection on vague quantities.
   - Lowers verified `BimanualProtocolDAG` nodes into **SE(3) slosh-bounded motion segments**
     via `kinematics_se3.py` (`DEFAULT_UR5E` / `DEFAULT_PANDA`, `PoseSE3`, `dls_ik`) and
     `slosh_dynamics.py` (`LIQUID_CATALOG`, Bessel `omega_11`, Stokes damping `zeta`, and
     `ZVD` input shaping).
3. **Deterministic Physical Interlock Rules + Formal Bimanual Verifier (`verify_bimanual_dag`)**:
   - Topological rank acyclicity certificate (`tau(u) < tau(v)` for all `(u, v) in E`).
   - Single-hand exclusivity & 3D collision-zone exclusivity across all causally incomparable
     node pairs, plus full Bernstein `RAW`/`WAR`/`WAW` hazard race detection.
   - Physical state invariants (`cap_open_before_pipette`, `cap_closed_before_vortex_or_centrifuge`,
     `tip_attached_before_liquid_transfer`, cross-reagent contamination guard, `[0, capacity_ul]`
     volume conservation) verified across **all topological linearizations** with explicit
     **Bernstein Confluence** equivalence checking.
   - Bessel `(1, 1)` lateral-acceleration & meniscus tilt freeboard bounds on uncapped
     liquid-bearing vessels (`volume_ul > 0` and `cap_state == "open"`).
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.request

import numpy as np

from .kinematics import PoseSE3
from .kinematics_se3 import (
    DEFAULT_PANDA,
    DEFAULT_UR5E,
    IKResultSE3,
    SerialChainSE3,
    make_panda_arm,
    make_ur5e_arm,
)
from .slosh_dynamics import (
    GRAVITY_M_S2,
    LABWARE_SLOSH_SPECS,
    LIQUID_CATALOG,
    LabwareSloshSpec,
    LiquidPhysicalSpec,
    NonlinearSloshEval,
    ShaperKind,
    build_minimum_jerk_se3_trajectory,
    compute_bessel_slosh_omega,
    compute_viscous_slosh_damping,
    design_input_shaper,
    residual_vibration_ratio,
    shape_joint_trajectory,
    simulate_nonlinear_bessel_slosh,
)
from .trajectory import slosh_bond_number


def _resolve_llm_model(model: "str | None") -> str:
    """Return the explicit model name, else ``$LLM_MODEL``; no vendor model is assumed."""
    resolved = model or os.environ.get("LLM_MODEL")
    if not resolved:
        raise ValueError(
            "No LLM model configured: pass model=... or set the LLM_MODEL environment variable."
        )
    return resolved


SCHEMA_VERSION: str = "autolab-protocol-dag/v1"

ArmId = Literal["left_arm", "right_arm"]
CapState = Literal["closed", "open"]
HazardKind = Literal["RAW", "WAR", "WAW", "CONTROL", "INTERLOCK"]
BimanualOp = Literal[
    "grasp_container",
    "release_container",
    "uncap",
    "close_cap",
    "pick_up_pipette",
    "put_down_pipette",
    "attach_tip",
    "drop_tip",
    "aspirate",
    "dispense",
    "mix",
    "move_se3",
    "transport_container",
    "vortex",
    "centrifuge",
]

VALID_BIMANUAL_OPS: Tuple[str, ...] = (
    "grasp_container",
    "release_container",
    "uncap",
    "close_cap",
    "pick_up_pipette",
    "put_down_pipette",
    "attach_tip",
    "drop_tip",
    "aspirate",
    "dispense",
    "mix",
    "move_se3",
    "transport_container",
    "vortex",
    "centrifuge",
)

# Extended labware slosh catalog pairing ANSI/SLAS microplates from slosh_dynamics.py
# with cylindrical microcentrifuge, conical Falcon, and reagent trough geometries.
LABWARE_SLOSH_CATALOG: Dict[str, LabwareSloshSpec] = {
    **LABWARE_SLOSH_SPECS,
    "tube_1_5ml": LabwareSloshSpec(
        labware_id="tube_1_5ml",
        label="1.5 mL Microcentrifuge Tube (R=5.20 mm)",
        rows=1,
        cols=1,
        well_radius_m=0.00520,
        well_depth_m=0.03800,
        pitch_m=0.0,
        corner_offsets_xyz=((0.0, 0.0, 0.0),),
    ),
    "tube_15ml": LabwareSloshSpec(
        labware_id="tube_15ml",
        label="15 mL Conical Centrifuge Tube (R=7.50 mm)",
        rows=1,
        cols=1,
        well_radius_m=0.00750,
        well_depth_m=0.11800,
        pitch_m=0.0,
        corner_offsets_xyz=((0.0, 0.0, 0.0),),
    ),
    "tube_50ml": LabwareSloshSpec(
        labware_id="tube_50ml",
        label="50 mL Conical Centrifuge Tube (R=13.80 mm)",
        rows=1,
        cols=1,
        well_radius_m=0.01380,
        well_depth_m=0.11400,
        pitch_m=0.0,
        corner_offsets_xyz=((0.0, 0.0, 0.0),),
    ),
    "reservoir": LabwareSloshSpec(
        labware_id="reservoir",
        label="12-Channel Reagent Trough (R_eff=12.0 mm)",
        rows=1,
        cols=12,
        well_radius_m=0.01200,
        well_depth_m=0.02600,
        pitch_m=0.0090,
        corner_offsets_xyz=(
            (0.0, 0.0, 0.0),
            (0.040, 0.012, 0.0),
            (-0.040, -0.012, 0.0),
        ),
    ),
}

# Canonical reachable 3D benchtop zone coordinates (meters) inside the shared workspace
# of dual UR5e and dual Franka Emika Panda cobots mounted at (0.0, +-0.24, 0.0) m.
DEFAULT_BENCH_ZONE_XYZ: Dict[str, Tuple[float, float, float]] = {
    "zone:home_left": (0.36, 0.20, 0.28),
    "zone:home_right": (0.36, -0.20, 0.28),
    "zone:tube_A": (0.42, 0.02, 0.20),
    "zone:plate_B": (0.44, -0.10, 0.20),
    "zone:pipette_rack": (0.38, -0.24, 0.22),
    "zone:tip_rack": (0.42, -0.20, 0.20),
    "zone:vortex": (0.40, 0.20, 0.20),
    "zone:centrifuge": (0.38, 0.26, 0.22),
    "zone:waste": (0.36, -0.28, 0.20),
    "zone:hotel": (0.46, 0.08, 0.22),
}

SLOSH_HEADSPACE_SAFETY_FACTOR: float = 0.70
MAX_UNCAPPED_TILT_DEG: float = 2.0


class BimanualCompilationError(ValueError):
    """Raised when bimanual DAG compilation or CEGAR repair fails closed."""


class VagueManipulationSpecError(BimanualCompilationError):
    """Raised when manipulation instructions contain ambiguous or unspecified physical quantities."""


def resolve_zone_pose_se3(
    zone_id: str,
    *,
    tool_tilt_deg: float = 0.0,
    yaw_rad: float = 0.0,
    custom_zones: Optional[Mapping[str, Tuple[float, float, float]]] = None,
) -> PoseSE3:
    """Resolve any canonical or dynamic benchtop zone ID to a reachable `PoseSE3`."""
    zid = zone_id if zone_id.startswith("zone:") else f"zone:{zone_id}"
    if custom_zones and zid in custom_zones:
        xyz = custom_zones[zid]
    elif zid in DEFAULT_BENCH_ZONE_XYZ:
        xyz = DEFAULT_BENCH_ZONE_XYZ[zid]
    else:
        # Deterministic collision-separated slot inside central shared cobot reach envelope
        digest = hashlib.sha256(zid.encode("utf-8")).digest()
        ux = digest[0] / 255.0
        uy = digest[1] / 255.0
        xyz = (round(0.40 + 0.07 * ux, 4), round(-0.12 + 0.24 * uy, 4), 0.20)
    pitch_rad = math.radians(float(tool_tilt_deg))
    return PoseSE3(xyz=(float(xyz[0]), float(xyz[1]), float(xyz[2])), rpy=(0.0, pitch_rad, float(yaw_rad)))


def resolve_liquid_spec(liquid_id: Optional[str]) -> LiquidPhysicalSpec:
    """Map reagent names or shorthand aliases onto `LIQUID_CATALOG` physical specs."""
    if not liquid_id:
        return LIQUID_CATALOG["water"]
    key = str(liquid_id).strip().lower().replace("-", "_").replace(" ", "_")
    if key in LIQUID_CATALOG:
        return LIQUID_CATALOG[key]
    if any(tok in key for tok in ("tween", "pbs", "surfactant", "triton", "lysis")):
        return LIQUID_CATALOG["pbs_surfactant"]
    if any(tok in key for tok in ("glycerol", "viscous", "peg", "dmso")):
        return LIQUID_CATALOG["glycerol_50pct"]
    return LIQUID_CATALOG["water"]


def infer_labware_kind(container_id: str, explicit_kind: Optional[str] = None) -> str:
    """Infer labware slosh geometry class from container identifier."""
    if explicit_kind and explicit_kind in LABWARE_SLOSH_CATALOG:
        return explicit_kind
    low = container_id.lower()
    if "384" in low:
        return "384_well"
    if any(tok in low for tok in ("plate", "well", "microplate", "elisa", "pcr")):
        return "96_well"
    if "50ml" in low or "50_ml" in low:
        return "tube_50ml"
    if "15ml" in low or "15_ml" in low or "falcon" in low or "conical" in low:
        return "tube_15ml"
    if any(tok in low for tok in ("reservoir", "trough")):
        return "reservoir"
    return "tube_1_5ml"


def default_container_spec(container_id: str) -> "ContainerSpec":
    """Construct physical defaults for a container referenced in natural-language instructions."""
    kind = infer_labware_kind(container_id)
    zid = f"zone:{container_id}"
    if kind in ("96_well", "384_well"):
        cap: CapState = "open"
        cap_ul = 360.0 if kind == "96_well" else 112.0
        vol_ul = 0.0
    elif kind == "reservoir":
        cap = "open"
        cap_ul = 15000.0
        vol_ul = 5000.0
    elif kind == "tube_50ml":
        cap = "closed"
        cap_ul = 50000.0
        vol_ul = 10000.0
    elif kind == "tube_15ml":
        cap = "closed"
        cap_ul = 15000.0
        vol_ul = 3000.0
    else:
        cap = "closed"
        cap_ul = 1500.0
        vol_ul = 500.0
    return ContainerSpec(
        container_id=container_id,
        labware_kind=kind,
        cap_state=cap,
        volume_ul=vol_ul,
        capacity_ul=cap_ul,
        liquid_id="water",
        zone_id=zid,
    )


# ---------------------------------------------------------------------------
# First-Class Benchtop Resources & DAG Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContainerSpec:
    """Initial physical specification of a benchtop vessel or microplate."""

    container_id: str
    labware_kind: str = "tube_1_5ml"
    cap_state: CapState = "closed"
    volume_ul: float = 500.0
    capacity_ul: float = 1500.0
    liquid_id: str = "water"
    zone_id: Optional[str] = None

    def __post_init__(self) -> None:
        if self.cap_state not in ("closed", "open"):
            raise ValueError(f"Invalid cap_state {self.cap_state!r} for {self.container_id!r}")
        if self.capacity_ul <= 0.0:
            raise ValueError(f"capacity_ul must be > 0 for {self.container_id!r}")
        if self.zone_id is None:
            object.__setattr__(self, "zone_id", f"zone:{self.container_id}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "container_id": self.container_id,
            "labware_kind": self.labware_kind,
            "cap_state": self.cap_state,
            "volume_ul": round(float(self.volume_ul), 6),
            "capacity_ul": round(float(self.capacity_ul), 6),
            "liquid_id": self.liquid_id,
            "zone_id": self.zone_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ContainerSpec":
        return cls(
            container_id=str(data["container_id"]),
            labware_kind=str(data.get("labware_kind", infer_labware_kind(str(data["container_id"])))),
            cap_state=str(data.get("cap_state", "closed")),  # type: ignore[arg-type]
            volume_ul=float(data.get("volume_ul", 0.0)),
            capacity_ul=float(data.get("capacity_ul", 1500.0)),
            liquid_id=str(data.get("liquid_id", "water")),
            zone_id=(None if data.get("zone_id") is None else str(data["zone_id"])),
        )


@dataclass(frozen=True)
class PipetteSpec:
    """Pipette tool specification for liquid-handling arms."""

    pipette_id: str = "p200"
    capacity_ul: float = 200.0
    tip_length_m: float = 0.052
    initial_arm: Optional[ArmId] = None
    tip_attached: bool = False
    reagent_taint: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pipette_id": self.pipette_id,
            "capacity_ul": round(float(self.capacity_ul), 6),
            "tip_length_m": round(float(self.tip_length_m), 6),
            "initial_arm": self.initial_arm,
            "tip_attached": bool(self.tip_attached),
            "reagent_taint": self.reagent_taint,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PipetteSpec":
        return cls(
            pipette_id=str(data.get("pipette_id", "p200")),
            capacity_ul=float(data.get("capacity_ul", 200.0)),
            tip_length_m=float(data.get("tip_length_m", 0.052)),
            initial_arm=data.get("initial_arm"),
            tip_attached=bool(data.get("tip_attached", False)),
            reagent_taint=data.get("reagent_taint"),
        )


@dataclass(frozen=True)
class BimanualNode:
    """Atomic single-hand manipulation step inside a `BimanualProtocolDAG`."""

    node_id: str
    op: str
    arm: ArmId
    duration_s: float = 1.0
    container: Optional[str] = None
    source: Optional[str] = None
    target: Optional[str] = None
    pipette_id: Optional[str] = None
    tip_id: Optional[str] = None
    volume_ul: Optional[float] = None
    liquid_id: Optional[str] = None
    mix_cycles: Optional[int] = None
    temperature_c: Optional[float] = None
    collision_zone: Optional[str] = None
    peak_lat_accel_m_s2: Optional[float] = None
    tool_tilt_deg: float = 0.0
    input_shaper: ShaperKind = "none"
    reads_resources: Tuple[str, ...] = ()
    writes_resources: Tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        norm_arm = SingleHandActuatorRule.normalize_arm(self.arm)
        object.__setattr__(self, "arm", norm_arm)
        if self.op not in VALID_BIMANUAL_OPS:
            raise ValueError(f"Unsupported bimanual op {self.op!r}; expected one of {VALID_BIMANUAL_OPS}")
        if not math.isfinite(self.duration_s) or self.duration_s <= 0.0:
            raise ValueError(f"Node {self.node_id!r} duration_s must be finite and > 0, got {self.duration_s}")
        if self.collision_zone is None:
            inferred_zone = infer_node_collision_zone(
                op=self.op,
                arm=norm_arm,
                container=self.container,
                source=self.source,
                target=self.target,
            )
            object.__setattr__(self, "collision_zone", inferred_zone)
        if not self.reads_resources and not self.writes_resources:
            r_res, w_res = compute_node_resources(self)
            object.__setattr__(self, "reads_resources", tuple(sorted(r_res)))
            object.__setattr__(self, "writes_resources", tuple(sorted(w_res)))
        else:
            object.__setattr__(self, "reads_resources", tuple(sorted(set(self.reads_resources))))
            object.__setattr__(self, "writes_resources", tuple(sorted(set(self.writes_resources))))

    def touched_containers(self) -> Tuple[str, ...]:
        out: List[str] = []
        for c in (self.container, self.source, self.target):
            if c and not c.startswith("zone:") and c not in ("waste", "hotel", "tip_rack", "pipette_rack", "vortex", "centrifuge"):
                if c not in out:
                    out.append(c)
        return tuple(out)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "node_id": self.node_id,
            "op": self.op,
            "arm": self.arm,
            "duration_s": round(float(self.duration_s), 6),
            "collision_zone": self.collision_zone,
            "tool_tilt_deg": round(float(self.tool_tilt_deg), 6),
            "input_shaper": self.input_shaper,
            "reads_resources": list(self.reads_resources),
            "writes_resources": list(self.writes_resources),
        }
        if self.container is not None:
            payload["container"] = self.container
        if self.source is not None:
            payload["source"] = self.source
        if self.target is not None:
            payload["target"] = self.target
        if self.pipette_id is not None:
            payload["pipette_id"] = self.pipette_id
        if self.tip_id is not None:
            payload["tip_id"] = self.tip_id
        if self.volume_ul is not None:
            payload["volume_ul"] = round(float(self.volume_ul), 6)
        if self.liquid_id is not None:
            payload["liquid_id"] = self.liquid_id
        if self.mix_cycles is not None:
            payload["mix_cycles"] = int(self.mix_cycles)
        if self.temperature_c is not None:
            payload["temperature_c"] = round(float(self.temperature_c), 4)
        if self.peak_lat_accel_m_s2 is not None:
            payload["peak_lat_accel_m_s2"] = round(float(self.peak_lat_accel_m_s2), 6)
        if self.description:
            payload["description"] = self.description
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BimanualNode":
        return cls(
            node_id=str(data["node_id"]),
            op=str(data["op"]),
            arm=str(data["arm"]),  # type: ignore[arg-type]
            duration_s=float(data.get("duration_s", 1.0)),
            container=data.get("container"),
            source=data.get("source"),
            target=data.get("target"),
            pipette_id=data.get("pipette_id"),
            tip_id=data.get("tip_id"),
            volume_ul=(None if data.get("volume_ul") is None else float(data["volume_ul"])),
            liquid_id=data.get("liquid_id"),
            mix_cycles=(None if data.get("mix_cycles") is None else int(data["mix_cycles"])),
            temperature_c=(None if data.get("temperature_c") is None else float(data["temperature_c"])),
            collision_zone=data.get("collision_zone"),
            peak_lat_accel_m_s2=(
                None if data.get("peak_lat_accel_m_s2") is None else float(data["peak_lat_accel_m_s2"])
            ),
            tool_tilt_deg=float(data.get("tool_tilt_deg", 0.0)),
            input_shaper=str(data.get("input_shaper", "none")),  # type: ignore[arg-type]
            reads_resources=tuple(data.get("reads_resources", ())),
            writes_resources=tuple(data.get("writes_resources", ())),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class BimanualEdge:
    """Directed causal / resource-hazard dependency edge `(source -> target)`."""

    source: str
    target: str
    hazard_kind: HazardKind = "RAW"
    resources: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "resources", tuple(sorted(set(self.resources))))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "hazard_kind": self.hazard_kind,
            "resources": list(self.resources),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BimanualEdge":
        return cls(
            source=str(data["source"]),
            target=str(data["target"]),
            hazard_kind=str(data.get("hazard_kind", "RAW")),  # type: ignore[arg-type]
            resources=tuple(data.get("resources", ())),
        )


def infer_node_collision_zone(
    *,
    op: str,
    arm: str,
    container: Optional[str],
    source: Optional[str],
    target: Optional[str],
) -> str:
    """Infer the 3D benchtop collision zone exclusively occupied during `op`."""
    if op == "pick_up_pipette" or op == "put_down_pipette":
        return "zone:pipette_rack"
    if op == "attach_tip":
        return "zone:tip_rack"
    if op == "drop_tip":
        return "zone:waste"
    if op == "vortex":
        return "zone:vortex"
    if op == "centrifuge":
        return "zone:centrifuge"
    if op == "aspirate" and source:
        return source if source.startswith("zone:") else f"zone:{source}"
    if op in ("dispense", "move_se3", "transport_container") and target:
        return target if target.startswith("zone:") else f"zone:{target}"
    if container:
        return container if container.startswith("zone:") else f"zone:{container}"
    if source:
        return source if source.startswith("zone:") else f"zone:{source}"
    if target:
        return target if target.startswith("zone:") else f"zone:{target}"
    return "zone:home_left" if arm == "left_arm" else "zone:home_right"


def compute_node_resources(node: BimanualNode) -> Tuple[Set[str], Set[str]]:
    """Compute exact first-class `(reads_resources, writes_resources)` for `node`."""
    reads: Set[str] = set()
    writes: Set[str] = {f"arm:{node.arm}"}
    if node.collision_zone:
        writes.add(node.collision_zone)

    op = node.op
    arm = node.arm
    cid = node.container
    src = node.source
    tgt = node.target
    pip = node.pipette_id or "p200"

    if op == "grasp_container":
        if cid:
            reads.add(f"container:{cid}:pose")
            writes.add(f"container:{cid}:holder")
    elif op == "release_container":
        if cid:
            reads.add(f"container:{cid}:holder")
            writes.add(f"container:{cid}:holder")
            writes.add(f"container:{cid}:pose")
    elif op == "uncap":
        if cid:
            reads.add(f"container:{cid}:holder")
            writes.add(f"container:{cid}:cap_state")
    elif op == "close_cap":
        if cid:
            reads.add(f"container:{cid}:holder")
            writes.add(f"container:{cid}:cap_state")
    elif op == "pick_up_pipette":
        writes.add(f"pipette:{pip}")
        writes.add(f"arm:{arm}:pipette")
    elif op == "put_down_pipette":
        reads.add(f"arm:{arm}:tip_state")
        writes.add(f"pipette:{pip}")
        writes.add(f"arm:{arm}:pipette")
    elif op == "attach_tip":
        reads.add(f"arm:{arm}:pipette")
        writes.add(f"arm:{arm}:tip_state")
        writes.add(f"arm:{arm}:tip_taint")
    elif op == "drop_tip":
        reads.add(f"arm:{arm}:pipette")
        reads.add(f"arm:{arm}:tip_state")
        writes.add(f"arm:{arm}:tip_state")
        writes.add(f"arm:{arm}:tip_taint")
    elif op == "aspirate":
        reads.add(f"arm:{arm}:pipette")
        reads.add(f"arm:{arm}:tip_state")
        if src:
            reads.add(f"container:{src}:cap_state")
            reads.add(f"container:{src}:volume")
            writes.add(f"container:{src}:volume")
        writes.add(f"arm:{arm}:held_liquid")
        writes.add(f"arm:{arm}:tip_taint")
    elif op == "dispense":
        reads.add(f"arm:{arm}:pipette")
        reads.add(f"arm:{arm}:tip_state")
        reads.add(f"arm:{arm}:held_liquid")
        if tgt:
            reads.add(f"container:{tgt}:cap_state")
            reads.add(f"container:{tgt}:volume")
            writes.add(f"container:{tgt}:volume")
        writes.add(f"arm:{arm}:held_liquid")
    elif op == "mix":
        target_c = cid or tgt or src
        reads.add(f"arm:{arm}:pipette")
        reads.add(f"arm:{arm}:tip_state")
        if target_c:
            reads.add(f"container:{target_c}:cap_state")
            reads.add(f"container:{target_c}:volume")
            writes.add(f"container:{target_c}:volume")
        writes.add(f"arm:{arm}:tip_taint")
    elif op in ("move_se3", "transport_container"):
        if cid:
            reads.add(f"container:{cid}:holder")
            reads.add(f"container:{cid}:cap_state")
            reads.add(f"container:{cid}:volume")
            writes.add(f"container:{cid}:pose")
    elif op in ("vortex", "centrifuge"):
        if cid:
            reads.add(f"container:{cid}:cap_state")
            reads.add(f"container:{cid}:volume")
            writes.add(f"container:{cid}:agitation")

    return reads, writes


def _compute_dag_topology(
    nodes: Sequence[BimanualNode],
    edges: Sequence[BimanualEdge],
) -> Tuple[bool, List[str], Dict[str, int], List[List[str]], float, float, float]:
    """Compute Kahn topological order, rank map, parallel wavefront `depth_layers`, and makespans."""
    node_map = {n.node_id: n for n in nodes}
    order_index_hint = {n.node_id: idx for idx, n in enumerate(nodes)}
    in_deg: Dict[str, int] = {n.node_id: 0 for n in nodes}
    adj: Dict[str, List[str]] = {n.node_id: [] for n in nodes}
    preds: Dict[str, List[str]] = {n.node_id: [] for n in nodes}

    has_invalid_or_self = False
    for e in edges:
        if e.source not in node_map or e.target not in node_map or e.source == e.target:
            has_invalid_or_self = True
            continue
        adj[e.source].append(e.target)
        preds[e.target].append(e.source)
        in_deg[e.target] += 1

    ready = sorted([nid for nid, deg in in_deg.items() if deg == 0], key=lambda k: order_index_hint[k])
    topo_order: List[str] = []
    work_deg = dict(in_deg)

    while ready:
        cur = ready.pop(0)
        topo_order.append(cur)
        for nxt in adj[cur]:
            work_deg[nxt] -= 1
            if work_deg[nxt] == 0:
                ready.append(nxt)
        ready.sort(key=lambda k: order_index_hint[k])

    is_acyclic = (not has_invalid_or_self) and (len(topo_order) == len(nodes))
    serial_makespan_s = float(sum(n.duration_s for n in nodes))

    if not is_acyclic:
        # Fallback partial metadata so cyclic graphs can still be inspected by `verify_bimanual_dag`
        fallback_rank = {n.node_id: idx for idx, n in enumerate(nodes)}
        return (
            False,
            topo_order,
            fallback_rank,
            ([list(topo_order)] if topo_order else []),
            serial_makespan_s,
            serial_makespan_s,
            1.0,
        )

    topo_rank = {nid: idx for idx, nid in enumerate(topo_order)}
    depth_of: Dict[str, int] = {}
    finish_time: Dict[str, float] = {}
    for nid in topo_order:
        if not preds[nid]:
            depth_of[nid] = 0
            finish_time[nid] = float(node_map[nid].duration_s)
        else:
            depth_of[nid] = 1 + max(depth_of[p] for p in preds[nid])
            finish_time[nid] = float(node_map[nid].duration_s) + max(finish_time[p] for p in preds[nid])

    max_depth = max(depth_of.values(), default=-1)
    depth_layers: List[List[str]] = [[] for _ in range(max_depth + 1)]
    for nid in topo_order:
        depth_layers[depth_of[nid]].append(nid)

    critical_path_s = max(finish_time.values(), default=0.0)
    speedup = (serial_makespan_s / critical_path_s) if critical_path_s > 1e-12 else 1.0
    return (
        True,
        topo_order,
        topo_rank,
        depth_layers,
        round(serial_makespan_s, 6),
        round(critical_path_s, 6),
        round(speedup, 6),
    )


@dataclass(frozen=True)
class BimanualProtocolDAG:
    """Canonical `autolab-protocol-dag/v1` bimanual manipulation step DAG."""

    protocol_id: str
    nodes: Tuple[BimanualNode, ...]
    edges: Tuple[BimanualEdge, ...]
    containers: Dict[str, ContainerSpec] = field(default_factory=dict)
    pipettes: Dict[str, PipetteSpec] = field(default_factory=dict)
    workspace_zones: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    explicit_topological_rank: Optional[Dict[str, int]] = None
    is_acyclic: bool = field(init=False)
    reads_resources: Dict[str, List[str]] = field(init=False)
    writes_resources: Dict[str, List[str]] = field(init=False)
    topological_order: List[str] = field(init=False)
    topological_rank: Dict[str, int] = field(init=False)
    depth_layers: List[List[str]] = field(init=False)
    serial_makespan_s: float = field(init=False)
    critical_path_s: float = field(init=False)
    parallelism_speedup: float = field(init=False)
    dag_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        node_ids = [n.node_id for n in self.nodes]
        if len(set(node_ids)) != len(node_ids):
            raise ValueError(f"Duplicate node_id in BimanualProtocolDAG: {node_ids}")

        # Populate default container & pipette specs for any referenced entities
        containers_map = dict(self.containers)
        for n in self.nodes:
            for cid in n.touched_containers():
                if cid not in containers_map:
                    containers_map[cid] = default_container_spec(cid)
        pipettes_map = dict(self.pipettes)
        for n in self.nodes:
            if n.pipette_id and n.pipette_id not in pipettes_map:
                cap = 1000.0 if "1000" in n.pipette_id else (20.0 if "20" in n.pipette_id and "200" not in n.pipette_id else 200.0)
                pipettes_map[n.pipette_id] = PipetteSpec(pipette_id=n.pipette_id, capacity_ul=cap)
        if not pipettes_map:
            pipettes_map["p200"] = PipetteSpec(pipette_id="p200", capacity_ul=200.0)

        zones_map = dict(DEFAULT_BENCH_ZONE_XYZ)
        zones_map.update(self.workspace_zones)
        for cspec in containers_map.values():
            if cspec.zone_id and cspec.zone_id not in zones_map:
                pose = resolve_zone_pose_se3(cspec.zone_id, custom_zones=zones_map)
                zones_map[cspec.zone_id] = pose.xyz
        for n in self.nodes:
            if n.collision_zone and n.collision_zone not in zones_map:
                pose = resolve_zone_pose_se3(n.collision_zone, custom_zones=zones_map)
                zones_map[n.collision_zone] = pose.xyz

        object.__setattr__(self, "containers", containers_map)
        object.__setattr__(self, "pipettes", pipettes_map)
        object.__setattr__(self, "workspace_zones", zones_map)

        reads_map = {n.node_id: list(n.reads_resources) for n in self.nodes}
        writes_map = {n.node_id: list(n.writes_resources) for n in self.nodes}
        object.__setattr__(self, "reads_resources", reads_map)
        object.__setattr__(self, "writes_resources", writes_map)

        acyclic, topo_order, comp_rank, layers, serial_s, crit_s, speedup = _compute_dag_topology(
            self.nodes, self.edges
        )
        eff_rank = dict(self.explicit_topological_rank) if self.explicit_topological_rank is not None else comp_rank

        object.__setattr__(self, "is_acyclic", acyclic)
        object.__setattr__(self, "topological_order", topo_order)
        object.__setattr__(self, "topological_rank", eff_rank)
        object.__setattr__(self, "depth_layers", layers)
        object.__setattr__(self, "serial_makespan_s", serial_s)
        object.__setattr__(self, "critical_path_s", crit_s)
        object.__setattr__(self, "parallelism_speedup", speedup)

        canonical_body = self._canonical_hash_payload()
        digest = hashlib.sha256(
            json.dumps(canonical_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        object.__setattr__(self, "dag_sha256", digest)

    def _canonical_hash_payload(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "protocol_id": self.protocol_id,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": sorted(
                [e.to_dict() for e in self.edges],
                key=lambda item: (item["source"], item["target"], item["hazard_kind"]),
            ),
            "containers": {k: self.containers[k].to_dict() for k in sorted(self.containers)},
            "pipettes": {k: self.pipettes[k].to_dict() for k in sorted(self.pipettes)},
        }

    def node_by_id(self, node_id: str) -> BimanualNode:
        for n in self.nodes:
            if n.node_id == node_id:
                return n
        raise KeyError(f"Unknown node_id {node_id!r}")

    def reachability_map(self) -> Dict[str, Set[str]]:
        """Compute strict transitive reachability `u -> {v : u ->+ v}`."""
        adj: Dict[str, List[str]] = {n.node_id: [] for n in self.nodes}
        for e in self.edges:
            if e.source in adj and e.target in adj:
                adj[e.source].append(e.target)
        reach: Dict[str, Set[str]] = {}
        for nid in adj:
            seen: Set[str] = set()
            stack = list(adj[nid])
            while stack:
                cur = stack.pop()
                if cur not in seen:
                    seen.add(cur)
                    stack.extend(adj.get(cur, ()))
            reach[nid] = seen
        return reach

    def transitive_reduction(self) -> "BimanualProtocolDAG":
        """Return an equivalent `BimanualProtocolDAG` with all redundant transitive edges removed."""
        if not self.is_acyclic:
            return self
        adj: Dict[str, Set[str]] = {n.node_id: set() for n in self.nodes}
        edge_lookup: Dict[Tuple[str, str], BimanualEdge] = {}
        priority = {"RAW": 0, "INTERLOCK": 1, "WAR": 2, "WAW": 3, "CONTROL": 4}
        for e in self.edges:
            key = (e.source, e.target)
            adj[e.source].add(e.target)
            if key not in edge_lookup:
                edge_lookup[key] = e
            else:
                prev = edge_lookup[key]
                merged_res = tuple(sorted(set(prev.resources) | set(e.resources)))
                best_kind = prev.hazard_kind if priority[prev.hazard_kind] <= priority[e.hazard_kind] else e.hazard_kind
                edge_lookup[key] = BimanualEdge(
                    source=e.source,
                    target=e.target,
                    hazard_kind=best_kind,
                    resources=merged_res,
                )

        # Compute reachability of length >= 1 from each node
        reach = self.reachability_map()
        reduced_edges: List[BimanualEdge] = []
        for (u, v), edge_obj in edge_lookup.items():
            # Edge (u, v) is transitive iff there exists w in adj[u] \ {v} such that v in reach[w]
            has_indirect_path = any((w != v and v in reach.get(w, set())) for w in adj[u])
            if not has_indirect_path:
                reduced_edges.append(edge_obj)

        node_pos = {n.node_id: idx for idx, n in enumerate(self.nodes)}
        reduced_edges.sort(key=lambda e: (node_pos[e.source], node_pos[e.target]))
        return BimanualProtocolDAG(
            protocol_id=self.protocol_id,
            nodes=self.nodes,
            edges=tuple(reduced_edges),
            containers=self.containers,
            pipettes=self.pipettes,
            workspace_zones=self.workspace_zones,
            schema_version=self.schema_version,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "protocol_id": self.protocol_id,
            "is_acyclic": self.is_acyclic,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "containers": {k: v.to_dict() for k, v in sorted(self.containers.items())},
            "pipettes": {k: v.to_dict() for k, v in sorted(self.pipettes.items())},
            "workspace_zones": {
                k: [round(float(c), 5) for c in v] for k, v in sorted(self.workspace_zones.items())
            },
            "reads_resources": self.reads_resources,
            "writes_resources": self.writes_resources,
            "topological_order": list(self.topological_order),
            "topological_rank": dict(self.topological_rank),
            "depth_layers": [list(layer) for layer in self.depth_layers],
            "serial_makespan_s": self.serial_makespan_s,
            "critical_path_s": self.critical_path_s,
            "parallelism_speedup": self.parallelism_speedup,
            "dag_sha256": self.dag_sha256,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BimanualProtocolDAG":
        ver = str(data.get("schema_version", SCHEMA_VERSION))
        if ver != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version {ver!r}; expected {SCHEMA_VERSION!r}")
        nodes = tuple(BimanualNode.from_dict(item) for item in data.get("nodes", ()))
        edges = tuple(BimanualEdge.from_dict(item) for item in data.get("edges", ()))
        containers = {
            k: ContainerSpec.from_dict(v) for k, v in (data.get("containers") or {}).items()
        }
        pipettes = {
            k: PipetteSpec.from_dict(v) for k, v in (data.get("pipettes") or {}).items()
        }
        zones = {
            k: (float(v[0]), float(v[1]), float(v[2]))
            for k, v in (data.get("workspace_zones") or {}).items()
        }
        explicit_rank = data.get("topological_rank")
        rank_dict = (
            {str(k): int(v) for k, v in explicit_rank.items()}
            if isinstance(explicit_rank, Mapping)
            else None
        )
        return cls(
            protocol_id=str(data.get("protocol_id", "bimanual_protocol")),
            nodes=nodes,
            edges=edges,
            containers=containers,
            pipettes=pipettes,
            workspace_zones=zones,
            schema_version=ver,
            explicit_topological_rank=rank_dict,
        )

    def to_mermaid(self) -> str:
        """Export `flowchart TD` Mermaid diagram highlighting bimanual arms and hazard edges."""
        lines: List[str] = ["flowchart TD"]
        for depth_idx, layer in enumerate(self.depth_layers):
            lines.append(f'    subgraph WF{depth_idx}["Wavefront {depth_idx}"]')
            for nid in layer:
                n = self.node_by_id(nid)
                detail = n.container or n.source or n.target or n.pipette_id or ""
                vol_str = f", {n.volume_ul:g} uL" if n.volume_ul is not None else ""
                label = f"{n.node_id}: {n.op}({n.arm}{', ' + detail if detail else ''}{vol_str})"
                safe_label = label.replace('"', "'")
                lines.append(f'        {n.node_id}["{safe_label}"]')
            lines.append("    end")
        if not self.depth_layers:
            for n in self.nodes:
                lines.append(f'    {n.node_id}["{n.node_id}: {n.op}({n.arm})"]')
        for e in self.edges:
            res_short = ",".join(e.resources[:2])
            edge_lbl = f"{e.hazard_kind}: {res_short}" if res_short else e.hazard_kind
            safe_edge = edge_lbl.replace('"', "'")
            lines.append(f'    {e.source} -->|"{safe_edge}"| {e.target}')
        return "\n".join(lines)

    def to_dot(self) -> str:
        """Export Graphviz DOT representation with `rank=same` concurrent wavefronts."""
        lines: List[str] = [
            "digraph BimanualProtocolDAG {",
            "  rankdir=TB;",
            '  node [shape=box, style="rounded,filled"];',
        ]
        for n in self.nodes:
            fill = "#dbeafe" if n.arm == "left_arm" else "#dcfce7"
            detail = n.container or n.source or n.target or n.pipette_id or ""
            lbl = f"{n.node_id}\\n{n.op} [{n.arm}]" + (f"\\n{detail}" if detail else "")
            lines.append(f'  "{n.node_id}" [label="{lbl}", fillcolor="{fill}"];')
        for depth_idx, layer in enumerate(self.depth_layers):
            if len(layer) > 1:
                joined = "; ".join(f'"{nid}"' for nid in layer)
                lines.append(f"  {{ rank=same; /* wavefront {depth_idx} */ {joined}; }}")
        for e in self.edges:
            res_lbl = ",".join(e.resources[:2])
            lbl = f"{e.hazard_kind}" + (f" ({res_lbl})" if res_lbl else "")
            lines.append(f'  "{e.source}" -> "{e.target}" [label="{lbl}"];')
        lines.append("}")
        return "\n".join(lines)


def build_bimanual_dag_from_steps(
    nodes: Sequence[BimanualNode],
    *,
    protocol_id: str = "bimanual_protocol",
    containers: Optional[Mapping[str, ContainerSpec]] = None,
    pipettes: Optional[Mapping[str, PipetteSpec]] = None,
    workspace_zones: Optional[Mapping[str, Tuple[float, float, float]]] = None,
    explicit_edges: Sequence[BimanualEdge] = (),
    auto_infer_hazards: bool = True,
    transitive_reduce: bool = True,
) -> BimanualProtocolDAG:
    """Synthesize Bernstein `RAW`/`WAR`/`WAW` dependency edges from ordered step primitives."""
    edges: List[BimanualEdge] = list(explicit_edges)
    if auto_infer_hazards:
        for i in range(len(nodes)):
            u = nodes[i]
            r_u = set(u.reads_resources)
            w_u = set(u.writes_resources)
            for j in range(i + 1, len(nodes)):
                v = nodes[j]
                r_v = set(v.reads_resources)
                w_v = set(v.writes_resources)

                raw_shared = w_u & r_v
                war_shared = r_u & w_v
                waw_shared = w_u & w_v
                all_shared = raw_shared | war_shared | waw_shared
                if not all_shared:
                    continue
                if raw_shared:
                    kind: HazardKind = "RAW"
                elif war_shared:
                    kind = "WAR"
                else:
                    kind = "WAW"
                edges.append(
                    BimanualEdge(
                        source=u.node_id,
                        target=v.node_id,
                        hazard_kind=kind,
                        resources=tuple(sorted(all_shared)),
                    )
                )

    dag = BimanualProtocolDAG(
        protocol_id=protocol_id,
        nodes=tuple(nodes),
        edges=tuple(edges),
        containers=dict(containers or {}),
        pipettes=dict(pipettes or {}),
        workspace_zones=dict(workspace_zones or {}),
    )
    return dag.transitive_reduction() if transitive_reduce else dag


def build_canonical_fork_join_demo_dag(
    *,
    protocol_id: str = "bimanual_fork_join_transfer_v1",
    volume_ul: float = 100.0,
    vortex_duration_s: float = 5.0,
) -> BimanualProtocolDAG:
    """Build the canonical bimanual fork -> synchronization join -> fork manipulation DAG."""
    containers = {
        "tube_A": ContainerSpec(
            container_id="tube_A",
            labware_kind="tube_1_5ml",
            cap_state="closed",
            volume_ul=500.0,
            capacity_ul=1500.0,
            liquid_id="water",
            zone_id="zone:tube_A",
        ),
        "plate_B": ContainerSpec(
            container_id="plate_B",
            labware_kind="96_well",
            cap_state="open",
            volume_ul=0.0,
            capacity_ul=360.0,
            liquid_id="water",
            zone_id="zone:plate_B",
        ),
    }
    pipettes = {
        "p200": PipetteSpec(pipette_id="p200", capacity_ul=200.0, tip_length_m=0.052),
    }
    nodes = [
        # Wavefront 0 (Fork): left grasps tube_A || right picks up pipette p200
        BimanualNode(
            node_id="n0_grasp_tube_A",
            op="grasp_container",
            arm="left_arm",
            container="tube_A",
            duration_s=1.2,
            description="Left arm grasps tube_A at fixture.",
        ),
        BimanualNode(
            node_id="n1_pickup_p200",
            op="pick_up_pipette",
            arm="right_arm",
            pipette_id="p200",
            duration_s=1.1,
            description="Right arm mounts single-channel p200 pipette.",
        ),
        # Wavefront 1 (Parallel Prep): left uncaps tube_A || right attaches sterile tip
        BimanualNode(
            node_id="n2_uncap_tube_A",
            op="uncap",
            arm="left_arm",
            container="tube_A",
            duration_s=1.5,
            description="Left arm unscrews/opens tube_A cap and clears bore.",
        ),
        BimanualNode(
            node_id="n3_attach_tip",
            op="attach_tip",
            arm="right_arm",
            pipette_id="p200",
            tip_id="p200_tip_1",
            duration_s=1.4,
            description="Right arm seats sterile disposable tip p200_tip_1.",
        ),
        # Wavefront 2 (Synchronization Barrier / Join): right aspirates from uncapped tube_A
        BimanualNode(
            node_id="n4_aspirate_tube_A",
            op="aspirate",
            arm="right_arm",
            source="tube_A",
            pipette_id="p200",
            volume_ul=float(volume_ul),
            liquid_id="water",
            duration_s=1.6,
            description="Right arm aspirates 100 uL water from uncapped tube_A.",
        ),
        # Wavefront 3 (Post-Join Fork): left recaps tube_A || right transits SE(3) to plate_B
        BimanualNode(
            node_id="n5_recap_tube_A",
            op="close_cap",
            arm="left_arm",
            container="tube_A",
            duration_s=1.4,
            description="Left arm recaps tube_A immediately after aspirate clears.",
        ),
        BimanualNode(
            node_id="n6_move_to_plate_B",
            op="move_se3",
            arm="right_arm",
            target="plate_B",
            pipette_id="p200",
            duration_s=1.3,
            description="Right arm executes collision-free SE(3) move to plate_B.",
        ),
        # Wavefront 4 (Concurrent Execution): left vortexes sealed tube_A || right dispenses into plate_B
        BimanualNode(
            node_id="n7_vortex_tube_A",
            op="vortex",
            arm="left_arm",
            container="tube_A",
            duration_s=float(vortex_duration_s),
            description="Left arm vortexes sealed tube_A.",
        ),
        BimanualNode(
            node_id="n8_dispense_plate_B",
            op="dispense",
            arm="right_arm",
            target="plate_B",
            pipette_id="p200",
            volume_ul=float(volume_ul),
            liquid_id="water",
            duration_s=1.5,
            description="Right arm dispenses 100 uL water into plate_B.",
        ),
        # Wavefront 5: right ejects used tip (while or after left finishes vortex)
        BimanualNode(
            node_id="n9_drop_tip",
            op="drop_tip",
            arm="right_arm",
            pipette_id="p200",
            tip_id="p200_tip_1",
            duration_s=0.9,
            description="Right arm ejects used tip into biohazard waste.",
        ),
    ]
    return build_bimanual_dag_from_steps(
        nodes,
        protocol_id=protocol_id,
        containers=containers,
        pipettes=pipettes,
        auto_infer_hazards=True,
        transitive_reduce=True,
    )


# ---------------------------------------------------------------------------
# Deterministic Physical Interlock & Canonicalization Rules
# ---------------------------------------------------------------------------


class UnitShorthandCanonicalRule:
    """Deterministic unit & benchtop shorthand canonicalizer (`RT`, `ice`, `uL`/`mL`, `3x mix`)."""

    RULE_ID: str = "unit_shorthand_canonical_v1"

    _TEMP_PATTERNS: Tuple[Tuple[re.Pattern[str], float], ...] = (
        (
            re.compile(
                r"\b(?:(?i:at)\s+)?(?:(?i:room\s+temp(?:erature)?|ambient)|"
                r"(?<![-\w])RT(?![-\w])(?!\s*(?:[-/]\s*(?i:PCR|qPCR|LAMP)|"
                r"(?i:reaction|buffer|enzyme|mix|primer|step|kit|product|polymerase|transcriptase)\b)))\b"
            ),
            22.0,
        ),
        (re.compile(r"\b(?:on\s+ice|ice[- ]bath|in\s+ice|\bice\b)", re.IGNORECASE), 4.0),
        (re.compile(r"(-?\d+(?:\.\d+)?)\s*°?\s*c\b", re.IGNORECASE), float("nan")),
    )

    @classmethod
    def parse_volume_ul(cls, text: str) -> Optional[float]:
        m = re.search(
            r"(?<![a-zA-Z0-9_])(\d+(?:\.\d+)?)\s*(nl|nL|ul|uL|µl|µL|μl|μL|ml|mL)\b",
            text,
        )
        if not m:
            return None
        val = float(m.group(1))
        unit = m.group(2).lower().replace("µ", "u").replace("μ", "u")
        if unit == "nl":
            return val * 1e-3
        if unit == "ml":
            return val * 1000.0
        return val

    @classmethod
    def parse_duration_s(cls, text: str, *, default_s: Optional[float] = None) -> Optional[float]:
        if re.search(r"\b(?:overnight|o/n)\b", text, re.IGNORECASE):
            return 43200.0
        m = re.search(
            r"\b(?:for\s+)?(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|seconds?|m|min|mins|minutes?|h|hr|hrs|hours?)\b",
            text,
            re.IGNORECASE,
        )
        if not m:
            return default_s
        val = float(m.group(1))
        unit = m.group(2).lower()
        if unit == "ms":
            return max(0.05, val * 1e-3)
        if unit in ("s", "sec", "secs", "second", "seconds"):
            return val
        if unit in ("m", "min", "mins", "minute", "minutes"):
            return val * 60.0
        return val * 3600.0

    @classmethod
    def parse_temperature_c(cls, text: str) -> Optional[float]:
        m_num = re.search(r"(-?\d+(?:\.\d+)?)\s*°\s*c\b|(-?\d+(?:\.\d+)?)\s*deg(?:rees?)?\s*c\b", text, re.IGNORECASE)
        if m_num:
            raw = m_num.group(1) if m_num.group(1) is not None else m_num.group(2)
            return float(raw)
        m_c = re.search(r"\bat\s+(-?\d+(?:\.\d+)?)\s*c\b", text, re.IGNORECASE)
        if m_c:
            return float(m_c.group(1))
        for pat, fixed_val in cls._TEMP_PATTERNS[:2]:
            if pat.search(text):
                return fixed_val
        return None

    @classmethod
    def parse_mix_cycles(cls, text: str) -> Optional[int]:
        m1 = re.search(r"\b(\d+)\s*[x×]\s*(?:gentle\s+|thorough\s+)?mix(?:ing)?\b", text, re.IGNORECASE)
        if m1:
            return int(m1.group(1))
        m2 = re.search(r"\bmix(?:ing)?\s+(?:gently\s+)?(\d+)\s*(?:[x×]|times|cycles)\b", text, re.IGNORECASE)
        if m2:
            return int(m2.group(1))
        m3 = re.search(r"\bpipette\s+up\s+and\s+down\s+(\d+)\s*times\b", text, re.IGNORECASE)
        if m3:
            return int(m3.group(1))
        return None


class RejectVagueManipulationRule:
    """Fail-closed guard rejecting vague or non-quantified wet-lab manipulation prose."""

    RULE_ID: str = "reject_vague_manipulation_v1"

    _VAGUE_PHRASES: Tuple[Tuple[re.Pattern[str], str], ...] = (
        (
            re.compile(
                r"\b(?:aspirat\w*|dispens\w*|add\w*|transfer\w*|pipett\w*)\s+"
                r"(?:some|a\s+little|a\s+bit(?:\s+of)?|a\s+splash(?:\s+of)?|a\s+few\s+drops(?:\s+of)?|"
                r"several\s+drops(?:\s+of)?|a\s+drop(?:\s+of)?|enough|plenty\s+of)\b",
                re.IGNORECASE,
            ),
            "Vague liquid volume quantifier (specify exact uL/mL volume).",
        ),
        (
            re.compile(r"\ba\s+splash\b|\bsome\s+(?:buffer|water|pbs|reagent|liquid|media|solution|sample)\b", re.IGNORECASE),
            "Ambiguous reagent quantity ('some'/'a splash') is unsafe for robotic execution.",
        ),
        (
            re.compile(
                r"\b(?:shake|vortex\w*|spin|centrifug\w*|mix\w*|agitat\w*|incubat\w*)\s+"
                r"(?:(?:\w+)\s+)?(?:briefly|for\s+a\s+bit|for\s+a\s+while|a\s+moment|somehow|slightly)\b",
                re.IGNORECASE,
            ),
            "Vague agitation/incubation duration ('briefly'/'for a while'); specify exact seconds or minutes.",
        ),
        (
            re.compile(
                r"\b(?:briefly|somehow|roughly\s+some|a\s+pinch(?:\s+of)?|a\s+dash(?:\s+of)?|"
                r"a\s+dab(?:\s+of)?|a\s+scoop(?:\s+of)?|a\s+spatula\s+tip(?:\s+of)?|"
                r"q\.?s\.?|to\s+taste|as\s+(?:needed|required)|enough\s+to\s+(?:cover|submerge)|"
                r"unmeasured|a\s+few\s+moments|for\s+a\s+moment)\b",
                re.IGNORECASE,
            ),
            "Non-deterministic vague adverb/quantifier rejected fail-closed.",
        ),
    )

    @classmethod
    def check_text(cls, text: str) -> None:
        if not text or not text.strip():
            raise VagueManipulationSpecError("Empty manipulation instruction cannot be compiled.")
        for pat, reason in cls._VAGUE_PHRASES:
            m = pat.search(text)
            if m:
                raise VagueManipulationSpecError(f"{reason} Matched token: {m.group(0)!r}.")


class SingleHandActuatorRule:
    """Normalizes bimanual actuator aliases and assigns conflict-free default division of labor."""

    RULE_ID: str = "single_hand_actuator_v1"

    _LEFT_ALIASES: Set[str] = {"left_arm", "left_hand", "left", "l_arm", "l_hand"}
    _RIGHT_ALIASES: Set[str] = {"right_arm", "right_hand", "right", "r_arm", "r_hand"}

    @classmethod
    def normalize_arm(cls, raw: str) -> ArmId:
        key = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
        if key in cls._LEFT_ALIASES:
            return "left_arm"
        if key in cls._RIGHT_ALIASES:
            return "right_arm"
        raise ValueError(f"Unknown bimanual actuator {raw!r}; expected 'left_arm' or 'right_arm'")

    @classmethod
    def infer_arm_from_clause(cls, clause: str, *, op: str) -> ArmId:
        if re.search(r"\bleft[\s_-]*(?:arm|hand|gripper)?\b", clause, re.IGNORECASE):
            return "left_arm"
        if re.search(r"\bright[\s_-]*(?:arm|hand|pipette)?\b", clause, re.IGNORECASE):
            return "right_arm"
        # Canonical wet-lab cobot division of labor:
        # Left arm = gripper/fixture/cap/vortex/transport; Right arm = precision liquid handling
        if op in ("grasp_container", "release_container", "uncap", "close_cap", "vortex", "centrifuge", "transport_container"):
            return "left_arm"
        return "right_arm"


def compute_bessel_slosh_ceiling(
    *,
    labware_kind: str,
    volume_ul: float,
    capacity_ul: float,
    liquid_id: str = "water",
    input_shaper: ShaperKind = "none",
    safety_factor: float = SLOSH_HEADSPACE_SAFETY_FACTOR,
) -> Dict[str, float]:
    """Compute Bessel `(1, 1)` mode parameters and max safe lateral acceleration (`m/s^2`)."""
    spec = LABWARE_SLOSH_CATALOG.get(labware_kind, LABWARE_SLOSH_CATALOG["tube_1_5ml"])
    liquid = resolve_liquid_spec(liquid_id)
    fill_frac = float(np.clip(volume_ul / max(capacity_ul, 1e-6), 0.02, 0.96))
    h_fill = fill_frac * spec.well_depth_m
    h_free = max(1e-5, spec.well_depth_m - h_fill)
    R = spec.well_radius_m

    omega_11 = compute_bessel_slosh_omega(
        R,
        h_fill,
        surface_tension_n_m=0.0,
        density_kg_m3=liquid.density_kg_m3,
    )
    zeta, ga_num, re_s = compute_viscous_slosh_damping(
        liquid.kinematic_viscosity_m2_s,
        R,
        h_fill,
        omega_11=omega_11,
        surface_film_factor=liquid.surface_film_factor,
    )

    if input_shaper == "none":
        # Unshaped rest-to-rest deceleration pulse constructively superposes with start pulse
        k_decay = math.exp(-zeta * math.pi / math.sqrt(max(1e-6, 1.0 - zeta * zeta)))
        dyn_amp = 1.0 + k_decay
        v_mismatch = 1.0
    else:
        shaper = design_input_shaper(input_shaper, omega_11, zeta)
        # Evaluate residual sensitivity across +-15% fill/wetting dispersion uncertainty
        v_lo = residual_vibration_ratio(shaper.times_s, shaper.amplitudes, 0.85 * omega_11, zeta)
        v_hi = residual_vibration_ratio(shaper.times_s, shaper.amplitudes, 1.15 * omega_11, zeta)
        v_mismatch = max(v_lo, v_hi)
        dyn_amp = 1.0 + v_mismatch

    max_slosh_accel = (float(safety_factor) * GRAVITY_M_S2 * h_free) / (R * dyn_amp)
    bond_num = slosh_bond_number(
        R,
        surface_tension_n_m=liquid.surface_tension_n_m,
        density_kg_m3=liquid.density_kg_m3,
    )
    return {
        "well_radius_m": R,
        "well_depth_m": spec.well_depth_m,
        "fill_height_m": h_fill,
        "free_headspace_m": h_free,
        "omega_11_rad_s": omega_11,
        "damping_ratio": zeta,
        "galilei_number": ga_num,
        "oscillatory_reynolds": re_s,
        "dynamic_amplification": dyn_amp,
        "mismatch_residual_ratio": v_mismatch,
        "max_slosh_accel_m_s2": max_slosh_accel,
        "bond_number": bond_num,
    }


class SloshSpeedCeilingRule:
    """Synthesizes `ZVD` input shaping & peak lateral acceleration ceiling on uncapped liquid moves."""

    RULE_ID: str = "slosh_speed_ceiling_zvd_v1"

    @classmethod
    def apply_to_dag(cls, dag: BimanualProtocolDAG) -> Tuple[BimanualProtocolDAG, int]:
        """Return `(updated_dag, shaped_count)` ensuring uncapped liquid moves use `ZVD` & safe accel."""
        cap_state = {cid: c.cap_state for cid, c in dag.containers.items()}
        vol_state = {cid: float(c.volume_ul) for cid, c in dag.containers.items()}
        held_by: Dict[str, Optional[str]] = {"left_arm": None, "right_arm": None}
        arm_zone: Dict[str, str] = {"left_arm": "zone:home_left", "right_arm": "zone:home_right"}

        order = dag.topological_order if dag.is_acyclic else [n.node_id for n in dag.nodes]
        node_lookup = {n.node_id: n for n in dag.nodes}
        updated_lookup = dict(node_lookup)
        shaped_count = 0

        for nid in order:
            n = updated_lookup[nid]
            if n.op == "grasp_container" and n.container:
                held_by[n.arm] = n.container
            elif n.op == "release_container" and n.container:
                if held_by.get(n.arm) == n.container:
                    held_by[n.arm] = None
            elif n.op == "uncap" and n.container:
                cap_state[n.container] = "open"
            elif n.op == "close_cap" and n.container:
                cap_state[n.container] = "closed"
            elif n.op == "aspirate" and n.source and n.volume_ul:
                vol_state[n.source] = max(0.0, vol_state.get(n.source, 0.0) - float(n.volume_ul))
            elif n.op == "dispense" and n.target and n.volume_ul:
                vol_state[n.target] = vol_state.get(n.target, 0.0) + float(n.volume_ul)
            elif n.op in ("move_se3", "transport_container"):
                carried = n.container or held_by.get(n.arm)
                if carried and carried in dag.containers:
                    cspec = dag.containers[carried]
                    cur_vol = vol_state.get(carried, cspec.volume_ul)
                    cur_cap = cap_state.get(carried, cspec.cap_state)
                    if cur_vol > 0.0 and cur_cap == "open":
                        bounds = compute_bessel_slosh_ceiling(
                            labware_kind=cspec.labware_kind,
                            volume_ul=cur_vol,
                            capacity_ul=cspec.capacity_ul,
                            liquid_id=cspec.liquid_id,
                            input_shaper="ZVD",
                        )
                        safe_acc = round(0.75 * bounds["max_slosh_accel_m_s2"], 6)
                        shaper = design_input_shaper("ZVD", bounds["omega_11_rad_s"], bounds["damping_ratio"])
                        p_from = resolve_zone_pose_se3(arm_zone[n.arm], custom_zones=dag.workspace_zones).xyz
                        p_to = resolve_zone_pose_se3(
                            n.collision_zone or f"zone:{carried}", custom_zones=dag.workspace_zones
                        ).xyz
                        dist_m = float(np.linalg.norm(np.asarray(p_to) - np.asarray(p_from)))
                        min_dur = math.sqrt(max(1e-6, 5.7735027 * max(dist_m, 0.05) / max(safe_acc, 0.05))) + shaper.duration_penalty_s
                        new_dur = max(float(n.duration_s), round(min_dur, 4))
                        cur_acc = n.peak_lat_accel_m_s2
                        needs_update = (
                            n.input_shaper != "ZVD"
                            or abs(n.tool_tilt_deg) > MAX_UNCAPPED_TILT_DEG
                            or cur_acc is None
                            or cur_acc > safe_acc
                            or float(n.duration_s) < min_dur - 1e-6
                            or n.container != carried
                        )
                        if needs_update:
                            updated_lookup[nid] = dataclasses.replace(
                                n,
                                container=carried,
                                input_shaper="ZVD",
                                peak_lat_accel_m_s2=min(cur_acc, safe_acc) if cur_acc is not None else safe_acc,
                                tool_tilt_deg=0.0,
                                duration_s=new_dur,
                                reads_resources=(),
                                writes_resources=(),
                            )
                            shaped_count += 1
            if n.collision_zone:
                arm_zone[n.arm] = n.collision_zone

        if shaped_count == 0:
            return dag, 0
        new_nodes = tuple(updated_lookup[n.node_id] for n in dag.nodes)
        rebuilt = BimanualProtocolDAG(
            protocol_id=dag.protocol_id,
            nodes=new_nodes,
            edges=dag.edges,
            containers=dag.containers,
            pipettes=dag.pipettes,
            workspace_zones=dag.workspace_zones,
            schema_version=dag.schema_version,
        )
        return rebuilt, shaped_count


# ---------------------------------------------------------------------------
# Formal Bimanual Verifier (`verify_bimanual_dag`) & Confluence Checker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BimanualViolation:
    """Structured formal verification counterexample on a `BimanualProtocolDAG`."""

    code: str
    message: str
    node_ids: Tuple[str, ...] = ()
    container_id: Optional[str] = None
    arm: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "node_ids": list(self.node_ids),
            "container_id": self.container_id,
            "arm": self.arm,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class SloshCheckSummary:
    """Summary of Bessel `(1, 1)` slosh & tilt evaluation on an uncapped liquid transport node."""

    node_id: str
    container_id: str
    input_shaper: str
    volume_ul: float
    omega_11_rad_s: float
    damping_ratio: float
    peak_lat_accel_m_s2: float
    max_slosh_accel_m_s2: float
    tan_theta_max: float
    eta_over_headspace: float
    tool_tilt_deg: float
    passed: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "container_id": self.container_id,
            "input_shaper": self.input_shaper,
            "volume_ul": round(self.volume_ul, 4),
            "omega_11_rad_s": round(self.omega_11_rad_s, 4),
            "damping_ratio": round(self.damping_ratio, 5),
            "peak_lat_accel_m_s2": round(self.peak_lat_accel_m_s2, 4),
            "max_slosh_accel_m_s2": round(self.max_slosh_accel_m_s2, 4),
            "tan_theta_max": round(self.tan_theta_max, 5),
            "eta_over_headspace": round(self.eta_over_headspace, 5),
            "tool_tilt_deg": round(self.tool_tilt_deg, 4),
            "passed": self.passed,
        }


@dataclass(frozen=True)
class BimanualVerificationReport:
    """Complete formal verification certificate for a `BimanualProtocolDAG`."""

    verified: bool
    rank_certificate_valid: bool
    exclusivity_valid: bool
    state_invariants_valid: bool
    confluence_verified: bool
    slosh_bounds_valid: bool
    linearizations_checked: int
    all_linearizations_exhausted: bool
    violations: Tuple[BimanualViolation, ...]
    slosh_checks: Tuple[SloshCheckSummary, ...]
    canonical_final_state: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verified": self.verified,
            "rank_certificate_valid": self.rank_certificate_valid,
            "exclusivity_valid": self.exclusivity_valid,
            "state_invariants_valid": self.state_invariants_valid,
            "confluence_verified": self.confluence_verified,
            "slosh_bounds_valid": self.slosh_bounds_valid,
            "linearizations_checked": self.linearizations_checked,
            "all_linearizations_exhausted": self.all_linearizations_exhausted,
            "violations": [v.to_dict() for v in self.violations],
            "slosh_checks": [s.to_dict() for s in self.slosh_checks],
            "canonical_final_state": self.canonical_final_state,
        }


@dataclass
class _MutableContainerState:
    container_id: str
    labware_kind: str
    cap_state: CapState
    volume_ul: float
    capacity_ul: float
    liquid_id: str
    zone_id: str
    held_by: Optional[str] = None
    vortexed_s: float = 0.0
    centrifuged_s: float = 0.0
    mix_cycles_total: int = 0


@dataclass
class _MutableArmState:
    arm_id: ArmId
    zone_id: str
    holding_container: Optional[str] = None
    pipette_id: Optional[str] = None
    pipette_capacity_ul: float = 0.0
    tip_attached: bool = False
    tip_id: Optional[str] = None
    held_volume_ul: float = 0.0
    held_liquid_id: Optional[str] = None
    reagent_taint: Optional[str] = None


def _enumerate_topological_linearizations(
    nodes: Sequence[BimanualNode],
    edges: Sequence[BimanualEdge],
    *,
    max_linearizations: int = 128,
) -> Tuple[List[List[str]], bool]:
    """Enumerate all valid topological linearizations up to `max_linearizations`.

    Always includes both left-biased and right-biased wavefront schedules so non-confluent
    parallel interleavings are guaranteed to be exposed even on wide graphs.
    """
    node_ids = [n.node_id for n in nodes]
    node_map = {n.node_id: n for n in nodes}
    pos_hint = {nid: i for i, nid in enumerate(node_ids)}
    in_deg_init: Dict[str, int] = {nid: 0 for nid in node_ids}
    adj: Dict[str, List[str]] = {nid: [] for nid in node_ids}
    for e in edges:
        adj[e.source].append(e.target)
        in_deg_init[e.target] += 1

    results: List[List[str]] = []
    seen_tuples: Set[Tuple[str, ...]] = set()
    truncated = False

    def _greedy_schedule(key_fn: Callable[[str], Any]) -> List[str]:
        deg = dict(in_deg_init)
        avail = [nid for nid, d in deg.items() if d == 0]
        out: List[str] = []
        while avail:
            avail.sort(key=key_fn)
            pick = avail.pop(0)
            out.append(pick)
            for nxt in adj[pick]:
                deg[nxt] -= 1
                if deg[nxt] == 0:
                    avail.append(nxt)
        return out

    # Seed extremal priority schedules first (left-first, right-first, reverse-index)
    extremal_keys: List[Callable[[str], Any]] = [
        lambda nid: (0 if node_map[nid].arm == "left_arm" else 1, pos_hint[nid]),
        lambda nid: (0 if node_map[nid].arm == "right_arm" else 1, pos_hint[nid]),
        lambda nid: -pos_hint[nid],
        lambda nid: pos_hint[nid],
    ]
    for kfn in extremal_keys:
        sched = _greedy_schedule(kfn)
        tup = tuple(sched)
        if len(sched) == len(node_ids) and tup not in seen_tuples:
            seen_tuples.add(tup)
            results.append(sched)

    # Exact backtracking enumeration of all topological linearizations
    deg_bt = dict(in_deg_init)
    avail_bt = sorted([nid for nid, d in deg_bt.items() if d == 0], key=lambda k: pos_hint[k])
    chosen: List[str] = []

    def _backtrack(available: List[str]) -> None:
        nonlocal truncated
        if truncated:
            return
        if len(chosen) == len(node_ids):
            tup = tuple(chosen)
            if tup not in seen_tuples:
                if len(results) >= max_linearizations:
                    truncated = True
                    return
                seen_tuples.add(tup)
                results.append(list(chosen))
            return

        for idx, pick in enumerate(available):
            next_avail = available[:idx] + available[idx + 1 :]
            newly_freed: List[str] = []
            for nxt in adj[pick]:
                deg_bt[nxt] -= 1
                if deg_bt[nxt] == 0:
                    newly_freed.append(nxt)
            merged = sorted(next_avail + newly_freed, key=lambda k: pos_hint[k])
            chosen.append(pick)
            _backtrack(merged)
            chosen.pop()
            for nxt in adj[pick]:
                deg_bt[nxt] += 1
            if truncated:
                return

    _backtrack(avail_bt)
    return results, (not truncated)


def _simulate_linearization(
    dag: BimanualProtocolDAG,
    schedule: Sequence[str],
    *,
    collect_slosh_summaries: bool = False,
) -> Tuple[Dict[str, Any], List[BimanualViolation], List[SloshCheckSummary]]:
    """Simulate a single topological linearization and check all physical & slosh invariants."""
    containers: Dict[str, _MutableContainerState] = {
        cid: _MutableContainerState(
            container_id=cspec.container_id,
            labware_kind=cspec.labware_kind,
            cap_state=cspec.cap_state,
            volume_ul=float(cspec.volume_ul),
            capacity_ul=float(cspec.capacity_ul),
            liquid_id=cspec.liquid_id,
            zone_id=cspec.zone_id or f"zone:{cid}",
        )
        for cid, cspec in dag.containers.items()
    }

    arms: Dict[ArmId, _MutableArmState] = {
        "left_arm": _MutableArmState(arm_id="left_arm", zone_id="zone:home_left"),
        "right_arm": _MutableArmState(arm_id="right_arm", zone_id="zone:home_right"),
    }
    for pspec in dag.pipettes.values():
        if pspec.initial_arm in arms:
            a_st = arms[pspec.initial_arm]
            a_st.pipette_id = pspec.pipette_id
            a_st.pipette_capacity_ul = float(pspec.capacity_ul)
            a_st.tip_attached = bool(pspec.tip_attached)
            a_st.reagent_taint = pspec.reagent_taint

    initial_total_ul = sum(c.volume_ul for c in containers.values())
    waste_volume_ul = 0.0
    ejected_tips_count = 0
    violations: List[BimanualViolation] = []
    slosh_summaries: List[SloshCheckSummary] = []

    node_map = {n.node_id: n for n in dag.nodes}

    for nid in schedule:
        node = node_map[nid]
        arm = arms[node.arm]
        prev_zone = arm.zone_id
        op = node.op

        if op == "grasp_container":
            cid = node.container or ""
            if cid not in containers:
                violations.append(
                    BimanualViolation(
                        code="UNKNOWN_CONTAINER",
                        message=f"Node {nid!r} grasps unknown container {cid!r}.",
                        node_ids=(nid,),
                        container_id=cid,
                        arm=node.arm,
                    )
                )
            else:
                c = containers[cid]
                if arm.holding_container is not None and arm.holding_container != cid:
                    violations.append(
                        BimanualViolation(
                            code="ARM_ALREADY_HOLDING_CONTAINER",
                            message=f"Node {nid!r}: {node.arm} already holds {arm.holding_container!r}.",
                            node_ids=(nid,),
                            container_id=cid,
                            arm=node.arm,
                        )
                    )
                c.held_by = node.arm
                arm.holding_container = cid

        elif op == "release_container":
            cid = node.container or arm.holding_container or ""
            if cid in containers:
                containers[cid].held_by = None
                if node.collision_zone:
                    containers[cid].zone_id = node.collision_zone
            if arm.holding_container == cid:
                arm.holding_container = None

        elif op == "uncap":
            cid = node.container or ""
            if cid in containers:
                containers[cid].cap_state = "open"

        elif op == "close_cap":
            cid = node.container or ""
            if cid in containers:
                containers[cid].cap_state = "closed"

        elif op == "pick_up_pipette":
            pip_id = node.pipette_id or "p200"
            pspec = dag.pipettes.get(pip_id, PipetteSpec(pipette_id=pip_id, capacity_ul=200.0))
            arm.pipette_id = pip_id
            arm.pipette_capacity_ul = float(pspec.capacity_ul)

        elif op == "put_down_pipette":
            if arm.tip_attached:
                violations.append(
                    BimanualViolation(
                        code="PUT_DOWN_PIPETTE_WITH_TIP_ATTACHED",
                        message=f"Node {nid!r}: {node.arm} cannot put down pipette while tip is still attached.",
                        node_ids=(nid,),
                        arm=node.arm,
                    )
                )
            arm.pipette_id = None
            arm.pipette_capacity_ul = 0.0

        elif op == "attach_tip":
            if arm.pipette_id is None:
                pip_id = node.pipette_id or "p200"
                # Still record missing pipette if no pipette was mounted!
                violations.append(
                    BimanualViolation(
                        code="ATTACH_TIP_WITHOUT_PIPETTE",
                        message=f"Node {nid!r}: {node.arm} attempted attach_tip without holding a pipette.",
                        node_ids=(nid,),
                        arm=node.arm,
                        details={"expected_pipette": pip_id},
                    )
                )
            if arm.tip_attached:
                violations.append(
                    BimanualViolation(
                        code="DOUBLE_TIP_ATTACH",
                        message=f"Node {nid!r}: {node.arm} already has tip {arm.tip_id!r} attached.",
                        node_ids=(nid,),
                        arm=node.arm,
                    )
                )
            arm.tip_attached = True
            arm.tip_id = node.tip_id or f"{arm.pipette_id or 'p200'}_tip"
            arm.reagent_taint = None

        elif op == "drop_tip":
            if not arm.tip_attached:
                violations.append(
                    BimanualViolation(
                        code="DROP_TIP_WHEN_NONE_ATTACHED",
                        message=f"Node {nid!r}: {node.arm} attempted drop_tip with no tip attached.",
                        node_ids=(nid,),
                        arm=node.arm,
                    )
                )
            if arm.held_volume_ul > 1e-9:
                waste_volume_ul += arm.held_volume_ul
                arm.held_volume_ul = 0.0
                arm.held_liquid_id = None
            arm.tip_attached = False
            arm.tip_id = None
            arm.reagent_taint = None
            ejected_tips_count += 1

        elif op == "aspirate":
            src = node.source or node.container or ""
            vol = float(node.volume_ul or 0.0)
            if arm.pipette_id is None or not arm.tip_attached:
                violations.append(
                    BimanualViolation(
                        code="MISSING_TIP_BEFORE_LIQUID_OP",
                        message=(
                            f"Node {nid!r}: {node.arm} attempted aspirate({vol:g} uL) from {src!r} "
                            f"without mounted pipette and sterile tip (pipette={arm.pipette_id!r}, tip={arm.tip_attached})."
                        ),
                        node_ids=(nid,),
                        container_id=src,
                        arm=node.arm,
                    )
                )
            if src not in containers:
                violations.append(
                    BimanualViolation(
                        code="UNKNOWN_CONTAINER",
                        message=f"Node {nid!r}: unknown source container {src!r}.",
                        node_ids=(nid,),
                        container_id=src,
                        arm=node.arm,
                    )
                )
            else:
                c = containers[src]
                if c.cap_state != "open":
                    violations.append(
                        BimanualViolation(
                            code="CAP_CLOSED_DURING_PIPETTE",
                            message=(
                                f"Node {nid!r}: cannot aspirate from {src!r} while cap_state == {c.cap_state!r} "
                                "(violates cap_open_before_pipette)."
                            ),
                            node_ids=(nid,),
                            container_id=src,
                            arm=node.arm,
                        )
                    )
                eff_liq = node.liquid_id or c.liquid_id
                if arm.reagent_taint is not None and arm.reagent_taint != eff_liq:
                    violations.append(
                        BimanualViolation(
                            code="CROSS_REAGENT_TIP_CONTAMINATION",
                            message=(
                                f"Node {nid!r}: tip on {node.arm} tainted with {arm.reagent_taint!r} "
                                f"cannot aspirate {eff_liq!r} from {src!r} without tip replacement."
                            ),
                            node_ids=(nid,),
                            container_id=src,
                            arm=node.arm,
                            details={"tip_taint": arm.reagent_taint, "source_liquid": eff_liq},
                        )
                    )
                if vol <= 0.0 or c.volume_ul < vol - 1e-9:
                    violations.append(
                        BimanualViolation(
                            code="VOLUME_BOUNDS_OR_CONSERVATION_VIOLATION",
                            message=(
                                f"Node {nid!r}: aspirate volume {vol:g} uL underflows {src!r} "
                                f"(available={c.volume_ul:g} uL)."
                            ),
                            node_ids=(nid,),
                            container_id=src,
                            arm=node.arm,
                            details={"requested_ul": vol, "available_ul": c.volume_ul},
                        )
                    )
                if arm.pipette_capacity_ul > 0.0 and (arm.held_volume_ul + vol > arm.pipette_capacity_ul + 1e-9):
                    violations.append(
                        BimanualViolation(
                            code="VOLUME_BOUNDS_OR_CONSERVATION_VIOLATION",
                            message=(
                                f"Node {nid!r}: aspirate {vol:g} uL exceeds pipette capacity "
                                f"{arm.pipette_capacity_ul:g} uL."
                            ),
                            node_ids=(nid,),
                            container_id=src,
                            arm=node.arm,
                        )
                    )
                c.volume_ul = c.volume_ul - vol
                arm.held_volume_ul = arm.held_volume_ul + vol
                arm.held_liquid_id = eff_liq
                arm.reagent_taint = eff_liq

        elif op == "dispense":
            tgt = node.target or node.container or ""
            vol = float(node.volume_ul or 0.0)
            if arm.pipette_id is None or not arm.tip_attached:
                violations.append(
                    BimanualViolation(
                        code="MISSING_TIP_BEFORE_LIQUID_OP",
                        message=(
                            f"Node {nid!r}: {node.arm} attempted dispense({vol:g} uL) into {tgt!r} "
                            f"without mounted pipette and tip."
                        ),
                        node_ids=(nid,),
                        container_id=tgt,
                        arm=node.arm,
                    )
                )
            if tgt not in containers:
                violations.append(
                    BimanualViolation(
                        code="UNKNOWN_CONTAINER",
                        message=f"Node {nid!r}: unknown target container {tgt!r}.",
                        node_ids=(nid,),
                        container_id=tgt,
                        arm=node.arm,
                    )
                )
            else:
                c = containers[tgt]
                if c.cap_state != "open":
                    violations.append(
                        BimanualViolation(
                            code="CAP_CLOSED_DURING_PIPETTE",
                            message=(
                                f"Node {nid!r}: cannot dispense into {tgt!r} while cap_state == {c.cap_state!r} "
                                "(violates cap_open_before_pipette)."
                            ),
                            node_ids=(nid,),
                            container_id=tgt,
                            arm=node.arm,
                        )
                    )
                if vol <= 0.0 or arm.held_volume_ul < vol - 1e-9:
                    violations.append(
                        BimanualViolation(
                            code="VOLUME_BOUNDS_OR_CONSERVATION_VIOLATION",
                            message=(
                                f"Node {nid!r}: dispense {vol:g} uL exceeds held pipette volume "
                                f"{arm.held_volume_ul:g} uL."
                            ),
                            node_ids=(nid,),
                            container_id=tgt,
                            arm=node.arm,
                            details={"dispense_ul": vol, "held_ul": arm.held_volume_ul},
                        )
                    )
                if c.volume_ul + vol > c.capacity_ul + 1e-9:
                    violations.append(
                        BimanualViolation(
                            code="VOLUME_BOUNDS_OR_CONSERVATION_VIOLATION",
                            message=(
                                f"Node {nid!r}: dispense {vol:g} uL overflows {tgt!r} "
                                f"({c.volume_ul + vol:g} uL > capacity {c.capacity_ul:g} uL)."
                            ),
                            node_ids=(nid,),
                            container_id=tgt,
                            arm=node.arm,
                            details={"new_volume_ul": c.volume_ul + vol, "capacity_ul": c.capacity_ul},
                        )
                    )
                disp_liq = arm.held_liquid_id or node.liquid_id or c.liquid_id
                if c.volume_ul <= 1e-9:
                    c.liquid_id = disp_liq
                c.volume_ul = c.volume_ul + vol
                arm.held_volume_ul = arm.held_volume_ul - vol
                if arm.held_volume_ul <= 1e-9:
                    arm.held_volume_ul = 0.0
                    arm.held_liquid_id = None

        elif op == "mix":
            mcid = node.container or node.target or node.source or ""
            if arm.pipette_id is None or not arm.tip_attached:
                violations.append(
                    BimanualViolation(
                        code="MISSING_TIP_BEFORE_LIQUID_OP",
                        message=f"Node {nid!r}: {node.arm} cannot mix {mcid!r} without attached tip.",
                        node_ids=(nid,),
                        container_id=mcid,
                        arm=node.arm,
                    )
                )
            if mcid in containers:
                c = containers[mcid]
                if c.cap_state != "open":
                    violations.append(
                        BimanualViolation(
                            code="CAP_CLOSED_DURING_PIPETTE",
                            message=f"Node {nid!r}: cannot mix {mcid!r} while cap_state == {c.cap_state!r}.",
                            node_ids=(nid,),
                            container_id=mcid,
                            arm=node.arm,
                        )
                    )
                if arm.reagent_taint is not None and arm.reagent_taint != c.liquid_id and c.volume_ul > 0.0:
                    violations.append(
                        BimanualViolation(
                            code="CROSS_REAGENT_TIP_CONTAMINATION",
                            message=(
                                f"Node {nid!r}: tainted tip ({arm.reagent_taint!r}) cannot mix "
                                f"{mcid!r} containing {c.liquid_id!r}."
                            ),
                            node_ids=(nid,),
                            container_id=mcid,
                            arm=node.arm,
                        )
                    )
                c.mix_cycles_total += int(node.mix_cycles or 3)
                arm.reagent_taint = c.liquid_id

        elif op in ("vortex", "centrifuge"):
            cid = node.container or ""
            if cid in containers:
                c = containers[cid]
                if c.cap_state != "closed":
                    violations.append(
                        BimanualViolation(
                            code="CAP_OPEN_DURING_AGITATION",
                            message=(
                                f"Node {nid!r}: cannot {op} uncapped container {cid!r} "
                                f"(cap_state == {c.cap_state!r}; violates cap_closed_before_vortex_or_centrifuge)."
                            ),
                            node_ids=(nid,),
                            container_id=cid,
                            arm=node.arm,
                        )
                    )
                if op == "vortex":
                    c.vortexed_s += float(node.duration_s)
                else:
                    c.centrifuged_s += float(node.duration_s)

        elif op in ("move_se3", "transport_container"):
            carried = node.container or arm.holding_container
            if carried and carried in containers:
                c = containers[carried]
                if node.collision_zone:
                    c.zone_id = node.collision_zone
                # Check slosh & tilt bounds whenever transporting an uncapped liquid-bearing vessel
                if c.volume_ul > 0.0 and c.cap_state == "open":
                    bounds = compute_bessel_slosh_ceiling(
                        labware_kind=c.labware_kind,
                        volume_ul=c.volume_ul,
                        capacity_ul=c.capacity_ul,
                        liquid_id=c.liquid_id,
                        input_shaper=node.input_shaper,
                    )
                    p_from = resolve_zone_pose_se3(prev_zone, custom_zones=dag.workspace_zones).xyz
                    p_to = resolve_zone_pose_se3(
                        node.collision_zone or c.zone_id, custom_zones=dag.workspace_zones
                    ).xyz
                    dist_m = max(0.05, float(np.linalg.norm(np.asarray(p_to) - np.asarray(p_from))))
                    est_acc = 5.7735027 * dist_m / max(float(node.duration_s) ** 2, 1e-6)
                    raw_lat_acc = float(node.peak_lat_accel_m_s2) if node.peak_lat_accel_m_s2 is not None else est_acc
                    tilt_rad = math.radians(abs(float(node.tool_tilt_deg)))
                    eff_lat_acc = raw_lat_acc + GRAVITY_M_S2 * math.sin(tilt_rad)

                    dyn_amp = bounds["dynamic_amplification"]
                    tan_theta = (eff_lat_acc * dyn_amp) / GRAVITY_M_S2
                    eta_rise = bounds["well_radius_m"] * tan_theta
                    eta_ratio = eta_rise / bounds["free_headspace_m"]
                    max_acc = bounds["max_slosh_accel_m_s2"]

                    tilt_ok = abs(float(node.tool_tilt_deg)) <= MAX_UNCAPPED_TILT_DEG + 1e-9
                    acc_ok = (eff_lat_acc <= max_acc + 1e-9) and (eta_ratio <= SLOSH_HEADSPACE_SAFETY_FACTOR + 1e-9)
                    passed = bool(tilt_ok and acc_ok)

                    if collect_slosh_summaries:
                        slosh_summaries.append(
                            SloshCheckSummary(
                                node_id=nid,
                                container_id=carried,
                                input_shaper=node.input_shaper,
                                volume_ul=c.volume_ul,
                                omega_11_rad_s=bounds["omega_11_rad_s"],
                                damping_ratio=bounds["damping_ratio"],
                                peak_lat_accel_m_s2=eff_lat_acc,
                                max_slosh_accel_m_s2=max_acc,
                                tan_theta_max=tan_theta,
                                eta_over_headspace=eta_ratio,
                                tool_tilt_deg=float(node.tool_tilt_deg),
                                passed=passed,
                            )
                        )

                    if not tilt_ok:
                        violations.append(
                            BimanualViolation(
                                code="SLOSH_TILT_ANGLE_EXCEEDED",
                                message=(
                                    f"Node {nid!r}: uncapped liquid vessel {carried!r} tilted at "
                                    f"{node.tool_tilt_deg:.2f} deg > {MAX_UNCAPPED_TILT_DEG:.2f} deg."
                                ),
                                node_ids=(nid,),
                                container_id=carried,
                                arm=node.arm,
                                details={
                                    "tool_tilt_deg": node.tool_tilt_deg,
                                    "max_tilt_deg": MAX_UNCAPPED_TILT_DEG,
                                },
                            )
                        )
                    if not acc_ok:
                        violations.append(
                            BimanualViolation(
                                code="SLOSH_LATERAL_ACCEL_EXCEEDED",
                                message=(
                                    f"Node {nid!r}: uncapped vessel {carried!r} ({c.volume_ul:g} uL, "
                                    f"shaper={node.input_shaper!r}) exceeds Bessel freeboard slosh bound "
                                    f"(a_lat={eff_lat_acc:.3f} m/s^2 > max={max_acc:.3f} m/s^2, "
                                    f"eta/h_free={eta_ratio:.3f})."
                                ),
                                node_ids=(nid,),
                                container_id=carried,
                                arm=node.arm,
                                details={
                                    "omega_11_rad_s": round(bounds["omega_11_rad_s"], 4),
                                    "damping_ratio": round(bounds["damping_ratio"], 5),
                                    "peak_lat_accel_m_s2": round(eff_lat_acc, 4),
                                    "max_slosh_accel_m_s2": round(max_acc, 4),
                                    "tan_theta_max": round(tan_theta, 5),
                                    "eta_over_headspace": round(eta_ratio, 5),
                                    "input_shaper": node.input_shaper,
                                },
                            )
                        )

        if node.collision_zone:
            arm.zone_id = node.collision_zone

    # Check total microliter liquid conservation at completion
    final_total_ul = (
        sum(c.volume_ul for c in containers.values())
        + sum(a.held_volume_ul for a in arms.values())
        + waste_volume_ul
    )
    if abs(final_total_ul - initial_total_ul) > 1e-6:
        violations.append(
            BimanualViolation(
                code="VOLUME_BOUNDS_OR_CONSERVATION_VIOLATION",
                message=(
                    f"Global liquid conservation violated: initial={initial_total_ul:.6f} uL "
                    f"!= final={final_total_ul:.6f} uL."
                ),
                details={"initial_total_ul": initial_total_ul, "final_total_ul": final_total_ul},
            )
        )

    final_snapshot: Dict[str, Any] = {
        "containers": {
            cid: {
                "cap_state": c.cap_state,
                "volume_ul": round(c.volume_ul, 6),
                "liquid_id": c.liquid_id,
                "held_by": c.held_by,
                "zone_id": c.zone_id,
                "vortexed_s": round(c.vortexed_s, 6),
                "centrifuged_s": round(c.centrifuged_s, 6),
                "mix_cycles_total": c.mix_cycles_total,
            }
            for cid, c in sorted(containers.items())
        },
        "arms": {
            aid: {
                "holding_container": a.holding_container,
                "pipette_id": a.pipette_id,
                "tip_attached": a.tip_attached,
                "held_volume_ul": round(a.held_volume_ul, 6),
                "held_liquid_id": a.held_liquid_id,
                "reagent_taint": a.reagent_taint,
            }
            for aid, a in sorted(arms.items())
        },
        "waste_volume_ul": round(waste_volume_ul, 6),
        "ejected_tips_count": ejected_tips_count,
    }
    return final_snapshot, violations, slosh_summaries


def verify_bimanual_dag(
    dag: BimanualProtocolDAG,
    *,
    max_linearizations: int = 128,
) -> BimanualVerificationReport:
    """Formally verify topological rank acyclicity, bimanual/zone exclusivity, confluence & Bessel slosh."""
    violations: List[BimanualViolation] = []
    node_ids = {n.node_id for n in dag.nodes}

    # ------------------------------------------------------------------
    # 1. Topological Rank Acyclicity Certificate: tau(u) < tau(v)
    # ------------------------------------------------------------------
    rank_ok = True
    rank_map = dag.topological_rank
    for n in dag.nodes:
        if n.node_id not in rank_map or not isinstance(rank_map[n.node_id], int):
            rank_ok = False
            violations.append(
                BimanualViolation(
                    code="TOPOLOGICAL_RANK_VIOLATION",
                    message=f"Missing integer topological rank tau({n.node_id!r}).",
                    node_ids=(n.node_id,),
                )
            )

    for e in dag.edges:
        if e.source not in node_ids or e.target not in node_ids:
            rank_ok = False
            violations.append(
                BimanualViolation(
                    code="INVALID_EDGE_ENDPOINT",
                    message=f"Edge ({e.source!r} -> {e.target!r}) references unknown node.",
                    node_ids=(e.source, e.target),
                )
            )
            continue
        if e.source == e.target:
            rank_ok = False
            violations.append(
                BimanualViolation(
                    code="CYCLE_OR_RANK_VIOLATION",
                    message=f"Self-loop edge ({e.source!r} -> {e.target!r}) violates DAG acyclicity.",
                    node_ids=(e.source,),
                )
            )
            continue
        tu = rank_map.get(e.source, 0)
        tv = rank_map.get(e.target, 0)
        if not (tu < tv):
            rank_ok = False
            violations.append(
                BimanualViolation(
                    code="CYCLE_OR_RANK_VIOLATION",
                    message=(
                        f"Topological rank witness violated on edge ({e.source!r} -> {e.target!r}): "
                        f"tau({e.source})={tu} >= tau({e.target})={tv}."
                    ),
                    node_ids=(e.source, e.target),
                    details={"tau_source": tu, "tau_target": tv},
                )
            )

    if not dag.is_acyclic:
        rank_ok = False
        if not any(v.code == "CYCLE_OR_RANK_VIOLATION" for v in violations):
            violations.append(
                BimanualViolation(
                    code="CYCLE_OR_RANK_VIOLATION",
                    message="Directed cycle detected by Kahn elimination; no valid topological ordering exists.",
                )
            )
        return BimanualVerificationReport(
            verified=False,
            rank_certificate_valid=False,
            exclusivity_valid=False,
            state_invariants_valid=False,
            confluence_verified=False,
            slosh_bounds_valid=False,
            linearizations_checked=0,
            all_linearizations_exhausted=False,
            violations=tuple(violations),
            slosh_checks=(),
            canonical_final_state=None,
        )

    # ------------------------------------------------------------------
    # 2. Single-Hand & 3D Workspace Collision-Zone Exclusivity + Bernstein Races
    # ------------------------------------------------------------------
    exclusivity_ok = True
    reach = dag.reachability_map()
    nodes_seq = dag.nodes
    for i in range(len(nodes_seq)):
        u = nodes_seq[i]
        for j in range(i + 1, len(nodes_seq)):
            v = nodes_seq[j]
            comparable = (v.node_id in reach[u.node_id]) or (u.node_id in reach[v.node_id])
            if comparable:
                continue

            # u and v are causally incomparable (may execute concurrently in same wavefront!)
            if u.arm == v.arm:
                exclusivity_ok = False
                violations.append(
                    BimanualViolation(
                        code="SINGLE_HAND_EXCLUSIVITY_VIOLATION",
                        message=(
                            f"Concurrent single-hand race: causally incomparable nodes "
                            f"{u.node_id!r} ({u.op}) and {v.node_id!r} ({v.op}) both use {u.arm!r}."
                        ),
                        node_ids=(u.node_id, v.node_id),
                        arm=u.arm,
                    )
                )

            shared_containers = set(u.touched_containers()) & set(v.touched_containers())
            same_zone = bool(u.collision_zone and v.collision_zone and u.collision_zone == v.collision_zone)
            if same_zone or shared_containers:
                exclusivity_ok = False
                shared_c = sorted(shared_containers)[0] if shared_containers else None
                violations.append(
                    BimanualViolation(
                        code="COLLISION_ZONE_EXCLUSIVITY_VIOLATION",
                        message=(
                            f"Concurrent 3D workspace collision race between {u.node_id!r} ({u.arm}, "
                            f"zone={u.collision_zone!r}) and {v.node_id!r} ({v.arm}, zone={v.collision_zone!r})."
                        ),
                        node_ids=(u.node_id, v.node_id),
                        container_id=shared_c,
                        details={
                            "zone_u": u.collision_zone,
                            "zone_v": v.collision_zone,
                            "shared_containers": sorted(shared_containers),
                        },
                    )
                )
                continue

            ru, wu = set(u.reads_resources), set(u.writes_resources)
            rv, wv = set(v.reads_resources), set(v.writes_resources)
            conflict = (wu & rv) | (ru & wv) | (wu & wv)
            if conflict:
                exclusivity_ok = False
                violations.append(
                    BimanualViolation(
                        code="BERNSTEIN_HAZARD_RACE",
                        message=(
                            f"Unguarded Bernstein resource hazard between concurrent nodes "
                            f"{u.node_id!r} and {v.node_id!r} on {sorted(conflict)}."
                        ),
                        node_ids=(u.node_id, v.node_id),
                        details={"conflicting_resources": sorted(conflict)},
                    )
                )

    # ------------------------------------------------------------------
    # 3 & 4. Simulate Topological Linearizations (Invariants, Slosh & Confluence)
    # ------------------------------------------------------------------
    schedules, exhausted = _enumerate_topological_linearizations(
        dag.nodes,
        dag.edges,
        max_linearizations=max_linearizations,
    )
    ref_state: Optional[Dict[str, Any]] = None
    ref_sched: Optional[List[str]] = None
    confluence_ok = True
    seen_violation_keys: Set[Tuple[str, Tuple[str, ...], Optional[str]]] = set()
    state_violations: List[BimanualViolation] = []
    slosh_violations: List[BimanualViolation] = []
    slosh_checks_out: List[SloshCheckSummary] = []

    for idx_s, sched in enumerate(schedules):
        snap, sim_viols, slosh_list = _simulate_linearization(
            dag,
            sched,
            collect_slosh_summaries=(idx_s == 0),
        )
        if idx_s == 0:
            ref_state = snap
            ref_sched = sched
            slosh_checks_out = slosh_list
        elif snap != ref_state and confluence_ok:
            confluence_ok = False
            violations.append(
                BimanualViolation(
                    code="NON_CONFLUENT_LINEARIZATIONS",
                    message=(
                        "Distinct valid topological linearizations diverge to non-identical final "
                        "benchtop states (violates Bernstein Confluence)."
                    ),
                    details={
                        "schedule_a": ref_sched,
                        "schedule_b": sched,
                        "state_a": ref_state,
                        "state_b": snap,
                    },
                )
            )

        for sv in sim_viols:
            dedup_key = (sv.code, sv.node_ids, sv.container_id)
            if dedup_key not in seen_violation_keys:
                seen_violation_keys.add(dedup_key)
                if sv.code in ("SLOSH_LATERAL_ACCEL_EXCEEDED", "SLOSH_TILT_ANGLE_EXCEEDED"):
                    slosh_violations.append(sv)
                else:
                    state_violations.append(sv)

    violations.extend(state_violations)
    violations.extend(slosh_violations)

    state_ok = len(state_violations) == 0
    slosh_ok = len(slosh_violations) == 0
    all_ok = bool(rank_ok and exclusivity_ok and state_ok and confluence_ok and slosh_ok)

    return BimanualVerificationReport(
        verified=all_ok,
        rank_certificate_valid=rank_ok,
        exclusivity_valid=exclusivity_ok,
        state_invariants_valid=state_ok,
        confluence_verified=confluence_ok,
        slosh_bounds_valid=slosh_ok,
        linearizations_checked=len(schedules),
        all_linearizations_exhausted=exhausted,
        violations=tuple(violations),
        slosh_checks=tuple(slosh_checks_out),
        canonical_final_state=ref_state,
    )


# ---------------------------------------------------------------------------
# Counterexample-Guided Abstraction Refinement (CEGAR) Repair Synthesis
# ---------------------------------------------------------------------------


def repair_dag_from_counterexamples(
    dag: BimanualProtocolDAG,
    report: BimanualVerificationReport,
) -> Tuple[BimanualProtocolDAG, List[str]]:
    """Deterministically repair physical interlock, hazard race, and slosh counterexamples."""
    repairs_applied: List[str] = []
    nodes_list: List[BimanualNode] = [
        dataclasses.replace(n, reads_resources=(), writes_resources=()) for n in dag.nodes
    ]
    codes = {v.code for v in report.violations}

    # 1. Insert missing pipette pickup / sterile tip attachment / cross-reagent tip swap
    if (
        "MISSING_TIP_BEFORE_LIQUID_OP" in codes
        or "ATTACH_TIP_WITHOUT_PIPETTE" in codes
        or "CROSS_REAGENT_TIP_CONTAMINATION" in codes
    ):
        patched: List[BimanualNode] = []
        has_pipette = {
            "left_arm": any(p.initial_arm == "left_arm" for p in dag.pipettes.values()),
            "right_arm": any(p.initial_arm == "right_arm" for p in dag.pipettes.values()),
        }
        has_tip = {
            "left_arm": any(p.initial_arm == "left_arm" and p.tip_attached for p in dag.pipettes.values()),
            "right_arm": any(p.initial_arm == "right_arm" and p.tip_attached for p in dag.pipettes.values()),
        }
        taint: Dict[str, Optional[str]] = {"left_arm": None, "right_arm": None}
        synth_counter = 0

        for n in nodes_list:
            if n.op == "pick_up_pipette":
                has_pipette[n.arm] = True
            elif n.op == "put_down_pipette":
                has_pipette[n.arm] = False
            elif n.op == "attach_tip":
                if not has_pipette[n.arm]:
                    synth_counter += 1
                    pip_id = n.pipette_id or "p200"
                    patched.append(
                        BimanualNode(
                            node_id=f"cegar_pickup_{synth_counter}",
                            op="pick_up_pipette",
                            arm=n.arm,
                            pipette_id=pip_id,
                            duration_s=1.1,
                            description=f"CEGAR: mount {pip_id} before attach_tip.",
                        )
                    )
                    has_pipette[n.arm] = True
                    repairs_applied.append(f"Inserted pick_up_pipette({n.arm}, {pip_id}) before {n.node_id}")
                has_tip[n.arm] = True
                taint[n.arm] = None
            elif n.op == "drop_tip":
                has_tip[n.arm] = False
                taint[n.arm] = None
            elif n.op in ("aspirate", "dispense", "mix"):
                pip_id = n.pipette_id or "p200"
                if not has_pipette[n.arm]:
                    synth_counter += 1
                    patched.append(
                        BimanualNode(
                            node_id=f"cegar_pickup_{synth_counter}",
                            op="pick_up_pipette",
                            arm=n.arm,
                            pipette_id=pip_id,
                            duration_s=1.1,
                            description=f"CEGAR: mount {pip_id} before {n.op}.",
                        )
                    )
                    has_pipette[n.arm] = True
                    repairs_applied.append(f"Inserted pick_up_pipette({n.arm}, {pip_id}) before {n.node_id}")
                src_cid = n.source or n.container or n.target
                eff_liq = n.liquid_id or (dag.containers[src_cid].liquid_id if src_cid in dag.containers else "water")
                if has_tip[n.arm] and n.op in ("aspirate", "mix") and taint[n.arm] is not None and taint[n.arm] != eff_liq:
                    synth_counter += 1
                    patched.append(
                        BimanualNode(
                            node_id=f"cegar_droptip_{synth_counter}",
                            op="drop_tip",
                            arm=n.arm,
                            pipette_id=pip_id,
                            duration_s=0.9,
                            description="CEGAR: eject tainted tip to prevent cross-reagent contamination.",
                        )
                    )
                    has_tip[n.arm] = False
                    taint[n.arm] = None
                    repairs_applied.append(f"Inserted drop_tip({n.arm}) before {n.node_id} for reagent hygiene")
                if not has_tip[n.arm]:
                    synth_counter += 1
                    tip_name = f"{pip_id}_tip_cegar_{synth_counter}"
                    patched.append(
                        BimanualNode(
                            node_id=f"cegar_tip_{synth_counter}",
                            op="attach_tip",
                            arm=n.arm,
                            pipette_id=pip_id,
                            tip_id=tip_name,
                            duration_s=1.4,
                            description=f"CEGAR: attach sterile tip {tip_name} before {n.op}.",
                        )
                    )
                    has_tip[n.arm] = True
                    taint[n.arm] = None
                    repairs_applied.append(f"Inserted attach_tip({n.arm}, {tip_name}) before {n.node_id}")
                if n.op in ("aspirate", "mix"):
                    taint[n.arm] = eff_liq
            patched.append(n)
        nodes_list = patched

    # 2. Insert missing uncap before pipette & missing close_cap before vortex/centrifuge
    if (
        "CAP_CLOSED_DURING_PIPETTE" in codes
        or "CAP_OPEN_DURING_AGITATION" in codes
        or "ARM_ALREADY_HOLDING_CONTAINER" in codes
    ):
        cap_track = {cid: c.cap_state for cid, c in dag.containers.items()}
        held_track: Dict[str, Optional[str]] = {cid: None for cid in dag.containers}
        arm_holding: Dict[ArmId, Optional[str]] = {"left_arm": None, "right_arm": None}
        patched_caps: List[BimanualNode] = []
        cap_counter = 0

        for n in nodes_list:
            if n.op == "grasp_container" and n.container:
                prev_held = arm_holding[n.arm]
                if prev_held is not None and prev_held != n.container:
                    cap_counter += 1
                    patched_caps.append(
                        BimanualNode(
                            node_id=f"cegar_release_{cap_counter}",
                            op="release_container",
                            arm=n.arm,
                            container=prev_held,
                            duration_s=1.0,
                            description=f"CEGAR: {n.arm} releases {prev_held} before grasping {n.container}.",
                        )
                    )
                    held_track[prev_held] = None
                    arm_holding[n.arm] = None
                    repairs_applied.append(f"Inserted release_container({n.arm}, {prev_held}) before {n.node_id}")
                held_track[n.container] = n.arm
                arm_holding[n.arm] = n.container
            elif n.op == "release_container" and n.container:
                held_track[n.container] = None
                if arm_holding[n.arm] == n.container:
                    arm_holding[n.arm] = None
            elif n.op == "uncap" and n.container:
                cap_track[n.container] = "open"
            elif n.op == "close_cap" and n.container:
                cap_track[n.container] = "closed"
            elif n.op in ("aspirate", "dispense", "mix"):
                target_c = (
                    n.source
                    if n.op == "aspirate"
                    else (n.target if n.op == "dispense" else (n.container or n.target or n.source))
                )
                if target_c and cap_track.get(target_c, "open") == "closed":
                    helper_arm: ArmId = "left_arm" if n.arm == "right_arm" else "right_arm"
                    cap_counter += 1
                    if held_track.get(target_c) is None:
                        prev_held = arm_holding[helper_arm]
                        if prev_held is not None and prev_held != target_c:
                            patched_caps.append(
                                BimanualNode(
                                    node_id=f"cegar_release_{cap_counter}",
                                    op="release_container",
                                    arm=helper_arm,
                                    container=prev_held,
                                    duration_s=1.0,
                                    description=f"CEGAR: {helper_arm} releases {prev_held} before {target_c}.",
                                )
                            )
                            held_track[prev_held] = None
                            arm_holding[helper_arm] = None
                            repairs_applied.append(f"Inserted release_container({helper_arm}, {prev_held})")
                        patched_caps.append(
                            BimanualNode(
                                node_id=f"cegar_grasp_{cap_counter}",
                                op="grasp_container",
                                arm=helper_arm,
                                container=target_c,
                                duration_s=1.2,
                                description=f"CEGAR: {helper_arm} stabilizes {target_c} for uncapping.",
                            )
                        )
                        held_track[target_c] = helper_arm
                        arm_holding[helper_arm] = target_c
                    patched_caps.append(
                        BimanualNode(
                            node_id=f"cegar_uncap_{cap_counter}",
                            op="uncap",
                            arm=helper_arm,
                            container=target_c,
                            duration_s=1.5,
                            description=f"CEGAR: {helper_arm} uncaps {target_c} before {n.op}.",
                        )
                    )
                    cap_track[target_c] = "open"
                    repairs_applied.append(f"Inserted uncap({helper_arm}, {target_c}) before {n.node_id}")
            elif n.op in ("vortex", "centrifuge"):
                cid = n.container
                if cid and cap_track.get(cid, "closed") == "open":
                    cap_counter += 1
                    cap_arm: ArmId = held_track.get(cid) or n.arm  # type: ignore[assignment]
                    patched_caps.append(
                        BimanualNode(
                            node_id=f"cegar_recap_{cap_counter}",
                            op="close_cap",
                            arm=cap_arm,
                            container=cid,
                            duration_s=1.4,
                            description=f"CEGAR: {cap_arm} recaps {cid} prior to {n.op}.",
                        )
                    )
                    cap_track[cid] = "closed"
                    repairs_applied.append(f"Inserted close_cap({cap_arm}, {cid}) before {n.node_id}")
            patched_caps.append(n)
        nodes_list = patched_caps

    # 3. Rebuild full Bernstein causal hazard edges (resolving concurrent arm/zone/resource races)
    rebuilt_dag = build_bimanual_dag_from_steps(
        nodes_list,
        protocol_id=dag.protocol_id,
        containers=dag.containers,
        pipettes=dag.pipettes,
        workspace_zones=dag.workspace_zones,
        auto_infer_hazards=True,
        transitive_reduce=True,
    )
    if (
        "SINGLE_HAND_EXCLUSIVITY_VIOLATION" in codes
        or "COLLISION_ZONE_EXCLUSIVITY_VIOLATION" in codes
        or "BERNSTEIN_HAZARD_RACE" in codes
        or "NON_CONFLUENT_LINEARIZATIONS" in codes
    ):
        repairs_applied.append("Synthesized Bernstein RAW/WAR/WAW & 3D collision-zone causal edges")

    # 4. Apply ZVD input shaping & Bessel lateral-acceleration ceiling on uncapped liquid moves
    if "SLOSH_LATERAL_ACCEL_EXCEEDED" in codes or "SLOSH_TILT_ANGLE_EXCEEDED" in codes:
        rebuilt_dag, n_shaped = SloshSpeedCeilingRule.apply_to_dag(rebuilt_dag)
        if n_shaped > 0:
            repairs_applied.append(f"Applied ZVD input shaper & Bessel speed ceiling on {n_shaped} node(s)")

    return rebuilt_dag, repairs_applied


# ---------------------------------------------------------------------------
# SE(3) Cobot Kinematics (`UR5e` / `Panda`) + Bessel/ZVD Motion Lowering
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BimanualWorkcellSE3:
    """Dual-arm SE(3) cobot workcell (`DEFAULT_UR5E` or `DEFAULT_PANDA` chains)."""

    robot_model: Literal["ur5e", "panda"] = "ur5e"
    left_base_xyz: Tuple[float, float, float] = (0.0, 0.24, 0.0)
    right_base_xyz: Tuple[float, float, float] = (0.0, -0.24, 0.0)
    left_chain: SerialChainSE3 = field(init=False, repr=False)
    right_chain: SerialChainSE3 = field(init=False, repr=False)

    def __post_init__(self) -> None:
        model = str(self.robot_model).lower()
        if model == "ur5e":
            left_c = DEFAULT_UR5E if self.left_base_xyz == (0.0, 0.0, 0.0) else make_ur5e_arm(base_offset_xyz=self.left_base_xyz)
            right_c = DEFAULT_UR5E if self.right_base_xyz == (0.0, 0.0, 0.0) else make_ur5e_arm(base_offset_xyz=self.right_base_xyz)
        elif model in ("panda", "franka"):
            object.__setattr__(self, "robot_model", "panda")
            left_c = DEFAULT_PANDA if self.left_base_xyz == (0.0, 0.0, 0.0) else make_panda_arm(base_offset_xyz=self.left_base_xyz)
            right_c = DEFAULT_PANDA if self.right_base_xyz == (0.0, 0.0, 0.0) else make_panda_arm(base_offset_xyz=self.right_base_xyz)
        else:
            raise ValueError(f"Unsupported robot_model {self.robot_model!r}; expected 'ur5e' or 'panda'")
        object.__setattr__(self, "left_chain", left_c)
        object.__setattr__(self, "right_chain", right_c)

    def chain_for_arm(self, arm: ArmId) -> SerialChainSE3:
        return self.left_chain if arm == "left_arm" else self.right_chain


@dataclass(frozen=True)
class LoweredSE3Segment:
    """Verified `BimanualNode` lowered into a 6/7-DoF `SE(3)` trajectory & Bessel slosh audit."""

    node_id: str
    op: str
    arm: ArmId
    robot_model: str
    wavefront_depth: int
    start_pose: PoseSE3
    goal_pose: PoseSE3
    q_start: Tuple[float, ...]
    q_goal: Tuple[float, ...]
    ik_pos_error_m: float
    ik_rot_error_rad: float
    manipulability: float
    duration_s: float
    input_shaper: str
    peak_lat_accel_m_s2: float
    omega_11_rad_s: Optional[float] = None
    damping_ratio: Optional[float] = None
    eta_over_headspace: Optional[float] = None
    spilled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "op": self.op,
            "arm": self.arm,
            "robot_model": self.robot_model,
            "wavefront_depth": self.wavefront_depth,
            "start_pose_xyz": [round(v, 5) for v in self.start_pose.xyz],
            "goal_pose_xyz": [round(v, 5) for v in self.goal_pose.xyz],
            "q_start": [round(v, 6) for v in self.q_start],
            "q_goal": [round(v, 6) for v in self.q_goal],
            "ik_pos_error_m": round(self.ik_pos_error_m, 8),
            "ik_rot_error_rad": round(self.ik_rot_error_rad, 8),
            "manipulability": round(self.manipulability, 5),
            "duration_s": round(self.duration_s, 5),
            "input_shaper": self.input_shaper,
            "peak_lat_accel_m_s2": round(self.peak_lat_accel_m_s2, 5),
            "omega_11_rad_s": (None if self.omega_11_rad_s is None else round(self.omega_11_rad_s, 4)),
            "damping_ratio": (None if self.damping_ratio is None else round(self.damping_ratio, 5)),
            "eta_over_headspace": (None if self.eta_over_headspace is None else round(self.eta_over_headspace, 5)),
            "spilled": self.spilled,
        }


def lower_dag_to_se3_segments(
    dag: BimanualProtocolDAG,
    *,
    robot_model: Literal["ur5e", "panda"] = "ur5e",
    dt_s: float = 0.01,
) -> List[LoweredSE3Segment]:
    """Lower an acyclic `BimanualProtocolDAG` into `SE(3)` joint trajectories & Bessel slosh evaluations."""
    if not dag.is_acyclic:
        raise BimanualCompilationError("Cannot lower cyclic BimanualProtocolDAG to SE(3) segments.")

    workcell = BimanualWorkcellSE3(robot_model=robot_model)
    depth_map: Dict[str, int] = {}
    for d_idx, layer in enumerate(dag.depth_layers):
        for nid in layer:
            depth_map[nid] = d_idx

    arm_pose: Dict[ArmId, PoseSE3] = {
        "left_arm": resolve_zone_pose_se3("zone:home_left", custom_zones=dag.workspace_zones),
        "right_arm": resolve_zone_pose_se3("zone:home_right", custom_zones=dag.workspace_zones),
    }
    arm_q: Dict[ArmId, np.ndarray] = {
        "left_arm": workcell.left_chain.dls_ik(arm_pose["left_arm"]).q,
        "right_arm": workcell.right_chain.dls_ik(arm_pose["right_arm"]).q,
    }
    arm_tip_len: Dict[ArmId, float] = {"left_arm": 0.0, "right_arm": 0.0}
    held_container: Dict[ArmId, Optional[str]] = {"left_arm": None, "right_arm": None}
    cap_state = {cid: c.cap_state for cid, c in dag.containers.items()}
    vol_state = {cid: float(c.volume_ul) for cid, c in dag.containers.items()}

    segments: List[LoweredSE3Segment] = []
    for nid in dag.topological_order:
        node = dag.node_by_id(nid)
        chain = workcell.chain_for_arm(node.arm)
        start_pose = arm_pose[node.arm]
        q_prev = arm_q[node.arm]

        if node.op == "attach_tip":
            pip = dag.pipettes.get(node.pipette_id or "p200", PipetteSpec())
            arm_tip_len[node.arm] = pip.tip_length_m
        elif node.op == "drop_tip":
            arm_tip_len[node.arm] = 0.0

        goal_pose = resolve_zone_pose_se3(
            node.collision_zone or ("zone:home_left" if node.arm == "left_arm" else "zone:home_right"),
            tool_tilt_deg=node.tool_tilt_deg,
            custom_zones=dag.workspace_zones,
        )
        # Keep flange within high-manipulability height when tip is mounted
        eff_tip = arm_tip_len[node.arm]
        if eff_tip > 0.0 and goal_pose.xyz[2] + eff_tip > 0.30:
            goal_pose = PoseSE3(
                xyz=(goal_pose.xyz[0], goal_pose.xyz[1], max(0.16, 0.27 - eff_tip)),
                rpy=goal_pose.rpy,
            )

        ik_res: IKResultSE3 = chain.dls_ik(goal_pose, q_seed=q_prev, attached_tip_length_m=eff_tip)
        if not ik_res.success:
            raise BimanualCompilationError(
                f"SE(3) DLS IK failed on node {nid!r} ({robot_model}, {node.arm}) at pose {goal_pose.xyz}: "
                f"pos_err={ik_res.pos_error_m:.2e} m, rot_err={ik_res.rot_error_rad:.2e} rad."
            )
        q_goal = ik_res.q

        if node.op == "grasp_container" and node.container:
            held_container[node.arm] = node.container
        elif node.op == "uncap" and node.container:
            cap_state[node.container] = "open"
        elif node.op == "close_cap" and node.container:
            cap_state[node.container] = "closed"
        elif node.op == "aspirate" and node.source and node.volume_ul:
            vol_state[node.source] = max(0.0, vol_state.get(node.source, 0.0) - float(node.volume_ul))
        elif node.op == "dispense" and node.target and node.volume_ul:
            vol_state[node.target] = vol_state.get(node.target, 0.0) + float(node.volume_ul)

        # Build minimum-jerk joint trajectory (and apply ZV/ZVD/EI shaper if carried open liquid!)
        carried = node.container if node.op in ("move_se3", "transport_container") and node.container else held_container[node.arm]
        has_open_liquid = bool(
            carried
            and carried in dag.containers
            and vol_state.get(carried, 0.0) > 0.0
            and cap_state.get(carried, "closed") == "open"
            and node.op in ("move_se3", "transport_container")
        )

        if float(np.linalg.norm(q_goal - q_prev)) > 1e-7:
            t_arr, q_arr, qd_arr, qdd_arr = build_minimum_jerk_se3_trajectory(
                [q_prev, q_goal],
                duration_s=float(node.duration_s),
                dt_s=dt_s,
            )
        else:
            t_arr = np.array([0.0, float(node.duration_s)], dtype=np.float64)
            q_arr = np.stack([q_prev, q_goal], axis=0)
            qd_arr = np.zeros_like(q_arr)
            qdd_arr = np.zeros_like(q_arr)

        omega_val: Optional[float] = None
        zeta_val: Optional[float] = None
        eta_ratio_val: Optional[float] = None
        spilled_flag = False
        shaper_used: ShaperKind = node.input_shaper

        if has_open_liquid and carried is not None:
            cspec = dag.containers[carried]
            lw_spec = LABWARE_SLOSH_CATALOG.get(cspec.labware_kind, LABWARE_SLOSH_CATALOG["tube_1_5ml"])
            liq_spec = resolve_liquid_spec(cspec.liquid_id)
            fill_frac = float(np.clip(vol_state[carried] / max(cspec.capacity_ul, 1e-6), 0.02, 0.96))
            h_fill = fill_frac * lw_spec.well_depth_m
            omega_val = compute_bessel_slosh_omega(lw_spec.well_radius_m, h_fill)
            zeta_val, _, _ = compute_viscous_slosh_damping(
                liq_spec.kinematic_viscosity_m2_s,
                lw_spec.well_radius_m,
                h_fill,
                omega_11=omega_val,
                surface_film_factor=liq_spec.surface_film_factor,
            )
            if shaper_used == "none":
                shaper_used = "ZVD"
            shaper_obj = design_input_shaper(shaper_used, omega_val, zeta_val)
            t_arr, q_arr, qd_arr, qdd_arr = shape_joint_trajectory(t_arr, q_arr, qd_arr, qdd_arr, shaper_obj)

            well_acc_3d = chain.multi_well_accelerations_3d(
                t_arr,
                q_arr,
                qd_arr,
                qdd_arr,
                well_offsets_xyz=lw_spec.corner_offsets_xyz,
                attached_tip_length_m=eff_tip,
            )
            slosh_eval: NonlinearSloshEval = simulate_nonlinear_bessel_slosh(
                well_acc_3d,
                float(t_arr[1] - t_arr[0]) if t_arr.size > 1 else dt_s,
                well_radius_m=lw_spec.well_radius_m,
                well_depth_m=lw_spec.well_depth_m,
                fill_height_m=h_fill,
                liquid=liq_spec,
            )
            peak_lat = float(slosh_eval.peak_well_accel_m_s2)
            eta_ratio_val = float(slosh_eval.eta_over_headspace)
            spilled_flag = bool(slosh_eval.spilled)
        else:
            _, _, _, _, lin_acc_w, _ = chain.trajectory_ee_kinematics(
                t_arr,
                q_arr,
                qd_arr,
                qdd_arr,
                attached_tip_length_m=eff_tip,
            )
            peak_lat = float(np.max(np.linalg.norm(lin_acc_w[:, :2], axis=-1))) if lin_acc_w.shape[0] > 0 else 0.0

        if node.op == "release_container" and held_container[node.arm] == node.container:
            held_container[node.arm] = None

        segments.append(
            LoweredSE3Segment(
                node_id=node.node_id,
                op=node.op,
                arm=node.arm,
                robot_model=workcell.robot_model,
                wavefront_depth=depth_map.get(node.node_id, 0),
                start_pose=start_pose,
                goal_pose=goal_pose,
                q_start=tuple(float(v) for v in q_prev),
                q_goal=tuple(float(v) for v in q_goal),
                ik_pos_error_m=float(ik_res.pos_error_m),
                ik_rot_error_rad=float(ik_res.rot_error_rad),
                manipulability=float(ik_res.manipulability),
                duration_s=float(t_arr[-1]) if t_arr.size > 0 else float(node.duration_s),
                input_shaper=shaper_used,
                peak_lat_accel_m_s2=peak_lat,
                omega_11_rad_s=omega_val,
                damping_ratio=zeta_val,
                eta_over_headspace=eta_ratio_val,
                spilled=spilled_flag,
            )
        )
        arm_pose[node.arm] = goal_pose
        arm_q[node.arm] = q_goal

    return segments


# ---------------------------------------------------------------------------
# Pluggable LLM Structured JSON Backend + Natural-Language Discourse Parser
# ---------------------------------------------------------------------------

BIMANUAL_EXTRACTION_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["protocol_id", "nodes"],
    "properties": {
        "protocol_id": {"type": "string"},
        "containers": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "required": ["container_id", "cap_state", "volume_ul", "capacity_ul"],
                "properties": {
                    "container_id": {"type": "string"},
                    "labware_kind": {"type": "string"},
                    "cap_state": {"type": "string", "enum": ["closed", "open"]},
                    "volume_ul": {"type": "number"},
                    "capacity_ul": {"type": "number"},
                    "liquid_id": {"type": "string"},
                },
            },
        },
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["node_id", "op", "arm", "duration_s"],
                "properties": {
                    "node_id": {"type": "string"},
                    "op": {"type": "string", "enum": list(VALID_BIMANUAL_OPS)},
                    "arm": {"type": "string", "enum": ["left_arm", "right_arm"]},
                    "duration_s": {"type": "number"},
                    "container": {"type": ["string", "null"]},
                    "source": {"type": ["string", "null"]},
                    "target": {"type": ["string", "null"]},
                    "pipette_id": {"type": ["string", "null"]},
                    "tip_id": {"type": ["string", "null"]},
                    "volume_ul": {"type": ["number", "null"]},
                    "liquid_id": {"type": ["string", "null"]},
                    "mix_cycles": {"type": ["integer", "null"]},
                    "temperature_c": {"type": ["number", "null"]},
                    "peak_lat_accel_m_s2": {"type": ["number", "null"]},
                    "tool_tilt_deg": {"type": "number"},
                    "input_shaper": {"type": "string", "enum": ["none", "ZV", "ZVD", "EI"]},
                    "description": {"type": "string"},
                },
            },
        },
    },
}

LLMCallableHook = Callable[[str, Optional[str], Dict[str, Any]], Dict[str, Any] | str]


class LLMBimanualBackend:
    """Pluggable OpenAI / Gemini / Anthropic stdlib HTTPS JSON-schema client + test hook."""

    def __init__(
        self,
        *,
        provider: Literal["auto", "deterministic", "openai", "gemini", "anthropic", "callable"] = "auto",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        callable_fn: Optional[LLMCallableHook] = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.callable_fn = callable_fn
        self.timeout_s = float(timeout_s)

    def _resolve_active_provider(self) -> str:
        if self.callable_fn is not None:
            return "callable"
        if self.provider != "auto":
            return self.provider
        if self.api_key or os.environ.get("OPENAI_API_KEY"):
            return "openai"
        if os.environ.get("GEMINI_API_KEY"):
            return "gemini"
        if os.environ.get("ANTHROPIC_API_KEY"):
            return "anthropic"
        return "deterministic"

    def extract_dag_draft(
        self,
        instruction_text: str,
        *,
        feedback_prompt: Optional[str] = None,
        initial_containers: Optional[Mapping[str, ContainerSpec]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Invoke configured LLM provider (or callable hook) for structured DAG draft JSON.

        Returns `None` when running in offline `"deterministic"` mode so the deterministic
        bimanual discourse parser handles extraction directly.
        """
        active = self._resolve_active_provider()
        if active == "deterministic":
            return None

        if active == "callable":
            assert self.callable_fn is not None
            raw = self.callable_fn(instruction_text, feedback_prompt, BIMANUAL_EXTRACTION_JSON_SCHEMA)
            if isinstance(raw, str):
                return json.loads(raw)
            return dict(raw)

        sys_prompt = (
            "You are a formal bimanual laboratory robotics compiler emitting JSON conforming "
            "strictly to autolab-protocol-dag/v1. Model left_arm (container fixture, uncap/close_cap, "
            "vortex/transport) and right_arm (pipette, attach_tip, aspirate, dispense, drop_tip). "
            "Output ONLY valid JSON."
        )
        user_msg = f"Instruction:\n{instruction_text}"
        if initial_containers:
            user_msg += "\nInitial containers:\n" + json.dumps(
                {k: v.to_dict() for k, v in initial_containers.items()}
            )
        if feedback_prompt:
            user_msg += f"\n\nFormal Verifier Counterexamples to Repair:\n{feedback_prompt}"

        if active == "openai":
            key = self.api_key or os.environ.get("OPENAI_API_KEY", "")
            if not key:
                raise BimanualCompilationError("OPENAI_API_KEY is required for provider='openai'.")
            url = (self.base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
            url = f"{url}/chat/completions"
            body = {
                "model": _resolve_llm_model(self.model),
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "bimanual_protocol_dag",
                        "schema": BIMANUAL_EXTRACTION_JSON_SCHEMA,
                    },
                },
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)

        if active == "gemini":
            key = self.api_key or os.environ.get("GEMINI_API_KEY", "")
            if not key:
                raise BimanualCompilationError("GEMINI_API_KEY is required for provider='gemini'.")
            model_name = _resolve_llm_model(self.model)
            base = (
                self.base_url
                or f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            )
            sep = "&" if "?" in base else "?"
            url = f"{base}{sep}key={key}"
            body = {
                "systemInstruction": {"parts": [{"text": sys_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text_out = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text_out)

        if active == "anthropic":
            key = self.api_key or os.environ.get("ANTHROPIC_API_KEY", "")
            if not key:
                raise BimanualCompilationError("ANTHROPIC_API_KEY is required for provider='anthropic'.")
            url = self.base_url or "https://api.anthropic.com/v1/messages"
            body = {
                "model": _resolve_llm_model(self.model),
                "max_tokens": 2048,
                "temperature": 0.0,
                "system": sys_prompt,
                "messages": [{"role": "user", "content": user_msg}],
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text_out = data["content"][0]["text"]
            return json.loads(text_out)

        raise BimanualCompilationError(f"Unknown LLM provider {active!r}")


_CONTAINER_TOKEN_RE = re.compile(
    r"\b((?:tube|plate|vial|bottle|falcon|reservoir|trough|well)[_\-A-Za-z0-9]*)\b",
    re.IGNORECASE,
)


def _extract_containers_in_order(clause: str) -> List[str]:
    out: List[str] = []
    for m in _CONTAINER_TOKEN_RE.finditer(clause):
        tok = m.group(1)
        if tok.lower() in ("tube", "plate", "vial", "bottle", "reservoir", "trough", "well"):
            continue
        if tok not in out:
            out.append(tok)
    return out


def _extract_liquid_id(clause: str) -> str:
    low = clause.lower()
    if "pbs" in low or "tween" in low or "lysis" in low:
        return "pbs_surfactant"
    if "glycerol" in low or "dmso" in low:
        return "glycerol_50pct"
    return "water"


def _split_temporal_segments(text: str) -> List[str]:
    """Reorder retroactive `'Before X, Y'` / `'X after Y'` clauses into causal execution order."""
    # Split top-level semicolon / sentence boundaries first
    raw_parts = [p.strip() for p in re.split(r";|\.\s+", text) if p.strip()]
    ordered_clauses: List[str] = []

    for part in raw_parts:
        # Strip leading sequential markers ("afterwards", "then", "subsequently", "finally")
        cleaned = re.sub(
            r"^(?:afterwards|afterward|subsequently|next|then|finally|thereafter)\s*,?\s*",
            "",
            part,
            flags=re.IGNORECASE,
        ).strip()

        # Pattern A: "Before <delayed>, <prerequisite>" or "Prior to <delayed>, <prerequisite>"
        m_before = re.match(
            r"^(?:before|prior\s+to)\s+([^,]+),\s*(.+)$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m_before:
            delayed_clause = m_before.group(1).strip()
            prereq_clause = m_before.group(2).strip()
            ordered_clauses.append(prereq_clause)
            ordered_clauses.append(delayed_clause)
            continue

        # Pattern B: "<delayed> after <prerequisite>" (when not "afterwards")
        m_after = re.match(
            r"^(.+?)\s+after\s+(?!\d)(.+)$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m_after:
            delayed_clause = m_after.group(1).strip()
            prereq_clause = m_after.group(2).strip()
            ordered_clauses.append(prereq_clause)
            ordered_clauses.append(delayed_clause)
            continue

        ordered_clauses.append(cleaned)

    return ordered_clauses


def _parse_deterministic_bimanual_prose(
    text: str,
    *,
    protocol_id: str = "compiled_bimanual_protocol",
    initial_containers: Optional[Mapping[str, ContainerSpec]] = None,
) -> Tuple[BimanualProtocolDAG, Dict[str, Any]]:
    """Deterministic discourse-aware natural-language bimanual manipulation parser."""
    RejectVagueManipulationRule.check_text(text)

    ordered_segments = _split_temporal_segments(text)
    full_remaining_lower = [seg.lower() for seg in ordered_segments]

    containers: Dict[str, ContainerSpec] = dict(initial_containers or {})
    for m in _CONTAINER_TOKEN_RE.finditer(text):
        tok = m.group(1)
        if tok.lower() not in ("tube", "plate", "vial", "bottle", "reservoir", "trough", "well") and tok not in containers:
            containers[tok] = default_container_spec(tok)
    # Detect explicit "open <container>" or "uncapped <container>" initial modifier in prose
    for cid, cspec in list(containers.items()):
        if re.search(rf"\b(?:open|uncapped)\s+{re.escape(cid)}\b", text, re.IGNORECASE):
            m_contain = re.search(
                rf"{re.escape(cid)}\s*(?:\(|containing|with)\s*(\d+(?:\.\d+)?)\s*(?:nl|nL|ul|uL|µl|µL|μl|μL|ml|mL)",
                text,
                re.IGNORECASE,
            )
            init_vol = (
                UnitShorthandCanonicalRule.parse_volume_ul(m_contain.group(0))
                if m_contain
                else max(cspec.volume_ul, 200.0)
            )
            inferred_liq = _extract_liquid_id(text)
            eff_v = float(init_vol if init_vol is not None else 200.0)
            containers[cid] = dataclasses.replace(
                cspec,
                cap_state="open",
                volume_ul=eff_v,
                capacity_ul=max(cspec.capacity_ul, eff_v * 1.25),
                liquid_id=inferred_liq,
            )

    nodes: List[BimanualNode] = []
    node_seq = 0
    tip_seq = 0
    held_by_arm: Dict[ArmId, Optional[str]] = {"left_arm": None, "right_arm": None}
    pipette_on_arm: Dict[ArmId, Optional[str]] = {"left_arm": None, "right_arm": None}
    tip_on_arm: Dict[ArmId, bool] = {"left_arm": False, "right_arm": False}
    pending_transfer: Optional[Dict[str, Any]] = None
    canonical_notes: List[str] = []

    def _next_id(stem: str) -> str:
        nonlocal node_seq
        nid = f"n{node_seq}_{stem}"
        node_seq += 1
        return nid

    for seg_idx, segment in enumerate(ordered_segments):
        later_text = " ; ".join(full_remaining_lower[seg_idx + 1 :])
        # Split concurrent "while / whilst / in parallel with / simultaneously / meanwhile" branches
        parallel_branches = [
            b.strip()
            for b in re.split(
                r"\b(?:while|whilst|in\s+parallel\s+with|simultaneously(?:\s+with)?|meanwhile|concurrently(?:\s+with)?)\b",
                segment,
                flags=re.IGNORECASE,
            )
            if b.strip()
        ]

        for branch in parallel_branches:
            # Split sequential intra-branch actions on "and then", "then", or "and <verb>"
            sub_actions = [
                s.strip()
                for s in re.split(
                    r"\b(?:and\s+then|followed\s+by|then)\b|"
                    r"\band\s+(?=(?:uncap|open|recap|close|vortex|centrifuge|aspirat|dispens|drop|eject|attach|pick|move|transport|release|mix)\w*\b)",
                    branch,
                    flags=re.IGNORECASE,
                )
                if s.strip()
            ]

            for act in sub_actions:
                low = act.lower()
                c_list = _extract_containers_in_order(act)
                vol_ul = UnitShorthandCanonicalRule.parse_volume_ul(act)
                temp_c = UnitShorthandCanonicalRule.parse_temperature_c(act)
                mix_n = UnitShorthandCanonicalRule.parse_mix_cycles(act)
                liq_id = _extract_liquid_id(act)
                if temp_c is not None:
                    canonical_notes.append(f"temperature_c={temp_c}")
                if vol_ul is not None:
                    canonical_notes.append(f"volume_ul={vol_ul}")

                # 1. Uncap / Open cap
                if re.search(r"\b(?:uncap\w*|open\s+(?:the\s+)?cap|unscrew\w*)\b", low):
                    cid = c_list[0] if c_list else "tube_A"
                    arm = SingleHandActuatorRule.infer_arm_from_clause(act, op="uncap")
                    if held_by_arm[arm] is not None and held_by_arm[arm] != cid:
                        prev_c = held_by_arm[arm]
                        assert prev_c is not None
                        nodes.append(
                            BimanualNode(
                                node_id=_next_id(f"release_{prev_c}"),
                                op="release_container",
                                arm=arm,
                                container=prev_c,
                                duration_s=1.0,
                                description=f"{arm} releases {prev_c}.",
                            )
                        )
                        held_by_arm[arm] = None
                    if held_by_arm[arm] != cid:
                        nodes.append(
                            BimanualNode(
                                node_id=_next_id(f"grasp_{cid}"),
                                op="grasp_container",
                                arm=arm,
                                container=cid,
                                duration_s=1.2,
                                temperature_c=temp_c,
                                description=f"{arm} grasps {cid}.",
                            )
                        )
                        held_by_arm[arm] = cid
                    nodes.append(
                        BimanualNode(
                            node_id=_next_id(f"uncap_{cid}"),
                            op="uncap",
                            arm=arm,
                            container=cid,
                            duration_s=1.5,
                            temperature_c=temp_c,
                            description=f"{arm} uncaps {cid}.",
                        )
                    )
                    continue

                # 2. Recap / Close cap
                if re.search(r"\b(?:recap\w*|close\s+(?:the\s+)?cap|cap\s+|seal\w*)\b", low) and not re.search(
                    r"\buncap\w*\b", low
                ):
                    cid = c_list[0] if c_list else (held_by_arm["left_arm"] or "tube_A")
                    arm = SingleHandActuatorRule.infer_arm_from_clause(act, op="close_cap")
                    if held_by_arm[arm] is None:
                        nodes.append(
                            BimanualNode(
                                node_id=_next_id(f"grasp_{cid}"),
                                op="grasp_container",
                                arm=arm,
                                container=cid,
                                duration_s=1.2,
                                description=f"{arm} grasps {cid} for recapping.",
                            )
                        )
                        held_by_arm[arm] = cid
                    nodes.append(
                        BimanualNode(
                            node_id=_next_id(f"recap_{cid}"),
                            op="close_cap",
                            arm=arm,
                            container=cid,
                            duration_s=1.4,
                            description=f"{arm} recaps {cid}.",
                        )
                    )
                    continue

                # 3. Pick up pipette / Attach sterile tip
                if re.search(r"\b(?:attach\w*|mount\w*|seat\w*)\s+(?:a\s+)?(?:sterile\s+|fresh\s+|new\s+)?tip\b", low):
                    arm = SingleHandActuatorRule.infer_arm_from_clause(act, op="attach_tip")
                    pip_id = pipette_on_arm[arm] or "p200"
                    if pipette_on_arm[arm] is None:
                        nodes.append(
                            BimanualNode(
                                node_id=_next_id(f"pickup_{pip_id}"),
                                op="pick_up_pipette",
                                arm=arm,
                                pipette_id=pip_id,
                                duration_s=1.1,
                                description=f"{arm} picks up {pip_id}.",
                            )
                        )
                        pipette_on_arm[arm] = pip_id
                    tip_seq += 1
                    tid = f"{pip_id}_tip_{tip_seq}"
                    nodes.append(
                        BimanualNode(
                            node_id=_next_id("attach_tip"),
                            op="attach_tip",
                            arm=arm,
                            pipette_id=pip_id,
                            tip_id=tid,
                            duration_s=1.4,
                            description=f"{arm} attaches sterile tip {tid}.",
                        )
                    )
                    tip_on_arm[arm] = True
                    continue

                if re.search(r"\bpick\s*up\s+(?:the\s+)?pipette\b", low):
                    arm = SingleHandActuatorRule.infer_arm_from_clause(act, op="pick_up_pipette")
                    pip_id = "p1000" if "1000" in low else "p200"
                    nodes.append(
                        BimanualNode(
                            node_id=_next_id(f"pickup_{pip_id}"),
                            op="pick_up_pipette",
                            arm=arm,
                            pipette_id=pip_id,
                            duration_s=1.1,
                        )
                    )
                    pipette_on_arm[arm] = pip_id
                    continue

                # 4. Vortex / Centrifuge
                if re.search(r"\b(?:vortex\w*|centrifug\w*|spin\w*)\b", low):
                    op_kind: BimanualOp = "centrifuge" if re.search(r"\b(?:centrifug\w*|spin\w*)\b", low) else "vortex"
                    cid = c_list[0] if c_list else (held_by_arm["left_arm"] or "tube_A")
                    arm = SingleHandActuatorRule.infer_arm_from_clause(act, op=op_kind)
                    dur_s = UnitShorthandCanonicalRule.parse_duration_s(act, default_s=5.0)
                    assert dur_s is not None
                    nodes.append(
                        BimanualNode(
                            node_id=_next_id(f"{op_kind}_{cid}"),
                            op=op_kind,
                            arm=arm,
                            container=cid,
                            duration_s=dur_s,
                            temperature_c=temp_c,
                            description=f"{arm} executes {op_kind} on {cid} for {dur_s:g} s.",
                        )
                    )
                    continue

                # 5. Aspirate / Transfer
                if re.search(r"\b(?:aspirat\w*|transfer\w*|draw\w*)\b", low):
                    if vol_ul is None:
                        raise VagueManipulationSpecError(
                            f"Missing explicit numeric microliter/milliliter volume in liquid action: {act!r}."
                        )
                    arm = SingleHandActuatorRule.infer_arm_from_clause(act, op="aspirate")
                    pip_id = "p1000" if vol_ul > 200.0 else (pipette_on_arm[arm] or "p200")
                    if pip_id == "p1000" and pipette_on_arm[arm] != "p1000":
                        pipette_on_arm[arm] = None
                    src = c_list[0] if c_list else "tube_A"
                    tgt = c_list[1] if len(c_list) >= 2 else None
                    if src in containers and containers[src].volume_ul < vol_ul:
                        containers[src] = dataclasses.replace(
                            containers[src],
                            volume_ul=max(vol_ul * 2.0, 500.0),
                            capacity_ul=max(containers[src].capacity_ul, vol_ul * 3.0),
                            liquid_id=liq_id,
                        )
                    elif src in containers:
                        containers[src] = dataclasses.replace(containers[src], liquid_id=liq_id)

                    nodes.append(
                        BimanualNode(
                            node_id=_next_id(f"aspirate_{src}"),
                            op="aspirate",
                            arm=arm,
                            source=src,
                            pipette_id=pip_id,
                            volume_ul=vol_ul,
                            liquid_id=liq_id,
                            temperature_c=temp_c,
                            duration_s=1.6,
                            description=f"{arm} aspirates {vol_ul:g} uL {liq_id} from {src}.",
                        )
                    )

                    # Check whether a later segment explicitly handles dispensing into tgt
                    later_has_dispense = bool(
                        tgt
                        and re.search(rf"\bdispens\w*.*\b{re.escape(tgt.lower())}\b", later_text)
                    )
                    if tgt and not later_has_dispense and ("transfer" in low or "into" in low or "to " in low):
                        # Emit post-aspirate recap (if tube was uncapped) + move_se3 + dispense + optional mix + drop_tip
                        if src in containers and infer_labware_kind(src).startswith("tube"):
                            helper: ArmId = "left_arm" if arm == "right_arm" else "right_arm"
                            nodes.append(
                                BimanualNode(
                                    node_id=_next_id(f"recap_{src}"),
                                    op="close_cap",
                                    arm=helper,
                                    container=src,
                                    duration_s=1.4,
                                    description=f"{helper} recaps {src}.",
                                )
                            )
                        nodes.append(
                            BimanualNode(
                                node_id=_next_id(f"move_{tgt}"),
                                op="move_se3",
                                arm=arm,
                                target=tgt,
                                pipette_id=pip_id,
                                duration_s=1.3,
                            )
                        )
                        nodes.append(
                            BimanualNode(
                                node_id=_next_id(f"dispense_{tgt}"),
                                op="dispense",
                                arm=arm,
                                target=tgt,
                                pipette_id=pip_id,
                                volume_ul=vol_ul,
                                liquid_id=liq_id,
                                temperature_c=temp_c,
                                duration_s=1.5,
                            )
                        )
                        if mix_n is not None:
                            nodes.append(
                                BimanualNode(
                                    node_id=_next_id(f"mix_{tgt}"),
                                    op="mix",
                                    arm=arm,
                                    container=tgt,
                                    pipette_id=pip_id,
                                    mix_cycles=mix_n,
                                    duration_s=1.2,
                                )
                            )
                        nodes.append(
                            BimanualNode(
                                node_id=_next_id("drop_tip"),
                                op="drop_tip",
                                arm=arm,
                                pipette_id=pip_id,
                                duration_s=0.9,
                            )
                        )
                        tip_on_arm[arm] = False
                        pending_transfer = None
                    else:
                        pending_transfer = {
                            "volume_ul": vol_ul,
                            "target": tgt,
                            "liquid_id": liq_id,
                            "pipette_id": pip_id,
                            "arm": arm,
                        }
                    continue

                # 6. Dispense / Add
                if re.search(r"\b(?:dispens\w*|add\w*|aliquot\w*)\b", low):
                    eff_vol = vol_ul if vol_ul is not None else (
                        float(pending_transfer["volume_ul"]) if pending_transfer is not None else None
                    )
                    if eff_vol is None:
                        raise VagueManipulationSpecError(
                            f"Dispense step {act!r} specifies no numeric volume and has no pending aspirate."
                        )
                    tgt = c_list[0] if c_list else (
                        str(pending_transfer["target"]) if pending_transfer and pending_transfer.get("target") else "plate_B"
                    )
                    arm = SingleHandActuatorRule.infer_arm_from_clause(act, op="dispense")
                    pip_id = (
                        str(pending_transfer["pipette_id"])
                        if pending_transfer and pending_transfer.get("pipette_id")
                        else ("p1000" if eff_vol > 200.0 else "p200")
                    )
                    eff_liq = (
                        str(pending_transfer["liquid_id"])
                        if pending_transfer and pending_transfer.get("liquid_id")
                        else liq_id
                    )
                    if tgt in containers and containers[tgt].capacity_ul < containers[tgt].volume_ul + eff_vol:
                        containers[tgt] = dataclasses.replace(
                            containers[tgt],
                            capacity_ul=max(containers[tgt].capacity_ul, containers[tgt].volume_ul + eff_vol * 2.0),
                        )
                    nodes.append(
                        BimanualNode(
                            node_id=_next_id(f"move_{tgt}"),
                            op="move_se3",
                            arm=arm,
                            target=tgt,
                            pipette_id=pip_id,
                            duration_s=1.3,
                            description=f"{arm} moves SE(3) to {tgt}.",
                        )
                    )
                    nodes.append(
                        BimanualNode(
                            node_id=_next_id(f"dispense_{tgt}"),
                            op="dispense",
                            arm=arm,
                            target=tgt,
                            pipette_id=pip_id,
                            volume_ul=eff_vol,
                            liquid_id=eff_liq,
                            temperature_c=temp_c,
                            duration_s=1.5,
                            description=f"{arm} dispenses {eff_vol:g} uL into {tgt}.",
                        )
                    )
                    if mix_n is not None:
                        nodes.append(
                            BimanualNode(
                                node_id=_next_id(f"mix_{tgt}"),
                                op="mix",
                                arm=arm,
                                container=tgt,
                                pipette_id=pip_id,
                                mix_cycles=mix_n,
                                duration_s=1.2,
                                description=f"{arm} mixes {tgt} ({mix_n}x).",
                            )
                        )
                    if not re.search(r"\b(?:drop|eject)\s+tip\b", later_text):
                        nodes.append(
                            BimanualNode(
                                node_id=_next_id("drop_tip"),
                                op="drop_tip",
                                arm=arm,
                                pipette_id=pip_id,
                                duration_s=0.9,
                                description=f"{arm} drops used tip into waste.",
                            )
                        )
                        tip_on_arm[arm] = False
                    pending_transfer = None
                    continue

                # 7. Standalone Mix
                if mix_n is not None or re.search(r"\bmix\w*\b", low):
                    cid = c_list[0] if c_list else "plate_B"
                    arm = SingleHandActuatorRule.infer_arm_from_clause(act, op="mix")
                    nodes.append(
                        BimanualNode(
                            node_id=_next_id(f"mix_{cid}"),
                            op="mix",
                            arm=arm,
                            container=cid,
                            pipette_id=pipette_on_arm[arm] or "p200",
                            mix_cycles=mix_n or 3,
                            duration_s=1.2,
                        )
                    )
                    continue

                # 8. Grasp container
                if re.search(r"\bgrasp\w*|grab\w*|hold\w*\b", low):
                    cid = c_list[0] if c_list else "tube_A"
                    arm = SingleHandActuatorRule.infer_arm_from_clause(act, op="grasp_container")
                    nodes.append(
                        BimanualNode(
                            node_id=_next_id(f"grasp_{cid}"),
                            op="grasp_container",
                            arm=arm,
                            container=cid,
                            duration_s=1.2,
                        )
                    )
                    held_by_arm[arm] = cid
                    continue

                # 9. Transport / Move container in SE(3)
                if re.search(r"\b(?:move\w*|transport\w*|carry\w*)\b", low):
                    cid = c_list[0] if c_list else held_by_arm["left_arm"]
                    arm = SingleHandActuatorRule.infer_arm_from_clause(act, op="transport_container")
                    m_zone = re.search(
                        r"\b(?:to|into)\s+(zone:[A-Za-z0-9_]+|hotel|waste|vortex|centrifuge|[A-Za-z0-9_]+)\b",
                        act,
                        re.IGNORECASE,
                    )
                    raw_dest = m_zone.group(1) if m_zone else "zone:hotel"
                    dest = (
                        f"zone:{raw_dest.lower()}"
                        if raw_dest.lower() in ("hotel", "waste", "vortex", "centrifuge")
                        else raw_dest
                    )
                    if cid and held_by_arm[arm] != cid:
                        nodes.append(
                            BimanualNode(
                                node_id=_next_id(f"grasp_{cid}"),
                                op="grasp_container",
                                arm=arm,
                                container=cid,
                                duration_s=1.2,
                            )
                        )
                        held_by_arm[arm] = cid
                    nodes.append(
                        BimanualNode(
                            node_id=_next_id(f"transport_{cid or dest}"),
                            op="transport_container" if cid else "move_se3",
                            arm=arm,
                            container=cid,
                            target=dest,
                            duration_s=1.8,
                        )
                    )
                    continue

                # 10. Drop / Eject tip
                if re.search(r"\b(?:drop|eject|discard)\s+(?:the\s+)?tip\b", low):
                    arm = SingleHandActuatorRule.infer_arm_from_clause(act, op="drop_tip")
                    nodes.append(
                        BimanualNode(
                            node_id=_next_id("drop_tip"),
                            op="drop_tip",
                            arm=arm,
                            pipette_id=pipette_on_arm[arm] or "p200",
                            duration_s=0.9,
                        )
                    )
                    tip_on_arm[arm] = False
                    continue

    if not nodes:
        raise BimanualCompilationError(
            f"Could not extract any actionable bimanual primitives from instruction: {text!r}"
        )

    draft_dag = build_bimanual_dag_from_steps(
        nodes,
        protocol_id=protocol_id,
        containers=containers,
        auto_infer_hazards=True,
        transitive_reduce=True,
    )
    meta = {
        "rules_applied": [
            RejectVagueManipulationRule.RULE_ID,
            UnitShorthandCanonicalRule.RULE_ID,
            SingleHandActuatorRule.RULE_ID,
        ],
        "ordered_discourse_segments": ordered_segments,
        "canonical_notes": canonical_notes,
    }
    return draft_dag, meta


@dataclass(frozen=True)
class BimanualCompilationResult:
    """End-to-end output of `LLMBimanualDAGCompiler` / `compile_bimanual_instructions`."""

    dag: BimanualProtocolDAG
    verification: BimanualVerificationReport
    se3_segments: Tuple[LoweredSE3Segment, ...]
    repair_history: Tuple[Dict[str, Any], ...]
    normalized_metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dag": self.dag.to_dict(),
            "verification": self.verification.to_dict(),
            "se3_segments": [s.to_dict() for s in self.se3_segments],
            "repair_history": list(self.repair_history),
            "normalized_metadata": dict(self.normalized_metadata),
        }


class LLMBimanualDAGCompiler:
    """Compiles non-standard wet-lab manipulation instructions into a verified `BimanualProtocolDAG`."""

    def __init__(
        self,
        backend: Optional[LLMBimanualBackend] = None,
        *,
        max_repairs: int = 3,
        robot_model: Literal["ur5e", "panda"] = "ur5e",
        lower_se3: bool = True,
    ) -> None:
        self.backend = backend or LLMBimanualBackend(provider="auto")
        self.max_repairs = int(max_repairs)
        self.robot_model: Literal["ur5e", "panda"] = robot_model
        self.lower_se3 = bool(lower_se3)

    def _draft_dict_to_dag(
        self,
        draft: Mapping[str, Any],
        *,
        protocol_id: str,
        initial_containers: Optional[Mapping[str, ContainerSpec]],
    ) -> BimanualProtocolDAG:
        containers = dict(initial_containers or {})
        for cid, cdict in (draft.get("containers") or {}).items():
            containers[str(cid)] = ContainerSpec.from_dict(cdict)
        raw_nodes = [BimanualNode.from_dict(nd) for nd in draft.get("nodes", ())]
        raw_edges_data = draft.get("edges")
        if raw_edges_data is not None:
            raw_edges = [BimanualEdge.from_dict(ed) for ed in raw_edges_data]
            return BimanualProtocolDAG(
                protocol_id=str(draft.get("protocol_id", protocol_id)),
                nodes=tuple(raw_nodes),
                edges=tuple(raw_edges),
                containers=containers,
            )
        return build_bimanual_dag_from_steps(
            raw_nodes,
            protocol_id=str(draft.get("protocol_id", protocol_id)),
            containers=containers,
            auto_infer_hazards=True,
            transitive_reduce=True,
        )

    def compile(
        self,
        instruction_text: str,
        *,
        protocol_id: str = "compiled_bimanual_protocol",
        initial_containers: Optional[Mapping[str, ContainerSpec]] = None,
        max_repairs: Optional[int] = None,
        lower_se3: Optional[bool] = None,
        robot_model: Optional[Literal["ur5e", "panda"]] = None,
    ) -> BimanualCompilationResult:
        """Compile natural-language manipulation prose with CEGAR verifier-feedback repair."""
        # Always enforce fail-closed vague-quantity rejection upfront
        RejectVagueManipulationRule.check_text(instruction_text)

        eff_repairs = self.max_repairs if max_repairs is None else int(max_repairs)
        eff_lower = self.lower_se3 if lower_se3 is None else bool(lower_se3)
        eff_robot: Literal["ur5e", "panda"] = self.robot_model if robot_model is None else robot_model

        llm_draft = self.backend.extract_dag_draft(
            instruction_text,
            feedback_prompt=None,
            initial_containers=initial_containers,
        )
        if llm_draft is not None:
            dag = self._draft_dict_to_dag(
                llm_draft,
                protocol_id=protocol_id,
                initial_containers=initial_containers,
            )
            norm_meta: Dict[str, Any] = {
                "backend": self.backend._resolve_active_provider(),
                "rules_applied": [
                    RejectVagueManipulationRule.RULE_ID,
                    SingleHandActuatorRule.RULE_ID,
                ],
            }
        else:
            dag, norm_meta = _parse_deterministic_bimanual_prose(
                instruction_text,
                protocol_id=protocol_id,
                initial_containers=initial_containers,
            )
            norm_meta["backend"] = "deterministic"
            # Apply deterministic SloshSpeedCeilingRule on initial deterministic pass
            dag, shaped_init = SloshSpeedCeilingRule.apply_to_dag(dag)
            if shaped_init > 0:
                norm_meta["rules_applied"].append(SloshSpeedCeilingRule.RULE_ID)

        report = verify_bimanual_dag(dag)
        repair_history: List[Dict[str, Any]] = []

        round_idx = 0
        while not report.verified and round_idx < eff_repairs:
            round_idx += 1
            violation_codes = [v.code for v in report.violations]
            feedback_str = "\n".join(f"- [{v.code}] {v.message}" for v in report.violations)

            repaired_via_llm = False
            if self.backend._resolve_active_provider() != "deterministic":
                next_draft = self.backend.extract_dag_draft(
                    instruction_text,
                    feedback_prompt=feedback_str,
                    initial_containers=initial_containers,
                )
                if next_draft is not None:
                    cand_dag = self._draft_dict_to_dag(
                        next_draft,
                        protocol_id=protocol_id,
                        initial_containers=initial_containers,
                    )
                    cand_report = verify_bimanual_dag(cand_dag)
                    if cand_report.verified or len(cand_report.violations) < len(report.violations):
                        dag = cand_dag
                        report = cand_report
                        repaired_via_llm = True
                        repair_history.append(
                            {
                                "round": round_idx,
                                "mechanism": "llm_feedback",
                                "prior_violations": violation_codes,
                                "repairs": ["Applied LLM counterexample-guided JSON regeneration"],
                                "verified_after_round": report.verified,
                            }
                        )

            if not report.verified and not repaired_via_llm:
                dag, synth_actions = repair_dag_from_counterexamples(dag, report)
                report = verify_bimanual_dag(dag)
                repair_history.append(
                    {
                        "round": round_idx,
                        "mechanism": "cegar_interlock_synthesis",
                        "prior_violations": violation_codes,
                        "repairs": synth_actions,
                        "verified_after_round": report.verified,
                    }
                )
                if not synth_actions:
                    break

        if not report.verified:
            summary = "; ".join(f"{v.code}: {v.message}" for v in report.violations)
            raise BimanualCompilationError(
                f"Bimanual DAG failed formal verification after {round_idx} CEGAR repair round(s): {summary}"
            )

        segments: Tuple[LoweredSE3Segment, ...] = ()
        if eff_lower:
            segments = tuple(lower_dag_to_se3_segments(dag, robot_model=eff_robot))

        return BimanualCompilationResult(
            dag=dag,
            verification=report,
            se3_segments=segments,
            repair_history=tuple(repair_history),
            normalized_metadata=norm_meta,
        )


def compile_bimanual_instructions(
    instruction_text: str,
    *,
    backend: Optional[LLMBimanualBackend] = None,
    protocol_id: str = "compiled_bimanual_protocol",
    initial_containers: Optional[Mapping[str, ContainerSpec]] = None,
    max_repairs: int = 3,
    lower_se3: bool = True,
    robot_model: Literal["ur5e", "panda"] = "ur5e",
) -> BimanualCompilationResult:
    """Convenience entrypoint compiling non-standard bimanual instructions to a verified SE(3) DAG."""
    compiler = LLMBimanualDAGCompiler(
        backend=backend,
        max_repairs=max_repairs,
        robot_model=robot_model,
        lower_se3=lower_se3,
    )
    return compiler.compile(
        instruction_text,
        protocol_id=protocol_id,
        initial_containers=initial_containers,
    )


# ---------------------------------------------------------------------------
# Command-Line Interface (`python -m lab_hands.protocol_dag`)
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for `python -m lab_hands.protocol_dag`."""
    parser = argparse.ArgumentParser(
        prog="python -m lab_hands.protocol_dag",
        description="Bimanual Action-to-SE(3) Manipulation DAG Compiler & Formal Verifier (autolab-protocol-dag/v1).",
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default=None,
        help="Natural-language bimanual benchtop manipulation instruction to compile and verify.",
    )
    parser.add_argument(
        "--verify-json",
        type=str,
        default=None,
        help="Path to an existing autolab-protocol-dag/v1 JSON file to verify formally.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "mermaid", "dot", "summary"),
        default="json",
        help="Output serialization format (default: json).",
    )
    parser.add_argument(
        "--robot",
        choices=("ur5e", "panda"),
        default="ur5e",
        help="Cobot kinematic chain for SE(3) DLS IK + Bessel/ZVD lowering (default: ur5e).",
    )
    parser.add_argument(
        "--no-se3",
        action="store_true",
        help="Skip SE(3) trajectory lowering and output only the verified DAG + certificate.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional file path to write serialized output.",
    )
    args = parser.parse_args(argv)

    try:
        if args.verify_json is not None:
            raw_data = json.loads(Path(args.verify_json).read_text(encoding="utf-8"))
            if "dag" in raw_data and isinstance(raw_data["dag"], dict):
                raw_data = raw_data["dag"]
            dag = BimanualProtocolDAG.from_dict(raw_data)
            report = verify_bimanual_dag(dag)
            if args.format == "mermaid":
                rendered = dag.to_mermaid()
            elif args.format == "dot":
                rendered = dag.to_dot()
            elif args.format == "summary":
                rendered = (
                    f"protocol_id={dag.protocol_id} verified={report.verified} "
                    f"nodes={len(dag.nodes)} edges={len(dag.edges)} "
                    f"speedup={dag.parallelism_speedup:.2f}x violations={len(report.violations)}"
                )
            else:
                rendered = json.dumps({"dag": dag.to_dict(), "verification": report.to_dict()}, indent=2)
            if args.output:
                Path(args.output).write_text(rendered + "\n", encoding="utf-8")
            else:
                print(rendered)
            return 0 if report.verified else 1

        if args.instruction is not None:
            res = compile_bimanual_instructions(
                args.instruction,
                lower_se3=(not args.no_se3),
                robot_model=args.robot,
            )
            dag = res.dag
            report = res.verification
            payload = res.to_dict()
        else:
            dag = build_canonical_fork_join_demo_dag()
            report = verify_bimanual_dag(dag)
            segs = [] if args.no_se3 else [s.to_dict() for s in lower_dag_to_se3_segments(dag, robot_model=args.robot)]
            payload = {
                "dag": dag.to_dict(),
                "verification": report.to_dict(),
                "se3_segments": segs,
            }

        if args.format == "mermaid":
            rendered = dag.to_mermaid()
        elif args.format == "dot":
            rendered = dag.to_dot()
        elif args.format == "summary":
            rendered = (
                f"schema={dag.schema_version} protocol_id={dag.protocol_id} verified={report.verified} "
                f"nodes={len(dag.nodes)} wavefronts={len(dag.depth_layers)} "
                f"serial={dag.serial_makespan_s:.2f}s critical={dag.critical_path_s:.2f}s "
                f"speedup={dag.parallelism_speedup:.2f}x linearizations={report.linearizations_checked} "
                f"sha256={dag.dag_sha256[:16]}"
            )
        else:
            rendered = json.dumps(payload, indent=2)

        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
        return 0 if report.verified else 1
    except BimanualCompilationError as exc:
        err_obj = {"verified": False, "error": type(exc).__name__, "message": str(exc)}
        print(json.dumps(err_obj), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
