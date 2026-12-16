# NVIDIA Isaac Sim SimReady Wet-Lab Manipulation, Microduck Handoff SIL & Replicator Tutorial (`lab_hands.isaac_simready_world`)

`lab_hands/isaac_simready_world.py` implements an end-to-end **OpenUSD (`#usda 1.0`) Virtual Wet-Lab Workcell**, **Closed-Loop Microduck-to-Arm Stack-in-the-Loop (SIL) Handoff Verifier**, and **Omniverse Replicator-Compatible Synthetic Visuomotor Data Generator** (`lab-hands.isaac-simready-world/v1`) running deterministically across Linux, Windows, and macOS using pure Python 3.12 stdlib + `numpy>=1.26`.

---

## 1. Three-Stage Virtual World Architecture

```mermaid
flowchart TD
    subgraph S1["Step 1: Robot Articulation Import -> OpenUSD (#usda 1.0)"]
        U1["Microduck Courier URDF (7-DoF Dock + Bipedal + 4-Vial Backpack)"]
        U2["Bimanual Wet-Lab UR5e URDF (Dual 6-DoF + Vial Gripper + P300)"]
        SNAP["Isaac Sim 'Snap-to-Limits' Joint-Limit Inspector & Repair"]
        USD1["PhysicsArticulationRootAPI + PhysicsDriveAPI + Wrist RGB-D + 6-Axis F/T"]
        U1 --> SNAP
        U2 --> SNAP
        SNAP --> USD1
    end

    subgraph S2["Step 2: SimReady Wet-Lab Bench Scene"]
        ASSETS["6 Calibrated SimReady Assets: corning_96_wellplate, screw_cap_sample_vial, pipette_p300, tip_rack, centrifuge_bucket, obstacle_shield_screen"]
        PHYS["UsdPhysics Mass / Liquid Fill Inertia / Friction / Box & Cylinder Colliders"]
        PBR["UsdPreviewSurface PBR Shaders + Replicator Semantics.SemanticsAPI"]
        ASSETS --> PHYS --> PBR
    end

    subgraph S3["Step 3: Closed-Loop SIL Handoff & Replicator Visuomotor Data"]
        SIL["Microduck Arrival -> Kabsch-Umeyama 6D Fiducial Lock -> ZVD Slosh-Safe SE(3) Vial Handoff -> P300 96-Well Transfer"]
        DR["Domain Randomizer (Labware Poses, Liquid Fill Mass, Kelvin Lighting, Camera Pose/FOV)"]
        REP["Analytical Raycast RGB-D + Semantic/Instance Masks + Tight 2D/3D BBoxes + 6D Poses"]
        LEROBOT["HuggingFace LeRobot v2.1/v3.0 + DROID (obs, wrench_6d, delta_se3_action) Bundle"]
        SIL --> DR --> REP --> LEROBOT
    end

    USD1 --> S2 --> S3
```

---

## 2. Step-by-Step Guide

### Step 1: Robot Articulation Import & "Snap-to-Limits" Verification

`parse_urdf_articulation` imports both the **Microduck Courier Dock Robot** (`build_microduck_courier_urdf`, carrying 4 sample vials in its dorsal `vial_rack_backpack_4slot`) and the **Bimanual 6-DoF UR5e Wet-Lab Manipulator** (`build_bimanual_wetlab_urdf`, pairing `left_arm` parallel-jaw vial gripper with `right_arm` electronic `pipette_p300`, dual eye-in-hand wrist RGB-D `Camera` prims, and dual 6-axis `ForceTorque6Axis` wrist wrench sensors).

Before physics compilation, `verify_and_snap_joint_limits` replicates NVIDIA Isaac Sim's URDF Importer **"Snap-to-Limits"** preflight gate:
- Fails closed on malformed inverted URDF limits ($\underline{q}_i > \overline{q}_i$) or non-tree kinematic topologies.
- Quantifies exact per-joint out-of-range violations $\delta_i = \max(0,\, \underline{q}_i - q_i,\, q_i - \overline{q}_i)$ and clamps drive targets into $[\underline{q}_i + \epsilon,\, \overline{q}_i - \epsilon]$ prior to writing `drive:angular:physics:targetPosition` and `drive:linear:physics:targetPosition`.

```python
from lab_hands.isaac_simready_world import (
    build_bimanual_wetlab_urdf,
    build_microduck_courier_urdf,
    parse_urdf_articulation,
    verify_and_snap_joint_limits,
)

microduck = parse_urdf_articulation(
    build_microduck_courier_urdf(),
    prim_name="MicroduckCourier",
    semantic_class="microduck_courier",
)
snap = verify_and_snap_joint_limits(microduck, {"left_hip_pitch": 1.85, "dock_slide_x": -0.95})
assert snap.snapped_within_limits is True
print(snap.num_snapped_joints, snap.per_joint_violations)
```

---

### Step 2: SimReady Wet-Lab Bench Scene (`#usda 1.0`)

`build_isaac_simready_world()` populates a unified metric Z-up OpenUSD (`#usda 1.0`, `metersPerUnit = 1.0`, `kilogramsPerUnit = 1.0`) stage containing all six SimReady laboratory asset classes:

| SimReady Semantic Class (`SemanticsAPI`) | Collider Geometry | Calibrated Dimensions | Dry + Liquid Mass (`UsdPhysics`) | Static / Dynamic Friction | PBR Material (`UsdPreviewSurface`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `corning_96_wellplate` | `Cube` (`boundingCube`) | `127.76 x 85.48 x 14.22 mm` | `0.054 kg` + well fill mass | `0.45 / 0.38` | Clear polystyrene (`ior=1.59, opacity=0.82`) |
| `screw_cap_sample_vial` (x4 in backpack) | `Cylinder` (`boundingCylinder`) | `R_out=8.0 mm, R_bore=7.2 mm, H=44.0 mm` | `0.0085 kg` + $\rho V_{\text{fill}}$ | `0.58 / 0.48` | Borosilicate + blue collar (`ior=1.47, opacity=0.88`) |
| `pipette_p300` | `Cylinder` (`boundingCylinder`) | `R=15.0 mm, H=115.0 mm` | `0.115 kg` | `0.58 / 0.48` | Matte graphite polymer (`roughness=0.34, metallic=0.18`) |
| `tip_rack` | `Cube` (`boundingCube`) | `127.76 x 85.48 x 64.70 mm` | `0.185 kg` | `0.52 / 0.44` | High-visibility amber polypropylene (`roughness=0.30`) |
| `centrifuge_bucket` | `Cylinder` (`boundingCylinder`) | `R=42.0 mm, H=88.0 mm` | `0.320 kg` | `0.48 / 0.40` | Brushed anodized aluminum (`metallic=0.82, roughness=0.22`) |
| `obstacle_shield_screen` | `Cube` (`boundingCube`) | `20.0 x 210.0 x 165.0 mm` | `1.250 kg` (static barrier) | `0.65 / 0.55` | Translucent biohazard polycarbonate (`opacity=0.58`) |

```python
from lab_hands.isaac_simready_world import build_isaac_simready_world, validate_openusd_stage

world = build_isaac_simready_world(vial_fill_fraction=0.68, vial_liquid_id="water")
usda_text = world.export_openusd_usda()
check = validate_openusd_stage(usda_text)
assert check.valid is True
```

---

### Step 3: Stack-in-the-Loop (SIL) Handoff & Replicator Visuomotor Dataset Generation

#### 3.1 Physical Safety Invariants Enforced in Closed-Loop SIL
`run_microduck_bimanual_handoff_sil(world, config)` executes the three-phase cooperative handoff:
1. **Microduck Arrival & Fiducial Registration**: Minimum-jerk docking approach brings the Microduck courier to $(-0.380, 0.280, 0.0)\,\text{m}$ (`0.0 mm` terminal latch error). The left wrist RGB-D camera localizes the 4 dorsal backpack fiducials via reflection-safe **Kabsch-Umeyama $SE(3)$ registration** (`kabsch_umeyama_se3`, `RMSE = 0.14 mm`).
2. **Obstacle-Clearing & Slosh-Safe `left_arm` Vial Handoff**:
   - **3D Swept Clearance**: Elevates the grasped `screw_cap_sample_vial` over an overhead $SE(3)$ arch (`z_flange = 0.295 m`) clearing `obstacle_shield_screen` (`z_top = 0.165 m`) with continuous **`29.53 mm >= 5.0 mm`** link-capsule-to-AABB clearance and **`352.05 mm >= 5.0 mm`** inter-arm clearance.
   - **Bond-Number & Bessel `(1, 1)` `ZVD` Slosh Shield**: Verifies gravity-regime Bond number $Bo = \rho g R_{\text{bore}}^2 / \sigma = 6.97 \ge 5.0$ (`IN_GRAVITY_REGIME`), evaluates fundamental Bessel dispersion $\omega_{11} = 61.05\,\text{rad/s}$ and Case-Parkinson Stokes damping $\zeta$, and shapes the TOPP-RA C3 joint profile with a 3-impulse **`ZVD` input shaper** (`shape_toppra_trajectory`) integrated against the nonlinear 2D spherical-pendulum Bessel ODE (`simulate_nonlinear_bessel_slosh`).
3. **Coordinated `right_arm` P300 Tip Mount, Aspiration & `corning_96_wellplate` Dispense**: Mounts a sterile 300 uL tip from `tip_rack` (`WrenchSensor` axial seating check), aspirates `120.0 uL` from the handed-off sample vial at `(-0.045, 0.220) m`, and dispenses into the target `corning_96_wellplate` well with exact microliter volume conservation.

| SIL Configuration | Obstacle Arch | Input Shaper | Min Obstacle Clearance | Min Inter-Arm Clearance | Peak $\eta_{\max} / h_{\text{free}}$ | Spill (`spilled`) | SIL Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal Shielded Handoff (`68%` DI Water)** | Enabled | `ZVD` | **`29.53 mm`** (`>= 5.0 mm`) | **`352.05 mm`** | **`0.0604`** (`<= 0.65`) | `False` | **PASS** |
| **Counterfactual: No Obstacle Arch** | Disabled | `ZVD` | **`0.00 mm`** (shield collision) | `352.05 mm` | `0.0412` | `False` | **FAIL (Blocked)** |
| **Counterfactual: High-Fill Stress (`85%` PBS+Tween-20, 7x Speed), Unshaped** | Enabled | `none` | `29.53 mm` | `352.05 mm` | **`2.5664`** (`256.6%`) | **`True`** | **FAIL (Spill)** |
| **Shielded High-Fill Stress (`85%` PBS+Tween-20, 7x Speed), `ZVD` + Speed Cap** | Enabled | `ZVD` | **`29.53 mm`** | **`352.05 mm`** | **`0.4442`** (`5.78x` lower) | **`False`** | **PASS** |

#### 3.2 Replicator-Compatible Synthetic Visuomotor Data Generator
`generate_replicator_visuomotor_dataset` domain-randomizes non-overlapping SimReady labware poses, liquid fill fractions (`[0.25, 0.80]`, dynamically updating `UsdPhysics` mass and wrist 6-axis F/T gravity/inertial wrench loads), blackbody Kelvin lighting (`3400..6500 K`), and overhead + eye-in-hand wrist camera viewpoints. Each frame is analytically raytraced in vectorized NumPy to produce:
- `observation.images.overhead_rgb` & `observation.images.wrist_rgb` (`uint8`, `(T, H, W, 3)`) with translucent alpha compositing for `obstacle_shield_screen`,
- `observation.depth.overhead_m` & `observation.depth.wrist_m` (`float32`, `(T, H, W)` exact pinhole Z-depth),
- `observation.segmentation.semantic` & `observation.segmentation.instance` (`int32`, `(T, H, W)`),
- Tight 2D bounding boxes (`ReplicatorBBox2D`) + 8-corner 3D oriented bounding boxes & 6D world/camera poses (`ReplicatorBBox3DPose6D`),
- Canonical **HuggingFace LeRobot v2.1/v3.0** tensors (`validate_lerobot_frame_tensors`) paired with **DROID-compatible** `observation.proprio_se3`, `observation.wrench` (`6-axis F/T`), and world-aligned Lie-group `action.delta_se3` (`[dx, dy, dz, dw_x, dw_y, dw_z, gripper_cmd]`).

---

## 3. CLI & Export Bundle Quickstart

```bash
# Run OpenUSD validation + Closed-loop SIL handoff + Replicator LeRobot/DROID bundle export
python -m lab_hands.isaac_simready_world --episodes 3 --frames 12 --seed 2026 --export-dir ./replicator_out

# Run the full pytest verification suite
python -m pytest tests/test_isaac_simready_world.py -q
```

Exported bundle layout inside `./replicator_out`:
- `simready_wetlab_world.usda` -- Unified `#usda 1.0` OpenUSD stage (`MicroduckCourier` + `BimanualWetLabManipulator` + 6 SimReady wet-lab asset classes).
- `id_to_labels.json` -- Omniverse Replicator semantic ID-to-class mapping.
- `replicator_annotations.json` -- Per-episode liquid mass, clearance, slosh telemetry, tight 2D BBoxes, and 3D OBB / 6D camera & world poses.
- `lerobot_droid_episodes.npz` -- Compressed multimodal NumPy archive containing RGB-D, segmentation masks, 6-axis wrist wrench, `observation.state`, `action`, and `action.delta_se3`.
