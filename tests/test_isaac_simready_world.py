"""End-to-end tests for NVIDIA Isaac Sim SimReady Wet-Lab World, Microduck Handoff SIL & Replicator."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from lab_hands.isaac_simready_world import (
    ISAAC_WORLD_SCHEMA_VERSION,
    MIN_REQUIRED_CLEARANCE_MM,
    REQUIRED_SIMREADY_SEMANTIC_CLASSES,
    DomainRandomizationConfig,
    SILHandoffConfig,
    build_bimanual_wetlab_urdf,
    build_isaac_simready_world,
    build_microduck_courier_urdf,
    export_replicator_dataset_bundle,
    generate_replicator_visuomotor_dataset,
    integrate_delta_se3_step,
    main,
    make_wrist_rgbd_camera,
    parse_urdf_articulation,
    randomize_simready_world,
    render_replicator_frame,
    run_microduck_bimanual_handoff_sil,
    validate_openusd_stage,
    verify_and_snap_joint_limits,
)
from lab_hands.slosh_dynamics import LIQUID_CATALOG
from lab_hands.trajectory import (
    MIN_GRAVITY_SLOSH_BOND_NUMBER,
    validate_lerobot_frame_tensors,
)


def test_step1_urdf_import_and_snap_to_limits_verification() -> None:
    microduck = parse_urdf_articulation(
        build_microduck_courier_urdf(),
        prim_name="MicroduckCourier",
        semantic_class="microduck_courier",
    )
    assert microduck.robot_name == "microduck_courier_v1"
    assert microduck.root_link == "dock_rail_anchor"
    assert len(microduck.actuated_joints) == 7
    assert any("vial_rack_backpack_4slot" == lnk.name for lnk in microduck.links)
    assert microduck.total_mass_kg > 2.0

    bimanual = parse_urdf_articulation(
        build_bimanual_wetlab_urdf(),
        prim_name="BimanualWetLabManipulator",
        semantic_class="bimanual_manipulator",
    )
    assert bimanual.robot_name == "bimanual_ur5e_wetlab_v1"
    assert (
        len(bimanual.actuated_joints) == 14
    )  # 6 left UR5e + 6 right UR5e + gripper + P300 plunger
    assert len(bimanual.wrist_cameras) == 2
    assert len(bimanual.ft_sensors) == 2

    # Nominal default joints pass Snap-to-Limits with zero corrections
    nom_snap = verify_and_snap_joint_limits(microduck)
    assert nom_snap.originally_within_limits is True
    assert nom_snap.snapped_within_limits is True
    assert nom_snap.num_snapped_joints == 0
    assert nom_snap.max_snap_correction == pytest.approx(0.0, abs=1e-4)

    # Out-of-bounds initial joints are detected and deterministically snapped inside limits
    bad_q = {
        "dock_slide_x": -0.95,  # lower = -0.35
        "left_hip_pitch": 1.85,  # upper = +0.75
        "right_ankle_pitch": -1.40,  # lower = -0.65
    }
    repaired = verify_and_snap_joint_limits(microduck, bad_q, safety_margin=1e-4)
    assert repaired.originally_within_limits is False
    assert repaired.snapped_within_limits is True
    assert repaired.num_snapped_joints == 3
    assert repaired.per_joint_violations["dock_slide_x"] == pytest.approx(
        0.60, abs=1e-6
    )
    assert repaired.per_joint_violations["left_hip_pitch"] == pytest.approx(
        1.10, abs=1e-6
    )
    assert -0.35 <= repaired.q_snapped["dock_slide_x"] <= 0.10
    assert -0.75 <= repaired.q_snapped["left_hip_pitch"] <= 0.75

    # Malformed URDF with inverted joint limits fails closed by default
    inverted_urdf = build_microduck_courier_urdf().replace(
        'lower="-0.75" upper="0.75"',
        'lower="0.90" upper="-0.90"',
        1,
    )
    bad_spec = parse_urdf_articulation(inverted_urdf)
    with pytest.raises(ValueError, match="Inverted URDF joint limits"):
        verify_and_snap_joint_limits(bad_spec, fail_on_inverted_limits=True)

    soft_report = verify_and_snap_joint_limits(bad_spec, fail_on_inverted_limits=False)
    assert soft_report.has_inverted_limits is True
    assert "left_hip_pitch" in soft_report.inverted_limit_joints


def test_step2_openusd_stage_schema_physics_pbr_and_semantics() -> None:
    world_low = build_isaac_simready_world(
        vial_fill_fraction=0.25, vial_liquid_id="water"
    )
    world_high = build_isaac_simready_world(
        vial_fill_fraction=0.80, vial_liquid_id="water"
    )

    usda = world_high.export_openusd_usda()
    report = validate_openusd_stage(usda)
    assert report.valid is True, f"OpenUSD validation failed: {report.errors}"
    assert report.has_usda_header is True
    assert report.balanced_delimiters is True
    assert report.articulation_root_count == 2
    assert report.physics_drive_count == 21
    assert report.pbr_shader_count >= 6
    assert report.camera_prim_count == 3
    assert report.ft_sensor_count == 2
    assert report.missing_simready_classes == ()
    for req_cls in REQUIRED_SIMREADY_SEMANTIC_CLASSES:
        assert req_cls in report.semantic_classes_found

    assert 'upAxis = "Z"' in usda
    assert "metersPerUnit = 1.0" in usda
    assert "kilogramsPerUnit = 1.0" in usda
    assert "PhysicsCollisionAPI" in usda
    assert "PhysicsMaterialAPI" in usda
    assert "UsdPreviewSurface" in usda
    assert "SemanticsAPI:Semantics" in usda

    # Verify analytical liquid fill mass coupling into UsdPhysics total mass
    vial_lo = world_low.assets["screw_cap_sample_vial"]
    vial_hi = world_high.assets["screw_cap_sample_vial"]
    rho_water = LIQUID_CATALOG["water"].density_kg_m3
    expected_dm = rho_water * (0.80 - 0.25) * vial_hi.max_volume_ul * 1e-9
    assert (vial_hi.total_mass_kg - vial_lo.total_mass_kg) == pytest.approx(
        expected_dm, rel=1e-6
    )
    assert f"float physics:mass = {vial_hi.total_mass_kg:.6f}" in usda


def test_step3a_closed_loop_sil_handoff_nominal_and_counterfactuals() -> None:
    world = build_isaac_simready_world(vial_fill_fraction=0.68, vial_liquid_id="water")
    nom = run_microduck_bimanual_handoff_sil(
        world,
        SILHandoffConfig(
            target_well="D6",
            transfer_volume_ul=135.0,
            vial_fill_fraction=0.68,
            vial_liquid_id="water",
            shaper_kind="ZVD",
            enable_obstacle_arch=True,
        ),
    )
    assert nom.passed is True
    assert nom.joint_limits_ok is True
    assert nom.clearance_ok is True
    assert nom.dock_position_error_mm < 0.5
    assert nom.fiducial_registration_rmse_mm < 1.0
    assert nom.min_obstacle_clearance_mm >= MIN_REQUIRED_CLEARANCE_MM
    assert nom.min_inter_arm_clearance_mm >= MIN_REQUIRED_CLEARANCE_MM
    assert nom.bond_number >= MIN_GRAVITY_SLOSH_BOND_NUMBER
    assert nom.slosh_model_status == "IN_GRAVITY_REGIME"
    assert nom.handoff_slosh_eval.spilled is False
    assert nom.handoff_slosh_eval.eta_over_headspace <= 0.65
    assert nom.volume_conserved is True
    assert nom.records[-1].plate_well_volume_ul == pytest.approx(135.0, abs=1e-6)
    assert nom.peak_grasp_fz_n > 3.0
    assert nom.peak_tip_mount_fz_n > 4.0

    # Counterfactual 1: Omitting 3D obstacle clearance arch hits `obstacle_shield_screen`
    no_arch = run_microduck_bimanual_handoff_sil(
        world,
        SILHandoffConfig(
            vial_fill_fraction=0.68,
            vial_liquid_id="water",
            enable_obstacle_arch=False,
        ),
    )
    assert no_arch.clearance_ok is False
    assert no_arch.min_obstacle_clearance_mm < MIN_REQUIRED_CLEARANCE_MM
    assert no_arch.passed is False

    # Counterfactual 2: High-fill (85% PBS+Tween-20) brisk handoff spills without ZVD slosh shield,
    # whereas enabling the ZVD slosh-safe SIL shield eliminates the spill!
    world_stress = build_isaac_simready_world(
        vial_fill_fraction=0.85, vial_liquid_id="pbs_surfactant"
    )
    unshaped = run_microduck_bimanual_handoff_sil(
        world_stress,
        SILHandoffConfig(
            vial_fill_fraction=0.85,
            vial_liquid_id="pbs_surfactant",
            shaper_kind="none",
            transit_speed_scale=7.0,
        ),
    )
    assert unshaped.handoff_slosh_eval.spilled is True
    assert unshaped.handoff_slosh_eval.eta_over_headspace > 1.0
    assert unshaped.slosh_ok is False
    assert unshaped.passed is False

    shielded = run_microduck_bimanual_handoff_sil(
        world_stress,
        SILHandoffConfig(
            vial_fill_fraction=0.85,
            vial_liquid_id="pbs_surfactant",
            shaper_kind="ZVD",
            transit_speed_scale=7.0,
        ),
    )
    assert shielded.handoff_slosh_eval.spilled is False
    assert shielded.handoff_slosh_eval.eta_over_headspace <= 0.65
    assert shielded.slosh_ok is True
    assert shielded.passed is True


def test_step3b_replicator_rgbd_segmentation_bboxes_and_pinhole_geometry() -> None:
    world = build_isaac_simready_world(camera_width=96, camera_height=72)
    frame = render_replicator_frame(world, world.overhead_camera)

    assert frame.rgb.shape == (72, 96, 3) and frame.rgb.dtype == np.uint8
    assert frame.depth_m.shape == (72, 96) and frame.depth_m.dtype == np.float32
    assert (
        frame.semantic_segmentation.shape == (72, 96)
        and frame.semantic_segmentation.dtype == np.int32
    )
    assert (
        frame.instance_segmentation.shape == (72, 96)
        and frame.instance_segmentation.dtype == np.int32
    )
    assert float(frame.depth_m.min()) >= world.overhead_camera.near_m
    assert float(frame.depth_m.max()) <= world.overhead_camera.far_m + 1e-5

    # All 6 required SimReady classes are simultaneously rendered and tightly localized in 2D & 3D
    vis_classes = {b.semantic_class for b in frame.bboxes_2d_tight}
    for req_cls in REQUIRED_SIMREADY_SEMANTIC_CLASSES:
        assert req_cls in vis_classes

    # Verify exact tight 2D bounding box alignment with instance segmentation pixels
    for bbox in frame.bboxes_2d_tight:
        ys, xs = np.nonzero(frame.instance_segmentation == bbox.instance_id)
        assert int(xs.size) == bbox.visible_pixels
        assert int(xs.min()) == bbox.x_min
        assert int(xs.max()) == bbox.x_max
        assert int(ys.min()) == bbox.y_min
        assert int(ys.max()) == bbox.y_max

    # Verify pinhole 3D-to-2D projection & metric Z-depth back-projection on Corning 96-wellplate
    cam = world.overhead_camera
    pose_by_inst = {p.instance_id: p for p in frame.bboxes_3d_poses_6d}
    plate_bbox = next(
        b for b in frame.bboxes_2d_tight if b.semantic_class == "corning_96_wellplate"
    )
    plate_3d = pose_by_inst[plate_bbox.instance_id]
    assert np.linalg.det(plate_3d.T_cam_obj[:3, :3]) == pytest.approx(1.0, abs=1e-6)
    p_cam = plate_3d.T_cam_obj[:3, 3]
    u_proj = cam.fx * (p_cam[0] / p_cam[2]) + cam.cx
    v_proj = cam.fy * (p_cam[1] / p_cam[2]) + cam.cy
    assert (plate_bbox.x_min - 1.5) <= u_proj <= (plate_bbox.x_max + 1.5)
    assert (plate_bbox.y_min - 1.5) <= v_proj <= (plate_bbox.y_max + 1.5)

    # Back-project a visible plate pixel and confirm it lands directly on the top face z = 0.01422 m
    ys_p, xs_p = np.nonzero(frame.instance_segmentation == plate_bbox.instance_id)
    mid_idx = len(xs_p) // 2
    u_px, v_px = int(xs_p[mid_idx]), int(ys_p[mid_idx])
    z_m = float(frame.depth_m[v_px, u_px])
    d_cam = np.array(
        [(u_px + 0.5 - cam.cx) / cam.fx, (v_px + 0.5 - cam.cy) / cam.fy, 1.0],
        dtype=np.float64,
    )
    hit_world = cam.T_world_cam[:3, 3] + z_m * (cam.T_world_cam[:3, :3] @ d_cam)
    assert hit_world[2] == pytest.approx(0.01422, abs=1.5e-3)

    # Eye-in-hand wrist RGB-D camera hovering over the sample vial clearly observes the vial
    vial_xyz = world.assets["screw_cap_sample_vial"].pose_world.xyz
    T_flange = np.diag([1.0, 1.0, 1.0, 1.0]).astype(np.float64)
    T_flange[:3, 3] = np.array(
        [vial_xyz[0], vial_xyz[1], vial_xyz[2] + 0.16], dtype=np.float64
    )
    wrist_cam = make_wrist_rgbd_camera(
        T_flange, width=80, height=60, depth_noise_std_m=0.0
    )
    wrist_frame = render_replicator_frame(world, wrist_cam)
    assert any(
        b.semantic_class == "screw_cap_sample_vial" for b in wrist_frame.bboxes_2d_tight
    )


def test_step3b_domain_randomization_lerobot_droid_episodes_and_export(
    tmp_path: Path,
) -> None:
    ds_a = generate_replicator_visuomotor_dataset(
        num_episodes=3,
        frames_per_episode=8,
        camera_width=48,
        camera_height=36,
        seed=777,
    )
    ds_b = generate_replicator_visuomotor_dataset(
        num_episodes=3,
        frames_per_episode=8,
        camera_width=48,
        camera_height=36,
        seed=777,
    )
    assert ds_a.schema_version == ISAAC_WORLD_SCHEMA_VERSION
    assert len(ds_a.episodes) == 3

    # Exact seeded reproducibility
    assert np.array_equal(ds_a.episodes[0].overhead_rgb, ds_b.episodes[0].overhead_rgb)
    assert np.allclose(
        ds_a.episodes[0].delta_se3_action, ds_b.episodes[0].delta_se3_action
    )

    # Non-degenerate domain randomization across episodes
    masses = [ep.vial_total_mass_kg for ep in ds_a.episodes]
    assert max(masses) - min(masses) > 1e-4

    # Verify non-overlapping randomized labware AABBs
    rng = np.random.default_rng(99)
    base_w = build_isaac_simready_world()
    for _ in range(6):
        rw = randomize_simready_world(base_w, DomainRandomizationConfig(), rng)
        keys = (
            "corning_96_wellplate",
            "tip_rack",
            "centrifuge_bucket",
            "obstacle_shield_screen",
        )
        boxes = [rw.assets[k].world_aabb() for k in keys]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                xi0, yi0, _, xi1, yi1, _ = boxes[i]
                xj0, yj0, _, xj1, yj1, _ = boxes[j]
                disjoint = (xi1 < xj0) or (xi0 > xj1) or (yi1 < yj0) or (yi0 > yj1)
                assert disjoint is True

    # Validate canonical LeRobot v2.1/v3.0 tensors, DROID fields, and SE(3) delta-action integration
    for ep in ds_a.episodes:
        assert ep.sil_passed is True
        assert ep.min_clearance_mm >= MIN_REQUIRED_CLEARANCE_MM
        assert ep.slosh_eta_over_headspace <= 0.65
        tensors = ep.to_droid_lerobot_dict()
        validate_lerobot_frame_tensors(tensors)
        assert tensors["observation.state"].shape == (8, 7)
        assert tensors["action"].shape == (8, 7)
        assert tensors["observation.wrench"].shape == (8, 6)
        assert tensors["observation.proprio_se3"].shape == (8, 7)
        assert tensors["action.delta_se3"].shape == (8, 7)

        # Forward Lie-group integration of delta_se3_action recovers next-step SE(3) pose
        for t_idx in range(7):
            pred_next = integrate_delta_se3_step(
                ep.proprio_se3[t_idx], ep.delta_se3_action[t_idx]
            )
            true_next = ep.proprio_se3[t_idx + 1].astype(np.float64)
            assert np.allclose(pred_next[:3], true_next[:3], atol=1e-4)
            R_pred = Pose_rot_from_rv(pred_next[3:6])
            R_true = Pose_rot_from_rv(true_next[3:6])
            cos_ang = float(
                np.clip(0.5 * (np.trace(R_pred.T @ R_true) - 1.0), -1.0, 1.0)
            )
            assert math.acos(cos_ang) < 5e-4
            assert pred_next[6] == pytest.approx(true_next[6], abs=1e-5)

    # Verify disk bundle serialization + CLI exit code 0
    bundle = export_replicator_dataset_bundle(ds_a, tmp_path / "bundle")
    assert bundle["openusd_stage"].is_file()
    assert (
        validate_openusd_stage(
            bundle["openusd_stage"].read_text(encoding="utf-8")
        ).valid
        is True
    )
    labels = json.loads(bundle["id_to_labels"].read_text(encoding="utf-8"))
    assert "corning_96_wellplate" in labels.values()
    annots = json.loads(bundle["replicator_annotations"].read_text(encoding="utf-8"))
    assert len(annots) == 3
    with np.load(bundle["lerobot_droid_npz"]) as npz_data:
        assert "ep000/action.delta_se3" in npz_data
        assert "ep000/observation.wrench" in npz_data

    cli_dir = tmp_path / "cli_export"
    rc = main(
        [
            "--episodes",
            "1",
            "--frames",
            "6",
            "--seed",
            "11",
            "--export-dir",
            str(cli_dir),
        ]
    )
    assert rc == 0
    assert (cli_dir / "simready_wetlab_world.usda").is_file()


def Pose_rot_from_rv(rv: np.ndarray) -> np.ndarray:
    from lab_hands.kinematics_se3 import exp_so3

    return exp_so3(rv)
