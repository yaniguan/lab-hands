"""Round 07 unit & parity tests: batched SE(3)/collision/slosh planner & fiducial calibration guard."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from lab_hands import (
    DEFAULT_OPENTRONS_FLEX,
    DEFAULT_PANDA,
    DEFAULT_SCENE_3D,
    DEFAULT_UR5E,
    HAS_TORCH,
    LABWARE_SLOSH_SPECS,
    LIQUID_CATALOG,
    WELL_RADIUS_96_MM,
    WELL_RADIUS_384_MM,
    BentTipOpticalRunoutCompensator,
    PoseSE3,
    batch_dls_ik_se3,
    batch_edge_free_se3_tensor,
    batch_fk_se3_tensor,
    batch_in_collision_se3_tensor,
    batch_min_clearance_se3_tensor,
    batch_multi_well_accelerations_tensor,
    batch_simulate_bessel_slosh_tensor,
    calibrate_deck_fiducials,
    compute_loo_conformal_residual,
    edge_free_se3,
    exp_so3,
    in_collision_se3,
    kabsch_umeyama_se3,
    make_panda_arm,
    min_clearance_se3,
    plan_batch_to_wells,
    simulate_nonlinear_bessel_slosh,
)


def _active_backends():
    return ("numpy", "torch") if HAS_TORCH else ("numpy",)


# ---------------------------------------------------------------------------
# 1. 100% Parity: Scalar vs Batched NumPy & PyTorch SE(3) FK, Clearance & Swept Collision
# ---------------------------------------------------------------------------


def test_se3_fk_and_collision_100pct_parity_scalar_vs_batch_and_torch() -> None:
    rng = np.random.default_rng(202607)
    tip_len_m = 0.095

    for arm in (DEFAULT_UR5E, DEFAULT_PANDA, DEFAULT_OPENTRONS_FLEX):
        # Mix random configurations, home posture, near-limit postures, and out-of-limits postures
        rand_qs = np.stack([arm.sample_configuration(rng) for _ in range(44)], axis=0)
        near_obs = np.tile(arm.home_q, (4, 1))
        near_obs[1] = arm.q_lower + 0.01
        near_obs[2] = arm.q_upper - 0.01
        near_obs[3] = arm.q_upper + 0.25  # deliberate joint-limit violation
        qs = np.vstack([rand_qs, near_obs])

        scalar_fk = np.stack([arm.fk_poe(q) for q in qs], axis=0)
        scalar_cl = np.array(
            [
                min_clearance_se3(q, arm, DEFAULT_SCENE_3D, attached_tip_length_m=tip_len_m)
                for q in qs
            ],
            dtype=np.float64,
        )
        scalar_coll = np.array(
            [
                in_collision_se3(q, arm, DEFAULT_SCENE_3D, attached_tip_length_m=tip_len_m)
                for q in qs
            ],
            dtype=bool,
        )

        for bk in _active_backends():
            batch_fk = batch_fk_se3_tensor(qs, arm, backend=bk)
            batch_cl = batch_min_clearance_se3_tensor(
                qs, arm, DEFAULT_SCENE_3D, attached_tip_length_m=tip_len_m, backend=bk
            )
            batch_coll = batch_in_collision_se3_tensor(
                qs, arm, DEFAULT_SCENE_3D, attached_tip_length_m=tip_len_m, backend=bk
            )

            assert np.allclose(batch_fk, scalar_fk, atol=1e-12)
            assert np.allclose(batch_cl, scalar_cl, atol=1e-12)
            assert np.array_equal(batch_coll, scalar_coll), (
                f"Collision parity mismatch on {arm.name} ({bk})"
            )


def test_swept_edge_free_se3_100pct_parity_across_free_and_blocked_chords() -> None:
    rng = np.random.default_rng(707)
    arm = DEFAULT_UR5E

    # Include known obstacle-piercing chord across reagent bottle + random short/long chords
    q_a_pierce = arm.dls_ik(PoseSE3(xyz=(0.10, 0.32, 0.14), rpy=(0.0, 0.0, 0.0))).q
    q_b_pierce = arm.dls_ik(PoseSE3(xyz=(0.28, 0.30, 0.14), rpy=(0.0, 0.0, 0.0)), q_seed=q_a_pierce).q

    starts = [q_a_pierce, arm.home_q.copy()]
    goals = [q_b_pierce, arm.home_q + np.array([0.20, -0.10, 0.12, -0.08, 0.0, 0.15])]
    for _ in range(30):
        qa = arm.home_q + rng.normal(0.0, 0.35, size=arm.dof)
        qb = qa + rng.normal(0.0, 0.40, size=arm.dof)
        starts.append(qa)
        goals.append(qb)

    q_s = np.stack(starts, axis=0)
    q_g = np.stack(goals, axis=0)

    scalar_edges = np.array(
        [edge_free_se3(qa, qb, arm, DEFAULT_SCENE_3D, attached_tip_length_m=0.095) for qa, qb in zip(q_s, q_g)],
        dtype=bool,
    )
    assert bool(scalar_edges[0]) is False  # reagent bottle blocks chord 0
    assert bool(scalar_edges[1]) is True  # overhead free-space move is clear

    for bk in _active_backends():
        batch_edges = batch_edge_free_se3_tensor(
            q_s, q_g, arm, DEFAULT_SCENE_3D, attached_tip_length_m=0.095, backend=bk
        )
        assert np.array_equal(batch_edges, scalar_edges)


# ---------------------------------------------------------------------------
# 2. 100% Parity: Scalar vs Batched Multi-Well Accelerations & Nonlinear Bessel Slosh
# ---------------------------------------------------------------------------


def test_multi_well_accelerations_and_bessel_slosh_100pct_parity() -> None:
    rng = np.random.default_rng(202611)
    arm = DEFAULT_UR5E
    n_batch = 16
    n_t = 96

    # Heterogeneous trajectory durations and amplitudes so batch spans both safe and spilling regimes
    durations = rng.uniform(0.38, 0.90, size=n_batch)
    dt_vec = durations / float(n_t - 1)
    tau = np.linspace(0.0, 1.0, n_t, dtype=np.float64)

    qs = np.zeros((n_batch, n_t, arm.dof), dtype=np.float64)
    qds = np.zeros_like(qs)
    qdds = np.zeros_like(qs)

    for b in range(n_batch):
        T_b = float(durations[b])
        w_b = 2.0 * math.pi / T_b
        amp = rng.uniform(-0.14, 0.14, size=arm.dof)
        t_b = tau * T_b
        s_t = np.sin(w_b * t_b)[:, None]
        c_t = np.cos(w_b * t_b)[:, None]
        qs[b] = arm.home_q[None, :] + s_t * amp[None, :]
        qds[b] = (w_b * c_t) * amp[None, :]
        qdds[b] = -(w_b * w_b * s_t) * amp[None, :]

    for lw_id, liq_id in (("96_well", "water"), ("384_well", "pbs_surfactant")):
        lw = LABWARE_SLOSH_SPECS[lw_id]
        liq = LIQUID_CATALOG[liq_id]
        fill_h = 0.82 * lw.well_depth_m

        scalar_acc = np.stack(
            [
                arm.multi_well_accelerations_3d(
                    tau * float(durations[b]),
                    qs[b],
                    qds[b],
                    qdds[b],
                    well_offsets_xyz=lw.corner_offsets_xyz,
                    attached_tip_length_m=0.058,
                )
                for b in range(n_batch)
            ],
            axis=0,
        )
        scalar_slosh = [
            simulate_nonlinear_bessel_slosh(
                scalar_acc[b],
                float(dt_vec[b]),
                well_radius_m=lw.well_radius_m,
                well_depth_m=lw.well_depth_m,
                fill_height_m=fill_h,
                liquid=liq,
            )
            for b in range(n_batch)
        ]
        scalar_spills = [ev.spilled for ev in scalar_slosh]
        assert any(scalar_spills) and not all(scalar_spills)  # exercises both spilled and safe trajectories!

        for bk in _active_backends():
            batch_acc = batch_multi_well_accelerations_tensor(
                qs,
                qds,
                qdds,
                arm,
                well_offsets_xyz=lw.corner_offsets_xyz,
                attached_tip_length_m=0.058,
                backend=bk,
            )
            assert np.allclose(batch_acc, scalar_acc, atol=1e-12)

            batch_slosh = batch_simulate_bessel_slosh_tensor(
                batch_acc,
                dt_vec,
                well_radius_m=lw.well_radius_m,
                well_depth_m=lw.well_depth_m,
                fill_height_m=fill_h,
                liquid=liq,
                backend=bk,
            )
            for b in range(n_batch):
                assert batch_slosh[b].spilled is scalar_slosh[b].spilled
                assert batch_slosh[b].worst_well_index == scalar_slosh[b].worst_well_index
                assert batch_slosh[b].peak_meniscus_rise_m == pytest.approx(
                    scalar_slosh[b].peak_meniscus_rise_m, abs=1e-12
                )
                assert batch_slosh[b].eta_over_headspace == pytest.approx(
                    scalar_slosh[b].eta_over_headspace, abs=1e-11
                )
                assert batch_slosh[b].residual_ringdown_m == pytest.approx(
                    scalar_slosh[b].residual_ringdown_m, abs=1e-12
                )


# ---------------------------------------------------------------------------
# 3. Single-Pass Whole-Plate Batched Planning (`B = 96` and `B = 384`)
# ---------------------------------------------------------------------------


def test_plan_batch_to_wells_96_and_384_full_safety_and_backend_parity() -> None:
    res_np_96 = plan_batch_to_wells(labware_id="96_well", arm=DEFAULT_UR5E, backend="numpy")
    assert res_np_96.status == "OK"
    assert res_np_96.all_safe is True
    assert res_np_96.n_wells == 96
    assert np.all(res_np_96.min_clearances_m > DEFAULT_SCENE_3D.margin_m)
    assert not np.any(res_np_96.spilled_mask)
    assert np.all(res_np_96.eta_over_headspace < 1.0)
    assert np.allclose(res_np_96.qd[:, 0, :], 0.0, atol=1e-9)
    assert np.allclose(res_np_96.qd[:, -1, :], 0.0, atol=1e-9)
    assert np.allclose(res_np_96.qdd[:, 0, :], 0.0, atol=1e-9)
    assert np.allclose(res_np_96.qdd[:, -1, :], 0.0, atol=1e-9)
    assert np.all(np.max(np.abs(res_np_96.qd), axis=(0, 1)) <= DEFAULT_UR5E.qd_max + 1e-5)
    assert np.all(np.max(np.abs(res_np_96.qdd), axis=(0, 1)) <= DEFAULT_UR5E.qdd_max + 1e-4)

    if HAS_TORCH:
        res_pt_96 = plan_batch_to_wells(labware_id="96_well", arm=DEFAULT_UR5E, backend="torch")
        assert res_pt_96.status == "OK" and res_pt_96.all_safe is True
        assert np.allclose(res_pt_96.min_clearances_m, res_np_96.min_clearances_m, atol=1e-11)
        assert np.allclose(res_pt_96.eta_over_headspace, res_np_96.eta_over_headspace, atol=1e-11)

    # Full 384-well plate on 6-DoF UR5e (min_jerk + EI shaper) and 4-DoF Opentrons Flex gantry (toppra + ZVD)
    bk_pref = "torch" if HAS_TORCH else "numpy"
    res_384_ur5e = plan_batch_to_wells(
        labware_id="384_well",
        arm=DEFAULT_UR5E,
        profile="min_jerk",
        shaper_kind="EI",
        backend=bk_pref,
    )
    assert res_384_ur5e.status == "OK" and res_384_ur5e.all_safe is True
    assert res_384_ur5e.n_wells == 384

    res_384_flex = plan_batch_to_wells(
        labware_id="384_well",
        arm=DEFAULT_OPENTRONS_FLEX,
        profile="toppra",
        shaper_kind="ZVD",
        backend=bk_pref,
    )
    assert res_384_flex.status == "OK" and res_384_flex.all_safe is True
    assert res_384_flex.n_wells == 384

    # Redundant 7-DoF Panda batched DLS IK + full 96-well plate planning
    bench_panda = make_panda_arm(base_offset_xyz=(-0.16, 0.0, 0.0))
    poses_p = [
        PoseSE3(xyz=(0.20, 0.05, 0.18), rpy=(0.0, 0.0, 0.0)),
        PoseSE3(xyz=(0.299, -0.013, 0.18), rpy=(0.0, 0.0, 0.0)),
    ]
    qs_p, ok_p = batch_dls_ik_se3(poses_p, bench_panda, attached_tip_length_m=0.095, scene_3d=DEFAULT_SCENE_3D)
    assert np.all(ok_p) and qs_p.shape == (2, 7)
    res_panda = plan_batch_to_wells(
        labware_id="96_well",
        arm=bench_panda,
        backend=bk_pref,
    )
    assert res_panda.status == "OK" and res_panda.all_safe is True
    assert res_panda.n_wells == 96


# ---------------------------------------------------------------------------
# 4. Kabsch / Umeyama SE(3) Calibration: det(R) == +1 & Mirrored Reflection Rejection
# ---------------------------------------------------------------------------


def test_kabsch_umeyama_se3_det_plus_one_and_reflection_rejection() -> None:
    # 1. Exact recovery of known 3D SE(3) rigid transform on both 3-point and 6-point fiducials
    src_6 = np.array(
        [
            [0.160, -0.100, 0.000],
            [0.425, -0.100, 0.000],
            [0.160, 0.1715, 0.000],
            [0.425, 0.1715, 0.000],
            [0.2925, 0.035, 0.014],
            [0.220, -0.020, 0.025],
        ],
        dtype=np.float64,
    )
    R_true = exp_so3([math.radians(1.2), math.radians(-0.8), math.radians(3.5)])
    t_true = np.array([0.0125, -0.0084, 0.0032], dtype=np.float64)
    dst_6 = (src_6 @ R_true.T) + t_true[None, :]

    for n_pts in (3, 6):
        reg = kabsch_umeyama_se3(src_6[:n_pts], dst_6[:n_pts])
        assert reg.det_rotation == pytest.approx(1.0, abs=1e-12)
        assert reg.reflection_detected is False
        assert np.allclose(reg.rotation, R_true, atol=1e-11)
        assert np.allclose(reg.translation_m, t_true, atol=1e-11)
        assert reg.max_error_mm < 1e-8

    # 2. Non-coplanar 3D mirrored fiducials (improper reflection M = diag(1, -1, 1), det = -1):
    #    Umeyama strictly enforces det(R) = +1 (never outputs an O(3)\SO(3) reflection!),
    #    flags reflection_detected = True, and calibrate_deck_fiducials shifts to SAFE_HOLD!
    M_reflect_3d = np.diag([1.0, -1.0, 1.0])
    dst_mirrored_3d = (src_6 @ M_reflect_3d.T) + t_true[None, :]
    reg_m3d = kabsch_umeyama_se3(src_6, dst_mirrored_3d)
    assert reg_m3d.det_rotation == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(reg_m3d.rotation @ reg_m3d.rotation.T, np.eye(3), atol=1e-12)
    assert reg_m3d.raw_procrustes_det == pytest.approx(-1.0, abs=1e-9)
    assert reg_m3d.reflection_detected is True

    guard_m3d = calibrate_deck_fiducials(src_6, dst_mirrored_3d, clearance_mm=WELL_RADIUS_96_MM)
    assert guard_m3d.status == "SAFE_HOLD"
    assert guard_m3d.is_safe_hold is True
    assert guard_m3d.decision.halt_reason == "MIRRORED_FIDUCIAL_REFLECTION_DETECTED"

    # 3. Coplanar z=0 deck fiducials under 2D camera mirror flip (x, y, 0) -> (x, -y, 0):
    #    Naive 3D SO(3) represents 2D reflection as Rx(pi) (flipping +z_deck upside down!),
    #    which our coplanar orientation check catches and halts into SAFE_HOLD!
    src_coplanar = src_6[:4].copy()
    dst_mirrored_2d = src_coplanar.copy()
    dst_mirrored_2d[:, 1] *= -1.0
    reg_m2d = kabsch_umeyama_se3(src_coplanar, dst_mirrored_2d)
    assert reg_m2d.det_rotation == pytest.approx(1.0, abs=1e-12)
    assert reg_m2d.reflection_detected is True

    guard_m2d = calibrate_deck_fiducials(src_coplanar, dst_mirrored_2d, clearance_mm=WELL_RADIUS_96_MM)
    assert guard_m2d.status == "SAFE_HOLD"
    assert guard_m2d.decision.halt_reason == "MIRRORED_FIDUCIAL_REFLECTION_DETECTED"

    # 4. Collinear fiducials & NaN telemetry fail closed into SAFE_HOLD
    collinear_pts = np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0]], dtype=np.float64)
    guard_col = calibrate_deck_fiducials(collinear_pts, collinear_pts)
    assert guard_col.status == "SAFE_HOLD"
    assert "FIDUCIALS_DEGENERATE_OR_INVALID" in (guard_col.decision.halt_reason or "")


# ---------------------------------------------------------------------------
# 5. 384-Well Sub-Millimeter Miscalibration LOO Conformal Gate & Bent-Tip Runout Guard
# ---------------------------------------------------------------------------


def test_384_well_sub_millimeter_miscalibration_triggers_safe_hold() -> None:
    # 4 SBS corner fiducials around a 384-well plate (well_radius = 1.80 mm, tip_radius = 0.55 mm -> 1.25 mm margin)
    src_4 = np.array(
        [
            [0.2000, 0.0500, 0.0000],  # A1
            [0.3035, 0.0500, 0.0000],  # A24
            [0.2000, -0.0175, 0.0000],  # P1
            [0.3035, -0.0175, 0.0000],  # P24
        ],
        dtype=np.float64,
    )
    R_deck = exp_so3([0.0, 0.0, math.radians(0.8)])
    t_deck = np.array([0.0015, -0.0012, 0.0004], dtype=np.float64)
    dst_clean = (src_4 @ R_deck.T) + t_deck[None, :]

    # Case A: Precision 35 um touch-off noise -> passes 384-well clearance gate cleanly
    rng = np.random.default_rng(42)
    dst_35um = dst_clean + rng.normal(0.0, 0.000035, size=dst_clean.shape)
    guard_ok = calibrate_deck_fiducials(
        src_4,
        dst_35um,
        clearance_mm=WELL_RADIUS_384_MM,
        r_tip_mm=0.55,
    )
    assert guard_ok.status == "CALIBRATED_READY"
    assert guard_ok.decision.safe_to_execute is True
    assert guard_ok.decision.raw_conformal_margin_mm > 1.0
    pose_p24 = guard_ok.map_plate_well_to_robot_pose("corning_384_wellplate_112ul_flat", "P24")
    assert pose_p24.xyz[0] > 0.25

    # Case B: Sub-1.2mm single-corner miscalibration (1.15 mm camera distortion on corner fiducial P24)!
    # Notice naive in-sample RMS error is only ~0.56 mm (which would fool an in-sample RMS check < 1.25 mm!),
    # whereas Leave-One-Fiducial-Out conformal prediction exposes q_conformal > 1.25 mm -> SAFE_HOLD!
    dst_skew = dst_clean.copy()
    dst_skew[3, :2] += np.array([0.00085, -0.00078])  # 1.154 mm corner skew (0.56 mm in-sample RMS!)
    reg_sk, loo_sk = compute_loo_conformal_residual(src_4, dst_skew)
    assert reg_sk.rms_error_mm < 0.65  # deceptive in-sample RMS < 0.65 mm!
    assert loo_sk.q_conformal_3d_mm > 1.25  # LOO conformal catches true out-of-sample error!

    guard_hold = calibrate_deck_fiducials(
        src_4,
        dst_skew,
        clearance_mm=WELL_RADIUS_384_MM,
        r_tip_mm=0.55,
    )
    assert guard_hold.status == "SAFE_HOLD"
    assert guard_hold.is_safe_hold is True
    assert guard_hold.decision.raw_conformal_margin_mm <= 0.0
    assert "CALIBRATION_RESIDUAL_EXCEEDS_WELL_CLEARANCE" in (guard_hold.decision.halt_reason or "")

    with pytest.raises(RuntimeError, match="SAFE_HOLD"):
        guard_hold.map_plate_well_to_robot_pose("corning_384_wellplate_112ul_flat", "A1")

    # Verify plan_batch_to_wells also honors SAFE_HOLD immediately with zero unsafe trajectories emitted
    batch_halted = plan_batch_to_wells(["A1", "A2"], labware_id="384_well", calibration_guard=guard_hold)
    assert batch_halted.status == "SAFE_HOLD"
    assert batch_halted.n_wells == 0


def test_bent_tip_two_angle_optical_runout_compensator_and_384_well_guard() -> None:
    # True physical bent-tip apex eccentricity in tool frame: (e_x, e_y) = (0.64, -0.48) mm -> 0.80 mm radial runout
    true_ex_mm, true_ey_mm = 0.64, -0.48
    spindle_bias_mm = np.array([1.25, -0.75], dtype=np.float64)
    yaws = [0.0, 0.5 * math.pi]

    meas_xy = []
    for psi in yaws:
        c, s = math.cos(psi), math.sin(psi)
        meas_xy.append(spindle_bias_mm + np.array([c * true_ex_mm - s * true_ey_mm, s * true_ex_mm + c * true_ey_mm]))

    comp_wrist = BentTipOpticalRunoutCompensator.from_wrist_rotations(
        yaws, meas_xy, tip_length_mm=58.0, sensor_sigma_mm=0.015
    )
    assert comp_wrist.estimate.eccentricity_tool_mm[0] == pytest.approx(true_ex_mm, abs=1e-11)
    assert comp_wrist.estimate.eccentricity_tool_mm[1] == pytest.approx(true_ey_mm, abs=1e-11)
    assert comp_wrist.estimate.radial_runout_mm == pytest.approx(0.80, abs=1e-11)

    # Orthogonal side silhouette optical beams at beta = (0, pi/2) recover identical (e_x, e_y)
    # beta = 0 observes u_0 = (0, 1) -> e_y; beta = pi/2 observes u_1 = (-1, 0) -> -e_x
    comp_side = BentTipOpticalRunoutCompensator.from_two_angle_side_views(
        [0.0, 0.5 * math.pi],
        [true_ey_mm, -true_ex_mm],
        tip_length_mm=58.0,
        sensor_sigma_mm=0.015,
    )
    assert comp_side.estimate.eccentricity_tool_mm[0] == pytest.approx(true_ex_mm, abs=1e-11)
    assert comp_side.estimate.eccentricity_tool_mm[1] == pytest.approx(true_ey_mm, abs=1e-11)

    # Verify feedforward SE(3) compensation places bent-tip apex strictly on desired well center at any yaw!
    for test_yaw in (-0.7, 0.0, 1.1):
        desired = PoseSE3(xyz=(0.245, 0.012, 0.018), rpy=(0.0, 0.0, test_yaw))
        cmd_pose = comp_wrist.compensate_pose_se3(desired)
        physical_apex = np.asarray(cmd_pose.xyz) + comp_wrist.tip_deflection_world_m(cmd_pose.rotation_matrix())
        assert np.allclose(physical_apex, desired.xyz, atol=1e-12)

    # On a 384-well plate (1.80 mm radius, r_tip = 0.55 mm) with 0.55 mm conformal deck residual
    # (leaving 0.70 mm margin): uncompensated 0.80 mm bent tip triggers SAFE_HOLD, whereas
    # two-angle optical compensation restores +0.56 mm safe margin -> CALIBRATED_READY!
    src_3 = np.array([[0.20, 0.05, 0.0], [0.30, 0.05, 0.0], [0.20, -0.02, 0.0]], dtype=np.float64)
    dst_mod = src_3.copy()
    dst_mod[2, 0] += 0.00046  # ~0.53 mm conformal 3-point LOO residual

    guard_uncomp = calibrate_deck_fiducials(
        src_3,
        dst_mod,
        clearance_mm=WELL_RADIUS_384_MM,
        r_tip_mm=0.55,
        tip_compensator=comp_wrist,
        apply_tip_compensation=False,
        plunge_depth_mm=8.0,
    )
    assert guard_uncomp.status == "SAFE_HOLD"
    assert guard_uncomp.decision.effective_margin_mm <= 0.0

    guard_comp = calibrate_deck_fiducials(
        src_3,
        dst_mod,
        clearance_mm=WELL_RADIUS_384_MM,
        r_tip_mm=0.55,
        tip_compensator=comp_wrist,
        apply_tip_compensation=True,
        plunge_depth_mm=8.0,
    )
    assert guard_comp.status == "CALIBRATED_READY"
    assert guard_comp.decision.effective_margin_mm > 0.35

    # Severely kinked tip (2.0 mm > max_compensatable_runout_mm = 1.6 mm) always triggers SAFE_HOLD
    comp_kinked = BentTipOpticalRunoutCompensator.from_two_angle_side_views(
        [0.0, 0.5 * math.pi], [1.60, -1.20], tip_length_mm=58.0
    )
    guard_kinked = calibrate_deck_fiducials(
        src_3,
        src_3,
        clearance_mm=WELL_RADIUS_384_MM,
        r_tip_mm=0.55,
        tip_compensator=comp_kinked,
        apply_tip_compensation=True,
    )
    assert guard_kinked.status == "SAFE_HOLD"
    assert "BENT_TIP_RUNOUT_EXCEEDS_LIMIT" in (guard_kinked.decision.halt_reason or "")


def test_r07_squeeze_report_json_integrity() -> None:
    report_path = Path(__file__).resolve().parents[1] / "benchmarks" / "r07_squeeze_report.json"
    assert report_path.is_file(), f"Missing R07 benchmark report: {report_path}"
    data = json.loads(report_path.read_text(encoding="utf-8"))

    assert data["schema"] == "lab-hands/r07-squeeze-report/v1"
    assert data["round"] == "R07"
    assert data["repo"] == "lab-hands"

    after_rows = data["after_r07_whole_plate_and_batch_planner"]
    for key, row in after_rows.items():
        if key.startswith("batched_"):
            assert row["status"] == "OK", f"Unexpected non-OK status in {key}: {row}"
            assert row["all_safe"] is True, f"Expected all_safe=True in {key}: {row}"
            assert row["spills"] == 0
            assert row["min_clearance_mm"] > 5.0
            assert row["speedup_trajectories_per_sec_x"] >= 10.0

    parity = data["scalar_vs_batched_parity"]
    assert parity["collision_classification_agreement_pct"] == 100.0
    assert parity["swept_edge_classification_agreement_pct"] == 100.0
    assert parity["slosh_spill_classification_agreement_pct"] == 100.0
    assert parity["fk_se3_max_abs_err_m"] < 1e-12
    assert parity["clearance_se3_max_abs_err_m"] < 1e-12
    assert parity["slosh_meniscus_max_abs_err_m"] < 1e-12

    calib = data["fiducial_se3_calibration_and_tip_runout_safety"]
    assert calib["kabsch_umeyama_reflection_safety"]["det_rotation_nominal"] == pytest.approx(1.0, abs=1e-11)
    assert calib["kabsch_umeyama_reflection_safety"]["det_rotation_mirrored_3d"] == pytest.approx(1.0, abs=1e-11)
    assert calib["kabsch_umeyama_reflection_safety"]["mirrored_3d_status"] == "SAFE_HOLD"
    assert calib["kabsch_umeyama_reflection_safety"]["mirrored_2d_status"] == "SAFE_HOLD"
    assert calib["plate_384_well_conformal_gate"]["nominal_35um_status"] == "CALIBRATED_READY"
    assert calib["plate_384_well_conformal_gate"]["miscalibrated_corner_status"] == "SAFE_HOLD"
    assert calib["bent_tip_optical_runout_guard"]["uncompensated_status"] == "SAFE_HOLD"
    assert calib["bent_tip_optical_runout_guard"]["compensated_status"] == "CALIBRATED_READY"

