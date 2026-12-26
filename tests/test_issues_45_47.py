"""Regression tests for issues #45 (collision-free slosh move), #46 (tilt joint limits) and #47
(sequential capture test for wrench-mode tactile insertion)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from lab_hands.collision import (
    DEFAULT_SCENE_3D,
    BenchScene3D,
    batch_min_clearance_se3,
    in_collision_se3,
)
from lab_hands.kinematics_se3 import DEFAULT_UR5E
from lab_hands.slosh_dynamics import STAGE_INDEXING_QDD_MAX, plan_stage_indexing_move
from lab_hands.tactile import ClearVesselBevel, run_active_tactile_insertion
from lab_hands.tactile_observation import (
    AnalyticContactClassifier,
    SequentialCaptureState,
    SequentialCaptureTest,
    WrenchSensorSpec,
    benchmark_wrench_observation,
    calibrate_contact_classifier,
    evaluate_sequential_criteria,
)
from lab_hands.tilt_compensation import (
    JOINT_LIMIT_RATIO_TOL,
    PlatePoseTrajectory,
    build_stage_indexing_toppra,
    evaluate_tilt_criteria,
    feasible_time_scale,
    plan_tilt_compensation,
    plate_pose_trajectory_from_joints,
    plate_world_kinematics,
    run_tilt_vs_shaping_sweep,
    solve_tilt_ik,
    time_scale_pose_trajectory,
)

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks" / "results"


@pytest.fixture(scope="module")
def stage_move():
    return plan_stage_indexing_move(np.random.default_rng(20261127))


# ---------------------------------------------------------------------------
# Issue #45: slosh benchmark move must be collision-free in its own scene
# ---------------------------------------------------------------------------


def test_stage_indexing_move_clears_full_scene_including_table(stage_move):
    arm, scene = DEFAULT_UR5E, DEFAULT_SCENE_3D
    assert scene.include_table_slab
    assert not in_collision_se3(stage_move.q_start, arm, scene)
    assert not in_collision_se3(stage_move.q_goal, arm, scene)
    clear = batch_min_clearance_se3(stage_move.toppra.q, arm, scene)
    assert float(np.min(clear)) >= scene.margin_m
    assert stage_move.min_clearance_full_scene_m == pytest.approx(float(np.min(clear)))
    rec = stage_move.clearance_record()
    assert rec["planner_fallback"] is False and rec["table_slab_checked"] is True
    assert rec["min_clearance_full_scene_mm"] >= rec["planner_margin_mm"] == 5.0
    # Same plate excitation as before: 90 mm deck step plus 18 deg wrist yaw
    t0, t1 = (arm.fk_poe(stage_move.toppra.q[i]) for i in (0, -1))
    assert float(np.linalg.norm(t1[:3, 3] - t0[:3, 3])) == pytest.approx(math.hypot(0.02, 0.09), abs=1e-4)
    yaw = math.atan2(t1[1, 0], t1[0, 0]) - math.atan2(t0[1, 0], t0[0, 0])
    assert abs(yaw) == pytest.approx(0.32, abs=1e-3)


def test_stage_indexing_move_raises_instead_of_straight_chord_fallback():
    # A box around the plate poses leaves no collision-free start IK
    blocked = BenchScene3D(obstacles_3d=DEFAULT_SCENE_3D.obstacles_3d + ((0.15, -0.15, 0.15, 0.35, 0.15, 0.40),))
    with pytest.raises(RuntimeError, match="collision-free"):
        plan_stage_indexing_move(np.random.default_rng(0), scene_3d=blocked)


def test_tilt_module_rebuilds_the_same_collision_free_move(stage_move):
    base = build_stage_indexing_toppra()
    np.testing.assert_allclose(base.q, stage_move.toppra.q)
    assert base.duration_s == pytest.approx(stage_move.toppra.duration_s)


def test_committed_results_report_full_scene_clearance():
    frontier = json.loads((RESULTS / "frontier_benchmark_summary.json").read_text())
    clr = frontier["slosh_factorial_6dof"]["clearance"]
    assert clr["planner_fallback"] is False and clr["table_slab_checked"] is True
    assert clr["min_clearance_full_scene_mm"] >= 5.0
    tilt = json.loads((RESULTS / "tilt_slosh_sweep.json").read_text())["sweep"]
    tc = tilt["clearance"]
    assert tc["table_slab_checked"] is True and tc["n_obstacles_checked"] == len(DEFAULT_SCENE_3D.obstacles_3d)
    assert tc["nominal_path_min_clearance_full_scene_mm"] >= 5.0
    assert tc["nominal_path_min_clearance_mm"] == tc["nominal_path_min_clearance_full_scene_mm"]
    assert tilt["base_toppra_duration_s"] == frontier["slosh_factorial_6dof"]["base_toppra_duration_s"]


# ---------------------------------------------------------------------------
# Issue #46: tilted joint paths must respect the joint limits the move was timed against
# ---------------------------------------------------------------------------


def test_feasible_time_scale_and_uniform_retiming():
    assert feasible_time_scale(0.5, 0.7) == 1.0
    assert feasible_time_scale(0.5, 2.25) == pytest.approx(1.5)
    assert feasible_time_scale(1.8, 2.25) == pytest.approx(1.8)
    n, dt = 200, 0.004
    t = np.arange(n) * dt
    s = t / t[-1]
    pos = np.column_stack([0.1 * (10 * s**3 - 15 * s**4 + 6 * s**5), np.zeros(n), np.full(n, 0.3)])
    rot = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    traj = PlatePoseTrajectory(t=t, pos=pos, rot=rot)
    slow = time_scale_pose_trajectory(traj, 1.25)
    assert slow.duration_s == pytest.approx(1.25 * traj.duration_s)
    np.testing.assert_allclose(plate_world_kinematics(slow)[0], plate_world_kinematics(traj)[0] / 1.25**2, atol=1e-12)
    with pytest.raises(ValueError):
        time_scale_pose_trajectory(traj, 0.9)


def _criteria_row(acc_ratio, vel_ratio=0.5):
    return {
        "spill_rate_pct": 0.0,
        "spill_rate_wilson95_pct": [0.0, 1.0],
        "mean_cycle_overhead_pct": 1.0,
        "max_corner_eta_over_h_free": 0.3,
        "min_clearance_mm": 20.0,
        "corner384_over_0p70_pct": 0.0,
        "max_joint_acc_ratio": acc_ratio,
        "max_joint_vel_ratio": vel_ratio,
    }


def test_tilt_plan_on_stage_move_exceeds_joint_limits_and_criteria_fail(stage_move):
    base = stage_move.toppra
    pose = plate_pose_trajectory_from_joints(DEFAULT_UR5E, base.t, base.q)
    plan = plan_tilt_compensation(pose)
    ik = solve_tilt_ik(DEFAULT_UR5E, plan, check_edges=False, qdd_limit=STAGE_INDEXING_QDD_MAX)
    assert ik.success
    assert ik.max_joint_acc_ratio > 1.0  # untimed tilted wrist path breaks the TOPP-RA bounds

    zvd = _criteria_row(0.69)
    zvd.update(spill_rate_pct=10.0, spill_rate_wilson95_pct=[5.0, 20.0], mean_cycle_overhead_pct=18.0)
    feasible = {"tilt_ZV": _criteria_row(1.0), "toppra_ZVD": zvd}
    ok = evaluate_tilt_criteria({"nominal": feasible, "perturbed": feasible}, planner_margin_mm=5.0)
    assert ok["success"] and not ok["kill"]
    assert ok["per_surrogate"]["nominal"]["joint_acc_within_limits"]

    infeasible = {"tilt_ZV": _criteria_row(ik.max_joint_acc_ratio), "toppra_ZVD": zvd}
    bad = evaluate_tilt_criteria({"nominal": infeasible, "perturbed": infeasible}, planner_margin_mm=5.0)
    per = bad["per_surrogate"]["nominal"]
    assert not bad["success"]
    assert per["joint_acc_within_limits"] is False and per["all_controllers_within_joint_limits"] is False
    assert per["tilt_ZV_max_joint_acc_ratio"] == pytest.approx(ik.max_joint_acc_ratio)

    vel_bad = {"tilt_ZV": _criteria_row(0.9, vel_ratio=1.2), "toppra_ZVD": zvd}
    assert not evaluate_tilt_criteria({"nominal": vel_bad}, planner_margin_mm=5.0)["success"]
    # A joint path that was never checked cannot pass
    unchecked = {"tilt_ZV": _criteria_row(float("nan")), "toppra_ZVD": zvd}
    assert not evaluate_tilt_criteria({"nominal": unchecked}, planner_margin_mm=5.0)["success"]


def test_overhead_kill_when_feasible_tilt_is_not_cheaper_than_zvd():
    zvd = _criteria_row(0.69)
    zvd.update(mean_cycle_overhead_pct=18.0)
    slow_tilt = _criteria_row(1.0)
    slow_tilt.update(mean_cycle_overhead_pct=30.0)
    out = evaluate_tilt_criteria({"nominal": {"tilt_ZV": slow_tilt, "toppra_ZVD": zvd}}, planner_margin_mm=5.0)
    assert out["kill"] and "not below toppra_ZVD" in out["kill_reasons"][0]


def test_sweep_retimes_tilted_paths_into_joint_limits(stage_move):
    res = run_tilt_vs_shaping_sweep(
        fill_fractions=(0.5,),
        liquid_ids=("water",),
        labware_ids=("96_well",),
        seeds_per_side=1,
        surrogates={"nominal": (0.18, 0.20)},
        base_toppra=stage_move.toppra,
    )
    summ = res["summary_by_surrogate"]["nominal"]
    for c, v in summ.items():
        assert v["max_joint_acc_ratio"] <= 1.0 + JOINT_LIMIT_RATIO_TOL, c
        assert v["max_joint_vel_ratio"] <= 1.0 + JOINT_LIMIT_RATIO_TOL, c
    for c in ("tilt_only", "tilt_ZV"):
        assert summ[c]["max_joint_acc_ratio_before_retiming"] > 1.0
        assert summ[c]["max_time_scale"] == pytest.approx(
            math.sqrt(summ[c]["max_joint_acc_ratio_before_retiming"]), rel=1e-3
        )
    assert summ["toppra_unshaped"]["max_time_scale"] == 1.0
    assert res["criteria"]["per_surrogate"]["nominal"]["all_controllers_within_joint_limits"]


def test_committed_tilt_sweep_rows_within_joint_limits():
    sweep = json.loads((RESULTS / "tilt_slosh_sweep.json").read_text())["sweep"]
    for s_name, summ in sweep["summary_by_surrogate"].items():
        assert set(summ) == {"toppra_unshaped", "toppra_ZVD", "tilt_only", "tilt_ZV"}
        for c, v in summ.items():
            assert v["max_joint_acc_ratio"] <= 1.0 + JOINT_LIMIT_RATIO_TOL, (s_name, c)
            assert v["max_joint_vel_ratio"] <= 1.0 + JOINT_LIMIT_RATIO_TOL, (s_name, c)
        crit = sweep["criteria"]["per_surrogate"][s_name]
        assert crit["joint_acc_within_limits"] and crit["all_controllers_within_joint_limits"]


# ---------------------------------------------------------------------------
# Issue #47: sequential capture test instead of a one-sample latch
# ---------------------------------------------------------------------------

D_PROBE = 0.00006  # spiral probe depth below the rim


def test_llr_signs_and_boundary():
    t = SequentialCaptureTest(noise_sigma_n=0.05)
    f_rim = t.rim_stiffness_n_m * D_PROBE
    assert t.boundary == pytest.approx(math.log(0.99 / 1e-3))
    assert t.llr_open([0.0, 0.0, f_rim], D_PROBE) < 0.0
    assert t.llr_open([0.0, 0.0, 0.0], D_PROBE) > 0.0
    assert t.llr_open([0.0, 0.0, 0.0], 0.0) == 0.0 and t.llr_open([0.0, 0.0, 0.0], -0.001) == 0.0
    # Rim vs chamfer-edge: rim reaction with no shear favors rim, chamfer reaction with shear does not
    d = 0.0004
    f_rim = t.rim_stiffness_n_m * d
    assert t.llr_rim([0.0, 0.0, f_rim], d) > 0.0
    fz_ch = 0.55 * f_rim
    assert t.llr_rim([0.385 * fz_ch, 0.0, fz_ch], d) < 0.0
    with pytest.raises(ValueError):
        SequentialCaptureTest(chamfer_fz_fraction=1.2)


def test_one_noisy_rim_sample_does_not_latch_capture():
    spec = WrenchSensorSpec(force_noise_n=0.05)
    clf = AnalyticContactClassifier(contact_fz_n=0.0005, shear_ratio=0.19).for_sensor(spec)
    f_noisy = [0.0, 0.0, 0.10]  # rim reaction 0.144 N minus ~1 sigma of noise
    # The one-shot classifier calls this sample an opening (sub-threshold F_z below the rim)
    assert clf.classify(f_noisy, z_cmd_m=0.02 - D_PROBE, z_rim_m=0.02, bevel_depth_m=0.0007) == "bore"
    st = SequentialCaptureState(SequentialCaptureTest().for_sensor(spec))
    assert not st.update_open(f_noisy, D_PROBE) and st.s_open == 0.0
    # A deeper dip is evidence for the opening but stays below the boundary: dwell, not latch
    assert not st.update_open([0.0, 0.0, 0.03], D_PROBE)
    assert 0.0 < st.s_open < st.test.boundary and st.should_dwell()
    # Consecutive opening-like samples cross the boundary
    crossed = False
    for _ in range(4):
        crossed = st.update_open([0.0, 0.0, 0.0], D_PROBE)
        if crossed:
            break
    assert crossed


def test_unlatch_after_rim_is_felt_again():
    st = SequentialCaptureState(SequentialCaptureTest(max_dwell_steps=2).for_sensor(WrenchSensorSpec(force_noise_n=0.01)))
    assert st.update_open([0.0, 0.0, 0.0], D_PROBE)
    st.latch()
    assert st.s_open == 0.0
    d = 0.0004
    assert st.update_rim([0.0, 0.0, st.test.rim_stiffness_n_m * d], d)
    st.unlatch()
    assert st.unlatch_count == 1 and st.s_rim == 0.0
    # Dwell budget is bounded
    st.update_open([0.0, 0.0, 0.1], D_PROBE)
    st.s_open = 0.5 * st.test.boundary
    assert st.should_dwell() and st.should_dwell() and not st.should_dwell()


def test_from_calibration_uses_rim_stiffness_and_chamfer_ratios():
    t = SequentialCaptureTest.from_calibration(
        {"rim_stiffness_n_m": 2000.0, "max_chamfer_fz_fraction": 0.55, "min_chamfer_shear_ratio": 0.4}
    )
    assert t.rim_stiffness_n_m == 2000.0
    assert t.chamfer_fz_fraction == pytest.approx(0.65)
    assert t.chamfer_shear_ratio == 0.4
    assert SequentialCaptureTest.from_calibration({}) == SequentialCaptureTest()


@pytest.fixture(scope="module")
def calibrated():
    return calibrate_contact_classifier(n_rollouts=30)


def test_calibration_fits_rim_stiffness(calibrated):
    cal = calibrated.calibration
    v = ClearVesselBevel()
    assert cal["rim_stiffness_n_m"] == pytest.approx(v.stiffness_z_n_m, rel=1e-6)
    assert 0.0 < cal["max_chamfer_fz_fraction"] < 1.0


def test_sequential_mode_cuts_false_capture_vs_one_shot_latch(calibrated):
    res = benchmark_wrench_observation(
        n_trials=40,
        classifier=calibrated,
        noise_levels_n=(0.01,),
        drift_variant=None,
        averaged_variant=None,
        out_of_range_mm=None,
        modes=("wrench", "sequential"),
    )
    cells = {c["mode"]: c for c in res["cells"]}
    assert cells["sequential"]["false_capture_count"] == 0
    assert cells["wrench"]["false_capture_count"] > 0
    assert cells["sequential"]["success_count"] > cells["wrench"]["success_count"]
    assert res["sequential_test"]["rim_stiffness_n_m"] == pytest.approx(2400.0)


def test_sequential_mode_oracle_unchanged_and_result_fields():
    v = ClearVesselBevel()
    c = np.asarray(v.center_xy)
    spec = WrenchSensorSpec(force_noise_n=0.01)
    r = run_active_tactile_insertion(
        c + np.array([0.0025, 0.0]), np.random.default_rng(5), vessel=v, observation_mode="sequential", wrench_sensor_spec=spec
    )
    assert r.observation_mode == "sequential" and r.unlatch_count >= 0
    o = run_active_tactile_insertion(c + np.array([0.0025, 0.0]), np.random.default_rng(5), vessel=v)
    assert o.observation_mode == "oracle" and o.unlatch_count == 0


def test_sequential_criteria_logic():
    def cell(mode, sensor, succ, ci, fcap):
        return {"mode": mode, "sensor": sensor, "success_rate_pct": succ, "success_wilson95_pct": ci,
                "false_capture_rate_pct": fcap}

    good = {"cells": [cell("wrench", s, 68.0, [63.79, 71.94], 26.2) for s in ("noise_0.01N", "noise_0.05N_avg10")]
            + [cell("sequential", s, 92.0, [89.3, 94.1], 0.4) for s in ("noise_0.01N", "noise_0.05N_avg10")]}
    out = evaluate_sequential_criteria(good)
    assert out["success"] and not out["kill"]
    good["cells"][-1] = cell("sequential", "noise_0.05N_avg10", 70.0, [65.8, 73.9], 16.0)
    out = evaluate_sequential_criteria(good)
    assert not out["success"] and out["kill"]
    assert out["per_sensor"]["noise_0.05N_avg10"]["wilson_intervals_separated"] is False
    with pytest.raises(KeyError):
        evaluate_sequential_criteria({"cells": []})


def test_committed_wrench_results_have_sequential_rows():
    res = json.loads((RESULTS / "tactile_wrench_observation.json").read_text())
    pairs = {(c["sensor"], c["mode"]) for c in res["cells"]}
    for sensor in {c["sensor"] for c in res["cells"]}:
        assert {(sensor, m) for m in ("oracle", "wrench", "sequential")} <= pairs
    assert res["n_trials"] == 500 and res["seed"] == 20261127
    crit = res["sequential_criteria"]
    assert set(crit["per_sensor"]) == {"noise_0.01N", "noise_0.05N_avg10"}
    assert crit == evaluate_sequential_criteria(res)
