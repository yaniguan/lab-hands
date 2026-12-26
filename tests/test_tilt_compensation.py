"""Slosh-free tilt compensation vs input shaping (issue #43)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lab_hands.slosh_dynamics import simulate_nonlinear_bessel_slosh
from lab_hands.tilt_compensation import (
    PlatePoseTrajectory,
    TiltLawConfig,
    cap_tilt,
    evaluate_tilt_criteria,
    gaussian_smooth_zero_phase,
    plan_tilt_compensation,
    rate_limit_zero_phase,
    rotation_from_tilt_xy,
    run_tilt_vs_shaping_sweep,
    tilt_target_from_specific_force,
)

G = 9.80665


def test_orientation_law_aligns_plate_normal_with_specific_force():
    f = np.array([[0.0, 0.0, G], [3.0, 0.0, G], [0.0, -2.0, G], [1.5, 2.5, G]])
    phi = tilt_target_from_specific_force(f)
    np.testing.assert_allclose(phi[0], 0.0, atol=1e-15)
    assert phi[1, 1] == pytest.approx(math.atan2(3.0, G))
    normals = rotation_from_tilt_xy(phi) @ np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(normals, f / np.linalg.norm(f, axis=1, keepdims=True), atol=1e-12)


def test_cap_rate_and_smoothing():
    phi = np.array([[0.5, 0.0], [0.0, 0.1], [0.3, 0.4]])
    capped = cap_tilt(phi, math.radians(15.0))
    assert np.all(np.linalg.norm(capped, axis=1) <= math.radians(15.0) + 1e-12)
    np.testing.assert_allclose(capped[1], phi[1])
    step = np.vstack([np.zeros((10, 2)), np.full((10, 2), 0.2)])
    lim = rate_limit_zero_phase(step, 0.01, 1.0)
    assert np.max(np.linalg.norm(np.diff(lim, axis=0), axis=1)) <= 0.01 + 1e-12
    np.testing.assert_allclose(gaussian_smooth_zero_phase(step, 0.01, 0.0), step)


def test_config_validation():
    with pytest.raises(ValueError):
        TiltLawConfig(max_tilt_deg=95.0)
    with pytest.raises(ValueError):
        TiltLawConfig(rate_mode="bang")


def _lateral_move(n=200, dt=0.004, dist=0.1):
    t = np.arange(n) * dt
    s = t / t[-1]
    x = dist * (10 * s**3 - 15 * s**4 + 6 * s**5)
    pos = np.column_stack([x, np.zeros(n), np.full(n, 0.3)])
    rot = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    return PlatePoseTrajectory(t=t, pos=pos, rot=rot)


def test_plan_respects_caps_and_tilts_against_acceleration():
    cfg = TiltLawConfig()
    plan = plan_tilt_compensation(_lateral_move(), cfg)
    mags = np.linalg.norm(plan.tilt_xy_rad, axis=1)
    assert plan.max_tilt_deg <= cfg.max_tilt_deg + 1e-9
    assert np.max(mags) > 0.0
    dt = plan.pose.dt
    assert np.max(np.linalg.norm(np.diff(plan.tilt_xy_rad, axis=0), axis=1)) / dt <= math.radians(cfg.max_tilt_rate_deg_s) * 1.01
    # Accelerating in +x: the law tilts about +y (plate normal leans toward +x) at the start.
    i = int(np.argmax(np.abs(plan.tilt_xy_rad[:, 1])))
    assert abs(plan.tilt_xy_rad[i, 0]) < 1e-9


def test_cos_tilt_floor_default_is_unchanged():
    acc = np.zeros((200, 3))
    acc[:60, 0] = 4.0
    acc[60:120, 0] = -4.0
    kw = dict(well_radius_m=0.0035, well_depth_m=0.0107, fill_height_m=0.006)
    a = simulate_nonlinear_bessel_slosh(acc, 0.003, **kw)
    b = simulate_nonlinear_bessel_slosh(acc, 0.003, cos_tilt_floor=0.20, **kw)
    for k, v in vars(a).items():
        np.testing.assert_array_equal(np.asarray(v), np.asarray(vars(b)[k]))


def test_sweep_smoke_and_criteria():
    res = run_tilt_vs_shaping_sweep(
        fill_fractions=(0.5,),
        liquid_ids=("water",),
        labware_ids=("96_well", "384_well"),
        seeds_per_side=1,
        check_ik=False,
    )
    summ = res["summary_by_surrogate"]
    assert set(summ) == {"nominal", "perturbed"}
    for s in summ.values():
        assert {"toppra_unshaped", "toppra_ZVD", "tilt_only", "tilt_ZV"} <= set(s)
        assert s["tilt_ZV"]["n_trials"] == 4
    assert "success" in res["criteria"] and "kill" in res["criteria"]


def test_criteria_logic():
    def row(spill, ci, over, corner, clear=20.0, c384=0.0):
        # Joint ratios default to feasible values; issue #46 makes a missing ratio fail the criteria.
        return {"spill_rate_pct": spill, "spill_rate_wilson95_pct": ci, "mean_cycle_overhead_pct": over,
                "max_corner_eta_over_h_free": corner, "min_clearance_mm": clear, "corner384_over_0p70_pct": c384,
                "max_joint_acc_ratio": 0.9, "max_joint_vel_ratio": 0.8}
    good = {"tilt_ZV": row(2.0, [1.0, 3.0], 5.0, 0.5), "toppra_ZVD": row(8.0, [6.0, 10.0], 20.17, 0.6)}
    out = evaluate_tilt_criteria({"nominal": good, "perturbed": good}, planner_margin_mm=5.0)
    assert out["success"] and not out["kill"]
    bad = {"tilt_ZV": row(12.0, [9.0, 15.0], 12.0, 0.9, c384=12.0), "toppra_ZVD": row(8.0, [6.0, 10.0], 20.17, 0.6)}
    out = evaluate_tilt_criteria({"nominal": good, "perturbed": bad}, planner_margin_mm=5.0)
    assert not out["success"] and out["kill"] and len(out["kill_reasons"]) == 2
