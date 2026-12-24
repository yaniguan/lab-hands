"""Wrench-only contact observation for the active spiral insertion (issue #42)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lab_hands.tactile import ClearVesselBevel, ContactWrench3D, run_active_tactile_insertion
from lab_hands.tactile_observation import (
    AnalyticContactClassifier,
    WrenchSensor,
    WrenchSensorSpec,
    benchmark_wrench_observation,
    calibrate_contact_classifier,
    coarse_true_state,
    evaluate_wrench_criteria,
)

RIM = 0.010
BEV = 0.0005


def _clf(**kw):
    return AnalyticContactClassifier(contact_fz_n=0.01, shear_ratio=0.2, **kw)


def test_classifier_rules():
    clf = _clf()
    assert clf.classify([0, 0, 0.0], z_cmd_m=RIM + 0.001, z_rim_m=RIM, bevel_depth_m=BEV) == "free"
    assert clf.classify([0, 0, 0.0], z_cmd_m=RIM - 0.0002, z_rim_m=RIM, bevel_depth_m=BEV) == "bore"
    assert clf.classify([0.0, 0.0, 0.3], z_cmd_m=RIM - 1e-5, z_rim_m=RIM, bevel_depth_m=BEV) == "flat_rim"
    assert clf.classify([0.2, 0.0, 0.3], z_cmd_m=RIM - 1e-5, z_rim_m=RIM, bevel_depth_m=BEV) == "chamfer"
    # Shear anti-parallel to commanded motion is a friction drag, not a chamfer.
    st = clf.classify(
        [-0.1, 0.0, 0.3], z_cmd_m=RIM - 1e-5, z_rim_m=RIM, bevel_depth_m=BEV, motion_dir_xy=np.array([1.0, 0.0])
    )
    assert st == "flat_rim"
    assert clf.classify([0, 0, 2.0], z_cmd_m=RIM - 0.002, z_rim_m=RIM, bevel_depth_m=BEV) == "jammed"
    assert clf.classify([0, 0, 0.3], z_cmd_m=RIM - 0.002, z_rim_m=RIM, bevel_depth_m=BEV) == "bore"


def test_noise_aware_threshold():
    clf = _clf().for_sensor(WrenchSensorSpec(force_noise_n=0.05))
    assert clf.effective_contact_fz_n == pytest.approx(0.15)
    assert clf.for_sensor(WrenchSensorSpec(force_noise_n=0.05, samples_per_step=4)).effective_contact_fz_n == pytest.approx(0.075)


def test_coarse_true_state():
    assert coarse_true_state("bore_two_point") == "bore"
    assert coarse_true_state("flat_rim", jammed=True) == "jammed"
    with pytest.raises(ValueError):
        coarse_true_state("nonsense")


def _cw(f):
    return ContactWrench3D(
        force_xyz_n=np.asarray(f, dtype=float),
        moment_xyz_nm=np.zeros(3),
        contact_state="flat_rim",
        jammed=False,
        wedged=False,
    )


def test_sensor_noise_free_identity_and_drift():
    cw = _cw([0.1, 0.0, 0.5])
    s = WrenchSensor(WrenchSensorSpec(force_noise_n=0.0, moment_noise_nm=0.0), np.random.default_rng(0))
    out = s.observe(cw)
    np.testing.assert_allclose(out.force_xyz_n, cw.force_xyz_n)
    assert out.contact_state == "flat_rim"
    d = WrenchSensor(
        WrenchSensorSpec(force_noise_n=0.0, moment_noise_nm=0.0, bias_drift_n_per_s=0.05, control_dt_s=0.01),
        np.random.default_rng(1),
    )
    for _ in range(100):
        out = d.observe(cw)
    # 99 completed steps x 0.01 s x 0.05 N/s of bias in a unit direction
    assert np.linalg.norm(out.force_xyz_n - cw.force_xyz_n) == pytest.approx(99 * 0.01 * 0.05, rel=1e-6)


def test_spec_validation():
    with pytest.raises(ValueError):
        WrenchSensorSpec(samples_per_step=0)
    with pytest.raises(ValueError):
        WrenchSensorSpec(force_noise_n=-1.0)


def test_oracle_default_unchanged_and_mode_validation():
    v = ClearVesselBevel()
    c = np.asarray(v.center_xy)
    a = run_active_tactile_insertion(c + np.array([0.002, 0.001]), np.random.default_rng(3), vessel=v)
    b = run_active_tactile_insertion(
        c + np.array([0.002, 0.001]), np.random.default_rng(3), vessel=v, observation_mode="oracle"
    )
    assert a.success == b.success and a.steps == b.steps and a.peak_force_n == b.peak_force_n
    assert b.observation_mode == "oracle"
    with pytest.raises(ValueError):
        run_active_tactile_insertion(c, np.random.default_rng(0), vessel=v, observation_mode="psychic")


def test_wrench_mode_low_noise_inserts_without_false_capture():
    clf = calibrate_contact_classifier(n_rollouts=30)
    assert clf.calibration["n_rollouts"] == 30
    assert 0.0 < clf.contact_fz_n
    v = ClearVesselBevel()
    c = np.asarray(v.center_xy)
    spec = WrenchSensorSpec(force_noise_n=0.0015)
    wins = 0
    for i in range(8):
        r = run_active_tactile_insertion(
            c + 0.0025 * np.array([math.cos(i), math.sin(i)]),
            np.random.default_rng([7, i]),
            vessel=v,
            observation_mode="wrench",
            wrench_sensor_spec=spec,
            contact_classifier=clf.for_sensor(spec),
        )
        assert r.observation_mode == "wrench"
        assert not r.false_capture
        wins += int(r.success)
    assert wins >= 6


def test_benchmark_smoke_and_criteria():
    clf = calibrate_contact_classifier(n_rollouts=20)
    res = benchmark_wrench_observation(
        n_trials=6,
        classifier=clf,
        noise_levels_n=(0.0015, 0.05),
        drift_variant=(0.05, 0.05),
        averaged_variant=None,
        out_of_range_mm=(4.0, 6.0),
    )
    assert {(c["sensor"], c["mode"]) for c in res["cells"]} >= {("noise_0.05N", "wrench"), ("noise_0.0015N", "oracle")}
    assert len(res["out_of_range"]) == 3
    assert {c["mode"] for c in res["out_of_range"]} == {"oracle", "wrench", "sequential"}
    for c in res["cells"]:
        lo, hi = c["success_wilson95_pct"]
        assert lo <= c["success_rate_pct"] <= hi
    crit = evaluate_wrench_criteria(res)
    assert set(crit) >= {"success", "kill", "wrench_success_rate_pct"}
    fake = {"cells": [{"sensor": "noise_0.05N", "mode": "wrench", "success_rate_pct": 95.0,
                       "false_capture_rate_pct": 1.0, "mean_peak_force_n": 0.7}]}
    assert evaluate_wrench_criteria(fake)["success"] and not evaluate_wrench_criteria(fake)["kill"]
    fake["cells"][0]["success_rate_pct"] = 50.0
    assert evaluate_wrench_criteria(fake)["kill"]
