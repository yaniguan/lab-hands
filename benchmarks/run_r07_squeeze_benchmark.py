"""Generate Round 07 (`R07`) Before-vs-After performance & calibration safety report.

Measures:
1. Exact kernel-level and whole-plate (`B = 96` & `B = 384`) Before vs After `trajectories/sec`
   and `us/waypoint` across Scalar Reference, Batched NumPy SIMD, and Batched PyTorch (`CPU`/`CUDA`).
2. `100%` collision-detection, swept-edge, multi-well Lie-bracket acceleration, and nonlinear
   Bessel slosh-bound parity between scalar and batched/PyTorch kernels.
3. Hardware Kabsch/Umeyama `SE(3)` fiducial registration (`det(R) == +1`), mirrored reflection
   rejection, Leave-One-Fiducial-Out conformal residual gate on `384-well` plates (`R = 1.80 mm`),
   and two-angle optical bent-tip runout compensation.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab_hands import (  # noqa: E402
    DEFAULT_OPENTRONS_FLEX,
    DEFAULT_SCENE_3D,
    DEFAULT_UR5E,
    HAS_TORCH,
    LABWARE_SLOSH_SPECS,
    LIQUID_CATALOG,
    WELL_RADIUS_96_MM,
    WELL_RADIUS_384_MM,
    BentTipOpticalRunoutCompensator,
    PoseSE3,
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
    plan_scalar_to_wells_reference,
    simulate_nonlinear_bessel_slosh,
)

# Recorded on clean origin/main before R07 hot-loop & batched tensor vectorization
ORIGIN_MAIN_BEFORE_BASELINE: Dict[str, Any] = {
    "measured_on_commit": "origin/main (pre-R07)",
    "frontier_se3_planning_s": 44.9218,
    "frontier_slosh_factorial_s": 3.2874,
    "demo_ur5e_2seeds_s": 7.8958,
    "scalar_min_clearance_se3_us_per_wp": 384.713,
    "scalar_multi_well_kinematics_us_per_wp": 576.151,
    "scalar_slosh_traj_per_s": 54.81,
    "scalar_slosh_us_per_wp": 142.542,
    "scalar_toppra_traj_per_s": 78.92,
    "scalar_toppra_us_per_wp": 45.743,
    "whole_plate_ur5e_96_well_before": {
        "n_wells": 96,
        "elapsed_s": 44.0787,
        "trajectories_per_sec": 2.178,
        "us_per_waypoint": 2094.794,
    },
    "whole_plate_ur5e_384_well_before_extrapolated_from_24": {
        "n_wells_sampled": 24,
        "sample_elapsed_s": 10.7264,
        "estimated_384_elapsed_s": 171.6224,
        "trajectories_per_sec": 2.237,
        "us_per_waypoint": 1937.216,
    },
}


def _measure_kernel_microbenchmarks(device: str | None) -> Dict[str, Any]:
    rng = np.random.default_rng(202607)
    arm = DEFAULT_UR5E
    lw96 = LABWARE_SLOSH_SPECS["96_well"]
    liq = LIQUID_CATALOG["water"]
    fill_h = 0.75 * lw96.well_depth_m

    # 1. Batched 3D capsule-AABB + self-collision clearance across 9,600 6-DoF configurations
    qs_9600 = np.stack([arm.sample_configuration(rng) for _ in range(9600)], axis=0)
    bk = "torch" if HAS_TORCH else "numpy"
    _ = batch_min_clearance_se3_tensor(qs_9600[:64], arm, DEFAULT_SCENE_3D, attached_tip_length_m=0.095, backend=bk, device=device)
    t0 = time.perf_counter()
    _ = batch_min_clearance_se3_tensor(qs_9600, arm, DEFAULT_SCENE_3D, attached_tip_length_m=0.095, backend=bk, device=device)
    dt_cl = time.perf_counter() - t0
    cl_us_wp = (dt_cl * 1e6) / float(qs_9600.shape[0])

    # 2. Batched 3D Lie-bracket multi-well accelerations across (B=96, T=128, K=5) = 12,288 waypoints
    tau = np.linspace(0.0, 0.5, 128, dtype=np.float64)
    q_btd = np.broadcast_to(arm.home_q[None, None, :] + 0.15 * np.sin(6.0 * tau)[None, :, None], (96, 128, 6)).copy()
    qd_btd = np.broadcast_to(0.90 * np.cos(6.0 * tau)[None, :, None] * np.ones((1, 1, 6)), (96, 128, 6)).copy()
    qdd_btd = np.broadcast_to(-5.40 * np.sin(6.0 * tau)[None, :, None] * np.ones((1, 1, 6)), (96, 128, 6)).copy()

    _ = batch_multi_well_accelerations_tensor(
        q_btd[:4], qd_btd[:4], qdd_btd[:4], arm, well_offsets_xyz=lw96.corner_offsets_xyz, attached_tip_length_m=0.095, backend=bk, device=device
    )
    t1 = time.perf_counter()
    acc_btk3 = batch_multi_well_accelerations_tensor(
        q_btd, qd_btd, qdd_btd, arm, well_offsets_xyz=lw96.corner_offsets_xyz, attached_tip_length_m=0.095, backend=bk, device=device
    )
    dt_kin = time.perf_counter() - t1
    kin_us_wp = (dt_kin * 1e6) / float(96 * 128)

    # 3. Fused nonlinear Bessel spherical-pendulum slosh across (B=384, T=128, K=5) = 49,152 waypoints (1,920 ODE channels)
    acc_384 = np.tile(acc_btk3, (4, 1, 1, 1))
    dt_step = float(tau[1] - tau[0])
    _ = batch_simulate_bessel_slosh_tensor(
        acc_384[:8], dt_step, well_radius_m=lw96.well_radius_m, well_depth_m=lw96.well_depth_m, fill_height_m=fill_h, liquid=liq, backend=bk, device=device
    )
    t2 = time.perf_counter()
    _ = batch_simulate_bessel_slosh_tensor(
        acc_384, dt_step, well_radius_m=lw96.well_radius_m, well_depth_m=lw96.well_depth_m, fill_height_m=fill_h, liquid=liq, backend=bk, device=device
    )
    dt_slosh = time.perf_counter() - t2

    return {
        "backend": bk,
        "device": ("cuda" if (HAS_TORCH and (device == "cuda")) else "cpu") if device is None else device,
        "min_clearance_se3_us_per_wp": round(cl_us_wp, 3),
        "min_clearance_se3_speedup_vs_origin_main_x": round(
            ORIGIN_MAIN_BEFORE_BASELINE["scalar_min_clearance_se3_us_per_wp"] / max(cl_us_wp, 1e-9), 2
        ),
        "multi_well_kinematics_us_per_wp": round(kin_us_wp, 3),
        "multi_well_kinematics_speedup_vs_origin_main_x": round(
            ORIGIN_MAIN_BEFORE_BASELINE["scalar_multi_well_kinematics_us_per_wp"] / max(kin_us_wp, 1e-9), 2
        ),
        "bessel_slosh_384_traj_per_s": round(384.0 / max(dt_slosh, 1e-9), 2),
        "bessel_slosh_384_us_per_wp": round((dt_slosh * 1e6) / float(384 * 128), 3),
        "bessel_slosh_speedup_vs_origin_main_x": round(
            (384.0 / max(dt_slosh, 1e-9)) / ORIGIN_MAIN_BEFORE_BASELINE["scalar_slosh_traj_per_s"], 2
        ),
    }


def _verify_parity_metrics(device: str | None) -> Dict[str, Any]:
    rng = np.random.default_rng(77)
    arm = DEFAULT_UR5E
    qs = np.stack([arm.sample_configuration(rng) for _ in range(64)], axis=0)
    bk = "torch" if HAS_TORCH else "numpy"

    s_fk = np.stack([arm.fk_poe(q) for q in qs], axis=0)
    b_fk = batch_fk_se3_tensor(qs, arm, backend=bk, device=device)

    s_cl = np.array([min_clearance_se3(q, arm, DEFAULT_SCENE_3D, attached_tip_length_m=0.095) for q in qs])
    b_cl = batch_min_clearance_se3_tensor(qs, arm, DEFAULT_SCENE_3D, attached_tip_length_m=0.095, backend=bk, device=device)

    s_co = np.array([in_collision_se3(q, arm, DEFAULT_SCENE_3D, attached_tip_length_m=0.095) for q in qs], dtype=bool)
    b_co = batch_in_collision_se3_tensor(qs, arm, DEFAULT_SCENE_3D, attached_tip_length_m=0.095, backend=bk, device=device)

    qa = qs[:32]
    qb = qs[32:]
    s_ed = np.array([edge_free_se3(a, b, arm, DEFAULT_SCENE_3D, attached_tip_length_m=0.095) for a, b in zip(qa, qb)], dtype=bool)
    b_ed = batch_edge_free_se3_tensor(qa, qb, arm, DEFAULT_SCENE_3D, attached_tip_length_m=0.095, backend=bk, device=device)

    lw = LABWARE_SLOSH_SPECS["384_well"]
    liq = LIQUID_CATALOG["pbs_surfactant"]
    fill_h = 0.80 * lw.well_depth_m
    tau = np.linspace(0.0, 0.55, 80, dtype=np.float64)
    dt_s = float(tau[1] - tau[0])
    q_tr = np.stack([arm.home_q[None, :] + 0.12 * np.sin(10.0 * tau)[:, None] * rng.uniform(-1, 1, size=(1, 6)) for _ in range(12)])
    qd_tr = np.gradient(q_tr, dt_s, axis=1)
    qdd_tr = np.gradient(qd_tr, dt_s, axis=1)

    b_acc = batch_multi_well_accelerations_tensor(
        q_tr, qd_tr, qdd_tr, arm, well_offsets_xyz=lw.corner_offsets_xyz, attached_tip_length_m=0.095, backend=bk, device=device
    )
    s_sl = [
        simulate_nonlinear_bessel_slosh(
            b_acc[i], dt_s, well_radius_m=lw.well_radius_m, well_depth_m=lw.well_depth_m, fill_height_m=fill_h, liquid=liq
        )
        for i in range(12)
    ]
    b_sl = batch_simulate_bessel_slosh_tensor(
        b_acc, dt_s, well_radius_m=lw.well_radius_m, well_depth_m=lw.well_depth_m, fill_height_m=fill_h, liquid=liq, backend=bk, device=device
    )
    eta_diffs = [abs(b_sl[i].peak_meniscus_rise_m - s_sl[i].peak_meniscus_rise_m) for i in range(12)]
    spill_match = [b_sl[i].spilled == s_sl[i].spilled for i in range(12)]

    return {
        "fk_se3_max_abs_err_m": float(np.max(np.abs(b_fk - s_fk))),
        "clearance_se3_max_abs_err_m": float(np.max(np.abs(b_cl - s_cl))),
        "collision_classification_agreement_pct": round(100.0 * float(np.mean(b_co == s_co)), 2),
        "swept_edge_classification_agreement_pct": round(100.0 * float(np.mean(b_ed == s_ed)), 2),
        "slosh_meniscus_max_abs_err_m": float(max(eta_diffs)),
        "slosh_spill_classification_agreement_pct": round(100.0 * float(np.mean(spill_match)), 2),
    }


def _evaluate_calibration_and_runout_safety() -> Dict[str, Any]:
    src_4 = np.array(
        [
            [0.2000, 0.0500, 0.0000],
            [0.3035, 0.0500, 0.0000],
            [0.2000, -0.0175, 0.0000],
            [0.3035, -0.0175, 0.0000],
        ],
        dtype=np.float64,
    )
    R_true = exp_so3([0.0, 0.0, math.radians(0.75)])
    t_true = np.array([0.0014, -0.0011, 0.0003], dtype=np.float64)
    dst_clean = (src_4 @ R_true.T) + t_true[None, :]

    rng = np.random.default_rng(42)
    dst_35um = dst_clean + rng.normal(0.0, 0.000035, size=dst_clean.shape)
    g_ok = calibrate_deck_fiducials(src_4, dst_35um, clearance_mm=WELL_RADIUS_384_MM, r_tip_mm=0.55)

    dst_skew = dst_clean.copy()
    dst_skew[3, :2] += np.array([0.00085, -0.00078])
    reg_sk, _ = compute_loo_conformal_residual(src_4, dst_skew)
    g_skew = calibrate_deck_fiducials(src_4, dst_skew, clearance_mm=WELL_RADIUS_384_MM, r_tip_mm=0.55)

    # 3D & 2D mirrored reflection checks
    src_6 = np.vstack([src_4, [[0.25, 0.02, 0.018], [0.22, -0.01, 0.025]]])
    dst_m3d = src_6 @ np.diag([1.0, -1.0, 1.0])
    reg_m3d = kabsch_umeyama_se3(src_6, dst_m3d)
    g_m3d = calibrate_deck_fiducials(src_6, dst_m3d, clearance_mm=WELL_RADIUS_96_MM)

    dst_m2d = src_4.copy()
    dst_m2d[:, 1] *= -1.0
    reg_m2d = kabsch_umeyama_se3(src_4, dst_m2d)
    g_m2d = calibrate_deck_fiducials(src_4, dst_m2d, clearance_mm=WELL_RADIUS_96_MM)

    # Two-angle optical bent-tip runout compensation (0.80 mm radial runout on 384-well plate)
    comp = BentTipOpticalRunoutCompensator.from_wrist_rotations(
        [0.0, 0.5 * math.pi],
        [[1.0 + 0.64, -0.5 - 0.48], [1.0 + 0.48, -0.5 + 0.64]],
        tip_length_mm=58.0,
        sensor_sigma_mm=0.015,
    )
    src_3 = np.array([[0.20, 0.05, 0.0], [0.30, 0.05, 0.0], [0.20, -0.02, 0.0]], dtype=np.float64)
    dst_3 = src_3.copy()
    dst_3[2, 0] += 0.00046
    g_uncomp = calibrate_deck_fiducials(
        src_3, dst_3, clearance_mm=WELL_RADIUS_384_MM, r_tip_mm=0.55, tip_compensator=comp, apply_tip_compensation=False, plunge_depth_mm=8.0
    )
    g_comp = calibrate_deck_fiducials(
        src_3, dst_3, clearance_mm=WELL_RADIUS_384_MM, r_tip_mm=0.55, tip_compensator=comp, apply_tip_compensation=True, plunge_depth_mm=8.0
    )

    return {
        "kabsch_umeyama_reflection_safety": {
            "det_rotation_nominal": round(g_ok.decision.registration.det_rotation, 12),  # type: ignore[union-attr]
            "det_rotation_mirrored_3d": round(reg_m3d.det_rotation, 12),
            "det_rotation_mirrored_coplanar_2d": round(reg_m2d.det_rotation, 12),
            "mirrored_3d_status": g_m3d.status,
            "mirrored_2d_status": g_m2d.status,
        },
        "plate_384_well_conformal_gate": {
            "well_radius_mm": WELL_RADIUS_384_MM,
            "r_tip_mm": 0.55,
            "nominal_35um_status": g_ok.status,
            "nominal_35um_q_conformal_mm": round(g_ok.decision.q_conformal_mm, 4),
            "nominal_35um_margin_mm": round(g_ok.decision.raw_conformal_margin_mm, 4),
            "miscalibrated_corner_in_sample_rms_mm": round(reg_sk.rms_error_mm, 4),
            "miscalibrated_corner_loo_q_conformal_mm": round(g_skew.decision.q_conformal_mm, 4),
            "miscalibrated_corner_margin_mm": round(g_skew.decision.raw_conformal_margin_mm, 4),
            "miscalibrated_corner_status": g_skew.status,
        },
        "bent_tip_optical_runout_guard": {
            "true_radial_runout_mm": 0.80,
            "reconstructed_radial_runout_mm": round(comp.estimate.radial_runout_mm, 6),
            "uncompensated_status": g_uncomp.status,
            "uncompensated_effective_margin_mm": round(g_uncomp.decision.effective_margin_mm, 4),
            "compensated_status": g_comp.status,
            "compensated_effective_margin_mm": round(g_comp.decision.effective_margin_mm, 4),
        },
    }


def _pack_batch_res(res, before_tps: float, before_us_wp: float) -> Dict[str, Any]:
    return {
        "status": res.status,
        "all_safe": res.all_safe,
        "backend": res.backend,
        "device": res.device,
        "n_wells": res.n_wells,
        "total_waypoints": res.total_waypoints,
        "elapsed_s": round(res.elapsed_s, 4),
        "trajectories_per_sec": round(res.trajectories_per_sec, 2),
        "us_per_waypoint": round(res.us_per_waypoint, 3),
        "speedup_trajectories_per_sec_x": round(res.trajectories_per_sec / max(before_tps, 1e-9), 2),
        "speedup_us_per_waypoint_x": round(before_us_wp / max(res.us_per_waypoint, 1e-9), 2),
        "min_clearance_mm": round(float(np.min(res.min_clearances_m)) * 1000.0, 3),
        "max_eta_over_headspace": round(float(np.max(res.eta_over_headspace)), 4),
        "spills": int(np.sum(res.spilled_mask)),
    }


def run_squeeze_benchmark(device: str | None = None) -> Dict[str, Any]:
    eff_dev = device
    if eff_dev is None and HAS_TORCH:
        import torch

        eff_dev = "cuda" if torch.cuda.is_available() else "cpu"

    # Warmup JIT / caches once
    if HAS_TORCH:
        _ = plan_batch_to_wells(["A1", "A2"], labware_id="96_well", backend="torch", device=eff_dev)
    _ = plan_batch_to_wells(["A1", "A2"], labware_id="96_well", backend="numpy")

    # Measure optimized scalar per-well reference on 24 wells for post-vectorization scalar comparison
    scalar_opt_24 = plan_scalar_to_wells_reference(
        LABWARE_SLOSH_SPECS["96_well"] and [f"A{c}" for c in range(1, 13)] + [f"H{c}" for c in range(1, 13)],
        labware_id="96_well",
        arm=DEFAULT_UR5E,
    )

    b96_before_tps = ORIGIN_MAIN_BEFORE_BASELINE["whole_plate_ur5e_96_well_before"]["trajectories_per_sec"]
    b96_before_us = ORIGIN_MAIN_BEFORE_BASELINE["whole_plate_ur5e_96_well_before"]["us_per_waypoint"]
    b384_before_tps = ORIGIN_MAIN_BEFORE_BASELINE["whole_plate_ur5e_384_well_before_extrapolated_from_24"]["trajectories_per_sec"]
    b384_before_us = ORIGIN_MAIN_BEFORE_BASELINE["whole_plate_ur5e_384_well_before_extrapolated_from_24"]["us_per_waypoint"]

    np_96_topp = plan_batch_to_wells(labware_id="96_well", arm=DEFAULT_UR5E, profile="toppra", shaper_kind="ZVD", backend="numpy")
    np_384_topp = plan_batch_to_wells(labware_id="384_well", arm=DEFAULT_UR5E, profile="toppra", shaper_kind="ZVD", backend="numpy")

    results_after: Dict[str, Any] = {
        "vectorized_scalar_per_well_ur5e_24": {
            "n_wells": scalar_opt_24["n_wells"],
            "n_safe": scalar_opt_24["n_safe"],
            "elapsed_s": round(scalar_opt_24["elapsed_s"], 4),
            "trajectories_per_sec": round(scalar_opt_24["trajectories_per_sec"], 2),
            "us_per_waypoint": round(scalar_opt_24["us_per_waypoint"], 3),
        },
        "batched_numpy_ur5e_96_toppra_zvd": _pack_batch_res(np_96_topp, b96_before_tps, b96_before_us),
        "batched_numpy_ur5e_384_toppra_zvd": _pack_batch_res(np_384_topp, b384_before_tps, b384_before_us),
    }

    if HAS_TORCH:
        import torch

        pt_96_topp = plan_batch_to_wells(
            labware_id="96_well", arm=DEFAULT_UR5E, profile="toppra", shaper_kind="ZVD", backend="torch", device=eff_dev
        )
        pt_96_mj = plan_batch_to_wells(
            labware_id="96_well", arm=DEFAULT_UR5E, profile="min_jerk", shaper_kind="ZVD", backend="torch", device=eff_dev
        )
        pt_384_topp = plan_batch_to_wells(
            labware_id="384_well", arm=DEFAULT_UR5E, profile="toppra", shaper_kind="ZVD", backend="torch", device=eff_dev
        )
        pt_384_mj = plan_batch_to_wells(
            labware_id="384_well", arm=DEFAULT_UR5E, profile="min_jerk", shaper_kind="EI", backend="torch", device=eff_dev
        )
        pt_384_flex = plan_batch_to_wells(
            labware_id="384_well", arm=DEFAULT_OPENTRONS_FLEX, profile="toppra", shaper_kind="ZVD", backend="torch", device=eff_dev
        )
        bench_panda = make_panda_arm(base_offset_xyz=(-0.16, 0.0, 0.0))
        pt_96_panda = plan_batch_to_wells(
            labware_id="96_well", arm=bench_panda, profile="toppra", shaper_kind="ZVD", backend="torch", device=eff_dev
        )

        tag = "cuda" if (eff_dev is not None and str(eff_dev).startswith("cuda") and torch.cuda.is_available()) else "cpu"
        results_after[f"batched_torch_{tag}_ur5e_96_toppra_zvd"] = _pack_batch_res(pt_96_topp, b96_before_tps, b96_before_us)
        results_after[f"batched_torch_{tag}_ur5e_96_min_jerk_zvd"] = _pack_batch_res(pt_96_mj, b96_before_tps, b96_before_us)
        results_after[f"batched_torch_{tag}_ur5e_384_toppra_zvd"] = _pack_batch_res(pt_384_topp, b384_before_tps, b384_before_us)
        results_after[f"batched_torch_{tag}_ur5e_384_min_jerk_ei"] = _pack_batch_res(pt_384_mj, b384_before_tps, b384_before_us)
        results_after[f"batched_torch_{tag}_panda_96_toppra_zvd"] = _pack_batch_res(pt_96_panda, b96_before_tps, b96_before_us)
        results_after[f"batched_torch_{tag}_opentrons_flex_384_toppra_zvd"] = _pack_batch_res(pt_384_flex, b384_before_tps, b384_before_us)

    hw_info: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "has_torch": HAS_TORCH,
    }
    if HAS_TORCH:
        import torch

        hw_info["torch"] = torch.__version__
        hw_info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            hw_info["cuda_device_name"] = torch.cuda.get_device_name(0)

    return {
        "schema": "lab-hands/r07-squeeze-report/v1",
        "round": "R07",
        "repo": "lab-hands",
        "hardware_environment": hw_info,
        "before_origin_main_baseline": ORIGIN_MAIN_BEFORE_BASELINE,
        "after_r07_whole_plate_and_batch_planner": results_after,
        "after_r07_kernel_microbenchmarks": _measure_kernel_microbenchmarks(eff_dev),
        "scalar_vs_batched_parity": _verify_parity_metrics(eff_dev),
        "fiducial_se3_calibration_and_tip_runout_safety": _evaluate_calibration_and_runout_safety(),
    }


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default=None, help="Optional torch device override (cpu or cuda)")
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "r07_squeeze_report.json",
        help="Output JSON report path",
    )
    args = ap.parse_args(argv)

    report = run_squeeze_benchmark(device=args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
