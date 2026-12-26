"""Tilt compensation vs ZV/ZVD input shaping on an expanded continuous fill-mismatch sweep.

Writes `benchmarks/results/tilt_slosh_sweep.json` with:
1. `sweep`: `24` physical conditions x `2` mismatch sides x `--seeds-per-side` continuous draws
   comparing `toppra_unshaped`, `toppra_ZVD`, `tilt_only`, `tilt_ZV` under the nominal surrogate and
   a perturbed surrogate (rotary stiffening doubled, `cos_tilt` clamp removed), with Wilson 95%
   intervals, center vs corner peak `eta / h_free`, ringdown, cycle overhead (including the uniform
   retiming that brings tilted joint paths within the stage-indexing joint limits), full-scene
   minimum clearance and the proposal's success / kill evaluation.
2. `tilt_law_ablation`: nominal-model (`0%` mismatch) spill counts for `tilt_only` and `tilt_ZV`
   across tilt-law smoothing / angular-acceleration settings on the 24 conditions.

Usage:
    python benchmarks/run_tilt_slosh_benchmark.py                  # 480-trial sweep
    python benchmarks/run_tilt_slosh_benchmark.py --seeds-per-side 1 --no-ik   # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab_hands.kinematics_se3 import DEFAULT_UR5E  # noqa: E402
from lab_hands.slosh_dynamics import (  # noqa: E402
    LABWARE_SLOSH_SPECS,
    LIQUID_CATALOG,
    compute_bessel_slosh_omega,
    compute_viscous_slosh_damping,
    design_input_shaper,
    shape_toppra_trajectory,
    simulate_nonlinear_bessel_slosh,
)
from lab_hands.tilt_compensation import (  # noqa: E402
    TiltLawConfig,
    build_stage_indexing_toppra,
    plan_tilt_compensation,
    plate_pose_trajectory_from_joints,
    run_tilt_vs_shaping_sweep,
    well_accelerations_from_pose_trajectory,
)


def _nominal_spills(pose_by_lw: Dict[str, Any], dt: float) -> Dict[str, Any]:
    spills = 0
    worst = 0.0
    for lw_id, pose_fn in pose_by_lw.items():
        lw = LABWARE_SLOSH_SPECS[lw_id]
        for liq_id in ("water", "pbs_surfactant", "glycerol_50pct"):
            liq = LIQUID_CATALOG[liq_id]
            for ff in (0.25, 0.50, 0.75, 0.85):
                h = ff * lw.well_depth_m
                pose = pose_fn(lw_id, liq_id, h)
                acc = well_accelerations_from_pose_trajectory(pose, lw.corner_offsets_xyz)
                ev = simulate_nonlinear_bessel_slosh(
                    acc,
                    dt,
                    well_radius_m=lw.well_radius_m,
                    well_depth_m=lw.well_depth_m,
                    fill_height_m=h,
                    liquid=liq,
                )
                spills += int(ev.spilled)
                worst = max(worst, ev.eta_over_headspace)
    return {"spills": spills, "n_conditions": 24, "max_eta_over_h_free": round(worst, 4)}


def _tilt_law_ablation(base, arm) -> List[Dict[str, Any]]:
    dt = float(base.t[1] - base.t[0])
    base_pose = plate_pose_trajectory_from_joints(arm, base.t, base.q)

    def _zv_pose(lw_id: str, liq_id: str, h: float):
        lw = LABWARE_SLOSH_SPECS[lw_id]
        liq = LIQUID_CATALOG[liq_id]
        w = compute_bessel_slosh_omega(lw.well_radius_m, h)
        z, _, _ = compute_viscous_slosh_damping(
            liq.kinematic_viscosity_m2_s, lw.well_radius_m, h, omega_11=w, surface_film_factor=liq.surface_film_factor
        )
        sh = shape_toppra_trajectory(base, design_input_shaper("ZV", w, z))
        return plate_pose_trajectory_from_joints(arm, sh.t, sh.q)

    rows: List[Dict[str, Any]] = []
    lws = ("96_well", "384_well")
    rows.append(
        {
            "controller": "toppra_unshaped",
            **_nominal_spills({lw: (lambda _l, _q, _h: base_pose) for lw in lws}, dt),
        }
    )
    rows.append({"controller": "toppra_ZV", **_nominal_spills({lw: _zv_pose for lw in lws}, dt)})
    for sigma in (0.012, 0.025, 0.040):
        for acc in (None, 2700.0, 1000.0):
            cfg = TiltLawConfig(smoothing_sigma_s=sigma, max_tilt_accel_deg_s2=acc)
            plan_only = plan_tilt_compensation(base_pose, cfg)
            r_only = _nominal_spills({lw: (lambda _l, _q, _h, _p=plan_only: _p.pose) for lw in lws}, dt)
            r_zv = _nominal_spills(
                {lw: (lambda l_, q_, h_, _c=cfg: plan_tilt_compensation(_zv_pose(l_, q_, h_), _c).pose) for lw in lws},
                dt,
            )
            for name, res, plan_dur in (
                ("tilt_only", r_only, plan_only.pose.duration_s),
                ("tilt_ZV", r_zv, None),
            ):
                rows.append(
                    {
                        "controller": name,
                        "smoothing_sigma_s": sigma,
                        "max_tilt_accel_deg_s2": acc,
                        **res,
                        **(
                            {"duration_s": round(plan_dur, 4), "rate_gain": round(plan_only.rate_gain, 4)}
                            if plan_dur is not None
                            else {}
                        ),
                    }
                )
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds-per-side", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--no-ik", action="store_true", help="skip the per-trial wrist IK + clearance re-check")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "tilt_slosh_sweep.json",
    )
    args = ap.parse_args(argv)

    arm = DEFAULT_UR5E
    t0 = time.perf_counter()
    base = build_stage_indexing_toppra(arm)
    sweep = run_tilt_vs_shaping_sweep(
        arm=arm,
        seeds_per_side=args.seeds_per_side,
        seed=args.seed,
        check_ik=not args.no_ik,
        base_toppra=base,
    )
    t_sweep = time.perf_counter() - t0
    out: Dict[str, Any] = {
        "schema": "lab-hands/tilt-slosh-sweep/v1",
        "command": "python benchmarks/run_tilt_slosh_benchmark.py"
        + (f" --seeds-per-side {args.seeds_per_side}" if args.seeds_per_side != 10 else "")
        + (" --no-ik" if args.no_ik else ""),
        "sweep": sweep,
        "sweep_wall_time_s": round(t_sweep, 1),
    }
    if not args.no_ablation:
        out["tilt_law_ablation_nominal_model"] = _tilt_law_ablation(base, arm)
        out["tilt_law_ablation_note"] = (
            "orientation-law timing only: no wrist IK, joint-limit retiming or clearance check"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
    nom = sweep["summary_by_surrogate"]
    for s_name, summ in nom.items():
        print(f"[{s_name}]")
        for c, v in summ.items():
            print(
                f"  {c:16s} spills {v['spills']:3d}/{v['n_trials']} ({v['spill_rate_pct']:.2f}%, "
                f"95% CI {v['spill_rate_wilson95_pct']}) overhead {v['mean_cycle_overhead_pct']:+.2f}% "
                f"corner max {v['max_corner_eta_over_h_free']:.3f} min clearance {v['min_clearance_mm']} mm"
            )
    print("criteria:", json.dumps(sweep["criteria"], default=_json_default))
    print(f"Wrote {args.out}")
    return 0


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Unserializable {type(o)}")


if __name__ == "__main__":
    raise SystemExit(main())
