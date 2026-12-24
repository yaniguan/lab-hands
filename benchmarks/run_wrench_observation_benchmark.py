"""Oracle contact labels vs wrench-only observation for the active spiral tactile insertion.

Writes `benchmarks/results/tactile_wrench_observation.json` with:
1. The fixed-seed grid from `benchmark_wrench_observation`: oracle, wrench (one-sample capture
   latch) and sequential (CUSUM / SPRT capture gate) observation at force noise 0.0015, 0.01, 0.05,
   0.2 and 0.5 N, a 0.05 N/s bias-drift cell at 0.05 N, a 10-sample averaged cell at 0.05 N, and an
   out-of-range 4.0-6.0 mm offset band at 0.05 N.
2. `threshold_sweep`: wrench-mode cells at 0.05 N across classifier `k_sigma` settings, to check
   whether any threshold setting rescues wrench mode.
3. `criteria`: the success / kill evaluation of the wrench rows at 0.05 N.
4. `sequential_criteria`: sequential vs wrench at 0.01 N and at 0.05 N with 10-sample averaging.

Usage:
    python benchmarks/run_wrench_observation_benchmark.py              # 500 trials per cell
    python benchmarks/run_wrench_observation_benchmark.py --trials 20  # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab_hands.tactile_observation import (  # noqa: E402
    benchmark_wrench_observation,
    calibrate_contact_classifier,
    evaluate_sequential_criteria,
    evaluate_wrench_criteria,
)

K_SIGMA_SWEEP = (1.0, 2.0, 3.0, 4.0, 6.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--calibration-rollouts", type=int, default=200)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "benchmarks" / "results" / "tactile_wrench_observation.json")
    args = ap.parse_args(argv)

    t0 = time.time()
    clf = calibrate_contact_classifier(n_rollouts=args.calibration_rollouts)
    result = benchmark_wrench_observation(n_trials=args.trials, classifier=clf, noise_levels_n=(0.0015, 0.01, 0.05, 0.2, 0.5))
    sweep = []
    for k in K_SIGMA_SWEEP:
        r = benchmark_wrench_observation(
            n_trials=args.trials,
            classifier=replace(clf, k_sigma=k),
            noise_levels_n=(0.05,),
            drift_variant=None,
            averaged_variant=None,
            out_of_range_mm=None,
            modes=("wrench",),
        )
        cell = next(c for c in r["cells"] if c["mode"] == "wrench")
        sweep.append({"k_sigma": k, **cell})
    result["threshold_sweep"] = sweep
    result["criteria"] = evaluate_wrench_criteria(result)
    result["criteria"]["any_threshold_meets_kill_floor"] = any(
        c["success_rate_pct"] >= 70.0 and c["false_capture_rate_pct"] <= 10.0 for c in sweep
    )
    result["sequential_criteria"] = evaluate_sequential_criteria(result)
    result["command"] = "python benchmarks/run_wrench_observation_benchmark.py" + (
        "" if args.trials == 500 else f" --trials {args.trials}"
    )
    result["elapsed_s"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for c in result["cells"] + result["out_of_range"]:
        print(f"{c['sensor']:>28} {c['mode']:>6} success {c['success_rate_pct']:6.2f}% false_capture {c['false_capture_rate_pct']:6.2f}% peak {c['mean_peak_force_n']:.3f} N")
    for c in sweep:
        print(f"k_sigma={c['k_sigma']}: success {c['success_rate_pct']}% false_capture {c['false_capture_rate_pct']}%")
    print("criteria:", json.dumps(result["criteria"]))
    print("sequential_criteria:", json.dumps(result["sequential_criteria"]))
    print(f"wrote {args.out} in {result['elapsed_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
