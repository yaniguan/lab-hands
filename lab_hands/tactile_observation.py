"""Wrench-only contact observation for the active spiral tactile insertion controller.

`run_active_tactile_insertion` historically branched on the simulator's ground-truth
`ContactWrench3D.contact_state` label. Real hardware only measures a noisy 6-axis wrench, so this
module provides the observation layer used by `observation_mode="wrench"`:

1. **`WrenchSensor`**: per-trial stateful F/T sensor model applied to the noise-free physics wrench,
   with white force/moment noise, a linear bias drift in a random direction (tared to zero at the
   start of the trial), and an optional latency of whole control steps.
2. **`AnalyticContactClassifier`**: an analytic contact-state estimate from the measured wrench and
   proprioception only, over `(F_z, |F_xy| / F_z, angle of F_xy relative to the commanded lateral
   motion, commanded depth below the nominal rim)`, returning one of
   `free | flat_rim | chamfer | bore | jammed`.
3. **`calibrate_contact_classifier`**: sets the classifier thresholds at the midpoint of the widest
   noise-free class gap (max-margin), using features logged from noise-free oracle rollouts.
4. **`SequentialCaptureTest`**: sequential capture gate used by `observation_mode="sequential"`.
   Instead of latching capture on the first sample labelled `chamfer`/`bore`, it accumulates the
   log-likelihood ratio of "tip over the opening" vs "tip on the flat rim" from `F_z` and the
   commanded depth below the rim (one-sided CUSUM, SPRT boundary `ln((1 - beta) / alpha)`), and
   un-latches when a second CUSUM over `F_z`, `|F_xy|` and depth detects the rim again before the
   tip passes the chamfer throat.
5. **`benchmark_wrench_observation`**: fixed-seed grid comparing `oracle`, `wrench` and
   `sequential` observation across force-noise levels, a bias-drift variant, and an out-of-range
   offset band, with Wilson 95% intervals on success and false-capture rate.

False capture is counted when the controller first declares the hole captured while the true tip
axis is radially outside the chamfer capture radius (i.e. it is still over the flat rim).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .stats import wilson_interval_pct

EstimatedContactState = Literal["free", "flat_rim", "chamfer", "bore", "jammed"]
ObservationMode = Literal["oracle", "wrench", "sequential"]


@dataclass(frozen=True)
class WrenchSensorSpec:
    """Noise, drift and latency figures of a wrist 6-axis force/torque sensor."""

    force_noise_n: float = 0.05  # white noise std per force axis (N)
    moment_noise_nm: Optional[float] = None  # per moment axis (N m); default force_noise_n * 0.045 m lever
    bias_drift_n_per_s: float = 0.0  # linear force-bias drift rate (N/s) in a random direction
    latency_steps: int = 0  # whole control steps of measurement delay
    control_dt_s: float = 0.01  # control period used to convert drift rate into per-step bias
    samples_per_step: int = 1  # raw samples averaged per control step (e.g. 10 for 1 kHz under 100 Hz)

    @property
    def effective_force_noise_n(self) -> float:
        """Per-step force noise std after averaging `samples_per_step` white-noise samples."""
        return self.force_noise_n / math.sqrt(self.samples_per_step)

    def __post_init__(self) -> None:
        if self.samples_per_step < 1:
            raise ValueError("samples_per_step must be >= 1")
        if self.force_noise_n < 0.0 or self.bias_drift_n_per_s < 0.0:
            raise ValueError("force_noise_n and bias_drift_n_per_s must be >= 0")
        if self.latency_steps < 0:
            raise ValueError("latency_steps must be >= 0")
        if self.control_dt_s <= 0.0:
            raise ValueError("control_dt_s must be > 0")


class WrenchSensor:
    """Stateful per-trial sensor: `observe(cw_true)` returns a `ContactWrench3D` with measured forces.

    The returned object keeps the true `contact_state` / `jammed` / `wedged` fields so callers can
    log diagnostics, but the wrench-mode controller only reads its force and moment arrays.
    """

    def __init__(self, spec: WrenchSensorSpec, rng: np.random.Generator) -> None:
        self.spec = spec
        self.rng = rng
        self.step = 0
        d = rng.normal(size=3)
        self._drift_dir = d / max(float(np.linalg.norm(d)), 1e-12)
        self._history: List[Tuple[np.ndarray, np.ndarray]] = []
        m_noise = spec.moment_noise_nm
        avg = math.sqrt(spec.samples_per_step)
        self._f_noise = float(spec.force_noise_n) / avg
        self._m_noise = float(spec.force_noise_n * 0.045 if m_noise is None else m_noise) / avg

    def _bias(self) -> np.ndarray:
        t = self.step * self.spec.control_dt_s
        return self.spec.bias_drift_n_per_s * t * self._drift_dir

    def observe(self, cw_true: Any, *, advance: bool = True) -> Any:
        """Measure `cw_true`; `advance=True` marks a new control step (main step), else a look-ahead."""
        f_true = np.asarray(cw_true.force_xyz_n, dtype=np.float64)
        m_true = np.asarray(cw_true.moment_xyz_nm, dtype=np.float64)
        f_meas = f_true + self._bias()
        m_meas = m_true.copy()
        if self._f_noise > 0.0:
            f_meas = f_meas + self.rng.normal(0.0, self._f_noise, size=3)
        if self._m_noise > 0.0:
            m_meas = m_meas + self.rng.normal(0.0, self._m_noise, size=3)
        if advance:
            self.step += 1
            if self.spec.latency_steps > 0:
                self._history.append((f_meas, m_meas))
                lag = self.spec.latency_steps
                f_meas, m_meas = self._history[max(0, len(self._history) - 1 - lag)]
                if len(self._history) > lag + 1:
                    self._history.pop(0)
        return replace(cw_true, force_xyz_n=f_meas, moment_xyz_nm=m_meas)


@dataclass(frozen=True)
class AnalyticContactClassifier:
    """Analytic contact-state estimate from a measured wrench plus commanded depth.

    Thresholds are noise-aware: with `noise_sigma_n > 0` the contact threshold becomes
    `max(contact_fz_n, k_sigma * sigma)` and a `chamfer` call also needs `|F_xy| >= k_sigma * sigma`,
    so a calibration done on noise-free rollouts is not undercut by sensor noise.

    Rules (in order):
      1. `F_z >= jam_fz_n` while commanded below the chamfer throat -> `jammed`.
      2. `F_z < contact_fz_n`: `bore` if commanded deeper than `drop_depth_m` below the rim with no
         axial reaction (the tip has dropped into the opening), else `free`.
      3. In contact below the throat -> `bore`.
      4. In contact near the rim: `chamfer` when `|F_xy| / F_z >= shear_ratio` and the shear is not
         a friction drag (anti-parallel to the commanded lateral motion within
         `drag_cone_deg` and below `max_friction_ratio`), else `flat_rim`.
    """

    contact_fz_n: float = 0.06
    shear_ratio: float = 0.19
    jam_fz_n: float = 1.2
    drop_depth_m: float = 0.00003
    drag_cone_deg: float = 30.0
    max_friction_ratio: float = 0.45
    throat_margin_m: float = 0.0001
    noise_sigma_n: float = 0.0
    k_sigma: float = 3.0
    calibration: Dict[str, Any] = field(default_factory=dict, compare=False)

    def for_sensor(self, spec: WrenchSensorSpec) -> "AnalyticContactClassifier":
        """Copy with `noise_sigma_n` set to the sensor's per-step effective force noise."""
        return replace(self, noise_sigma_n=float(spec.effective_force_noise_n))

    @property
    def effective_contact_fz_n(self) -> float:
        return max(self.contact_fz_n, self.k_sigma * self.noise_sigma_n)

    def classify(
        self,
        force_xyz_n: Sequence[float] | np.ndarray,
        *,
        z_cmd_m: float,
        z_rim_m: float,
        bevel_depth_m: float,
        motion_dir_xy: Optional[np.ndarray] = None,
    ) -> EstimatedContactState:
        f = np.asarray(force_xyz_n, dtype=np.float64)
        fz = float(f[2])
        f_xy = f[:2]
        shear = float(np.linalg.norm(f_xy))
        below_rim = z_rim_m - float(z_cmd_m)
        below_throat = below_rim > (bevel_depth_m + self.throat_margin_m)

        if fz >= self.jam_fz_n and below_throat:
            return "jammed"
        if fz < self.effective_contact_fz_n:
            return "bore" if below_rim > self.drop_depth_m else "free"
        if below_throat:
            return "bore"
        ratio = shear / max(fz, 1e-9)
        if ratio < self.shear_ratio or shear < self.k_sigma * self.noise_sigma_n:
            return "flat_rim"
        if motion_dir_xy is not None and ratio <= self.max_friction_ratio:
            md = np.asarray(motion_dir_xy, dtype=np.float64)
            nm = float(np.linalg.norm(md))
            if nm > 1e-12 and shear > 1e-12:
                cos_drag = float(np.dot(-md / nm, f_xy / shear))
                if cos_drag >= math.cos(math.radians(self.drag_cone_deg)):
                    return "flat_rim"
        return "chamfer"


@dataclass(frozen=True)
class SequentialCaptureTest:
    """Sequential (CUSUM / SPRT) capture gate on the measured wrench and commanded depth.

    With `d = z_rim - z_cmd > 0` (commanded below the rim) and per-step force noise `sigma`:

    - Rim hypothesis: the rim pushes back with `F_z ~ N(k_rim * d, sigma^2)` and carries no shear.
    - Opening hypothesis: the tip has dropped past the rim plane, `F_z ~ N(0, sigma^2)`.
    - Chamfer-edge hypothesis (used for un-latching): `F_z ~ N(gamma * k_rim * d, sigma^2)` with
      `|F_xy| ~ N(rho * gamma * k_rim * d, sigma^2)`, where `gamma` bounds the chamfer `F_z` relative
      to the rim reaction at equal depth and `rho` is the minimum chamfer shear ratio.

    Capture latches when `S_open = max(0, S_open + llr_open)` crosses `boundary`; while
    `0 < S_open < boundary` the controller holds position and re-samples (at most
    `max_dwell_steps` in a row). After capture `S_rim = max(0, S_rim + llr_rim)` runs on every
    sample above the throat, and crossing `boundary` un-latches capture.
    """

    rim_stiffness_n_m: float = 2400.0
    chamfer_fz_fraction: float = 0.65
    chamfer_shear_ratio: float = 0.38
    noise_sigma_n: float = 0.0
    min_sigma_n: float = 0.001
    alpha: float = 1e-3
    beta: float = 1e-2
    max_dwell_steps: int = 4

    def __post_init__(self) -> None:
        if self.rim_stiffness_n_m <= 0.0:
            raise ValueError("rim_stiffness_n_m must be > 0")
        if not (0.0 < self.chamfer_fz_fraction < 1.0):
            raise ValueError("chamfer_fz_fraction must be in (0, 1)")
        if not (0.0 < self.alpha < 1.0 and 0.0 < self.beta < 1.0):
            raise ValueError("alpha and beta must be in (0, 1)")
        if self.min_sigma_n <= 0.0:
            raise ValueError("min_sigma_n must be > 0")
        if self.max_dwell_steps < 0:
            raise ValueError("max_dwell_steps must be >= 0")

    @classmethod
    def from_calibration(cls, calibration: Dict[str, Any], **overrides: Any) -> "SequentialCaptureTest":
        """Build from `calibrate_contact_classifier(...).calibration` (rim stiffness, chamfer ratios)."""
        kw: Dict[str, Any] = {}
        if calibration.get("rim_stiffness_n_m"):
            kw["rim_stiffness_n_m"] = float(calibration["rim_stiffness_n_m"])
        if calibration.get("max_chamfer_fz_fraction") is not None:
            # Margin above the largest noise-free chamfer reaction, kept below the rim reaction
            kw["chamfer_fz_fraction"] = float(min(0.9, calibration["max_chamfer_fz_fraction"] + 0.1))
        if calibration.get("min_chamfer_shear_ratio") is not None:
            kw["chamfer_shear_ratio"] = float(calibration["min_chamfer_shear_ratio"])
        kw.update(overrides)
        return cls(**kw)

    def for_sensor(self, spec: WrenchSensorSpec) -> "SequentialCaptureTest":
        """Copy with `noise_sigma_n` set to the sensor's per-step effective force noise."""
        return replace(self, noise_sigma_n=float(spec.effective_force_noise_n))

    @property
    def sigma_n(self) -> float:
        return max(self.noise_sigma_n, self.min_sigma_n)

    @property
    def boundary(self) -> float:
        return math.log((1.0 - self.beta) / self.alpha)

    def llr_open(self, force_xyz_n: Sequence[float] | np.ndarray, below_rim_m: float) -> float:
        """Log-likelihood ratio `ln p(F | opening) - ln p(F | rim)` for one sample (0 when `d <= 0`)."""
        f_rim = self.rim_stiffness_n_m * max(0.0, float(below_rim_m))
        if f_rim <= 0.0:
            return 0.0
        fz = float(np.asarray(force_xyz_n, dtype=np.float64)[2])
        return f_rim * (0.5 * f_rim - fz) / (self.sigma_n**2)

    def llr_rim(self, force_xyz_n: Sequence[float] | np.ndarray, below_rim_m: float) -> float:
        """Log-likelihood ratio `ln p(F | rim) - ln p(F | chamfer edge)` for one sample (0 when `d <= 0`)."""
        f_rim = self.rim_stiffness_n_m * max(0.0, float(below_rim_m))
        if f_rim <= 0.0:
            return 0.0
        f = np.asarray(force_xyz_n, dtype=np.float64)
        fz = float(f[2])
        shear = float(np.linalg.norm(f[:2]))
        g = self.chamfer_fz_fraction
        var = self.sigma_n**2
        llr_z = (1.0 - g) * f_rim * (fz - 0.5 * (1.0 + g) * f_rim) / var
        m_shear = self.chamfer_shear_ratio * g * f_rim
        llr_xy = m_shear * (0.5 * m_shear - shear) / var
        return llr_z + llr_xy


class SequentialCaptureState:
    """Per-trial CUSUM statistics of a `SequentialCaptureTest`."""

    def __init__(self, test: SequentialCaptureTest) -> None:
        self.test = test
        self.s_open = 0.0
        self.s_rim = 0.0
        self.dwell_steps = 0
        self.unlatch_count = 0

    def update_open(self, force_xyz_n: Sequence[float] | np.ndarray, below_rim_m: float) -> bool:
        """Accumulate opening-vs-rim evidence; True when capture should latch."""
        self.s_open = max(0.0, self.s_open + self.test.llr_open(force_xyz_n, below_rim_m))
        if self.s_open <= 0.0:
            self.dwell_steps = 0
        return self.s_open >= self.test.boundary

    def update_rim(self, force_xyz_n: Sequence[float] | np.ndarray, below_rim_m: float) -> bool:
        """Accumulate rim-vs-chamfer evidence after capture; True when capture should un-latch."""
        self.s_rim = max(0.0, self.s_rim + self.test.llr_rim(force_xyz_n, below_rim_m))
        return self.s_rim >= self.test.boundary

    def should_dwell(self) -> bool:
        """Hold position and re-sample while the opening statistic is undecided."""
        if 0.0 < self.s_open < self.test.boundary and self.dwell_steps < self.test.max_dwell_steps:
            self.dwell_steps += 1
            return True
        return False

    def latch(self) -> None:
        self.s_open = 0.0
        self.s_rim = 0.0
        self.dwell_steps = 0

    def unlatch(self) -> None:
        self.unlatch_count += 1
        self.latch()


def coarse_true_state(contact_state: str, jammed: bool = False) -> EstimatedContactState:
    """Map a simulator `contact_state` label onto the classifier's coarse label set."""
    if jammed or contact_state in ("jammed", "wedged"):
        return "jammed"
    if contact_state.startswith("bore"):
        return "bore"
    if contact_state in ("flat_rim", "chamfer", "free"):
        return contact_state  # type: ignore[return-value]
    raise ValueError(f"Unknown contact_state {contact_state!r}")


# ---------------------------------------------------------------------------
# Calibration on noise-free oracle rollouts
# ---------------------------------------------------------------------------


def _max_margin_threshold(lo_vals: np.ndarray, hi_vals: np.ndarray, default: float) -> Tuple[float, float]:
    """Midpoint of the gap between `max(lo_vals)` and `min(hi_vals)` (or best balanced split)."""
    if lo_vals.size == 0 or hi_vals.size == 0:
        return float(default), 0.0
    lo_max = float(np.max(lo_vals))
    hi_min = float(np.min(hi_vals))
    if hi_min > lo_max:
        return 0.5 * (lo_max + hi_min), hi_min - lo_max
    # Overlapping classes: maximize balanced accuracy over candidate cut points
    cands = np.unique(np.concatenate([lo_vals, hi_vals]))
    best_t, best_acc = float(default), -1.0
    for t in cands:
        acc = 0.5 * (float(np.mean(lo_vals < t)) + float(np.mean(hi_vals >= t)))
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    return best_t, 0.0


def calibrate_contact_classifier(
    *,
    n_rollouts: int = 200,
    seed: int = 20261209,
    offset_range_mm: Tuple[float, float] = (0.0, 4.0),
    friction_range: Tuple[float, float] = (0.15, 0.45),
    tilt_range_deg: Tuple[float, float] = (0.0, 2.5),
    base: AnalyticContactClassifier = AnalyticContactClassifier(),
) -> AnalyticContactClassifier:
    """Fit `contact_fz_n` and `shear_ratio` (max-margin) on noise-free oracle rollouts.

    Every main-step and look-ahead wrench of `n_rollouts` noise-free oracle insertions is logged
    with its true label; `contact_fz_n` separates `free`/`bore_free` from in-contact rim/chamfer
    samples and `shear_ratio` separates `flat_rim` from `chamfer` samples.
    """
    from .tactile import ClearVesselBevel, run_active_tactile_insertion

    log: List[Tuple[np.ndarray, str, float]] = []
    vessel = ClearVesselBevel()
    center = np.asarray(vessel.center_xy, dtype=np.float64)
    rng_cfg = np.random.default_rng(seed)
    for i in range(int(n_rollouts)):
        r = rng_cfg.uniform(*offset_range_mm) / 1000.0
        phi = rng_cfg.uniform(0.0, 2.0 * math.pi)
        mu = rng_cfg.uniform(*friction_range)
        th = math.radians(rng_cfg.uniform(*tilt_range_deg))
        psi = rng_cfg.uniform(0.0, 2.0 * math.pi)
        vis = center + r * np.array([math.cos(phi), math.sin(phi)])
        run_active_tactile_insertion(
            vis,
            np.random.default_rng(seed + 1 + i),
            vessel=vessel,
            friction_coeff=mu,
            tilt_xy_rad=(th * math.cos(psi), th * math.sin(psi)),
            wrench_sensor_spec=WrenchSensorSpec(force_noise_n=0.0),
            observation_mode="oracle",
            observation_log=log,
        )

    def _vals(states: Tuple[str, ...], feat: str) -> np.ndarray:
        out = []
        for f, st, below_rim in log:
            if st not in states:
                continue
            if feat == "fz":
                out.append(float(f[2]))
            else:
                if float(f[2]) <= 1e-9:
                    continue
                out.append(float(np.linalg.norm(f[:2])) / float(f[2]))
        return np.asarray(out, dtype=np.float64)

    fz_free = _vals(("free", "bore_free"), "fz")
    fz_contact = _vals(("flat_rim", "chamfer"), "fz")
    fz_contact = fz_contact[fz_contact > 0.0]
    fz_thr, fz_gap = _max_margin_threshold(fz_free, fz_contact, base.contact_fz_n)
    ratio_rim = _vals(("flat_rim",), "ratio")
    ratio_ch = _vals(("chamfer",), "ratio")
    ratio_ch = ratio_ch[np.isfinite(ratio_ch)]
    r_thr, r_gap = _max_margin_threshold(ratio_rim, ratio_ch, base.shear_ratio)
    counts: Dict[str, int] = {}
    for _, st, _ in log:
        counts[st] = counts.get(st, 0) + 1
    # Rim reaction stiffness `F_z = k_rim * d` (least squares through the origin) and the chamfer
    # reaction relative to the rim at equal commanded depth, for `SequentialCaptureTest`
    rim_fd = np.asarray([(float(f[2]), d) for f, st, d in log if st == "flat_rim" and d > 0.0], dtype=np.float64)
    k_rim = (
        float(np.sum(rim_fd[:, 0] * rim_fd[:, 1]) / np.sum(rim_fd[:, 1] ** 2)) if rim_fd.size else None
    )
    ch_frac = (
        np.asarray([float(f[2]) / (k_rim * d) for f, st, d in log if st == "chamfer" and d > 0.0], dtype=np.float64)
        if k_rim
        else np.zeros(0)
    )
    calib = {
        "n_rollouts": int(n_rollouts),
        "n_samples": len(log),
        "label_counts": dict(sorted(counts.items())),
        "contact_fz_n": round(fz_thr, 5),
        "contact_fz_gap_n": round(fz_gap, 5),
        "shear_ratio": round(r_thr, 5),
        "shear_ratio_gap": round(r_gap, 5),
        "min_in_contact_fz_n": round(float(np.min(fz_contact)), 5) if fz_contact.size else None,
        "max_flat_rim_shear_ratio": round(float(np.max(ratio_rim)), 5) if ratio_rim.size else None,
        "min_chamfer_shear_ratio": round(float(np.min(ratio_ch)), 5) if ratio_ch.size else None,
        "rim_stiffness_n_m": round(k_rim, 3) if k_rim else None,
        "max_chamfer_fz_fraction": round(float(np.max(ch_frac)), 5) if ch_frac.size else None,
    }
    return replace(base, contact_fz_n=float(fz_thr), shear_ratio=float(r_thr), calibration=calib)


# ---------------------------------------------------------------------------
# Fixed-seed oracle vs wrench benchmark grid
# ---------------------------------------------------------------------------


def _trial_grid(
    n_trials: int, seed: int, offset_range_mm: Tuple[float, float], friction_range, tilt_range_deg
) -> List[Tuple[np.ndarray, float, Tuple[float, float]]]:
    """Stratified offset / mu / tilt samples mirroring `benchmark_tactile_regimes`."""
    rng = np.random.default_rng(seed)
    u_r = (np.arange(n_trials, dtype=np.float64) + rng.random(n_trials)) / float(n_trials)
    u_mu = rng.permutation((np.arange(n_trials, dtype=np.float64) + rng.random(n_trials)) / float(n_trials))
    u_th = rng.permutation((np.arange(n_trials, dtype=np.float64) + rng.random(n_trials)) / float(n_trials))
    r_vals = (offset_range_mm[0] + u_r * (offset_range_mm[1] - offset_range_mm[0])) / 1000.0
    mu_vals = friction_range[0] + u_mu * (friction_range[1] - friction_range[0])
    th_vals = np.radians(tilt_range_deg[0] + u_th * (tilt_range_deg[1] - tilt_range_deg[0]))
    out = []
    for i in range(n_trials):
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        psi = float(rng.uniform(0.0, 2.0 * math.pi))
        off = float(r_vals[i]) * np.array([math.cos(phi), math.sin(phi)], dtype=np.float64)
        tilt = (float(th_vals[i]) * math.cos(psi), float(th_vals[i]) * math.sin(psi))
        out.append((off, float(mu_vals[i]), tilt))
    return out


def _summ(results: Sequence[Any]) -> Dict[str, Any]:
    n = len(results)
    succ = int(sum(int(r.success) for r in results))
    fcap = int(sum(int(r.false_capture) for r in results))
    abort = int(sum(int(r.failure_mode == "search_radius_exhausted_rim_hangup") for r in results))
    unlatched = int(sum(int(getattr(r, "unlatch_count", 0) > 0) for r in results))
    steps_cap = [r.capture_step for r in results if r.captured]
    fails: Dict[str, int] = {}
    for r in results:
        if not r.success:
            fails[r.failure_mode] = fails.get(r.failure_mode, 0) + 1
    return {
        "trials": n,
        "success_count": succ,
        "success_rate_pct": round(100.0 * succ / max(1, n), 2),
        "success_wilson95_pct": list(wilson_interval_pct(succ, n)),
        "false_capture_count": fcap,
        "false_capture_rate_pct": round(100.0 * fcap / max(1, n), 2),
        "false_capture_wilson95_pct": list(wilson_interval_pct(fcap, n)),
        "search_exhausted_abort_rate_pct": round(100.0 * abort / max(1, n), 2),
        "unlatched_trial_rate_pct": round(100.0 * unlatched / max(1, n), 2),
        "mean_peak_force_n": round(float(np.mean([r.peak_force_n for r in results])), 3),
        "mean_steps": round(float(np.mean([r.steps for r in results])), 1),
        "mean_steps_to_capture": round(float(np.mean(steps_cap)), 1) if steps_cap else None,
        "failure_modes": dict(sorted(fails.items())),
    }


DEFAULT_NOISE_LEVELS_N: Tuple[float, ...] = (0.0015, 0.01, 0.05, 0.2, 0.5)


def benchmark_wrench_observation(
    *,
    n_trials: int = 500,
    seed: int = 20261127,
    noise_levels_n: Sequence[float] = DEFAULT_NOISE_LEVELS_N,
    drift_variant: Optional[Tuple[float, float]] = (0.05, 0.05),
    offset_range_mm: Tuple[float, float] = (0.0, 4.0),
    out_of_range_mm: Optional[Tuple[float, float]] = (4.0, 6.0),
    out_of_range_noise_n: float = 0.05,
    friction_range: Tuple[float, float] = (0.15, 0.45),
    tilt_range_deg: Tuple[float, float] = (0.0, 2.5),
    averaged_variant: Optional[Tuple[float, int]] = (0.05, 10),
    classifier: Optional[AnalyticContactClassifier] = None,
    calibration_rollouts: int = 200,
    control_dt_s: float = 0.01,
    modes: Sequence[ObservationMode] = ("oracle", "wrench", "sequential"),
    sequential_test: Optional[SequentialCaptureTest] = None,
) -> Dict[str, Any]:
    """Oracle vs wrench vs sequential observation across force noise, bias drift, and an out-of-range band.

    Every `(mode, sensor)` cell replays the same `n_trials` start conditions with per-trial RNG
    streams seeded by `(seed, trial)`, so the cells differ only in observation.
    `drift_variant = (noise_n, drift_n_per_s)` adds a bias-drift cell and
    `averaged_variant = (noise_n, samples_per_step)` adds a cell where each control step averages
    several raw sensor samples. Wrench and sequential cells use `classifier.for_sensor(spec)`;
    sequential cells add `sequential_test.for_sensor(spec)` (default: built from the classifier
    calibration via `SequentialCaptureTest.from_calibration`).
    """
    from .tactile import ClearVesselBevel, run_active_tactile_insertion

    clf = classifier if classifier is not None else calibrate_contact_classifier(n_rollouts=calibration_rollouts)
    seq_test = sequential_test if sequential_test is not None else SequentialCaptureTest.from_calibration(clf.calibration)
    vessel = ClearVesselBevel()
    center = np.asarray(vessel.center_xy, dtype=np.float64)

    def _run_cell(
        grid: List[Tuple[np.ndarray, float, Tuple[float, float]]], mode: ObservationMode, spec: WrenchSensorSpec
    ) -> Dict[str, Any]:
        res = []
        for i, (off, mu, tilt) in enumerate(grid):
            res.append(
                run_active_tactile_insertion(
                    center + off,
                    np.random.default_rng([seed, i]),
                    vessel=vessel,
                    friction_coeff=mu,
                    tilt_xy_rad=tilt,
                    observation_mode=mode,
                    wrench_sensor_spec=spec,
                    contact_classifier=clf.for_sensor(spec),
                    sequential_test=seq_test.for_sensor(spec) if mode == "sequential" else None,
                )
            )
        return _summ(res)

    grid = _trial_grid(n_trials, seed, offset_range_mm, friction_range, tilt_range_deg)
    cells: List[Dict[str, Any]] = []
    sensor_specs: List[Tuple[str, WrenchSensorSpec]] = [
        (f"noise_{s:g}N", WrenchSensorSpec(force_noise_n=float(s), control_dt_s=control_dt_s)) for s in noise_levels_n
    ]
    if drift_variant is not None:
        sensor_specs.append(
            (
                f"noise_{drift_variant[0]:g}N_drift_{drift_variant[1]:g}N_per_s",
                WrenchSensorSpec(
                    force_noise_n=float(drift_variant[0]),
                    bias_drift_n_per_s=float(drift_variant[1]),
                    control_dt_s=control_dt_s,
                ),
            )
        )
    if averaged_variant is not None:
        sensor_specs.append(
            (
                f"noise_{averaged_variant[0]:g}N_avg{int(averaged_variant[1])}",
                WrenchSensorSpec(
                    force_noise_n=float(averaged_variant[0]),
                    samples_per_step=int(averaged_variant[1]),
                    control_dt_s=control_dt_s,
                ),
            )
        )
    for name, spec in sensor_specs:
        for mode in modes:
            cells.append({"sensor": name, "mode": mode, **_run_cell(grid, mode, spec)})  # type: ignore[arg-type]

    out_of_range: List[Dict[str, Any]] = []
    if out_of_range_mm is not None:
        grid_oor = _trial_grid(n_trials, seed + 1, out_of_range_mm, friction_range, tilt_range_deg)
        spec_oor = WrenchSensorSpec(force_noise_n=out_of_range_noise_n, control_dt_s=control_dt_s)
        for mode in modes:
            out_of_range.append(
                {"sensor": f"noise_{out_of_range_noise_n:g}N", "mode": mode, **_run_cell(grid_oor, mode, spec_oor)}  # type: ignore[arg-type]
            )

    return {
        "benchmark": "active_spiral_tactile_oracle_vs_wrench_observation",
        "n_trials": n_trials,
        "seed": seed,
        "control_dt_s": control_dt_s,
        "offset_range_mm": list(offset_range_mm),
        "out_of_range_offset_mm": None if out_of_range_mm is None else list(out_of_range_mm),
        "friction_range": list(friction_range),
        "tilt_range_deg": list(tilt_range_deg),
        "classifier": {
            "contact_fz_n": round(clf.contact_fz_n, 5),
            "shear_ratio": round(clf.shear_ratio, 5),
            "jam_fz_n": clf.jam_fz_n,
            "drop_depth_m": clf.drop_depth_m,
            "drag_cone_deg": clf.drag_cone_deg,
            "k_sigma": clf.k_sigma,
            "calibration": clf.calibration,
        },
        "sequential_test": {
            "rim_stiffness_n_m": round(seq_test.rim_stiffness_n_m, 3),
            "chamfer_fz_fraction": round(seq_test.chamfer_fz_fraction, 5),
            "chamfer_shear_ratio": round(seq_test.chamfer_shear_ratio, 5),
            "alpha": seq_test.alpha,
            "beta": seq_test.beta,
            "boundary": round(seq_test.boundary, 4),
            "max_dwell_steps": seq_test.max_dwell_steps,
            "min_sigma_n": seq_test.min_sigma_n,
        },
        "cells": cells,
        "out_of_range": out_of_range,
    }


def evaluate_wrench_criteria(
    result: Dict[str, Any],
    *,
    noise_name: str = "noise_0.05N",
    oracle_peak_force_n: float = 0.602,
) -> Dict[str, Any]:
    """Evaluate the proposal's success / kill thresholds on the `noise_name` wrench cell."""
    cell = next((c for c in result["cells"] if c["sensor"] == noise_name and c["mode"] == "wrench"), None)
    if cell is None:
        raise KeyError(f"No wrench cell for sensor {noise_name!r}")
    succ = cell["success_rate_pct"]
    fcap = cell["false_capture_rate_pct"]
    force_ratio = cell["mean_peak_force_n"] / oracle_peak_force_n
    success = bool(succ >= 90.0 and fcap <= 2.0 and force_ratio <= 1.5)
    kill = bool(succ < 70.0 or fcap > 10.0)
    return {
        "sensor": noise_name,
        "wrench_success_rate_pct": succ,
        "wrench_false_capture_rate_pct": fcap,
        "peak_force_ratio_vs_oracle_baseline": round(force_ratio, 3),
        "oracle_peak_force_baseline_n": oracle_peak_force_n,
        "success": success,
        "kill": kill,
    }


def evaluate_sequential_criteria(
    result: Dict[str, Any],
    *,
    sensors: Sequence[str] = ("noise_0.01N", "noise_0.05N_avg10"),
    success_floor_pct: float = 85.0,
    false_capture_ceiling_pct: float = 5.0,
    kill_false_capture_pct: float = 15.0,
) -> Dict[str, Any]:
    """Success / kill evaluation of the `sequential` rows against the `wrench` rows on `sensors`.

    Success: on every sensor, sequential success `>= success_floor_pct`, false capture
    `< false_capture_ceiling_pct`, and its success Wilson interval does not overlap the wrench one.
    Kill: on any sensor, false capture `> kill_false_capture_pct` or success not above the upper end
    of the wrench success Wilson interval.
    """
    per: Dict[str, Any] = {}
    for name in sensors:
        by_mode = {c["mode"]: c for c in result["cells"] if c["sensor"] == name}
        if "wrench" not in by_mode or "sequential" not in by_mode:
            raise KeyError(f"Need wrench and sequential cells for sensor {name!r}")
        w, sq = by_mode["wrench"], by_mode["sequential"]
        w_ci = tuple(w["success_wilson95_pct"])
        sq_ci = tuple(sq["success_wilson95_pct"])
        separated = bool(sq_ci[0] > w_ci[1] or sq_ci[1] < w_ci[0])
        per[name] = {
            "wrench_success_rate_pct": w["success_rate_pct"],
            "wrench_success_wilson95_pct": list(w_ci),
            "wrench_false_capture_rate_pct": w["false_capture_rate_pct"],
            "sequential_success_rate_pct": sq["success_rate_pct"],
            "sequential_success_wilson95_pct": list(sq_ci),
            "sequential_false_capture_rate_pct": sq["false_capture_rate_pct"],
            "wilson_intervals_separated": separated,
            "success": bool(
                sq["success_rate_pct"] >= success_floor_pct
                and sq["false_capture_rate_pct"] < false_capture_ceiling_pct
                and separated
            ),
            "kill": bool(
                sq["false_capture_rate_pct"] > kill_false_capture_pct or sq["success_rate_pct"] <= w_ci[1]
            ),
        }
    return {
        "sensors": list(sensors),
        "per_sensor": per,
        "success": bool(per) and all(v["success"] for v in per.values()),
        "kill": any(v["kill"] for v in per.values()),
    }


__all__ = [
    "AnalyticContactClassifier",
    "DEFAULT_NOISE_LEVELS_N",
    "EstimatedContactState",
    "ObservationMode",
    "SequentialCaptureState",
    "SequentialCaptureTest",
    "WrenchSensor",
    "WrenchSensorSpec",
    "benchmark_wrench_observation",
    "calibrate_contact_classifier",
    "coarse_true_state",
    "evaluate_sequential_criteria",
    "evaluate_wrench_criteria",
]
