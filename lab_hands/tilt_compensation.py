"""Slosh-free plate tilt compensation (wrist correction) versus ZV/ZVD input shaping.

Implements the first experiment of the tilt-compensation proposal:

1. **Orientation law** (`plan_tilt_compensation`): the plate normal is aligned with the effective
   specific force `a_center + g_up` of the *planned* plate-center acceleration (equivalently, with
   `g - a` for a downward gravity vector), so the lateral body-frame forcing seen by every well
   vanishes at the plate center. The commanded tilt is capped (default `15 deg`), smoothed with a
   zero-phase Gaussian kernel so the wrist angular acceleration stays bounded, and rate-limited
   either by a phase-preserving gain (`rate_mode="scale"`, default) or by a forward/backward slew
   limiter (`rate_mode="slew"`). The plate position is left unchanged.
2. **Wrist IK re-solve** (`solve_tilt_ik`): every tilted pose is re-solved with `dls_ik`,
   warm-started from the previous tilted solution (initially the nominal joint path), and the
   resulting joint path is re-checked for capsule clearance with `batch_min_clearance_se3` and
   `edge_free_se3`.
3. **Well forcing from a pose trajectory** (`well_accelerations_from_pose_trajectory`): the same
   finite-difference pipeline (linear + Euler + centrifugal + gravity projection in plate
   coordinates) is used for every controller, so tilt, ZV, ZVD and unshaped motions feed the
   existing nonlinear Bessel ODE (`simulate_nonlinear_bessel_slosh`) identically.
4. **Expanded mismatch sweep** (`run_tilt_vs_shaping_sweep`): `24` physical conditions x
   `2` mismatch sides x `seeds_per_side` continuous mismatch draws in `(0, 25%]`, comparing
   `toppra_unshaped`, `toppra_ZVD`, `tilt_only` and `tilt_ZV`, with Wilson 95% intervals, center vs
   corner peak `eta / h_free`, ringdown, cycle overhead and minimum clearance, under the nominal
   surrogate and a perturbed surrogate (doubled rotary stiffening, `cos_tilt` clamp removed).

Model limitation: the pendulum surrogate only sees the plate's translational well accelerations
expressed in the rotating plate frame (including the gravity projection). It does not model a
direct pitch-rate coupling of the free surface, so tilt results are surrogate-dependent by design
and must be confirmed on a higher-fidelity model or hardware.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np

from .collision import (
    DEFAULT_SCENE_3D,
    BenchScene3D,
    batch_min_clearance_se3,
    edge_free_se3,
)
from .kinematics_se3 import DEFAULT_UR5E, SerialChainSE3
from .slosh_dynamics import (
    GRAVITY_M_S2,
    LABWARE_SLOSH_SPECS,
    LIQUID_CATALOG,
    STAGE_INDEXING_QDD_MAX,
    compute_bessel_slosh_omega,
    compute_viscous_slosh_damping,
    design_input_shaper,
    plan_stage_indexing_move,
    shape_toppra_trajectory,
    simulate_nonlinear_bessel_slosh,
)
from .stats import intervals_overlap, wilson_interval_pct
from .toppra import ToppraTrajectory

G_UP = np.array([0.0, 0.0, GRAVITY_M_S2], dtype=np.float64)

# Published pooled +-25% mismatch baselines (benchmarks/results/frontier_benchmark_summary.json)
PUBLISHED_POOLED_BASELINES: Dict[str, Dict[str, float]] = {
    "toppra_unshaped": {"spill_rate_pct": 12.5, "mean_cycle_overhead_pct": 0.0},
    "toppra_ZVD": {"spill_rate_pct": 0.0, "mean_cycle_overhead_pct": 18.19},
}

SWEEP_CONTROLLERS: Tuple[str, ...] = ("toppra_unshaped", "toppra_ZVD", "tilt_only", "tilt_ZV")

# Relative slack on the finite-difference joint velocity / acceleration ratios in the criteria
JOINT_LIMIT_RATIO_TOL = 1e-3


@dataclass(frozen=True)
class TiltLawConfig:
    """Orientation-law limits for the tilt-compensation wrist correction."""

    max_tilt_deg: float = 15.0
    max_tilt_rate_deg_s: float = 180.0  # UR5e wrist joint speed limit (pi rad/s)
    smoothing_sigma_s: float = 0.012
    pad_s: float = 0.12
    settle_tol_rad: float = 1e-4
    rate_mode: Literal["scale", "slew"] = "scale"
    # Angular-acceleration bound (scale mode). Rotating about the plate center moves corner wells
    # vertically by `alpha x r`; ~2700 deg/s^2 keeps that below ~0.3 g at the 62 mm SBS corner radius.
    max_tilt_accel_deg_s2: Optional[float] = 2700.0

    def __post_init__(self) -> None:
        if self.max_tilt_accel_deg_s2 is not None and self.max_tilt_accel_deg_s2 <= 0.0:
            raise ValueError("max_tilt_accel_deg_s2 must be > 0 or None")
        if self.rate_mode not in ("scale", "slew"):
            raise ValueError("rate_mode must be 'scale' or 'slew'")
        if not (0.0 < self.max_tilt_deg < 90.0):
            raise ValueError("max_tilt_deg must be in (0, 90)")
        if self.max_tilt_rate_deg_s <= 0.0:
            raise ValueError("max_tilt_rate_deg_s must be > 0")
        if self.smoothing_sigma_s < 0.0 or self.pad_s < 0.0:
            raise ValueError("smoothing_sigma_s and pad_s must be >= 0")


@dataclass(frozen=True)
class PlatePoseTrajectory:
    """Uniformly sampled plate-center pose trajectory `(t, pos, rot)` with optional joint path."""

    t: np.ndarray  # (N,)
    pos: np.ndarray  # (N, 3) plate-center position in world frame (m)
    rot: np.ndarray  # (N, 3, 3) plate orientation in world frame
    q: Optional[np.ndarray] = None  # (N, dof) joint path realizing the poses, when known

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0]) if self.t.size > 1 else 0.0

    @property
    def duration_s(self) -> float:
        return float(self.t[-1] - self.t[0]) if self.t.size > 1 else 0.0


@dataclass(frozen=True)
class TiltPlan:
    """Tilted plate pose trajectory plus the commanded and target tilt vectors."""

    pose: PlatePoseTrajectory  # tilted, padded and trimmed
    nominal: PlatePoseTrajectory  # nominal (untilted) pose on the same padded/trimmed time grid
    tilt_xy_rad: np.ndarray  # (N, 2) commanded rotation vector about world x / y
    target_xy_rad: np.ndarray  # (N, 2) uncapped, unfiltered orientation-law target
    max_tilt_deg: float
    max_tilt_rate_deg_s: float
    rate_gain: float  # phase-preserving gain applied in `rate_mode="scale"` (1.0 when unconstrained)
    motion_start_index: int
    motion_end_index: int


@dataclass(frozen=True)
class TiltIKResult:
    """Wrist IK re-solve and clearance re-check of a tilted plate trajectory."""

    success: bool
    q: np.ndarray  # (N, dof)
    max_pos_error_m: float
    max_rot_error_rad: float
    min_clearance_m: float
    edge_free: bool
    max_joint_vel_ratio: float  # max |qd| / qd_max over joints and samples
    max_joint_acc_ratio: float  # max |qdd| / qdd_limit over joints and samples
    failed_samples: int


def plate_pose_trajectory_from_joints(
    arm: SerialChainSE3,
    t: np.ndarray,
    q: np.ndarray,
) -> PlatePoseTrajectory:
    """Forward-kinematics plate-center (flange) poses along a sampled joint path."""
    t_arr = np.asarray(t, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    mats = np.stack([arm.fk_poe(qi) for qi in q_arr], axis=0)
    return PlatePoseTrajectory(t=t_arr, pos=mats[:, :3, 3].copy(), rot=mats[:, :3, :3].copy(), q=q_arr.copy())


def _vee_angular_velocity(rot: np.ndarray, dt: float) -> np.ndarray:
    rdot = np.gradient(rot, dt, axis=0, edge_order=2)
    w_hat = np.einsum("nij,nkj->nik", rdot, rot)
    w_hat = 0.5 * (w_hat - np.transpose(w_hat, (0, 2, 1)))
    return np.column_stack([w_hat[:, 2, 1], w_hat[:, 0, 2], w_hat[:, 1, 0]])


def plate_world_kinematics(traj: PlatePoseTrajectory) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Finite-difference world `(lin_acc, ang_vel, ang_acc)` of the plate center, each `(N, 3)`."""
    dt = traj.dt
    if traj.t.size < 3 or dt <= 0.0:
        n = traj.t.size
        z = np.zeros((n, 3), dtype=np.float64)
        return z, z.copy(), z.copy()
    vel = np.gradient(traj.pos, dt, axis=0, edge_order=2)
    acc = np.gradient(vel, dt, axis=0, edge_order=2)
    omega = _vee_angular_velocity(traj.rot, dt)
    alpha = np.gradient(omega, dt, axis=0, edge_order=2)
    return acc, omega, alpha


def well_accelerations_from_pose_trajectory(
    traj: PlatePoseTrajectory,
    offsets_xyz: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Effective well forcing `(T, K, 3)` in plate coordinates for the nonlinear Bessel ODE.

    Matches the convention of `run_factorial_slosh_benchmark`: lateral components are the
    body-frame specific force (including the gravity projection `R^T g - g` of any tilt), and the
    vertical component is added to `g` inside the ODE. Corner wells add Euler `alpha x r` and
    centrifugal `omega x (omega x r)` terms.
    """
    acc_w, omega_w, alpha_w = plate_world_kinematics(traj)
    rot_t = np.transpose(traj.rot, (0, 2, 1))
    f_body = np.einsum("nij,nj->ni", rot_t, acc_w + G_UP[None, :]) - G_UP[None, :]
    w_b = np.einsum("nij,nj->ni", rot_t, omega_w)
    al_b = np.einsum("nij,nj->ni", rot_t, alpha_w)
    offs = np.asarray(offsets_xyz, dtype=np.float64).reshape(-1, 3)
    out = np.zeros((traj.t.size, offs.shape[0], 3), dtype=np.float64)
    for k in range(offs.shape[0]):
        r = offs[k][None, :]
        out[:, k, :] = f_body + np.cross(al_b, r) + np.cross(w_b, np.cross(w_b, r))
    return out


def tilt_target_from_specific_force(specific_force_world: np.ndarray) -> np.ndarray:
    """Rotation vector `(phi_x, phi_y)` turning world `+z` onto `f = a + g_up` (per row)."""
    f = np.asarray(specific_force_world, dtype=np.float64).reshape(-1, 3)
    f_xy = np.linalg.norm(f[:, :2], axis=1)
    angle = np.arctan2(f_xy, f[:, 2])
    safe = np.where(f_xy > 1e-12, f_xy, 1.0)
    axis_x = np.where(f_xy > 1e-12, -f[:, 1] / safe, 0.0)
    axis_y = np.where(f_xy > 1e-12, f[:, 0] / safe, 0.0)
    return np.column_stack([angle * axis_x, angle * axis_y])


def cap_tilt(phi_xy: np.ndarray, max_tilt_rad: float) -> np.ndarray:
    """Scale rows of `phi_xy` so `||phi|| <= max_tilt_rad` (direction preserved)."""
    phi = np.asarray(phi_xy, dtype=np.float64)
    mag = np.linalg.norm(phi, axis=1)
    scale = np.where(mag > max_tilt_rad, max_tilt_rad / np.maximum(mag, 1e-15), 1.0)
    return phi * scale[:, None]


def rate_limit_zero_phase(phi_xy: np.ndarray, dt: float, max_rate_rad_s: float) -> np.ndarray:
    """Forward then backward vector slew limiter so `||phi[i+1] - phi[i]|| <= max_rate * dt`."""
    phi = np.asarray(phi_xy, dtype=np.float64)
    step = float(max_rate_rad_s) * float(dt)

    def _pass(x: np.ndarray) -> np.ndarray:
        y = np.zeros_like(x)
        y[0] = x[0]
        for i in range(1, x.shape[0]):
            d = x[i] - y[i - 1]
            n = float(np.linalg.norm(d))
            y[i] = y[i - 1] + (d * (step / n) if n > step else d)
        return y

    fwd = _pass(phi)
    return _pass(fwd[::-1])[::-1]


def gaussian_smooth_zero_phase(phi_xy: np.ndarray, dt: float, sigma_s: float) -> np.ndarray:
    """Zero-phase Gaussian smoothing along time (edge-padded); identity when `sigma_s == 0`."""
    phi = np.asarray(phi_xy, dtype=np.float64)
    if sigma_s <= 0.0 or phi.shape[0] < 3:
        return phi.copy()
    sig_n = float(sigma_s) / float(dt)
    half = max(1, int(math.ceil(3.0 * sig_n)))
    k = np.arange(-half, half + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (k / sig_n) ** 2)
    ker /= float(np.sum(ker))
    padded = np.concatenate([np.repeat(phi[:1], half, axis=0), phi, np.repeat(phi[-1:], half, axis=0)], axis=0)
    return np.column_stack([np.convolve(padded[:, c], ker, mode="valid") for c in range(phi.shape[1])])


def rotation_from_tilt_xy(phi_xy: np.ndarray) -> np.ndarray:
    """Rodrigues rotation matrices `(N, 3, 3)` for rotation vectors `(phi_x, phi_y, 0)`."""
    phi = np.asarray(phi_xy, dtype=np.float64).reshape(-1, 2)
    n = phi.shape[0]
    theta = np.linalg.norm(phi, axis=1)
    safe = np.where(theta > 1e-15, theta, 1.0)
    kx = np.where(theta > 1e-15, phi[:, 0] / safe, 0.0)
    ky = np.where(theta > 1e-15, phi[:, 1] / safe, 0.0)
    K = np.zeros((n, 3, 3), dtype=np.float64)
    K[:, 0, 2] = ky
    K[:, 1, 2] = -kx
    K[:, 2, 0] = -ky
    K[:, 2, 1] = kx
    s = np.sin(theta)[:, None, None]
    c = (1.0 - np.cos(theta))[:, None, None]
    eye = np.broadcast_to(np.eye(3), (n, 3, 3))
    return eye + s * K + c * np.einsum("nij,njk->nik", K, K)


def _pad_pose_trajectory(traj: PlatePoseTrajectory, n_pre: int, n_post: int) -> PlatePoseTrajectory:
    dt = traj.dt
    n_tot = traj.t.size + n_pre + n_post
    t_new = float(traj.t[0]) - n_pre * dt + np.arange(n_tot, dtype=np.float64) * dt
    pos = np.concatenate(
        [np.repeat(traj.pos[:1], n_pre, axis=0), traj.pos, np.repeat(traj.pos[-1:], n_post, axis=0)], axis=0
    )
    rot = np.concatenate(
        [np.repeat(traj.rot[:1], n_pre, axis=0), traj.rot, np.repeat(traj.rot[-1:], n_post, axis=0)], axis=0
    )
    q_new = None
    if traj.q is not None:
        q_new = np.concatenate(
            [np.repeat(traj.q[:1], n_pre, axis=0), traj.q, np.repeat(traj.q[-1:], n_post, axis=0)], axis=0
        )
    return PlatePoseTrajectory(t=t_new, pos=pos, rot=rot, q=q_new)


def _slice_pose(traj: PlatePoseTrajectory, lo: int, hi: int) -> PlatePoseTrajectory:
    return PlatePoseTrajectory(
        t=traj.t[lo:hi] - traj.t[lo],
        pos=traj.pos[lo:hi],
        rot=traj.rot[lo:hi],
        q=None if traj.q is None else traj.q[lo:hi],
    )


def plan_tilt_compensation(
    nominal: PlatePoseTrajectory,
    cfg: TiltLawConfig = TiltLawConfig(),
) -> TiltPlan:
    """Apply the capped, smoothed, rate-limited slosh-free orientation law to a nominal plate motion.

    In `rate_mode="scale"` the capped and smoothed target is multiplied by a single gain
    `k = min(1, max_rate / max ||d phi / dt||, max_accel / max ||d^2 phi / dt^2||)`, which keeps the
    tilt in phase with the acceleration (a slew limiter lags fast accel-to-decel reversals and can
    add forcing) and bounds the vertical Euler acceleration at corner wells.

    The nominal motion is padded with stationary samples before and after (`cfg.pad_s`) so the
    zero-phase filters may start tilting slightly early and finish levelling after arrival; the
    result is trimmed to the span where the plate is moving or tilted by more than
    `cfg.settle_tol_rad`, and that extra time is reported as cycle overhead by the caller.
    """
    dt = nominal.dt
    if dt <= 0.0 or nominal.t.size < 3:
        raise ValueError("nominal trajectory needs >= 3 uniformly spaced samples")
    n_pad = int(math.ceil(cfg.pad_s / dt))
    padded = _pad_pose_trajectory(nominal, n_pad, n_pad)

    acc_w, _, _ = plate_world_kinematics(padded)
    target = tilt_target_from_specific_force(acc_w + G_UP[None, :])
    max_tilt = math.radians(cfg.max_tilt_deg)
    max_rate = math.radians(cfg.max_tilt_rate_deg_s)
    phi = cap_tilt(target, max_tilt)
    gain = 1.0
    if cfg.rate_mode == "slew":
        phi = rate_limit_zero_phase(phi, dt, max_rate)
        phi = gaussian_smooth_zero_phase(phi, dt, cfg.smoothing_sigma_s)
    else:
        phi = gaussian_smooth_zero_phase(phi, dt, cfg.smoothing_sigma_s)
        peak_rate = float(np.max(np.linalg.norm(np.diff(phi, axis=0), axis=1))) / dt
        if peak_rate > max_rate:
            gain = max_rate / peak_rate
        if cfg.max_tilt_accel_deg_s2 is not None and phi.shape[0] > 2:
            peak_acc = float(np.max(np.linalg.norm(np.diff(phi, n=2, axis=0), axis=1))) / (dt * dt)
            max_acc = math.radians(cfg.max_tilt_accel_deg_s2)
            if peak_acc > max_acc:
                gain = min(gain, max_acc / peak_acc)
        phi = phi * gain
    phi = cap_tilt(phi, max_tilt)

    # Trim to [first active, last active] where active = moving or tilted
    n_tot = padded.t.size
    mag = np.linalg.norm(phi, axis=1)
    active = mag > cfg.settle_tol_rad
    active[n_pad : n_pad + nominal.t.size] = True
    idx = np.flatnonzero(active)
    lo = int(idx[0])
    hi = min(n_tot, int(idx[-1]) + 2)
    # Start and end exactly level
    phi[:lo] = 0.0
    phi[hi:] = 0.0
    phi[lo] = 0.0
    phi[hi - 1] = 0.0

    rot_tilt = np.einsum("nij,njk->nik", rotation_from_tilt_xy(phi), padded.rot)
    tilted = PlatePoseTrajectory(t=padded.t, pos=padded.pos, rot=rot_tilt, q=padded.q)
    return TiltPlan(
        pose=_slice_pose(tilted, lo, hi),
        nominal=_slice_pose(padded, lo, hi),
        tilt_xy_rad=phi[lo:hi].copy(),
        target_xy_rad=target[lo:hi].copy(),
        max_tilt_deg=float(math.degrees(float(np.max(mag[lo:hi])))) if hi > lo else 0.0,
        max_tilt_rate_deg_s=float(
            math.degrees(float(np.max(np.linalg.norm(np.diff(phi[lo:hi], axis=0), axis=1)) / dt))
        )
        if hi - lo > 1
        else 0.0,
        rate_gain=float(gain),
        motion_start_index=n_pad - lo,
        motion_end_index=n_pad + nominal.t.size - 1 - lo,
    )


def joint_limit_ratios(
    q: np.ndarray,
    dt: float,
    qd_max: Sequence[float] | np.ndarray,
    qdd_max: Sequence[float] | np.ndarray,
) -> Tuple[float, float]:
    """Finite-difference `(max |qd| / qd_max, max |qdd| / qdd_max)` of a uniformly sampled joint path."""
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.shape[0] < 3 or dt <= 0.0:
        return 0.0, 0.0
    qd = np.gradient(q_arr, dt, axis=0, edge_order=2)
    qdd = np.gradient(qd, dt, axis=0, edge_order=2)
    vel = float(np.max(np.abs(qd) / np.asarray(qd_max, dtype=np.float64)[None, :]))
    acc = float(np.max(np.abs(qdd) / np.asarray(qdd_max, dtype=np.float64)[None, :]))
    return vel, acc


def feasible_time_scale(max_joint_vel_ratio: float, max_joint_acc_ratio: float) -> float:
    """Smallest uniform time-scale factor `k >= 1` bringing both ratios to `<= 1`.

    Stretching `t -> k t` divides joint velocities by `k` and accelerations by `k^2`.
    """
    return float(max(1.0, max_joint_vel_ratio, math.sqrt(max(0.0, max_joint_acc_ratio))))


def time_scale_pose_trajectory(traj: PlatePoseTrajectory, k: float) -> PlatePoseTrajectory:
    """Uniformly slow a pose trajectory by `k` (same samples, sample period `k * dt`)."""
    if k < 1.0:
        raise ValueError("time-scale factor must be >= 1")
    return PlatePoseTrajectory(
        t=traj.t * float(k),
        pos=traj.pos,
        rot=traj.rot,
        q=traj.q,
    )


def solve_tilt_ik(
    arm: SerialChainSE3,
    plan: TiltPlan,
    *,
    clearance_scene: BenchScene3D = DEFAULT_SCENE_3D,
    attached_tip_length_m: float = 0.0,
    pos_tol_m: float = 1e-8,
    rot_tol_rad: float = 1e-8,
    check_edges: bool = True,
    qdd_limit: Optional[np.ndarray] = None,
) -> TiltIKResult:
    """Re-solve wrist IK along the tilted poses (warm-started) and re-check capsule clearance.

    `qdd_limit` defaults to `arm.qdd_max`; pass the TOPP-RA bounds of the nominal move to compare
    the tilted joint path with the limits it was timed against.
    """
    pose = plan.pose
    n = pose.t.size
    if plan.nominal.q is None:
        raise ValueError("TiltPlan.nominal.q is required to warm-start the IK re-solve")
    q_prev = np.asarray(plan.nominal.q[0], dtype=np.float64)
    q_out = np.zeros((n, arm.dof), dtype=np.float64)
    max_p = 0.0
    max_r = 0.0
    failed = 0
    for i in range(n):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = pose.rot[i]
        T[:3, 3] = pose.pos[i]
        res = arm.dls_ik(
            T,
            q_seed=q_prev,
            multi_start=False,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
            max_iters=60,
            attached_tip_length_m=attached_tip_length_m,
        )
        if not res.success:
            # Retry from the nominal joint configuration at this sample
            res = arm.dls_ik(
                T,
                q_seed=plan.nominal.q[i],
                multi_start=False,
                pos_tol_m=max(pos_tol_m, 1e-6),
                rot_tol_rad=max(rot_tol_rad, 1e-5),
                max_iters=140,
                attached_tip_length_m=attached_tip_length_m,
            )
        if not res.success:
            failed += 1
        q_out[i] = res.q
        q_prev = res.q
        max_p = max(max_p, float(res.pos_error_m))
        max_r = max(max_r, float(res.rot_error_rad))

    vel_ratio, acc_ratio = joint_limit_ratios(
        q_out, pose.dt, arm.qd_max, arm.qdd_max if qdd_limit is None else qdd_limit
    )

    clear = batch_min_clearance_se3(q_out, arm, clearance_scene, attached_tip_length_m=attached_tip_length_m)
    min_clear = float(np.min(clear)) if clear.size else float("inf")
    edges_ok = True
    if check_edges:
        for qa, qb in zip(q_out[:-1], q_out[1:]):
            if not edge_free_se3(qa, qb, arm, clearance_scene, attached_tip_length_m=attached_tip_length_m):
                edges_ok = False
                break
    return TiltIKResult(
        success=bool(failed == 0),
        q=q_out,
        max_pos_error_m=max_p,
        max_rot_error_rad=max_r,
        min_clearance_m=min_clear,
        edge_free=edges_ok,
        max_joint_vel_ratio=vel_ratio,
        max_joint_acc_ratio=acc_ratio,
        failed_samples=failed,
    )


def build_stage_indexing_toppra(
    arm: SerialChainSE3 = DEFAULT_UR5E,
    scene_3d: BenchScene3D = DEFAULT_SCENE_3D,
    *,
    seed: int = 20261127,
) -> ToppraTrajectory:
    """Rebuild the `run_factorial_slosh_benchmark` UR5e stage-indexing TOPP-RA move (same seed/limits).

    Raises `RuntimeError` when no collision-free move exists in `scene_3d` (see
    `plan_stage_indexing_move`).
    """
    return plan_stage_indexing_move(np.random.default_rng(seed), arm=arm, scene_3d=scene_3d).toppra


# ---------------------------------------------------------------------------
# Expanded continuous-mismatch sweep
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ControllerMotion:
    well_accels: Dict[str, np.ndarray]  # labware_id -> (T, K, 3)
    duration_s: float
    min_clearance_m: float
    edge_free: bool
    ik_ok: bool
    max_tilt_deg: float
    rate_gain: float = 1.0
    max_joint_vel_ratio: float = float("nan")
    max_joint_acc_ratio: float = float("nan")
    dt: float = 0.0
    time_scale: float = 1.0
    max_joint_acc_ratio_before_retiming: float = float("nan")


def _motion_for_pose(
    pose: PlatePoseTrajectory,
    labware_ids: Sequence[str],
    *,
    min_clearance_m: float,
    edge_free: bool,
    ik_ok: bool,
    max_tilt_deg: float,
    rate_gain: float = 1.0,
    max_joint_vel_ratio: float = float("nan"),
    max_joint_acc_ratio: float = float("nan"),
    time_scale: float = 1.0,
    max_joint_acc_ratio_before_retiming: float = float("nan"),
) -> _ControllerMotion:
    accs = {
        lw: well_accelerations_from_pose_trajectory(pose, LABWARE_SLOSH_SPECS[lw].corner_offsets_xyz)
        for lw in labware_ids
    }
    return _ControllerMotion(
        well_accels=accs,
        duration_s=pose.duration_s,
        min_clearance_m=min_clearance_m,
        edge_free=edge_free,
        ik_ok=ik_ok,
        max_tilt_deg=max_tilt_deg,
        rate_gain=rate_gain,
        max_joint_vel_ratio=max_joint_vel_ratio,
        max_joint_acc_ratio=max_joint_acc_ratio,
        dt=pose.dt,
        time_scale=time_scale,
        max_joint_acc_ratio_before_retiming=max_joint_acc_ratio_before_retiming,
    )


def _tilt_motion(
    arm: SerialChainSE3,
    nominal: PlatePoseTrajectory,
    labware_ids: Sequence[str],
    cfg: TiltLawConfig,
    clearance_scene: BenchScene3D,
    check_ik: bool,
    qdd_limit: Optional[np.ndarray] = None,
) -> _ControllerMotion:
    """Tilt plan for `nominal`; with `check_ik`, slowed uniformly until the joint path meets its limits.

    The tilted joint path is retimed `t -> k t` with `k = feasible_time_scale(...)`, which keeps the
    joint and plate path and charges the extra duration to the cycle overhead.
    """
    plan = plan_tilt_compensation(nominal, cfg)
    pose = plan.pose
    vel_r = acc_r = acc_r_raw = float("nan")
    k = 1.0
    if check_ik:
        ik = solve_tilt_ik(arm, plan, clearance_scene=clearance_scene, qdd_limit=qdd_limit)
        clear, edges, ik_ok = ik.min_clearance_m, ik.edge_free, ik.success
        acc_r_raw = ik.max_joint_acc_ratio
        k = feasible_time_scale(ik.max_joint_vel_ratio, ik.max_joint_acc_ratio)
        pose = time_scale_pose_trajectory(PlatePoseTrajectory(t=pose.t, pos=pose.pos, rot=pose.rot, q=ik.q), k)
        vel_r, acc_r = joint_limit_ratios(
            ik.q, pose.dt, arm.qd_max, arm.qdd_max if qdd_limit is None else qdd_limit
        )
    else:
        clear, edges, ik_ok = float("nan"), True, True
    return _motion_for_pose(
        pose,
        labware_ids,
        min_clearance_m=clear,
        edge_free=edges,
        ik_ok=ik_ok,
        max_tilt_deg=plan.max_tilt_deg,
        rate_gain=plan.rate_gain,
        max_joint_vel_ratio=vel_r,
        max_joint_acc_ratio=acc_r,
        time_scale=k,
        max_joint_acc_ratio_before_retiming=acc_r_raw,
    )


def _simulate_motion(
    acc: np.ndarray,
    dt: float,
    *,
    lw_id: str,
    liq_id: str,
    h_true: float,
    stiffening: float,
    cos_floor: float,
) -> Tuple[float, float, float, bool]:
    """Return `(center_eta_ratio, corner_eta_ratio, ringdown_mm, spilled)` for one controller."""
    lw = LABWARE_SLOSH_SPECS[lw_id]
    common = dict(
        well_radius_m=lw.well_radius_m,
        well_depth_m=lw.well_depth_m,
        fill_height_m=h_true,
        liquid=LIQUID_CATALOG[liq_id],
        nonlinear_wall_stiffening=stiffening,
        cos_tilt_floor=cos_floor,
    )
    ev_c = simulate_nonlinear_bessel_slosh(acc[:, :1, :], dt, **common)  # type: ignore[arg-type]
    ev_k = simulate_nonlinear_bessel_slosh(acc[:, 1:, :], dt, **common)  # type: ignore[arg-type]
    ring_mm = 1000.0 * max(ev_c.residual_ringdown_m, ev_k.residual_ringdown_m)
    return ev_c.eta_over_headspace, ev_k.eta_over_headspace, ring_mm, bool(ev_c.spilled or ev_k.spilled)


def _summarize(rows: List[Dict[str, Any]], base_duration_s: float) -> Dict[str, Any]:
    n = len(rows)
    spills = int(sum(int(r["spilled"]) for r in rows))
    ci = wilson_interval_pct(spills, n)
    eta_all = [max(r["center_eta_over_h_free"], r["corner_eta_over_h_free"]) for r in rows]
    out: Dict[str, Any] = {
        "n_trials": n,
        "spills": spills,
        "spill_rate_pct": round(100.0 * spills / max(1, n), 2),
        "spill_rate_wilson95_pct": list(ci),
        "mean_eta_over_h_free": round(float(np.mean(eta_all)), 4),
        "max_eta_over_h_free": round(float(np.max(eta_all)), 4),
        "max_center_eta_over_h_free": round(float(max(r["center_eta_over_h_free"] for r in rows)), 4),
        "max_corner_eta_over_h_free": round(float(max(r["corner_eta_over_h_free"] for r in rows)), 4),
        "mean_center_eta_over_h_free": round(float(np.mean([r["center_eta_over_h_free"] for r in rows])), 4),
        "mean_corner_eta_over_h_free": round(float(np.mean([r["corner_eta_over_h_free"] for r in rows])), 4),
        "mean_residual_ringdown_mm": round(float(np.mean([r["ringdown_mm"] for r in rows])), 4),
        "mean_duration_s": round(float(np.mean([r["duration_s"] for r in rows])), 4),
        "mean_cycle_overhead_pct": round(
            float(np.mean([100.0 * (r["duration_s"] - base_duration_s) / base_duration_s for r in rows])), 2
        ),
    }
    clears = [r["min_clearance_mm"] for r in rows if r["min_clearance_mm"] is not None]
    out["min_clearance_mm"] = round(float(min(clears)), 3) if clears else None
    out["all_edges_free"] = bool(all(r["edge_free"] for r in rows))
    out["all_ik_ok"] = bool(all(r["ik_ok"] for r in rows))
    for key in (
        "rate_gain",
        "max_joint_vel_ratio",
        "max_joint_acc_ratio",
        "max_joint_acc_ratio_before_retiming",
        "max_time_scale",
        "max_tilt_deg",
    ):
        vals = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
        if vals:
            agg = min if key == "rate_gain" else max
            out[("min_" if key == "rate_gain" else "") + key] = round(float(agg(vals)), 4)
    rows_384 = [r for r in rows if r["labware"] == "384_well"]
    if rows_384:
        over = int(sum(int(r["corner_eta_over_h_free"] > 0.70) for r in rows_384))
        out["corner384_over_0p70_trials"] = over
        out["corner384_over_0p70_pct"] = round(100.0 * over / len(rows_384), 2)
        out["corner384_n_trials"] = len(rows_384)
    return out


def run_tilt_vs_shaping_sweep(
    *,
    arm: SerialChainSE3 = DEFAULT_UR5E,
    scene_3d: BenchScene3D = DEFAULT_SCENE_3D,
    clearance_scene: Optional[BenchScene3D] = None,
    fill_fractions: Sequence[float] = (0.25, 0.50, 0.75, 0.85),
    liquid_ids: Sequence[str] = ("water", "pbs_surfactant", "glycerol_50pct"),
    labware_ids: Sequence[str] = ("96_well", "384_well"),
    controllers: Sequence[str] = SWEEP_CONTROLLERS,
    seeds_per_side: int = 10,
    max_fill_error: float = 0.25,
    omega_shift_per_fill_error: float = 0.72,
    seed: int = 20261209,
    tilt_cfg: TiltLawConfig = TiltLawConfig(),
    surrogates: Optional[Mapping[str, Tuple[float, float]]] = None,
    check_ik: bool = True,
    base_toppra: Optional[ToppraTrajectory] = None,
    keep_trials: bool = False,
) -> Dict[str, Any]:
    """Expanded continuous fill-mismatch sweep comparing tilt compensation with ZVD shaping.

    Trials: every `(fill, liquid, labware)` condition x 2 mismatch sides x `seeds_per_side` draws
    of `|e| ~ U(0, max_fill_error]`. As in the published factorial benchmark, the simulated plant
    uses the nominal fill height and the shaper model is designed for a mis-estimated fill
    `h_est = (1 + e) * h_true` with an additional proportional meniscus frequency shift
    `omega_model = (1 + omega_shift_per_fill_error * e) * omega(h_est)` (at `e = +-0.25` this is
    exactly the published `+-18%` shift), and `zeta_model = max(0.008, 0.75 * zeta_true)`.

    `surrogates` maps a name to `(nonlinear_wall_stiffening, cos_tilt_floor)`; the default runs the
    nominal surrogate `(0.18, 0.20)` and the perturbed surrogate `(0.36, 0.0)`.

    Clearance is re-checked against `clearance_scene` (default: the full `scene_3d`, table slab
    included). Every controller reports finite-difference joint velocity / acceleration ratios
    against the stage-indexing TOPP-RA bounds; with `check_ik`, tilted joint paths that exceed them
    are uniformly slowed (`feasible_time_scale`) before simulation.
    """
    unknown = [c for c in controllers if c not in SWEEP_CONTROLLERS]
    if unknown:
        raise ValueError(f"Unknown controllers {unknown}; expected a subset of {SWEEP_CONTROLLERS}")
    if seeds_per_side < 1:
        raise ValueError("seeds_per_side must be >= 1")
    surr = dict(surrogates) if surrogates is not None else {"nominal": (0.18, 0.20), "perturbed": (0.36, 0.0)}
    base = base_toppra if base_toppra is not None else build_stage_indexing_toppra(arm, scene_3d)
    clear_scene = clearance_scene if clearance_scene is not None else scene_3d
    dt = float(base.t[1] - base.t[0])
    qd_lim = np.asarray(arm.qd_max, dtype=np.float64)
    base_pose = plate_pose_trajectory_from_joints(arm, base.t, base.q)
    nominal_clear = float(np.min(batch_min_clearance_se3(base.q, arm, clear_scene)))
    nominal_clear_full_scene = float(np.min(batch_min_clearance_se3(base.q, arm, scene_3d)))
    base_vel_r, base_acc_r = joint_limit_ratios(base.q, dt, qd_lim, STAGE_INDEXING_QDD_MAX)

    cache: Dict[str, _ControllerMotion] = {}
    if "toppra_unshaped" in controllers:
        cache["toppra_unshaped"] = _motion_for_pose(
            base_pose,
            labware_ids,
            min_clearance_m=nominal_clear,
            edge_free=True,
            ik_ok=True,
            max_tilt_deg=0.0,
            max_joint_vel_ratio=base_vel_r,
            max_joint_acc_ratio=base_acc_r,
            max_joint_acc_ratio_before_retiming=base_acc_r,
        )
    if "tilt_only" in controllers:
        cache["tilt_only"] = _tilt_motion(
            arm, base_pose, labware_ids, tilt_cfg, clear_scene, check_ik, STAGE_INDEXING_QDD_MAX
        )

    rng = np.random.default_rng(seed)
    rows: Dict[str, Dict[str, List[Dict[str, Any]]]] = {s: {c: [] for c in controllers} for s in surr}
    tilt_stats: Dict[str, List[float]] = {"max_tilt_deg": []}

    for lw_id in labware_ids:
        lw = LABWARE_SLOSH_SPECS[lw_id]
        for liq_id in liquid_ids:
            liq = LIQUID_CATALOG[liq_id]
            for ff in fill_fractions:
                h_true = float(ff) * lw.well_depth_m
                omega_true = compute_bessel_slosh_omega(lw.well_radius_m, h_true)
                zeta_true, _, _ = compute_viscous_slosh_damping(
                    liq.kinematic_viscosity_m2_s,
                    lw.well_radius_m,
                    h_true,
                    omega_11=omega_true,
                    surface_film_factor=liq.surface_film_factor,
                )
                for side in (-1.0, 1.0):
                    mags = rng.uniform(0.0, max_fill_error, size=seeds_per_side)
                    mags = np.where(mags <= 0.0, max_fill_error, mags)
                    for draw_i, mag in enumerate(mags):
                        e = float(side * mag)
                        h_est = float(np.clip((1.0 + e) * h_true, 0.0004, 0.96 * lw.well_depth_m))
                        omega_model = (1.0 + omega_shift_per_fill_error * e) * compute_bessel_slosh_omega(
                            lw.well_radius_m, h_est
                        )
                        zeta_model = max(0.008, 0.75 * zeta_true)

                        motions: Dict[str, _ControllerMotion] = {}
                        for c in controllers:
                            if c in cache:
                                motions[c] = cache[c]
                                continue
                            sk = "ZVD" if c == "toppra_ZVD" else "ZV"
                            shaped = shape_toppra_trajectory(base, design_input_shaper(sk, omega_model, zeta_model))
                            pose = plate_pose_trajectory_from_joints(arm, shaped.t, shaped.q)
                            if c == "toppra_ZVD":
                                # Path-space shaping keeps the geometric path q(s): same clearance as nominal
                                zvd_vel_r, zvd_acc_r = joint_limit_ratios(
                                    shaped.q, pose.dt, qd_lim, STAGE_INDEXING_QDD_MAX
                                )
                                motions[c] = _motion_for_pose(
                                    pose,
                                    (lw_id,),
                                    min_clearance_m=nominal_clear,
                                    edge_free=True,
                                    ik_ok=True,
                                    max_tilt_deg=0.0,
                                    max_joint_vel_ratio=zvd_vel_r,
                                    max_joint_acc_ratio=zvd_acc_r,
                                    max_joint_acc_ratio_before_retiming=zvd_acc_r,
                                )
                            else:
                                motions[c] = _tilt_motion(
                                    arm, pose, (lw_id,), tilt_cfg, clear_scene, check_ik, STAGE_INDEXING_QDD_MAX
                                )
                                tilt_stats["max_tilt_deg"].append(motions[c].max_tilt_deg)

                        for s_name, (stiff, floor) in surr.items():
                            for c in controllers:
                                mo = motions[c]
                                eta_c, eta_k, ring_mm, spilled = _simulate_motion(
                                    mo.well_accels[lw_id],
                                    mo.dt,
                                    lw_id=lw_id,
                                    liq_id=liq_id,
                                    h_true=h_true,
                                    stiffening=stiff,
                                    cos_floor=floor,
                                )
                                rows[s_name][c].append(
                                    {
                                        "labware": lw_id,
                                        "liquid": liq_id,
                                        "fill_fraction": float(ff),
                                        "fill_error": round(e, 5),
                                        "draw": draw_i,
                                        "controller": c,
                                        "omega_true_rad_s": round(omega_true, 3),
                                        "omega_model_rad_s": round(omega_model, 3),
                                        "center_eta_over_h_free": float(eta_c),
                                        "corner_eta_over_h_free": float(eta_k),
                                        "ringdown_mm": float(ring_mm),
                                        "spilled": spilled,
                                        "duration_s": float(mo.duration_s),
                                        "min_clearance_mm": (
                                            None if not np.isfinite(mo.min_clearance_m) else 1000.0 * mo.min_clearance_m
                                        ),
                                        "edge_free": bool(mo.edge_free),
                                        "ik_ok": bool(mo.ik_ok),
                                        "max_tilt_deg": float(mo.max_tilt_deg),
                                        "rate_gain": float(mo.rate_gain),
                                        "max_joint_vel_ratio": float(mo.max_joint_vel_ratio),
                                        "max_joint_acc_ratio": float(mo.max_joint_acc_ratio),
                                        "max_joint_acc_ratio_before_retiming": float(
                                            mo.max_joint_acc_ratio_before_retiming
                                        ),
                                        "max_time_scale": float(mo.time_scale),
                                    }
                                )

    summary: Dict[str, Dict[str, Any]] = {
        s: {c: _summarize(rows[s][c], base.duration_s) for c in controllers} for s in surr
    }
    out: Dict[str, Any] = {
        "benchmark": "tilt_compensation_vs_input_shaping_continuous_mismatch",
        "arm": arm.name,
        "base_toppra_duration_s": round(base.duration_s, 4),
        "dt_s": dt,
        "fill_fractions": list(fill_fractions),
        "liquids": list(liquid_ids),
        "labware": list(labware_ids),
        "seeds_per_side": int(seeds_per_side),
        "max_fill_error": float(max_fill_error),
        "omega_shift_per_fill_error": float(omega_shift_per_fill_error),
        "seed": int(seed),
        "tilt_law": {
            "max_tilt_deg": tilt_cfg.max_tilt_deg,
            "max_tilt_rate_deg_s": tilt_cfg.max_tilt_rate_deg_s,
            "smoothing_sigma_s": tilt_cfg.smoothing_sigma_s,
            "pad_s": tilt_cfg.pad_s,
            "rate_mode": tilt_cfg.rate_mode,
            "max_tilt_accel_deg_s2": tilt_cfg.max_tilt_accel_deg_s2,
        },
        "surrogates": {k: {"nonlinear_wall_stiffening": v[0], "cos_tilt_floor": v[1]} for k, v in surr.items()},
        "clearance": {
            "scene": "full scene_3d + self-collision" if clearance_scene is None else "caller-provided",
            "n_obstacles_checked": int(len(clear_scene.obstacles_3d)),
            "table_slab_checked": bool(clear_scene.include_table_slab),
            "planner_margin_mm": round(1000.0 * clear_scene.margin_m, 3),
            "nominal_path_min_clearance_mm": round(1000.0 * nominal_clear, 3),
            "nominal_path_min_clearance_full_scene_mm": round(1000.0 * nominal_clear_full_scene, 3),
        },
        "joint_limits": {
            "qdd_max_rad_s2": STAGE_INDEXING_QDD_MAX.tolist(),
            "qd_max_rad_s": qd_lim.tolist(),
            "ratio_tolerance": JOINT_LIMIT_RATIO_TOL,
            "retiming": "tilted joint paths above the limits are slowed uniformly by "
            "max(1, vel_ratio, sqrt(acc_ratio)); the extra time counts as cycle overhead",
        },
        "summary_by_surrogate": summary,
        "criteria": evaluate_tilt_criteria(summary, planner_margin_mm=1000.0 * clear_scene.margin_m),
        "published_pooled_baselines": PUBLISHED_POOLED_BASELINES,
    }
    if "tilt_only" in cache:
        out["tilt_only_max_tilt_deg"] = round(cache["tilt_only"].max_tilt_deg, 3)
    if tilt_stats["max_tilt_deg"]:
        out["tilt_ZV_max_tilt_deg"] = round(float(max(tilt_stats["max_tilt_deg"])), 3)
    if keep_trials:
        out["trials"] = rows
    return out


def _within_joint_limits(row: Mapping[str, Any], key: str, tol: float) -> bool:
    """`row[key] <= 1 + tol`; a missing or non-finite ratio (joint path not checked) fails."""
    v = row.get(key)
    return v is not None and bool(np.isfinite(v)) and float(v) <= 1.0 + tol


def evaluate_tilt_criteria(
    summary_by_surrogate: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    planner_margin_mm: float,
    corner_limit: float = 0.70,
    kill_corner_pct: float = 10.0,
    overhead_gain_points: float = 10.0,
    joint_limit_tol: float = JOINT_LIMIT_RATIO_TOL,
) -> Dict[str, Any]:
    """Evaluate the proposal's success / kill criteria for `tilt_ZV` against `toppra_ZVD`.

    `tilt_ZV` only succeeds on a feasible timing: its `max_joint_acc_ratio` and
    `max_joint_vel_ratio` must be `<= 1 + joint_limit_tol`. A feasible `tilt_ZV` whose cycle
    overhead is not below ZVD's without a lower spill rate is a kill.
    """
    per: Dict[str, Any] = {}
    for s_name, summ in summary_by_surrogate.items():
        if "tilt_ZV" not in summ or "toppra_ZVD" not in summ:
            continue
        tz = summ["tilt_ZV"]
        zvd = summ["toppra_ZVD"]
        spill_ok = tz["spill_rate_pct"] <= zvd["spill_rate_pct"]
        ci_sep = not intervals_overlap(tuple(tz["spill_rate_wilson95_pct"]), tuple(zvd["spill_rate_wilson95_pct"]))
        overhead_ok = tz["mean_cycle_overhead_pct"] <= zvd["mean_cycle_overhead_pct"] - overhead_gain_points
        corner_ok = tz["max_corner_eta_over_h_free"] < corner_limit
        clear_ok = tz["min_clearance_mm"] is None or tz["min_clearance_mm"] >= planner_margin_mm
        acc_ok = _within_joint_limits(tz, "max_joint_acc_ratio", joint_limit_tol)
        vel_ok = _within_joint_limits(tz, "max_joint_vel_ratio", joint_limit_tol)
        all_ctrl_ok = all(
            _within_joint_limits(v, "max_joint_acc_ratio", joint_limit_tol)
            and _within_joint_limits(v, "max_joint_vel_ratio", joint_limit_tol)
            for v in summ.values()
        )
        per[s_name] = {
            "tilt_ZV_spill_le_ZVD": bool(spill_ok),
            "wilson_intervals_separated": bool(ci_sep),
            "overhead_at_least_10_points_lower": bool(overhead_ok),
            "corner_peak_below_0p70": bool(corner_ok),
            "clearance_above_planner_margin": bool(clear_ok),
            "joint_acc_within_limits": bool(acc_ok),
            "joint_vel_within_limits": bool(vel_ok),
            "all_controllers_within_joint_limits": bool(all_ctrl_ok),
            "tilt_ZV_max_joint_acc_ratio": tz.get("max_joint_acc_ratio"),
            "tilt_ZV_max_joint_vel_ratio": tz.get("max_joint_vel_ratio"),
            "success": bool(spill_ok and (ci_sep or overhead_ok) and corner_ok and clear_ok and acc_ok and vel_ok),
            "corner384_over_0p70_pct": tz.get("corner384_over_0p70_pct"),
            "overhead_not_below_ZVD_without_lower_spill": bool(
                acc_ok
                and vel_ok
                and tz["mean_cycle_overhead_pct"] >= zvd["mean_cycle_overhead_pct"]
                and tz["spill_rate_pct"] >= zvd["spill_rate_pct"]
            ),
        }
    success_all = bool(per) and all(v["success"] for v in per.values())
    kill_reasons: List[str] = []
    if "nominal" in per and "perturbed" in per:
        if per["nominal"]["tilt_ZV_spill_le_ZVD"] and not per["perturbed"]["tilt_ZV_spill_le_ZVD"]:
            kill_reasons.append("tilt advantage over ZVD disappears under the perturbed surrogate")
    for s_name, v in per.items():
        pct = v.get("corner384_over_0p70_pct")
        if pct is not None and pct > kill_corner_pct:
            kill_reasons.append(f"{s_name}: 384-well corner eta/h_free > 0.70 in {pct}% of trials")
        if v["overhead_not_below_ZVD_without_lower_spill"]:
            kill_reasons.append(
                f"{s_name}: feasible tilt_ZV cycle overhead is not below toppra_ZVD and its spill rate is not lower"
            )
    return {"per_surrogate": per, "success": success_all, "kill": bool(kill_reasons), "kill_reasons": kill_reasons}


__all__ = [
    "PUBLISHED_POOLED_BASELINES",
    "PlatePoseTrajectory",
    "SWEEP_CONTROLLERS",
    "TiltIKResult",
    "TiltLawConfig",
    "TiltPlan",
    "JOINT_LIMIT_RATIO_TOL",
    "STAGE_INDEXING_QDD_MAX",
    "build_stage_indexing_toppra",
    "cap_tilt",
    "evaluate_tilt_criteria",
    "feasible_time_scale",
    "gaussian_smooth_zero_phase",
    "joint_limit_ratios",
    "plan_tilt_compensation",
    "plate_pose_trajectory_from_joints",
    "plate_world_kinematics",
    "rate_limit_zero_phase",
    "rotation_from_tilt_xy",
    "run_tilt_vs_shaping_sweep",
    "solve_tilt_ik",
    "tilt_target_from_specific_force",
    "time_scale_pose_trajectory",
    "well_accelerations_from_pose_trajectory",
]
