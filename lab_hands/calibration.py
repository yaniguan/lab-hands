"""Hardware 3-point / N-point deck fiducial SE(3) calibration, LOO conformal gate & tip-runout guard.

Implements physical pre-execution safety guards required before connecting a 6-DoF/7-DoF cobot
or 4-DoF Cartesian gantry + overhead/wrist camera to 96-well (`R = 3.43..3.45 mm`) and 384-well
(`R = 1.80 mm`) microplates:

1. **Reflection-Safe Kabsch / Umeyama `SE(3)` Rigid Registration (`kabsch_umeyama_se3`)**:
   - Solves weighted least-squares rigid alignment `q_i ~= c * R @ p_i + t` via SVD with Umeyama
     determinant correction `S = diag(1, 1, sign(det(U @ Vt)))` so `R in SO(3)` strictly satisfies
     `det(R) == +1.0` even under noisy or mirrored inputs.
   - Explicitly flags improper reflections (`reflection_detected = True`) for both non-coplanar 3D
     mirrored point clouds (`det(U @ Vt) < 0` with positive 3rd singular value) and coplanar 2D
     deck-plane mirror flips (where pure 3D `SO(3)` rotation would otherwise invert the deck normal
     `+z_deck -> -z_robot` by 180 degrees).
2. **Leave-One-Fiducial-Out (`LOO`) Conformal Pose Residual Gate (`compute_loo_conformal_residual`)**:
   - Evaluates out-of-sample pose registration residuals across all `N >= 3` fiducials (`exact`
     `(N - 1)`-point Kabsch/Umeyama refits for `N >= 4`; exact block-leverage `SE(3)` jackknife +
     `SE(3)`-invariant triangle chord discrepancy for minimal 3-point touch-offs `N == 3`) and
     computes the finite-sample conformal residual bound `q_conformal_mm`.
3. **Bent-Tip Two-Angle Optical Runout Compensator (`BentTipOpticalRunoutCompensator`)**:
   - Reconstructs exact 3D local tool-frame pipette tip apex eccentricity `(e_x, e_y, e_z)` from
     either two-angle spindle yaw rotations (`from_wrist_rotations`) or two-azimuth orthogonal
     optical silhouette beams (`from_two_angle_side_views`), computing feedforward flange
     compensation `p_cmd = p_well - R_tool @ e_tool` plus residual shaft-bend plunge sweep.
4. **Automatic `SAFE_HOLD` Clearance Guard (`DeckCalibrationGuard` / `calibrate_deck_fiducials`)**:
   - Shifts immediately to `SAFE_HOLD` whenever physical registration residual breaches well
     clearance (`clearance_mm - r_tip_mm - q_conformal_mm <= 0`, or with uncompensated/residual
     tip runout `clearance_mm - r_tip_mm - q_conformal_mm - residual_runout_mm <= 0`), or when
     mirrored fiducials, collinear fiducials, `NaN`/`Inf` telemetry, excessive deck tilt, or
     kinked tips are detected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Sequence, Tuple

import numpy as np

from .kinematics import PoseSE3
from .kinematics_se3 import skew3
from .labware import STEPBOT_LABWARE_CATALOG, PlateGeometry

CalibrationStatus = Literal["CALIBRATED_READY", "SAFE_HOLD"]

WELL_RADIUS_96_MM: float = 3.43
WELL_RADIUS_384_MM: float = 1.80


@dataclass(frozen=True)
class FiducialRegistrationSE3:
    """Reflection-safe `SE(3)` Kabsch/Umeyama registration mapping source/deck meters -> robot meters."""

    rotation: np.ndarray  # (3, 3) strictly in SO(3) with det(R) == +1
    translation_m: np.ndarray  # (3,) in meters
    scale: float
    homogeneous_matrix: np.ndarray  # (4, 4)
    det_rotation: float
    raw_procrustes_det: float
    reflection_detected: bool
    coplanar_source: bool
    deck_tilt_deg: float
    n_fiducials: int
    in_sample_residuals_mm: np.ndarray  # (N,) 3D Euclidean error in mm
    in_sample_xy_residuals_mm: np.ndarray  # (N,) lateral XY error in mm
    rms_error_mm: float
    max_error_mm: float

    def transform_points_m(self, pts_m: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Transform 3D point(s) `(..., 3)` in meters from source/camera/deck frame to robot frame."""
        arr = np.asarray(pts_m, dtype=np.float64)
        if arr.shape[-1] != 3:
            raise ValueError(f"Expected points with last dimension 3, got {arr.shape}")
        return float(self.scale) * (arr @ self.rotation.T) + self.translation_m

    def transform_points_mm(self, pts_mm: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Transform 3D point(s) `(..., 3)` in millimeters from source frame to robot millimeters."""
        arr_m = np.asarray(pts_mm, dtype=np.float64) / 1000.0
        return self.transform_points_m(arr_m) * 1000.0


def _oriented_plane_normal(centered_pts: np.ndarray, vh: np.ndarray) -> np.ndarray:
    """Extract unit normal to a nearly coplanar point cloud, oriented toward `+Z` when non-vertical."""
    normal = np.asarray(vh[2], dtype=np.float64).copy()
    n_norm = float(np.linalg.norm(normal))
    if n_norm <= 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    normal /= n_norm
    # Use deterministic right-hand orientation from first two non-collinear centered vectors if horizontal
    if abs(float(normal[2])) > 1e-3:
        if float(normal[2]) < 0.0:
            normal = -normal
    elif centered_pts.shape[0] >= 2:
        c = np.cross(centered_pts[0], centered_pts[1])
        if float(np.dot(c, normal)) < 0.0:
            normal = -normal
    return normal


def kabsch_umeyama_se3(
    source_pts_m: Sequence[Sequence[float]] | np.ndarray,
    target_pts_m: Sequence[Sequence[float]] | np.ndarray,
    *,
    weights: Optional[Sequence[float] | np.ndarray] = None,
    allow_scale: bool = False,
    collinearity_tol: float = 1e-5,
    check_coplanar_mirror: bool = True,
) -> FiducialRegistrationSE3:
    """Exact Kabsch / Umeyama `SE(3)` registration (`det(R) = +1` reflection-safe).

    Maps `source_pts_m` `(N, 3)` -> `target_pts_m` `(N, 3)` (`N >= 3`) in meters via:
        `q_i ~= scale * (R @ p_i) + t`,   `R in SO(3)`, `det(R) == +1.0`.
    """
    src = np.asarray(source_pts_m, dtype=np.float64)
    dst = np.asarray(target_pts_m, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape[1] != 3 or dst.shape != src.shape:
        raise ValueError(
            f"source_pts_m and target_pts_m must both have shape (N, 3), got {src.shape} vs {dst.shape}"
        )
    n = int(src.shape[0])
    if n < 3:
        raise ValueError(f"SE(3) fiducial registration requires at least 3 fiducials, got {n}")
    if not (np.isfinite(src).all() and np.isfinite(dst).all()):
        raise ValueError("Fiducial coordinates must be finite (no NaN or Inf)")

    if weights is None:
        w = np.full(n, 1.0 / float(n), dtype=np.float64)
    else:
        w_raw = np.asarray(weights, dtype=np.float64)
        if w_raw.shape != (n,) or not np.isfinite(w_raw).all() or bool(np.any(w_raw <= 0.0)):
            raise ValueError("weights must be finite, strictly positive, and have shape (N,)")
        w = w_raw / float(np.sum(w_raw))

    mu_src = np.sum(w[:, None] * src, axis=0)
    mu_dst = np.sum(w[:, None] * dst, axis=0)
    src_c = src - mu_src[None, :]
    dst_c = dst - mu_dst[None, :]

    sqrt_w = np.sqrt(w)[:, None]
    _, sv_src, vh_src = np.linalg.svd(sqrt_w * src_c, full_matrices=False)
    _, sv_dst, vh_dst = np.linalg.svd(sqrt_w * dst_c, full_matrices=False)

    if float(sv_src[0]) <= 1e-11 or float(sv_src[1]) <= float(collinearity_tol) * float(sv_src[0]):
        raise ValueError("Source fiducials are coincident or collinear; SE(3) roll is unobservable")
    if float(sv_dst[0]) <= 1e-11 or float(sv_dst[1]) <= float(collinearity_tol) * float(sv_dst[0]):
        raise ValueError("Target fiducials are coincident or collinear; SE(3) roll is unobservable")

    coplanar_src = bool(float(sv_src[2]) <= 1e-5 * float(sv_src[0]))
    coplanar_dst = bool(float(sv_dst[2]) <= 1e-5 * float(sv_dst[0]))

    # Weighted cross-covariance Sigma_QP = sum_i w_i (q_i - mu_Q)(p_i - mu_P)^T
    sigma_qp = (w[:, None] * dst_c).T @ src_c
    U, s_vals, Vt = np.linalg.svd(sigma_qp, full_matrices=True)

    raw_det = float(np.linalg.det(U) * np.linalg.det(Vt))
    d_sign = 1.0 if raw_det >= 0.0 else -1.0
    S_diag = np.array([1.0, 1.0, d_sign], dtype=np.float64)
    R = (U * S_diag[None, :]) @ Vt

    det_r = float(np.linalg.det(R))
    if det_r < 0.0:
        # Numerical safeguard ensuring strict SO(3) membership
        S_diag[2] *= -1.0
        R = (U * S_diag[None, :]) @ Vt
        det_r = float(np.linalg.det(R))

    # Detect improper reflection:
    # 1) Full 3D non-coplanar fiducials: raw orthogonal Procrustes had det(U @ Vt) < 0 with non-zero s_3
    reflection_3d = bool((not coplanar_src) and raw_det < 0.0 and float(s_vals[2]) > 1e-8 * float(s_vals[0]))

    # 2) Coplanar deck fiducials (e.g., z=0 SBS slot markers): an in-plane 2D mirror flip (x, -y, 0)
    #    has s_3 == 0, so 3D SO(3) represents it as a 180-deg flip Rx(pi) inverting +z_deck -> -z_robot!
    reflection_coplanar = False
    if check_coplanar_mirror and coplanar_src and coplanar_dst:
        # Check orientation preservation in the 2D fiducial tangent plane spanned by (v1, v2)
        v1_s, v2_s = vh_src[0], vh_src[1]
        n_s = np.cross(v1_s, v2_s)
        if abs(float(n_s[2])) > 1e-3 and float(n_s[2]) < 0.0:
            v2_s = -v2_s
            n_s = -n_s
        n_d = _oriented_plane_normal(dst_c, vh_dst)
        # If target plane is also horizontal-ish (|n_d_z| > 0.5) and R flips n_s opposite to n_d,
        # the 2D fiducial pattern was mirrored!
        if float(np.dot(R @ n_s, n_d)) < 0.0:
            reflection_coplanar = True

    reflection_detected = bool(reflection_3d or reflection_coplanar)

    if allow_scale:
        var_src = float(np.sum(w * np.sum(src_c * src_c, axis=1)))
        scale = float(np.sum(s_vals * S_diag)) / max(var_src, 1e-18)
    else:
        scale = 1.0

    t_m = mu_dst - scale * (R @ mu_src)
    T_mat = np.eye(4, dtype=np.float64)
    T_mat[:3, :3] = scale * R
    T_mat[:3, 3] = t_m

    pred_m = scale * (src @ R.T) + t_m[None, :]
    diff_mm = (pred_m - dst) * 1000.0
    res_3d_mm = np.linalg.norm(diff_mm, axis=1)
    res_xy_mm = np.linalg.norm(diff_mm[:, :2], axis=1)
    rms_mm = float(math.sqrt(float(np.sum(w * (res_3d_mm * res_3d_mm)))))
    max_mm = float(np.max(res_3d_mm))
    deck_tilt_deg = math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0))))

    return FiducialRegistrationSE3(
        rotation=R,
        translation_m=t_m,
        scale=scale,
        homogeneous_matrix=T_mat,
        det_rotation=det_r,
        raw_procrustes_det=raw_det,
        reflection_detected=reflection_detected,
        coplanar_source=coplanar_src,
        deck_tilt_deg=deck_tilt_deg,
        n_fiducials=n,
        in_sample_residuals_mm=res_3d_mm,
        in_sample_xy_residuals_mm=res_xy_mm,
        rms_error_mm=rms_mm,
        max_error_mm=max_mm,
    )


@dataclass(frozen=True)
class ConformalPoseResidualGate:
    """Leave-One-Fiducial-Out (`LOO`) conformal prediction pose residual summary in millimeters."""

    n_fiducials: int
    alpha_requested: float
    effective_alpha: float
    finite_sample_clamped: bool
    loo_residuals_3d_mm: np.ndarray  # (N,)
    loo_residuals_xy_mm: np.ndarray  # (N,)
    q_conformal_3d_mm: float
    q_conformal_xy_mm: float
    worst_fiducial_index: int


def _three_point_loo_residuals_mm(
    src_m: np.ndarray,
    dst_m: np.ndarray,
    reg_full: FiducialRegistrationSE3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-attenuation out-of-sample residual score for minimal `N = 3` fiducial triangles.

    Combines:
    1. Exact linearized `SE(3)` block-hat jackknife residual `(I_3 - P_ii)^+ e_i`,
    2. Exact `SE(3)`-invariant pairwise Euclidean chord-length discrepancy across both incident edges,
    3. Zero-leakage 2-point + deck-normal triad refit when the 3-point registration is near-horizontal.
    """
    R = reg_full.rotation
    t = reg_full.translation_m
    pred_m = (src_m @ R.T) + t[None, :]
    e_m = pred_m - dst_m  # (3, 3)

    mu_src = np.mean(src_m, axis=0)
    r_rot = (src_m - mu_src[None, :]) @ R.T  # (3, 3)

    # Build 9x6 linearized SE(3) Jacobian J_i = [I_3, -[R (p_i - mu_P)]_x]
    J_blocks = np.zeros((3, 3, 6), dtype=np.float64)
    for i in range(3):
        J_blocks[i, :, :3] = np.eye(3, dtype=np.float64)
        J_blocks[i, :, 3:] = -skew3(r_rot[i])
    J_full = J_blocks.reshape(9, 6)
    H_pinv = np.linalg.pinv(J_full.T @ J_full, rcond=1e-10)

    loo_3d_mm = np.zeros(3, dtype=np.float64)
    loo_xy_mm = np.zeros(3, dtype=np.float64)
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for i in range(3):
        Ji = J_blocks[i]
        P_ii = Ji @ H_pinv @ Ji.T
        M_ii = np.eye(3, dtype=np.float64) - P_ii
        # Pseudo-inverse amplification of non-null residual modes
        e_jack_m = np.linalg.pinv(M_ii, rcond=1e-6) @ e_m[i]
        jack_3d_mm = float(np.linalg.norm(e_jack_m)) * 1000.0
        jack_xy_mm = float(np.linalg.norm(e_jack_m[:2])) * 1000.0

        # Exact SE(3)-invariant triangle chord discrepancy on incident edges (i, j) and (i, k)
        others = [j for j in range(3) if j != i]
        j, k = others[0], others[1]
        d_src_ij = float(np.linalg.norm(src_m[i] - src_m[j]))
        d_dst_ij = float(np.linalg.norm(dst_m[i] - dst_m[j]))
        d_src_ik = float(np.linalg.norm(src_m[i] - src_m[k]))
        d_dst_ik = float(np.linalg.norm(dst_m[i] - dst_m[k]))
        chord_err_mm = max(abs(d_dst_ij - d_src_ij), abs(d_dst_ik - d_src_ik)) * 1000.0

        # Zero-leakage 2-point + horizontal-normal SE(3) refit when nominal & target chords lie in XY plane
        triad_3d_mm = 0.0
        triad_xy_mm = 0.0
        dp_s = src_m[k] - src_m[j]
        dp_d = dst_m[k] - dst_m[j]
        if (
            reg_full.deck_tilt_deg <= 1.0
            and abs(float(dp_s[2])) <= 1e-4
            and abs(float(dp_d[2])) <= 2e-3
            and float(np.linalg.norm(dp_s[:2])) > 1e-4
            and float(np.linalg.norm(dp_d[:2])) > 1e-4
        ):
            u1_s = dp_s / float(np.linalg.norm(dp_s))
            u3_s = ez - float(np.dot(ez, u1_s)) * u1_s
            u3_s /= float(np.linalg.norm(u3_s))
            u2_s = np.cross(u3_s, u1_s)
            F_s = np.column_stack([u1_s, u2_s, u3_s])

            u1_d = dp_d / float(np.linalg.norm(dp_d))
            u3_d = ez - float(np.dot(ez, u1_d)) * u1_d
            u3_d /= float(np.linalg.norm(u3_d))
            u2_d = np.cross(u3_d, u1_d)
            F_d = np.column_stack([u1_d, u2_d, u3_d])

            R_2pt = F_d @ F_s.T
            t_2pt = 0.5 * (dst_m[j] + dst_m[k]) - R_2pt @ (0.5 * (src_m[j] + src_m[k]))
            err_2pt_mm = (R_2pt @ src_m[i] + t_2pt - dst_m[i]) * 1000.0
            triad_3d_mm = float(np.linalg.norm(err_2pt_mm))
            triad_xy_mm = float(np.linalg.norm(err_2pt_mm[:2]))

        loo_3d_mm[i] = max(
            float(reg_full.in_sample_residuals_mm[i]),
            jack_3d_mm,
            chord_err_mm,
            triad_3d_mm,
        )
        loo_xy_mm[i] = max(
            float(reg_full.in_sample_xy_residuals_mm[i]),
            jack_xy_mm,
            chord_err_mm,
            triad_xy_mm,
        )

    return loo_3d_mm, loo_xy_mm


def compute_loo_conformal_residual(
    source_pts_m: Sequence[Sequence[float]] | np.ndarray,
    target_pts_m: Sequence[Sequence[float]] | np.ndarray,
    *,
    alpha: float = 0.10,
    allow_scale: bool = False,
    collinearity_tol: float = 1e-5,
) -> Tuple[FiducialRegistrationSE3, ConformalPoseResidualGate]:
    """Fit `SE(3)` registration and compute Leave-One-Fiducial-Out (`LOO`) conformal residual bounds."""
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"Conformal miscoverage alpha must be in (0, 1), got {alpha}")
    src = np.asarray(source_pts_m, dtype=np.float64)
    dst = np.asarray(target_pts_m, dtype=np.float64)

    reg_full = kabsch_umeyama_se3(
        src,
        dst,
        allow_scale=allow_scale,
        collinearity_tol=collinearity_tol,
    )
    n = reg_full.n_fiducials

    if n == 3:
        loo_3d_mm, loo_xy_mm = _three_point_loo_residuals_mm(src, dst, reg_full)
    else:
        loo_3d_mm = np.zeros(n, dtype=np.float64)
        loo_xy_mm = np.zeros(n, dtype=np.float64)
        idx_all = np.arange(n)
        for i in range(n):
            mask = idx_all != i
            try:
                sub_reg = kabsch_umeyama_se3(
                    src[mask],
                    dst[mask],
                    allow_scale=allow_scale,
                    collinearity_tol=collinearity_tol,
                )
            except ValueError:
                # Fail-closed if removing fiducial i leaves remaining fiducials collinear
                loo_3d_mm[i] = math.inf
                loo_xy_mm[i] = math.inf
                continue

            if sub_reg.reflection_detected:
                loo_3d_mm[i] = math.inf
                loo_xy_mm[i] = math.inf
                continue

            pred_i_m = sub_reg.transform_points_m(src[i])
            diff_i_mm = (pred_i_m - dst[i]) * 1000.0
            loo_3d_mm[i] = float(np.linalg.norm(diff_i_mm))
            loo_xy_mm[i] = float(np.linalg.norm(diff_i_mm[:2]))

    # Finite-sample conformal order statistic: rank = ceil((N + 1) * (1 - alpha))
    raw_rank = int(math.ceil(float(n + 1) * (1.0 - float(alpha))))
    if raw_rank <= n:
        finite_clamped = False
        eff_alpha = float(alpha)
        s3d = np.sort(loo_3d_mm)
        sxy = np.sort(loo_xy_mm)
        q_3d = float(s3d[raw_rank - 1])
        q_xy = float(sxy[raw_rank - 1])
    else:
        # Small-N touch-off regime (e.g. N=3..8 with alpha=0.05..0.10):
        # report exact achievable miscoverage floor 1/(N+1) and conservative sqrt(1 + 1/N) worst-LOO bound
        finite_clamped = True
        eff_alpha = max(float(alpha), 1.0 / float(n + 1))
        inflation = math.sqrt(1.0 + 1.0 / float(n))
        q_3d = float(np.max(loo_3d_mm)) * inflation
        q_xy = float(np.max(loo_xy_mm)) * inflation

    worst_idx = int(np.argmax(loo_3d_mm)) if np.isfinite(loo_3d_mm).all() else int(np.argmax(~np.isfinite(loo_3d_mm)))
    gate = ConformalPoseResidualGate(
        n_fiducials=n,
        alpha_requested=float(alpha),
        effective_alpha=eff_alpha,
        finite_sample_clamped=finite_clamped,
        loo_residuals_3d_mm=loo_3d_mm,
        loo_residuals_xy_mm=loo_xy_mm,
        q_conformal_3d_mm=q_3d,
        q_conformal_xy_mm=q_xy,
        worst_fiducial_index=worst_idx,
    )
    return reg_full, gate


@dataclass(frozen=True)
class BentTipRunoutEstimate:
    """3D local tool-frame pipette tip runout reconstructed from two-angle optical measurements."""

    eccentricity_tool_mm: Tuple[float, float, float]  # (e_x, e_y, e_z) in tool frame (mm)
    spindle_center_xy_mm: Tuple[float, float]
    radial_runout_mm: float
    runout_azimuth_rad: float
    estimated_bend_angle_rad: float
    optical_fit_residual_mm: float
    sensor_sigma_mm: float
    tip_length_mm: float

    def plunge_rim_sweep_mm(self, plunge_depth_mm: float = 0.0) -> float:
        """Uncompensatable lateral shaft sweep `d_plunge * tan(theta_bend)` across well rim during plunge."""
        if plunge_depth_mm <= 0.0:
            return 0.0
        return float(plunge_depth_mm) * math.tan(self.estimated_bend_angle_rad)

    def residual_uncertainty_mm(
        self,
        *,
        compensated: bool = True,
        plunge_depth_mm: float = 0.0,
    ) -> float:
        """Remaining radial tip-apex + shaft-rim uncertainty (mm) before or after optical compensation."""
        rim_sweep = self.plunge_rim_sweep_mm(plunge_depth_mm)
        if not compensated:
            return float(self.radial_runout_mm + self.sensor_sigma_mm + rim_sweep)
        return float(self.optical_fit_residual_mm + self.sensor_sigma_mm + rim_sweep)


class BentTipOpticalRunoutCompensator:
    """Two-angle optical bent-tip runout estimator and feedforward `SE(3)` flange compensator."""

    def __init__(self, estimate: BentTipRunoutEstimate) -> None:
        self.estimate = estimate
        self._ecc_tool_m = np.asarray(estimate.eccentricity_tool_mm, dtype=np.float64) / 1000.0

    @classmethod
    def from_wrist_rotations(
        cls,
        yaw_angles_rad: Sequence[float] | np.ndarray,
        measured_apex_xy_mm: Sequence[Sequence[float]] | np.ndarray,
        *,
        tip_length_mm: float = 58.0,
        sensor_sigma_mm: float = 0.015,
    ) -> "BentTipOpticalRunoutCompensator":
        """Reconstruct `(e_x, e_y, e_z)` from `M >= 2` spindle yaw angles `psi_k` above an optical sensor.

        Solves `m(psi_k) = c_spindle + R_z(psi_k) @ e_xy_tool` in closed form / linear least squares,
        cancelling static camera-to-spindle center offset `c_spindle` without requiring prior zeroing.
        """
        psis = np.asarray(yaw_angles_rad, dtype=np.float64)
        meas = np.asarray(measured_apex_xy_mm, dtype=np.float64)
        if psis.ndim != 1 or psis.size < 2:
            raise ValueError(f"At least 2 wrist yaw angles are required, got shape {psis.shape}")
        if meas.shape != (psis.size, 2):
            raise ValueError(f"measured_apex_xy_mm must have shape ({psis.size}, 2), got {meas.shape}")
        if not (np.isfinite(psis).all() and np.isfinite(meas).all()):
            raise ValueError("Optical tip measurements and yaw angles must be finite")
        if tip_length_mm <= 0.0 or sensor_sigma_mm < 0.0:
            raise ValueError("tip_length_mm must be > 0 and sensor_sigma_mm >= 0")

        # Verify angular diversity: max_{i,j} |sin((psi_i - psi_j)/2)| > 1e-3
        diff_mat = psis[:, None] - psis[None, :]
        max_chord = float(np.max(np.abs(np.sin(0.5 * diff_mat))))
        if max_chord <= 1e-3:
            raise ValueError("Two-angle optical runout requires distinct non-degenerate spindle yaw angles")

        m = psis.size
        A = np.zeros((2 * m, 4), dtype=np.float64)
        b = meas.reshape(2 * m)
        for k in range(m):
            c, s = math.cos(float(psis[k])), math.sin(float(psis[k]))
            A[2 * k, :] = [1.0, 0.0, c, -s]
            A[2 * k + 1, :] = [0.0, 1.0, s, c]

        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy, ex, ey = (float(v) for v in sol)
        pred = (A @ sol).reshape(m, 2)
        fit_res_mm = float(np.max(np.linalg.norm(pred - meas, axis=1))) if m >= 3 else 0.0

        r_mm = math.hypot(ex, ey)
        az_rad = math.atan2(ey, ex)
        # Second-order inextensible cantilever foreshortening along -z_tool (hence +z_tool shift is +r^2/(2L))
        # In PoseSE3 convention, tip apex at nominal is p_flange - L * z_tool; bending shortens reach by r^2/(2L),
        # meaning actual tip in tool frame has delta_z_tool = +r^2 / (2 * L_tip) relative to nominal apex!
        ez = (r_mm * r_mm) / (2.0 * float(tip_length_mm))
        bend_ang = math.asin(min(0.99, r_mm / float(tip_length_mm)))

        return cls(
            BentTipRunoutEstimate(
                eccentricity_tool_mm=(ex, ey, ez),
                spindle_center_xy_mm=(cx, cy),
                radial_runout_mm=r_mm,
                runout_azimuth_rad=az_rad,
                estimated_bend_angle_rad=bend_ang,
                optical_fit_residual_mm=fit_res_mm,
                sensor_sigma_mm=float(sensor_sigma_mm),
                tip_length_mm=float(tip_length_mm),
            )
        )

    @classmethod
    def from_two_angle_side_views(
        cls,
        view_azimuths_rad: Sequence[float] | np.ndarray,
        lateral_offsets_mm: Sequence[float] | np.ndarray,
        *,
        projected_bend_angles_rad: Optional[Sequence[float] | np.ndarray] = None,
        tip_length_mm: float = 58.0,
        sensor_sigma_mm: float = 0.015,
    ) -> "BentTipOpticalRunoutCompensator":
        """Reconstruct `(e_x, e_y, e_z)` from `M >= 2` side-silhouette optical camera azimuths `beta_k`.

        At optical ray azimuth `beta_k`, the orthographic image lateral axis `u_k = (-sin(beta_k), cos(beta_k))`
        observes `y_k = u_k . e_xy_tool` (e.g. `beta = (0, pi/2)` observes `(e_y, -e_x)`).
        """
        betas = np.asarray(view_azimuths_rad, dtype=np.float64)
        offs = np.asarray(lateral_offsets_mm, dtype=np.float64)
        if betas.ndim != 1 or betas.size < 2 or offs.shape != betas.shape:
            raise ValueError("view_azimuths_rad and lateral_offsets_mm must be 1D arrays of length >= 2")
        if not (np.isfinite(betas).all() and np.isfinite(offs).all()):
            raise ValueError("Side-view azimuths and lateral offsets must be finite")
        if tip_length_mm <= 0.0 or sensor_sigma_mm < 0.0:
            raise ValueError("tip_length_mm must be > 0 and sensor_sigma_mm >= 0")

        U = np.column_stack([-np.sin(betas), np.cos(betas)])
        _, sv, _ = np.linalg.svd(U, full_matrices=False)
        if float(sv[1]) <= 1e-3 * max(1.0, float(sv[0])):
            raise ValueError("Side-view optical camera azimuths are parallel/antiparallel (sin(dbeta) ~ 0)")

        e_xy, _, _, _ = np.linalg.lstsq(U, offs, rcond=None)
        ex, ey = float(e_xy[0]), float(e_xy[1])
        fit_res_mm = float(np.max(np.abs(U @ e_xy - offs))) if betas.size >= 3 else 0.0

        r_mm = math.hypot(ex, ey)
        az_rad = math.atan2(ey, ex)
        ez = (r_mm * r_mm) / (2.0 * float(tip_length_mm))

        if projected_bend_angles_rad is not None:
            angs = np.asarray(projected_bend_angles_rad, dtype=np.float64)
            if angs.shape != betas.shape or not np.isfinite(angs).all():
                raise ValueError("projected_bend_angles_rad must match view_azimuths_rad and be finite")
            th_vec, _, _, _ = np.linalg.lstsq(U, angs, rcond=None)
            bend_ang = float(np.linalg.norm(th_vec))
        else:
            bend_ang = math.asin(min(0.99, r_mm / float(tip_length_mm)))

        return cls(
            BentTipRunoutEstimate(
                eccentricity_tool_mm=(ex, ey, ez),
                spindle_center_xy_mm=(0.0, 0.0),
                radial_runout_mm=r_mm,
                runout_azimuth_rad=az_rad,
                estimated_bend_angle_rad=bend_ang,
                optical_fit_residual_mm=fit_res_mm,
                sensor_sigma_mm=float(sensor_sigma_mm),
                tip_length_mm=float(tip_length_mm),
            )
        )

    def tip_deflection_world_m(self, tool_rotation: np.ndarray) -> np.ndarray:
        """World-frame tip apex displacement `R_tool @ e_tool` (meters) induced by bent-tip runout."""
        R = np.asarray(tool_rotation, dtype=np.float64)
        if R.shape != (3, 3):
            raise ValueError(f"Expected (3, 3) rotation matrix, got {R.shape}")
        return R @ self._ecc_tool_m

    def compensate_pose_se3(self, target_tip_pose: PoseSE3) -> PoseSE3:
        """Shift commanded `PoseSE3` by `-R_tool @ e_tool` so the physical bent tip lands on `target_tip_pose.xyz`."""
        R_tool = target_tip_pose.rotation_matrix()
        delta_w = R_tool @ self._ecc_tool_m
        p_comp = np.asarray(target_tip_pose.xyz, dtype=np.float64) - delta_w
        return PoseSE3(xyz=(float(p_comp[0]), float(p_comp[1]), float(p_comp[2])), rpy=target_tip_pose.rpy)


@dataclass(frozen=True)
class CalibrationSafetyDecision:
    """Hardware pre-motion calibration + tip-runout safety verdict (`CALIBRATED_READY` vs `SAFE_HOLD`)."""

    status: CalibrationStatus
    safe_to_execute: bool
    halt_reason: Optional[str]
    clearance_mm: float
    r_tip_mm: float
    q_conformal_mm: float
    residual_runout_mm: float
    raw_conformal_margin_mm: float  # exact: clearance_mm - r_tip_mm - q_conformal_mm
    effective_margin_mm: float  # exact: clearance_mm - r_tip_mm - q_conformal_mm - residual_runout_mm
    registration: Optional[FiducialRegistrationSE3]
    conformal_gate: Optional[ConformalPoseResidualGate]
    tip_runout: Optional[BentTipRunoutEstimate]


class DeckCalibrationGuard:
    """Verified camera/deck `SE(3)` calibration + optical tip-runout guard with automatic `SAFE_HOLD`."""

    def __init__(
        self,
        decision: CalibrationSafetyDecision,
        compensator: Optional[BentTipOpticalRunoutCompensator] = None,
    ) -> None:
        self.decision = decision
        self.compensator = compensator

    @property
    def status(self) -> CalibrationStatus:
        return self.decision.status

    @property
    def is_safe_hold(self) -> bool:
        return self.decision.status == "SAFE_HOLD"

    def map_deck_point_to_robot_pose(
        self,
        deck_xyz_m: Sequence[float] | np.ndarray,
        *,
        tool_rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        apply_tip_compensation: bool = True,
        allow_unsafe_preview: bool = False,
    ) -> PoseSE3:
        """Transform a nominal deck target `(x, y, z)` (m) into a calibrated & runout-compensated robot `PoseSE3`."""
        if self.is_safe_hold and not allow_unsafe_preview:
            raise RuntimeError(
                f"SAFE_HOLD active ({self.decision.halt_reason}): refusing robot motion command"
            )
        if self.decision.registration is None:
            raise RuntimeError("SAFE_HOLD active: no valid SE(3) registration available")

        pt = np.asarray(deck_xyz_m, dtype=np.float64)
        if pt.shape != (3,) or not np.isfinite(pt).all():
            raise ValueError(f"deck_xyz_m must be 3 finite floats, got {deck_xyz_m!r}")

        p_robot = self.decision.registration.transform_points_m(pt)
        pose = PoseSE3(xyz=(float(p_robot[0]), float(p_robot[1]), float(p_robot[2])), rpy=tool_rpy)
        if apply_tip_compensation and self.compensator is not None:
            pose = self.compensator.compensate_pose_se3(pose)
        return pose

    def map_plate_well_to_robot_pose(
        self,
        plate: PlateGeometry | str,
        well: str,
        *,
        z_offset_above_bottom_m: float = 0.002,
        tool_rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        apply_tip_compensation: bool = True,
    ) -> PoseSE3:
        """Resolve a named labware well (`A1..P24`) in deck space and return calibrated robot `PoseSE3`."""
        geom = STEPBOT_LABWARE_CATALOG[plate] if isinstance(plate, str) else plate
        xy = geom.well_xy(well)
        z_m = float(geom.z_bottom_m) + float(z_offset_above_bottom_m)
        return self.map_deck_point_to_robot_pose(
            (float(xy[0]), float(xy[1]), z_m),
            tool_rpy=tool_rpy,
            apply_tip_compensation=apply_tip_compensation,
        )


def calibrate_deck_fiducials(
    source_fiducials_m: Sequence[Sequence[float]] | np.ndarray,
    target_fiducials_m: Sequence[Sequence[float]] | np.ndarray,
    *,
    clearance_mm: float = WELL_RADIUS_384_MM,
    r_tip_mm: float = 0.45,
    alpha: float = 0.10,
    tip_compensator: Optional[BentTipOpticalRunoutCompensator] = None,
    apply_tip_compensation: bool = True,
    plunge_depth_mm: float = 0.0,
    max_deck_tilt_deg: float = 10.0,
    max_compensatable_runout_mm: float = 1.60,
    use_xy_conformal: bool = False,
) -> DeckCalibrationGuard:
    """Calibrate camera/deck -> robot `SE(3)` transform and enforce conformal well-clearance `SAFE_HOLD`.

    Automatically transitions to `SAFE_HOLD` whenever:
        `clearance_mm - r_tip_mm - q_conformal <= 0`
    (or `clearance_mm - r_tip_mm - q_conformal - residual_runout_mm <= 0` when tip runout is present),
    or under mirrored fiducials (`reflection_detected`), collinear fiducials, `NaN`/`Inf`, or excessive tilt.
    """
    if not (math.isfinite(clearance_mm) and math.isfinite(r_tip_mm) and clearance_mm > 0.0 and r_tip_mm >= 0.0):
        return DeckCalibrationGuard(
            CalibrationSafetyDecision(
                status="SAFE_HOLD",
                safe_to_execute=False,
                halt_reason="INVALID_CLEARANCE_OR_TIP_RADIUS",
                clearance_mm=float(clearance_mm) if math.isfinite(clearance_mm) else 0.0,
                r_tip_mm=float(r_tip_mm) if math.isfinite(r_tip_mm) else 0.0,
                q_conformal_mm=math.inf,
                residual_runout_mm=0.0,
                raw_conformal_margin_mm=-math.inf,
                effective_margin_mm=-math.inf,
                registration=None,
                conformal_gate=None,
                tip_runout=(None if tip_compensator is None else tip_compensator.estimate),
            ),
            compensator=tip_compensator,
        )

    try:
        reg, gate = compute_loo_conformal_residual(
            source_fiducials_m,
            target_fiducials_m,
            alpha=alpha,
        )
    except ValueError as exc:
        return DeckCalibrationGuard(
            CalibrationSafetyDecision(
                status="SAFE_HOLD",
                safe_to_execute=False,
                halt_reason=f"FIDUCIALS_DEGENERATE_OR_INVALID: {exc}",
                clearance_mm=float(clearance_mm),
                r_tip_mm=float(r_tip_mm),
                q_conformal_mm=math.inf,
                residual_runout_mm=0.0,
                raw_conformal_margin_mm=-math.inf,
                effective_margin_mm=-math.inf,
                registration=None,
                conformal_gate=None,
                tip_runout=(None if tip_compensator is None else tip_compensator.estimate),
            ),
            compensator=tip_compensator,
        )

    q_conf_mm = float(gate.q_conformal_xy_mm if use_xy_conformal else gate.q_conformal_3d_mm)
    tip_est = None if tip_compensator is None else tip_compensator.estimate
    res_runout_mm = (
        0.0
        if tip_est is None
        else tip_est.residual_uncertainty_mm(
            compensated=apply_tip_compensation,
            plunge_depth_mm=plunge_depth_mm,
        )
    )

    raw_margin_mm = float(clearance_mm) - float(r_tip_mm) - q_conf_mm
    eff_margin_mm = raw_margin_mm - res_runout_mm

    halt_reason: Optional[str] = None
    if reg.reflection_detected:
        halt_reason = "MIRRORED_FIDUCIAL_REFLECTION_DETECTED"
    elif reg.deck_tilt_deg > float(max_deck_tilt_deg):
        halt_reason = (
            f"DECK_TILT_EXCEEDS_LIMIT: {reg.deck_tilt_deg:.2f} deg > {float(max_deck_tilt_deg):.2f} deg"
        )
    elif tip_est is not None and tip_est.radial_runout_mm > float(max_compensatable_runout_mm):
        halt_reason = (
            f"BENT_TIP_RUNOUT_EXCEEDS_LIMIT: {tip_est.radial_runout_mm:.3f} mm > "
            f"{float(max_compensatable_runout_mm):.3f} mm"
        )
    elif not math.isfinite(raw_margin_mm) or raw_margin_mm <= 0.0:
        halt_reason = (
            f"CALIBRATION_RESIDUAL_EXCEEDS_WELL_CLEARANCE: "
            f"clearance_mm ({clearance_mm:.3f}) - r_tip_mm ({r_tip_mm:.3f}) - "
            f"q_conformal_mm ({q_conf_mm:.3f}) = {raw_margin_mm:.3f} mm <= 0"
        )
    elif not math.isfinite(eff_margin_mm) or eff_margin_mm <= 0.0:
        halt_reason = (
            f"COMBINED_CALIBRATION_AND_TIP_RUNOUT_EXCEEDS_CLEARANCE: "
            f"effective_margin_mm = {eff_margin_mm:.3f} mm <= 0"
        )

    status: CalibrationStatus = "SAFE_HOLD" if halt_reason is not None else "CALIBRATED_READY"
    return DeckCalibrationGuard(
        CalibrationSafetyDecision(
            status=status,
            safe_to_execute=(status == "CALIBRATED_READY"),
            halt_reason=halt_reason,
            clearance_mm=float(clearance_mm),
            r_tip_mm=float(r_tip_mm),
            q_conformal_mm=q_conf_mm,
            residual_runout_mm=res_runout_mm,
            raw_conformal_margin_mm=raw_margin_mm,
            effective_margin_mm=eff_margin_mm,
            registration=reg,
            conformal_gate=gate,
            tip_runout=tip_est,
        ),
        compensator=(tip_compensator if apply_tip_compensation else None),
    )


__all__ = [
    "BentTipOpticalRunoutCompensator",
    "BentTipRunoutEstimate",
    "CalibrationSafetyDecision",
    "CalibrationStatus",
    "ConformalPoseResidualGate",
    "DeckCalibrationGuard",
    "FiducialRegistrationSE3",
    "WELL_RADIUS_384_MM",
    "WELL_RADIUS_96_MM",
    "calibrate_deck_fiducials",
    "compute_loo_conformal_residual",
    "kabsch_umeyama_se3",
]
