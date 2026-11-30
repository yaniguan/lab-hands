"""Batched vectorized NumPy & PyTorch (`CPU` / `CUDA`) SE(3), swept-collision, TOPP-RA & slosh kernel.

Eliminates per-waypoint and per-well Python loops when planning and verifying whole-plate (`B = 96`
or `B = 384`) robotic well-transfer trajectories across 6-DoF `UR5eArm`, 7-DoF `PandaArm`, and
4-DoF `OpentronsFlexGantry`:

1. **Batched `SE(3)` PoE Kinematics & Multi-Pose DLS IK (`batch_fk_se3_tensor`, `batch_dls_ik_se3`)**:
   - Branchless Rodrigues screw exponentials, world link-capsule transforms, analytical World
     Jacobians, and parallel Levenberg-Marquardt DLS inverse kinematics across `[B, D]` tensors.
2. **Batched 3D Capsule-vs-AABB & Self-Collision Swept Verifier (`batch_min_clearance_se3_tensor`,
   `batch_in_collision_se3_tensor`, `batch_edge_free_se3_tensor`)**:
   - Exact 15-candidate piecewise-quadratic 3D segment-AABB distance + 3D Liang-Barsky Minkowski
     broadphase + `LabHandsLean` Jacobian Lipschitz swept-chord certification with `100%` parity
     against scalar `min_clearance_se3`, `in_collision_se3`, and `edge_free_se3`.
3. **Batched `C3` Corner-Blended TOPP-RA / Minimum-Jerk + `ZV`/`ZVD`/`EI` Input Shaping**:
   - Vectorizes reachability controllable-set LPs, raised-cosine jerk filtering, and positive
     impulse input shaping across `[B, T, D]` in a single pass.
4. **Fused `@torch.jit.script` / SIMD Nonlinear Bessel Spherical-Pendulum Slosh Evaluator
   (`batch_simulate_bessel_slosh_tensor`)**:
   - Integrates coupled 2D nonlinear spherical-pendulum / Bessel `(1, 1)` slosh dynamics across
     `B * K_wells` (`e.g. 384 * 5 = 1,920`) well channels simultaneously with `100%` parity against
     scalar `simulate_nonlinear_bessel_slosh`.
5. **Single-Pass Whole-Plate Planner (`plan_batch_to_wells`)**:
   - Plans and certifies `B = 96` or `384` collision-free, slosh-bounded trajectories in one batched
     pass, with optional `DeckCalibrationGuard` hardware `SAFE_HOLD` gating.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .calibration import DeckCalibrationGuard
from .collision import (
    DEFAULT_SCENE_3D,
    BenchScene3D,
    batch_in_collision_se3,
    batch_min_clearance_se3,
    edge_free_se3,
    in_collision_se3,
    kinematic_sweep_bound_se3,
    path_min_clearance_se3,
)
from .kinematics import PoseSE3
from .kinematics_se3 import (
    DEFAULT_UR5E,
    GRAVITY_M_S2,
    OpentronsFlexGantry,
    SerialChainSE3,
    skew3,
)
from .labware import DEFAULT_PLATE_96, PlateGeometry, get_plate_geometry
from .planner import rrt_connect_se3, shortcut_se3
from .slosh_dynamics import (
    LABWARE_SLOSH_SPECS,
    LIQUID_CATALOG,
    InputShaper,
    LiquidPhysicalSpec,
    NonlinearSloshEval,
    ShaperKind,
    compute_bessel_slosh_omega,
    compute_viscous_slosh_damping,
    design_input_shaper,
    shape_toppra_trajectory,
    simulate_nonlinear_bessel_slosh,
)
from .toppra import parameterize_toppra
from .trajectory import MIN_GRAVITY_SLOSH_BOND_NUMBER, slosh_bond_number

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - fallback when torch is absent in minimal CI
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

BackendName = Literal["auto", "torch", "numpy"]
ProfileKind = Literal["toppra", "min_jerk"]


def resolve_tensor_backend(
    backend: BackendName = "auto",
    device: Optional[str] = None,
) -> Tuple[Literal["torch", "numpy"], str]:
    """Resolve active tensor backend `('torch' | 'numpy', device_str)`."""
    if backend == "numpy":
        return "numpy", "cpu"
    if backend == "torch":
        if not HAS_TORCH:
            raise RuntimeError("backend='torch' requested, but PyTorch is not installed")
        eff_dev = ("cuda" if torch.cuda.is_available() else "cpu") if device is None else str(device)
        return "torch", eff_dev
    if HAS_TORCH:
        if device is not None:
            return "torch", str(device)
        return "torch", ("cuda" if torch.cuda.is_available() else "cpu")
    return "numpy", "cpu"


# ---------------------------------------------------------------------------
# PyTorch Cached Arm Constants & TorchScript Fused Kernels
# ---------------------------------------------------------------------------

_ARM_TORCH_CACHE: Dict[Tuple[int, str, str], Dict[str, Any]] = {}


def _torch_dtype(dtype_name: str):
    assert HAS_TORCH
    return torch.float32 if dtype_name == "float32" else torch.float64


def _get_arm_torch_tensors(arm: SerialChainSE3, device_str: str, dtype_name: str) -> Dict[str, Any]:
    assert HAS_TORCH
    key = (id(arm), device_str, dtype_name)
    cached = _ARM_TORCH_CACHE.get(key)
    if cached is not None and np.allclose(
        cached["home_np"], arm.home_matrix, atol=1e-15
    ):
        return cached

    dt = _torch_dtype(dtype_name)
    dev = torch.device(device_str)
    bundle: Dict[str, Any] = {
        "home_np": arm.home_matrix.copy(),
        "dof": arm.dof,
        "q_lower": torch.as_tensor(arm.q_lower, dtype=dt, device=dev),
        "q_upper": torch.as_tensor(arm.q_upper, dtype=dt, device=dev),
        "q_mid": torch.as_tensor(arm.q_mid, dtype=dt, device=dev),
        "q_span": torch.as_tensor(arm.q_span, dtype=dt, device=dev),
        "base_transform": torch.as_tensor(arm.base_transform, dtype=dt, device=dev),
        "home_matrix": torch.as_tensor(arm.home_matrix, dtype=dt, device=dev),
        "home_joint_frames": torch.as_tensor(arm._home_joint_frames_arr, dtype=dt, device=dev),
        "screw_axes_space": torch.as_tensor(arm.screw_axes_space, dtype=dt, device=dev),
        "screw_w_scale": torch.as_tensor(arm._screw_w_scale, dtype=dt, device=dev),
        "screw_v_eff": torch.as_tensor(arm._screw_v_eff, dtype=dt, device=dev),
        "screw_K": torch.as_tensor(arm._screw_K, dtype=dt, device=dev),
        "screw_K2": torch.as_tensor(arm._screw_K2, dtype=dt, device=dev),
        "screw_Kv": torch.as_tensor(arm._screw_Kv, dtype=dt, device=dev),
        "screw_K2v": torch.as_tensor(arm._screw_K2v, dtype=dt, device=dev),
        "eye3_dof": torch.as_tensor(arm._eye3_dof, dtype=dt, device=dev),
        "cap_frame_idx": torch.as_tensor(arm._cap_frame_idx, dtype=torch.long, device=dev),
        "cap_p0": torch.as_tensor(arm._cap_p0, dtype=dt, device=dev),
        "cap_p1": torch.as_tensor(arm._cap_p1, dtype=dt, device=dev),
        "cap_radii": torch.as_tensor(arm._cap_radii, dtype=dt, device=dev),
        "self_pairs_base": torch.as_tensor(arm._self_pairs_base, dtype=torch.long, device=dev),
        "self_pairs_tip": torch.as_tensor(arm._self_pairs_with_tip, dtype=torch.long, device=dev),
    }
    _ARM_TORCH_CACHE[key] = bundle
    return bundle


if HAS_TORCH:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)

        @torch.jit.script
        def _rk4_bessel_slosh_torch(
            ax_inv: torch.Tensor,
            ay_inv: torch.Tensor,
            ge_inv: torch.Tensor,
            h_vec: torch.Tensor,
            motion_steps: torch.Tensor,
            end_steps: torch.Tensor,
            n_sub: int,
            two_zw: float,
            nl_coeff: float,
            well_radius_m: float,
            aspect_r_over_h: float,
            surf_scale: float,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """TorchScript-compiled 4-stage RK4 nonlinear spherical-pendulum / Bessel (1,1) integrator."""
            tx = torch.zeros_like(h_vec)
            ty = torch.zeros_like(h_vec)
            wx = torch.zeros_like(h_vec)
            wy = torch.zeros_like(h_vec)

            peak_ch = torch.zeros_like(h_vec)
            ring_ch = torch.zeros_like(h_vec)
            z_h = torch.zeros_like(h_vec)
            n_total = ax_inv.size(0)

            for step_i in range(n_total):
                live = step_i < end_steps
                h_eff = torch.where(live, h_vec, z_h)
                half_h = 0.5 * h_eff
                sixth_h = h_eff / 6.0
                ax_l = ax_inv[step_i]
                ay_l = ay_inv[step_i]
                ge_l = ge_inv[step_i]

                for _ in range(n_sub):
                    # Stage 1
                    ctx1 = torch.cos(tx)
                    stx1 = torch.sin(tx)
                    cty1 = torch.cos(ty)
                    sty1 = torch.sin(ty)
                    scty1 = torch.clamp_min(cty1, 0.25)
                    r2_1 = tx * tx + ty * ty
                    k1_tx = wx
                    k1_ty = wy
                    k1_wx = (
                        2.0 * wx * wy * sty1
                        - two_zw * wx * scty1
                        - ge_l * stx1
                        - ax_l * ctx1
                        - nl_coeff * r2_1 * tx
                    ) / scty1
                    k1_wy = (
                        -(wx * wx) * sty1 * cty1
                        - two_zw * wy
                        - ge_l * ctx1 * sty1
                        - ay_l * cty1
                        + ax_l * stx1 * sty1
                        - nl_coeff * r2_1 * ty
                    )

                    # Stage 2
                    tx2 = tx + half_h * k1_tx
                    ty2 = ty + half_h * k1_ty
                    wx2 = wx + half_h * k1_wx
                    wy2 = wy + half_h * k1_wy
                    ctx2 = torch.cos(tx2)
                    stx2 = torch.sin(tx2)
                    cty2 = torch.cos(ty2)
                    sty2 = torch.sin(ty2)
                    scty2 = torch.clamp_min(cty2, 0.25)
                    r2_2 = tx2 * tx2 + ty2 * ty2
                    k2_tx = wx2
                    k2_ty = wy2
                    k2_wx = (
                        2.0 * wx2 * wy2 * sty2
                        - two_zw * wx2 * scty2
                        - ge_l * stx2
                        - ax_l * ctx2
                        - nl_coeff * r2_2 * tx2
                    ) / scty2
                    k2_wy = (
                        -(wx2 * wx2) * sty2 * cty2
                        - two_zw * wy2
                        - ge_l * ctx2 * sty2
                        - ay_l * cty2
                        + ax_l * stx2 * sty2
                        - nl_coeff * r2_2 * ty2
                    )

                    # Stage 3
                    tx3 = tx + half_h * k2_tx
                    ty3 = ty + half_h * k2_ty
                    wx3 = wx + half_h * k2_wx
                    wy3 = wy + half_h * k2_wy
                    ctx3 = torch.cos(tx3)
                    stx3 = torch.sin(tx3)
                    cty3 = torch.cos(ty3)
                    sty3 = torch.sin(ty3)
                    scty3 = torch.clamp_min(cty3, 0.25)
                    r2_3 = tx3 * tx3 + ty3 * ty3
                    k3_tx = wx3
                    k3_ty = wy3
                    k3_wx = (
                        2.0 * wx3 * wy3 * sty3
                        - two_zw * wx3 * scty3
                        - ge_l * stx3
                        - ax_l * ctx3
                        - nl_coeff * r2_3 * tx3
                    ) / scty3
                    k3_wy = (
                        -(wx3 * wx3) * sty3 * cty3
                        - two_zw * wy3
                        - ge_l * ctx3 * sty3
                        - ay_l * cty3
                        + ax_l * stx3 * sty3
                        - nl_coeff * r2_3 * ty3
                    )

                    # Stage 4
                    tx4 = tx + h_eff * k3_tx
                    ty4 = ty + h_eff * k3_ty
                    wx4 = wx + h_eff * k3_wx
                    wy4 = wy + h_eff * k3_wy
                    ctx4 = torch.cos(tx4)
                    stx4 = torch.sin(tx4)
                    cty4 = torch.cos(ty4)
                    sty4 = torch.sin(ty4)
                    scty4 = torch.clamp_min(cty4, 0.25)
                    r2_4 = tx4 * tx4 + ty4 * ty4
                    k4_tx = wx4
                    k4_ty = wy4
                    k4_wx = (
                        2.0 * wx4 * wy4 * sty4
                        - two_zw * wx4 * scty4
                        - ge_l * stx4
                        - ax_l * ctx4
                        - nl_coeff * r2_4 * tx4
                    ) / scty4
                    k4_wy = (
                        -(wx4 * wx4) * sty4 * cty4
                        - two_zw * wy4
                        - ge_l * ctx4 * sty4
                        - ay_l * cty4
                        + ax_l * stx4 * sty4
                        - nl_coeff * r2_4 * ty4
                    )

                    tx = torch.clamp(tx + sixth_h * (k1_tx + 2.0 * k2_tx + 2.0 * k3_tx + k4_tx), -1.28, 1.28)
                    ty = torch.clamp(ty + sixth_h * (k1_ty + 2.0 * k2_ty + 2.0 * k3_ty + k4_ty), -1.28, 1.28)
                    wx = wx + sixth_h * (k1_wx + 2.0 * k2_wx + 2.0 * k3_wx + k4_wx)
                    wy = wy + sixth_h * (k1_wy + 2.0 * k2_wy + 2.0 * k3_wy + k4_wy)

                cos_t = torch.clamp_min(torch.cos(tx) * torch.cos(ty), 0.20)
                tan_t = torch.sqrt(torch.clamp_min(1.0 - cos_t * cos_t, 0.0)) / cos_t
                eta_w = well_radius_m * tan_t * (1.0 + 0.22 * aspect_r_over_h * tan_t) * surf_scale
                peak_ch = torch.where(live, torch.maximum(peak_ch, eta_w), peak_ch)
                ring_ch = torch.where(live & (step_i >= motion_steps), torch.maximum(ring_ch, eta_w), ring_ch)

            return peak_ch, ring_ch


# ---------------------------------------------------------------------------
# PyTorch Tensor Kinematics & Collision Kernels
# ---------------------------------------------------------------------------


def _screw_exponentials_torch(qs_2d: "torch.Tensor", bundle: Dict[str, Any]) -> "torch.Tensor":
    ang = qs_2d * bundle["screw_w_scale"].unsqueeze(0)
    s = torch.sin(ang)
    c = torch.cos(ang)
    one_m_c = 1.0 - c
    ang_m_s = ang - s

    n_pts = qs_2d.size(0)
    dof = int(bundle["dof"])
    T_all = torch.zeros((n_pts, dof, 4, 4), dtype=qs_2d.dtype, device=qs_2d.device)
    T_all[:, :, 3, 3] = 1.0
    T_all[:, :, :3, :3] = (
        bundle["eye3_dof"].unsqueeze(0)
        + s.unsqueeze(-1).unsqueeze(-1) * bundle["screw_K"].unsqueeze(0)
        + one_m_c.unsqueeze(-1).unsqueeze(-1) * bundle["screw_K2"].unsqueeze(0)
    )
    T_all[:, :, :3, 3] = (
        ang.unsqueeze(-1) * bundle["screw_v_eff"].unsqueeze(0)
        + one_m_c.unsqueeze(-1) * bundle["screw_Kv"].unsqueeze(0)
        + ang_m_s.unsqueeze(-1) * bundle["screw_K2v"].unsqueeze(0)
    )
    return T_all


def _joint_frames_world_torch(qs_2d: "torch.Tensor", bundle: Dict[str, Any]) -> "torch.Tensor":
    n_pts = qs_2d.size(0)
    dof = int(bundle["dof"])
    frames = torch.empty((n_pts, dof + 2, 4, 4), dtype=qs_2d.dtype, device=qs_2d.device)
    frames[:, 0] = bundle["base_transform"]
    T_exp = _screw_exponentials_torch(qs_2d, bundle)
    prefix = T_exp[:, 0]
    home_jf = bundle["home_joint_frames"]
    frames[:, 1] = torch.matmul(prefix, home_jf[0])
    for i in range(1, dof):
        prefix = torch.matmul(prefix, T_exp[:, i])
        frames[:, i + 1] = torch.matmul(prefix, home_jf[i])
    frames[:, dof + 1] = torch.matmul(prefix, bundle["home_matrix"])
    return frames


def _link_capsules_torch(
    qs_2d: "torch.Tensor",
    bundle: Dict[str, Any],
    attached_tip_length_m: float,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    has_tip = float(attached_tip_length_m) > 1e-6
    base_radii = bundle["cap_radii"]
    if has_tip:
        tip_r = torch.tensor([0.0035], dtype=qs_2d.dtype, device=qs_2d.device)
        radii = torch.cat([base_radii, tip_r], dim=0)
    else:
        radii = base_radii

    n_pts = qs_2d.size(0)
    n_caps = radii.size(0)
    if n_pts == 0 or n_caps == 0:
        z = torch.zeros((n_pts, n_caps, 3), dtype=qs_2d.dtype, device=qs_2d.device)
        return z, z.clone(), radii

    frames = _joint_frames_world_torch(qs_2d, bundle)
    cap_idx = bundle["cap_frame_idx"]
    if cap_idx.numel() > 0:
        F_c = frames[:, cap_idx]
        R_c = F_c[:, :, :3, :3]
        t_c = F_c[:, :, :3, 3]
        p0 = t_c + torch.einsum("nlij,lj->nli", R_c, bundle["cap_p0"])
        p1 = t_c + torch.einsum("nlij,lj->nli", R_c, bundle["cap_p1"])
    else:
        p0 = torch.zeros((n_pts, 0, 3), dtype=qs_2d.dtype, device=qs_2d.device)
        p1 = torch.zeros((n_pts, 0, 3), dtype=qs_2d.dtype, device=qs_2d.device)

    if has_tip:
        T_ee = frames[:, -1]
        p_flange = T_ee[:, :3, 3]
        z_tool = T_ee[:, :3, 2]
        p_tip = p_flange - float(attached_tip_length_m) * z_tool
        p0 = torch.cat([p0, p_flange.unsqueeze(1)], dim=1)
        p1 = torch.cat([p1, p_tip.unsqueeze(1)], dim=1)

    return p0, p1, radii


def _segment_aabb_distance_3d_torch(
    p0: "torch.Tensor",
    p1: "torch.Tensor",
    boxes_3d: "torch.Tensor",
) -> "torch.Tensor":
    """Exact 15-candidate piecewise-quadratic 3D segment-vs-AABB distance in PyTorch."""
    if boxes_3d.size(0) == 0:
        return torch.full(p0.shape[:-1] + (0,), float("inf"), dtype=p0.dtype, device=p0.device)

    d = p1 - p0
    bmin = boxes_3d[:, :3]
    bmax = boxes_3d[:, 3:]

    a_e = p0.unsqueeze(-2)  # (..., 1, 3)
    d_e = d.unsqueeze(-2)  # (..., 1, 3)

    valid_d = torch.abs(d_e) > 1e-15
    safe_d = torch.where(valid_d, d_e, torch.ones_like(d_e))
    u_lo = torch.clamp(torch.where(valid_d, (bmin - a_e) / safe_d, torch.zeros_like(safe_d)), 0.0, 1.0)
    u_hi = torch.clamp(torch.where(valid_d, (bmax - a_e) / safe_d, torch.zeros_like(safe_d)), 0.0, 1.0)

    z_pad = torch.zeros(u_lo.shape[:-1] + (1,), dtype=p0.dtype, device=p0.device)
    o_pad = torch.ones(u_lo.shape[:-1] + (1,), dtype=p0.dtype, device=p0.device)
    u_breaks, _ = torch.sort(torch.cat([z_pad, o_pad, u_lo, u_hi], dim=-1), dim=-1)  # (..., M, 8)

    ua = u_breaks[..., :-1]
    ub = u_breaks[..., 1:]
    um = 0.5 * (ua + ub)

    pm = a_e.unsqueeze(-2) + um.unsqueeze(-1) * d_e.unsqueeze(-2)  # (..., M, 7, 3)
    bmin_i = bmin.unsqueeze(1)  # (M, 1, 3)
    bmax_i = bmax.unsqueeze(1)  # (M, 1, 3)

    below = pm < bmin_i
    above = pm > bmax_i
    active = below | above

    r0 = torch.where(
        below,
        a_e.unsqueeze(-2) - bmin_i,
        torch.where(above, a_e.unsqueeze(-2) - bmax_i, torch.zeros_like(pm)),
    )
    dc = torch.where(active, d_e.unsqueeze(-2), torch.zeros_like(pm))

    A = torch.sum(dc * dc, dim=-1)
    B = torch.sum(dc * r0, dim=-1)
    u_vert = torch.where(A > 1e-28, -B / torch.clamp_min(A, 1e-28), um)
    u_vert = torch.clamp(u_vert, ua, ub)

    u_cands = torch.cat([u_breaks, u_vert], dim=-1)  # (..., M, 15)
    pts = a_e.unsqueeze(-2) + u_cands.unsqueeze(-1) * d_e.unsqueeze(-2)  # (..., M, 15, 3)
    delta = torch.clamp_min(torch.maximum(bmin_i - pts, pts - bmax_i), 0.0)
    d2 = torch.sum(delta * delta, dim=-1)
    return torch.sqrt(torch.amin(d2, dim=-1))


def _segment_segment_distance_3d_torch(
    p1: "torch.Tensor",
    q1: "torch.Tensor",
    p2: "torch.Tensor",
    q2: "torch.Tensor",
) -> "torch.Tensor":
    """Exact 3D closed segment-to-segment distance in PyTorch matching `batch_segment_segment_distance_3d`."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2

    a = torch.sum(d1 * d1, dim=-1)
    e = torch.sum(d2 * d2, dim=-1)
    f = torch.sum(d2 * r, dim=-1)
    c = torch.sum(d1 * r, dim=-1)
    b = torch.sum(d1 * d2, dim=-1)

    a_deg = a <= 1e-18
    e_deg = e <= 1e-18
    safe_a = torch.where(a_deg, torch.ones_like(a), a)
    safe_e = torch.where(e_deg, torch.ones_like(e), e)

    denom = a * e - b * b
    safe_denom = torch.where(denom > 1e-18, denom, torch.ones_like(denom))
    s_gen = torch.where(
        denom > 1e-18,
        torch.clamp((b * f - c * e) / safe_denom, 0.0, 1.0),
        torch.zeros_like(denom),
    )
    t_gen = (b * s_gen + f) / safe_e

    s_t0 = torch.clamp(-c / safe_a, 0.0, 1.0)
    s_t1 = torch.clamp((b - c) / safe_a, 0.0, 1.0)
    s_gen = torch.where(t_gen < 0.0, s_t0, torch.where(t_gen > 1.0, s_t1, s_gen))
    t_gen = torch.clamp(t_gen, 0.0, 1.0)

    z = torch.zeros_like(a)
    s = torch.where(a_deg, z, torch.where(e_deg, s_t0, s_gen))
    t = torch.where(
        a_deg & e_deg,
        z,
        torch.where(a_deg, torch.clamp(f / safe_e, 0.0, 1.0), torch.where(e_deg, z, t_gen)),
    )

    closest = (p1 + s.unsqueeze(-1) * d1) - (p2 + t.unsqueeze(-1) * d2)
    return torch.sqrt(torch.sum(closest * closest, dim=-1))


def _liang_barsky_hit_3d_torch(
    p0: "torch.Tensor",
    p1: "torch.Tensor",
    boxes_3d: "torch.Tensor",
    pad: "torch.Tensor",
) -> "torch.Tensor":
    bmin = boxes_3d.unsqueeze(0).unsqueeze(0)[:, :, :, :3] - pad.unsqueeze(-1)
    bmax = boxes_3d.unsqueeze(0).unsqueeze(0)[:, :, :, 3:] + pad.unsqueeze(-1)
    a = p0.unsqueeze(2)
    d = (p1 - p0).unsqueeze(2)

    zero_d = torch.abs(d) <= 1e-18
    safe_d = torch.where(zero_d, torch.ones_like(d), d)
    t1 = (bmin - a) / safe_d
    t2 = (bmax - a) / safe_d
    inside = (a >= bmin) & (a <= bmax)

    neg_inf = torch.full_like(t1, -float("inf"))
    pos_inf = torch.full_like(t1, float("inf"))
    two_t = torch.full_like(t1, 2.0)
    neg_one = torch.full_like(t1, -1.0)

    tmin_c = torch.where(zero_d, torch.where(inside, neg_inf, two_t), torch.minimum(t1, t2))
    tmax_c = torch.where(zero_d, torch.where(inside, pos_inf, neg_one), torch.maximum(t1, t2))

    tmin = torch.clamp_min(torch.amax(tmin_c, dim=-1), 0.0)
    tmax = torch.clamp_max(torch.amin(tmax_c, dim=-1), 1.0)
    return tmin <= tmax


# ---------------------------------------------------------------------------
# Public Batched Tensor Kinematics, Collision & Slosh APIs
# ---------------------------------------------------------------------------


def batch_fk_se3_tensor(
    qs: Sequence[Sequence[float]] | np.ndarray,
    arm: SerialChainSE3 = DEFAULT_UR5E,
    *,
    backend: BackendName = "auto",
    device: Optional[str] = None,
    dtype: str = "float64",
) -> np.ndarray:
    """Batched Product-of-Exponentials `SE(3)` forward kinematics `(..., D) -> (..., 4, 4)`."""
    bk, dev = resolve_tensor_backend(backend, device)
    arr = np.asarray(qs, dtype=np.float64)
    if bk == "numpy":
        return arm.batch_fk_poe(arr)

    dt = _torch_dtype(dtype)
    bundle = _get_arm_torch_tensors(arm, dev, dtype)
    lead = arr.shape[:-1]
    flat = torch.as_tensor(arr.reshape(-1, arm.dof), dtype=dt, device=torch.device(dev))
    if flat.size(0) == 0:
        return np.zeros(lead + (4, 4), dtype=np.float64)
    T_exp = _screw_exponentials_torch(flat, bundle)
    prefix = T_exp[:, 0]
    for i in range(1, arm.dof):
        prefix = torch.matmul(prefix, T_exp[:, i])
    out = torch.matmul(prefix, bundle["home_matrix"])
    return out.detach().cpu().numpy().astype(np.float64).reshape(lead + (4, 4))


def batch_min_clearance_se3_tensor(
    qs: Sequence[Sequence[float]] | np.ndarray,
    arm: SerialChainSE3 = DEFAULT_UR5E,
    scene_3d: BenchScene3D = DEFAULT_SCENE_3D,
    *,
    attached_tip_length_m: Optional[float] = None,
    check_self_collision: bool = True,
    backend: BackendName = "auto",
    device: Optional[str] = None,
    dtype: str = "float64",
) -> np.ndarray:
    """Batched 3D multi-link capsule-vs-AABB & self-collision clearance `(...,)` in meters."""
    bk, dev = resolve_tensor_backend(backend, device)
    if bk == "numpy":
        return batch_min_clearance_se3(
            qs,
            arm,
            scene_3d=scene_3d,
            attached_tip_length_m=attached_tip_length_m,
            check_self_collision=check_self_collision,
        )

    eff_tip = (
        float(scene_3d.attached_tip_length_m)
        if attached_tip_length_m is None
        else float(attached_tip_length_m)
    )
    arr = np.asarray(qs, dtype=np.float64)
    lead = arr.shape[:-1]
    dt = _torch_dtype(dtype)
    t_dev = torch.device(dev)
    bundle = _get_arm_torch_tensors(arm, dev, dtype)
    flat = torch.as_tensor(arr.reshape(-1, arm.dof), dtype=dt, device=t_dev)
    n_pts = flat.size(0)
    if n_pts == 0:
        return np.empty(lead, dtype=np.float64)

    p0s, p1s, radii = _link_capsules_torch(flat, bundle, eff_tip)
    best = torch.full((n_pts,), float("inf"), dtype=dt, device=t_dev)
    boxes_np = scene_3d.obstacle_array_3d
    n_caps = p0s.size(1)

    if boxes_np.shape[0] > 0 and n_caps > 0:
        boxes_t = torch.as_tensor(boxes_np, dtype=dt, device=t_dev)
        dist = _segment_aabb_distance_3d_torch(p0s, p1s, boxes_t)
        cl_all = torch.clamp_min(dist - radii.view(1, -1, 1), 0.0)
        if scene_3d.include_table_slab and boxes_np.shape[0] >= 1:
            cl_all[:, 0, -1] = float("inf")
        best = torch.minimum(best, torch.amin(cl_all, dim=(-2, -1)))

    if check_self_collision and n_caps >= 3:
        pairs = bundle["self_pairs_tip"] if eff_tip > 1e-6 else bundle["self_pairs_base"]
        if pairs.size(0) > 0:
            ia = pairs[:, 0]
            ib = pairs[:, 1]
            d_seg = _segment_segment_distance_3d_torch(p0s[:, ia], p1s[:, ia], p0s[:, ib], p1s[:, ib])
            r_sum = (radii[ia] + radii[ib]).unsqueeze(0)
            cl_self = torch.clamp_min(d_seg - r_sum, 0.0)
            best = torch.minimum(best, torch.amin(cl_self, dim=-1))

    return best.detach().cpu().numpy().astype(np.float64).reshape(lead)


def batch_in_collision_se3_tensor(
    qs: Sequence[Sequence[float]] | np.ndarray,
    arm: SerialChainSE3 = DEFAULT_UR5E,
    scene_3d: BenchScene3D = DEFAULT_SCENE_3D,
    *,
    margin_m: Optional[float | np.ndarray] = None,
    attached_tip_length_m: Optional[float] = None,
    backend: BackendName = "auto",
    device: Optional[str] = None,
    dtype: str = "float64",
) -> np.ndarray:
    """Batched 3D SE(3) collision check `(...,)` supporting scalar or per-sample `margin_m`."""
    bk, dev = resolve_tensor_backend(backend, device)
    eff_tip = (
        float(scene_3d.attached_tip_length_m)
        if attached_tip_length_m is None
        else float(attached_tip_length_m)
    )
    arr = np.asarray(qs, dtype=np.float64)
    lead = arr.shape[:-1]
    n_pts = int(arr.reshape(-1, arm.dof).shape[0])
    if n_pts == 0:
        return np.empty(lead, dtype=bool)

    if margin_m is None or np.ndim(margin_m) == 0:
        scal_margin = float(scene_3d.margin_m if margin_m is None else margin_m)
        if bk == "numpy":
            return batch_in_collision_se3(
                arr, arm, scene_3d=scene_3d, margin_m=scal_margin, attached_tip_length_m=eff_tip
            )
        margin_vec_np = None
    else:
        scal_margin = 0.0
        margin_vec_np = np.broadcast_to(np.asarray(margin_m, dtype=np.float64), lead).reshape(-1).copy()
        if bk == "numpy":
            in_lim = arm.batch_within_joint_limits(arr.reshape(-1, arm.dof))
            cl = batch_min_clearance_se3(
                arr.reshape(-1, arm.dof), arm, scene_3d=scene_3d, attached_tip_length_m=eff_tip
            )
            return ((~in_lim) | (cl <= margin_vec_np)).reshape(lead)

    dt = _torch_dtype(dtype)
    t_dev = torch.device(dev)
    bundle = _get_arm_torch_tensors(arm, dev, dtype)
    flat = torch.as_tensor(arr.reshape(-1, arm.dof), dtype=dt, device=t_dev)

    finite = torch.all(torch.isfinite(flat), dim=-1)
    in_lim = finite & torch.all(flat >= bundle["q_lower"] - 1e-9, dim=-1) & torch.all(
        flat <= bundle["q_upper"] + 1e-9, dim=-1
    )
    coll = ~in_lim
    valid_idx = torch.nonzero(in_lim, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return coll.detach().cpu().numpy().reshape(lead)

    q_val = flat[valid_idx]
    if margin_vec_np is None:
        m_val = torch.full((valid_idx.numel(),), scal_margin, dtype=dt, device=t_dev)
    else:
        m_all = torch.as_tensor(margin_vec_np, dtype=dt, device=t_dev)
        m_val = m_all[valid_idx]

    p0s, p1s, radii = _link_capsules_torch(q_val, bundle, eff_tip)
    n_caps = p0s.size(1)
    val_coll = torch.zeros((valid_idx.numel(),), dtype=torch.bool, device=t_dev)

    if n_caps >= 3:
        pairs = bundle["self_pairs_tip"] if eff_tip > 1e-6 else bundle["self_pairs_base"]
        if pairs.size(0) > 0:
            ia = pairs[:, 0]
            ib = pairs[:, 1]
            d_seg = _segment_segment_distance_3d_torch(p0s[:, ia], p1s[:, ia], p0s[:, ib], p1s[:, ib])
            r_sum = (radii[ia] + radii[ib]).unsqueeze(0)
            cl_self = torch.clamp_min(d_seg - r_sum, 0.0)
            val_coll = val_coll | (torch.amin(cl_self, dim=-1) <= m_val)

    boxes_np = scene_3d.obstacle_array_3d
    rem_mask = ~val_coll
    if boxes_np.shape[0] > 0 and n_caps > 0 and bool(torch.any(rem_mask).item()):
        boxes_t = torch.as_tensor(boxes_np, dtype=dt, device=t_dev)
        rem_idx = torch.nonzero(rem_mask, as_tuple=False).squeeze(-1)
        p0_r = p0s[rem_idx]
        p1_r = p1s[rem_idx]
        m_r = m_val[rem_idx]
        pad = radii.view(1, -1, 1) + m_r.view(-1, 1, 1) + 1e-6
        broad = _liang_barsky_hit_3d_torch(p0_r, p1_r, boxes_t, pad)
        if scene_3d.include_table_slab and boxes_np.shape[0] >= 1:
            broad[:, 0, -1] = False
        any_broad = torch.any(broad.view(broad.size(0), -1), dim=-1)
        if bool(torch.any(any_broad).item()):
            b_idx = torch.nonzero(any_broad, as_tuple=False).squeeze(-1)
            dist = _segment_aabb_distance_3d_torch(p0_r[b_idx], p1_r[b_idx], boxes_t)
            cl_narrow = torch.clamp_min(dist - radii.view(1, -1, 1), 0.0)
            if scene_3d.include_table_slab and boxes_np.shape[0] >= 1:
                cl_narrow[:, 0, -1] = float("inf")
            hit_narrow = torch.amin(cl_narrow, dim=(-2, -1)) <= m_r[b_idx]
            val_coll[rem_idx[b_idx]] = hit_narrow

    coll[valid_idx] = val_coll
    return coll.detach().cpu().numpy().reshape(lead)


def _batch_kinematic_sweep_bound_se3(
    q_starts: np.ndarray,
    q_goals: np.ndarray,
    arm: SerialChainSE3,
    attached_tip_length_m: float = 0.0,
) -> np.ndarray:
    """Vectorized Jacobian Lipschitz upper bound `(E,)` matching `kinematic_sweep_bound_se3`."""
    dq = np.abs(q_goals - q_starts)
    base_levers = (0.86, 0.86, 0.46, 0.16, 0.12, 0.04, 0.03)
    weights = np.zeros(arm.dof, dtype=np.float64)
    for i, kind in enumerate(arm.joint_kinds):
        if kind == "prismatic":
            weights[i] = 1.0
        else:
            lev = base_levers[i] if i < len(base_levers) else 0.10
            weights[i] = lev + float(attached_tip_length_m)
    return dq @ weights


def batch_edge_free_se3_tensor(
    q_starts: Sequence[Sequence[float]] | np.ndarray,
    q_goals: Sequence[Sequence[float]] | np.ndarray,
    arm: SerialChainSE3 = DEFAULT_UR5E,
    scene_3d: BenchScene3D = DEFAULT_SCENE_3D,
    *,
    max_sweep_step_m: float = 0.040,
    margin_m: Optional[float] = None,
    attached_tip_length_m: Optional[float] = None,
    backend: BackendName = "auto",
    device: Optional[str] = None,
    dtype: str = "float64",
) -> np.ndarray:
    """Simultaneously certify `[E, D]` joint-space chords via Lipschitz swept-segment tensor checks."""
    a_all = np.asarray(q_starts, dtype=np.float64)
    b_all = np.asarray(q_goals, dtype=np.float64)
    if a_all.ndim == 1:
        a_all = a_all[None, :]
        b_all = b_all[None, :]
    n_edges = int(a_all.shape[0])
    if n_edges == 0:
        return np.empty(0, dtype=bool)

    eff_tip = (
        float(scene_3d.attached_tip_length_m)
        if attached_tip_length_m is None
        else float(attached_tip_length_m)
    )
    base_margin = float(scene_3d.margin_m if margin_m is None else margin_m)

    # 1. Endpoint collision & joint-limit check across all 2*E endpoints in one batch
    ends = np.concatenate([a_all, b_all], axis=0)
    end_coll = batch_in_collision_se3_tensor(
        ends,
        arm,
        scene_3d,
        margin_m=base_margin,
        attached_tip_length_m=eff_tip,
        backend=backend,
        device=device,
        dtype=dtype,
    )
    ok = ~(end_coll[:n_edges] | end_coll[n_edges:])
    if not bool(np.any(ok)):
        return ok

    sweeps = _batch_kinematic_sweep_bound_se3(a_all, b_all, arm, attached_tip_length_m=eff_tip)
    active = np.flatnonzero(ok & (sweeps > 1e-12))
    if active.size == 0:
        return ok

    # 2. Coarse midpoint early-reject for long chords (n > 8)
    n_samples_act = np.maximum(2, np.ceil(sweeps[active] / max_sweep_step_m).astype(np.int64) + 1)
    long_mask = n_samples_act > 8
    if bool(np.any(long_mask)):
        long_edges = active[long_mask]
        diffs_long = b_all[long_edges] - a_all[long_edges]
        q_c = np.concatenate(
            [
                a_all[long_edges] + 0.50 * diffs_long,
                a_all[long_edges] + 0.25 * diffs_long,
                a_all[long_edges] + 0.75 * diffs_long,
            ],
            axis=0,
        )
        c_coll = batch_in_collision_se3_tensor(
            q_c,
            arm,
            scene_3d,
            margin_m=base_margin,
            attached_tip_length_m=eff_tip,
            backend=backend,
            device=device,
            dtype=dtype,
        ).reshape(3, long_edges.size)
        bad_long = np.any(c_coll, axis=0)
        if bool(np.any(bad_long)):
            ok[long_edges[bad_long]] = False
            active = np.flatnonzero(ok & (sweeps > 1e-12))
            if active.size == 0:
                return ok
            n_samples_act = np.maximum(2, np.ceil(sweeps[active] / max_sweep_step_m).astype(np.int64) + 1)

    # 3. Pack exact per-edge subdivision grids into a single flat tensor pass
    offsets = np.concatenate([[0], np.cumsum(n_samples_act[:-1])])
    total_pts = int(np.sum(n_samples_act))
    local_idx = np.arange(total_pts, dtype=np.float64) - np.repeat(offsets, n_samples_act)
    denom = np.repeat((n_samples_act - 1).astype(np.float64), n_samples_act)
    s_packed = local_idx / denom
    edge_rep = np.repeat(active, n_samples_act)

    diffs_act = b_all - a_all
    qs_packed = a_all[edge_rep] + s_packed[:, None] * diffs_act[edge_rep]
    half_steps_act = 0.5 * sweeps[active] / (n_samples_act - 1).astype(np.float64)
    inflated_margins = base_margin + np.repeat(half_steps_act, n_samples_act)

    hits_inf = batch_in_collision_se3_tensor(
        qs_packed,
        arm,
        scene_3d,
        margin_m=inflated_margins,
        attached_tip_length_m=eff_tip,
        backend=backend,
        device=device,
        dtype=dtype,
    )
    if not bool(np.any(hits_inf)):
        return ok

    # Fast-reject any edge whose grid sample already breaches base_margin
    cl_flagged = batch_min_clearance_se3_tensor(
        qs_packed[hits_inf],
        arm,
        scene_3d,
        attached_tip_length_m=eff_tip,
        backend=backend,
        device=device,
        dtype=dtype,
    )
    viol_edges = np.unique(edge_rep[hits_inf][cl_flagged <= base_margin])
    if viol_edges.size > 0:
        ok[viol_edges] = False

    # 4. Parallel Lipschitz midpoint refinement across remaining narrow-band sub-intervals
    e_ids_list: List[np.ndarray] = []
    s_lo_list: List[np.ndarray] = []
    s_hi_list: List[np.ndarray] = []
    for k_idx, e_id in enumerate(active):
        if not ok[e_id]:
            continue
        st = int(offsets[k_idx])
        cnt = int(n_samples_act[k_idx])
        h_slice = hits_inf[st : st + cnt]
        if not bool(np.any(h_slice)):
            continue
        unc = h_slice[:-1] | h_slice[1:]
        s_sl = s_packed[st : st + cnt]
        e_ids_list.append(np.full(int(np.sum(unc)), e_id, dtype=np.int64))
        s_lo_list.append(s_sl[:-1][unc])
        s_hi_list.append(s_sl[1:][unc])

    if not e_ids_list:
        return ok

    seg_e = np.concatenate(e_ids_list)
    s_lo = np.concatenate(s_lo_list)
    s_hi = np.concatenate(s_hi_list)

    for _ in range(10):
        alive_seg = ok[seg_e]
        seg_e = seg_e[alive_seg]
        s_lo = s_lo[alive_seg]
        s_hi = s_hi[alive_seg]
        if seg_e.size == 0:
            return ok

        s_mid = 0.5 * (s_lo + s_hi)
        rad = 0.5 * (s_hi - s_lo) * sweeps[seg_e]
        q_mid = a_all[seg_e] + s_mid[:, None] * diffs_act[seg_e]
        cl_mid = batch_min_clearance_se3_tensor(
            q_mid,
            arm,
            scene_3d,
            attached_tip_length_m=eff_tip,
            backend=backend,
            device=device,
            dtype=dtype,
        )
        bad_mid = cl_mid <= base_margin
        if bool(np.any(bad_mid)):
            ok[np.unique(seg_e[bad_mid])] = False

        still = (~bad_mid) & ok[seg_e] & (cl_mid <= (base_margin + rad))
        if not bool(np.any(still)):
            return ok

        e_u = seg_e[still]
        lo_u = s_lo[still]
        mid_u = s_mid[still]
        hi_u = s_hi[still]
        seg_e = np.concatenate([e_u, e_u])
        s_lo = np.concatenate([lo_u, mid_u])
        s_hi = np.concatenate([mid_u, hi_u])

    # Fail-closed on any edge with unresolved Lipschitz sub-intervals after 10 bisections
    if seg_e.size > 0:
        ok[np.unique(seg_e)] = False
    return ok


def batch_multi_well_accelerations_tensor(
    qs: np.ndarray,
    qds: np.ndarray,
    qdds: np.ndarray,
    arm: SerialChainSE3 = DEFAULT_UR5E,
    *,
    well_offsets_xyz: Sequence[Tuple[float, float, float]],
    attached_tip_length_m: float = 0.0,
    backend: BackendName = "auto",
    device: Optional[str] = None,
    dtype: str = "float64",
) -> np.ndarray:
    """Evaluate `[B, T, K, 3]` (or `[T, K, 3]`) 3D plate-frame accelerations across `B` trajectories."""
    bk, dev = resolve_tensor_backend(backend, device)
    q_arr = np.asarray(qs, dtype=np.float64)
    qd_arr = np.asarray(qds, dtype=np.float64)
    qdd_arr = np.asarray(qdds, dtype=np.float64)
    offs_np = np.asarray(well_offsets_xyz, dtype=np.float64)

    single_traj = q_arr.ndim == 2
    if single_traj:
        q_arr = q_arr[None, :, :]
        qd_arr = qd_arr[None, :, :]
        qdd_arr = qdd_arr[None, :, :]

    bsz, n_t, dof = q_arr.shape
    k_wells = offs_np.shape[0]
    flat_n = bsz * n_t

    if bk == "numpy":
        dummy_t = np.zeros(flat_n, dtype=np.float64)
        out = arm.multi_well_accelerations_3d(
            dummy_t,
            q_arr.reshape(flat_n, dof),
            qd_arr.reshape(flat_n, dof),
            qdd_arr.reshape(flat_n, dof),
            well_offsets_xyz=well_offsets_xyz,
            attached_tip_length_m=attached_tip_length_m,
        ).reshape(bsz, n_t, k_wells, 3)
        return out[0] if single_traj else out

    dt = _torch_dtype(dtype)
    t_dev = torch.device(dev)
    bundle = _get_arm_torch_tensors(arm, dev, dtype)

    qf = torch.as_tensor(q_arr.reshape(flat_n, dof), dtype=dt, device=t_dev)
    qdf = torch.as_tensor(qd_arr.reshape(flat_n, dof), dtype=dt, device=t_dev)
    qddf = torch.as_tensor(qdd_arr.reshape(flat_n, dof), dtype=dt, device=t_dev)

    T_exp = _screw_exponentials_torch(qf, bundle)
    screws = bundle["screw_axes_space"]
    v_prefix = torch.zeros((flat_n, 3), dtype=dt, device=t_dev)
    w_prefix = torch.zeros((flat_n, 3), dtype=dt, device=t_dev)
    vs_dot = torch.zeros((flat_n, 3), dtype=dt, device=t_dev)
    ws_dot = torch.zeros((flat_n, 3), dtype=dt, device=t_dev)
    T_prefix = T_exp[:, 0]

    for i in range(dof):
        si_v = screws[i, :3]
        si_w = screws[i, 3:]
        if i == 0:
            v2 = si_v.unsqueeze(0).expand(flat_n, 3)
            w2 = si_w.unsqueeze(0).expand(flat_n, 3)
        else:
            R_p = T_prefix[:, :3, :3]
            p_p = T_prefix[:, :3, 3]
            w2 = torch.matmul(R_p, si_w)
            v2 = torch.matmul(R_p, si_v) + torch.linalg.cross(p_p, w2)

        qdi = qdf[:, i : i + 1]
        qddi = qddf[:, i : i + 1]
        ad_v = torch.linalg.cross(w_prefix, v2) - torch.linalg.cross(w2, v_prefix)
        ad_w = torch.linalg.cross(w_prefix, w2)

        vs_dot = vs_dot + v2 * qddi + ad_v * qdi
        ws_dot = ws_dot + w2 * qddi + ad_w * qdi
        v_prefix = v_prefix + v2 * qdi
        w_prefix = w_prefix + w2 * qdi
        if i > 0:
            T_prefix = torch.matmul(T_prefix, T_exp[:, i])

    T_ee = torch.matmul(T_prefix, bundle["home_matrix"])
    rots = T_ee[:, :3, :3]
    pos = T_ee[:, :3, 3] - float(attached_tip_length_m) * rots[:, :, 2]

    lin_vel = v_prefix + torch.linalg.cross(w_prefix, pos)
    lin_acc = vs_dot + torch.linalg.cross(ws_dot, pos) + torch.linalg.cross(w_prefix, lin_vel)

    g_world = torch.tensor([0.0, 0.0, GRAVITY_M_S2], dtype=dt, device=t_dev)
    a_body = torch.einsum("nji,nj->ni", rots, lin_acc)
    w_body = torch.einsum("nji,nj->ni", rots, w_prefix)
    al_body = torch.einsum("nji,nj->ni", rots, ws_dot)
    g_tilt = torch.einsum("nji,j->ni", rots, g_world) - g_world.unsqueeze(0)

    rw = torch.as_tensor(offs_np, dtype=dt, device=t_dev).unsqueeze(0)  # (1, K, 3)
    euler = torch.linalg.cross(al_body.unsqueeze(1), rw)
    centrif = torch.linalg.cross(w_body.unsqueeze(1), torch.linalg.cross(w_body.unsqueeze(1), rw))
    acc_out = (a_body + g_tilt).unsqueeze(1) + euler + centrif
    res = acc_out.detach().cpu().numpy().astype(np.float64).reshape(bsz, n_t, k_wells, 3)
    return res[0] if single_traj else res


def batch_simulate_bessel_slosh_tensor(
    well_accels_btk3: np.ndarray,
    dt_s: float | Sequence[float] | np.ndarray,
    *,
    well_radius_m: float,
    well_depth_m: float,
    fill_height_m: float,
    liquid: LiquidPhysicalSpec = LIQUID_CATALOG["water"],
    include_capillary_dispersion: bool = False,
    ringdown_time_s: float = 0.25,
    nonlinear_wall_stiffening: float = 0.18,
    motion_steps: Optional[Sequence[int] | np.ndarray] = None,
    backend: BackendName = "auto",
    device: Optional[str] = None,
    dtype: str = "float64",
) -> List[NonlinearSloshEval]:
    """Integrate `[B, T, K, 3]` nonlinear Bessel / spherical-pendulum slosh across `B` trajectories."""
    arr = np.asarray(well_accels_btk3, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[None, :, :, :]
    if arr.ndim != 4 or arr.shape[3] != 3:
        raise ValueError(f"Expected well_accels_btk3 of shape (B, T, K, 3), got {arr.shape}")

    bsz, n_t, k_wells, _ = arr.shape
    R = float(well_radius_m)
    H = float(well_depth_m)
    h = float(fill_height_m)
    h_free = H - h
    if h_free <= 0.0:
        raise ValueError(f"Non-positive free headspace: well_depth_m={H}, fill_height_m={h}")

    sigma_disp = liquid.surface_tension_n_m if include_capillary_dispersion else 0.0
    omega_11 = compute_bessel_slosh_omega(
        R,
        h,
        surface_tension_n_m=sigma_disp,
        density_kg_m3=liquid.density_kg_m3,
    )
    zeta, ga_num, re_s = compute_viscous_slosh_damping(
        liquid.kinematic_viscosity_m2_s,
        R,
        h,
        omega_11=omega_11,
        surface_film_factor=liquid.surface_film_factor,
    )
    L_eq = GRAVITY_M_S2 / (omega_11 * omega_11)
    bo_val = round(
        slosh_bond_number(
            R,
            surface_tension_n_m=liquid.surface_tension_n_m,
            density_kg_m3=liquid.density_kg_m3,
        ),
        4,
    )
    model_status = "IN_GRAVITY_REGIME" if bo_val >= MIN_GRAVITY_SLOSH_BOND_NUMBER else "SLOSH_MODEL_OUT_OF_RANGE"

    dt_arr = np.broadcast_to(np.asarray(dt_s, dtype=np.float64), (bsz,)).copy()
    mot_arr = (
        np.full(bsz, n_t, dtype=np.int64)
        if motion_steps is None
        else np.asarray(motion_steps, dtype=np.int64).copy()
    )

    bk, dev = resolve_tensor_backend(backend, device)
    two_zw = 2.0 * zeta * omega_11
    nl_coeff = float(nonlinear_wall_stiffening) * (omega_11 * omega_11)
    inv_L = 1.0 / L_eq
    aspect_r_over_h = min(1.5, R / max(h, 1e-4))
    surf_scale = 1.08 if liquid.surface_tension_n_m < 0.050 else 1.0

    # Group trajectories by identical n_sub (usually 1 single group across the whole plate!)
    # so h_step = dt_b / n_sub is 100% bit-exact with scalar simulate_nonlinear_bessel_slosh!
    n_sub_per_b = np.maximum(1, np.ceil(omega_11 * np.maximum(dt_arr, 1e-12) / 0.45).astype(np.int64))
    n_ring_per_b = np.maximum(12, np.ceil(ringdown_time_s / np.maximum(dt_arr, 1e-4)).astype(np.int64))

    peak_bk = np.zeros((bsz, k_wells), dtype=np.float64)
    ring_bk = np.zeros((bsz, k_wells), dtype=np.float64)

    for n_sub_val in np.unique(n_sub_per_b):
        b_idx = np.flatnonzero(n_sub_per_b == n_sub_val)
        sub_b = int(b_idx.size)
        max_total = int(np.max(mot_arr[b_idx] + n_ring_per_b[b_idx]))

        # Build padded (max_total, sub_b * K, 3) acceleration array
        a_group = np.zeros((max_total, sub_b, k_wells, 3), dtype=np.float64)
        for loc_j, glob_b in enumerate(b_idx):
            m_len = min(n_t, int(mot_arr[glob_b]))
            a_group[:m_len, loc_j, :, :] = arr[glob_b, :m_len, :, :]

        a_flat = a_group.reshape(max_total, sub_b * k_wells, 3)
        h_vec_np = np.repeat(dt_arr[b_idx] / float(n_sub_val), k_wells)
        mot_vec_np = np.repeat(mot_arr[b_idx], k_wells)
        end_vec_np = np.repeat(mot_arr[b_idx] + n_ring_per_b[b_idx], k_wells)

        if bk == "torch":
            dt_t = _torch_dtype(dtype)
            t_dev = torch.device(dev)
            ax_t = torch.as_tensor(a_flat[:, :, 0] * inv_L, dtype=dt_t, device=t_dev)
            ay_t = torch.as_tensor(a_flat[:, :, 1] * inv_L, dtype=dt_t, device=t_dev)
            ge_t = torch.as_tensor(
                np.maximum(0.1 * GRAVITY_M_S2, GRAVITY_M_S2 + a_flat[:, :, 2]) * inv_L,
                dtype=dt_t,
                device=t_dev,
            )
            h_active = torch.as_tensor(h_vec_np, dtype=dt_t, device=t_dev)
            mot_t = torch.as_tensor(mot_vec_np, dtype=torch.long, device=t_dev)
            end_t = torch.as_tensor(end_vec_np, dtype=torch.long, device=t_dev)

            p_ch, r_ch = _rk4_bessel_slosh_torch(
                ax_t,
                ay_t,
                ge_t,
                h_active,
                mot_t,
                end_t,
                int(n_sub_val),
                float(two_zw),
                float(nl_coeff),
                float(R),
                float(aspect_r_over_h),
                float(surf_scale),
            )
            peak_bk[b_idx] = p_ch.detach().cpu().numpy().astype(np.float64).reshape(sub_b, k_wells)
            ring_bk[b_idx] = r_ch.detach().cpu().numpy().astype(np.float64).reshape(sub_b, k_wells)
        else:
            # Pure vectorized NumPy SIMD fallback across all sub_b * k_wells channels
            ax_all = a_flat[:, :, 0] * inv_L
            ay_all = a_flat[:, :, 1] * inv_L
            ge_all = np.maximum(0.1 * GRAVITY_M_S2, GRAVITY_M_S2 + a_flat[:, :, 2]) * inv_L

            tot_ch = sub_b * k_wells
            tx = np.zeros(tot_ch, dtype=np.float64)
            ty = np.zeros(tot_ch, dtype=np.float64)
            wx = np.zeros(tot_ch, dtype=np.float64)
            wy = np.zeros(tot_ch, dtype=np.float64)
            p_ch_np = np.zeros(tot_ch, dtype=np.float64)
            r_ch_np = np.zeros(tot_ch, dtype=np.float64)

            for step_i in range(max_total):
                live = step_i < end_vec_np
                h_eff = np.where(live, h_vec_np, 0.0)
                half_h = 0.5 * h_eff
                sixth_h = h_eff / 6.0
                ax_l = ax_all[step_i]
                ay_l = ay_all[step_i]
                ge_l = ge_all[step_i]

                for _ in range(int(n_sub_val)):
                    def _rhs_np(txs: np.ndarray, tys: np.ndarray, wxs: np.ndarray, wys: np.ndarray):
                        ctx, stx = np.cos(txs), np.sin(txs)
                        cty, sty = np.cos(tys), np.sin(tys)
                        scty = np.maximum(0.25, cty)
                        r2 = txs * txs + tys * tys
                        ddx = (
                            2.0 * wxs * wys * sty
                            - two_zw * wxs * scty
                            - ge_l * stx
                            - ax_l * ctx
                            - nl_coeff * r2 * txs
                        ) / scty
                        ddy = (
                            -(wxs * wxs) * sty * cty
                            - two_zw * wys
                            - ge_l * ctx * sty
                            - ay_l * cty
                            + ax_l * stx * sty
                            - nl_coeff * r2 * tys
                        )
                        return wxs, wys, ddx, ddy

                    k1x, k1y, k1wx, k1wy = _rhs_np(tx, ty, wx, wy)
                    k2x, k2y, k2wx, k2wy = _rhs_np(
                        tx + half_h * k1x, ty + half_h * k1y, wx + half_h * k1wx, wy + half_h * k1wy
                    )
                    k3x, k3y, k3wx, k3wy = _rhs_np(
                        tx + half_h * k2x, ty + half_h * k2y, wx + half_h * k2wx, wy + half_h * k2wy
                    )
                    k4x, k4y, k4wx, k4wy = _rhs_np(
                        tx + h_eff * k3x, ty + h_eff * k3y, wx + h_eff * k3wx, wy + h_eff * k3wy
                    )
                    tx = np.clip(tx + sixth_h * (k1x + 2.0 * k2x + 2.0 * k3x + k4x), -1.28, 1.28)
                    ty = np.clip(ty + sixth_h * (k1y + 2.0 * k2y + 2.0 * k3y + k4y), -1.28, 1.28)
                    wx = wx + sixth_h * (k1wx + 2.0 * k2wx + 2.0 * k3wx + k4wx)
                    wy = wy + sixth_h * (k1wy + 2.0 * k2wy + 2.0 * k3wy + k4wy)

                cos_t = np.maximum(0.20, np.cos(tx) * np.cos(ty))
                tan_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t)) / cos_t
                eta_w = R * tan_t * (1.0 + 0.22 * aspect_r_over_h * tan_t) * surf_scale
                p_ch_np = np.where(live, np.maximum(p_ch_np, eta_w), p_ch_np)
                r_ch_np = np.where(live & (step_i >= mot_vec_np), np.maximum(r_ch_np, eta_w), r_ch_np)

            peak_bk[b_idx] = p_ch_np.reshape(sub_b, k_wells)
            ring_bk[b_idx] = r_ch_np.reshape(sub_b, k_wells)

    out_evals: List[NonlinearSloshEval] = []
    for b in range(bsz):
        m_len = min(n_t, int(mot_arr[b]))
        if dt_arr[b] <= 1e-12 or m_len == 0:
            out_evals.append(
                NonlinearSloshEval(
                    omega_11_rad_s=omega_11,
                    damping_ratio=zeta,
                    pendulum_length_m=L_eq,
                    galilei_number=ga_num,
                    oscillatory_reynolds=re_s,
                    free_headspace_m=h_free,
                    peak_meniscus_rise_m=0.0,
                    eta_over_headspace=0.0,
                    residual_ringdown_m=0.0,
                    spilled=False,
                    worst_well_index=0,
                    peak_well_accel_m_s2=0.0,
                    bond_number=bo_val,
                    slosh_model_status=model_status,
                )
            )
            continue

        worst_idx = int(np.argmax(peak_bk[b]))
        peak_eta = float(peak_bk[b, worst_idx])
        ring_eta = float(np.max(ring_bk[b]))
        peak_lat = float(np.max(np.linalg.norm(arr[b, :m_len, :, :2], axis=-1)))
        out_evals.append(
            NonlinearSloshEval(
                omega_11_rad_s=omega_11,
                damping_ratio=zeta,
                pendulum_length_m=L_eq,
                galilei_number=ga_num,
                oscillatory_reynolds=re_s,
                free_headspace_m=h_free,
                peak_meniscus_rise_m=peak_eta,
                eta_over_headspace=peak_eta / h_free,
                residual_ringdown_m=ring_eta,
                spilled=bool(peak_eta >= h_free),
                worst_well_index=worst_idx,
                peak_well_accel_m_s2=peak_lat,
                bond_number=bo_val,
                slosh_model_status=model_status,
            )
        )
    return out_evals


# ---------------------------------------------------------------------------
# Batched Multi-Pose SE(3) Levenberg-Marquardt DLS IK
# ---------------------------------------------------------------------------


def _batch_log_so3_np(R_mats: np.ndarray) -> np.ndarray:
    """Vectorized `SO(3) -> R^3` logarithm `(M, 3, 3) -> (M, 3)`."""
    tr = R_mats[:, 0, 0] + R_mats[:, 1, 1] + R_mats[:, 2, 2]
    cos_th = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    skew_v = 0.5 * np.stack(
        [
            R_mats[:, 2, 1] - R_mats[:, 1, 2],
            R_mats[:, 0, 2] - R_mats[:, 2, 0],
            R_mats[:, 1, 0] - R_mats[:, 0, 1],
        ],
        axis=-1,
    )
    small = cos_th > 1.0 - 1e-9
    theta = np.arccos(cos_th)
    sin_th = np.sin(theta)
    scale = np.where(small, 1.0, theta / np.maximum(sin_th, 1e-12))
    out = skew_v * scale[:, None]

    near_pi = cos_th < -1.0 + 1e-6
    if bool(np.any(near_pi)):
        from .kinematics_se3 import log_so3

        for idx in np.flatnonzero(near_pi):
            out[idx] = log_so3(R_mats[idx])
    return out


def _batch_world_jacobian_and_fk_np(
    qs: np.ndarray,
    arm: SerialChainSE3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute `(T_ee, J_world)` of shapes `(M, 4, 4)` and `(M, 6, D)` in one vectorized pass."""
    m = int(qs.shape[0])
    T_exp = arm._batch_screw_exponentials(qs)
    J_s = np.empty((m, 6, arm.dof), dtype=np.float64)
    T_prefix = T_exp[:, 0]
    J_s[:, :, 0] = arm.screw_axes_space[0][None, :]

    for i in range(1, arm.dof):
        R_p = T_prefix[:, :3, :3]
        p_p = T_prefix[:, :3, 3]
        si_v = arm.screw_axes_space[i, :3]
        si_w = arm.screw_axes_space[i, 3:]
        w_col = R_p @ si_w
        v_col = (R_p @ si_v) + np.cross(p_p, w_col)
        J_s[:, :3, i] = v_col
        J_s[:, 3:, i] = w_col
        T_prefix = T_prefix @ T_exp[:, i]

    T_ee = T_prefix @ arm.home_matrix
    p_flange = T_ee[:, :3, 3]
    J_w = J_s.copy()
    # J_w[:3] = J_s[:3] - [p_flange]_x J_s[3:] = J_s[:3] + J_s[3:] x p_flange
    J_w[:, :3, :] = J_s[:, :3, :] + np.cross(
        np.transpose(J_s[:, 3:, :], (0, 2, 1)), p_flange[:, None, :]
    ).transpose(0, 2, 1)
    return T_ee, J_w


def batch_dls_ik_se3(
    target_poses: Sequence[PoseSE3] | np.ndarray,
    arm: SerialChainSE3 = DEFAULT_UR5E,
    *,
    q_seeds: Optional[np.ndarray] = None,
    attached_tip_length_m: float = 0.0,
    scene_3d: Optional[BenchScene3D] = None,
    max_iters: int = 45,
    pos_tol_m: float = 1e-5,
    rot_tol_rad: float = 1e-4,
    damping: float = 0.025,
    backend: BackendName = "auto",
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve `[M, 4, 4]` SE(3) inverse kinematics poses in parallel, returning `(qs_out, success_mask)`."""
    if isinstance(target_poses, np.ndarray) and target_poses.ndim == 3 and target_poses.shape[1:] == (4, 4):
        T_goals_tip = target_poses.astype(np.float64, copy=True)
    else:
        T_goals_tip = np.stack([p.homogeneous_matrix() for p in target_poses], axis=0)

    m_poses = int(T_goals_tip.shape[0])
    if m_poses == 0:
        return np.zeros((0, arm.dof), dtype=np.float64), np.zeros(0, dtype=bool)

    # Closed-form fast path for 4-DoF Opentrons Flex gantry
    if isinstance(arm, OpentronsFlexGantry):
        p_flange = T_goals_tip[:, :3, 3] - np.asarray(arm.base_offset_xyz, dtype=np.float64)[None, :]
        p_flange[:, 2] += float(attached_tip_length_m)
        yaw = np.arctan2(T_goals_tip[:, 1, 0], T_goals_tip[:, 0, 0])
        q_gantry = np.column_stack([p_flange[:, 0], p_flange[:, 1], p_flange[:, 2], yaw])
        tilt_ok = np.abs(T_goals_tip[:, 2, 2] - 1.0) <= 1e-6
        lim_ok = arm.batch_within_joint_limits(q_gantry)
        ok_mask = tilt_ok & lim_ok
        if scene_3d is not None and bool(np.any(ok_mask)):
            coll = batch_in_collision_se3_tensor(
                q_gantry[ok_mask],
                arm,
                scene_3d,
                attached_tip_length_m=attached_tip_length_m,
                backend=backend,
                device=device,
            )
            ok_mask_idx = np.flatnonzero(ok_mask)
            ok_mask[ok_mask_idx[coll]] = False
        return q_gantry, ok_mask

    T_goals = T_goals_tip.copy()
    if attached_tip_length_m > 0.0:
        T_goals[:, :3, 3] += float(attached_tip_length_m) * T_goals_tip[:, :3, 2]

    seed_candidates: List[np.ndarray] = []
    if q_seeds is not None:
        seed_arr = np.broadcast_to(np.asarray(q_seeds, dtype=np.float64), (m_poses, arm.dof)).copy()
        seed_candidates.append(np.clip(seed_arr, arm.q_lower + 1e-4, arm.q_upper - 1e-4))
    seed_candidates.append(
        np.broadcast_to(np.clip(arm.home_q, arm.q_lower + 1e-4, arm.q_upper - 1e-4), (m_poses, arm.dof)).copy()
    )
    for sb in arm.ik_seed_bank:
        seed_candidates.append(
            np.broadcast_to(np.clip(sb, arm.q_lower + 1e-4, arm.q_upper - 1e-4), (m_poses, arm.dof)).copy()
        )

    qs_best = seed_candidates[0].copy()
    solved = np.zeros(m_poses, dtype=bool)
    eye6 = np.eye(6, dtype=np.float64)[None, :, :]
    eye_d = np.eye(arm.dof, dtype=np.float64)[None, :, :]

    for seed_mat in seed_candidates:
        rem = np.flatnonzero(~solved)
        if rem.size == 0:
            break
        q_cur = seed_mat[rem].copy()
        T_tgt = T_goals[rem]
        p_tgt = T_tgt[:, :3, 3]
        R_tgt = T_tgt[:, :3, :3]

        active_local = np.arange(rem.size, dtype=np.int64)
        for it in range(max_iters):
            if active_local.size == 0:
                break
            q_sub = q_cur[active_local]
            T_cur, J_w = _batch_world_jacobian_and_fk_np(q_sub, arm)
            p_cur = T_cur[:, :3, 3]
            R_cur = T_cur[:, :3, :3]

            dp = p_tgt[active_local] - p_cur
            R_rel = np.einsum("nji,njk->nik", R_cur, R_tgt[active_local])
            dw_body = _batch_log_so3_np(R_rel)
            dw_world = np.einsum("nij,nj->ni", R_cur, dw_body)
            err = np.concatenate([dp, dw_world], axis=-1)

            p_err = np.linalg.norm(dp, axis=-1)
            r_err = np.linalg.norm(dw_world, axis=-1)
            in_lim = arm.batch_within_joint_limits(q_sub, tol=1e-6)
            conv_now = (p_err <= pos_tol_m) & (r_err <= rot_tol_rad) & in_lim

            if bool(np.any(~conv_now)):
                still = np.flatnonzero(~conv_now)
                J_s = J_w[still]
                err_s = err[still]
                jjt = np.einsum("nij,nkj->nik", J_s, J_s)
                err_n2 = np.sum(err_s * err_s, axis=-1)
                lam2 = np.maximum(1e-9, np.minimum(damping * damping, 0.5 * err_n2))
                A_mat = jjt + lam2[:, None, None] * eye6
                y_vec = np.linalg.solve(A_mat, err_s[..., None])[..., 0]
                dq_task = np.einsum("nji,nj->ni", J_s, y_vec)

                max_dq = np.max(np.abs(dq_task), axis=-1)
                clamp_scale = np.where(max_dq > 0.40, 0.40 / np.maximum(max_dq, 1e-12), 1.0)
                dq = dq_task * clamp_scale[:, None]

                if arm.dof > 6 and it <= max_iters - 12:
                    J_pinv = np.einsum(
                        "nji,njk->nik",
                        J_s,
                        np.linalg.solve(jjt + 1e-8 * eye6, np.broadcast_to(eye6, jjt.shape)),
                    )
                    N_proj = eye_d - np.einsum("nij,njk->nik", J_pinv, J_s)
                    grad_lim = -0.25 * (q_sub[still] - arm.q_mid[None, :]) / (arm.q_span[None, :] ** 2)
                    dq = dq + 0.35 * np.einsum("nij,nj->ni", N_proj, grad_lim)

                q_cur[active_local[still]] = np.clip(
                    q_sub[still] + dq, arm.q_lower + 1e-6, arm.q_upper - 1e-6
                )
                active_local = active_local[still]
            else:
                break

        # Final accuracy + optional 3D collision verification on rem
        T_end = arm.batch_fk_poe(q_cur)
        dp_e = p_tgt - T_end[:, :3, 3]
        R_rel_e = np.einsum("nji,njk->nik", T_end[:, :3, :3], R_tgt)
        dw_e = np.einsum("nij,nj->ni", T_end[:, :3, :3], _batch_log_so3_np(R_rel_e))
        ok_kin = (
            (np.linalg.norm(dp_e, axis=-1) <= pos_tol_m)
            & (np.linalg.norm(dw_e, axis=-1) <= rot_tol_rad)
            & arm.batch_within_joint_limits(q_cur, tol=1e-6)
        )
        if scene_3d is not None and bool(np.any(ok_kin)):
            kin_ids = np.flatnonzero(ok_kin)
            coll_k = batch_in_collision_se3_tensor(
                q_cur[kin_ids],
                arm,
                scene_3d,
                attached_tip_length_m=attached_tip_length_m,
                backend=backend,
                device=device,
            )
            ok_kin[kin_ids[coll_k]] = False

        newly_ok = np.flatnonzero(ok_kin)
        if newly_ok.size > 0:
            qs_best[rem[newly_ok]] = q_cur[newly_ok]
            solved[rem[newly_ok]] = True

    return qs_best, solved


# ---------------------------------------------------------------------------
# Batched C3 Geometric Blending, TOPP-RA / Min-Jerk & ZV/ZVD/EI Input Shaping
# ---------------------------------------------------------------------------


def _batch_eval_c3_4wp_paths(
    waypoints_bwd: np.ndarray,
    radii_bw: np.ndarray,
    u_eval_bt: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized C3 6th-order symmetric corner-blended evaluation for `[B, W, D]` paths.

    Accepts normalized arc coordinate `u_eval_bt` in `[0, 1]` of shape `(B, T)` (or `(1, T)`)
    and returns `(s_total_b, q, qp, qpp, qppp)` where derivatives are w.r.t. true arc parameter `s = s_total * u`!
    """
    bsz, w_pts, dof = waypoints_bwd.shape
    m_segs = w_pts - 1
    seg_vecs = waypoints_bwd[:, 1:, :] - waypoints_bwd[:, :-1, :]  # (B, M, D)
    seg_lens = np.linalg.norm(seg_vecs, axis=-1)  # (B, M)
    tangents = seg_vecs / np.maximum(seg_lens[:, :, None], 1e-12)  # (B, M, D)

    # Piece table per trajectory b: alternating line_0, blend_1, line_1, ..., line_{M-1} (2*M - 1 pieces)
    n_pieces = 2 * m_segs - 1
    plen = np.zeros((bsz, n_pieces), dtype=np.float64)
    for k in range(m_segs):
        r_in = radii_bw[:, k]
        r_out = radii_bw[:, k + 1]
        plen[:, 2 * k] = np.maximum(0.0, seg_lens[:, k] - r_in - r_out)
        if k < m_segs - 1:
            plen[:, 2 * k + 1] = 2.0 * radii_bw[:, k + 1]

    s_cum_pieces = np.zeros((bsz, n_pieces + 1), dtype=np.float64)
    s_cum_pieces[:, 1:] = np.cumsum(plen, axis=1)
    s_total = s_cum_pieces[:, -1]  # (B,)

    u_bt = np.broadcast_to(u_eval_bt, (bsz, u_eval_bt.shape[-1]))
    s_bt = s_total[:, None] * u_bt  # (B, T)
    n_t = s_bt.shape[1]

    q_out = np.zeros((bsz, n_t, dof), dtype=np.float64)
    qp_out = np.zeros((bsz, n_t, dof), dtype=np.float64)
    qpp_out = np.zeros((bsz, n_t, dof), dtype=np.float64)
    qppp_out = np.zeros((bsz, n_t, dof), dtype=np.float64)

    for k in range(m_segs):
        # Line piece 2*k
        p_idx = 2 * k
        s_lo = s_cum_pieces[:, p_idx : p_idx + 1]
        s_hi = s_cum_pieces[:, p_idx + 1 : p_idx + 2]
        pl_k = plen[:, p_idx : p_idx + 1]
        if p_idx == n_pieces - 1:
            mask = (s_bt >= s_lo - 1e-12) & (s_bt <= s_hi + 1e-12)
        else:
            mask = (s_bt >= s_lo - 1e-12) & (s_bt < s_hi)

        if bool(np.any(mask)):
            loc = np.clip(s_bt - s_lo, 0.0, pl_k)
            a_lin = waypoints_bwd[:, k, :] + radii_bw[:, k : k + 1] * tangents[:, k, :]  # (B, D)
            u_vec = tangents[:, k, :]
            q_line = a_lin[:, None, :] + loc[:, :, None] * u_vec[:, None, :]
            qp_line = np.broadcast_to(u_vec[:, None, :], (bsz, n_t, dof))
            m3 = mask[:, :, None]
            q_out = np.where(m3, q_line, q_out)
            qp_out = np.where(m3, qp_line, qp_out)
            qpp_out = np.where(m3, 0.0, qpp_out)
            qppp_out = np.where(m3, 0.0, qppp_out)

        # Corner blend piece 2*k + 1
        if k < m_segs - 1:
            b_idx = 2 * k + 1
            s_lo_b = s_cum_pieces[:, b_idx : b_idx + 1]
            s_hi_b = s_cum_pieces[:, b_idx + 1 : b_idx + 2]
            pl_b = plen[:, b_idx : b_idx + 1]
            rk = radii_bw[:, k + 1 : k + 2]  # (B, 1)
            mask_b = (rk > 1e-9) & (s_bt >= s_lo_b - 1e-12) & (s_bt < s_hi_b)
            if bool(np.any(mask_b)):
                safe_2rk = np.maximum(2.0 * rk, 1e-12)
                inv_2rk = 1.0 / safe_2rk  # (B, 1)
                loc_b = np.clip(s_bt - s_lo_b, 0.0, pl_b)
                tau = loc_b * inv_2rk  # (B, T)

                g = 5.0 * (tau**4) - 6.0 * (tau**5) + 2.0 * (tau**6)
                gp = 20.0 * (tau**3) - 30.0 * (tau**4) + 12.0 * (tau**5)
                gpp = 60.0 * (tau**2) - 120.0 * (tau**3) + 60.0 * (tau**4)
                gppp = 120.0 * tau - 360.0 * (tau**2) + 240.0 * (tau**3)

                u_prev = tangents[:, k, :]
                u_next = tangents[:, k + 1, :]
                a_b = waypoints_bwd[:, k + 1, :] - rk * u_prev
                delta = rk * (u_next - u_prev)
                v0 = (2.0 * rk) * u_prev

                q_bl = a_b[:, None, :] + tau[:, :, None] * v0[:, None, :] + g[:, :, None] * delta[:, None, :]
                qp_bl = u_prev[:, None, :] + (gp * inv_2rk)[:, :, None] * delta[:, None, :]
                qpp_bl = (gpp * (inv_2rk**2))[:, :, None] * delta[:, None, :]
                qppp_bl = (gppp * (inv_2rk**3))[:, :, None] * delta[:, None, :]

                mb3 = mask_b[:, :, None]
                q_out = np.where(mb3, q_bl, q_out)
                qp_out = np.where(mb3, qp_bl, qp_out)
                qpp_out = np.where(mb3, qpp_bl, qpp_out)
                qppp_out = np.where(mb3, qppp_bl, qppp_out)

    return s_total, q_out, qp_out, qpp_out, qppp_out


def _batch_parameterize_and_shape(
    waypoints_bwd: np.ndarray,
    *,
    qd_max: np.ndarray,
    qdd_max: np.ndarray,
    qddd_max: np.ndarray,
    profile: ProfileKind,
    shaper: InputShaper,
    n_grid: int = 81,
    n_time_samples: int = 129,
    max_blend_radius: float | np.ndarray = 0.10,
    safety_scale: float = 0.985,
    slosh_dilation_b: Optional[np.ndarray] = None,
    fixed_n_out: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized `[B, T, D]` TOPP-RA or Minimum-Jerk + ZV/ZVD/EI input-shaped parameterization."""
    bsz, w_pts, dof = waypoints_bwd.shape
    m_segs = w_pts - 1
    seg_lens = np.linalg.norm(waypoints_bwd[:, 1:, :] - waypoints_bwd[:, :-1, :], axis=-1)
    max_r_b = np.broadcast_to(np.asarray(max_blend_radius, dtype=np.float64), (bsz,)).copy()
    radii = np.zeros((bsz, w_pts), dtype=np.float64)
    for k in range(1, m_segs):
        radii[:, k] = np.minimum(
            max_r_b,
            np.minimum(0.28 * seg_lens[:, k - 1], 0.28 * seg_lens[:, k]),
        )

    v_lim_raw = np.broadcast_to(np.asarray(qd_max, dtype=np.float64), (dof,)).copy()
    a_lim_raw = np.broadcast_to(np.asarray(qdd_max, dtype=np.float64), (dof,)).copy()
    j_lim_raw = np.broadcast_to(np.asarray(qddd_max, dtype=np.float64), (dof,)).copy()

    if profile == "min_jerk":
        tau = np.linspace(0.0, 1.0, n_time_samples, dtype=np.float64)
        u_mj = 10.0 * (tau**3) - 15.0 * (tau**4) + 6.0 * (tau**5)
        du_dtau = 30.0 * (tau**2) - 60.0 * (tau**3) + 30.0 * (tau**4)
        d2u_dtau2 = 60.0 * tau - 180.0 * (tau**2) + 120.0 * (tau**3)
        d3u_dtau3 = 60.0 - 360.0 * tau + 360.0 * (tau**2)

        s_tot, _, qp_u, qpp_u, qppp_u = _batch_eval_c3_4wp_paths(waypoints_bwd, radii, u_mj[None, :])
        sd_u = s_tot[:, None] * du_dtau[None, :]
        sdd_u = s_tot[:, None] * d2u_dtau2[None, :]
        sddd_u = s_tot[:, None] * d3u_dtau3[None, :]

        qd_1 = qp_u * sd_u[:, :, None]
        qdd_1 = qp_u * sdd_u[:, :, None] + qpp_u * (sd_u[:, :, None] ** 2)
        qddd_1 = (
            qp_u * sddd_u[:, :, None]
            + 3.0 * qpp_u * (sd_u * sdd_u)[:, :, None]
            + qppp_u * (sd_u[:, :, None] ** 3)
        )
        dur_v = np.max(np.abs(qd_1) / v_lim_raw[None, None, :], axis=(1, 2))
        dur_a = np.sqrt(np.max(np.abs(qdd_1) / a_lim_raw[None, None, :], axis=(1, 2)))
        dur_j = np.max(np.abs(qddd_1) / j_lim_raw[None, None, :], axis=(1, 2)) ** (1.0 / 3.0)
        base_dur = np.maximum(1e-3, np.maximum(dur_v, np.maximum(dur_a, dur_j))) * 1.005

        t_base = base_dur[:, None] * tau[None, :]
        sd_base = sd_u / base_dur[:, None]
        sdd_base = sdd_u / (base_dur[:, None] ** 2)
        sddd_base = sddd_u / (base_dur[:, None] ** 3)
    else:
        # Batched TOPP-RA across all B trajectories simultaneously!
        v_lim = safety_scale * v_lim_raw
        a_lim = safety_scale * a_lim_raw
        j_lim = safety_scale * j_lim_raw

        u_grid = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
        s_tot, _, qp_g, qpp_g, qppp_g = _batch_eval_c3_4wp_paths(waypoints_bwd, radii, u_grid[None, :])
        ds_b = np.maximum(s_tot, 1e-9) / float(n_grid - 1)  # (B,)
        inv_2ds_b = 0.5 / ds_b  # (B,)

        aqp = np.abs(qp_g)
        aqpp = np.abs(qpp_g)
        aqppp = np.abs(qppp_g)
        with np.errstate(divide="ignore", invalid="ignore"):
            c_v = np.where(aqp > 1e-11, (v_lim[None, None, :] / np.maximum(aqp, 1e-30)) ** 2, 1e8)
            c_a = np.where(aqpp > 1e-11, 0.85 * a_lim[None, None, :] / np.maximum(aqpp, 1e-30), 1e8)
            c_j = np.where(aqppp > 1e-11, (0.75 * j_lim[None, None, :] / np.maximum(aqppp, 1e-30)) ** (2.0 / 3.0), 1e8)
        x_max = np.minimum(1e8, np.min(np.minimum(np.minimum(c_v, c_a), c_j), axis=2))  # (B, G)
        x_max[:, 0] = 0.0
        x_max[:, -1] = 0.0

        m_stages = n_grid - 1
        cu_a = qp_g[:, :-1, :]
        cx_a = qpp_g[:, :-1, :]
        cu_b = qp_g[:, 1:, :] + (2.0 * ds_b[:, None, None]) * qpp_g[:, 1:, :]
        cx_b = qpp_g[:, 1:, :]

        cu_all = np.concatenate([cu_a, cu_b], axis=2)  # (B, M, 2D)
        cx_all = np.concatenate([cx_a, cx_b], axis=2)  # (B, M, 2D)
        am_all = np.concatenate([a_lim, a_lim], axis=0)[None, None, :]  # (1, 1, 2D)

        zero_u = (np.abs(cu_all) <= 1e-11) & (np.abs(cx_all) > 1e-12)
        hi_cent = np.min(np.where(zero_u, am_all / np.maximum(np.abs(cx_all), 1e-30), np.inf), axis=2)

        act_u = np.abs(cu_all) > 1e-11  # (B, M, 2D)
        safe_cu = np.where(act_u, cu_all, 1.0)
        alpha_j = np.where(act_u, -cx_all / safe_cu, 0.0)
        half_span = np.where(act_u, am_all / np.abs(safe_cu), np.inf)
        beta_j = np.where(act_u, -half_span, -np.inf)
        delta_j = np.where(act_u, half_span, np.inf)

        pair_act = act_u[:, :, :, None] & act_u[:, :, None, :]
        A_jj = alpha_j[:, :, :, None] - alpha_j[:, :, None, :]
        B_jj = delta_j[:, :, None, :] - beta_j[:, :, :, None]
        pos_jj = pair_act & (A_jj > 1e-13)
        neg_jj = pair_act & (A_jj < -1e-13)
        hi_jj = np.min(np.where(pos_jj, B_jj / np.where(pos_jj, A_jj, 1.0), np.inf), axis=(2, 3))
        lo_jj = np.max(np.where(neg_jj, B_jj / np.where(neg_jj, A_jj, -1.0), 0.0), axis=(2, 3))
        hi_base = np.minimum(np.minimum(x_max[:, :-1], hi_cent), hi_jj)  # (B, M)

        # 1. Batched Backward Reachability Pass across all B trajectories
        K_lo = np.zeros((bsz, n_grid), dtype=np.float64)
        K_hi = np.zeros((bsz, n_grid), dtype=np.float64)
        alpha_0_b = -inv_2ds_b[:, None]  # (B, 1)

        for i in range(m_stages - 1, -1, -1):
            beta_0 = K_lo[:, i + 1 : i + 2] * inv_2ds_b[:, None]
            delta_0 = K_hi[:, i + 1 : i + 2] * inv_2ds_b[:, None]
            act_i = act_u[:, i, :]
            aj = alpha_j[:, i, :]
            bj = beta_j[:, i, :]
            dj = delta_j[:, i, :]

            A_0k = alpha_0_b - aj  # (B, 2D)
            B_0k = dj - beta_0
            A_m0 = -A_0k
            B_m0 = delta_0 - bj

            A_cr = np.concatenate([A_0k, A_m0], axis=1)
            B_cr = np.concatenate([B_0k, B_m0], axis=1)
            act_cr = np.concatenate([act_i, act_i], axis=1)

            pos_c = act_cr & (A_cr > 1e-13)
            neg_c = act_cr & (A_cr < -1e-13)
            hi_c = np.min(np.where(pos_c, B_cr / np.where(pos_c, A_cr, 1.0), np.inf), axis=1)
            lo_c = np.max(np.where(neg_c, B_cr / np.where(neg_c, A_cr, -1.0), 0.0), axis=1)

            lo_i = np.maximum(0.0, np.maximum(lo_jj[:, i], lo_c))
            hi_i = np.maximum(0.0, np.minimum(hi_base[:, i], hi_c))
            collapsed = hi_i < lo_i
            mid_i = np.maximum(0.0, 0.5 * (lo_i + hi_i))
            K_lo[:, i] = np.where(collapsed, np.where(lo_i - hi_i <= 1e-7, mid_i, 0.0), lo_i)
            K_hi[:, i] = np.where(collapsed, np.where(lo_i - hi_i <= 1e-7, mid_i, 0.0), hi_i)

        K_lo[:, 0] = 0.0
        K_hi[:, 0] = 0.0

        # 2. Batched Forward Greedy Pass across all B trajectories
        x_opt = np.zeros((bsz, n_grid), dtype=np.float64)
        u_opt = np.zeros((bsz, m_stages), dtype=np.float64)
        t_stage = np.zeros((bsz, n_grid), dtype=np.float64)

        for i in range(m_stages):
            xi = x_opt[:, i]
            u_lo_r = (K_lo[:, i + 1] - xi) * inv_2ds_b
            u_hi_r = (K_hi[:, i + 1] - xi) * inv_2ds_b
            act_i = act_u[:, i, :]
            aj = alpha_j[:, i, :]
            u_lo_j = np.max(np.where(act_i, aj * xi[:, None] + beta_j[:, i, :], -np.inf), axis=1)
            u_hi_j = np.min(np.where(act_i, aj * xi[:, None] + delta_j[:, i, :], np.inf), axis=1)
            u_lo = np.maximum(u_lo_r, u_lo_j)
            u_hi = np.minimum(u_hi_r, u_hi_j)

            ui = np.where(u_hi >= u_lo, u_hi, 0.5 * (u_lo + u_hi))
            x_next = np.clip(xi + 2.0 * ds_b * ui, K_lo[:, i + 1], K_hi[:, i + 1])
            if i == m_stages - 1:
                x_next = np.zeros_like(x_next)
            ui = (x_next - xi) * inv_2ds_b
            u_opt[:, i] = ui
            x_opt[:, i + 1] = x_next

            v_avg = 0.5 * (np.sqrt(np.maximum(0.0, xi)) + np.sqrt(np.maximum(0.0, x_next)))
            dt_i = np.where(v_avg <= 1e-12, np.sqrt(2.0 * ds_b / np.maximum(np.abs(ui), 1e-6)), ds_b / np.maximum(v_avg, 1e-12))
            t_stage[:, i + 1] = t_stage[:, i] + dt_i

        raw_dur = np.maximum(t_stage[:, -1], 1e-4)  # (B,)
        tau_raw = np.linspace(0.0, 1.0, n_time_samples, dtype=np.float64)
        t_raw = raw_dur[:, None] * tau_raw[None, :]  # (B, T_raw)
        dt_eff = raw_dur / float(n_time_samples - 1)  # (B,)

        # Vectorized O(log G) binary search per trajectory on monotonic t_stage: (B, T_raw)
        lo_bs = np.zeros((bsz, n_time_samples), dtype=np.int64)
        hi_bs = np.full((bsz, n_time_samples), m_stages, dtype=np.int64)
        b_rows = np.arange(bsz, dtype=np.int64)[:, None]
        for _ in range(int(math.ceil(math.log2(max(2, n_grid)))) + 1):
            mid_bs = (lo_bs + hi_bs) >> 1
            go_right = t_raw >= t_stage[b_rows, mid_bs]
            lo_bs = np.where(go_right, mid_bs, lo_bs)
            hi_bs = np.where(go_right, hi_bs, mid_bs)
        stage_idx = np.clip(lo_bs, 0, m_stages - 1)
        dt_loc = t_raw - t_stage[b_rows, stage_idx]
        v0_st = np.sqrt(np.maximum(0.0, x_opt[b_rows, stage_idx]))
        u_st = u_opt[b_rows, stage_idx]
        sd_raw = np.maximum(0.0, v0_st + u_st * dt_loc)
        sd_raw[:, 0] = 0.0
        sd_raw[:, -1] = 0.0

        # Batched raised-cosine Hann jerk filter (m_kern = 15 odd window)
        tau_j_s = float(np.max(2.2 * a_lim / j_lim))
        med_dt = float(np.median(dt_eff))
        m_kern = max(7, min(31, int(math.ceil(tau_j_s / max(med_dt, 1e-4))) | 1))
        k_grid = np.linspace(0.0, 1.0, m_kern, dtype=np.float64)
        kern = 1.0 - np.cos(2.0 * math.pi * k_grid)
        kern /= float(np.sum(kern))

        n_filt = n_time_samples + m_kern - 1
        sd_filt = np.zeros((bsz, n_filt), dtype=np.float64)
        for k_i, kw in enumerate(kern):
            sd_filt[:, k_i : k_i + n_time_samples] += float(kw) * sd_raw
        sd_filt[:, 0] = 0.0
        sd_filt[:, -1] = 0.0

        s_cum = np.zeros((bsz, n_filt), dtype=np.float64)
        s_cum[:, 1:] = np.cumsum(0.5 * (sd_filt[:, :-1] + sd_filt[:, 1:]), axis=1) * dt_eff[:, None]
        scale_s = np.where(s_cum[:, -1] > 1e-12, s_tot / np.maximum(s_cum[:, -1], 1e-12), 1.0)
        s_cum *= scale_s[:, None]
        sd_filt *= scale_s[:, None]

        u_cum = np.clip(s_cum / np.maximum(s_tot[:, None], 1e-12), 0.0, 1.0)
        u_cum[:, 0] = 0.0
        u_cum[:, -1] = 1.0
        _, _, qp_tr, qpp_tr, qppp_tr = _batch_eval_c3_4wp_paths(waypoints_bwd, radii, u_cum)

        sdd_f = np.gradient(sd_filt, axis=1, edge_order=2) / dt_eff[:, None]
        sdd_f[:, 0] = 0.0
        sdd_f[:, -1] = 0.0
        sddd_f = np.gradient(sdd_f, axis=1, edge_order=2) / dt_eff[:, None]

        qd_b = qp_tr * sd_filt[:, :, None]
        qdd_b = qp_tr * sdd_f[:, :, None] + qpp_tr * (sd_filt[:, :, None] ** 2)
        qddd_b = (
            qp_tr * sddd_f[:, :, None]
            + 3.0 * qpp_tr * (sd_filt * sdd_f)[:, :, None]
            + qppp_tr * (sd_filt[:, :, None] ** 3)
        )
        rv = np.max(np.abs(qd_b) / v_lim_raw[None, None, :], axis=(1, 2))
        ra = np.sqrt(np.max(np.abs(qdd_b) / a_lim_raw[None, None, :], axis=(1, 2)))
        rj = np.max(np.abs(qddd_b) / j_lim_raw[None, None, :], axis=(1, 2)) ** (1.0 / 3.0)
        alpha_b = np.maximum(1.0, 1.003 * np.maximum(rv, np.maximum(ra, rj)))

        base_dur = float(n_filt - 1) * dt_eff * alpha_b
        tau_f = np.linspace(0.0, 1.0, n_filt, dtype=np.float64)
        t_base = base_dur[:, None] * tau_f[None, :]
        sd_base = sd_filt / alpha_b[:, None]
        sdd_base = sdd_f / (alpha_b[:, None] ** 2)
        sddd_base = sddd_f / (alpha_b[:, None] ** 3)

    if slosh_dilation_b is not None:
        dil = np.maximum(1.0, np.asarray(slosh_dilation_b, dtype=np.float64))
        base_dur = base_dur * dil
        t_base = t_base * dil[:, None]
        sd_base = sd_base / dil[:, None]
        sdd_base = sdd_base / (dil[:, None] ** 2)
        sddd_base = sddd_base / (dil[:, None] ** 3)

    # Apply optional batched ZV / ZVD / EI positive impulse shaper in path-speed space!
    n_b = t_base.shape[1]
    dt_b = base_dur / float(n_b - 1)  # (B,)
    if shaper.kind != "none" and shaper.duration_penalty_s > 1e-12:
        t_pen = shaper.duration_penalty_s
        extra_steps = int(math.ceil(t_pen / max(float(np.min(dt_b)), 1e-4))) + 1
        n_out = max(n_b + extra_steps, int(fixed_n_out)) if fixed_n_out is not None else (n_b + extra_steps)
        idx_out = np.arange(n_out, dtype=np.float64)[None, :]
        t_out = idx_out * dt_b[:, None]

        sd_sh = np.zeros((bsz, n_out), dtype=np.float64)
        sdd_sh = np.zeros((bsz, n_out), dtype=np.float64)
        sddd_sh = np.zeros((bsz, n_out), dtype=np.float64)

        for tk, ak in zip(shaper.times_s, shaper.amplitudes):
            # Fractional sample coordinate x_f = (t_out - tk) / dt_b in [0, n_b - 1]
            xf = (t_out - float(tk)) / dt_b[:, None]
            in_supp = (xf >= 0.0) & (xf <= float(n_b - 1))
            xf_c = np.clip(xf, 0.0, float(n_b - 1) - 1e-12)
            i0 = xf_c.astype(np.int64)
            i1 = np.minimum(i0 + 1, n_b - 1)
            frac = xf_c - i0.astype(np.float64)
            b_r = np.arange(bsz, dtype=np.int64)[:, None]

            w_ak = float(ak)
            sd_sh += np.where(in_supp, w_ak * ((1.0 - frac) * sd_base[b_r, i0] + frac * sd_base[b_r, i1]), 0.0)
            sdd_sh += np.where(in_supp, w_ak * ((1.0 - frac) * sdd_base[b_r, i0] + frac * sdd_base[b_r, i1]), 0.0)
            sddd_sh += np.where(in_supp, w_ak * ((1.0 - frac) * sddd_base[b_r, i0] + frac * sddd_base[b_r, i1]), 0.0)

        sd_sh[:, 0] = 0.0
        sd_sh[:, -1] = 0.0
        sdd_sh[:, 0] = 0.0
        sdd_sh[:, -1] = 0.0
    else:
        if fixed_n_out is not None and int(fixed_n_out) != n_b:
            n_out = int(fixed_n_out)
            tau_rs = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
            t_out = base_dur[:, None] * tau_rs[None, :]
            dt_b = base_dur / float(n_out - 1)
            xf = tau_rs[None, :] * float(n_b - 1)
            xf_c = np.clip(xf, 0.0, float(n_b - 1) - 1e-12)
            i0 = xf_c.astype(np.int64)
            i1 = np.minimum(i0 + 1, n_b - 1)
            frac = xf_c - i0.astype(np.float64)
            b_r = np.arange(bsz, dtype=np.int64)[:, None]
            sd_sh = (1.0 - frac) * sd_base[b_r, i0] + frac * sd_base[b_r, i1]
            sdd_sh = (1.0 - frac) * sdd_base[b_r, i0] + frac * sdd_base[b_r, i1]
            sddd_sh = (1.0 - frac) * sddd_base[b_r, i0] + frac * sddd_base[b_r, i1]
        else:
            t_out = t_base
            sd_sh = sd_base.copy()
            sdd_sh = sdd_base.copy()
            sddd_sh = sddd_base.copy()
            n_out = n_b

    s_out = np.zeros((bsz, n_out), dtype=np.float64)
    s_out[:, 1:] = np.cumsum(0.5 * (sd_sh[:, :-1] + sd_sh[:, 1:]), axis=1) * dt_b[:, None]
    s_tot_ref, _, _, _, _ = _batch_eval_c3_4wp_paths(waypoints_bwd, radii, np.zeros((1, 1), dtype=np.float64))
    sc_end = np.where(s_out[:, -1] > 1e-12, s_tot_ref / np.maximum(s_out[:, -1], 1e-12), 1.0)
    s_out *= sc_end[:, None]
    sd_sh *= sc_end[:, None]
    sdd_sh *= sc_end[:, None]
    sddd_sh *= sc_end[:, None]

    u_out = np.clip(s_out / np.maximum(s_tot_ref[:, None], 1e-12), 0.0, 1.0)
    u_out[:, 0] = 0.0
    u_out[:, -1] = 1.0
    _, q_f, qp_f, qpp_f, qppp_f = _batch_eval_c3_4wp_paths(waypoints_bwd, radii, u_out)

    qd_f = qp_f * sd_sh[:, :, None]
    qdd_f = qp_f * sdd_sh[:, :, None] + qpp_f * (sd_sh[:, :, None] ** 2)
    qddd_f = (
        qp_f * sddd_sh[:, :, None]
        + 3.0 * qpp_f * (sd_sh * sdd_sh)[:, :, None]
        + qppp_f * (sd_sh[:, :, None] ** 3)
    )
    qd_f[:, 0, :] = 0.0
    qd_f[:, -1, :] = 0.0
    qdd_f[:, 0, :] = 0.0
    qdd_f[:, -1, :] = 0.0
    return t_out, q_f, qd_f, qdd_f, qddd_f, t_out[:, -1]


# ---------------------------------------------------------------------------
# Whole-Plate Batched Planner (`plan_batch_to_wells`) + Scalar Reference
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BatchWellPlanResult:
    """Result of single-pass batched collision-free & slosh-bounded multi-well trajectory planning."""

    status: Literal["OK", "SAFE_HOLD", "INFEASIBLE"]
    halt_reason: Optional[str]
    backend: str
    device: str
    arm_name: str
    labware_id: str
    wells: Tuple[str, ...]
    t: np.ndarray  # (B, T)
    q: np.ndarray  # (B, T, D)
    qd: np.ndarray  # (B, T, D)
    qdd: np.ndarray  # (B, T, D)
    qddd: np.ndarray  # (B, T, D)
    durations_s: np.ndarray  # (B,)
    min_clearances_m: np.ndarray  # (B,)
    collision_free_mask: np.ndarray  # (B,) bool
    peak_meniscus_rises_m: np.ndarray  # (B,)
    eta_over_headspace: np.ndarray  # (B,)
    residual_ringdown_m: np.ndarray  # (B,)
    spilled_mask: np.ndarray  # (B,) bool
    bond_number: float
    slosh_model_status: str
    elapsed_s: float
    trajectories_per_sec: float
    us_per_waypoint: float

    @property
    def n_wells(self) -> int:
        return len(self.wells)

    @property
    def n_waypoints_per_traj(self) -> int:
        return int(self.t.shape[1]) if self.t.ndim == 2 else 0

    @property
    def total_waypoints(self) -> int:
        return int(self.t.size)

    @property
    def all_safe(self) -> bool:
        return (
            self.status == "OK"
            and bool(np.all(self.collision_free_mask))
            and not bool(np.any(self.spilled_mask))
        )


def _certify_c3_curve_clearances(
    waypoints_bwd: np.ndarray,
    max_blend_b: np.ndarray,
    *,
    arm: SerialChainSE3,
    scene_3d: BenchScene3D,
    eff_tip: float,
    bk: BackendName,
    dev: str,
    dtype: str,
) -> np.ndarray:
    """Sound batched adaptive Lipschitz continuous clearance certification along `C3` curve `q(u)`."""
    bsz_c, w_pts_c, dof_c = waypoints_bwd.shape
    if bsz_c == 0:
        return np.empty(0, dtype=np.float64)
    m_segs_c = w_pts_c - 1
    seg_lens_c = np.linalg.norm(waypoints_bwd[:, 1:, :] - waypoints_bwd[:, :-1, :], axis=-1)
    radii_c = np.zeros((bsz_c, w_pts_c), dtype=np.float64)
    for k_c in range(1, m_segs_c):
        radii_c[:, k_c] = np.minimum(
            max_blend_b,
            np.minimum(0.28 * seg_lens_c[:, k_c - 1], 0.28 * seg_lens_c[:, k_c]),
        )

    n_cert = 33
    u_cert = np.linspace(0.0, 1.0, n_cert, dtype=np.float64)
    _, q_cert, _, _, _ = _batch_eval_c3_4wp_paths(waypoints_bwd, radii_c, u_cert[None, :])
    cl_cert = batch_min_clearance_se3_tensor(
        q_cert,
        arm,
        scene_3d,
        attached_tip_length_m=eff_tip,
        backend=bk,
        device=dev,
        dtype=dtype,
    )  # (B_c, n_cert)
    best_ub_b = np.min(cl_cert, axis=1)
    sweeps_cert = _batch_kinematic_sweep_bound_se3(
        q_cert[:, :-1, :].reshape(-1, dof_c),
        q_cert[:, 1:, :].reshape(-1, dof_c),
        arm,
        attached_tip_length_m=eff_tip,
    ).reshape(bsz_c, n_cert - 1)

    cert_floor_b = best_ub_b.copy()
    margin_val = float(scene_3d.margin_m)
    tol_b = np.where(best_ub_b <= margin_val + 2.5e-3, 4e-5, 5e-4)
    target_tight_b = np.minimum(best_ub_b - tol_b, max(margin_val * 4.0, 0.025))
    b_grid, k_grid = np.meshgrid(
        np.arange(bsz_c, dtype=np.int64), np.arange(n_cert - 1, dtype=np.int64), indexing="ij"
    )
    lb_init = np.minimum(cl_cert[:, :-1], cl_cert[:, 1:]) - 0.5 * sweeps_cert
    safe_init = lb_init >= target_tight_b[:, None]
    if bool(np.any(safe_init)):
        np.minimum.at(cert_floor_b, b_grid[safe_init], lb_init[safe_init])
    need_ref = ~safe_init

    if bool(np.any(need_ref)):
        ref_b = b_grid[need_ref]
        u_lo_r = u_cert[k_grid[need_ref]]
        u_hi_r = u_cert[k_grid[need_ref] + 1]
        sw_full = sweeps_cert[need_ref] * float(n_cert - 1)

        for _ in range(9):
            if ref_b.size == 0:
                break
            u_mid_r = 0.5 * (u_lo_r + u_hi_r)
            rad_r = 0.5 * (u_hi_r - u_lo_r) * sw_full
            _, q_mid_r, _, _, _ = _batch_eval_c3_4wp_paths(
                waypoints_bwd[ref_b], radii_c[ref_b], u_mid_r[:, None]
            )
            cl_mid_r = batch_min_clearance_se3_tensor(
                q_mid_r[:, 0, :],
                arm,
                scene_3d,
                attached_tip_length_m=eff_tip,
                backend=bk,
                device=dev,
                dtype=dtype,
            )
            np.minimum.at(best_ub_b, ref_b, cl_mid_r)
            tol_b = np.where(best_ub_b <= margin_val + 2.5e-3, 4e-5, 5e-4)
            target_tight_b = np.minimum(best_ub_b - tol_b, max(margin_val * 4.0, 0.025))
            lb_r = cl_mid_r - rad_r
            safe_r = lb_r >= target_tight_b[ref_b]
            if bool(np.any(safe_r)):
                np.minimum.at(cert_floor_b, ref_b[safe_r], lb_r[safe_r])
            keep = (~safe_r) & (best_ub_b[ref_b] > 0.0)
            if not bool(np.any(keep)):
                ref_b = np.empty(0, dtype=np.int64)
                break
            kb = ref_b[keep]
            klo = u_lo_r[keep]
            kmid = u_mid_r[keep]
            khi = u_hi_r[keep]
            ksw = sw_full[keep]
            ref_b = np.concatenate([kb, kb])
            u_lo_r = np.concatenate([klo, kmid])
            u_hi_r = np.concatenate([kmid, khi])
            sw_full = np.concatenate([ksw, ksw])

        if ref_b.size > 0:
            u_mid_r = 0.5 * (u_lo_r + u_hi_r)
            rad_r = 0.5 * (u_hi_r - u_lo_r) * sw_full
            _, q_mid_r, _, _, _ = _batch_eval_c3_4wp_paths(
                waypoints_bwd[ref_b], radii_c[ref_b], u_mid_r[:, None]
            )
            cl_mid_r = batch_min_clearance_se3_tensor(
                q_mid_r[:, 0, :],
                arm,
                scene_3d,
                attached_tip_length_m=eff_tip,
                backend=bk,
                device=dev,
                dtype=dtype,
            )
            np.minimum.at(cert_floor_b, ref_b, cl_mid_r - rad_r)

    return np.maximum(0.0, np.minimum(best_ub_b, cert_floor_b))


def _resolve_batch_plate_and_endpoints(
    labware_id: Literal["96_well", "384_well"],
    wells: Optional[Sequence[str]],
    arm: SerialChainSE3,
    plate: Optional[PlateGeometry],
    source_xyz: Optional[Tuple[float, float, float]],
    z_transit_m: Optional[float],
    z_plunge_m: Optional[float],
    attached_tip_length_m: Optional[float],
    calibration_guard: Optional[DeckCalibrationGuard],
) -> Tuple[
    PlateGeometry,
    Tuple[str, ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    is_gantry = isinstance(arm, OpentronsFlexGantry)
    default_origin = (0.14, 0.18) if is_gantry else DEFAULT_PLATE_96.origin_xy
    load_name = (
        "corning_96_wellplate_360ul_flat"
        if labware_id == "96_well"
        else "corning_384_wellplate_112ul_flat"
    )
    eff_plate = get_plate_geometry(load_name, origin_xy=default_origin) if plate is None else plate
    well_names = eff_plate.ordered_wells("row") if wells is None else tuple(str(w) for w in wells)

    eff_tip = (0.058 if is_gantry else 0.095) if attached_tip_length_m is None else float(attached_tip_length_m)
    eff_z_transit = (0.145 if is_gantry else 0.180) if z_transit_m is None else float(z_transit_m)
    eff_z_plunge = (0.045 if is_gantry else 0.162) if z_plunge_m is None else float(z_plunge_m)

    if source_xyz is None:
        src_pt = np.array([0.05, 0.18, eff_z_transit] if is_gantry else [-0.05, 0.40, eff_z_transit], dtype=np.float64)
    else:
        src_pt = np.asarray(source_xyz, dtype=np.float64)

    well_xys = np.stack([eff_plate.well_xy(w) for w in well_names], axis=0)  # (B, 2)
    b_cnt = well_xys.shape[0]
    above_xyz = np.column_stack([well_xys, np.full(b_cnt, eff_z_transit, dtype=np.float64)])
    plunge_xyz = np.column_stack([well_xys, np.full(b_cnt, eff_z_plunge, dtype=np.float64)])

    if calibration_guard is not None and not calibration_guard.is_safe_hold:
        reg = calibration_guard.decision.registration
        assert reg is not None
        above_xyz = reg.transform_points_m(above_xyz)
        plunge_xyz = reg.transform_points_m(plunge_xyz)
        if calibration_guard.compensator is not None:
            delta = calibration_guard.compensator.tip_deflection_world_m(np.eye(3, dtype=np.float64))
            above_xyz = above_xyz - delta[None, :]
            plunge_xyz = plunge_xyz - delta[None, :]

    return eff_plate, well_names, src_pt, above_xyz, plunge_xyz, eff_tip


def plan_batch_to_wells(
    wells: Optional[Sequence[str]] = None,
    *,
    labware_id: Literal["96_well", "384_well"] = "96_well",
    arm: SerialChainSE3 = DEFAULT_UR5E,
    scene_3d: BenchScene3D = DEFAULT_SCENE_3D,
    plate: Optional[PlateGeometry] = None,
    source_xyz: Optional[Tuple[float, float, float]] = None,
    z_transit_m: Optional[float] = None,
    z_plunge_m: Optional[float] = None,
    attached_tip_length_m: Optional[float] = None,
    tool_rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    profile: ProfileKind = "toppra",
    shaper_kind: ShaperKind = "ZVD",
    fill_fraction: float = 0.75,
    max_slosh_eta_ratio: float = 0.85,
    liquid: LiquidPhysicalSpec = LIQUID_CATALOG["water"],
    n_grid: int = 81,
    n_time_samples: int = 129,
    calibration_guard: Optional[DeckCalibrationGuard] = None,
    backend: BackendName = "auto",
    device: Optional[str] = None,
    dtype: str = "float64",
) -> BatchWellPlanResult:
    """Simultaneously plan & verify `B` (`96` or `384`) collision-free, slosh-bounded trajectories."""
    t_start_wall = time.perf_counter()
    bk, dev = resolve_tensor_backend(backend, device)
    lw_slosh = LABWARE_SLOSH_SPECS[labware_id]
    bo_val = round(
        slosh_bond_number(
            lw_slosh.well_radius_m,
            surface_tension_n_m=liquid.surface_tension_n_m,
            density_kg_m3=liquid.density_kg_m3,
        ),
        4,
    )
    slosh_status = "IN_GRAVITY_REGIME" if bo_val >= MIN_GRAVITY_SLOSH_BOND_NUMBER else "SLOSH_MODEL_OUT_OF_RANGE"

    if calibration_guard is not None and calibration_guard.is_safe_hold:
        z_empty = np.zeros((0, 0), dtype=np.float64)
        z3_empty = np.zeros((0, 0, arm.dof), dtype=np.float64)
        z1_empty = np.zeros(0, dtype=np.float64)
        zb_empty = np.zeros(0, dtype=bool)
        elapsed = time.perf_counter() - t_start_wall
        return BatchWellPlanResult(
            status="SAFE_HOLD",
            halt_reason=calibration_guard.decision.halt_reason,
            backend=bk,
            device=dev,
            arm_name=arm.name,
            labware_id=labware_id,
            wells=(),
            t=z_empty,
            q=z3_empty,
            qd=z3_empty.copy(),
            qdd=z3_empty.copy(),
            qddd=z3_empty.copy(),
            durations_s=z1_empty,
            min_clearances_m=z1_empty.copy(),
            collision_free_mask=zb_empty,
            peak_meniscus_rises_m=z1_empty.copy(),
            eta_over_headspace=z1_empty.copy(),
            residual_ringdown_m=z1_empty.copy(),
            spilled_mask=zb_empty.copy(),
            bond_number=bo_val,
            slosh_model_status=slosh_status,
            elapsed_s=elapsed,
            trajectories_per_sec=0.0,
            us_per_waypoint=0.0,
        )

    _, well_names, src_xyz, above_xyz, plunge_xyz, eff_tip = _resolve_batch_plate_and_endpoints(
        labware_id,
        wells,
        arm,
        plate,
        source_xyz,
        z_transit_m,
        z_plunge_m,
        attached_tip_length_m,
        calibration_guard,
    )
    bsz = len(well_names)
    rot_tool = PoseSE3(xyz=(0.0, 0.0, 0.0), rpy=tool_rpy).rotation_matrix()

    def _poses_to_mats(pts_xyz: np.ndarray) -> np.ndarray:
        n_p = pts_xyz.shape[0]
        mats = np.broadcast_to(np.eye(4, dtype=np.float64), (n_p, 4, 4)).copy()
        mats[:, :3, :3] = rot_tool[None, :, :]
        mats[:, :3, 3] = pts_xyz
        return mats

    # 1. Batched IK for source + obstacle-clearing bridge bank + all B above-well & B plunge poses!
    is_gantry = isinstance(arm, OpentronsFlexGantry)
    bridge_pts = (
        np.array([[0.10, 0.18, float(above_xyz[0, 2])]], dtype=np.float64)
        if is_gantry
        else np.array(
            [
                [0.12, 0.06, max(0.31, float(above_xyz[0, 2]) + 0.11)],
                [0.16, 0.12, max(0.30, float(above_xyz[0, 2]) + 0.10)],
                [0.08, 0.16, max(0.32, float(above_xyz[0, 2]) + 0.12)],
            ],
            dtype=np.float64,
        )
    )
    n_br = bridge_pts.shape[0]
    hdr_mats = _poses_to_mats(np.vstack([src_xyz[None, :], bridge_pts]))
    q_hdr, ok_hdr = batch_dls_ik_se3(
        hdr_mats,
        arm,
        attached_tip_length_m=eff_tip,
        scene_3d=scene_3d,
        backend=bk,
        device=dev,
    )
    q_start = q_hdr[0]
    valid_bridges = q_hdr[1:][ok_hdr[1:]]
    seed_above = valid_bridges[0] if valid_bridges.shape[0] > 0 else q_start

    q_above, ok_above = batch_dls_ik_se3(
        _poses_to_mats(above_xyz),
        arm,
        q_seeds=seed_above[None, :],
        attached_tip_length_m=eff_tip,
        scene_3d=scene_3d,
        backend=bk,
        device=dev,
    )
    q_plunge, ok_plunge = batch_dls_ik_se3(
        _poses_to_mats(plunge_xyz),
        arm,
        q_seeds=q_above,
        attached_tip_length_m=eff_tip,
        scene_3d=scene_3d,
        backend=bk,
        device=dev,
    )

    # 2. Batched collision-free corridor selection across all B wells (uniform [B, 4, D] tensor)
    q_starts_b = np.broadcast_to(q_start[None, :], (bsz, arm.dof)).copy()
    direct_ok = batch_edge_free_se3_tensor(
        q_starts_b,
        q_above,
        arm,
        scene_3d,
        attached_tip_length_m=eff_tip,
        backend=bk,
        device=dev,
        dtype=dtype,
    )
    q_via = 0.5 * (q_starts_b + q_above)
    corridor_ok = direct_ok.copy()

    for jb in range(valid_bridges.shape[0]):
        need = np.flatnonzero(~corridor_ok)
        if need.size == 0:
            break
        qb = valid_bridges[jb]
        if not bool(
            batch_edge_free_se3_tensor(
                q_start[None, :],
                qb[None, :],
                arm,
                scene_3d,
                attached_tip_length_m=eff_tip,
                backend=bk,
                device=dev,
                dtype=dtype,
            )[0]
        ):
            continue
        qb_rep = np.broadcast_to(qb[None, :], (need.size, arm.dof))
        leg2_ok = batch_edge_free_se3_tensor(
            qb_rep,
            q_above[need],
            arm,
            scene_3d,
            attached_tip_length_m=eff_tip,
            backend=bk,
            device=dev,
            dtype=dtype,
        )
        hit_ids = need[leg2_ok]
        if hit_ids.size > 0:
            q_via[hit_ids] = qb[None, :]
            corridor_ok[hit_ids] = True

    # Fallback RRT-Connect only if an unusual custom obstacle blocks all overhead bridge corridors
    for b_rem in np.flatnonzero(~corridor_ok):
        rng_fb = np.random.default_rng(int(b_rem))
        raw_p = rrt_connect_se3(
            q_start, q_above[b_rem], rng_fb, arm=arm, scene_3d=scene_3d, attached_tip_length_m=eff_tip
        )
        if raw_p is not None:
            sp_p = shortcut_se3(raw_p, rng_fb, arm=arm, scene_3d=scene_3d, attached_tip_length_m=eff_tip)
            if len(sp_p) >= 2:
                q_via[b_rem] = sp_p[1] if len(sp_p) >= 3 else 0.5 * (sp_p[0] + sp_p[-1])
                corridor_ok[b_rem] = True

    plunge_ok = batch_edge_free_se3_tensor(
        q_above,
        q_plunge,
        arm,
        scene_3d,
        attached_tip_length_m=eff_tip,
        backend=bk,
        device=dev,
        dtype=dtype,
    )

    waypoints_bwd = np.stack([q_starts_b, q_via, q_above, q_plunge], axis=1)  # (B, 4, D)

    # 3. Batched adaptive Lipschitz continuous clearance certification along geometric curve q(u)!
    # Path-space TOPP-RA and ZV/ZVD/EI shaping preserve the exact geometric curve q(u), u in [0, 1].
    # If any trajectory has collision-free straight chords (corridor_ok & plunge_ok) whose 0.10 rad C3
    # corner blend cuts inside scene_3d.margin_m, tighten max_blend_b on just that subset!
    max_blend_b = np.full(bsz, 0.10, dtype=np.float64)
    min_cl_b = _certify_c3_curve_clearances(
        waypoints_bwd,
        max_blend_b,
        arm=arm,
        scene_3d=scene_3d,
        eff_tip=eff_tip,
        bk=bk,
        dev=dev,
        dtype=dtype,
    )
    for shrink_r in (0.015, 0.001):
        tight_c3 = np.flatnonzero(corridor_ok & plunge_ok & (min_cl_b <= float(scene_3d.margin_m)))
        if tight_c3.size == 0:
            break
        max_blend_b[tight_c3] = shrink_r
        min_cl_b[tight_c3] = _certify_c3_curve_clearances(
            waypoints_bwd[tight_c3],
            max_blend_b[tight_c3],
            arm=arm,
            scene_3d=scene_3d,
            eff_tip=eff_tip,
            bk=bk,
            dev=dev,
            dtype=dtype,
        )

    coll_free_b = (
        bool(ok_hdr[0])
        & ok_above
        & ok_plunge
        & corridor_ok
        & plunge_ok
        & (min_cl_b > float(scene_3d.margin_m))
    )

    # 4. Batched TOPP-RA / Minimum-Jerk + ZV/ZVD/EI Input Shaper across all B trajectories
    fill_h = float(fill_fraction) * lw_slosh.well_depth_m
    omega_11 = compute_bessel_slosh_omega(lw_slosh.well_radius_m, fill_h)
    zeta, _, _ = compute_viscous_slosh_damping(
        liquid.kinematic_viscosity_m2_s,
        lw_slosh.well_radius_m,
        fill_h,
        omega_11=omega_11,
        surface_film_factor=liquid.surface_film_factor,
    )
    shaper = design_input_shaper(shaper_kind, omega_11, zeta)

    t_bt, q_btd, qd_btd, qdd_btd, qddd_btd, durs_b = _batch_parameterize_and_shape(
        waypoints_bwd,
        qd_max=arm.qd_max,
        qdd_max=arm.qdd_max,
        qddd_max=arm.qddd_max,
        profile=profile,
        shaper=shaper,
        n_grid=n_grid,
        n_time_samples=n_time_samples,
        max_blend_radius=max_blend_b,
    )

    # 5. Batched 3D Lie-bracket well accelerations + fused nonlinear Bessel slosh across all B wells!
    acc_btk3 = batch_multi_well_accelerations_tensor(
        q_btd,
        qd_btd,
        qdd_btd,
        arm,
        well_offsets_xyz=lw_slosh.corner_offsets_xyz,
        attached_tip_length_m=eff_tip,
        backend=bk,
        device=dev,
        dtype=dtype,
    )
    dt_vec = durs_b / float(max(1, t_bt.shape[1] - 1))
    slosh_evals = batch_simulate_bessel_slosh_tensor(
        acc_btk3,
        dt_vec,
        well_radius_m=lw_slosh.well_radius_m,
        well_depth_m=lw_slosh.well_depth_m,
        fill_height_m=fill_h,
        liquid=liquid,
        backend=bk,
        device=dev,
        dtype=dtype,
    )

    peak_eta_b = np.array([ev.peak_meniscus_rise_m for ev in slosh_evals], dtype=np.float64)
    eta_ratio_b = np.array([ev.eta_over_headspace for ev in slosh_evals], dtype=np.float64)
    ringdown_b = np.array([ev.residual_ringdown_m for ev in slosh_evals], dtype=np.float64)
    spilled_b = np.array([ev.spilled for ev in slosh_evals], dtype=bool)

    # Active batched slosh-bound time-dilation on any high-acceleration trajectories (e.g. 10,000 rad/s^3 Panda)
    dil_accum = np.ones(bsz, dtype=np.float64)
    eff_eta_cap = float(np.clip(max_slosh_eta_ratio, 0.15, 0.98))
    for _ in range(4):
        over_slosh = np.flatnonzero(eta_ratio_b >= eff_eta_cap)
        if over_slosh.size == 0:
            break
        step_dil = np.maximum(1.22, np.sqrt(eta_ratio_b[over_slosh] / (0.72 * eff_eta_cap)))
        dil_accum[over_slosh] *= step_dil

        t_sub, q_sub, qd_sub, qdd_sub, qddd_sub, durs_sub = _batch_parameterize_and_shape(
            waypoints_bwd[over_slosh],
            qd_max=arm.qd_max,
            qdd_max=arm.qdd_max,
            qddd_max=arm.qddd_max,
            profile=profile,
            shaper=shaper,
            n_grid=n_grid,
            n_time_samples=n_time_samples,
            max_blend_radius=max_blend_b[over_slosh],
            slosh_dilation_b=dil_accum[over_slosh],
            fixed_n_out=int(t_bt.shape[1]),
        )
        t_bt[over_slosh] = t_sub
        q_btd[over_slosh] = q_sub
        qd_btd[over_slosh] = qd_sub
        qdd_btd[over_slosh] = qdd_sub
        qddd_btd[over_slosh] = qddd_sub
        durs_b[over_slosh] = durs_sub

        acc_sub = batch_multi_well_accelerations_tensor(
            q_sub,
            qd_sub,
            qdd_sub,
            arm,
            well_offsets_xyz=lw_slosh.corner_offsets_xyz,
            attached_tip_length_m=eff_tip,
            backend=bk,
            device=dev,
            dtype=dtype,
        )
        dt_sub = durs_sub / float(max(1, t_sub.shape[1] - 1))
        evals_sub = batch_simulate_bessel_slosh_tensor(
            acc_sub,
            dt_sub,
            well_radius_m=lw_slosh.well_radius_m,
            well_depth_m=lw_slosh.well_depth_m,
            fill_height_m=fill_h,
            liquid=liquid,
            backend=bk,
            device=dev,
            dtype=dtype,
        )
        for loc_k, glob_idx in enumerate(over_slosh):
            ev_k = evals_sub[loc_k]
            peak_eta_b[glob_idx] = ev_k.peak_meniscus_rise_m
            eta_ratio_b[glob_idx] = ev_k.eta_over_headspace
            ringdown_b[glob_idx] = ev_k.residual_ringdown_m
            spilled_b[glob_idx] = ev_k.spilled

    if HAS_TORCH and bk == "torch" and dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - t_start_wall
    total_wps = int(t_bt.size)
    traj_per_s = float(bsz) / max(elapsed, 1e-9)
    us_per_wp = (elapsed * 1e6) / float(max(1, total_wps))

    all_ok = bool(np.all(coll_free_b)) and not bool(np.any(spilled_b))
    return BatchWellPlanResult(
        status="OK" if all_ok else "INFEASIBLE",
        halt_reason=(None if all_ok else "COLLISION_OR_SLOSH_BOUND_VIOLATED"),
        backend=bk,
        device=dev,
        arm_name=arm.name,
        labware_id=labware_id,
        wells=well_names,
        t=t_bt,
        q=q_btd,
        qd=qd_btd,
        qdd=qdd_btd,
        qddd=qddd_btd,
        durations_s=durs_b,
        min_clearances_m=min_cl_b,
        collision_free_mask=coll_free_b,
        peak_meniscus_rises_m=peak_eta_b,
        eta_over_headspace=eta_ratio_b,
        residual_ringdown_m=ringdown_b,
        spilled_mask=spilled_b,
        bond_number=bo_val,
        slosh_model_status=slosh_status,
        elapsed_s=elapsed,
        trajectories_per_sec=traj_per_s,
        us_per_waypoint=us_per_wp,
    )


def plan_scalar_to_wells_reference(
    wells: Sequence[str],
    *,
    labware_id: Literal["96_well", "384_well"] = "96_well",
    arm: SerialChainSE3 = DEFAULT_UR5E,
    scene_3d: BenchScene3D = DEFAULT_SCENE_3D,
    plate: Optional[PlateGeometry] = None,
    source_xyz: Optional[Tuple[float, float, float]] = None,
    z_transit_m: Optional[float] = None,
    z_plunge_m: Optional[float] = None,
    attached_tip_length_m: Optional[float] = None,
    tool_rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    shaper_kind: ShaperKind = "ZVD",
    fill_fraction: float = 0.75,
    max_slosh_eta_ratio: float = 0.85,
    liquid: LiquidPhysicalSpec = LIQUID_CATALOG["water"],
    n_grid: int = 81,
    dt_s: float = 0.008,
) -> Dict[str, Any]:
    """Sequential per-well scalar reference planner for parity & Before-vs-After benchmarking."""
    t0 = time.perf_counter()
    _, well_names, src_xyz, above_xyz, plunge_xyz, eff_tip = _resolve_batch_plate_and_endpoints(
        labware_id,
        wells,
        arm,
        plate,
        source_xyz,
        z_transit_m,
        z_plunge_m,
        attached_tip_length_m,
        None,
    )
    lw_slosh = LABWARE_SLOSH_SPECS[labware_id]
    fill_h = float(fill_fraction) * lw_slosh.well_depth_m
    omega_11 = compute_bessel_slosh_omega(lw_slosh.well_radius_m, fill_h)
    zeta, _, _ = compute_viscous_slosh_damping(
        liquid.kinematic_viscosity_m2_s,
        lw_slosh.well_radius_m,
        fill_h,
        omega_11=omega_11,
        surface_film_factor=liquid.surface_film_factor,
    )
    shaper = design_input_shaper(shaper_kind, omega_11, zeta)
    free_fn = lambda qc: not in_collision_se3(qc, arm, scene_3d, attached_tip_length_m=eff_tip)

    start_pose = PoseSE3(xyz=(float(src_xyz[0]), float(src_xyz[1]), float(src_xyz[2])), rpy=tool_rpy)
    q_start = arm.dls_ik(start_pose, attached_tip_length_m=eff_tip, collision_free_fn=free_fn).q
    bridge_pose = PoseSE3(
        xyz=(0.16, 0.14, max(0.28, float(above_xyz[0, 2]) + 0.08)),
        rpy=tool_rpy,
    )
    q_bridge = arm.dls_ik(
        bridge_pose, q_seed=q_start, attached_tip_length_m=eff_tip, collision_free_fn=free_fn
    ).q

    min_cls: List[float] = []
    eta_ratios: List[float] = []
    durs: List[float] = []
    total_wps = 0
    n_safe = 0

    for idx, _ in enumerate(well_names):
        pa = PoseSE3(
            xyz=(float(above_xyz[idx, 0]), float(above_xyz[idx, 1]), float(above_xyz[idx, 2])),
            rpy=tool_rpy,
        )
        pp = PoseSE3(
            xyz=(float(plunge_xyz[idx, 0]), float(plunge_xyz[idx, 1]), float(plunge_xyz[idx, 2])),
            rpy=tool_rpy,
        )
        ik_a = arm.dls_ik(pa, q_seed=q_bridge, attached_tip_length_m=eff_tip, collision_free_fn=free_fn)
        ik_p = arm.dls_ik(pp, q_seed=ik_a.q, attached_tip_length_m=eff_tip, collision_free_fn=free_fn)

        if edge_free_se3(q_start, ik_a.q, arm, scene_3d, attached_tip_length_m=eff_tip):
            wp = [q_start, 0.5 * (q_start + ik_a.q), ik_a.q, ik_p.q]
        else:
            wp = [q_start, q_bridge, ik_a.q, ik_p.q]

        cl_m = path_min_clearance_se3(wp, arm, scene_3d, attached_tip_length_m=eff_tip)
        tp = parameterize_toppra(
            wp,
            qd_max=arm.qd_max,
            qdd_max=arm.qdd_max,
            qddd_max=arm.qddd_max,
            n_grid=n_grid,
            dt_s=dt_s,
        )
        shaped = shape_toppra_trajectory(tp, shaper)
        dt_eff = float(shaped.t[1] - shaped.t[0])
        acc_3d = arm.multi_well_accelerations_3d(
            shaped.t,
            shaped.q,
            shaped.qd,
            shaped.qdd,
            well_offsets_xyz=lw_slosh.corner_offsets_xyz,
            attached_tip_length_m=eff_tip,
        )
        slosh = simulate_nonlinear_bessel_slosh(
            acc_3d,
            dt_eff,
            well_radius_m=lw_slosh.well_radius_m,
            well_depth_m=lw_slosh.well_depth_m,
            fill_height_m=fill_h,
            liquid=liquid,
        )
        total_wps += int(shaped.t.size)
        min_cls.append(cl_m)
        eta_ratios.append(slosh.eta_over_headspace)
        durs.append(shaped.duration_s)
        if ik_a.success and ik_p.success and cl_m > scene_3d.margin_m and not slosh.spilled:
            n_safe += 1

    elapsed = time.perf_counter() - t0
    return {
        "n_wells": len(well_names),
        "n_safe": n_safe,
        "elapsed_s": elapsed,
        "trajectories_per_sec": len(well_names) / max(elapsed, 1e-9),
        "total_waypoints": total_wps,
        "us_per_waypoint": (elapsed * 1e6) / max(1, total_wps),
        "min_clearances_m": np.asarray(min_cls, dtype=np.float64),
        "eta_over_headspace": np.asarray(eta_ratios, dtype=np.float64),
        "durations_s": np.asarray(durs, dtype=np.float64),
    }


__all__ = [
    "BackendName",
    "BatchWellPlanResult",
    "HAS_TORCH",
    "ProfileKind",
    "batch_dls_ik_se3",
    "batch_edge_free_se3_tensor",
    "batch_fk_se3_tensor",
    "batch_in_collision_se3_tensor",
    "batch_min_clearance_se3_tensor",
    "batch_multi_well_accelerations_tensor",
    "batch_simulate_bessel_slosh_tensor",
    "plan_batch_to_wells",
    "plan_scalar_to_wells_reference",
    "resolve_tensor_backend",
]
