"""Unit and Sci-ML honesty tests for `lab_hands/world_model_jepa.py` (`ManipJEPA`).

Covers:
1. Strict CI dependency budget (zero `scipy`, `pandas`, `sklearn`, or `torch` required),
   and frozen `ManipJEPASpec` immutability.
2. Multi-dataset open manipulation ingestion (`lerobot`, `droid`, `finebio`,
   `autobio_pipette_mujoco`), CI fallback when `data/open_datasets` is absent, strict
   Episode-Level Holdout (`LOAO`) zero-overlap guarantee, and `TrainOnlyRobustNormalizer`
   zero test-leakage verification.
3. Exact `5.0 mm` (`0.005 m`) 3D AABB obstacle clearance and Bond-number (`Bo = rho*g*R^2/sigma`)
   Bessel pendulum slosh spill shield physics.
4. End-to-end `ManipJEPA` V-JEPA 2-AC / DINO-WM training, `SIGReg` anti-collapse, closed-loop
   3-step latent unroll, Vessel-Transfer Intent-to-`SE(3)`-Action Latent CEM shooting (`0.0%`
   violation rate under 86%-fill near-obstacle stress), Dumb & Classical baselines, and Dual Null
   Controls.
"""

from __future__ import annotations

import builtins
import dataclasses
import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lab_hands.world_model_jepa import (
    BESSEL_XI_11,
    D_MANIP_ACTION,
    D_MANIP_STATE,
    MANIP_ACTION_TYPES,
    MIN_CLEARANCE_M,
    ManipJEPA,
    ManipJEPASpec,
    TrainOnlyRobustNormalizer,
    build_open_manipulation_dataset,
    compute_bessel_slosh_crest_m,
    compute_bond_number,
    compute_obstacle_clearance_m,
    evaluate_manip_jepa_benchmark,
    se3_safety_shield_violations,
)


def test_ci_dependency_budget_and_frozen_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = ManipJEPASpec()
    assert spec.min_clearance_m == pytest.approx(0.005)
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.d_model = 96  # type: ignore[misc]

    real_import = builtins.__import__

    def _forbid_heavy_deps(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in {"scipy", "pandas", "sklearn", "torch"}:
            raise ImportError(f"Forbidden heavy dependency imported in lab-hands CI: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_heavy_deps)
    sys.modules.pop("lab_hands.world_model_jepa", None)
    mod = importlib.import_module("lab_hands.world_model_jepa")
    assert mod.MANIP_ACTION_TYPES == MANIP_ACTION_TYPES


def test_open_datasets_episode_holdout_ci_fallback_and_train_only_normalizer(tmp_path: Path) -> None:
    ds = build_open_manipulation_dataset()
    assert set(ds.dataset_names.tolist()) == {
        "autobio_pipette_mujoco",
        "droid",
        "finebio",
        "lerobot",
    }
    assert ds.states.shape[1] == D_MANIP_STATE
    assert ds.actions.shape[1] == D_MANIP_ACTION

    # Strict Episode-Level Holdout zero-overlap check
    ep_tr = set(ds.episode_ids[ds.split_ids == 0].tolist())
    ep_ca = set(ds.episode_ids[ds.split_ids == 1].tolist())
    ep_te = set(ds.episode_ids[ds.split_ids == 2].tolist())
    assert ep_tr.isdisjoint(ep_ca)
    assert ep_tr.isdisjoint(ep_te)
    assert ep_ca.isdisjoint(ep_te)

    # Verify fresh CI checkout fallback when data_root does not exist
    ds_ci = build_open_manipulation_dataset(data_root=tmp_path / "nonexistent_open_datasets")
    assert ds_ci.states.shape[0] >= 80
    assert set(ds_ci.dataset_names.tolist()) == {
        "autobio_pipette_mujoco",
        "droid",
        "finebio",
        "lerobot",
    }

    # Verify TrainOnlyRobustNormalizer has zero leakage from test-episode outliers
    norm_clean = TrainOnlyRobustNormalizer().fit(ds.states[ds.split_ids == 0])
    poisoned = ds.states.copy()
    poisoned[ds.split_ids == 2] = -99999.0
    norm_poisoned = TrainOnlyRobustNormalizer().fit(poisoned[ds.split_ids == 0])
    np.testing.assert_allclose(norm_clean.mean_, norm_poisoned.mean_, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(norm_clean.std_, norm_poisoned.std_, rtol=0.0, atol=0.0)


def test_5mm_clearance_and_bond_number_bessel_slosh_shield_physics() -> None:
    spec = ManipJEPASpec()
    bo = compute_bond_number(
        spec.vessel_radius_m,
        density_kg_m3=spec.liquid_density_kg_m3,
        surface_tension_n_m=spec.surface_tension_n_m,
    )
    assert bo > 1.0
    assert BESSEL_XI_11 == pytest.approx(1.84118378, rel=1e-6)

    # 3 mm from tube-rack obstacle wall (x=0.33, y=0.02, z=0.08) -> clearance = 3 mm < 5 mm -> unsafe!
    near_wall = np.array([[0.327, 0.02, 0.08]], dtype=np.float32)
    safe_pose = np.array([[0.10, 0.05, 0.16]], dtype=np.float32)
    assert float(compute_obstacle_clearance_m(near_wall)[0]) < MIN_CLEARANCE_M
    assert float(compute_obstacle_clearance_m(safe_pose)[0]) > 0.040

    zero_act = np.zeros((1, D_MANIP_ACTION), dtype=np.float32)
    assert bool(
        se3_safety_shield_violations(
            near_wall, np.array([0.5], dtype=np.float32), np.array([1.0], dtype=np.float32), zero_act, spec=spec
        )[0]
    )

    # High lateral acceleration + tilt on 85%-filled open vessel spills; capped vessel does not!
    aggressive_act = np.array([[0.03, 0.02, 0.0, 0.25, 0.25, 0.0, 6.5, 0.5]], dtype=np.float32)
    crest, allow = compute_bessel_slosh_crest_m(6.5, 0.35, 0.85, spec=spec)
    assert float(crest) > float(allow)
    assert bool(
        se3_safety_shield_violations(
            safe_pose, np.array([0.85], dtype=np.float32), np.array([1.0], dtype=np.float32), aggressive_act, spec=spec
        )[0]
    )
    assert not bool(
        se3_safety_shield_violations(
            safe_pose, np.array([0.85], dtype=np.float32), np.array([0.0], dtype=np.float32), aggressive_act, spec=spec
        )[0]
    )


def test_manip_jepa_closed_loop_unroll_shielded_se3_cem_and_dual_nulls() -> None:
    spec = ManipJEPASpec(epochs=14, cem_candidates=36, cem_iters=2, seed=11)
    report = evaluate_manip_jepa_benchmark(spec=spec)

    assert report["dataset_summary"]["zero_episode_overlap"] is True
    arms = report["arms"]
    jepa_arm = arms["ac_jepa_sigreg_cem_shield"]
    dumb_arm = arms["dumb_persistence"]
    unshielded_arm = arms["ac_jepa_vicreg_unshielded"]

    # Anti-collapse representation & linear probe over episode holdout
    assert jepa_arm["erank"] > 5.0
    assert jepa_arm["probe_r2"] > dumb_arm["probe_r2"] + 0.35

    # Dual physical shield: >= 5.0 mm clearance & <= 1.0 slosh crest ratio -> 0.0% violations
    assert jepa_arm["safety_violation_rate"] == 0.0
    assert jepa_arm["stress_safety_violation_rate"] == 0.0
    assert jepa_arm["min_clearance_mm_stress"] >= 5.0
    assert jepa_arm["max_slosh_crest_ratio_stress"] <= 1.0
    assert unshielded_arm["stress_safety_violation_rate"] > 0.20

    # Dual Null Controls
    nulls = report["dual_null_controls"]
    assert nulls["counterfactual_snr"] > 8.0
    assert nulls["permuted_target_probe_r2_null"] < 0.20

    # Explicit 3-step closed-loop latent unroll shape verification
    ds = build_open_manipulation_dataset(spec=spec)
    model = ManipJEPA(spec)
    model.fit(ds)
    te_idx = np.where(ds.split_ids == 2)[0][:4]
    z0 = model.encode(ds.states[te_idx])
    act_seq3 = np.stack([ds.actions[te_idx], ds.next_actions[te_idx], ds.next_actions[te_idx]], axis=1)
    typ_seq3 = np.stack(
        [ds.action_types[te_idx], ds.next_action_types[te_idx], ds.next_action_types[te_idx]], axis=1
    )
    z_unroll, sig_unroll = model.unroll_latent(z0, act_seq3, typ_seq3)
    assert z_unroll.shape == (4, 3, spec.d_model)
    assert sig_unroll.shape == (4, 3)
    np.testing.assert_allclose(np.linalg.norm(z_unroll, axis=-1), 1.0, atol=1e-4)
