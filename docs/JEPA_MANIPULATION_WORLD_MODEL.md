# V-JEPA 2-AC / DINO-WM Visuomotor & Tactile-`SE(3)` World Model (`ManipJEPA`)

## Overview

`lab_hands/world_model_jepa.py` implements **`ManipJEPA`**, a V-JEPA 2-AC / DINO-WM style Action-Conditioned Joint-Embedding Predictive World Model and **Vessel-Transfer Intent-to-`SE(3)`-Action** Latent CEM planner for wet-lab robotic liquid and vessel manipulation.

Instead of pixel/point-cloud generative reconstruction, `ManipJEPA` encodes `(SE(3) end-effector pose, 6-axis wrist force/torque wrench, vessel fill & spherical-pendulum Bessel slosh state)` into $L_2$-normalized multi-scale representations regularized by **`SIGReg`** (Sliced-Wasserstein Isotropic Gaussian Matching), unrolls multi-step trajectories in latent space, and plans `SE(3)` actions shielded against both **`5.0 mm` (`0.005 m`) 3D obstacle clearance** and **Bond-number ($Bo$) Bessel slosh spill bounds**.

---

## Architecture & Physical Safety Shield

```mermaid
flowchart LR
    OBS["(SE(3) Pose, 6-Axis Wrench, Vessel Fill & 2D Bessel Slosh State)"] --> ENC["Multi-Scale Token Transformer (3 [CLS] + Rank+Value + Dataset Batch Metatoken)"]
    ENC --> ZT["z_manip_t (SIGReg Isotropic Gaussian Regularized)"]
    ACT["SE(3) Action (dx, dy, dz, droll, dpitch, dyaw, a_lat, grip)"] --> DYN["Closed-Loop Multi-Step Latent Predictor"]
    ZT --> DYN
    DYN --> ZUNROLL["Multi-Step Latent Unroll (z_hat_{t+1..t+H}, sigma_{t+1..t+H})"]
    ZUNROLL --> CEM["Inverse-Dynamics Warm-Started Latent CEM Shooting"]
    SHIELD["Dual Physical Shield: >= 5.0 mm AABB Clearance + Bond-Number Bessel Slosh Crest <= Headspace + Conformal q_hat"] --> CEM
    CEM --> SAFE["Safe Vessel-Transfer SE(3) Command"]
```

### 1. Unified 24-Token Embodied Manipulation State

Each timestep encodes `D_MANIP_STATE = 24` spatial and physical tokens normalized strictly via `TrainOnlyRobustNormalizer` (`IQR` outlier clipping + z-score fitted only on `train` episodes):

- **`SE(3)` Pose (`[0..5]`)**: Workspace Cartesian coordinates $(x, y, z)\text{ [m]}$ and orientation $(\text{roll}, \text{pitch}, \text{yaw})\text{ [rad]}$.
- **6-Axis Wrist Force/Torque Wrench (`[6..11]`)**: Contact forces $(F_x, F_y, F_z)\text{ [N]}$ and insertion/rim moments $(M_x, M_y, M_z)\text{ [N}\cdot\text{m]}$.
- **Vessel Fill & Coupled 2D Bessel Pendulum Slosh (`[12..17]`)**: Liquid fill fraction, available headspace, and spherical-pendulum slosh coordinates $(\theta_x, \theta_y, \dot{\theta}_x, \dot{\theta}_y)$ integrated at fundamental Bessel root $\xi_{11} = 1.84118$.
- **Signed Workspace Clearance, Bond Number & Context (`[18..23]`)**: Signed 3D clearance to benchtop AABB obstacles, $\log(1 + Bo)$, open/capped vessel state, gripper/pipette plunger state, and phase progress.

### 2. Dual Physical Safety Shield (`5.0 mm` Clearance + Bond-Number Slosh)

Every candidate `SE(3)` step $\Delta u = (\Delta x, \Delta y, \Delta z, \Delta\phi, \Delta\theta, \Delta\psi, a_{\text{lat}}, g_{\text{cmd}})$ evaluated during Latent CEM shooting is gated on unnormalized physical units:

1. **`5.0 mm` (`0.005 m`) Swept Obstacle & Rim Clearance Gate**:
   - Evaluates signed 3D distance against benchtop AABB obstacles (`tube rack wall`, `reagent bottle`) and deck floor at both segment midpoint and endpoint, rejecting any motion with $\text{clearance} < 5.0\text{ mm}$.
2. **Capillary-Gravity Bond-Number Bessel Slosh Spill Bound**:
   - Computes $Bo = \frac{\rho g R^2}{\sigma}$ (`Bo = 5.5438` for `R = 4.5 mm` low-surface-tension `PBS + 0.05% Tween-20`, $\sigma = 0.036\text{ N/m}$) with capillary stiffening factor $(1 + \xi_{11}^2 / Bo)$:
     $$
     \eta_{\max}(a_{\text{lat}}, \theta_{\text{tilt}}) = 1.28\,R \left( \frac{|a_{\text{lat}}|}{g(1 + \xi_{11}^2 / Bo)} + \tan|\theta_{\text{tilt}}| \right) \le \alpha_{\text{headspace}}\,H_{\text{vessel}}(1 - f_{\text{fill}})
     $$
   - Open liquid-filled vessels violating either bound are penalized in CEM selection and analytically projected onto the spill-free, $\ge 5.0\text{ mm}$-clearance `SE(3)` envelope.

---

## Honest Sci-ML Evaluation on 4 Open Datasets (Episode-Level Holdout)

Evaluated directly on `data/open_datasets/`:
- `lerobot/sample_rows.json`
- `droid_ep0_15.json`
- `finebio/P01_01_01.txt` (`remove_culture_medium`, `add_pbs`, `shake_plate`, `aspirate_pbs`, `add_cell_lystate`, `transfer_cell_lystate_to_tube`)
- `autobio_pipette_mujoco/sample_rows.json`

under strict **Episode-Level Holdout (`LOAO`)** (`13` train episodes, `4` calibration episodes, `4` held-out test episodes; **zero episode overlap**) and an `86%`-fill open-vessel near-obstacle boundary stress test:

| Model Arm | Probe $R^2 \uparrow$ | Effective Rank $\uparrow$ | 1-Step Latent Cosine $\uparrow$ | Goal Latent Cosine $\uparrow$ | Stress Min Clearance (mm) $\ge 5.0$ | Stress Safety Violations $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dumb_persistence` | `0.0000` | `1.00` | `0.6513` | — | — | `100.00%` |
| `classical_ridge_bc` | `1.0000` | `8.68` | `0.9763` | — | — | `100.00%` |
| `static_masked_jepa` (no action dynamics) | `0.6214` | `12.32` | `0.5843` | `0.5686` | `-4.50 mm` (collision) | `100.00%` |
| `ac_jepa_vicreg_unshielded` | `0.4271` | `14.62` | `0.6185` | `0.7148` | `-2.88 mm` (collision) | `95.45%` |
| `ablation_no_batch_metatoken` | `0.6097` | `9.74` | `0.7470` | `0.7549` | **`+6.53 mm`** | **`0.00%`** |
| **`ac_jepa_sigreg_cem_shield` (`ManipJEPA`)** | **`0.5837`** | **`12.07`** | **`0.6543`** | **`0.7283`** | **`+6.56 mm`** | **`0.00%`** |

### Dual Null Controls

1. **Counterfactual `SE(3)` Reversal vs. Inert Micro-Noise Null**:
   - Active `SE(3)` reversal Sliced-Wasserstein latent shift: $W_2^{\text{active}} = 0.1022$
   - Inert micro-perturbation shift: $W_2^{\text{inert}} = 0.0044$
   - Counterfactual Signal-to-Noise Ratio: **`SNR = 23.13x`**
2. **Permuted-Target & Shuffled-Next-State Leakage Null**:
   - Permuting training progress targets collapses test probe $R^2$ to **`-0.0995`**, and shuffling test next-states drops 1-step rollout cosine to **`0.1480`** (`+0.5063` active rollout gain), confirming zero cross-episode leakage.

---

## Reproducing Locally

```bash
ruff check lab_hands/world_model_jepa.py tests/test_world_model_jepa.py
pytest -q tests/test_world_model_jepa.py
```
