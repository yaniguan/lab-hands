# Bimanual Action-to-SE(3) Manipulation DAG Compiler & Formal Verifier (`lab_hands.protocol_dag`)

`lab_hands/protocol_dag.py` implements Layer L1 bimanual manipulation compilation, LLM-to-DAG lowering with Counterexample-Guided Abstraction Refinement (CEGAR), `SE(3)` cobot kinematic lowering (`UR5e` / `Panda`), and formal physical interlock verification under the canonical **`autolab-protocol-dag/v1`** schema.

---

## 1. Architecture Overview

Traditional liquid-handling scripts serialize every benchtop action onto a single timeline, leaving a second cobot arm idle while the primary arm mounts tips, uncaps tubes, or transits across the deck. Conversely, naive parallel execution introduces physical race conditions: two arms colliding inside the same 3D tube-rack bore, aspirating through a closed screw-cap, vortexing an uncapped microcentrifuge tube, cross-tainting reagents on a shared pipette tip, or spilling open-meniscus microplates under high-acceleration moves.

`lab_hands.protocol_dag` resolves both challenges via four coupled layers:

1. **First-Class Resource Bimanual Step DAG (`BimanualProtocolDAG`, `autolab-protocol-dag/v1`)**:
   - Explicitly tracks actuators (`arm:left_arm`, `arm:right_arm`), container state (`container:<id>:holder`, `container:<id>:cap_state`, `container:<id>:volume`, `container:<id>:pose`, `container:<id>:agitation`), pipette/tip state (`pipette:<id>`, `arm:<arm>:pipette`, `arm:<arm>:tip_state`, `arm:<arm>:held_liquid`, `arm:<arm>:tip_taint`), and 3D fixture envelopes (`zone:<id>`).
   - Synthesizes minimal transitive-reduced Bernstein dependency edges (`RAW`, `WAR`, `WAW`), parallel execution wavefronts (`depth_layers`), critical-path makespan (`critical_path_s` vs `serial_makespan_s`), `parallelism_speedup`, deterministic `dag_sha256`, and JSON / Mermaid / Graphviz DOT exports.
2. **Pluggable LLM Adapter + Discourse Compiler + CEGAR Repair (`LLMBimanualDAGCompiler`)**:
   - Supports stdlib HTTPS JSON-schema structured extraction for OpenAI (`OPENAI_API_KEY`), Google Gemini (`GEMINI_API_KEY`), and Anthropic (`ANTHROPIC_API_KEY`), custom callable hooks for offline testing, and a deterministic wet-lab discourse parser. HTTP LLM backends have no default model: pass `model=...` (or `--model`) or set the `LLM_MODEL` environment variable.
   - Reorders retroactive temporal clauses (`"Before aspirating ..., uncap ... while attaching ..."` and `"X after Y"`), normalizes bench shorthands (`RT` -> `22 C`, `on ice` -> `4 C`, `0.1 mL` / `100 µL` -> `100.0 uL`, `3x mix`), **fails closed** (`VagueManipulationSpecError`) on ambiguous quantities (`"aspirate some buffer"`, `"add a splash"`, `"shake briefly"`), and repairs verifier counterexamples in up to `max_repairs=3` CEGAR rounds.
3. **Formal Bimanual Interlock & Confluence Verifier (`verify_bimanual_dag`)**:
   - Proves acyclicity via an integer topological rank certificate, certifies single-hand and 3D collision-zone exclusivity across all causally incomparable node pairs, simulates **all topological linearizations** to verify physical state invariants and **Bernstein Confluence**, and enforces Bessel `(1, 1)` open-vessel slosh & tilt bounds.
4. **6-DoF / 7-DoF `SE(3)` + Bessel/ZVD Motion Lowering (`lower_dag_to_se3_segments`)**:
   - Solves exact Product-of-Exponentials Damped Least-Squares IK (`DEFAULT_UR5E` / `DEFAULT_PANDA` via `SerialChainSE3.dls_ik`), builds C3 minimum-jerk joint trajectories, convolves `ZVD` input shapers on uncapped liquid transports, and audits 3D multi-well accelerations with `simulate_nonlinear_bessel_slosh`.

---

## 2. Bimanual Fork-Join-Fork Synchronization Barrier

In the canonical bimanual reagent transfer motif:
- **Wavefront 0 & 1 (Pre-Join Fork)**: `left_arm` grasps and uncaps `tube_A` **concurrently in parallel** with `right_arm` mounting `p200` and attaching sterile tip `p200_tip_1`.
- **Wavefront 2 (Synchronization Barrier / Join)**: Both arms converge via cross-arm `RAW` edges (`container:tube_A:cap_state` + `zone:tube_A` from `left_arm`, `arm:right_arm:tip_state` from `right_arm`) onto `aspirate(right_arm, source=tube_A, volume_ul=100)`.
- **Wavefront 3 & 4 (Post-Join Fork)**: Immediately after `aspirate` clears `zone:tube_A`, a `WAR` edge on `container:tube_A:cap_state` lets `left_arm` execute `close_cap(tube_A) -> vortex(tube_A, 5 s)` **in parallel** with `right_arm` executing `move_se3(plate_B) -> dispense(plate_B, 100 uL) -> drop_tip()`.

```mermaid
flowchart TD
    subgraph WF0["Wavefront 0 (Parallel Fork)"]
        n0["n0: grasp_container(left_arm, tube_A)"]
        n1["n1: pick_up_pipette(right_arm, p200)"]
    end
    subgraph WF1["Wavefront 1 (Parallel Prep)"]
        n2["n2: uncap(left_arm, tube_A)"]
        n3["n3: attach_tip(right_arm, p200_tip_1)"]
    end
    subgraph WF2["Wavefront 2 (Synchronization Barrier / Join)"]
        n4["n4: aspirate(right_arm, tube_A, 100 uL)"]
    end
    subgraph WF3["Wavefront 3 (Post-Join Parallel Fork)"]
        n5["n5: close_cap(left_arm, tube_A)"]
        n6["n6: move_se3(right_arm, plate_B)"]
    end
    subgraph WF4["Wavefront 4 (Concurrent Execution)"]
        n7["n7: vortex(left_arm, tube_A, 5 s)"]
        n8["n8: dispense(right_arm, plate_B, 100 uL)"]
    end
    subgraph WF5["Wavefront 5 (Cleanup)"]
        n9["n9: drop_tip(right_arm)"]
    end

    n0 -->|"RAW: container:tube_A:holder, arm:left_arm"| n2
    n1 -->|"RAW: arm:right_arm:pipette, arm:right_arm"| n3
    n2 -->|"RAW: container:tube_A:cap_state, zone:tube_A"| n4
    n3 -->|"RAW: arm:right_arm:tip_state, arm:right_arm"| n4
    n4 -->|"WAR: container:tube_A:cap_state, zone:tube_A"| n5
    n4 -->|"WAW: arm:right_arm"| n6
    n5 -->|"RAW: container:tube_A:cap_state, arm:left_arm"| n7
    n6 -->|"WAW: arm:right_arm, zone:plate_B"| n8
    n8 -->|"WAR: arm:right_arm:tip_state, arm:right_arm"| n9
```

For this 10-node protocol (`serial_makespan_s = 16.90 s`, `critical_path_s = 10.70 s`), concurrent bimanual execution achieves a **`1.58x` speedup** while preserving bit-identical final state across all **60 valid topological linearizations**.

---

## 3. SE(3) Kinematics & Bessel / ZVD Slosh Physics

### 3.1 Product-of-Exponentials `SE(3)` Cobot Lowering
Each arm $a \in \{\text{left\_arm}, \text{right\_arm}\}$ is modeled as an exact Product-of-Exponentials chain (`DEFAULT_UR5E` 6-DoF Standard-DH or `DEFAULT_PANDA` 7-DoF Craig Modified-DH in `lab_hands/kinematics_se3.py`):

$$T_a(q) = T_{\text{base},a} \left(\prod_{i=1}^{D} \exp\!\left([\mathcal{S}_i]\, q_i\right)\right) M_a \in SE(3)$$

Target zone poses $T_{\text{goal}} \in SE(3)$ (compensated by `attached_tip_length_m` along $-z_{\text{tool}}$ when a pipette tip is mounted) are solved via adaptive Levenberg-Marquardt Damped Least-Squares IK with null-space joint-limit centering and Yoshikawa manipulability maximization:

$$\Delta q = J_w(q)^\top \left(J_w(q) J_w(q)^\top + \lambda^2 I_6\right)^{-1} e_w + \left(I_D - J_w^\dagger J_w\right) \nabla \Phi(q)$$

### 3.2 Fundamental Cylindrical Bessel `(1, 1)` Mode & Stokes Damping
When transporting an uncapped liquid-containing vessel (`volume_ul > 0` and `cap_state == "open"`) of bore radius $R$, well depth $H$, liquid fill height $h$, and free headspace $h_{\text{free}} = H - h$, the antisymmetric `(1, 1)` gravity slosh mode has natural frequency ($\xi_{11} = 1.8411838$):

$$\omega_{11} = \sqrt{\frac{g\, \xi_{11}}{R} \tanh\!\left(\frac{\xi_{11}\, h}{R}\right)}$$

Viscous sidewall, bottom-wall, and interior Stokes boundary-layer damping $\zeta(\nu, R, h)$ is evaluated via Case & Parkinson (1957) / Ibrahim (2005) with oscillatory Reynolds number $\text{Re}_s = \omega_{11} R^2 / \nu$ and Miles surfactant film factor $c_{\text{film}}$.

### 3.3 Freeboard Lateral Acceleration Ceiling & `ZVD` Input Shaping
Under effective lateral acceleration $a_{\text{lat}} = a_{\text{xy,peak}} + g \sin|\theta_{\text{tilt}}|$ and dynamic pulse amplification $D(\text{shaper}, \zeta)$, the peak meniscus inclination and wall rise satisfy:

$$\tan\theta_{\max} = \frac{a_{\text{lat}}\, D(\text{shaper}, \zeta)}{g}, \qquad \eta_{\max} = R \tan\theta_{\max} \le 0.70\, h_{\text{free}}$$

yielding the formal lateral acceleration bound:

$$a_{\text{lat}} \le a_{\text{slosh,max}} = \frac{0.70\, g\, (H - h)}{R\, D(\text{shaper}, \zeta)}$$

- **Unshaped (`shaper = "none"`)**: Deceleration constructively superposes with acceleration, giving $D \approx 1 + e^{-\zeta\pi/\sqrt{1-\zeta^2}} \approx 1.95$, rejecting brisk open-plate moves.
- **Zero-Vibration-Derivative (`shaper = "ZVD"`)**: Convolving the trajectory with the 3-impulse Singer-Seering shaper ($K = e^{-\zeta\pi/\sqrt{1-\zeta^2}}$, $\Delta t = \pi / (\omega_{11}\sqrt{1-\zeta^2})$):

$$A_1 = \frac{1}{(1+K)^2}, \quad A_2 = \frac{2K}{(1+K)^2}, \quad A_3 = \frac{K^2}{(1+K)^2} \quad \text{at} \quad t \in \{0,\, \Delta t,\, 2\Delta t\}$$

drives both $V(\omega_{11}, \zeta) = 0$ and $\partial V / \partial \omega \big|_{\omega_{11}} = 0$, suppressing residual slosh even under $\pm 15\%$ fill-height uncertainty while halving peak lateral acceleration.

---

## 4. Formal Interlock & Confluence Invariants (`verify_bimanual_dag`)

`verify_bimanual_dag(dag)` produces a `BimanualVerificationReport` checking four formal proof obligations:

1. **Topological Rank Acyclicity Certificate (`CYCLE_OR_RANK_VIOLATION`)**:
   - Verifies $\forall (u \to v) \in E,\; \tau(u) < \tau(v) \in \mathbb{Z}$ and absence of Kahn residual cycles.
2. **Single-Hand & 3D Workspace Collision-Zone Exclusivity**:
   - Computes exact transitive reachability $\prec$. For every causally incomparable pair $u \parallel v$ ($\neg(u \prec v) \land \neg(v \prec u)$):
     * `u.arm != v.arm` (`SINGLE_HAND_EXCLUSIVITY_VIOLATION`)
     * `u.collision_zone != v.collision_zone` and disjoint containers (`COLLISION_ZONE_EXCLUSIVITY_VIOLATION`)
     * Bernstein's concurrency condition $(W_u \cap R_v) \cup (R_u \cap W_v) \cup (W_u \cap W_v) = \emptyset$ (`BERNSTEIN_HAZARD_RACE`)
3. **Physical State Invariants & Bernstein Confluence Across All Linearizations**:
   - Simulates valid topological linearizations $\pi_1, \dots, \pi_M$ (including left-first and right-first extremal wavefront schedules and exact backtracking enumeration):
     * `cap_open_before_pipette` (`CAP_CLOSED_DURING_PIPETTE`): rejects `aspirate`, `dispense`, or `mix` on a `"closed"` container.
     * `cap_closed_before_vortex_or_centrifuge` (`CAP_OPEN_DURING_AGITATION`): rejects `vortex` or `centrifuge` on an `"open"` container.
     * `tip_attached_before_liquid_transfer` (`MISSING_TIP_BEFORE_LIQUID_OP`) and cross-reagent contamination guard (`CROSS_REAGENT_TIP_CONTAMINATION`).
     * Container `[0, capacity_ul]` bounds and global mass conservation $\sum V_{\text{containers}} + \sum V_{\text{held}} + V_{\text{waste}} = V_{\text{init}}$ (`VOLUME_BOUNDS_OR_CONSERVATION_VIOLATION`).
     * **Bernstein Confluence (`NON_CONFLUENT_LINEARIZATIONS`)**: proves $\text{State}(\pi_k) \equiv \text{State}(\pi_0)$ for every valid topological schedule $\pi_k$.
4. **Open-Vessel Slosh & Tilt Bounds (`SLOSH_LATERAL_ACCEL_EXCEEDED`, `SLOSH_TILT_ANGLE_EXCEEDED`)**:
   - Enforces $|\theta_{\text{tilt}}| \le 2.0^\circ$ and $a_{\text{lat}} \le a_{\text{slosh,max}}$ on every move carrying an uncapped container with `volume_ul > 0`.

---

## 5. CLI Usage

```powershell
# 1. Run canonical bimanual fork-join-fork demo + UR5e SE(3) lowering summary
python -m lab_hands.protocol_dag --format summary

# 2. Export Mermaid flowchart TD diagram
python -m lab_hands.protocol_dag --format mermaid

# 3. Compile non-standard retroactive + concurrent prose onto dual 7-DoF Panda arms
python -m lab_hands.protocol_dag --robot panda --instruction "Before aspirating 100 uL water from tube_A into plate_B, uncap tube_A with the left arm while attaching a sterile tip on the right arm; afterwards recap and vortex tube_A for 5 s while dispensing into plate_B"

# 4. Verify an existing autolab-protocol-dag/v1 JSON artifact
python -m lab_hands.protocol_dag --verify-json path/to/dag.json --format summary
```
