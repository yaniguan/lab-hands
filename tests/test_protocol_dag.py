"""Comprehensive unit tests for `lab_hands.protocol_dag` (`autolab-protocol-dag/v1`)."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.request

import pytest

from lab_hands.protocol_dag import (
    LABWARE_SLOSH_CATALOG,
    SCHEMA_VERSION,
    BimanualCompilationError,
    BimanualEdge,
    BimanualNode,
    BimanualProtocolDAG,
    ContainerSpec,
    LLMBimanualBackend,
    LLMBimanualDAGCompiler,
    PipetteSpec,
    SingleHandActuatorRule,
    SloshSpeedCeilingRule,
    UnitShorthandCanonicalRule,
    VagueManipulationSpecError,
    build_bimanual_dag_from_steps,
    build_canonical_fork_join_demo_dag,
    compile_bimanual_instructions,
    compute_bessel_slosh_ceiling,
    lower_dag_to_se3_segments,
    main,
    verify_bimanual_dag,
)


# ---------------------------------------------------------------------------
# 1. Bimanual Fork-Join-Fork Topology, Exporters & Transitive Reduction
# ---------------------------------------------------------------------------


def test_canonical_fork_join_fork_topology_and_speedup() -> None:
    dag = build_canonical_fork_join_demo_dag()
    assert dag.schema_version == SCHEMA_VERSION
    assert dag.is_acyclic is True
    assert len(dag.nodes) == 10
    assert len(dag.depth_layers) == 6

    # Wavefront 0 (Fork): left grasps tube_A || right picks up pipette
    assert set(dag.depth_layers[0]) == {"n0_grasp_tube_A", "n1_pickup_p200"}
    # Wavefront 1: left uncaps tube_A || right attaches tip
    assert set(dag.depth_layers[1]) == {"n2_uncap_tube_A", "n3_attach_tip"}
    # Wavefront 2 (Synchronization Barrier / Join): right aspirates from tube_A
    assert dag.depth_layers[2] == ["n4_aspirate_tube_A"]
    # Wavefront 3 (Post-Join Fork): left recaps tube_A || right moves SE(3) to plate_B
    assert set(dag.depth_layers[3]) == {"n5_recap_tube_A", "n6_move_to_plate_B"}
    # Wavefront 4 (Concurrent Execution): left vortexes tube_A || right dispenses into plate_B
    assert set(dag.depth_layers[4]) == {"n7_vortex_tube_A", "n8_dispense_plate_B"}
    # Wavefront 5: right drops tip
    assert dag.depth_layers[5] == ["n9_drop_tip"]

    assert dag.serial_makespan_s > dag.critical_path_s
    assert dag.parallelism_speedup > 1.3
    assert len(dag.dag_sha256) == 64

    report = verify_bimanual_dag(dag)
    assert report.verified is True
    assert report.confluence_verified is True
    assert report.linearizations_checked == 60
    assert report.all_linearizations_exhausted is True


def test_dag_json_roundtrip_mermaid_dot_and_transitive_reduction() -> None:
    dag = build_canonical_fork_join_demo_dag()
    as_json = dag.to_json()
    reloaded = BimanualProtocolDAG.from_dict(json.loads(as_json))
    assert reloaded.dag_sha256 == dag.dag_sha256
    assert reloaded.depth_layers == dag.depth_layers
    assert reloaded.parallelism_speedup == pytest.approx(dag.parallelism_speedup)

    mermaid = dag.to_mermaid()
    assert mermaid.startswith("flowchart TD")
    assert "Wavefront 2" in mermaid
    assert "RAW:" in mermaid

    dot = dag.to_dot()
    assert "digraph BimanualProtocolDAG" in dot
    assert "rank=same;" in dot

    # Add a redundant transitive shortcut edge n0 -> n4 and verify transitive_reduction strips it
    extra_edges = list(dag.edges) + [
        BimanualEdge(source="n0_grasp_tube_A", target="n4_aspirate_tube_A", hazard_kind="WAW", resources=("zone:tube_A",))
    ]
    unreduced = BimanualProtocolDAG(
        protocol_id=dag.protocol_id,
        nodes=dag.nodes,
        edges=tuple(extra_edges),
        containers=dag.containers,
        pipettes=dag.pipettes,
    )
    assert len(unreduced.edges) == len(dag.edges) + 1
    reduced = unreduced.transitive_reduction()
    assert len(reduced.edges) == len(dag.edges)
    assert reduced.depth_layers == dag.depth_layers


# ---------------------------------------------------------------------------
# 2. Natural-Language Compilation, Retroactive Clauses & Shorthands
# ---------------------------------------------------------------------------


def test_retroactive_and_parallel_prose_compilation() -> None:
    prose = (
        "Before aspirating 100 uL water from tube_A into plate_B, "
        "uncap tube_A with the left arm while attaching a sterile tip on the right arm; "
        "afterwards recap and vortex tube_A for 5 s while dispensing into plate_B"
    )
    res = compile_bimanual_instructions(prose, robot_model="ur5e")
    assert res.verification.verified is True
    assert res.verification.confluence_verified is True
    assert res.dag.parallelism_speedup > 1.3
    assert len(res.se3_segments) == len(res.dag.nodes)

    final_state = res.verification.canonical_final_state
    assert final_state is not None
    assert final_state["containers"]["tube_A"]["cap_state"] == "closed"
    assert final_state["containers"]["tube_A"]["volume_ul"] == pytest.approx(400.0)
    assert final_state["containers"]["tube_A"]["vortexed_s"] == pytest.approx(5.0)
    assert final_state["containers"]["plate_B"]["volume_ul"] == pytest.approx(100.0)
    assert final_state["ejected_tips_count"] == 1


def test_after_clause_shorthand_units_and_mix_cycles() -> None:
    prose = (
        "Dispense 0.1 mL PBS into plate_B at RT with 3x mix "
        "after aspirating 100 µL PBS from tube_A on ice"
    )
    res = compile_bimanual_instructions(prose, lower_se3=False)
    assert res.verification.verified is True
    ops = [n.op for n in res.dag.nodes]
    assert "uncap" in ops
    assert "attach_tip" in ops
    assert "aspirate" in ops
    assert "dispense" in ops
    assert "mix" in ops

    asp_node = next(n for n in res.dag.nodes if n.op == "aspirate")
    disp_node = next(n for n in res.dag.nodes if n.op == "dispense")
    mix_node = next(n for n in res.dag.nodes if n.op == "mix")
    assert asp_node.volume_ul == pytest.approx(100.0)
    assert asp_node.temperature_c == pytest.approx(4.0)
    assert disp_node.volume_ul == pytest.approx(100.0)
    assert disp_node.temperature_c == pytest.approx(22.0)
    assert mix_node.mix_cycles == 3

    # Verify aspirate strictly precedes dispense in topological order
    assert res.dag.topological_rank[asp_node.node_id] < res.dag.topological_rank[disp_node.node_id]


def test_multi_tube_sequential_bimanual_prose_compilation() -> None:
    prose = (
        "Uncap tube_A with the left arm while attaching a sterile tip on the right arm; "
        "transfer 50 uL water from tube_A into plate_B; "
        "then uncap tube_C with the left arm while attaching a fresh tip on the right arm; "
        "transfer 40 uL glycerol from tube_C into plate_B"
    )
    res = compile_bimanual_instructions(prose, lower_se3=True, robot_model="ur5e")
    assert res.verification.verified is True
    final_c = res.verification.canonical_final_state["containers"]  # type: ignore[index]
    assert final_c["tube_A"]["cap_state"] == "closed"
    assert final_c["tube_C"]["cap_state"] == "closed"
    assert final_c["plate_B"]["volume_ul"] == pytest.approx(90.0)
    assert res.verification.canonical_final_state["ejected_tips_count"] == 2  # type: ignore[index]


def test_unit_shorthand_canonical_rule_direct() -> None:
    assert UnitShorthandCanonicalRule.parse_volume_ul("500 nL") == pytest.approx(0.5)
    assert UnitShorthandCanonicalRule.parse_volume_ul("100 µL") == pytest.approx(100.0)
    assert UnitShorthandCanonicalRule.parse_volume_ul("0.25 mL") == pytest.approx(250.0)
    assert UnitShorthandCanonicalRule.parse_duration_s("250 ms") == pytest.approx(0.25)
    assert UnitShorthandCanonicalRule.parse_duration_s("for 5 s") == pytest.approx(5.0)
    assert UnitShorthandCanonicalRule.parse_duration_s("2 min") == pytest.approx(120.0)
    assert UnitShorthandCanonicalRule.parse_duration_s("overnight") == pytest.approx(43200.0)
    assert UnitShorthandCanonicalRule.parse_temperature_c("incubate at RT") == pytest.approx(22.0)
    assert UnitShorthandCanonicalRule.parse_temperature_c("keep on ice-bath") == pytest.approx(4.0)
    assert UnitShorthandCanonicalRule.parse_temperature_c("chill to -20°C") == pytest.approx(-20.0)
    assert UnitShorthandCanonicalRule.parse_mix_cycles("pipette up and down 5 times") == 5


def test_single_hand_actuator_rule_normalization() -> None:
    assert SingleHandActuatorRule.normalize_arm("left_hand") == "left_arm"
    assert SingleHandActuatorRule.normalize_arm("L-arm") == "left_arm"
    assert SingleHandActuatorRule.normalize_arm("right_hand") == "right_arm"
    assert SingleHandActuatorRule.normalize_arm("R-arm") == "right_arm"
    with pytest.raises(ValueError, match="Unknown bimanual actuator"):
        SingleHandActuatorRule.normalize_arm("third_tentacle")


# ---------------------------------------------------------------------------
# 3. Fail-Closed Vague-Quantity Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "vague_text",
    [
        "aspirate some buffer from tube_A into plate_B",
        "add a splash of water to plate_B with the right arm",
        "vortex tube_A briefly with the left arm",
        "shake briefly and dispense a few drops into plate_B",
        "aspirate water from tube_A into plate_B",
        "   ",
    ],
)
def test_vague_quantity_fail_closed_rejection(vague_text: str) -> None:
    with pytest.raises(VagueManipulationSpecError):
        compile_bimanual_instructions(vague_text, lower_se3=False)


# ---------------------------------------------------------------------------
# 4. Formal Verifier Rejection Tests (Cycles, Races, Cap, Tip, Volume, Slosh)
# ---------------------------------------------------------------------------


def test_verifier_rejects_cyclic_dag_and_invalid_rank_witness() -> None:
    n0 = BimanualNode(node_id="u", op="grasp_container", arm="left_arm", container="tube_A")
    n1 = BimanualNode(node_id="v", op="uncap", arm="left_arm", container="tube_A")
    n2 = BimanualNode(node_id="w", op="close_cap", arm="left_arm", container="tube_A")
    cyclic = BimanualProtocolDAG(
        protocol_id="cyclic_test",
        nodes=(n0, n1, n2),
        edges=(
            BimanualEdge("u", "v", "RAW"),
            BimanualEdge("v", "w", "RAW"),
            BimanualEdge("w", "u", "WAR"),
        ),
    )
    rep_cycle = verify_bimanual_dag(cyclic)
    assert rep_cycle.verified is False
    assert rep_cycle.rank_certificate_valid is False
    assert any(v.code == "CYCLE_OR_RANK_VIOLATION" for v in rep_cycle.violations)

    # Acyclic graph but corrupted rank certificate tau(u)=5 >= tau(v)=1
    bad_rank = BimanualProtocolDAG(
        protocol_id="bad_rank_test",
        nodes=(n0, n1),
        edges=(BimanualEdge("u", "v", "RAW"),),
        explicit_topological_rank={"u": 5, "v": 1},
    )
    rep_rank = verify_bimanual_dag(bad_rank)
    assert rep_rank.verified is False
    assert rep_rank.rank_certificate_valid is False
    assert any(v.code == "CYCLE_OR_RANK_VIOLATION" for v in rep_rank.violations)


def test_verifier_rejects_self_loop_and_dangling_edge() -> None:
    n0 = BimanualNode(node_id="u", op="grasp_container", arm="left_arm", container="tube_A")
    self_loop_dag = BimanualProtocolDAG(
        protocol_id="self_loop",
        nodes=(n0,),
        edges=(BimanualEdge("u", "u", "WAW"),),
    )
    rep_loop = verify_bimanual_dag(self_loop_dag)
    assert rep_loop.verified is False
    assert any(v.code == "CYCLE_OR_RANK_VIOLATION" for v in rep_loop.violations)

    dangling_dag = BimanualProtocolDAG(
        protocol_id="dangling",
        nodes=(n0,),
        edges=(BimanualEdge("u", "nonexistent_node", "RAW"),),
    )
    rep_dang = verify_bimanual_dag(dangling_dag)
    assert rep_dang.verified is False
    assert any(v.code == "INVALID_EDGE_ENDPOINT" for v in rep_dang.violations)


def test_verifier_rejects_concurrent_same_arm_race() -> None:
    # Both nodes use left_arm in distinct zones with NO causal edge between them
    n0 = BimanualNode(node_id="a", op="grasp_container", arm="left_arm", container="tube_A")
    n1 = BimanualNode(node_id="b", op="move_se3", arm="left_arm", target="zone:hotel")
    racy_arm_dag = BimanualProtocolDAG(protocol_id="same_arm_race", nodes=(n0, n1), edges=())

    rep = verify_bimanual_dag(racy_arm_dag)
    assert rep.verified is False
    assert rep.exclusivity_valid is False
    assert any(v.code == "SINGLE_HAND_EXCLUSIVITY_VIOLATION" for v in rep.violations)


def test_verifier_rejects_concurrent_bimanual_collision_zone_race() -> None:
    # left_arm uncaps tube_A while right_arm simultaneously aspirates from tube_A (same 3D zone:tube_A!)
    containers = {
        "tube_A": ContainerSpec("tube_A", cap_state="open", volume_ul=500.0, capacity_ul=1500.0),
    }
    pipettes = {
        "p200": PipetteSpec("p200", capacity_ul=200.0, initial_arm="right_arm", tip_attached=True),
    }
    n_left = BimanualNode(node_id="left_uncap", op="uncap", arm="left_arm", container="tube_A")
    n_right = BimanualNode(
        node_id="right_asp", op="aspirate", arm="right_arm", source="tube_A", pipette_id="p200", volume_ul=50.0
    )
    zone_race_dag = BimanualProtocolDAG(
        protocol_id="bimanual_zone_race",
        nodes=(n_left, n_right),
        edges=(),
        containers=containers,
        pipettes=pipettes,
    )
    rep = verify_bimanual_dag(zone_race_dag)
    assert rep.verified is False
    assert rep.exclusivity_valid is False
    assert any(v.code == "COLLISION_ZONE_EXCLUSIVITY_VIOLATION" for v in rep.violations)


def test_verifier_rejects_pipetting_into_capped_tube() -> None:
    containers = {
        "tube_A": ContainerSpec("tube_A", cap_state="closed", volume_ul=500.0, capacity_ul=1500.0),
    }
    pipettes = {
        "p200": PipetteSpec("p200", capacity_ul=200.0, initial_arm="right_arm", tip_attached=True),
    }
    nodes = [
        BimanualNode(node_id="asp_closed", op="aspirate", arm="right_arm", source="tube_A", pipette_id="p200", volume_ul=50.0),
    ]
    dag = build_bimanual_dag_from_steps(nodes, containers=containers, pipettes=pipettes)
    rep = verify_bimanual_dag(dag)
    assert rep.verified is False
    assert rep.state_invariants_valid is False
    assert any(v.code == "CAP_CLOSED_DURING_PIPETTE" for v in rep.violations)


@pytest.mark.parametrize("agitate_op", ["vortex", "centrifuge"])
def test_verifier_rejects_agitating_uncapped_tube(agitate_op: str) -> None:
    containers = {
        "tube_A": ContainerSpec("tube_A", cap_state="closed", volume_ul=500.0, capacity_ul=1500.0),
    }
    nodes = [
        BimanualNode(node_id="n0", op="grasp_container", arm="left_arm", container="tube_A"),
        BimanualNode(node_id="n1", op="uncap", arm="left_arm", container="tube_A"),
        BimanualNode(node_id="n2", op=agitate_op, arm="left_arm", container="tube_A", duration_s=5.0),
    ]
    dag = build_bimanual_dag_from_steps(nodes, containers=containers)
    rep = verify_bimanual_dag(dag)
    assert rep.verified is False
    assert rep.state_invariants_valid is False
    assert any(v.code == "CAP_OPEN_DURING_AGITATION" for v in rep.violations)


def test_verifier_rejects_tipless_aspirate() -> None:
    containers = {
        "tube_A": ContainerSpec("tube_A", cap_state="open", volume_ul=500.0, capacity_ul=1500.0),
    }
    nodes = [
        BimanualNode(node_id="n0", op="pick_up_pipette", arm="right_arm", pipette_id="p200"),
        BimanualNode(node_id="n1", op="aspirate", arm="right_arm", source="tube_A", pipette_id="p200", volume_ul=50.0),
    ]
    dag = build_bimanual_dag_from_steps(nodes, containers=containers)
    rep = verify_bimanual_dag(dag)
    assert rep.verified is False
    assert any(v.code == "MISSING_TIP_BEFORE_LIQUID_OP" for v in rep.violations)


def test_verifier_rejects_cross_reagent_tip_contamination() -> None:
    containers = {
        "tube_A": ContainerSpec("tube_A", cap_state="open", volume_ul=500.0, capacity_ul=1500.0, liquid_id="water"),
        "tube_C": ContainerSpec("tube_C", cap_state="open", volume_ul=500.0, capacity_ul=1500.0, liquid_id="glycerol_50pct"),
        "plate_B": ContainerSpec("plate_B", labware_kind="96_well", cap_state="open", volume_ul=0.0, capacity_ul=360.0),
    }
    nodes = [
        BimanualNode(node_id="n0", op="pick_up_pipette", arm="right_arm", pipette_id="p200"),
        BimanualNode(node_id="n1", op="attach_tip", arm="right_arm", pipette_id="p200", tip_id="t1"),
        BimanualNode(node_id="n2", op="aspirate", arm="right_arm", source="tube_A", pipette_id="p200", volume_ul=50.0),
        BimanualNode(node_id="n3", op="dispense", arm="right_arm", target="plate_B", pipette_id="p200", volume_ul=50.0),
        # Reuses tainted water tip in glycerol_50pct tube_C without drop_tip!
        BimanualNode(node_id="n4", op="aspirate", arm="right_arm", source="tube_C", pipette_id="p200", volume_ul=50.0),
    ]
    dag = build_bimanual_dag_from_steps(nodes, containers=containers)
    rep = verify_bimanual_dag(dag)
    assert rep.verified is False
    assert any(v.code == "CROSS_REAGENT_TIP_CONTAMINATION" for v in rep.violations)


def test_verifier_rejects_container_underflow_and_overflow() -> None:
    containers = {
        "tube_A": ContainerSpec("tube_A", cap_state="open", volume_ul=80.0, capacity_ul=1500.0),
        "plate_B": ContainerSpec("plate_B", labware_kind="96_well", cap_state="open", volume_ul=300.0, capacity_ul=360.0),
    }
    pipettes = {
        "p200": PipetteSpec("p200", capacity_ul=200.0, initial_arm="right_arm", tip_attached=True),
    }
    # Aspirate 120 uL from 80 uL source (underflow) and dispense 120 uL into 300/360 uL well (overflow)
    nodes = [
        BimanualNode(node_id="n0", op="aspirate", arm="right_arm", source="tube_A", pipette_id="p200", volume_ul=120.0),
        BimanualNode(node_id="n1", op="dispense", arm="right_arm", target="plate_B", pipette_id="p200", volume_ul=120.0),
    ]
    dag = build_bimanual_dag_from_steps(nodes, containers=containers, pipettes=pipettes)
    rep = verify_bimanual_dag(dag)
    assert rep.verified is False
    assert any(v.code == "VOLUME_BOUNDS_OR_CONSERVATION_VIOLATION" for v in rep.violations)


def test_verifier_rejects_unshaped_slosh_spill_and_tilt_on_open_liquid_plate() -> None:
    containers = {
        "plate_B": ContainerSpec(
            "plate_B", labware_kind="96_well", cap_state="open", volume_ul=270.0, capacity_ul=360.0, liquid_id="water"
        ),
    }
    nodes_high_g = [
        BimanualNode(node_id="n0", op="grasp_container", arm="left_arm", container="plate_B"),
        BimanualNode(
            node_id="n1",
            op="transport_container",
            arm="left_arm",
            container="plate_B",
            target="zone:hotel",
            duration_s=0.35,
            peak_lat_accel_m_s2=5.8,
            input_shaper="none",
        ),
    ]
    dag_high_g = build_bimanual_dag_from_steps(nodes_high_g, containers=containers)
    rep_g = verify_bimanual_dag(dag_high_g)
    assert rep_g.verified is False
    assert rep_g.slosh_bounds_valid is False
    assert any(v.code == "SLOSH_LATERAL_ACCEL_EXCEEDED" for v in rep_g.violations)

    nodes_tilted = [
        BimanualNode(node_id="n0", op="grasp_container", arm="left_arm", container="plate_B"),
        BimanualNode(
            node_id="n1",
            op="transport_container",
            arm="left_arm",
            container="plate_B",
            target="zone:hotel",
            duration_s=2.0,
            peak_lat_accel_m_s2=1.0,
            tool_tilt_deg=6.5,
            input_shaper="ZVD",
        ),
    ]
    dag_tilt = build_bimanual_dag_from_steps(nodes_tilted, containers=containers)
    rep_tilt = verify_bimanual_dag(dag_tilt)
    assert rep_tilt.verified is False
    assert any(v.code == "SLOSH_TILT_ANGLE_EXCEEDED" for v in rep_tilt.violations)


def test_verifier_accepts_zvd_shaped_open_plate_and_high_g_capped_tube() -> None:
    containers = {
        "plate_B": ContainerSpec(
            "plate_B", labware_kind="96_well", cap_state="open", volume_ul=270.0, capacity_ul=360.0, liquid_id="water"
        ),
        "tube_A": ContainerSpec(
            "tube_A", labware_kind="tube_1_5ml", cap_state="closed", volume_ul=1200.0, capacity_ul=1500.0, liquid_id="water"
        ),
    }
    bounds = compute_bessel_slosh_ceiling(
        labware_kind="96_well", volume_ul=270.0, capacity_ul=360.0, liquid_id="water", input_shaper="ZVD"
    )
    assert "96_well" in LABWARE_SLOSH_CATALOG
    safe_acc = 0.65 * bounds["max_slosh_accel_m_s2"]

    nodes = [
        BimanualNode(node_id="n0", op="grasp_container", arm="left_arm", container="plate_B"),
        BimanualNode(
            node_id="n1",
            op="transport_container",
            arm="left_arm",
            container="plate_B",
            target="zone:hotel",
            duration_s=1.8,
            peak_lat_accel_m_s2=safe_acc,
            input_shaper="ZVD",
        ),
        # Capped tube can move briskly on right_arm without open-meniscus slosh spill
        BimanualNode(node_id="n2", op="grasp_container", arm="right_arm", container="tube_A"),
        BimanualNode(
            node_id="n3",
            op="transport_container",
            arm="right_arm",
            container="tube_A",
            target="zone:centrifuge",
            duration_s=0.8,
            peak_lat_accel_m_s2=6.5,
            input_shaper="none",
        ),
    ]
    dag = build_bimanual_dag_from_steps(nodes, containers=containers)
    rep = verify_bimanual_dag(dag)
    assert rep.verified is True
    assert rep.slosh_bounds_valid is True
    assert len(rep.slosh_checks) == 1
    assert rep.slosh_checks[0].input_shaper == "ZVD"
    assert rep.slosh_checks[0].passed is True


def test_bernstein_non_confluence_detected_on_unordered_cap_race() -> None:
    containers = {
        "tube_A": ContainerSpec("tube_A", cap_state="closed", volume_ul=500.0, capacity_ul=1500.0),
    }
    # Unordered uncap (left_arm) || close_cap (right_arm):
    # [left, right] ends with cap_state=='closed', whereas [right, left] ends with cap_state=='open'!
    n_open = BimanualNode(node_id="left_open", op="uncap", arm="left_arm", container="tube_A")
    n_close = BimanualNode(node_id="right_close", op="close_cap", arm="right_arm", container="tube_A")
    non_confluent_dag = BimanualProtocolDAG(
        protocol_id="non_confluent_cap_race",
        nodes=(n_open, n_close),
        edges=(),
        containers=containers,
    )
    rep = verify_bimanual_dag(non_confluent_dag)
    assert rep.verified is False
    assert rep.confluence_verified is False
    nc_viol = next(v for v in rep.violations if v.code == "NON_CONFLUENT_LINEARIZATIONS")
    assert (
        nc_viol.details["state_a"]["containers"]["tube_A"]["cap_state"]
        != nc_viol.details["state_b"]["containers"]["tube_A"]["cap_state"]
    )


# ---------------------------------------------------------------------------
# 5. CEGAR Counterexample Repair & Pluggable LLM Backend Tests
# ---------------------------------------------------------------------------


def test_cegar_repairs_missing_uncap_tip_recap_and_reagent_swap() -> None:
    def _flawed_llm_hook(
        instruction: str,
        feedback: Optional[str],
        schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        _ = (instruction, feedback, schema)
        # Always emits a flawed draft so deterministic CEGAR interlock synthesis must repair it!
        return {
            "protocol_id": "flawed_llm_draft",
            "containers": {
                "tube_A": {
                    "container_id": "tube_A",
                    "labware_kind": "tube_1_5ml",
                    "cap_state": "closed",
                    "volume_ul": 400.0,
                    "capacity_ul": 1500.0,
                    "liquid_id": "water",
                },
                "tube_C": {
                    "container_id": "tube_C",
                    "labware_kind": "tube_1_5ml",
                    "cap_state": "closed",
                    "volume_ul": 400.0,
                    "capacity_ul": 1500.0,
                    "liquid_id": "glycerol_50pct",
                },
                "plate_B": {
                    "container_id": "plate_B",
                    "labware_kind": "96_well",
                    "cap_state": "open",
                    "volume_ul": 0.0,
                    "capacity_ul": 360.0,
                    "liquid_id": "water",
                },
            },
            "nodes": [
                # Missing pick_up_pipette, attach_tip, AND uncap(tube_A)!
                {
                    "node_id": "raw_asp_1",
                    "op": "aspirate",
                    "arm": "right_arm",
                    "source": "tube_A",
                    "volume_ul": 50.0,
                    "duration_s": 1.5,
                },
                {
                    "node_id": "raw_disp_1",
                    "op": "dispense",
                    "arm": "right_arm",
                    "target": "plate_B",
                    "volume_ul": 50.0,
                    "duration_s": 1.5,
                },
                # Missing close_cap(tube_A) before vortex!
                {
                    "node_id": "raw_vortex_A",
                    "op": "vortex",
                    "arm": "left_arm",
                    "container": "tube_A",
                    "duration_s": 4.0,
                },
                # Missing drop_tip + fresh tip + uncap(tube_C) before second reagent!
                {
                    "node_id": "raw_asp_2",
                    "op": "aspirate",
                    "arm": "right_arm",
                    "source": "tube_C",
                    "volume_ul": 40.0,
                    "duration_s": 1.5,
                },
                {
                    "node_id": "raw_disp_2",
                    "op": "dispense",
                    "arm": "right_arm",
                    "target": "plate_B",
                    "volume_ul": 40.0,
                    "duration_s": 1.5,
                },
            ],
        }

    backend = LLMBimanualBackend(callable_fn=_flawed_llm_hook)
    compiler = LLMBimanualDAGCompiler(backend=backend, max_repairs=3, lower_se3=True, robot_model="ur5e")
    res = compiler.compile("Transfer 50 uL water from tube_A and 40 uL glycerol from tube_C into plate_B; vortex tube_A for 4 s")

    assert res.verification.verified is True
    assert len(res.repair_history) >= 1
    assert res.repair_history[0]["mechanism"] == "cegar_interlock_synthesis"
    final_c = res.verification.canonical_final_state["containers"]  # type: ignore[index]
    assert final_c["tube_A"]["cap_state"] == "closed"
    assert final_c["tube_A"]["vortexed_s"] == pytest.approx(4.0)
    assert final_c["plate_B"]["volume_ul"] == pytest.approx(90.0)


def test_cegar_repairs_unshaped_open_plate_slosh_counterexample() -> None:
    def _unshaped_slosh_hook(
        instruction: str,
        feedback: Optional[str],
        schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        _ = (instruction, feedback, schema)
        return {
            "protocol_id": "unshaped_open_plate_draft",
            "containers": {
                "plate_B": {
                    "container_id": "plate_B",
                    "labware_kind": "96_well",
                    "cap_state": "open",
                    "volume_ul": 260.0,
                    "capacity_ul": 360.0,
                    "liquid_id": "pbs_surfactant",
                }
            },
            "nodes": [
                {
                    "node_id": "grasp_p",
                    "op": "grasp_container",
                    "arm": "left_arm",
                    "container": "plate_B",
                    "duration_s": 1.0,
                },
                {
                    "node_id": "fast_move_p",
                    "op": "transport_container",
                    "arm": "left_arm",
                    "container": "plate_B",
                    "target": "zone:hotel",
                    "duration_s": 0.30,
                    "peak_lat_accel_m_s2": 6.2,
                    "tool_tilt_deg": 5.5,
                    "input_shaper": "none",
                },
            ],
        }

    backend = LLMBimanualBackend(callable_fn=_unshaped_slosh_hook)
    res = compile_bimanual_instructions(
        "Transport open plate_B containing 260 uL PBS to hotel",
        backend=backend,
        max_repairs=3,
        lower_se3=True,
        robot_model="ur5e",
    )
    assert res.verification.verified is True
    move_node = res.dag.node_by_id("fast_move_p")
    assert move_node.input_shaper == "ZVD"
    assert move_node.tool_tilt_deg == pytest.approx(0.0)
    move_seg = next(s for s in res.se3_segments if s.node_id == "fast_move_p")
    assert move_seg.input_shaper == "ZVD"
    assert move_seg.spilled is False


def test_llm_feedback_loop_regenerates_clean_draft_on_second_call() -> None:
    seen_feedbacks: List[Optional[str]] = []

    def _adaptive_llm_hook(
        instruction: str,
        feedback: Optional[str],
        schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        _ = instruction
        assert "nodes" in schema["properties"]
        seen_feedbacks.append(feedback)
        nodes: List[Dict[str, Any]] = []
        if feedback is not None and "CAP_CLOSED_DURING_PIPETTE" in feedback:
            nodes.extend(
                [
                    {"node_id": "g0", "op": "grasp_container", "arm": "left_arm", "container": "tube_A", "duration_s": 1.0},
                    {"node_id": "u0", "op": "uncap", "arm": "left_arm", "container": "tube_A", "duration_s": 1.2},
                ]
            )
        nodes.extend(
            [
                {"node_id": "p0", "op": "pick_up_pipette", "arm": "right_arm", "pipette_id": "p200", "duration_s": 1.0},
                {"node_id": "t0", "op": "attach_tip", "arm": "right_arm", "pipette_id": "p200", "tip_id": "tip1", "duration_s": 1.0},
                {"node_id": "a0", "op": "aspirate", "arm": "right_arm", "source": "tube_A", "pipette_id": "p200", "volume_ul": 80.0, "duration_s": 1.5},
            ]
        )
        return {"protocol_id": "llm_self_repair", "nodes": nodes}

    res = compile_bimanual_instructions(
        "Aspirate 80 uL water from tube_A",
        backend=LLMBimanualBackend(callable_fn=_adaptive_llm_hook),
        lower_se3=False,
    )
    assert len(seen_feedbacks) == 2
    assert seen_feedbacks[0] is None
    assert seen_feedbacks[1] is not None and "CAP_CLOSED_DURING_PIPETTE" in seen_feedbacks[1]
    assert res.repair_history[0]["mechanism"] == "llm_feedback"
    assert res.verification.verified is True


def test_cegar_unrecoverable_overflow_raises_compilation_error() -> None:
    def _impossible_overflow_hook(
        instruction: str,
        feedback: Optional[str],
        schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        _ = (instruction, feedback, schema)
        return {
            "protocol_id": "impossible_overflow",
            "containers": {
                "tube_A": {"container_id": "tube_A", "cap_state": "open", "volume_ul": 50.0, "capacity_ul": 100.0},
            },
            "nodes": [
                {"node_id": "p0", "op": "pick_up_pipette", "arm": "right_arm", "pipette_id": "p200", "duration_s": 1.0},
                {"node_id": "t0", "op": "attach_tip", "arm": "right_arm", "pipette_id": "p200", "duration_s": 1.0},
                # Requests 180 uL from a 50 uL tube -> mass conservation cannot invent reagent!
                {"node_id": "a0", "op": "aspirate", "arm": "right_arm", "source": "tube_A", "pipette_id": "p200", "volume_ul": 180.0, "duration_s": 1.5},
            ],
        }

    with pytest.raises(BimanualCompilationError, match="VOLUME_BOUNDS_OR_CONSERVATION_VIOLATION"):
        compile_bimanual_instructions(
            "Aspirate 180 uL water from tube_A",
            backend=LLMBimanualBackend(callable_fn=_impossible_overflow_hook),
            max_repairs=2,
            lower_se3=False,
        )


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic"])
def test_llm_http_providers_structured_marshaling_mocked(
    provider: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inner_draft = json.dumps(
        {
            "protocol_id": f"http_{provider}",
            "containers": {
                "tube_A": {"container_id": "tube_A", "cap_state": "open", "volume_ul": 300.0, "capacity_ul": 1500.0}
            },
            "nodes": [
                {"node_id": "p0", "op": "pick_up_pipette", "arm": "right_arm", "pipette_id": "p200", "duration_s": 1.0},
                {"node_id": "t0", "op": "attach_tip", "arm": "right_arm", "pipette_id": "p200", "duration_s": 1.0},
                {"node_id": "a0", "op": "aspirate", "arm": "right_arm", "source": "tube_A", "pipette_id": "p200", "volume_ul": 60.0, "duration_s": 1.4},
            ],
        }
    )
    if provider == "openai":
        envelope: Dict[str, Any] = {"choices": [{"message": {"content": inner_draft}}]}
    elif provider == "gemini":
        envelope = {"candidates": [{"content": {"parts": [{"text": inner_draft}]}}]}
    else:
        envelope = {"content": [{"text": inner_draft}]}

    class _DummyResponse(io.BytesIO):
        def __enter__(self) -> "_DummyResponse":
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    captured_urls: List[str] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _DummyResponse:
        _ = timeout
        captured_urls.append(req.full_url)
        return _DummyResponse(json.dumps(envelope).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    backend = LLMBimanualBackend(provider=provider, api_key="test-key-123")  # type: ignore[arg-type]
    res = compile_bimanual_instructions("Aspirate 60 uL water from tube_A", backend=backend, lower_se3=False)
    assert len(captured_urls) == 1
    assert res.dag.protocol_id == f"http_{provider}"
    assert res.verification.verified is True


# ---------------------------------------------------------------------------
# 6. SE(3) UR5e / Panda IK + ZVD Slosh Lowering & CLI Smoke Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("robot_model", ["ur5e", "panda"])
def test_se3_lowering_ur5e_and_panda_ik_and_zvd_slosh_simulation(robot_model: str) -> None:
    res = compile_bimanual_instructions(
        "Transport open plate_B containing 240 uL PBS to hotel with the left arm",
        robot_model=robot_model,  # type: ignore[arg-type]
        lower_se3=True,
    )
    assert res.verification.verified is True
    assert len(res.se3_segments) == len(res.dag.nodes)

    expected_dof = 6 if robot_model == "ur5e" else 7
    for seg in res.se3_segments:
        assert seg.robot_model == robot_model
        assert len(seg.q_start) == expected_dof
        assert len(seg.q_goal) == expected_dof
        assert seg.ik_pos_error_m <= 1e-5
        assert seg.ik_rot_error_rad <= 1e-4
        assert seg.manipulability > 0.0

    transport_seg = next(s for s in res.se3_segments if s.op == "transport_container")
    assert transport_seg.input_shaper == "ZVD"
    assert transport_seg.omega_11_rad_s is not None and transport_seg.omega_11_rad_s > 20.0
    assert transport_seg.eta_over_headspace is not None and transport_seg.eta_over_headspace < 0.70
    assert transport_seg.spilled is False

    # Confirm SloshSpeedCeilingRule is idempotent on already-shaped DAGs
    _, re_shaped = SloshSpeedCeilingRule.apply_to_dag(res.dag)
    assert re_shaped == 0


def test_lower_dag_to_se3_rejects_cyclic_graph() -> None:
    n0 = BimanualNode(node_id="u", op="grasp_container", arm="left_arm", container="tube_A")
    cyclic = BimanualProtocolDAG(protocol_id="cyc", nodes=(n0,), edges=(BimanualEdge("u", "u", "WAW"),))
    with pytest.raises(BimanualCompilationError, match="cyclic"):
        lower_dag_to_se3_segments(cyclic)


def test_cli_demo_instruction_formats_and_verify_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Default canonical demo summary
    rc_sum = main(["--format", "summary", "--no-se3"])
    assert rc_sum == 0
    out_sum = capsys.readouterr().out
    assert "verified=True" in out_sum
    assert "speedup=" in out_sum

    # 2. Compile instruction to JSON file and re-verify via --verify-json
    out_json = tmp_path / "compiled_dag.json"
    rc_comp = main(
        [
            "--instruction",
            "Before aspirating 100 uL water from tube_A into plate_B, uncap tube_A with the left arm while attaching a sterile tip on the right arm; afterwards recap and vortex tube_A for 5 s while dispensing into plate_B",
            "--robot",
            "panda",
            "--output",
            str(out_json),
        ]
    )
    assert rc_comp == 0
    assert out_json.exists()

    rc_ver = main(["--verify-json", str(out_json), "--format", "summary"])
    assert rc_ver == 0
    assert "verified=True" in capsys.readouterr().out

    # 3. Mermaid and DOT CLI modes
    assert main(["--verify-json", str(out_json), "--format", "mermaid"]) == 0
    assert "flowchart TD" in capsys.readouterr().out
    assert main(["--verify-json", str(out_json), "--format", "dot"]) == 0
    assert "digraph BimanualProtocolDAG" in capsys.readouterr().out

    # 4. Invalid DAG JSON returns exit code 1
    bad_dag = BimanualProtocolDAG(
        protocol_id="bad_cli_dag",
        nodes=(BimanualNode("u", "vortex", "left_arm", container="tube_A"),),
        edges=(),
        containers={"tube_A": ContainerSpec("tube_A", cap_state="open", volume_ul=200.0, capacity_ul=1500.0)},
    )
    bad_path = tmp_path / "bad_dag.json"
    bad_path.write_text(bad_dag.to_json(), encoding="utf-8")
    assert main(["--verify-json", str(bad_path), "--format", "summary"]) == 1
    capsys.readouterr()

    # 5. Vague instruction returns exit code 2
    assert main(["--instruction", "aspirate some buffer from tube_A"]) == 2
    err_txt = capsys.readouterr().err
    assert "VagueManipulationSpecError" in err_txt


def test_zero_forbidden_runtime_imports() -> None:
    mod_path = Path(__file__).resolve().parents[1] / "lab_hands" / "protocol_dag.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    forbidden = {"scipy", "pandas", "torch", "action_log_pipeline"}
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots.isdisjoint(forbidden)


def test_rt_pcr_disambiguation_and_expanded_vague_terms() -> None:
    from lab_hands.protocol_dag import RejectVagueManipulationRule

    assert UnitShorthandCanonicalRule.parse_temperature_c("incubate at RT") == pytest.approx(22.0)
    assert UnitShorthandCanonicalRule.parse_temperature_c("hold at room temperature") == pytest.approx(22.0)
    for non_temp in (
        "run RT-PCR for 30 cycles",
        "prepare RT-qPCR master mix",
        "add RT enzyme to tube_A",
        "set up reverse transcriptase RT reaction",
    ):
        assert UnitShorthandCanonicalRule.parse_temperature_c(non_temp) is None, f"False RT match: {non_temp}"

    for phrase in (
        "add a scoop of NaCl",
        "add a spatula tip of catalyst",
        "add a dash of buffer",
        "top up water q.s.",
        "add liquid enough to cover the chip",
        "add buffer as required",
        "wait a few moments",
    ):
        with pytest.raises(VagueManipulationSpecError):
            RejectVagueManipulationRule.check_text(phrase)
