"""Comprehensive unit tests for the Wet-Lab Atomic Manipulation Action-Log Pipeline.

Covers:
1. Fail-closed `NonCommercialDatasetBlockedError` on FineBio (`LicenseRef-FineBio-NC`) by default,
   explicit academic opt-in (`allow_non_commercial=True, commercial_only=False`), and `UNASSERTED`
   license rejection (`UnassertedLicenseError`).
2. Synthetic schema-conformant FineBio TSV/TXT/JSON/JSONL parsing + permissive WLP (`Wet Lab
   Protocol Corpus`, `Apache-2.0` / `CC-BY-4.0`) brat Standoff `.ann`/`.txt` & JSON parsing.
3. Physical precondition & state-machine validation (`WetLabStateValidator`): aspirate closed cap,
   aspirate without tip, vortex/shake/centrifuge/invert open vessel, cross-contamination tip reuse,
   same-vessel mixing, double tip attachment, and monotonic per-hand timestamps.
4. `SE(3)` trajectory lowering (`compile_actions_to_se3_segments`) on 6-DoF UR5e & 7-DoF Panda,
   verifying open liquid-filled vessel lateral acceleration & tilt bounds are strictly tighter than
   capped vessels and nonlinear Bessel slosh stays spill-free.
5. Leak-free `participant_id` / `protocol_id` group splitting and CLI / fetcher SHA-256 manifest gates.
"""

from __future__ import annotations

import builtins
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from lab_hands.action_log_pipeline import (
    ACTION_LOG_SOURCE_REGISTRY,
    ActionLogLicenseError,
    AtomicActionEvent,
    ContainerState,
    NonCommercialDatasetBlockedError,
    UnassertedLicenseError,
    WetLabStateValidator,
    compile_actions_to_se3_segments,
    compute_vessel_slosh_bounds,
    enforce_action_log_license_gate,
    list_action_log_sources,
    main as pipeline_cli_main,
    parse_finebio_action_log,
    parse_wlp_action_graph,
    slice_action_windows,
    split_action_logs_by_group,
)
from scripts import fetch_action_logs as fetch_logs_cli


SYNTHETIC_FINEBIO_TSV = (
    "start_sec\tend_sec\ttask_label\tatomic_verb\tmanipulated_object\taffected_object\thand_side\tview_id\n"
    "0.50\t1.80\tpcr_setup\topen\tmicro_tube_a\tnone\tright\tT1\n"
    "2.00\t3.20\tpcr_setup\tattach_tip\tblue_pipette\tblue_tip_rack\tright\tT1\n"
    "3.50\t5.40\tpcr_setup\taspirate\tblue_pipette\tmicro_tube_a\tright\tT1\n"
    "5.60\t6.50\tpcr_setup\topen\tpcr_tube_dest\tnone\tleft\tT1\n"
    "6.80\t8.90\tpcr_setup\tdispense\tblue_pipette\tpcr_tube_dest\tright\tT1\n"
    "9.10\t10.80\tpcr_setup\tmix\tblue_pipette\tpcr_tube_dest\tright\tT1\n"
    "11.00\t11.90\tpcr_setup\teject_tip\tblue_pipette\ttrash_can\tright\tT1\n"
    "12.10\t13.00\tpcr_setup\tclose\tmicro_tube_a\tnone\tright\tT1\n"
    "13.20\t14.10\tpcr_setup\tclose\tpcr_tube_dest\tnone\tleft\tT1\n"
    "14.50\t17.00\tpcr_setup\tvortex\tpcr_tube_dest\tvortex_mixer\tright\tT1\n"
)

PERMISSIVE_WLP_TXT = (
    "Uncap reagent_tube_1 on the rack.\n"
    "Attach_tip from tip_rack using micropipette.\n"
    "Aspirate 150 ul of lysis_buffer from reagent_tube_1.\n"
    "Dispense 150 ul into plate96:A2 and mix gently.\n"
    "Eject_tip into trash_can.\n"
    "Close reagent_tube_1 tightly and vortex reagent_tube_1 for 4 sec.\n"
)

PERMISSIVE_WLP_ANN = (
    "T1\tAction 0 5\tUncap\n"
    "T2\tLocation 6 20\treagent_tube_1\n"
    "E1\tAction:T1 Acts-on:T2\n"
    "T3\tAction 34 44\tAttach_tip\n"
    "T4\tLocation 50 58\ttip_rack\n"
    "T5\tDevice 65 77\tmicropipette\n"
    "E2\tAction:T3 Site:T4 Using:T5\n"
    "T6\tAction 79 87\tAspirate\n"
    "T7\tAmount 88 94\t150 ul\n"
    "T8\tReagent 98 110\tlysis_buffer\n"
    "T9\tLocation 116 130\treagent_tube_1\n"
    "E3\tAction:T6 Acts-on:T8 Site:T9\n"
    "R1\tMeasure Arg1:T8 Arg2:T7\n"
    "T10\tAction 132 140\tDispense\n"
    "T11\tAmount 141 147\t150 ul\n"
    "T12\tLocation 153 163\tplate96:A2\n"
    "E4\tAction:T10 Site:T12 Measure:T11\n"
    "T13\tAction 168 171\tmix\n"
    "E5\tAction:T13 Site:T12\n"
    "T14\tAction 180 189\tEject_tip\n"
    "T15\tLocation 195 204\ttrash_can\n"
    "E6\tAction:T14 Site:T15\n"
    "T16\tAction 206 211\tClose\n"
    "T17\tLocation 212 226\treagent_tube_1\n"
    "E7\tAction:T16 Acts-on:T17\n"
    "T18\tAction 240 246\tvortex\n"
    "T19\tLocation 247 261\treagent_tube_1\n"
    "T20\tTime 266 271\t4 sec\n"
    "E8\tAction:T18 Acts-on:T19 Setting:T20\n"
)


def _make_event(
    idx: int,
    start_s: float,
    end_s: float,
    verb: str,
    manip: str = "micropipette",
    affected: str | None = None,
    *,
    hand: str = "right",
    volume_ul: float | None = None,
    reagent: str | None = None,
    participant_id: str = "P01",
    protocol_id: str = "protocol_01",
    recording_id: str = "P01_01_01",
) -> AtomicActionEvent:
    return AtomicActionEvent(
        event_id=f"{recording_id}:ev{idx:03d}",
        source_dataset="wlp",
        spdx_license="CC-BY-4.0",
        participant_id=participant_id,
        protocol_id=protocol_id,
        recording_id=recording_id,
        start_sec=start_s,
        end_sec=end_s,
        task_label="synthetic_step",
        atomic_verb=verb,
        manipulated_object=manip,
        affected_object=affected,
        hand_side=hand,
        view_id="T1",
        volume_ul=volume_ul,
        reagent_name=reagent,
    )


def test_ci_dependency_budget_no_scipy_pandas_or_torch_at_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _forbid_heavy_deps(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in {"scipy", "pandas", "torch"}:
            raise ImportError(f"Forbidden top-level dependency imported: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_heavy_deps)
    sys.modules.pop("lab_hands.action_log_pipeline", None)
    mod = importlib.import_module("lab_hands.action_log_pipeline")
    assert hasattr(mod, "WetLabStateValidator")
    assert hasattr(mod, "compile_actions_to_se3_segments")


def test_finebio_non_commercial_gate_academic_opt_in_and_unasserted_rejection() -> None:
    fb_spec = ACTION_LOG_SOURCE_REGISTRY["finebio"]
    assert fb_spec.spdx_license == "LicenseRef-FineBio-NC"
    assert fb_spec.commercial_use_ok is False
    assert fb_spec.redistribution_ok is False
    assert fb_spec.doi == "10.1007/s11263-025-02523-2"

    # Commercial-only listing excludes FineBio and keeps WLP
    comm_sources = list_action_log_sources(commercial_only=True)
    assert [s.source_id for s in comm_sources] == ["wlp"]

    # 1. Default call MUST block FineBio with NonCommercialDatasetBlockedError
    with pytest.raises(NonCommercialDatasetBlockedError, match="LicenseRef-FineBio-NC"):
        enforce_action_log_license_gate("finebio")

    with pytest.raises(NonCommercialDatasetBlockedError, match="allow_non_commercial=True"):
        parse_finebio_action_log(SYNTHETIC_FINEBIO_TSV)

    # 2. Conflicting flags (commercial_only=True OR allow_non_commercial=False) MUST still block
    with pytest.raises(NonCommercialDatasetBlockedError):
        parse_finebio_action_log(
            SYNTHETIC_FINEBIO_TSV,
            allow_non_commercial=True,
            commercial_only=True,
        )

    with pytest.raises(NonCommercialDatasetBlockedError):
        parse_finebio_action_log(
            SYNTHETIC_FINEBIO_TSV,
            allow_non_commercial=False,
            commercial_only=False,
        )

    # 3. Explicit academic opt-in (allow_non_commercial=True, commercial_only=False) succeeds
    events = parse_finebio_action_log(
        SYNTHETIC_FINEBIO_TSV,
        recording_id="P05_02_01_T3",
        allow_non_commercial=True,
        commercial_only=False,
    )
    assert len(events) == 10
    assert events[0].spdx_license == "LicenseRef-FineBio-NC"
    assert events[0].participant_id == "P05"
    assert events[0].protocol_id == "protocol_02"
    assert events[0].recording_id == "P05_02_01"

    # 4. UNASSERTED / NOASSERTION / empty / unknown licenses fail-closed even with academic opt-in
    for bad_lic in ("UNASSERTED", "NOASSERTION", "UNKNOWN", "", "   ", "Proprietary-Internal"):
        with pytest.raises(UnassertedLicenseError):
            enforce_action_log_license_gate(
                "wlp",
                spdx_license=bad_lic,
                allow_non_commercial=True,
                commercial_only=False,
            )
        with pytest.raises(UnassertedLicenseError):
            parse_wlp_action_graph(
                PERMISSIVE_WLP_ANN,
                spdx_license=bad_lic,
                allow_non_commercial=True,
                commercial_only=False,
            )

    with pytest.raises(UnassertedLicenseError):
        enforce_action_log_license_gate("unregistered_dataset")


def test_finebio_tsv_txt_and_json_jsonl_parsing(tmp_path: Path) -> None:
    # 1. Headerless 8-column TXT transcript
    txt_file = tmp_path / "P12_04_02.txt"
    txt_file.write_text(
        "# Synthetic FineBio atomic transcript\n"
        "1.0 2.2 dna_extraction open 15ml_tube none left T5\n"
        "2.4 3.6 dna_extraction attach_tip yellow_pipette yellow_tip_rack right T5\n"
        "3.8 5.5 dna_extraction aspirate yellow_pipette 15ml_tube right T5\n",
        encoding="utf-8",
    )
    evs_txt = parse_finebio_action_log(
        txt_file,
        allow_non_commercial=True,
        commercial_only=False,
    )
    assert len(evs_txt) == 3
    assert evs_txt[0].participant_id == "P12"
    assert evs_txt[0].protocol_id == "protocol_04"
    assert evs_txt[0].recording_id == "P12_04_02"
    assert evs_txt[0].hand_side == "left"
    assert evs_txt[0].view_id == "T5"
    assert evs_txt[2].atomic_verb == "aspirate"
    assert evs_txt[2].affected_object == "15ml_tube"

    # 2. ActionFormer-style FineBio JSON database + JSONL records
    json_payload = {
        "database": {
            "P08_06_01": {
                "subset": "pcr_mastermix",
                "annotations": [
                    {
                        "segment": [0.0, 1.5],
                        "verb_label": "insert",
                        "manipulated_label": "blue_pipette",
                        "affected_label": "blue_tip",
                        "hand_label": "right_hand",
                        "view_id": "ego",
                    },
                    {
                        "segment": [1.8, 3.0],
                        "verb_label": "open",
                        "manipulated_label": "50ml_tube",
                        "affected_label": "none",
                        "hand_label": "left_hand",
                        "view_id": "ego",
                    },
                ],
            }
        }
    }
    evs_json = parse_finebio_action_log(
        json_payload,
        allow_non_commercial=True,
        commercial_only=False,
    )
    assert len(evs_json) == 2
    assert evs_json[0].participant_id == "P08"
    assert evs_json[0].protocol_id == "protocol_06"
    assert evs_json[0].hand_side == "right"
    assert evs_json[1].hand_side == "left"
    assert evs_json[1].affected_object is None

    jsonl_path = tmp_path / "P09_01_03.jsonl"
    jsonl_path.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "start_sec": 0.2,
                    "end_sec": 1.4,
                    "task_label": "aliquot",
                    "atomic_verb": "open",
                    "manipulated_object": "micro_tube",
                    "affected_object": None,
                    "hand_side": "right",
                    "view_id": "T2",
                    "volume_ul": 200.0,
                }
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    evs_jsonl = parse_finebio_action_log(
        jsonl_path,
        allow_non_commercial=True,
        commercial_only=False,
    )
    assert len(evs_jsonl) == 1
    assert evs_jsonl[0].volume_ul == pytest.approx(200.0)


def test_wlp_brat_standoff_ann_and_json_action_graph_parsing(tmp_path: Path) -> None:
    ann_path = tmp_path / "protocol_42.ann"
    txt_path = tmp_path / "protocol_42.txt"
    ann_path.write_text(PERMISSIVE_WLP_ANN, encoding="utf-8")
    txt_path.write_text(PERMISSIVE_WLP_TXT, encoding="utf-8")

    # Permissive Apache-2.0 / CC-BY-4.0 passes default commercial_only=True gate
    graph = parse_wlp_action_graph(ann_path, spdx_license="Apache-2.0")
    assert graph.protocol_id == "protocol_42"
    assert graph.spdx_license == "Apache-2.0"
    assert len(graph.entities) == 20
    assert len(graph.events) == 8
    verbs = [ev.atomic_verb for ev in graph.events]
    assert verbs == [
        "open",
        "attach_tip",
        "aspirate",
        "dispense",
        "mix",
        "eject_tip",
        "close",
        "vortex",
    ]
    assert graph.events[2].volume_ul == pytest.approx(150.0)
    assert graph.events[2].reagent_name == "lysis_buffer"
    assert graph.events[7].duration_sec == pytest.approx(4.0)

    # Relation-only WNUT-2020 RE brat format (Action spans + R-lines without E-lines) + mL parsing
    rel_only_ann = (
        "T1\tAction 0 8\tAspirate\n"
        "T2\tReagent 9 20\twash_buffer\n"
        "T3\tAmount 21 27\t1.5 mL\n"
        "T4\tLocation 33 44\tfalcon_tube\n"
        "R1\tActs-on Arg1:T1 Arg2:T2\n"
        "R2\tMeasure Arg1:T2 Arg2:T3\n"
        "R3\tSite Arg1:T1 Arg2:T4\n"
    )
    rel_graph = parse_wlp_action_graph(rel_only_ann, protocol_id="wlp_wnut_rel", spdx_license="CC-BY-4.0")
    assert len(rel_graph.events) == 1
    assert rel_graph.events[0].atomic_verb == "aspirate"
    assert rel_graph.events[0].volume_ul == pytest.approx(1500.0)
    assert rel_graph.events[0].affected_object == "falcon_tube"

    # JSON round-trip parsing
    json_graph = parse_wlp_action_graph(graph.to_dict(), spdx_license="CC-BY-4.0")
    assert len(json_graph.events) == 8
    assert [e.atomic_verb for e in json_graph.events] == verbs


def test_wetlab_state_validator_valid_sequence_vs_all_precondition_violations() -> None:
    validator = WetLabStateValidator(
        initial_containers={
            "tube_stock_a": ContainerState(
                container_id="tube_stock_a",
                is_open=False,
                volume_ul=600.0,
                max_volume_ul=1500.0,
                reagents={"mastermix_a"},
            ),
            "tube_stock_b": ContainerState(
                container_id="tube_stock_b",
                is_open=False,
                volume_ul=600.0,
                max_volume_ul=1500.0,
                reagents={"primer_b"},
            ),
            "dest_pcr_tube": ContainerState(
                container_id="dest_pcr_tube",
                is_open=False,
                volume_ul=0.0,
                max_volume_ul=200.0,
                reagents=set(),
            ),
        }
    )

    # 0. Valid complete workflow (including bimanual non-conflicting left/right hand timestamps & same-vessel mix)
    valid_events = [
        _make_event(0, 0.0, 1.0, "open", "tube_stock_a", hand="left"),
        _make_event(1, 0.2, 1.4, "attach_tip", "micropipette", "tip_rack", hand="right"),
        _make_event(2, 1.5, 2.5, "open", "dest_pcr_tube", hand="left"),
        _make_event(3, 1.6, 3.0, "aspirate", "micropipette", "tube_stock_a", hand="right", volume_ul=50.0),
        _make_event(4, 3.2, 4.5, "dispense", "micropipette", "dest_pcr_tube", hand="right", volume_ul=50.0),
        _make_event(5, 4.6, 5.8, "mix", "micropipette", "dest_pcr_tube", hand="right"),
        _make_event(6, 6.0, 6.8, "eject_tip", "micropipette", "trash_can", hand="right"),
        _make_event(7, 7.0, 8.0, "attach_tip", "micropipette", "tip_rack", hand="right"),
        _make_event(8, 7.2, 8.1, "open", "tube_stock_b", hand="left"),
        _make_event(9, 8.2, 9.4, "aspirate", "micropipette", "tube_stock_b", hand="right", volume_ul=25.0),
        _make_event(10, 9.6, 10.8, "dispense", "micropipette", "dest_pcr_tube", hand="right", volume_ul=25.0),
        _make_event(11, 11.0, 12.2, "mix", "micropipette", "dest_pcr_tube", hand="right"),
        _make_event(12, 12.4, 13.0, "eject_tip", "micropipette", "trash_can", hand="right"),
        _make_event(13, 13.2, 14.0, "close", "tube_stock_a", hand="left"),
        _make_event(14, 14.2, 15.0, "close", "tube_stock_b", hand="left"),
        _make_event(15, 15.2, 16.0, "close", "dest_pcr_tube", hand="left"),
        _make_event(16, 16.2, 18.5, "vortex", "dest_pcr_tube", hand="right"),
        _make_event(17, 18.8, 22.0, "centrifuge", "dest_pcr_tube", hand="right"),
    ]
    res_ok = validator.validate(valid_events)
    assert res_ok.valid is True
    assert res_ok.violations == ()
    assert res_ok.container_states["dest_pcr_tube"].volume_ul == pytest.approx(75.0)
    assert res_ok.container_states["dest_pcr_tube"].reagents == {"mastermix_a", "primer_b"}
    assert res_ok.container_states["dest_pcr_tube"].is_open is False
    assert res_ok.hand_states["right"].has_tip is False

    # 1. Violation: Aspirate from a closed/capped container (`CONTAINER_CLOSED_DURING_PIPETTING`)
    closed_cap_seq = [
        _make_event(0, 0.0, 1.0, "attach_tip", "micropipette", "tip_rack"),
        _make_event(1, 1.2, 2.4, "aspirate", "micropipette", "tube_stock_a", volume_ul=50.0),
    ]
    res_closed = validator.validate(closed_cap_seq)
    assert res_closed.valid is False
    assert [v.code for v in res_closed.violations] == ["CONTAINER_CLOSED_DURING_PIPETTING"]

    # 2. Violation: Aspirate without attaching tip (`MISSING_PIPETTE_TIP`)
    no_tip_seq = [
        _make_event(0, 0.0, 1.0, "open", "tube_stock_a"),
        _make_event(1, 1.2, 2.4, "aspirate", "micropipette", "tube_stock_a", volume_ul=50.0),
    ]
    res_no_tip = validator.validate(no_tip_seq)
    assert res_no_tip.valid is False
    assert [v.code for v in res_no_tip.violations] == ["MISSING_PIPETTE_TIP"]

    # 3. Violation: Vortex / shake / centrifuge / invert an open container (`OPEN_CONTAINER_AGITATION`)
    for agitate_verb in ("vortex", "shake", "centrifuge", "invert"):
        open_agitate_seq = [
            _make_event(0, 0.0, 1.0, "open", "tube_stock_a"),
            _make_event(1, 1.2, 3.0, agitate_verb, "tube_stock_a"),
        ]
        res_agitate = validator.validate(open_agitate_seq)
        assert res_agitate.valid is False
        assert [v.code for v in res_agitate.violations] == ["OPEN_CONTAINER_AGITATION"]

    # 4. Violation: Cross-contamination tip reuse across distinct reagent containers (`TIP_CROSS_CONTAMINATION`)
    cross_contam_seq = [
        _make_event(0, 0.0, 0.8, "open", "tube_stock_a"),
        _make_event(1, 1.0, 1.8, "open", "tube_stock_b"),
        _make_event(2, 2.0, 2.8, "attach_tip", "micropipette", "tip_rack"),
        _make_event(3, 3.0, 4.0, "aspirate", "micropipette", "tube_stock_a", volume_ul=30.0),
        _make_event(4, 4.2, 5.2, "aspirate", "micropipette", "tube_stock_b", volume_ul=30.0),
    ]
    res_contam = validator.validate(cross_contam_seq)
    assert res_contam.valid is False
    assert [v.code for v in res_contam.violations] == ["TIP_CROSS_CONTAMINATION"]

    # 5. Violation: Invalid timestamps (`end_sec < start_sec`), overlapping same-hand intervals, & double tip
    bad_timing_seq = [
        _make_event(0, 2.0, 1.0, "open", "tube_stock_a", hand="right"),
        _make_event(1, 2.0, 4.0, "attach_tip", "micropipette", "tip_rack", hand="right"),
        _make_event(2, 3.5, 4.5, "attach_tip", "micropipette", "tip_rack", hand="right"),
    ]
    res_timing = validator.validate(bad_timing_seq)
    assert res_timing.valid is False
    codes = {v.code for v in res_timing.violations}
    assert "INVALID_TIMESTAMP_RANGE" in codes
    assert "OVERLAPPING_HAND_TIMESTAMPS" in codes
    assert "DOUBLE_TIP_ATTACHMENT" in codes


def test_se3_slosh_trajectory_compiler_bounds_ur5e_and_panda() -> None:
    # 1. Verify open liquid-filled vessel bounds are strictly tighter than closed/capped vessel bounds
    b_closed = compute_vessel_slosh_bounds(is_open=False, fill_fraction=0.70)
    b_open_low = compute_vessel_slosh_bounds(is_open=True, fill_fraction=0.35)
    b_open_high = compute_vessel_slosh_bounds(is_open=True, fill_fraction=0.80)

    assert b_open_low.max_lateral_accel_m_s2 < b_closed.max_lateral_accel_m_s2
    assert b_open_high.max_lateral_accel_m_s2 < b_open_low.max_lateral_accel_m_s2
    assert b_open_high.max_tool_tilt_rad < b_closed.max_tool_tilt_rad
    assert b_closed.shaper_kind == "none"
    assert b_open_high.shaper_kind == "EI"

    # 2. Compile valid WLP protocol graph onto 6-DoF UR5e and 7-DoF Franka Panda
    graph = parse_wlp_action_graph(PERMISSIVE_WLP_ANN, txt_source=PERMISSIVE_WLP_TXT, spdx_license="CC-BY-4.0")

    compiled_ur5e = compile_actions_to_se3_segments(graph.events, robot="ur5e")
    assert compiled_ur5e.valid is True
    assert len(compiled_ur5e.segments) == len(graph.events)
    assert compiled_ur5e.total_robot_duration_s > 0.0

    open_segs = [s for s in compiled_ur5e.segments if s.is_open_liquid_transport]
    closed_segs = [s for s in compiled_ur5e.segments if not s.is_open_liquid_transport]
    assert len(open_segs) >= 3
    assert len(closed_segs) >= 2

    for seg in compiled_ur5e.segments:
        assert seg.dof == 6
        assert seg.q_rad.shape[1] == 6
        assert seg.joint_limits_ok is True
        assert seg.measured_peak_lateral_accel_m_s2 <= seg.slosh_bounds.max_lateral_accel_m_s2
        if seg.slosh_eval is not None:
            assert seg.slosh_eval.spilled is False

    # Open-vessel segments enforce strictly tighter lateral acceleration bound than closed vortex/eject segments
    assert max(s.slosh_bounds.max_lateral_accel_m_s2 for s in open_segs) < min(
        s.slosh_bounds.max_lateral_accel_m_s2 for s in closed_segs
    )

    compiled_panda = compile_actions_to_se3_segments(graph.events[:4], robot="panda")
    assert compiled_panda.valid is True
    assert len(compiled_panda.segments) == 4
    assert all(s.dof == 7 and s.joint_limits_ok for s in compiled_panda.segments)

    # 3. Invalid sequence refuses unsafe SE(3) lowering cleanly (and raises when raise_on_invalid=True)
    bad_events = [_make_event(0, 0.0, 1.5, "vortex", "open_tube_without_lid")]
    rejected = compile_actions_to_se3_segments(bad_events)
    assert rejected.valid is False
    assert rejected.segments == ()
    with pytest.raises(ValueError, match="OPEN_CONTAINER_AGITATION"):
        compile_actions_to_se3_segments(bad_events, raise_on_invalid=True)


def test_leak_free_participant_and_protocol_group_splitting() -> None:
    events: List[AtomicActionEvent] = []
    # 6 participants across 6 protocols (24 total windows when sliced)
    for idx in range(6):
        p_id = f"P0{idx + 1}"
        prot_id = f"protocol_0{idx + 1}"
        rec_id = f"{p_id}_0{idx + 1}_01"
        for step_k in range(4):
            t0 = step_k * 4.0
            events.append(
                _make_event(
                    step_k,
                    t0,
                    t0 + 3.0,
                    "open" if step_k == 0 else "close",
                    "micro_tube",
                    participant_id=p_id,
                    protocol_id=prot_id,
                    recording_id=rec_id,
                )
            )

    windows = slice_action_windows(events, window_sec=6.0, stride_sec=4.0)
    assert len(windows) >= 18

    for mode in ("participant_id", "protocol_id", "auto"):
        split = split_action_logs_by_group(windows, group_by=mode, ratios=(0.60, 0.20, 0.20), seed=123)
        assert len(split.train) > 0 and len(split.val) > 0 and len(split.test) > 0

        train_p = {w.participant_id for w in split.train}
        val_p = {w.participant_id for w in split.val}
        test_p = {w.participant_id for w in split.test}
        assert train_p.isdisjoint(val_p)
        assert train_p.isdisjoint(test_p)
        assert val_p.isdisjoint(test_p)

        train_pr = {w.protocol_id for w in split.train}
        val_pr = {w.protocol_id for w in split.val}
        test_pr = {w.protocol_id for w in split.test}
        assert train_pr.isdisjoint(val_pr)
        assert train_pr.isdisjoint(test_pr)
        assert val_pr.isdisjoint(test_pr)

        train_rec = {w.recording_id for w in split.train}
        val_rec = {w.recording_id for w in split.val}
        test_rec = {w.recording_id for w in split.test}
        assert train_rec.isdisjoint(val_rec)
        assert train_rec.isdisjoint(test_rec)
        assert val_rec.isdisjoint(test_rec)


def test_cli_smoke_fetcher_sha256_manifest_and_zero_finebio_git_guard(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. python -m lab_hands.action_log_pipeline --demo-wlp CLI check
    out_json = tmp_path / "demo_report.json"
    rc_demo = pipeline_cli_main(["--demo-wlp", "--output", str(out_json)])
    assert rc_demo == 0
    demo_payload = json.loads(capsys.readouterr().out)
    assert demo_payload["valid"] is True
    assert demo_payload["n_segments"] == 7
    assert out_json.is_file()

    # 2. CLI FineBio license gate blocks without --allow-non-commercial (rc == 3)
    fb_file = tmp_path / "P01_01_01.tsv"
    fb_file.write_text(SYNTHETIC_FINEBIO_TSV, encoding="utf-8")
    rc_fb_blocked = pipeline_cli_main(["--input", str(fb_file), "--source", "finebio"])
    assert rc_fb_blocked == 3
    err_fb = json.loads(capsys.readouterr().err)
    assert err_fb["error_type"] == "NonCommercialDatasetBlockedError"

    # Explicitly opting in (--allow-non-commercial) validates and compiles cleanly (rc == 0)
    rc_fb_ok = pipeline_cli_main(
        ["--input", str(fb_file), "--source", "finebio", "--allow-non-commercial", "--compile-se3"]
    )
    assert rc_fb_ok == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["valid"] is True

    # 3. scripts/fetch_action_logs.py blocks --source finebio without --allow-non-commercial
    with pytest.raises(NonCommercialDatasetBlockedError):
        fetch_logs_cli.fetch_action_logs("finebio", out_dir=tmp_path / "dl")

    rc_fetch_blocked = fetch_logs_cli.main(["--source", "finebio", "--out-dir", str(tmp_path / "dl")])
    assert rc_fetch_blocked == 3
    fetch_err = json.loads(capsys.readouterr().err)
    assert fetch_err["error_type"] == "NonCommercialDatasetBlockedError"

    # 4. scripts/fetch_action_logs.py downloads permissive WLP with verified SHA-256 manifest
    def _mock_http_get(url: str, _timeout: float) -> bytes:
        if url.endswith(".ann"):
            return PERMISSIVE_WLP_ANN.encode("utf-8")
        if url.endswith(".txt"):
            return PERMISSIVE_WLP_TXT.encode("utf-8")
        raise AssertionError(f"Unexpected URL: {url}")

    manifest_path = fetch_logs_cli.fetch_action_logs(
        "wlp",
        out_dir=tmp_path / "action_logs",
        protocol_ids=("protocol_0",),
        max_protocols=1,
        http_get=_mock_http_get,
    )
    assert manifest_path.is_file()
    ok_manifest, errs = fetch_logs_cli.verify_action_log_manifest(manifest_path)
    assert ok_manifest is True and errs == []

    # Corrupting a byte triggers deterministic SHA-256 mismatch detection
    ann_dl = manifest_path.parent / "protocol_0.ann"
    ann_dl.write_bytes(ann_dl.read_bytes() + b"\n# tampered\n")
    ok_tampered, errs_tampered = fetch_logs_cli.verify_action_log_manifest(manifest_path)
    assert ok_tampered is False
    assert any("SHA-256" in e or "Size" in e for e in errs_tampered)

    # 5. Subprocess `python -m lab_hands.action_log_pipeline --list-sources` smoke check
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-m", "lab_hands.action_log_pipeline", "--list-sources"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    listed = json.loads(proc.stdout)
    assert len(listed) == 1 and listed[0]["source_id"] == "wlp"

    # 6. Verify ZERO FineBio files or >500 KB files are tracked in git
    git_files = subprocess.run(
        ["git", "ls-files"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    for rel in git_files:
        low_rel = rel.lower()
        assert not low_rel.startswith("data/"), f"Git-tracked file inside data/: {rel}"
        assert "finebio" not in Path(rel).name.lower(), f"Forbidden FineBio file tracked in git: {rel}"
        full_p = repo_root / rel
        if full_p.is_file():
            assert full_p.stat().st_size <= 500 * 1024, f"Tracked file exceeds 500 KB: {rel}"


def test_finebio_lid_open_close_rack_grasp_and_stock_reentry_contamination() -> None:
    validator = WetLabStateValidator(
        initial_containers={
            "cell_culture_plate": ContainerState(
                container_id="cell_culture_plate",
                is_open=False,
                volume_ul=180.0,
                max_volume_ul=360.0,
                reagents={"media_dmem"},
            ),
            "50ml_tube": ContainerState(
                container_id="50ml_tube",
                is_open=False,
                volume_ul=15000.0,
                max_volume_ul=50000.0,
                reagents={"trypsin"},
            ),
        }
    )

    # FineBio low-level composite lid removal/replacement + rack pickup/return + stock re-entry check
    seq_valid_lid = [
        _make_event(0, 0.0, 1.0, "insert", "blue_pipette", "blue_tip", hand="right"),
        _make_event(1, 0.2, 1.1, "take", "cell_culture_plate_lid", "cell_culture_plate", hand="left"),
        _make_event(2, 1.2, 2.0, "take", "cell_culture_plate", None, hand="left"),
        _make_event(3, 1.3, 2.2, "open", "50ml_tube", None, hand="right"),
        _make_event(4, 2.4, 3.4, "aspirate", "blue_pipette", "50ml_tube", hand="right", volume_ul=100.0),
        _make_event(5, 3.6, 4.6, "dispense", "blue_pipette", "cell_culture_plate", hand="right", volume_ul=100.0),
        _make_event(6, 4.7, 5.4, "put", "cell_culture_plate", None, hand="left"),
        _make_event(7, 5.5, 6.2, "put", "cell_culture_plate_lid", "cell_culture_plate", hand="left"),
        _make_event(8, 6.4, 8.0, "shake", "cell_culture_plate", None, hand="left"),
    ]
    val_ok = validator.validate(seq_valid_lid)
    assert val_ok.valid is True
    assert val_ok.container_states["cell_culture_plate"].is_open is False
    assert val_ok.container_states["cell_culture_plate"].on_rack is True

    # Re-entering stock 50ml_tube after dispensing into media_dmem plate without changing tip -> cross-contamination!
    seq_reentry_bad = seq_valid_lid[:6] + [
        _make_event(6, 4.8, 5.8, "aspirate", "blue_pipette", "50ml_tube", hand="right", volume_ul=50.0),
    ]
    val_bad = validator.validate(seq_reentry_bad)
    assert val_bad.valid is False
    assert any(v.code == "TIP_CROSS_CONTAMINATION" for v in val_bad.violations)


def test_wlp_discontinuous_spans_and_event_reference_chaining() -> None:
    discontinuous_ann = (
        "T1\tAction 0 4;10 14\tOpen tube\n"
        "T2\tLocation 15 26\tsample_tube\n"
        "E1\tAction:T1 Acts-on:T2\n"
        "T3\tAction 28 33\tClose\n"
        "E2\tAction:T3 Acts-on:T2\n"
        "T4\tAction 35 41\tInvert\n"
        "T5\tNumerical 42 45\t6-8\n"
        "E3\tAction:T4 Acts-on:T2 Count:T5 Using:E2\n"
    )
    graph = parse_wlp_action_graph(discontinuous_ann, protocol_id="wlp_disc_01", spdx_license="MIT")
    assert len(graph.events) == 3
    assert graph.entities[0].start_char == 0
    assert graph.entities[0].end_char == 14
    val = WetLabStateValidator().validate(graph.events)
    assert val.valid is True
    summary = compile_actions_to_se3_segments(graph.events).to_summary_dict()
    assert summary["valid"] is True
    assert summary["n_segments"] == 3

