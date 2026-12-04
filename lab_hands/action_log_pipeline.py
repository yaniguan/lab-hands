"""Wet-Lab Atomic Manipulation Action-Log Pipeline (`FineBio` + `WLP` -> `SE(3)` Slosh-Safe Segments).

Provides:
1. **Fail-Closed Provenance & License Gate (`enforce_action_log_license_gate`)**:
   - Blocks `FineBio` (`aistairc/FineBio`, `LicenseRef-FineBio-NC`, `commercial_use_ok=False`,
     `redistribution_ok=False`, `doi:10.1007/s11263-025-02523-2`) with
     `NonCommercialDatasetBlockedError` by default (`commercial_only=True` or
     `allow_non_commercial=False`) unless the caller explicitly opts in with
     `allow_non_commercial=True` and `commercial_only=False` for academic benchmarking.
   - Rejects `UNASSERTED`, `NOASSERTION`, missing, or unknown SPDX identifiers fail-closed
     (`UnassertedLicenseError`).
   - Permits `WLP` (`Wet Lab Protocol Corpus`, `Apache-2.0` / `CC-BY-4.0` / `MIT`).
2. **Multi-Schema Wet-Lab Action-Log Ingestors**:
   - `parse_finebio_action_log`: Parses FineBio timestamped hierarchical atomic manipulation logs
     (`start_sec`, `end_sec`, `task_label`, `atomic_verb`, `manipulated_object`, `affected_object`,
     `hand_side`, `view_id`) from TSV/TXT/CSV transcripts and JSON/JSONL/ActionFormer payloads.
   - `parse_wlp_action_graph`: Parses `Wet Lab Protocol Corpus` (`WLP`) brat Standoff `.ann`/`.txt`
     entity/event/relation annotations and JSON/JSONL action graphs into `WLPActionGraph` and
     ordered `AtomicActionEvent` sequences.
3. **Physical Precondition & State Validator (`WetLabStateValidator`)**:
   - Tracks per-container (`is_open`, `volume_ul`, `reagents`, `on_rack`, `max_volume_ul`) and
     per-pipette/hand (`has_tip`, `tip_contaminated`, `held_volume_ul`, `held_object`) state
     transitions across timestamped operations.
   - Enforces cap-open before pipetting, tip-attached before liquid contact, contaminated-tip
     ejection before contacting a different reagent vessel (unless explicitly mixing the same
     vessel), cap-closed before agitation (`vortex`/`shake`/`centrifuge`/`invert`), and monotonic
     non-overlapping per-hand timestamps (`end_sec >= start_sec`).
4. **`SE(3)` Slosh-Safe Trajectory Compiler (`compile_actions_to_se3_segments`)**:
   - Lowers validated atomic manipulation sequences onto 6-DoF `UR5eArm` / 7-DoF `PandaArm`
     `SE(3)` trajectories using `kinematics_se3.py` and `slosh_dynamics.py`, enforcing stricter
     lateral acceleration and tool-tilt bounds (plus `EI`/`ZVD` Bessel input shaping) when
     transporting an uncapped liquid-filled container vs a capped/sealed container.
5. **Leak-Free Participant / Protocol Group Splitter (`split_action_logs_by_group`)**:
   - Partitions events or temporal windows across `train`/`val`/`test` with zero leakage across
     `participant_id`, `protocol_id`, and `recording_id`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .kinematics import PoseSE3
from .kinematics_se3 import DEFAULT_PANDA, DEFAULT_UR5E, PandaArm, SerialChainSE3, UR5eArm
from .labware import DeckLayout, PlateGeometry
from .slosh_dynamics import (
    GRAVITY_M_S2,
    LIQUID_CATALOG,
    LiquidPhysicalSpec,
    NonlinearSloshEval,
    ShaperKind,
    build_minimum_jerk_se3_trajectory,
    compute_bessel_slosh_omega,
    compute_viscous_slosh_damping,
    design_input_shaper,
    shape_joint_trajectory,
    simulate_nonlinear_bessel_slosh,
)

# ---------------------------------------------------------------------------
# 1. Provenance Registry & Fail-Closed License Gate
# ---------------------------------------------------------------------------


class ActionLogLicenseError(PermissionError):
    """Base fail-closed exception raised when an action-log dataset violates license policy."""


class NonCommercialDatasetBlockedError(ActionLogLicenseError):
    """Raised when a non-commercial dataset (e.g. FineBio `LicenseRef-FineBio-NC`) is blocked."""


class UnassertedLicenseError(ActionLogLicenseError):
    """Raised when an action-log source carries an `UNASSERTED`, missing, or unknown license."""


@dataclass(frozen=True)
class ActionLogSourceSpec:
    """Registered provenance and licensing metadata for a wet-lab action-log corpus."""

    source_id: str
    title: str
    spdx_license: str
    commercial_use_ok: bool
    redistribution_ok: bool
    url: str
    doi: Optional[str]
    venue: str
    supported_formats: Tuple[str, ...]
    summary: str


PERMISSIVE_SPDX_LICENSES: Set[str] = {
    "APACHE-2.0",
    "CC-BY-4.0",
    "MIT",
    "BSD-3-CLAUSE",
    "BSD-2-CLAUSE",
    "CC0-1.0",
}

UNASSERTED_SPDX_TOKENS: Set[str] = {
    "",
    "UNASSERTED",
    "NOASSERTION",
    "NONE",
    "UNKNOWN",
    "UNLICENSED",
    "MISSING",
    "NULL",
    "N/A",
}

ACTION_LOG_SOURCE_REGISTRY: Dict[str, ActionLogSourceSpec] = {
    "finebio": ActionLogSourceSpec(
        source_id="finebio",
        title="FineBio: Fine-Grained Video Dataset of Biological Experiments",
        spdx_license="LicenseRef-FineBio-NC",
        commercial_use_ok=False,
        redistribution_ok=False,
        url="https://github.com/aistairc/FineBio",
        doi="10.1007/s11263-025-02523-2",
        venue="CVPR 2024 / IJCV 2025",
        supported_formats=("tsv", "txt", "json", "jsonl"),
        summary=(
            "Multi-view (egocentric + 5 benchtop cameras, 32 participants, 7 protocols) timestamped "
            "hierarchical step and atomic wet-lab manipulation annotations. Strictly non-commercial "
            "(academic research only; zero redistribution in git)."
        ),
    ),
    "wlp": ActionLogSourceSpec(
        source_id="wlp",
        title="Wet Lab Protocol Corpus (WLP)",
        spdx_license="CC-BY-4.0",
        commercial_use_ok=True,
        redistribution_ok=True,
        url="https://github.com/chaitanya2334/WLP-Dataset",
        doi="10.18653/v1/N18-2097",
        venue="NAACL-HLT 2018 / WNUT 2020",
        supported_formats=("brat_ann", "json", "jsonl"),
        summary=(
            "Annotated wet-lab molecular biology protocol action graphs (brat Standoff .ann/.txt "
            "entities, action triggers, and role relations from protocols.io under CC-BY-4.0 / Apache-2.0 / MIT)."
        ),
    ),
}

_SOURCE_ALIASES: Dict[str, str] = {
    "finebio": "finebio",
    "aistairc_finebio": "finebio",
    "aistairc/finebio": "finebio",
    "wlp": "wlp",
    "wlp_corpus": "wlp",
    "wlp_dataset": "wlp",
    "wet_lab_protocol_corpus": "wlp",
    "wnut_2020_wlp": "wlp",
}


def _is_noncommercial_license_token(token: str) -> bool:
    upper = token.strip().upper()
    parts = upper.replace("_", "-").split("-")
    return (
        "NC" in parts
        or "NONCOMMERCIAL" in upper
        or "NON-COMMERCIAL" in upper
        or upper.startswith("LICENSEREF-")
    )


def enforce_action_log_license_gate(
    source_id: str,
    *,
    spdx_license: Optional[str] = None,
    commercial_only: Optional[bool] = None,
    allow_non_commercial: bool = False,
) -> ActionLogSourceSpec:
    """Validate dataset provenance and enforce fail-closed SPDX commercial-use gating.

    Rules:
    - Any missing, empty, `UNASSERTED`, `NOASSERTION`, or unrecognized SPDX license raises
      `UnassertedLicenseError` unconditionally (even when `allow_non_commercial=True`).
    - Non-commercial datasets (including `FineBio` `LicenseRef-FineBio-NC`) raise
      `NonCommercialDatasetBlockedError` by default (`commercial_only=True` or
      `allow_non_commercial=False`). Academic benchmarking requires BOTH
      `allow_non_commercial=True` AND `commercial_only=False` (or omitted `commercial_only`).
    """
    if not isinstance(source_id, str) or not source_id.strip():
        raise UnassertedLicenseError("Action-log source_id must be a non-empty string.")

    norm_src = _SOURCE_ALIASES.get(
        source_id.strip().lower().replace("-", "_"),
        source_id.strip().lower(),
    )
    base_spec = ACTION_LOG_SOURCE_REGISTRY.get(norm_src)

    # Check explicit spdx_license override if supplied (including empty string / UNASSERTED!)
    if spdx_license is not None:
        if not isinstance(spdx_license, str):
            raise UnassertedLicenseError(f"Invalid non-string SPDX license {spdx_license!r}.")
        lic_str = spdx_license.strip()
        if lic_str.upper() in UNASSERTED_SPDX_TOKENS:
            raise UnassertedLicenseError(
                f"Rejected UNASSERTED or missing SPDX license {spdx_license!r} for source {source_id!r}."
            )
    elif base_spec is not None:
        lic_str = base_spec.spdx_license
    else:
        raise UnassertedLicenseError(
            f"Unregistered action-log source {source_id!r} without explicit SPDX license."
        )

    lic_upper = lic_str.upper()
    if lic_upper in UNASSERTED_SPDX_TOKENS:
        raise UnassertedLicenseError(
            f"Rejected UNASSERTED or missing SPDX license {lic_str!r} for source {source_id!r}."
        )

    is_permissive = lic_upper in PERMISSIVE_SPDX_LICENSES
    is_nc = _is_noncommercial_license_token(lic_str)

    if not is_permissive and not is_nc:
        raise UnassertedLicenseError(
            f"Unrecognized or unverified SPDX license {lic_str!r} for source {source_id!r}; "
            f"expected one of {sorted(PERMISSIVE_SPDX_LICENSES)} or an explicit non-commercial LicenseRef."
        )

    commercial_ok = bool(is_permissive and not is_nc and (base_spec.commercial_use_ok if base_spec else True))
    redistrib_ok = bool(commercial_ok and (base_spec.redistribution_ok if base_spec else True))

    eff_spec = ActionLogSourceSpec(
        source_id=base_spec.source_id if base_spec is not None else norm_src,
        title=base_spec.title if base_spec is not None else norm_src,
        spdx_license=lic_str,
        commercial_use_ok=commercial_ok,
        redistribution_ok=redistrib_ok,
        url=base_spec.url if base_spec is not None else "https://protocols.io/",
        doi=base_spec.doi if base_spec is not None else None,
        venue=base_spec.venue if base_spec is not None else "custom",
        supported_formats=base_spec.supported_formats if base_spec is not None else ("json",),
        summary=base_spec.summary if base_spec is not None else "Custom action-log dataset.",
    )

    eff_commercial_only = (not bool(allow_non_commercial)) if commercial_only is None else bool(commercial_only)
    if not eff_spec.commercial_use_ok:
        if eff_commercial_only or not bool(allow_non_commercial):
            raise NonCommercialDatasetBlockedError(
                f"Blocked non-commercial dataset {eff_spec.source_id!r} "
                f"(SPDX: {eff_spec.spdx_license}, commercial_use_ok={eff_spec.commercial_use_ok}, "
                f"redistribution_ok={eff_spec.redistribution_ok}). "
                "Pass allow_non_commercial=True and commercial_only=False explicitly for academic benchmarking."
            )

    return eff_spec


def list_action_log_sources(*, commercial_only: bool = True) -> List[ActionLogSourceSpec]:
    """List registered wet-lab action-log sources filtered by commercial-use policy."""
    specs = list(ACTION_LOG_SOURCE_REGISTRY.values())
    if commercial_only:
        specs = [s for s in specs if s.commercial_use_ok]
    return specs


# ---------------------------------------------------------------------------
# 2. Normalized Atomic Action Schema & FineBio / WLP Parsers
# ---------------------------------------------------------------------------

_FINEBIO_TAKE_RE = re.compile(
    r"^(?P<participant>P\d{2,3})_(?P<protocol>\d{2})_(?P<take>\d{2})(?:_(?P<view>[A-Za-z0-9]+))?$",
    re.IGNORECASE,
)
_VOLUME_RE = re.compile(
    r"(?P<lo>\d+(?:\.\d+)?)(?:\s*[-–]\s*(?P<hi>\d+(?:\.\d+)?))?\s*"
    r"(?P<unit>ul|µl|μl|microliter(?:s)?|ml|milliliter(?:s)?|l|liter(?:s)?|nl)\b",
    re.IGNORECASE,
)
_DURATION_RE = re.compile(
    r"(?P<lo>\d+(?:\.\d+)?)(?:\s*[-–]\s*(?P<hi>\d+(?:\.\d+)?))?\s*"
    r"(?P<unit>ms|msec|s|sec|second(?:s)?|m|min|minute(?:s)?|h|hr|hour(?:s)?)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AtomicActionEvent:
    """Normalized wet-lab atomic manipulation event shared across FineBio and WLP."""

    event_id: str
    source_dataset: str
    spdx_license: str
    participant_id: str
    protocol_id: str
    recording_id: str
    start_sec: float
    end_sec: float
    task_label: str
    atomic_verb: str
    manipulated_object: str
    affected_object: Optional[str] = None
    hand_side: str = "right"
    view_id: str = "T1"
    volume_ul: Optional[float] = None
    reagent_name: Optional[str] = None
    source_ref: Optional[str] = None
    target_ref: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_sec(self) -> float:
        return float(self.end_sec - self.start_sec)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BratEntitySpan:
    """Single `T`-line span annotation from a WLP brat Standoff `.ann` file."""

    span_id: str
    entity_type: str
    start_char: int
    end_char: int
    text: str


@dataclass(frozen=True)
class BratRelationEdge:
    """Single role edge (`E`-line argument or `R`-line binary relation) in a WLP action graph."""

    edge_id: str
    relation_type: str
    source_id: str
    target_id: str


@dataclass(frozen=True)
class WLPActionGraph:
    """Parsed `Wet Lab Protocol Corpus` (`WLP`) protocol action graph and ordered atomic events."""

    protocol_id: str
    spdx_license: str
    text: str
    entities: Tuple[BratEntitySpan, ...]
    edges: Tuple[BratRelationEdge, ...]
    events: Tuple[AtomicActionEvent, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "spdx_license": self.spdx_license,
            "text": self.text,
            "entities": [asdict(e) for e in self.entities],
            "edges": [asdict(ed) for ed in self.edges],
            "events": [ev.to_dict() for ev in self.events],
        }


def _parse_finebio_recording_ids(raw_id: str, default_view: str = "T1") -> Tuple[str, str, str, str]:
    """Extract `(participant_id, protocol_id, recording_id, view_id)` from FineBio take stem."""
    clean = raw_id.strip() or "P01_01_01"
    m = _FINEBIO_TAKE_RE.match(clean)
    if m:
        p_id = m.group("participant").upper()
        prot_id = f"protocol_{m.group('protocol')}"
        rec_id = f"{p_id}_{m.group('protocol')}_{m.group('take')}"
        view = m.group("view") or default_view
        return p_id, prot_id, rec_id, view
    return "P01", "protocol_01", clean, default_view


def _parse_volume_ul(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip()
    if not text:
        return None
    try:
        val = float(text)
        return val if math.isfinite(val) else None
    except ValueError:
        pass
    m = _VOLUME_RE.search(text)
    if not m:
        return None
    lo = float(m.group("lo"))
    hi = float(m.group("hi")) if m.group("hi") is not None else lo
    val = 0.5 * (lo + hi)
    unit = m.group("unit").lower()
    if unit in {"ml", "milliliter", "milliliters"}:
        return val * 1000.0
    if unit in {"l", "liter", "liters"}:
        return val * 1_000_000.0
    if unit == "nl":
        return val * 1e-3
    return val


def _parse_duration_sec(raw: Any, default_sec: float = 2.0) -> float:
    if raw is None:
        return default_sec
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return val if math.isfinite(val) and val > 0.0 else default_sec
    m = _DURATION_RE.search(str(raw))
    if not m:
        return default_sec
    lo = float(m.group("lo"))
    hi = float(m.group("hi")) if m.group("hi") is not None else lo
    val = 0.5 * (lo + hi)
    unit = m.group("unit").lower()
    if unit in {"ms", "msec"}:
        return max(0.05, val * 1e-3)
    if unit in {"m", "min", "minute", "minutes"}:
        return val * 60.0
    if unit in {"h", "hr", "hour", "hours"}:
        return val * 3600.0
    return max(0.05, val)


def _clean_optional_token(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"none", "null", "na", "n/a", "-"}:
        return None
    return s


def _normalize_hand_side(raw: Any) -> str:
    if raw is None:
        return "right"
    s = str(raw).strip().lower().replace("_hand", "")
    if s in {"left", "l", "lh"}:
        return "left"
    if s in {"right", "r", "rh"}:
        return "right"
    if s in {"both", "bimanual", "two_hands"}:
        return "bimanual"
    if s in {"robot", "gantry", "arm"}:
        return "robot"
    return s or "right"


def _record_to_finebio_event(
    rec: Mapping[str, Any],
    *,
    idx: int,
    default_recording_id: str,
    default_view_id: str,
    spec: ActionLogSourceSpec,
    commercial_only: Optional[bool],
    allow_non_commercial: bool,
) -> AtomicActionEvent:
    if "spdx_license" in rec or "license" in rec:
        rec_lic = rec.get("spdx_license", rec.get("license"))
        enforce_action_log_license_gate(
            "finebio",
            spdx_license="" if rec_lic is None else str(rec_lic),
            commercial_only=commercial_only,
            allow_non_commercial=allow_non_commercial,
        )

    raw_rec_id = str(rec.get("recording_id", rec.get("take_id", default_recording_id))).strip()
    p_def, prot_def, norm_rec_id, view_def = _parse_finebio_recording_ids(raw_rec_id, default_view=default_view_id)

    seg = rec.get("segment")
    if isinstance(seg, Sequence) and not isinstance(seg, (str, bytes)) and len(seg) == 2:
        t0 = float(seg[0])
        t1 = float(seg[1])
    else:
        t0 = float(rec.get("start_sec", rec.get("start_s", rec.get("start", 0.0))))
        t1 = float(rec.get("end_sec", rec.get("end_s", rec.get("end", t0))))

    verb = str(
        rec.get("atomic_verb", rec.get("verb_label", rec.get("verb", "manipulate")))
    ).strip().lower()
    manip = str(
        rec.get("manipulated_object", rec.get("manipulated_label", rec.get("manipulated", "micropipette")))
    ).strip()
    aff = _clean_optional_token(
        rec.get("affected_object", rec.get("affected_label", rec.get("affected")))
    )
    task_lbl = str(
        rec.get(
            "task_label",
            rec.get("step_label", rec.get("atomic_operation_label", f"{verb}_{manip}")),
        )
    ).strip()
    hand = _normalize_hand_side(rec.get("hand_side", rec.get("hand_label", rec.get("hand", "right"))))
    view_id = str(rec.get("view_id", rec.get("camera_id", view_def))).strip() or view_def
    part_id = str(rec.get("participant_id", p_def)).strip() or p_def
    prot_id = str(rec.get("protocol_id", prot_def)).strip() or prot_def
    ev_id = str(rec.get("event_id", f"{norm_rec_id}:ev{idx:04d}")).strip()

    vol_ul = _parse_volume_ul(rec.get("volume_ul", rec.get("amount")))
    reagent = _clean_optional_token(rec.get("reagent_name", rec.get("reagent")))
    src_ref = _clean_optional_token(rec.get("source_ref"))
    dst_ref = _clean_optional_token(rec.get("target_ref", rec.get("well_ref")))

    return AtomicActionEvent(
        event_id=ev_id,
        source_dataset=spec.source_id,
        spdx_license=spec.spdx_license,
        participant_id=part_id,
        protocol_id=prot_id,
        recording_id=norm_rec_id,
        start_sec=t0,
        end_sec=t1,
        task_label=task_lbl,
        atomic_verb=verb,
        manipulated_object=manip,
        affected_object=aff,
        hand_side=hand,
        view_id=view_id,
        volume_ul=vol_ul,
        reagent_name=reagent,
        source_ref=src_ref,
        target_ref=dst_ref,
    )


def parse_finebio_action_log(
    source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    recording_id: Optional[str] = None,
    view_id: str = "T1",
    spdx_license: Optional[str] = None,
    commercial_only: Optional[bool] = None,
    allow_non_commercial: bool = False,
) -> List[AtomicActionEvent]:
    """Ingest FineBio timestamped hierarchical atomic manipulation logs (TSV/TXT/CSV or JSON/JSONL).

    Enforces the `LicenseRef-FineBio-NC` gate BEFORE reading or returning any annotations:
    raises `NonCommercialDatasetBlockedError` unless `allow_non_commercial=True` and
    `commercial_only=False` (or omitted).
    """
    spec = enforce_action_log_license_gate(
        "finebio",
        spdx_license=spdx_license,
        commercial_only=commercial_only,
        allow_non_commercial=allow_non_commercial,
    )

    default_rec = recording_id or "P01_01_01"
    raw_records: List[Dict[str, Any]] = []

    if isinstance(source, Path) or (
        isinstance(source, str)
        and "\n" not in source
        and "\t" not in source
        and not source.lstrip().startswith(("{", "["))
        and Path(source).exists()
    ):
        path = Path(source)
        default_rec = recording_id or path.stem
        text = path.read_text(encoding="utf-8")
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            raw_records = [dict(json.loads(ln)) for ln in text.splitlines() if ln.strip()]
        elif suffix == ".json":
            return parse_finebio_action_log(
                text,
                recording_id=default_rec,
                view_id=view_id,
                spdx_license=spdx_license,
                commercial_only=commercial_only,
                allow_non_commercial=allow_non_commercial,
            )
        else:
            raw_records = _parse_finebio_tabular_text(text, default_rec=default_rec, suffix=suffix)
    elif isinstance(source, str):
        stripped = source.strip()
        if not stripped:
            raise ValueError("Empty FineBio action-log input.")
        if stripped.startswith(("{", "[")):
            lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
            if len(lines) > 1 and all(ln.startswith("{") for ln in lines):
                raw_records = [dict(json.loads(ln)) for ln in lines]
            else:
                parsed_json = json.loads(stripped)
                return parse_finebio_action_log(
                    parsed_json,
                    recording_id=default_rec,
                    view_id=view_id,
                    spdx_license=spdx_license,
                    commercial_only=commercial_only,
                    allow_non_commercial=allow_non_commercial,
                )
        else:
            raw_records = _parse_finebio_tabular_text(stripped, default_rec=default_rec, suffix=".tsv")
    elif isinstance(source, Mapping):
        if "spdx_license" in source or "license" in source:
            top_lic = source.get("spdx_license", source.get("license"))
            spec = enforce_action_log_license_gate(
                "finebio",
                spdx_license="" if top_lic is None else str(top_lic),
                commercial_only=commercial_only,
                allow_non_commercial=allow_non_commercial,
            )
        if "database" in source and isinstance(source["database"], Mapping):
            db = source["database"]
            keys = [recording_id] if recording_id is not None and recording_id in db else sorted(db.keys())
            for k in keys:
                entry = db[k]
                task_lbl = str(entry.get("task_label", entry.get("subset", "wetlab_protocol")))
                for ann in entry.get("annotations", []):
                    d = dict(ann)
                    d.setdefault("recording_id", str(k))
                    d.setdefault("task_label", task_lbl)
                    raw_records.append(d)
        elif "events" in source and isinstance(source["events"], Sequence):
            rec_id = str(recording_id or source.get("recording_id", default_rec))
            for ev in source["events"]:
                d = dict(ev)
                d.setdefault("recording_id", rec_id)
                for meta_k in ("participant_id", "protocol_id", "view_id", "task_label"):
                    if meta_k in source and meta_k not in d:
                        d[meta_k] = source[meta_k]
                raw_records.append(d)
        elif "annotations" in source and isinstance(source["annotations"], Sequence):
            rec_id = str(recording_id or source.get("take_id", source.get("recording_id", default_rec)))
            for ann in source["annotations"]:
                d = dict(ann)
                d.setdefault("recording_id", rec_id)
                raw_records.append(d)
        elif any(
            k in source
            for k in ("atomic_verb", "verb_label", "verb", "start_sec", "start_s", "segment")
        ):
            d = dict(source)
            d.setdefault("recording_id", default_rec)
            raw_records.append(d)
        else:
            raise ValueError("Unsupported FineBio mapping payload; expected 'database', 'events', or 'annotations'.")
    else:
        raw_records = [dict(item) for item in source]

    return [
        _record_to_finebio_event(
            rec,
            idx=i,
            default_recording_id=default_rec,
            default_view_id=view_id,
            spec=spec,
            commercial_only=commercial_only,
            allow_non_commercial=allow_non_commercial,
        )
        for i, rec in enumerate(raw_records)
    ]


_HEADER_SYNONYMS: Dict[str, str] = {
    "start": "start_sec",
    "start_s": "start_sec",
    "start_sec": "start_sec",
    "end": "end_sec",
    "end_s": "end_sec",
    "end_sec": "end_sec",
    "task": "task_label",
    "step": "task_label",
    "step_label": "task_label",
    "action_label": "task_label",
    "task_label": "task_label",
    "verb": "atomic_verb",
    "verb_label": "atomic_verb",
    "atomic_verb": "atomic_verb",
    "manipulated": "manipulated_object",
    "manipulated_label": "manipulated_object",
    "manipulated_object": "manipulated_object",
    "affected": "affected_object",
    "affected_label": "affected_object",
    "affected_object": "affected_object",
    "hand": "hand_side",
    "hand_label": "hand_side",
    "hand_side": "hand_side",
    "view": "view_id",
    "camera": "view_id",
    "camera_id": "view_id",
    "view_id": "view_id",
    "participant_id": "participant_id",
    "protocol_id": "protocol_id",
    "recording_id": "recording_id",
    "take_id": "recording_id",
    "volume_ul": "volume_ul",
    "reagent": "reagent_name",
    "reagent_name": "reagent_name",
    "source_ref": "source_ref",
    "target_ref": "target_ref",
}


def _parse_finebio_tabular_text(text: str, *, default_rec: str, suffix: str) -> List[Dict[str, Any]]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError("FineBio tabular transcript contains zero non-comment rows.")

    first_line = lines[0]
    if "\t" in first_line:
        rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter="\t"))
    elif suffix == ".csv" or ("," in first_line and " " not in first_line.split(",")[0].strip()):
        rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=","))
    else:
        rows = [ln.split() for ln in lines]

    if not rows:
        return []

    first_tokens = [tok.strip().lower() for tok in rows[0]]
    has_header = bool(first_tokens and first_tokens[0] in {"start", "start_s", "start_sec", "recording_id", "take_id", "event_id"})

    records: List[Dict[str, Any]] = []
    if has_header:
        col_names = [_HEADER_SYNONYMS.get(tok, tok) for tok in first_tokens]
        for r in rows[1:]:
            if not r or all(not c.strip() for c in r):
                continue
            d: Dict[str, Any] = {"recording_id": default_rec}
            for c_idx, val in enumerate(r):
                if c_idx < len(col_names):
                    d[col_names[c_idx]] = val.strip()
            records.append(d)
        return records

    for r in rows:
        parts = [p.strip() for p in r if p is not None]
        if len(parts) < 4:
            raise ValueError(f"Expected >= 4 columns in FineBio row, got {parts!r}")
        rec: Dict[str, Any] = {
            "recording_id": default_rec,
            "start_sec": float(parts[0]),
            "end_sec": float(parts[1]),
        }
        if len(parts) >= 8:
            rec["task_label"] = parts[2]
            rec["atomic_verb"] = parts[3]
            rec["manipulated_object"] = parts[4]
            rec["affected_object"] = parts[5]
            rec["hand_side"] = parts[6]
            rec["view_id"] = parts[7]
        elif len(parts) == 7:
            # Support both (start, end, task, verb, manip, affected, hand) and FineBio (start, end, task, hand, verb, manip, affected)
            if parts[3].lower() in {"left", "right", "left_hand", "right_hand", "bimanual"}:
                rec["task_label"] = parts[2]
                rec["hand_side"] = parts[3]
                rec["atomic_verb"] = parts[4]
                rec["manipulated_object"] = parts[5]
                rec["affected_object"] = parts[6]
            else:
                rec["task_label"] = parts[2]
                rec["atomic_verb"] = parts[3]
                rec["manipulated_object"] = parts[4]
                rec["affected_object"] = parts[5]
                rec["hand_side"] = parts[6]
        elif len(parts) == 6:
            rec["atomic_verb"] = parts[2]
            rec["manipulated_object"] = parts[3]
            rec["affected_object"] = parts[4]
            rec["hand_side"] = parts[5]
            rec["task_label"] = f"{parts[2]}_{parts[3]}"
        else:
            rec["atomic_verb"] = parts[2]
            rec["manipulated_object"] = parts[3]
            rec["affected_object"] = parts[4] if len(parts) == 5 else None
            rec["task_label"] = f"{parts[2]}_{parts[3]}"
        records.append(rec)
    return records


def _canonicalize_wlp_verb(raw_verb: str, context_text: str = "") -> str:
    tok = raw_verb.strip().lower().replace("-", "_").replace(" ", "_")
    ctx = context_text.lower()
    if tok in {"uncap", "open", "unseal", "open_cap", "remove_lid", "remove_cap"}:
        return "open"
    if tok in {"cap", "close", "seal", "close_cap", "replace_cap", "replace_lid"}:
        return "close"
    if tok in {"attach_tip", "pick_up_tip", "insert_tip", "mount_tip"} or (
        tok in {"attach", "mount", "pick_up", "insert"} and "tip" in ctx
    ):
        return "attach_tip"
    if tok in {"eject_tip", "discard_tip", "drop_tip", "eject"} or (
        tok in {"discard", "remove", "drop", "eject"} and "tip" in ctx
    ):
        return "eject_tip"
    if tok in {"aspirate", "withdraw", "draw", "suck", "take_up"}:
        return "aspirate"
    if tok in {"dispense", "add", "aliquot", "deliver", "expel"}:
        return "dispense"
    if tok in {"pipette", "pipet"}:
        if "up and down" in ctx or "resuspend" in ctx or "mix" in ctx:
            return "mix"
        return "pipette"
    if tok in {"mix", "resuspend", "triturate", "homogenize"}:
        if "vortex" in ctx and "not vortex" not in ctx:
            return "vortex"
        return "mix"
    if tok in {"vortex"}:
        return "vortex"
    if tok in {"shake", "agitate"}:
        return "shake"
    if tok in {"centrifuge", "spin", "spin_down", "pellet"}:
        return "centrifuge"
    if tok in {"invert"}:
        return "invert"
    if tok in {"transfer", "move", "place", "put", "take", "remove", "discard", "incubate", "start"}:
        return tok
    return tok or "manipulate"


def parse_wlp_action_graph(
    source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    txt_source: Optional[str | Path] = None,
    protocol_id: Optional[str] = None,
    participant_id: str = "wlp_corpus",
    spdx_license: str = "CC-BY-4.0",
    commercial_only: Optional[bool] = None,
    allow_non_commercial: bool = False,
) -> WLPActionGraph:
    """Parse a `Wet Lab Protocol Corpus` (`WLP`) brat Standoff `.ann`/`.txt` or JSON/JSONL action graph."""
    spec = enforce_action_log_license_gate(
        "wlp",
        spdx_license=spdx_license,
        commercial_only=commercial_only,
        allow_non_commercial=allow_non_commercial,
    )

    if isinstance(source, Path) or (
        isinstance(source, str)
        and "\n" not in source
        and "\t" not in source
        and not source.lstrip().startswith(("{", "["))
        and Path(source).exists()
    ):
        path = Path(source)
        prot_id = protocol_id or path.stem
        raw_content = path.read_text(encoding="utf-8")
        if path.suffix.lower() in {".json", ".jsonl"}:
            return parse_wlp_action_graph(
                raw_content,
                protocol_id=prot_id,
                participant_id=participant_id,
                spdx_license=spdx_license,
                commercial_only=commercial_only,
                allow_non_commercial=allow_non_commercial,
            )
        companion_txt = ""
        if txt_source is not None:
            companion_txt = (
                Path(txt_source).read_text(encoding="utf-8")
                if isinstance(txt_source, Path) or Path(str(txt_source)).exists()
                else str(txt_source)
            )
        else:
            cand_txt = path.with_suffix(".txt")
            if cand_txt.is_file():
                companion_txt = cand_txt.read_text(encoding="utf-8")
        return _parse_wlp_brat_standoff(
            raw_content,
            companion_txt=companion_txt,
            protocol_id=prot_id,
            participant_id=participant_id,
            spec=spec,
        )

    if isinstance(source, str):
        stripped = source.strip()
        if not stripped:
            raise ValueError("Empty WLP action-graph input.")
        if stripped.startswith(("{", "[")):
            lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
            if len(lines) > 1 and all(ln.startswith("{") for ln in lines):
                items = [json.loads(ln) for ln in lines]
                return _parse_wlp_json_payload(
                    {"protocol_id": protocol_id or "wlp_protocol_00", "actions": items},
                    protocol_id=protocol_id,
                    participant_id=participant_id,
                    spec=spec,
                    commercial_only=commercial_only,
                    allow_non_commercial=allow_non_commercial,
                )
            return _parse_wlp_json_payload(
                json.loads(stripped),
                protocol_id=protocol_id,
                participant_id=participant_id,
                spec=spec,
                commercial_only=commercial_only,
                allow_non_commercial=allow_non_commercial,
            )
        companion_str = ""
        if txt_source is not None:
            companion_str = (
                Path(txt_source).read_text(encoding="utf-8")
                if isinstance(txt_source, Path)
                else str(txt_source)
            )
        return _parse_wlp_brat_standoff(
            stripped,
            companion_txt=companion_str,
            protocol_id=protocol_id or "wlp_protocol_00",
            participant_id=participant_id,
            spec=spec,
        )

    if isinstance(source, Mapping):
        return _parse_wlp_json_payload(
            source,
            protocol_id=protocol_id,
            participant_id=participant_id,
            spec=spec,
            commercial_only=commercial_only,
            allow_non_commercial=allow_non_commercial,
        )

    return _parse_wlp_json_payload(
        {"protocol_id": protocol_id or "wlp_protocol_00", "actions": list(source)},
        protocol_id=protocol_id,
        participant_id=participant_id,
        spec=spec,
        commercial_only=commercial_only,
        allow_non_commercial=allow_non_commercial,
    )


def _parse_wlp_brat_standoff(
    ann_text: str,
    *,
    companion_txt: str,
    protocol_id: str,
    participant_id: str,
    spec: ActionLogSourceSpec,
) -> WLPActionGraph:
    entities_by_id: Dict[str, BratEntitySpan] = {}
    event_triggers: Dict[str, str] = {}
    event_args: Dict[str, List[Tuple[str, str]]] = {}
    relations: List[BratRelationEdge] = []

    for raw_line in ann_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("T"):
            parts = raw_line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            tid = parts[0].strip()
            meta = parts[1].strip()
            surface = parts[2].strip()
            meta_tokens = meta.split(None, 1)
            etype = meta_tokens[0]
            span_spec = meta_tokens[1] if len(meta_tokens) > 1 else "0 0"
            span_segments = [seg.strip().split() for seg in span_spec.split(";") if seg.strip()]
            start_c = int(span_segments[0][0]) if span_segments and len(span_segments[0]) >= 2 else 0
            end_c = int(span_segments[-1][1]) if span_segments and len(span_segments[-1]) >= 2 else start_c
            entities_by_id[tid] = BratEntitySpan(
                span_id=tid,
                entity_type=etype,
                start_char=start_c,
                end_char=end_c,
                text=surface,
            )
        elif line.startswith("E"):
            parts = line.split("\t", 1)
            if len(parts) < 2:
                continue
            eid = parts[0].strip()
            tokens = parts[1].strip().split()
            if not tokens or ":" not in tokens[0]:
                continue
            _, trig_tid = tokens[0].split(":", 1)
            event_triggers[eid] = trig_tid.strip()
            arg_list: List[Tuple[str, str]] = []
            for tok in tokens[1:]:
                if ":" in tok:
                    role_raw, arg_id = tok.split(":", 1)
                    role_clean = re.sub(r"\d+$", "", role_raw.strip())
                    arg_list.append((role_clean, arg_id.strip()))
            event_args[eid] = arg_list
        elif line.startswith("R"):
            parts = line.split("\t", 1)
            if len(parts) < 2:
                continue
            rid = parts[0].strip()
            tokens = parts[1].strip().split()
            if len(tokens) < 3:
                continue
            rel_type = tokens[0].strip()
            arg1 = tokens[1].split(":", 1)[-1].strip()
            arg2 = tokens[2].split(":", 1)[-1].strip()
            relations.append(
                BratRelationEdge(
                    edge_id=rid,
                    relation_type=rel_type,
                    source_id=arg1,
                    target_id=arg2,
                )
            )

    # Resolve Measure / Setting modifiers attached via R-lines
    measures_by_entity: Dict[str, str] = {}
    rel_roles_by_action: Dict[str, List[Tuple[str, str]]] = {}
    all_edges: List[BratRelationEdge] = list(relations)

    for rel in relations:
        rtype_low = rel.relation_type.lower()
        t_tgt = entities_by_id.get(rel.target_id)
        if rtype_low in {"measure", "amount", "size"} and t_tgt is not None:
            measures_by_entity[rel.source_id] = t_tgt.text
        rel_roles_by_action.setdefault(rel.source_id, []).append((rel.relation_type, rel.target_id))

    for idx_e, (eid, trig_tid) in enumerate(event_triggers.items()):
        for r_idx, (role_name, arg_id) in enumerate(event_args.get(eid, [])):
            resolved_tgt = event_triggers.get(arg_id, arg_id)
            all_edges.append(
                BratRelationEdge(
                    edge_id=f"{eid}_arg{r_idx + 1}_{idx_e}",
                    relation_type=role_name,
                    source_id=trig_tid,
                    target_id=resolved_tgt,
                )
            )

    # Collect action triggers ordered monotonically by character offset in the protocol text
    action_items: List[Tuple[int, str, BratEntitySpan, List[Tuple[str, str]]]] = []
    seen_trigger_tids: Set[str] = set()
    for eid, trig_tid in event_triggers.items():
        trig_span = entities_by_id.get(trig_tid)
        if trig_span is None:
            continue
        seen_trigger_tids.add(trig_tid)
        merged_roles = list(event_args.get(eid, [])) + rel_roles_by_action.get(trig_tid, [])
        action_items.append((trig_span.start_char, eid, trig_span, merged_roles))

    # Also support relation-only brat .ann files (WNUT-2020 RE format without E-lines)
    for tid, span in entities_by_id.items():
        if span.entity_type.lower() == "action" and tid not in seen_trigger_tids:
            action_items.append((span.start_char, tid, span, rel_roles_by_action.get(tid, [])))

    action_items.sort(key=lambda item: (item[0], item[1]))

    events: List[AtomicActionEvent] = []
    t_cursor = 0.0
    for step_idx, (_, ev_key, trig_span, roles) in enumerate(action_items):
        reagents: List[str] = []
        locations: List[str] = []
        devices: List[str] = []
        amounts: List[str] = []
        durations: List[str] = []

        for role_name, raw_arg_id in roles:
            arg_tid = event_triggers.get(raw_arg_id, raw_arg_id)
            arg_span = entities_by_id.get(arg_tid)
            if arg_span is None:
                continue
            et_low = arg_span.entity_type.lower()
            r_low = role_name.lower()
            if arg_tid in measures_by_entity:
                amounts.append(measures_by_entity[arg_tid])
            if et_low in {"amount", "concentration", "numerical"} or r_low in {"measure", "count"}:
                amounts.append(arg_span.text)
            elif et_low == "time":
                durations.append(arg_span.text)
            elif et_low in {"device", "seal"} or r_low == "using":
                devices.append(arg_span.text)
            elif et_low == "location" or r_low in {"site", "dest", "destination"}:
                locations.append(arg_span.text)
            elif et_low in {"reagent", "mention"} or r_low.startswith("acts-on") or r_low == "creates":
                reagents.append(arg_span.text)
            else:
                locations.append(arg_span.text)

        if trig_span.span_id in measures_by_entity:
            amounts.append(measures_by_entity[trig_span.span_id])

        sent_ctx = _extract_sentence_context(companion_txt, trig_span.start_char, trig_span.end_char)
        role_ctx = " ".join([trig_span.text, *devices, *locations, *reagents, sent_ctx])
        verb = _canonicalize_wlp_verb(trig_span.text, role_ctx)

        dur_s = _parse_duration_sec(durations[0] if durations else None, default_sec=2.0)
        # Clamp long incubation waits to bounded manipulation step window while preserving real duration in metadata
        exec_dur_s = min(dur_s, 8.0)
        t0 = round(t_cursor, 4)
        t1 = round(t0 + exec_dur_s, 4)
        t_cursor = t1 + 0.25

        vol_ul: Optional[float] = None
        for amt_txt in amounts:
            vol_ul = _parse_volume_ul(amt_txt)
            if vol_ul is not None:
                break

        manip_obj = (
            devices[0]
            if devices
            else (
                "micropipette"
                if verb in {"attach_tip", "eject_tip", "aspirate", "dispense", "pipette", "mix"}
                else (locations[0] if locations else (reagents[0] if reagents else "vessel"))
            )
        )
        aff_obj: Optional[str] = None
        if verb == "attach_tip":
            aff_obj = locations[0] if locations else "tip_rack"
        elif verb == "eject_tip":
            aff_obj = locations[0] if locations else "trash_can"
        elif locations:
            aff_obj = locations[0]
        elif reagents:
            aff_obj = reagents[0]

        reagent_name = reagents[0] if reagents else None
        task_label = sent_ctx[:96] if sent_ctx else f"{verb}_{aff_obj or manip_obj}"

        events.append(
            AtomicActionEvent(
                event_id=f"{protocol_id}:{ev_key}",
                source_dataset=spec.source_id,
                spdx_license=spec.spdx_license,
                participant_id=participant_id,
                protocol_id=protocol_id,
                recording_id=protocol_id,
                start_sec=t0,
                end_sec=t1,
                task_label=task_label,
                atomic_verb=verb,
                manipulated_object=manip_obj,
                affected_object=aff_obj,
                hand_side="right",
                view_id="standoff_text",
                volume_ul=vol_ul,
                reagent_name=reagent_name,
                metadata={"raw_trigger": trig_span.text, "annotated_duration_sec": dur_s},
            )
        )

    ordered_entities = tuple(sorted(entities_by_id.values(), key=lambda s: (s.start_char, s.span_id)))
    return WLPActionGraph(
        protocol_id=protocol_id,
        spdx_license=spec.spdx_license,
        text=companion_txt,
        entities=ordered_entities,
        edges=tuple(all_edges),
        events=tuple(events),
    )


def _extract_sentence_context(text: str, start_char: int, end_char: int) -> str:
    if not text or start_char < 0 or start_char >= len(text):
        return ""
    lo = text.rfind("\n", 0, start_char)
    lo = 0 if lo == -1 else lo + 1
    hi = text.find("\n", max(start_char, end_char))
    hi = len(text) if hi == -1 else hi
    return text[lo:hi].strip()


def _parse_wlp_json_payload(
    payload: Any,
    *,
    protocol_id: Optional[str],
    participant_id: str,
    spec: ActionLogSourceSpec,
    commercial_only: Optional[bool],
    allow_non_commercial: bool,
) -> WLPActionGraph:
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        payload = {"protocol_id": protocol_id or "wlp_protocol_00", "actions": list(payload)}
    if not isinstance(payload, Mapping):
        raise ValueError("Expected JSON mapping or list for WLP action graph.")

    if "spdx_license" in payload or "license" in payload:
        raw_lic = payload.get("spdx_license", payload.get("license"))
        spec = enforce_action_log_license_gate(
            "wlp",
            spdx_license="" if raw_lic is None else str(raw_lic),
            commercial_only=commercial_only,
            allow_non_commercial=allow_non_commercial,
        )

    prot_id = str(protocol_id or payload.get("protocol_id", "wlp_protocol_00")).strip()
    part_id = str(payload.get("participant_id", participant_id)).strip() or participant_id
    full_text = str(payload.get("text", ""))

    entities: List[BratEntitySpan] = []
    edges: List[BratRelationEdge] = []
    for idx_e, ent in enumerate(payload.get("entities", [])):
        entities.append(
            BratEntitySpan(
                span_id=str(ent.get("span_id", ent.get("id", f"T{idx_e + 1}"))),
                entity_type=str(ent.get("entity_type", ent.get("type", "Entity"))),
                start_char=int(ent.get("start_char", ent.get("start", 0))),
                end_char=int(ent.get("end_char", ent.get("end", 0))),
                text=str(ent.get("text", "")),
            )
        )
    for idx_r, ed in enumerate(payload.get("edges", payload.get("relations", []))):
        edges.append(
            BratRelationEdge(
                edge_id=str(ed.get("edge_id", ed.get("id", f"R{idx_r + 1}"))),
                relation_type=str(ed.get("relation_type", ed.get("role", ed.get("type", "Acts-on")))),
                source_id=str(ed.get("source_id", ed.get("source", ""))),
                target_id=str(ed.get("target_id", ed.get("target", ""))),
            )
        )

    raw_actions = payload.get("events", payload.get("actions", payload.get("nodes", [])))
    events: List[AtomicActionEvent] = []
    t_cursor = 0.0
    for idx_a, act in enumerate(raw_actions):
        if not isinstance(act, Mapping):
            continue
        if "node_type" in act and str(act["node_type"]).lower() not in {"action", "operation", "event"}:
            continue
        if "spdx_license" in act or "license" in act:
            act_lic = act.get("spdx_license", act.get("license"))
            enforce_action_log_license_gate(
                "wlp",
                spdx_license="" if act_lic is None else str(act_lic),
                commercial_only=commercial_only,
                allow_non_commercial=allow_non_commercial,
            )

        raw_v = str(act.get("atomic_verb", act.get("verb", act.get("action", "manipulate"))))
        manip = str(act.get("manipulated_object", act.get("device", "micropipette")))
        aff = _clean_optional_token(act.get("affected_object", act.get("target", act.get("container"))))
        reagent = _clean_optional_token(act.get("reagent_name", act.get("reagent")))
        verb = _canonicalize_wlp_verb(raw_v, f"{manip} {aff or ''} {reagent or ''}")

        if "start_sec" in act or "start_s" in act:
            t0 = float(act.get("start_sec", act.get("start_s", t_cursor)))
            t1 = float(act.get("end_sec", act.get("end_s", t0 + 2.0)))
            t_cursor = max(t_cursor, t1 + 0.2)
        else:
            dur = _parse_duration_sec(act.get("duration_sec", act.get("duration")), default_sec=2.0)
            t0 = round(t_cursor, 4)
            t1 = round(t0 + min(dur, 8.0), 4)
            t_cursor = t1 + 0.25

        events.append(
            AtomicActionEvent(
                event_id=str(act.get("event_id", act.get("id", f"{prot_id}:act{idx_a:03d}"))),
                source_dataset=spec.source_id,
                spdx_license=spec.spdx_license,
                participant_id=str(act.get("participant_id", part_id)),
                protocol_id=str(act.get("protocol_id", prot_id)),
                recording_id=str(act.get("recording_id", prot_id)),
                start_sec=t0,
                end_sec=t1,
                task_label=str(act.get("task_label", f"{verb}_{aff or manip}")),
                atomic_verb=verb,
                manipulated_object=manip,
                affected_object=aff,
                hand_side=_normalize_hand_side(act.get("hand_side", "right")),
                view_id=str(act.get("view_id", "action_graph")),
                volume_ul=_parse_volume_ul(act.get("volume_ul", act.get("amount"))),
                reagent_name=reagent,
                source_ref=_clean_optional_token(act.get("source_ref")),
                target_ref=_clean_optional_token(act.get("target_ref")),
            )
        )

    return WLPActionGraph(
        protocol_id=prot_id,
        spdx_license=spec.spdx_license,
        text=full_text,
        entities=tuple(entities),
        edges=tuple(edges),
        events=tuple(events),
    )


# ---------------------------------------------------------------------------
# 3. Physical Precondition & State Validator (`WetLabStateValidator`)
# ---------------------------------------------------------------------------


@dataclass
class ContainerState:
    """Mutable or snapshot physical state of a wet-lab container across human operations."""

    container_id: str
    is_open: bool = False
    volume_ul: float = 0.0
    max_volume_ul: float = 1500.0
    reagents: Set[str] = field(default_factory=set)
    on_rack: bool = True
    has_cap: bool = True

    @property
    def fill_fraction(self) -> float:
        if self.max_volume_ul <= 0.0:
            return 0.0
        return float(np.clip(self.volume_ul / self.max_volume_ul, 0.0, 0.98))

    def snapshot(self) -> "ContainerState":
        return ContainerState(
            container_id=self.container_id,
            is_open=bool(self.is_open),
            volume_ul=float(self.volume_ul),
            max_volume_ul=float(self.max_volume_ul),
            reagents=set(self.reagents),
            on_rack=bool(self.on_rack),
            has_cap=bool(self.has_cap),
        )


@dataclass
class HandPipetteState:
    """Physical state of a hand / micropipette across timestamped manipulations."""

    hand_side: str
    has_tip: bool = False
    tip_contaminated: bool = False
    held_volume_ul: float = 0.0
    held_object: Optional[str] = None
    tip_reagents: Set[str] = field(default_factory=set)
    tip_source_container: Optional[str] = None
    last_contact_container: Optional[str] = None
    dispensed_to_container: Optional[str] = None
    last_end_sec: float = -1.0

    def snapshot(self) -> "HandPipetteState":
        return HandPipetteState(
            hand_side=self.hand_side,
            has_tip=bool(self.has_tip),
            tip_contaminated=bool(self.tip_contaminated),
            held_volume_ul=float(self.held_volume_ul),
            held_object=self.held_object,
            tip_reagents=set(self.tip_reagents),
            tip_source_container=self.tip_source_container,
            last_contact_container=self.last_contact_container,
            dispensed_to_container=self.dispensed_to_container,
            last_end_sec=float(self.last_end_sec),
        )


@dataclass(frozen=True)
class PreconditionViolation:
    """Structured diagnostic emitted when a human/protocol step violates wet-lab physics."""

    event_index: int
    event_id: str
    recording_id: str
    code: str
    atomic_verb: str
    hand_side: str
    container_id: Optional[str]
    start_sec: float
    end_sec: float
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActionSequenceValidation:
    """Validation report and state trace produced by `WetLabStateValidator`."""

    recording_id: str
    valid: bool
    n_events: int
    violations: Tuple[PreconditionViolation, ...]
    container_states: Dict[str, ContainerState]
    hand_states: Dict[str, HandPipetteState]
    step_snapshots: Tuple[Dict[str, Any], ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recording_id": self.recording_id,
            "valid": self.valid,
            "n_events": self.n_events,
            "violations": [v.to_dict() for v in self.violations],
            "container_states": {
                k: {
                    "container_id": v.container_id,
                    "is_open": v.is_open,
                    "volume_ul": v.volume_ul,
                    "max_volume_ul": v.max_volume_ul,
                    "reagents": sorted(v.reagents),
                    "on_rack": v.on_rack,
                    "has_cap": v.has_cap,
                }
                for k, v in self.container_states.items()
            },
            "hand_states": {
                k: {
                    "hand_side": h.hand_side,
                    "has_tip": h.has_tip,
                    "tip_contaminated": h.tip_contaminated,
                    "held_volume_ul": h.held_volume_ul,
                    "held_object": h.held_object,
                    "tip_reagents": sorted(h.tip_reagents),
                    "last_end_sec": h.last_end_sec,
                }
                for k, h in self.hand_states.items()
            },
        }


_CAPPED_VESSEL_KEYWORDS: Tuple[str, ...] = (
    "tube",
    "eppendorf",
    "falcon",
    "conical",
    "bottle",
    "vial",
    "cryovial",
    "spin_column",
    "strip",
    "stock",
    "buffer",
    "enzyme",
    "primer",
    "mastermix",
    "sample",
    "reagent",
)

_NON_CONTAINER_OBJECTS: Set[str] = {
    "none",
    "micropipette",
    "pipette",
    "blue_pipette",
    "yellow_pipette",
    "red_pipette",
    "8_channel_pipette",
    "tip",
    "blue_tip",
    "yellow_tip",
    "red_tip",
    "8_channel_tip",
    "tip_rack",
    "blue_tip_rack",
    "yellow_tip_rack",
    "red_tip_rack",
    "8_channel_tip_rack",
    "trash",
    "trash_can",
    "waste",
    "vortex_mixer",
    "centrifuge",
    "pcr_machine",
    "magnetic_rack",
    "pen",
}


def _infer_default_container_spec(container_id: str) -> Tuple[bool, float, float]:
    """Return `(default_is_open, default_volume_ul, max_volume_ul)` for an unseen container name."""
    low = container_id.strip().lower()
    if "50ml" in low or "50_ml" in low:
        return (False, 15000.0, 50000.0)
    if "15ml" in low or "15_ml" in low or "falcon" in low or "conical" in low:
        return (False, 5000.0, 15000.0)
    if "bottle" in low:
        return (False, 50000.0, 100000.0)
    if "384" in low:
        return (True, 40.0, 112.0)
    if "pcr" in low and ("plate" in low or "96" in low):
        return (True, 25.0, 100.0)
    if "reservoir" in low:
        return (True, 10000.0, 15000.0)
    if "cell_culture_plate" in low:
        # FineBio cell culture plates carry explicit removable lids
        return (False, 150.0, 360.0)
    if "plate" in low or "well" in low:
        return (True, 100.0, 360.0)
    if "without_lid" in low or "uncapped" in low or "open_" in low:
        return (True, 500.0, 1500.0)
    if any(kw in low for kw in _CAPPED_VESSEL_KEYWORDS):
        return (False, 500.0, 1500.0)
    return (False, 500.0, 1500.0)


def _is_non_container_token(name: Optional[str]) -> bool:
    if name is None:
        return True
    low = name.strip().lower()
    if not low or low in _NON_CONTAINER_OBJECTS:
        return True
    if low.startswith("tips:") or "tip_rack" in low or "tiprack" in low:
        return True
    if low.endswith("_rack") and "tube" in low:
        return True
    return False


def _is_removable_lid_object(name: str) -> bool:
    low = name.strip().lower()
    return low.endswith("_lid") and not low.endswith("without_lid")


class WetLabStateValidator:
    """Physical precondition and container/tip state machine validator across wet-lab operations."""

    OPEN_VERBS: Set[str] = {"open", "uncap", "unseal", "open_cap", "open_lid", "remove_cap", "remove_lid"}
    CLOSE_VERBS: Set[str] = {"close", "cap", "seal", "close_cap", "close_lid", "replace_cap", "replace_lid"}
    ATTACH_TIP_VERBS: Set[str] = {"attach_tip", "pick_up_tip", "insert_tip", "mount_tip", "take_tip"}
    EJECT_TIP_VERBS: Set[str] = {"eject_tip", "discard_tip", "drop_tip", "remove_tip", "eject"}
    ASPIRATE_VERBS: Set[str] = {"aspirate", "withdraw", "draw", "suck", "take_up"}
    DISPENSE_VERBS: Set[str] = {"dispense", "add", "aliquot", "deliver", "expel"}
    PIPETTE_VERBS: Set[str] = {"pipette", "pipet"}
    MIX_VERBS: Set[str] = {"mix", "resuspend", "triturate", "pipette_up_and_down"}
    AGITATION_VERBS: Set[str] = {"vortex", "shake", "centrifuge", "spin", "spin_down", "invert", "agitate"}

    def __init__(
        self,
        *,
        initial_containers: Optional[Mapping[str, ContainerState | Mapping[str, Any]]] = None,
        default_transfer_ul: float = 50.0,
    ) -> None:
        self._initial_containers: Dict[str, ContainerState] = {}
        if initial_containers is not None:
            for cid, spec in initial_containers.items():
                if isinstance(spec, ContainerState):
                    self._initial_containers[cid] = spec.snapshot()
                else:
                    is_open_def, vol_def, max_def = _infer_default_container_spec(cid)
                    self._initial_containers[cid] = ContainerState(
                        container_id=cid,
                        is_open=bool(spec.get("is_open", is_open_def)),
                        volume_ul=float(spec.get("volume_ul", vol_def)),
                        max_volume_ul=float(spec.get("max_volume_ul", max_def)),
                        reagents=set(spec.get("reagents", {cid})),
                        on_rack=bool(spec.get("on_rack", True)),
                        has_cap=bool(spec.get("has_cap", True)),
                    )
        self.default_transfer_ul = float(default_transfer_ul)

    def _get_or_create_container(
        self,
        containers: Dict[str, ContainerState],
        container_id: str,
        explicit_reagent: Optional[str] = None,
    ) -> ContainerState:
        key = container_id.strip()
        if key not in containers:
            is_open_def, vol_def, max_def = _infer_default_container_spec(key)
            # Empty destination wells/tubes when explicitly named "dest*" or "empty*" or "plate*"
            low = key.lower()
            if any(tag in low for tag in ("empty", "dest", "target", "pcr", "plate")):
                init_reagents: Set[str] = {explicit_reagent} if explicit_reagent else set()
                init_vol = vol_def if explicit_reagent else 0.0
            else:
                init_reagents = {explicit_reagent or key}
                init_vol = vol_def
            containers[key] = ContainerState(
                container_id=key,
                is_open=is_open_def,
                volume_ul=init_vol,
                max_volume_ul=max_def,
                reagents=init_reagents,
                on_rack=True,
                has_cap=not is_open_def or "plate" in low,
            )
        elif explicit_reagent and not containers[key].reagents:
            containers[key].reagents.add(explicit_reagent)
        return containers[key]

    @staticmethod
    def _resolve_target_container_id(ev: AtomicActionEvent) -> Optional[str]:
        if ev.target_ref and not _is_non_container_token(ev.target_ref):
            return ev.target_ref
        if ev.affected_object and not _is_non_container_token(ev.affected_object):
            return ev.affected_object
        if ev.manipulated_object and not _is_non_container_token(ev.manipulated_object):
            # Handle lid removal/placement where lid is manipulated_object and vessel is affected_object
            if not _is_removable_lid_object(ev.manipulated_object):
                return ev.manipulated_object
        if ev.reagent_name:
            return f"tube_{ev.reagent_name.strip().lower().replace(' ', '_')}"
        return None

    def validate(self, events: Sequence[AtomicActionEvent]) -> ActionSequenceValidation:
        """Validate all physical preconditions and track container/hand state transitions."""
        containers: Dict[str, ContainerState] = {
            cid: c.snapshot() for cid, c in self._initial_containers.items()
        }
        hands: Dict[str, HandPipetteState] = {
            "left": HandPipetteState(hand_side="left"),
            "right": HandPipetteState(hand_side="right"),
            "robot": HandPipetteState(hand_side="robot"),
        }
        violations: List[PreconditionViolation] = []
        snapshots: List[Dict[str, Any]] = []
        rec_id = events[0].recording_id if events else "empty_recording"

        for idx, ev in enumerate(events):
            verb = ev.atomic_verb.strip().lower()
            manip_low = ev.manipulated_object.strip().lower()
            aff_low = (ev.affected_object or "").strip().lower()
            hand_key = ev.hand_side if ev.hand_side in hands else "right"
            active_hands = (
                [hands["left"], hands["right"]]
                if ev.hand_side == "bimanual"
                else [hands.setdefault(ev.hand_side, HandPipetteState(hand_side=ev.hand_side))]
            )
            primary_hand = active_hands[0]

            # 1. Monotonic non-overlapping per-hand timestamp check
            if (
                not (math.isfinite(ev.start_sec) and math.isfinite(ev.end_sec))
                or ev.start_sec < -1e-9
                or ev.end_sec < ev.start_sec - 1e-9
            ):
                violations.append(
                    PreconditionViolation(
                        event_index=idx,
                        event_id=ev.event_id,
                        recording_id=ev.recording_id,
                        code="INVALID_TIMESTAMP_RANGE",
                        atomic_verb=verb,
                        hand_side=ev.hand_side,
                        container_id=self._resolve_target_container_id(ev),
                        start_sec=ev.start_sec,
                        end_sec=ev.end_sec,
                        message=(
                            f"Invalid timestamp interval [{ev.start_sec}, {ev.end_sec}] "
                            "(requires finite 0 <= start_sec <= end_sec)."
                        ),
                    )
                )
            else:
                for h_state in active_hands:
                    if h_state.last_end_sec >= 0.0 and ev.start_sec < h_state.last_end_sec - 1e-6:
                        violations.append(
                            PreconditionViolation(
                                event_index=idx,
                                event_id=ev.event_id,
                                recording_id=ev.recording_id,
                                code="OVERLAPPING_HAND_TIMESTAMPS",
                                atomic_verb=verb,
                                hand_side=h_state.hand_side,
                                container_id=self._resolve_target_container_id(ev),
                                start_sec=ev.start_sec,
                                end_sec=ev.end_sec,
                                message=(
                                    f"Non-monotonic or overlapping {h_state.hand_side}-hand interval "
                                    f"[{ev.start_sec:.3f}, {ev.end_sec:.3f}] starts before previous end "
                                    f"{h_state.last_end_sec:.3f}s."
                                ),
                            )
                        )
                    h_state.last_end_sec = max(h_state.last_end_sec, float(ev.end_sec))

            # Classify FineBio & WLP composite operations cleanly
            is_lid_open = verb in {"take", "pick_up", "remove"} and _is_removable_lid_object(manip_low) and bool(aff_low)
            is_lid_close = verb in {"put", "place"} and _is_removable_lid_object(manip_low) and bool(aff_low)
            is_tip_attach = (
                verb in self.ATTACH_TIP_VERBS
                or (verb in {"insert", "attach", "mount"} and ("tip" in aff_low or (ev.target_ref or "").lower().startswith("tips:")))
            )
            is_tip_eject = (
                verb in self.EJECT_TIP_VERBS
                or (verb in {"detach", "discard"} and "tip" in aff_low)
            )
            is_tip_replace = verb == "replace_tip"

            cid = self._resolve_target_container_id(ev)
            step_vol = float(ev.volume_ul) if ev.volume_ul is not None else self.default_transfer_ul

            if is_tip_replace:
                primary_hand.has_tip = True
                primary_hand.tip_contaminated = False
                primary_hand.held_volume_ul = 0.0
                primary_hand.tip_reagents.clear()
                primary_hand.tip_source_container = None
                primary_hand.last_contact_container = None
                primary_hand.dispensed_to_container = None

            elif is_tip_attach:
                if primary_hand.has_tip:
                    violations.append(
                        PreconditionViolation(
                            event_index=idx,
                            event_id=ev.event_id,
                            recording_id=ev.recording_id,
                            code="DOUBLE_TIP_ATTACHMENT",
                            atomic_verb=verb,
                            hand_side=primary_hand.hand_side,
                            container_id=cid,
                            start_sec=ev.start_sec,
                            end_sec=ev.end_sec,
                            message="Cannot attach a new pipette tip while a tip is already mounted.",
                        )
                    )
                primary_hand.has_tip = True
                primary_hand.tip_contaminated = False
                primary_hand.held_volume_ul = 0.0
                primary_hand.tip_reagents.clear()
                primary_hand.tip_source_container = None
                primary_hand.last_contact_container = None
                primary_hand.dispensed_to_container = None

            elif is_tip_eject:
                primary_hand.has_tip = False
                primary_hand.tip_contaminated = False
                primary_hand.held_volume_ul = 0.0
                primary_hand.tip_reagents.clear()
                primary_hand.tip_source_container = None
                primary_hand.last_contact_container = None
                primary_hand.dispensed_to_container = None

            elif verb in self.OPEN_VERBS or is_lid_open:
                target_cid = ev.affected_object if is_lid_open and ev.affected_object else cid
                if target_cid and not _is_non_container_token(target_cid):
                    c_state = self._get_or_create_container(containers, target_cid, ev.reagent_name)
                    c_state.is_open = True

            elif verb in self.CLOSE_VERBS or is_lid_close:
                target_cid = ev.affected_object if is_lid_close and ev.affected_object else cid
                if target_cid and not _is_non_container_token(target_cid):
                    c_state = self._get_or_create_container(containers, target_cid, ev.reagent_name)
                    c_state.is_open = False

            elif (
                verb in self.ASPIRATE_VERBS
                or verb in self.DISPENSE_VERBS
                or verb in self.PIPETTE_VERBS
                or verb in self.MIX_VERBS
                or (verb == "insert" and "pipette" in manip_low and cid is not None)
            ):
                # 2. Must attach tip before liquid contact
                if not primary_hand.has_tip:
                    violations.append(
                        PreconditionViolation(
                            event_index=idx,
                            event_id=ev.event_id,
                            recording_id=ev.recording_id,
                            code="MISSING_PIPETTE_TIP",
                            atomic_verb=verb,
                            hand_side=primary_hand.hand_side,
                            container_id=cid,
                            start_sec=ev.start_sec,
                            end_sec=ev.end_sec,
                            message=(
                                f"Liquid-contact operation {verb!r} requires an attached pipette tip "
                                "('attach_tip' / 'pick_up_tip' / 'insert_tip') first."
                            ),
                        )
                    )

                c_state_opt: Optional[ContainerState] = None
                if cid is not None:
                    c_state_opt = self._get_or_create_container(containers, cid, ev.reagent_name)
                    # 3. Must open container cap before aspirate / dispense / pipette / mix
                    if not c_state_opt.is_open:
                        violations.append(
                            PreconditionViolation(
                                event_index=idx,
                                event_id=ev.event_id,
                                recording_id=ev.recording_id,
                                code="CONTAINER_CLOSED_DURING_PIPETTING",
                                atomic_verb=verb,
                                hand_side=primary_hand.hand_side,
                                container_id=c_state_opt.container_id,
                                start_sec=ev.start_sec,
                                end_sec=ev.end_sec,
                                message=(
                                    f"Cannot {verb!r} on closed/capped container {c_state_opt.container_id!r}; "
                                    "open or uncap the container first."
                                ),
                            )
                        )

                    # 4. Cross-contamination gate on contaminated tips
                    if primary_hand.has_tip and primary_hand.tip_contaminated:
                        same_vessel_mix = (
                            verb in self.MIX_VERBS
                            and primary_hand.last_contact_container == c_state_opt.container_id
                        )
                        same_finebio_bore = (
                            verb == "insert"
                            and primary_hand.last_contact_container == c_state_opt.container_id
                        )
                        clean_single_delivery = (
                            verb in self.DISPENSE_VERBS
                            and primary_hand.held_volume_ul > 1e-9
                            and primary_hand.dispensed_to_container in {None, c_state_opt.container_id}
                            and (
                                not c_state_opt.reagents
                                or c_state_opt.reagents.issubset(primary_hand.tip_reagents)
                                or primary_hand.dispensed_to_container is None
                            )
                        )
                        if not (same_vessel_mix or same_finebio_bore or clean_single_delivery):
                            violations.append(
                                PreconditionViolation(
                                    event_index=idx,
                                    event_id=ev.event_id,
                                    recording_id=ev.recording_id,
                                    code="TIP_CROSS_CONTAMINATION",
                                    atomic_verb=verb,
                                    hand_side=primary_hand.hand_side,
                                    container_id=c_state_opt.container_id,
                                    start_sec=ev.start_sec,
                                    end_sec=ev.end_sec,
                                    message=(
                                        f"Contaminated tip (contacted {sorted(primary_hand.tip_reagents)}) "
                                        f"reused on container {c_state_opt.container_id!r} ({sorted(c_state_opt.reagents)}) "
                                        "without ejecting/replacing tip."
                                    ),
                                )
                            )

                    # Update volume and tip contamination state
                    eff_reagents = set(c_state_opt.reagents)
                    if ev.reagent_name:
                        eff_reagents.add(ev.reagent_name)
                    if not eff_reagents and verb in self.ASPIRATE_VERBS:
                        eff_reagents.add(c_state_opt.container_id)

                    if verb in self.ASPIRATE_VERBS:
                        drawn = min(step_vol, max(step_vol, c_state_opt.volume_ul))
                        c_state_opt.volume_ul = max(0.0, c_state_opt.volume_ul - drawn)
                        primary_hand.held_volume_ul += step_vol
                        primary_hand.tip_source_container = c_state_opt.container_id
                    elif verb in self.DISPENSE_VERBS:
                        delivered = primary_hand.held_volume_ul if primary_hand.held_volume_ul > 0.0 else step_vol
                        c_state_opt.volume_ul = min(c_state_opt.max_volume_ul, c_state_opt.volume_ul + delivered)
                        c_state_opt.reagents.update(primary_hand.tip_reagents or eff_reagents)
                        primary_hand.held_volume_ul = max(0.0, primary_hand.held_volume_ul - delivered)
                        primary_hand.dispensed_to_container = c_state_opt.container_id

                    if primary_hand.has_tip:
                        primary_hand.tip_contaminated = True
                        primary_hand.tip_reagents.update(c_state_opt.reagents or eff_reagents)
                        primary_hand.last_contact_container = c_state_opt.container_id

            elif verb in self.AGITATION_VERBS:
                # 5. Must close container before vortex / shake / centrifuge / invert!
                if cid is not None:
                    c_state = self._get_or_create_container(containers, cid, ev.reagent_name)
                    if c_state.is_open:
                        violations.append(
                            PreconditionViolation(
                                event_index=idx,
                                event_id=ev.event_id,
                                recording_id=ev.recording_id,
                                code="OPEN_CONTAINER_AGITATION",
                                atomic_verb=verb,
                                hand_side=primary_hand.hand_side,
                                container_id=c_state.container_id,
                                start_sec=ev.start_sec,
                                end_sec=ev.end_sec,
                                message=(
                                    f"Cannot {verb!r} uncapped/open container {c_state.container_id!r}; "
                                    "close or cap the vessel first to prevent aerosolization and spills."
                                ),
                            )
                        )

            elif verb in {"take", "pick_up", "lift", "grasp"}:
                if cid is not None:
                    c_state = self._get_or_create_container(containers, cid, ev.reagent_name)
                    c_state.on_rack = False
                    primary_hand.held_object = c_state.container_id

            elif verb in {"put", "place", "return", "release_object"}:
                target_cid = cid or primary_hand.held_object
                if target_cid is not None and not _is_non_container_token(target_cid):
                    c_state = self._get_or_create_container(containers, target_cid, ev.reagent_name)
                    c_state.on_rack = True
                primary_hand.held_object = None

            elif verb in {"move", "transport", "carry", "transfer"}:
                if cid is not None:
                    self._get_or_create_container(containers, cid, ev.reagent_name)

            snap_c = containers.get(cid) if cid is not None else None
            snapshots.append(
                {
                    "event_index": idx,
                    "event_id": ev.event_id,
                    "container_id": cid,
                    "is_open": snap_c.is_open if snap_c is not None else False,
                    "fill_fraction": snap_c.fill_fraction if snap_c is not None else 0.0,
                    "volume_ul": snap_c.volume_ul if snap_c is not None else 0.0,
                    "max_volume_ul": snap_c.max_volume_ul if snap_c is not None else 1500.0,
                    "has_tip": primary_hand.has_tip,
                    "held_volume_ul": primary_hand.held_volume_ul,
                    "hand_key": hand_key,
                }
            )

        return ActionSequenceValidation(
            recording_id=rec_id,
            valid=(len(violations) == 0),
            n_events=len(events),
            violations=tuple(violations),
            container_states={k: v.snapshot() for k, v in containers.items()},
            hand_states={k: h.snapshot() for k, h in hands.items()},
            step_snapshots=tuple(snapshots),
        )


# ---------------------------------------------------------------------------
# 4. SE(3) Slosh-Safe Trajectory Compiler (`compile_actions_to_se3_segments`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VesselSloshBounds:
    """Physical lateral acceleration, tilt, and input-shaping bounds for a container transport."""

    is_open: bool
    fill_fraction: float
    vessel_radius_m: float
    vessel_depth_m: float
    omega_11_rad_s: float
    damping_ratio: float
    max_lateral_accel_m_s2: float
    max_tool_tilt_rad: float
    shaper_kind: ShaperKind


@dataclass(frozen=True)
class CompiledSE3Segment:
    """Single slosh-safe `SE(3)` cobot motion segment lowered from a validated atomic manipulation."""

    segment_index: int
    event_id: str
    atomic_verb: str
    container_id: Optional[str]
    robot_name: str
    dof: int
    is_open_liquid_transport: bool
    fill_fraction: float
    slosh_bounds: VesselSloshBounds
    start_pose: PoseSE3
    goal_pose: PoseSE3
    transit_z_m: float
    attached_tip_length_m: float
    timestamps_s: np.ndarray
    q_rad: np.ndarray
    qd_rad_s: np.ndarray
    qdd_rad_s2: np.ndarray
    ee_positions_m: np.ndarray
    duration_s: float
    measured_peak_lateral_accel_m_s2: float
    measured_max_tilt_rad: float
    joint_limits_ok: bool
    slosh_eval: Optional[NonlinearSloshEval]


@dataclass(frozen=True)
class CompiledActionTrajectory:
    """Complete compilation result from `compile_actions_to_se3_segments`."""

    recording_id: str
    valid: bool
    validation: ActionSequenceValidation
    robot_name: str
    segments: Tuple[CompiledSE3Segment, ...]
    total_robot_duration_s: float

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "recording_id": self.recording_id,
            "valid": self.valid,
            "robot_name": self.robot_name,
            "n_segments": len(self.segments),
            "total_robot_duration_s": round(self.total_robot_duration_s, 4),
            "violations": [v.to_dict() for v in self.validation.violations],
            "segments": [
                {
                    "segment_index": s.segment_index,
                    "event_id": s.event_id,
                    "atomic_verb": s.atomic_verb,
                    "container_id": s.container_id,
                    "is_open_liquid_transport": s.is_open_liquid_transport,
                    "fill_fraction": round(s.fill_fraction, 4),
                    "max_lateral_accel_bound_m_s2": round(s.slosh_bounds.max_lateral_accel_m_s2, 4),
                    "measured_peak_lateral_accel_m_s2": round(s.measured_peak_lateral_accel_m_s2, 4),
                    "max_tool_tilt_bound_deg": round(math.degrees(s.slosh_bounds.max_tool_tilt_rad), 4),
                    "shaper_kind": s.slosh_bounds.shaper_kind,
                    "duration_s": round(s.duration_s, 4),
                    "joint_limits_ok": s.joint_limits_ok,
                    "spilled": s.slosh_eval.spilled if s.slosh_eval is not None else False,
                }
                for s in self.segments
            ],
        }


def compute_vessel_slosh_bounds(
    *,
    is_open: bool,
    fill_fraction: float,
    vessel_radius_m: float = 0.0052,
    vessel_depth_m: float = 0.0380,
    liquid: LiquidPhysicalSpec = LIQUID_CATALOG["water"],
    headspace_safety_fraction: float = 0.60,
    closed_max_lateral_accel_m_s2: float = 4.50,
    open_cap_lateral_accel_m_s2: float = 1.65,
) -> VesselSloshBounds:
    """Compute physical Bessel-mode lateral acceleration and tilt bounds for vessel motion.

    - Capped (`is_open=False`) or dry (`fill_fraction <= 1e-4`) vessels allow full nominal lateral
      acceleration (`closed_max_lateral_accel_m_s2 = 4.50 m/s^2`), relaxed tilt (`12.0 deg`), and
      `shaper_kind='none'`.
    - Open liquid-filled vessels (`is_open=True, fill_fraction > 1e-4`) enforce strictly tighter
      Bessel-pendulum lateral acceleration and tool-tilt bounds scaling down with free headspace
      `(1 - fill_fraction)` plus `EI` positive-impulse command shaping!
    """
    phi = float(np.clip(fill_fraction, 0.0, 0.98))
    R = max(1e-4, float(vessel_radius_m))
    H = max(1e-3, float(vessel_depth_m))

    if not is_open or phi <= 1e-4:
        h_nom = max(0.25 * H, 1e-3)
        w11 = compute_bessel_slosh_omega(R, h_nom)
        zeta, _, _ = compute_viscous_slosh_damping(
            liquid.kinematic_viscosity_m2_s,
            R,
            h_nom,
            omega_11=w11,
            surface_film_factor=liquid.surface_film_factor,
        )
        return VesselSloshBounds(
            is_open=bool(is_open),
            fill_fraction=phi,
            vessel_radius_m=R,
            vessel_depth_m=H,
            omega_11_rad_s=w11,
            damping_ratio=zeta,
            max_lateral_accel_m_s2=float(closed_max_lateral_accel_m_s2),
            max_tool_tilt_rad=math.radians(12.0),
            shaper_kind="none",
        )

    h_fill = max(1e-4, phi * H)
    h_free = max(1e-4, (1.0 - phi) * H)
    w11 = compute_bessel_slosh_omega(
        R,
        h_fill,
        surface_tension_n_m=liquid.surface_tension_n_m,
        density_kg_m3=liquid.density_kg_m3,
    )
    zeta, _, _ = compute_viscous_slosh_damping(
        liquid.kinematic_viscosity_m2_s,
        R,
        h_fill,
        omega_11=w11,
        surface_film_factor=liquid.surface_film_factor,
    )
    # Lightly damped transient overshoot factor 1 + exp(-pi * zeta / sqrt(1 - zeta^2))
    overshoot = 1.0 + math.exp(-math.pi * zeta / math.sqrt(max(1e-6, 1.0 - zeta * zeta)))
    # Effective free-headspace ratio keeps deep narrow tubes conservative near high fill fractions
    eff_headspace_ratio = min(h_free / R, 2.2 * (1.0 - phi))
    raw_a_max = (float(headspace_safety_fraction) * GRAVITY_M_S2 * eff_headspace_ratio) / overshoot
    a_max = float(
        np.clip(
            raw_a_max,
            0.18,
            min(float(open_cap_lateral_accel_m_s2), 0.75 * float(closed_max_lateral_accel_m_s2)),
        )
    )

    static_tilt_bound = 0.45 * math.atan2(float(headspace_safety_fraction) * h_free, R)
    max_tilt = float(np.clip(static_tilt_bound, math.radians(0.25), math.radians(1.5)))

    return VesselSloshBounds(
        is_open=True,
        fill_fraction=phi,
        vessel_radius_m=R,
        vessel_depth_m=H,
        omega_11_rad_s=w11,
        damping_ratio=zeta,
        max_lateral_accel_m_s2=a_max,
        max_tool_tilt_rad=max_tilt,
        shaper_kind="EI",
    )


def _infer_vessel_geometry_m(container_id: Optional[str], deck: Optional[DeckLayout] = None) -> Tuple[float, float]:
    """Return `(vessel_radius_m, vessel_depth_m)` for slosh dynamics evaluation."""
    if container_id is None:
        return (0.00345, 0.01067)
    if deck is not None and ":" in container_id:
        alias = container_id.split(":", 1)[0].strip()
        geom: Optional[PlateGeometry] = deck.labware_by_alias.get(alias)
        if geom is not None:
            depth = max(0.005, float(geom.z_rim_m - geom.z_bottom_m))
            return (max(0.0015, float(geom.well_radius_m)), depth)
    low = container_id.lower()
    if "384" in low:
        return (0.00180, 0.01150)
    if "plate" in low or "well" in low or "pcr" in low:
        return (0.00345, 0.01067)
    if "50ml" in low or "50_ml" in low:
        return (0.01350, 0.11400)
    if "15ml" in low or "15_ml" in low or "falcon" in low:
        return (0.00750, 0.11800)
    return (0.00520, 0.03800)


_BENCH_STATION_XY: Tuple[Tuple[float, float], ...] = (
    (0.28, -0.10),
    (0.32, -0.04),
    (0.35, 0.03),
    (0.30, 0.10),
    (0.38, -0.08),
    (0.39, 0.06),
    (0.26, 0.04),
    (0.34, -0.12),
)


def _assign_benchtop_xy_z(
    label: Optional[str],
    station_map: Dict[str, Tuple[float, float, float]],
    deck: Optional[DeckLayout],
) -> Tuple[float, float, float]:
    """Deterministically map a container/station name to reachable 3D benchtop coordinates (m)."""
    if not label:
        return (0.28, 0.00, 0.12)
    key = label.strip()
    if key in station_map:
        return station_map[key]

    if deck is not None and ":" in key:
        try:
            geom, _, xy = deck.resolve_well(key)
            # Clamp inside comfortable cobot workspace envelope
            x_c = float(np.clip(xy[0], 0.24, 0.44))
            y_c = float(np.clip(xy[1], -0.16, 0.16))
            z_c = max(0.06, float(geom.z_rim_m) + 0.015)
            station_map[key] = (x_c, y_c, z_c)
            return station_map[key]
        except (KeyError, ValueError):
            pass

    low = key.lower()
    if "tip" in low:
        coords = (0.25, -0.12, 0.11)
    elif "trash" in low or "waste" in low:
        coords = (0.24, 0.13, 0.14)
    elif "vortex" in low or "shake" in low:
        coords = (0.40, -0.11, 0.11)
    elif "centrifuge" in low or "spin" in low:
        coords = (0.41, 0.11, 0.13)
    else:
        slot_idx = len(station_map) % len(_BENCH_STATION_XY)
        bx, by = _BENCH_STATION_XY[slot_idx]
        coords = (bx, by, 0.10)
    station_map[key] = coords
    return coords


def compile_actions_to_se3_segments(
    events: Sequence[AtomicActionEvent],
    *,
    validator: Optional[WetLabStateValidator] = None,
    arm: Optional[SerialChainSE3] = None,
    robot: Literal["ur5e", "panda"] = "ur5e",
    deck: Optional[DeckLayout] = None,
    liquid: LiquidPhysicalSpec = LIQUID_CATALOG["water"],
    headspace_safety_fraction: float = 0.60,
    dt_s: float = 0.01,
    raise_on_invalid: bool = False,
) -> CompiledActionTrajectory:
    """Validate and lower atomic wet-lab manipulation events into slosh-safe `SE(3)` segments.

    Integrates `WetLabStateValidator` with `kinematics_se3.py` (`UR5eArm` / `PandaArm` DLS IK &
    exact spatial Lie-bracket end-effector accelerations) and `slosh_dynamics.py` (`EI` Bessel
    input shaping & 2D nonlinear spherical-pendulum slosh simulation).
    """
    eff_validator = WetLabStateValidator() if validator is None else validator
    validation = eff_validator.validate(events)

    if arm is not None:
        eff_arm = arm
    elif robot == "panda":
        eff_arm = PandaArm(base_offset_xyz=(-0.14, 0.0, 0.0))
    else:
        eff_arm = DEFAULT_UR5E

    if not validation.valid:
        if raise_on_invalid:
            codes = ", ".join(v.code for v in validation.violations)
            raise ValueError(
                f"Refusing to compile invalid wet-lab action sequence {validation.recording_id!r}: {codes}"
            )
        return CompiledActionTrajectory(
            recording_id=validation.recording_id,
            valid=False,
            validation=validation,
            robot_name=eff_arm.name,
            segments=(),
            total_robot_duration_s=0.0,
        )

    station_map: Dict[str, Tuple[float, float, float]] = {}
    current_xyz = (0.26, 0.00, 0.20)
    prev_q: np.ndarray = eff_arm.home_q.copy()
    segments: List[CompiledSE3Segment] = []

    for idx, (ev, snap) in enumerate(zip(events, validation.step_snapshots)):
        cid: Optional[str] = snap["container_id"]
        verb = ev.atomic_verb.strip().lower()
        target_label = cid or ev.affected_object or ev.manipulated_object
        goal_xyz = _assign_benchtop_xy_z(target_label, station_map, deck)
        if float(np.linalg.norm(np.asarray(goal_xyz[:2]) - np.asarray(current_xyz[:2]))) < 0.015:
            # Ensure non-degenerate spatial motion for in-place operations (e.g. open/close/vortex)
            goal_xyz = (goal_xyz[0] + 0.045, goal_xyz[1] + 0.030, goal_xyz[2])

        has_tip = bool(snap["has_tip"])
        tip_len_m = 0.05183 if has_tip else 0.0
        transit_z_m = max(0.22, current_xyz[2] + 0.06, goal_xyz[2] + 0.06 + tip_len_m)
        if isinstance(eff_arm, (UR5eArm, PandaArm)):
            transit_z_m = min(transit_z_m, 0.34)

        # Determine whether this segment transports or manipulates an open liquid-filled vessel
        is_open_vessel = bool(snap["is_open"])
        fill_frac = float(snap["fill_fraction"])
        if has_tip and float(snap["held_volume_ul"]) > 0.0 and not is_open_vessel:
            # Carrying liquid inside an open-orifice pipette tip also enforces open-liquid slosh/drip bounds
            is_open_vessel = True
            fill_frac = max(fill_frac, min(0.85, float(snap["held_volume_ul"]) / 200.0))

        v_rad, v_depth = _infer_vessel_geometry_m(cid, deck)
        bounds = compute_vessel_slosh_bounds(
            is_open=is_open_vessel,
            fill_fraction=fill_frac,
            vessel_radius_m=v_rad,
            vessel_depth_m=v_depth,
            liquid=liquid,
            headspace_safety_fraction=headspace_safety_fraction,
        )

        start_pose = PoseSE3(xyz=current_xyz, rpy=(0.0, 0.0, 0.0))
        mid_a_pose = PoseSE3(xyz=(current_xyz[0], current_xyz[1], transit_z_m), rpy=(0.0, 0.0, 0.0))
        mid_b_pose = PoseSE3(xyz=(goal_xyz[0], goal_xyz[1], transit_z_m), rpy=(0.0, 0.0, 0.0))
        goal_pose = PoseSE3(xyz=goal_xyz, rpy=(0.0, 0.0, 0.0))

        pose_chain = [start_pose, mid_a_pose, mid_b_pose, goal_pose]
        q_wps: List[np.ndarray] = []
        q_seed = prev_q
        for p_wp in pose_chain:
            ik_res = eff_arm.dls_ik(p_wp, q_seed=q_seed, attached_tip_length_m=tip_len_m)
            q_sol = ik_res.q.copy()
            q_wps.append(q_sol)
            q_seed = q_sol

        # Initial candidate duration from human annotation or minimum kinematic cycle
        cand_dur_s = max(0.45, min(float(ev.duration_sec) if ev.duration_sec > 0.1 else 0.85, 2.50))
        shaper = design_input_shaper(
            bounds.shaper_kind,
            bounds.omega_11_rad_s,
            bounds.damping_ratio,
        )
        # Iterative 3D Lie-bracket kinematics check & time-scaling to strictly satisfy lateral accel bound
        scaled_dur = cand_dur_s
        for _ in range(4):
            t_seg, q_seg, qd_seg, qdd_seg = build_minimum_jerk_se3_trajectory(
                q_wps,
                scaled_dur,
                dt_s=dt_s,
            )
            if shaper.kind != "none":
                t_seg, q_seg, qd_seg, qdd_seg = shape_joint_trajectory(t_seg, q_seg, qd_seg, qdd_seg, shaper)

            ee_pos, ee_rots, _, _, lin_acc, _ = eff_arm.trajectory_ee_kinematics(
                t_seg,
                q_seg,
                qd_seg,
                qdd_seg,
                attached_tip_length_m=tip_len_m,
            )
            peak_lat_acc = float(np.max(np.linalg.norm(lin_acc[:, :2], axis=-1)))
            peak_qdd_ratio = float(np.max(np.abs(qdd_seg) / eff_arm.qdd_max[None, :]))
            peak_qd_ratio = float(np.max(np.abs(qd_seg) / eff_arm.qd_max[None, :]))

            time_scale = max(
                1.0,
                math.sqrt(peak_lat_acc / max(0.94 * bounds.max_lateral_accel_m_s2, 1e-4)),
                math.sqrt(peak_qdd_ratio / 0.94),
                peak_qd_ratio / 0.94,
            )
            if time_scale <= 1.0 + 1e-4 and peak_lat_acc <= bounds.max_lateral_accel_m_s2:
                break
            scaled_dur = scaled_dur * max(time_scale, 1.08)

        # Evaluate nonlinear Bessel spherical-pendulum slosh if carrying open liquid
        slosh_eval: Optional[NonlinearSloshEval] = None
        if bounds.is_open and bounds.fill_fraction > 1e-4:
            well_offsets = (
                ((0.0, 0.0, 0.0), (0.0495, 0.0315, 0.0), (-0.0495, -0.0315, 0.0))
                if cid and "plate" in cid.lower()
                else ((0.0, 0.0, 0.0),)
            )
            eff_dt = float(t_seg[1] - t_seg[0]) if t_seg.size >= 2 else dt_s
            for _ in range(5):
                well_acc_3d = eff_arm.multi_well_accelerations_3d(
                    t_seg,
                    q_seg,
                    qd_seg,
                    qdd_seg,
                    well_offsets_xyz=well_offsets,
                    attached_tip_length_m=tip_len_m,
                )
                slosh_eval = simulate_nonlinear_bessel_slosh(
                    well_acc_3d,
                    eff_dt,
                    well_radius_m=bounds.vessel_radius_m,
                    well_depth_m=bounds.vessel_depth_m,
                    fill_height_m=max(1e-4, bounds.fill_fraction * bounds.vessel_depth_m),
                    liquid=liquid,
                    include_capillary_dispersion=True,
                )
                if not slosh_eval.spilled and slosh_eval.eta_over_headspace <= headspace_safety_fraction:
                    break
                # Stretch timeline by 1.35x if nonlinear corner-well coupling exceeded safety fraction
                t_seg = t_seg * 1.35
                qd_seg = qd_seg / 1.35
                qdd_seg = qdd_seg / (1.35 * 1.35)
                eff_dt = float(t_seg[1] - t_seg[0])
                ee_pos, ee_rots, _, _, lin_acc, _ = eff_arm.trajectory_ee_kinematics(
                    t_seg,
                    q_seg,
                    qd_seg,
                    qdd_seg,
                    attached_tip_length_m=tip_len_m,
                )
                peak_lat_acc = float(np.max(np.linalg.norm(lin_acc[:, :2], axis=-1)))

        # Measure maximum tool z-axis tilt across dense trajectory
        cos_tilts = np.clip(ee_rots[:, 2, 2], -1.0, 1.0)
        max_tilt_rad = float(np.max(np.arccos(cos_tilts)))
        limits_ok = bool(np.all(eff_arm.batch_within_joint_limits(q_seg, tol=1e-5)))

        segments.append(
            CompiledSE3Segment(
                segment_index=idx,
                event_id=ev.event_id,
                atomic_verb=verb,
                container_id=cid,
                robot_name=eff_arm.name,
                dof=eff_arm.dof,
                is_open_liquid_transport=bool(bounds.is_open and bounds.fill_fraction > 1e-4),
                fill_fraction=bounds.fill_fraction,
                slosh_bounds=bounds,
                start_pose=start_pose,
                goal_pose=goal_pose,
                transit_z_m=transit_z_m,
                attached_tip_length_m=tip_len_m,
                timestamps_s=t_seg,
                q_rad=q_seg,
                qd_rad_s=qd_seg,
                qdd_rad_s2=qdd_seg,
                ee_positions_m=ee_pos,
                duration_s=float(t_seg[-1] - t_seg[0]) if t_seg.size >= 2 else 0.0,
                measured_peak_lateral_accel_m_s2=peak_lat_acc,
                measured_max_tilt_rad=max_tilt_rad,
                joint_limits_ok=limits_ok,
                slosh_eval=slosh_eval,
            )
        )
        current_xyz = goal_xyz
        prev_q = q_seg[-1].copy()

    total_dur = float(sum(s.duration_s for s in segments))
    return CompiledActionTrajectory(
        recording_id=validation.recording_id,
        valid=True,
        validation=validation,
        robot_name=eff_arm.name,
        segments=tuple(segments),
        total_robot_duration_s=total_dur,
    )


# ---------------------------------------------------------------------------
# 5. Temporal Window Slicing & Leak-Free Participant/Protocol Group Split
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionWindow:
    """Fixed-horizon temporal slice of atomic manipulation events preserving lineage IDs."""

    window_id: str
    participant_id: str
    protocol_id: str
    recording_id: str
    window_start_sec: float
    window_end_sec: float
    events: Tuple[AtomicActionEvent, ...]


@dataclass(frozen=True)
class GroupSplitResult:
    """Leak-free train/val/test partition grouped by `participant_id` / `protocol_id`."""

    group_by: str
    train: Tuple[Any, ...]
    val: Tuple[Any, ...]
    test: Tuple[Any, ...]
    train_groups: Tuple[str, ...]
    val_groups: Tuple[str, ...]
    test_groups: Tuple[str, ...]


def slice_action_windows(
    events: Sequence[AtomicActionEvent],
    *,
    window_sec: float = 10.0,
    stride_sec: float = 5.0,
) -> List[ActionWindow]:
    """Slice recording events into temporal windows carrying `participant_id` and `protocol_id`."""
    if window_sec <= 0.0 or stride_sec <= 0.0:
        raise ValueError("window_sec and stride_sec must be > 0")
    by_rec: Dict[str, List[AtomicActionEvent]] = {}
    for ev in events:
        by_rec.setdefault(ev.recording_id, []).append(ev)

    windows: List[ActionWindow] = []
    for rec_id in sorted(by_rec):
        rec_evs = sorted(by_rec[rec_id], key=lambda e: (e.start_sec, e.end_sec))
        p_id = rec_evs[0].participant_id
        prot_id = rec_evs[0].protocol_id
        t_min = float(rec_evs[0].start_sec)
        t_max = float(max(e.end_sec for e in rec_evs))
        span = max(0.0, t_max - t_min)
        n_win = 1 if span <= window_sec else int(math.ceil((span - window_sec) / stride_sec)) + 1
        for w_idx in range(n_win):
            w0 = t_min + w_idx * stride_sec
            w1 = w0 + window_sec
            matched = tuple(e for e in rec_evs if e.end_sec > w0 and e.start_sec < w1)
            if matched:
                windows.append(
                    ActionWindow(
                        window_id=f"{rec_id}:win{w_idx:03d}",
                        participant_id=p_id,
                        protocol_id=prot_id,
                        recording_id=rec_id,
                        window_start_sec=round(w0, 4),
                        window_end_sec=round(w1, 4),
                        events=matched,
                    )
                )
    return windows


def split_action_logs_by_group(
    items: Sequence[Any],
    *,
    group_by: Literal["auto", "participant_id", "protocol_id", "connected"] = "auto",
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> GroupSplitResult:
    """Partition `AtomicActionEvent` or `ActionWindow` items into leak-free train/val/test splits.

    Guarantees:
    - Zero overlap of the grouping key (`participant_id`, `protocol_id`, or connected component
      over `(participant_id, protocol_id, recording_id)`) across `train`, `val`, and `test`.
    - Zero `recording_id` leakage across splits under all modes.
    """
    if not items:
        raise ValueError("Cannot split an empty sequence of action-log items.")
    r_train, r_val, r_test = (float(ratios[0]), float(ratios[1]), float(ratios[2]))
    if r_train <= 0.0 or r_val < 0.0 or r_test < 0.0 or abs((r_train + r_val + r_test) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must be non-negative and sum to 1.0, got {ratios!r}")

    def _item_ids(obj: Any) -> Tuple[str, str, str]:
        if isinstance(obj, Mapping):
            return (
                str(obj["participant_id"]),
                str(obj["protocol_id"]),
                str(obj.get("recording_id", obj["protocol_id"])),
            )
        return (str(obj.participant_id), str(obj.protocol_id), str(obj.recording_id))

    triples = [_item_ids(x) for x in items]
    unique_participants = sorted({p for p, _, _ in triples})
    unique_protocols = sorted({pr for _, pr, _ in triples})

    resolved_mode = group_by
    if resolved_mode == "auto":
        # Prefer connected (participant + protocol disjoint) if >= 3 components exist;
        # else participant_id when >= 3 participants exist; else protocol_id.
        comp_test = _connected_group_labels(triples)
        if len(set(comp_test)) >= 3:
            resolved_mode = "connected"
        elif len(unique_participants) >= 3:
            resolved_mode = "participant_id"
        else:
            resolved_mode = "protocol_id"

    if resolved_mode == "connected":
        labels = _connected_group_labels(triples)
    elif resolved_mode == "participant_id":
        labels = [p for p, _, _ in triples]
    elif resolved_mode == "protocol_id":
        labels = [pr for _, pr, _ in triples]
    else:
        raise ValueError(f"Unsupported group_by={group_by!r}")

    # Enforce recording_id integrity: a single recording_id must never span multiple group keys
    rec_to_group: Dict[str, str] = {}
    for (_, _, rec_id), g_lbl in zip(triples, labels):
        prev_g = rec_to_group.setdefault(rec_id, g_lbl)
        if prev_g != g_lbl:
            raise ValueError(
                f"Recording {rec_id!r} has conflicting {resolved_mode} labels ({prev_g!r} vs {g_lbl!r})."
            )

    unique_groups = sorted(set(labels))
    needed_splits = 1 + int(r_val > 0.0) + int(r_test > 0.0)
    if len(unique_groups) < needed_splits:
        raise ValueError(
            f"Need at least {needed_splits} distinct {resolved_mode} groups for leak-free split, "
            f"got {len(unique_groups)}: {unique_groups}"
        )

    # Deterministic seeded shuffle of unique group IDs
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(len(unique_groups)))
    shuffled_groups = [unique_groups[i] for i in perm]
    n_g = len(shuffled_groups)

    n_test = max(1, int(round(n_g * r_test))) if r_test > 0.0 else 0
    n_val = max(1, int(round(n_g * r_val))) if r_val > 0.0 else 0
    while n_g - n_val - n_test < 1:
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            break
    n_train = n_g - n_val - n_test

    train_set = set(shuffled_groups[:n_train])
    val_set = set(shuffled_groups[n_train : n_train + n_val])
    test_set = set(shuffled_groups[n_train + n_val :])

    train_items = tuple(it for it, g in zip(items, labels) if g in train_set)
    val_items = tuple(it for it, g in zip(items, labels) if g in val_set)
    test_items = tuple(it for it, g in zip(items, labels) if g in test_set)

    return GroupSplitResult(
        group_by=resolved_mode,
        train=train_items,
        val=val_items,
        test=test_items,
        train_groups=tuple(sorted(train_set)),
        val_groups=tuple(sorted(val_set)),
        test_groups=tuple(sorted(test_set)),
    )


def _connected_group_labels(triples: Sequence[Tuple[str, str, str]]) -> List[str]:
    parent: Dict[str, str] = {}

    def _find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for p_id, prot_id, rec_id in triples:
        kp = f"P:{p_id}"
        kpr = f"PR:{prot_id}"
        kr = f"R:{rec_id}"
        _union(kp, kpr)
        _union(kp, kr)

    return [_find(f"P:{p_id}") for p_id, _, _ in triples]


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint (`python -m lab_hands.action_log_pipeline`)
# ---------------------------------------------------------------------------

_DEMO_WLP_BRAT_ANN = """T1\tAction 0 5\tUncap
T2\tLocation 10 25\treagent_tube_a
E1\tAction:T1 Acts-on:T2
T3\tAction 27 37\tAttach_tip
T4\tLocation 43 51\ttip_rack
E2\tAction:T3 Site:T4
T5\tAction 53 61\tAspirate
T6\tAmount 62 68\t100 ul
T7\tReagent 74 88\treagent_tube_a
E3\tAction:T5 Acts-on:T7
R1\tMeasure Arg1:T7 Arg2:T6
T8\tAction 90 98\tDispense
T9\tLocation 104 114\tplate96:B2
E4\tAction:T8 Site:T9
T10\tAction 116 125\tEject_tip
T11\tLocation 131 140\ttrash_can
E5\tAction:T10 Site:T11
T12\tAction 142 147\tClose
T13\tLocation 152 166\treagent_tube_a
E6\tAction:T12 Acts-on:T13
T14\tAction 168 174\tVortex
T15\tLocation 179 193\treagent_tube_a
T16\tTime 198 203\t3 sec
E7\tAction:T14 Acts-on:T15 Setting:T16
"""


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wet-lab atomic manipulation action-log license gate, validator, and SE(3) slosh compiler."
    )
    parser.add_argument(
        "--list-sources",
        action="store_true",
        help="List registered action-log datasets as JSON.",
    )
    parser.add_argument(
        "--demo-wlp",
        action="store_true",
        help="Run end-to-end validation and UR5e SE(3) compilation on an inline permissive WLP action graph.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to FineBio (.tsv/.txt/.json/.jsonl) or WLP (.ann/.json/.jsonl) action log.",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "wlp", "finebio"],
        default="auto",
        help="Source dataset identifier for license gating.",
    )
    parser.add_argument(
        "--spdx-license",
        type=str,
        default=None,
        help="Optional explicit SPDX license override.",
    )
    parser.add_argument(
        "--commercial-only",
        action="store_true",
        help="Enforce strict commercial-use compliance (blocks non-commercial datasets).",
    )
    parser.add_argument(
        "--allow-non-commercial",
        action="store_true",
        help="Explicitly opt into non-commercial academic datasets (e.g. FineBio) when --commercial-only is not set.",
    )
    parser.add_argument(
        "--compile-se3",
        action="store_true",
        help="Compile validated atomic actions into slosh-safe SE(3) robot segments.",
    )
    parser.add_argument(
        "--arm",
        choices=["ur5e", "panda"],
        default="ur5e",
        help="Robot kinematic chain for SE(3) compilation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON report.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    eff_comm_only: Optional[bool] = True if args.commercial_only else (False if args.allow_non_commercial else None)

    if args.list_sources:
        only_comm = True if not args.allow_non_commercial or args.commercial_only else False
        specs = list_action_log_sources(commercial_only=only_comm)
        print(json.dumps([asdict(s) for s in specs], indent=2))
        return 0

    try:
        if args.demo_wlp:
            graph = parse_wlp_action_graph(
                _DEMO_WLP_BRAT_ANN,
                protocol_id="wlp_demo_protocol",
                spdx_license=args.spdx_license or "CC-BY-4.0",
                commercial_only=eff_comm_only,
                allow_non_commercial=args.allow_non_commercial,
            )
            compiled = compile_actions_to_se3_segments(graph.events, robot=args.arm)
            payload = compiled.to_summary_dict()
            text_out = json.dumps(payload, indent=2)
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(text_out, encoding="utf-8")
            print(text_out)
            return 0 if compiled.valid else 2

        if args.input is not None:
            src_kind = args.source
            if src_kind == "auto":
                src_kind = "wlp" if args.input.suffix.lower() == ".ann" else "finebio"

            if src_kind == "wlp":
                graph = parse_wlp_action_graph(
                    args.input,
                    spdx_license=args.spdx_license or "CC-BY-4.0",
                    commercial_only=eff_comm_only,
                    allow_non_commercial=args.allow_non_commercial,
                )
                events: Sequence[AtomicActionEvent] = graph.events
            else:
                events = parse_finebio_action_log(
                    args.input,
                    spdx_license=args.spdx_license,
                    commercial_only=eff_comm_only,
                    allow_non_commercial=args.allow_non_commercial,
                )

            if args.compile_se3:
                compiled = compile_actions_to_se3_segments(events, robot=args.arm)
                payload = compiled.to_summary_dict()
                ok = compiled.valid
            else:
                val = WetLabStateValidator().validate(events)
                payload = val.to_dict()
                ok = val.valid

            text_out = json.dumps(payload, indent=2)
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(text_out, encoding="utf-8")
            print(text_out)
            return 0 if ok else 2

    except ActionLogLicenseError as exc:
        print(json.dumps({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}), file=sys.stderr)
        return 3

    parser.print_help()
    return 0


__all__ = [
    "ACTION_LOG_SOURCE_REGISTRY",
    "ActionLogLicenseError",
    "ActionLogSourceSpec",
    "ActionSequenceValidation",
    "ActionWindow",
    "AtomicActionEvent",
    "BratEntitySpan",
    "BratRelationEdge",
    "CompiledActionTrajectory",
    "CompiledSE3Segment",
    "ContainerState",
    "GroupSplitResult",
    "HandPipetteState",
    "NonCommercialDatasetBlockedError",
    "PERMISSIVE_SPDX_LICENSES",
    "PreconditionViolation",
    "UnassertedLicenseError",
    "VesselSloshBounds",
    "WLPActionGraph",
    "WetLabStateValidator",
    "compile_actions_to_se3_segments",
    "compute_vessel_slosh_bounds",
    "enforce_action_log_license_gate",
    "list_action_log_sources",
    "main",
    "parse_finebio_action_log",
    "parse_wlp_action_graph",
    "slice_action_windows",
    "split_action_logs_by_group",
]


if __name__ == "__main__":
    raise SystemExit(main())
