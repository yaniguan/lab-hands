"""CLI utility to fetch permissive WLP protocol action graphs into gitignored `data/action_logs/`
with SHA-256 integrity manifests, while enforcing fail-closed `NonCommercialDatasetBlockedError`
against `FineBio` (`LicenseRef-FineBio-NC`) unless `--allow-non-commercial` is explicitly set.

All downloaded artifacts stay strictly inside gitignored `data/action_logs/` — NEVER commit
any `FineBio` files or raw downloaded datasets to git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from lab_hands.action_log_pipeline import (  # noqa: E402
    ActionLogLicenseError,
    NonCommercialDatasetBlockedError,
    enforce_action_log_license_gate,
    list_action_log_sources,
    parse_wlp_action_graph,
)

DEFAULT_ACTION_LOGS_DIR = REPO_DIR / "data" / "action_logs"
_USER_AGENT = "lab-hands-action-logs/2026.12"

WLP_RAW_BASE_URL = "https://raw.githubusercontent.com/chaitanya2334/WLP-Dataset/master"
DEFAULT_WLP_PROTOCOL_IDS: Tuple[str, ...] = ("protocol_0", "protocol_1", "protocol_10")
FINEBIO_SAMPLE_URL = (
    "https://raw.githubusercontent.com/aistairc/FineBio/main/step_segmentation/data/groundTruth/P01_01_01.txt"
)


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of `data`."""
    return hashlib.sha256(data).hexdigest()


def _default_http_get(url: str, timeout_s: float = 15.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        status = int(resp.status)
        if not (200 <= status < 300):
            raise RuntimeError(f"HTTP {status} when fetching {url}")
        return resp.read(2_097_152)


def fetch_action_logs(
    source: str = "wlp",
    *,
    out_dir: Path = DEFAULT_ACTION_LOGS_DIR,
    spdx_license: Optional[str] = None,
    commercial_only: Optional[bool] = None,
    allow_non_commercial: bool = False,
    protocol_ids: Sequence[str] = DEFAULT_WLP_PROTOCOL_IDS,
    max_protocols: int = 2,
    wlp_split: str = "dev",
    timeout_s: float = 15.0,
    http_get: Optional[Callable[[str, float], bytes]] = None,
) -> Path:
    """Fetch action-log artifacts into `out_dir/<source_id>/` and write a SHA-256 `manifest.json`.

    Raises `NonCommercialDatasetBlockedError` before touching disk or network if `source='finebio'`
    is requested without `allow_non_commercial=True` (or when `commercial_only=True`).
    """
    spec = enforce_action_log_license_gate(
        source,
        spdx_license=spdx_license,
        commercial_only=commercial_only,
        allow_non_commercial=allow_non_commercial,
    )
    if max_protocols < 1 or max_protocols > 50:
        raise ValueError(f"max_protocols must be in 1..50, got {max_protocols}")

    getter = _default_http_get if http_get is None else http_get
    target_dir = Path(out_dir) / spec.source_id
    target_dir.mkdir(parents=True, exist_ok=True)

    artifacts: List[Dict[str, Any]] = []

    if spec.source_id == "wlp":
        selected = list(protocol_ids)[: int(max_protocols)]
        for prot_id in selected:
            ann_url = f"{WLP_RAW_BASE_URL}/{wlp_split}/{prot_id}.ann"
            txt_url = f"{WLP_RAW_BASE_URL}/{wlp_split}/{prot_id}.txt"
            ann_bytes = getter(ann_url, timeout_s)
            txt_bytes = getter(txt_url, timeout_s)

            ann_path = target_dir / f"{prot_id}.ann"
            txt_path = target_dir / f"{prot_id}.txt"
            ann_path.write_bytes(ann_bytes)
            txt_path.write_bytes(txt_bytes)

            artifacts.append(
                {
                    "filename": ann_path.name,
                    "url": ann_url,
                    "bytes": len(ann_bytes),
                    "sha256": sha256_bytes(ann_bytes),
                }
            )
            artifacts.append(
                {
                    "filename": txt_path.name,
                    "url": txt_url,
                    "bytes": len(txt_bytes),
                    "sha256": sha256_bytes(txt_bytes),
                }
            )

            # Parse brat Standoff pair into normalized WLP action-graph JSON
            graph = parse_wlp_action_graph(
                ann_path,
                txt_source=txt_path,
                protocol_id=prot_id,
                spdx_license=spec.spdx_license,
                commercial_only=commercial_only,
                allow_non_commercial=allow_non_commercial,
            )
            graph_bytes = (json.dumps(graph.to_dict(), indent=2, sort_keys=True) + "\n").encode("utf-8")
            graph_path = target_dir / f"{prot_id}_action_graph.json"
            graph_path.write_bytes(graph_bytes)
            artifacts.append(
                {
                    "filename": graph_path.name,
                    "url": f"derived://{prot_id}.ann",
                    "bytes": len(graph_bytes),
                    "sha256": sha256_bytes(graph_bytes),
                    "n_events": len(graph.events),
                }
            )
    elif spec.source_id == "finebio":
        gt_bytes = getter(FINEBIO_SAMPLE_URL, timeout_s)
        gt_path = target_dir / "P01_01_01.txt"
        gt_path.write_bytes(gt_bytes)
        artifacts.append(
            {
                "filename": gt_path.name,
                "url": FINEBIO_SAMPLE_URL,
                "bytes": len(gt_bytes),
                "sha256": sha256_bytes(gt_bytes),
            }
        )

    manifest: Dict[str, Any] = {
        **asdict(spec),
        "do_not_commit_to_git": not spec.redistribution_ok,
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def verify_action_log_manifest(manifest_path: Path) -> Tuple[bool, List[str]]:
    """Verify SHA-256 digests and byte lengths of all artifacts recorded in `manifest.json`."""
    m_path = Path(manifest_path)
    if not m_path.is_file():
        return False, [f"Manifest file not found: {m_path}"]
    payload = json.loads(m_path.read_text(encoding="utf-8"))
    base_dir = m_path.parent
    errors: List[str] = []
    for art in payload.get("artifacts", []):
        fname = str(art["filename"])
        fpath = base_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing artifact: {fname}")
            continue
        raw = fpath.read_bytes()
        if len(raw) != int(art["bytes"]):
            errors.append(f"Size mismatch for {fname}: expected {art['bytes']}, got {len(raw)}")
        digest = sha256_bytes(raw)
        if digest != str(art["sha256"]):
            errors.append(f"SHA-256 mismatch for {fname}: expected {art['sha256']}, got {digest}")
    return (len(errors) == 0), errors


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch permissive WLP protocol action graphs with SHA-256 manifests and enforce FineBio NC gates."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List registered action-log sources as JSON.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Dataset source ID to download ('wlp' or 'finebio').",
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
        help="Enforce strict commercial-use policy (blocks non-commercial sources).",
    )
    parser.add_argument(
        "--allow-non-commercial",
        action="store_true",
        help="Explicitly allow non-commercial research datasets (required for '--source finebio').",
    )
    parser.add_argument(
        "--max-protocols",
        type=int,
        default=2,
        help="Maximum number of WLP protocols to download (1..50).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_ACTION_LOGS_DIR,
        help="Gitignored target directory (default: data/action_logs).",
    )
    parser.add_argument(
        "--verify-manifest",
        type=Path,
        default=None,
        help="Verify SHA-256 checksums of an existing manifest.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list:
        only_comm = True if not args.allow_non_commercial or args.commercial_only else False
        specs = list_action_log_sources(commercial_only=only_comm)
        print(json.dumps([asdict(s) for s in specs], indent=2))
        return 0

    if args.verify_manifest is not None:
        ok, errs = verify_action_log_manifest(args.verify_manifest)
        print(json.dumps({"ok": ok, "errors": errs}, indent=2))
        return 0 if ok else 2

    if args.source is not None:
        eff_comm_only: Optional[bool] = (
            True if args.commercial_only else (False if args.allow_non_commercial else None)
        )
        try:
            manifest_path = fetch_action_logs(
                args.source,
                out_dir=args.out_dir,
                spdx_license=args.spdx_license,
                commercial_only=eff_comm_only,
                allow_non_commercial=args.allow_non_commercial,
                max_protocols=args.max_protocols,
            )
        except NonCommercialDatasetBlockedError as exc:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error_type": "NonCommercialDatasetBlockedError",
                        "error": str(exc),
                    }
                ),
                file=sys.stderr,
            )
            return 3
        except ActionLogLicenseError as exc:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                ),
                file=sys.stderr,
            )
            return 3

        print(json.dumps({"ok": True, "manifest_path": str(manifest_path)}, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
