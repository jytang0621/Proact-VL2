"""Load and validate causal partner-text timing artifacts."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from proactvl.eval.peer_timing import (
    CAUSAL_DELAY_SECONDS,
    CONTRACT,
)
# Re-exported for train_grpo.sh, the reward, and the video provider.
from proactvl.eval.peer_timing import PROMPT_VISIBLE as TRACK_PROMPT_VISIBLE
from proactvl.eval.peer_timing import SOURCE as TRACK_SOURCE

MANIFEST_NAME = "partner_text_timing_manifest.json"
SOURCE_NAME = "partner_text_source_per_episode.json"

__all__ = [
    "MANIFEST_NAME",
    "SOURCE_NAME",
    "TRACK_PROMPT_VISIBLE",
    "TRACK_SOURCE",
    "PartnerTimingError",
    "load_partner_track",
    "sibling_manifest",
    "sibling_source",
]


class PartnerTimingError(ValueError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sibling_manifest(index_path: str | Path) -> Path:
    return Path(index_path).with_name(MANIFEST_NAME)


def sibling_source(index_path: str | Path) -> Path:
    return Path(index_path).with_name(SOURCE_NAME)


def _validate_manifest(manifest: dict) -> None:
    if manifest.get("contract") != CONTRACT:
        raise PartnerTimingError(
            f"unsupported partner timing contract: {manifest.get('contract')!r}"
        )
    if manifest.get("causal_delay_seconds") != CAUSAL_DELAY_SECONDS:
        raise PartnerTimingError(
            "partner timing manifest must declare causal_delay_seconds=1"
        )


@lru_cache(maxsize=8)
def load_partner_track(
    index_path: str,
    expected_track: str,
    manifest_path: str = "",
) -> dict[str, dict[str, str]]:
    """Load one track and verify its declared role and hash against the manifest."""
    path = Path(index_path)
    if not path.is_file():
        raise PartnerTimingError(
            f"missing {expected_track} partner track {path}; rebuild partner artifacts"
        )
    manifest_file = Path(manifest_path) if manifest_path else sibling_manifest(path)
    if not manifest_file.is_file():
        raise PartnerTimingError(
            f"missing timing manifest {manifest_file}; rebuild partner artifacts"
        )

    with manifest_file.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    _validate_manifest(manifest)
    track = (manifest.get("tracks") or {}).get(expected_track)
    if not isinstance(track, dict):
        raise PartnerTimingError(
            f"timing manifest has no {expected_track!r} track"
        )
    declared_path = manifest_file.parent / str(track.get("path") or "")
    if declared_path.resolve() != path.resolve():
        raise PartnerTimingError(
            f"{expected_track} track path mismatch: manifest={declared_path} requested={path}"
        )
    expected_hash = str(track.get("sha256") or "")
    actual_hash = _sha256(path)
    if not expected_hash or actual_hash != expected_hash:
        raise PartnerTimingError(
            f"{expected_track} track sha256 mismatch for {path}"
        )
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise PartnerTimingError(f"partner track is not an object: {path}")
    return payload
