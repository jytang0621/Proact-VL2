"""Source contract shared by the SFT, RL, and evaluation builders.

Each source has a canonical name, an interaction class, a split role
(in-domain or OOD), and one annotation file ``.../<Dir>/ann/<source>_standard_format.jsonl``
relative to ``--source-root``/``--standard-root`` (layout in data_pipeline/README.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Iterable, Mapping


SOLO_COMMENTARY = "solo_commentary"
MULTI_COMMENTARY = "multi_commentary"
GUIDANCE = "guidance"
SLIDECAST = "slidecast"
SOURCE_CLASSES = (SOLO_COMMENTARY, MULTI_COMMENTARY, GUIDANCE, SLIDECAST)

DEFAULT_QUERIES = MappingProxyType({
    "commentary": "Provide live play-by-play commentary on this game.",
    "guidance": "Provide step-by-step guidance.",
    "slidecast": (
        "Co-present this slidecast with your co-host: take turns walking the "
        "audience through your own slides in the first person (\"here we'll show "
        "you…\"), presenting each slide accurately."
    ),
})
"""User query for each task when the annotation carries none (RL, eval, and eval shards)."""

IN_DOMAIN = "in_domain"
OOD = "ood"
SOURCE_ROLES = (IN_DOMAIN, OOD)


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """One source's name, interaction class, split role, and annotation path."""

    source: str
    source_class: str
    role: str
    standard_path: PurePosixPath

    @property
    def task(self) -> str:
        """``guidance``, ``slidecast``, or ``commentary`` (solo and multi)."""

        if self.source_class == GUIDANCE:
            return "guidance"
        if self.source_class == SLIDECAST:
            return "slidecast"
        return "commentary"

    @property
    def source_dir(self) -> str:
        """Name of the directory that contains ``ann/``."""

        return self.standard_path.parent.parent.name


def _spec(source: str, source_class: str, role: str, path: str) -> SourceSpec:
    return SourceSpec(source, source_class, role, PurePosixPath(path))


IN_DOMAIN_SOURCE_SPECS = (
    _spec(
        "mlb",
        SOLO_COMMENTARY,
        IN_DOMAIN,
        "commentary/MLB/ann/mlb_standard_format.jsonl",
    ),
    _spec(
        "soccer",
        SOLO_COMMENTARY,
        IN_DOMAIN,
        "commentary/Soccer/ann/soccer_standard_format.jsonl",
    ),
    _spec(
        "street_fighter",
        SOLO_COMMENTARY,
        IN_DOMAIN,
        "commentary/Street_Fighter/ann/street_fighter_standard_format.jsonl",
    ),
    _spec(
        "csgo",
        MULTI_COMMENTARY,
        IN_DOMAIN,
        "commentary/CSGO/ann/csgo_standard_format.jsonl",
    ),
    _spec(
        "delta_force",
        MULTI_COMMENTARY,
        IN_DOMAIN,
        "commentary/Delta_Force/ann/delta_force_standard_format.jsonl",
    ),
    _spec(
        "kpl",
        MULTI_COMMENTARY,
        IN_DOMAIN,
        "commentary/KPL/ann/kpl_standard_format.jsonl",
    ),
    _spec(
        "lol",
        MULTI_COMMENTARY,
        IN_DOMAIN,
        "commentary/LOL/ann/lol_standard_format.jsonl",
    ),
    _spec(
        "pgc",
        MULTI_COMMENTARY,
        IN_DOMAIN,
        "commentary/PGC/ann/pgc_standard_format.jsonl",
    ),
    _spec(
        "vct",
        MULTI_COMMENTARY,
        IN_DOMAIN,
        "commentary/VCT/ann/vct_standard_format.jsonl",
    ),
    _spec(
        "ego4d",
        GUIDANCE,
        IN_DOMAIN,
        "guidance/Ego4D/ann/ego4d_standard_format.jsonl",
    ),
    _spec(
        "epic_kitchens",
        GUIDANCE,
        IN_DOMAIN,
        "guidance/EpicKitchens/ann/epic_kitchens_standard_format.jsonl",
    ),
    _spec(
        "holoassist",
        GUIDANCE,
        IN_DOMAIN,
        "guidance/HoloAssist/ann/holoassist_standard_format.jsonl",
    ),
    _spec(
        "minecraft",
        GUIDANCE,
        IN_DOMAIN,
        "guidance/Minecraft/ann/minecraft_standard_format.jsonl",
    ),
    _spec(
        "synth_slidecast",
        SLIDECAST,
        IN_DOMAIN,
        "synth_slidecast/ann/synth_slidecast_standard_format.jsonl",
    ),
)

OOD_SOURCE_SPECS = (
    _spec(
        "tft",
        SOLO_COMMENTARY,
        OOD,
        "commentary/TFT/ann/tft_standard_format.jsonl",
    ),
    _spec(
        "coa",
        MULTI_COMMENTARY,
        OOD,
        "commentary/COA/ann/coa_standard_format.jsonl",
    ),
    _spec(
        "egoexolearn",
        GUIDANCE,
        OOD,
        "guidance/EgoExoLearn/ann/egoexolearn_standard_format.jsonl",
    ),
)

ALL_SOURCE_SPECS = IN_DOMAIN_SOURCE_SPECS + OOD_SOURCE_SPECS
IN_DOMAIN_SOURCES = tuple(spec.source for spec in IN_DOMAIN_SOURCE_SPECS)
OOD_SOURCES = tuple(spec.source for spec in OOD_SOURCE_SPECS)
ALL_SOURCES = IN_DOMAIN_SOURCES + OOD_SOURCES

IN_DOMAIN_SOURCES_BY_CLASS = MappingProxyType({
    source_class: tuple(
        spec.source
        for spec in IN_DOMAIN_SOURCE_SPECS
        if spec.source_class == source_class
    )
    for source_class in SOURCE_CLASSES
})
SOURCES_BY_CLASS = MappingProxyType({
    source_class: tuple(
        spec.source for spec in ALL_SOURCE_SPECS if spec.source_class == source_class
    )
    for source_class in SOURCE_CLASSES
})
SOURCE_SPECS = MappingProxyType({spec.source: spec for spec in ALL_SOURCE_SPECS})

MULTI_COMMENTARY_SOURCES = frozenset(SOURCES_BY_CLASS[MULTI_COMMENTARY])
IN_DOMAIN_SOURCE_SET = frozenset(IN_DOMAIN_SOURCES)
ALL_SOURCE_SET = frozenset(ALL_SOURCES)


def validate_source_contract(specs: Iterable[SourceSpec] = ALL_SOURCE_SPECS) -> None:
    """Reject duplicate names or paths, unknown classes or roles, and malformed paths."""

    values = tuple(specs)
    sources = tuple(spec.source for spec in values)
    paths = tuple(spec.standard_path for spec in values)
    if len(sources) != len(set(sources)):
        raise ValueError("source contract contains duplicate source names")
    if len(paths) != len(set(paths)):
        raise ValueError("source contract contains duplicate standard paths")

    for spec in values:
        if not spec.source or spec.source != spec.source.strip().lower():
            raise ValueError(f"invalid canonical source name: {spec.source!r}")
        if spec.source_class not in SOURCE_CLASSES:
            raise ValueError(
                f"invalid source class for {spec.source}: {spec.source_class!r}"
            )
        if spec.role not in SOURCE_ROLES:
            raise ValueError(f"invalid source role for {spec.source}: {spec.role!r}")
        path = spec.standard_path
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"standard path must be relative: {path}")
        if path.name != f"{spec.source}_standard_format.jsonl":
            raise ValueError(f"standard path is not <source>_standard_format.jsonl: {path}")


def resolve_source_path(standard_root: Path, source: str | SourceSpec) -> Path:
    """Return the absolute annotation path of ``source`` below ``standard_root``."""

    spec = source if isinstance(source, SourceSpec) else SOURCE_SPECS.get(source)
    if spec is None:
        raise ValueError(f"unknown source: {source!r}")
    return Path(standard_root).expanduser().resolve().joinpath(*spec.standard_path.parts)


def resolve_source_paths(
    standard_root: Path,
    *,
    sources: Iterable[str] = ALL_SOURCES,
) -> Mapping[str, Path]:
    """Map each requested source to its annotation path; reject unknown or repeated sources."""

    requested = tuple(sources)
    unknown = sorted(set(requested) - ALL_SOURCE_SET)
    if unknown:
        raise ValueError(f"unknown source(s): {', '.join(unknown)}")
    if len(requested) != len(set(requested)):
        raise ValueError("source selection contains duplicates")
    return MappingProxyType({
        source: resolve_source_path(standard_root, source)
        for source in requested
    })


def require_source_files(
    standard_root: Path,
    *,
    sources: Iterable[str] = IN_DOMAIN_SOURCES,
) -> Mapping[str, Path]:
    """Like ``resolve_source_paths``, but raise ``FileNotFoundError`` listing
    every source whose annotation file is missing, not a regular file, or empty."""

    paths = resolve_source_paths(standard_root, sources=sources)
    problems = [
        f"  {source}: {'empty' if path.is_file() else 'missing'} {path}"
        for source, path in paths.items()
        if not path.is_file() or path.stat().st_size == 0
    ]
    if problems:
        raise FileNotFoundError(
            "standard-format sources must be nonempty regular files:\n" + "\n".join(problems)
        )
    return paths


validate_source_contract()
