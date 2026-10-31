"""Montage registry: the single source of truth for channel names, aliases, pairs and regions.

Nothing else in the project may assume a channel count. Every shape is derived from
``len(montage.channels)``. See docs/montage_upgrade.md for how to add a montage.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from qeeg_pipeline.paths import MONTAGE_DIR  # noqa: E402

VALID_STATUS = {"CONFIRMED", "ASSUMED", "TEST", "TEMPLATE"}   # TEMPLATE: cortical node set (cortical.py)

_PREFIX_RE = re.compile(r"^EEG[\s_\-]*", re.IGNORECASE)
_SUFFIX_RE = re.compile(r"[\s_\-](REF|LE|AR|AVG|AV|A1|A2|M1|M2|LM|RM)$", re.IGNORECASE)


class MontageError(ValueError):
    """Raised for an invalid montage definition."""


class ChannelMappingError(ValueError):
    """Raised when a recording's channels cannot be mapped onto a montage."""


def normalise_name(raw: str) -> str:
    """Case-insensitive key for a channel name: strips 'EEG ' prefixes and '-REF'/'-LE' suffixes."""
    name = raw.strip()
    name = _PREFIX_RE.sub("", name)
    name = _SUFFIX_RE.sub("", name)
    return name.strip().upper()


@dataclass(frozen=True)
class Montage:
    name: str
    channels: tuple[str, ...]
    status: str = "ASSUMED"
    description: str = ""
    position_template: str = "colin27_1005"
    aliases: Mapping[str, str] = field(default_factory=dict)
    position_names: Mapping[str, str] = field(default_factory=dict)
    homologous_pairs: tuple[tuple[str, str], ...] = ()
    regions: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    # ---- basic properties -------------------------------------------------------------------
    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def channel_hash(self) -> str:
        """Short hash of the ordered channel list, stored in every artifact and checkpoint."""
        return hashlib.sha256("|".join(self.channels).encode()).hexdigest()[:16]

    @property
    def signal_hash(self) -> str:
        """Hash of everything in the montage that shapes the PROCESSED SIGNAL: the ordered channels, the alias
        table (which file channel becomes which canonical channel) and the electrode positions used for
        interpolation (template + position names). Part of ``ProjectConfig.preprocess_hash_for``."""
        blob = json.dumps({"channels": list(self.channels), "aliases": dict(sorted(self.aliases.items())),
                           "position_names": dict(sorted(self.position_names.items())),
                           "position_template": self.position_template}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    @property
    def layout_hash(self) -> str:
        """Hash of the regions and homologous pairs, which shape regional and asymmetry FEATURES (not the
        processed signal). Part of ``ProjectConfig.features_hash_for``."""
        blob = json.dumps({"regions": {k: list(v) for k, v in sorted(self.regions.items())},
                           "homologous_pairs": [list(x) for x in self.homologous_pairs]}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def index(self, channel: str) -> int:
        return self.channels.index(channel)

    def lookup(self) -> dict[str, str]:
        """Normalised name -> canonical name, including aliases."""
        table = {normalise_name(c): c for c in self.channels}
        for alt, canon in self.aliases.items():
            table.setdefault(normalise_name(alt), canon)
        return table

    def canonical(self, raw: str) -> str | None:
        return self.lookup().get(normalise_name(raw))

    def pairs_present(self) -> list[tuple[str, str]]:
        return [(p[0], p[1]) for p in self.homologous_pairs if p[0] in self.channels and p[1] in self.channels]

    def position_name(self, channel: str) -> str:
        return self.position_names.get(channel, channel)

    # ---- validation -------------------------------------------------------------------------
    def validate(self) -> None:
        if not self.channels:
            raise MontageError(f"montage '{self.name}' has no channels")
        if self.status not in VALID_STATUS:
            raise MontageError(f"montage '{self.name}': status must be one of {sorted(VALID_STATUS)}")
        norm = [normalise_name(c) for c in self.channels]
        if len(set(norm)) != len(norm):
            raise MontageError(f"montage '{self.name}' has duplicate channels (case-insensitive)")
        chans = set(self.channels)
        for alt, canon in self.aliases.items():
            if canon not in chans:
                raise MontageError(f"montage '{self.name}': alias {alt}->{canon}, '{canon}' is not a channel")
        for left, right in self.homologous_pairs:
            if left not in chans or right not in chans:
                raise MontageError(f"montage '{self.name}': pair ({left},{right}) uses unknown channel")
        for region, members in self.regions.items():
            unknown = [m for m in members if m not in chans]
            if unknown:
                raise MontageError(f"montage '{self.name}': region '{region}' has unknown channels {unknown}")

    # ---- derived montages -------------------------------------------------------------------
    def subset(self, names: Sequence[str], new_name: str | None = None) -> Montage:
        """A montage restricted to ``names`` (canonical), keeping the order given."""
        unknown = [n for n in names if n not in self.channels]
        if unknown:
            raise ChannelMappingError(f"cannot subset '{self.name}': unknown channels {unknown}")
        keep = set(names)
        return Montage(
            name=new_name or f"{self.name}_subset{len(names)}",
            channels=tuple(names),
            status=self.status,
            description=f"subset of {self.name}",
            position_template=self.position_template,
            aliases={a: c for a, c in self.aliases.items() if c in keep},
            position_names={c: p for c, p in self.position_names.items() if c in keep},
            homologous_pairs=tuple(p for p in self.homologous_pairs if p[0] in keep and p[1] in keep),
            regions={r: tuple(m for m in mem if m in keep) for r, mem in self.regions.items()
                     if any(m in keep for m in mem)},
        )


def load_montage(name_or_path: str | Path, montage_dir: Path | None = None) -> Montage:
    """Load ``configs/montages/<name>.yaml`` (or an explicit path)."""
    path = Path(name_or_path)
    if not path.suffix:
        path = (montage_dir or MONTAGE_DIR) / f"{name_or_path}.yaml"
    if not path.exists():
        raise MontageError(f"montage file not found: {path}")
    spec = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = set(spec) - {"name", "status", "description", "position_template", "channels", "aliases",
                           "position_names", "homologous_pairs", "regions"}
    if unknown:
        raise MontageError(f"{path.name}: unknown keys {sorted(unknown)}")
    for required in ("name", "channels"):
        if required not in spec:
            raise MontageError(f"{path.name}: missing required key '{required}'")
    return Montage(
        name=spec["name"],
        channels=tuple(spec["channels"]),
        status=spec.get("status", "ASSUMED"),
        description=spec.get("description", ""),
        position_template=spec.get("position_template", "colin27_1005"),
        aliases=dict(spec.get("aliases") or {}),
        position_names=dict(spec.get("position_names") or {}),
        homologous_pairs=tuple(tuple(p) for p in spec.get("homologous_pairs") or ()),
        regions={k: tuple(v) for k, v in (spec.get("regions") or {}).items()},
    )


def list_montages(montage_dir: Path | None = None) -> list[str]:
    return sorted(p.stem for p in (montage_dir or MONTAGE_DIR).glob("*.yaml"))


# ---- channel mapping ---------------------------------------------------------------------------
@dataclass
class ChannelMapping:
    """Result of mapping a recording's channel names onto a montage."""
    montage: Montage
    mapping: dict[str, str]            # found name -> canonical name
    missing: list[str]                 # canonical channels with no match in the recording
    extra: list[str]                   # recording channels that matched nothing
    duplicates: dict[str, list[str]]   # canonical name -> several found names that normalise to it

    @property
    def ok(self) -> bool:
        return not self.missing and not self.duplicates

    def describe(self) -> str:
        parts = []
        if self.missing:
            parts.append(f"missing {len(self.missing)} channel(s): {self.missing}")
        if self.duplicates:
            parts.append(f"ambiguous names: {self.duplicates}")
        if self.extra:
            parts.append(f"unmapped extra channel(s): {self.extra}")
        return "; ".join(parts) or "all channels mapped"

    def require(self, max_missing: int = 0) -> ChannelMapping:
        """Raise unless the mapping is usable (missing channels allowed up to ``max_missing``)."""
        if self.duplicates or len(self.missing) > max_missing:
            raise ChannelMappingError(f"montage '{self.montage.name}': {self.describe()}")
        return self

    def found_in_montage_order(self) -> list[str]:
        """Recording channel names that matched, ordered as the montage orders their canonical names."""
        inverse = {canon: found for found, canon in self.mapping.items()}
        return [inverse[c] for c in self.montage.channels if c in inverse]


def map_channels(found: Iterable[str], montage: Montage) -> ChannelMapping:
    """Map names found in a recording onto ``montage`` (case-insensitive, aliases, stripped affixes)."""
    table = montage.lookup()
    mapping: dict[str, str] = {}
    extra: list[str] = []
    by_canon: dict[str, list[str]] = {}
    for raw in found:
        canon = table.get(normalise_name(raw))
        if canon is None:
            extra.append(raw)
        else:
            by_canon.setdefault(canon, []).append(raw)
    duplicates = {c: names for c, names in by_canon.items() if len(names) > 1}
    for canon, names in by_canon.items():
        if canon not in duplicates:
            mapping[names[0]] = canon
    missing = [c for c in montage.channels if c not in by_canon]
    return ChannelMapping(montage, mapping, missing, extra, duplicates)


def reduce_montage(source: Montage, target: Montage) -> list[str]:
    """Names (from ``source``) to keep, in ``target`` order, to turn a recording in ``source`` into ``target``.

    Example: 32 -> 19. Raises if ``target`` needs a channel that ``source`` lacks.
    """
    absent = [c for c in target.channels if source.canonical(c) is None]
    if absent:
        raise ChannelMappingError(f"cannot reduce '{source.name}' to '{target.name}': missing {absent}")
    return [source.canonical(c) for c in target.channels]  # type: ignore[misc]


def dig_montage(montage: Montage, template_name: str | None = None):
    """MNE DigMontage with 3-D positions for ``montage`` (needs only MNE's bundled templates).

    Positions keep the template's own coordinate frame and fiducials, so ``info.set_montage`` places them in
    head coordinates correctly (needed for a forward model; interpolation only uses the relative geometry).
    ``template_name`` overrides ``montage.position_template`` (the cortical operator's ``colin27_1005``, MNE's
    former ``standard_1005``, is aligned to the fsaverage template head)."""
    import mne

    name = template_name or montage.position_template
    template = mne.channels.make_standard_montage(name)
    tpos = template.get_positions()
    pos = tpos["ch_pos"]
    ch_pos = {}
    for ch in montage.channels:
        key = montage.position_name(ch)
        match = next((k for k in pos if k.lower() == key.lower()), None)
        if match is None:
            raise MontageError(f"no position for '{ch}' ('{key}') in template '{name}'")
        ch_pos[ch] = pos[match]
    fid = {k: tpos[k] for k in ("nasion", "lpa", "rpa") if tpos.get(k) is not None}
    return mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame=tpos["coord_frame"] or "head", **fid)

