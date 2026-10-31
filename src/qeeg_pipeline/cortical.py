"""Cortical nodes (D-033): sensor EEG -> cortical regions of a surface atlas, subcortical structures excluded.

The problem statement maps "sensor-level signals to a cortical parcellation" and keeps "only cortical nodes".
Without individual MRIs this is done with a TEMPLATE head (MNE's ``fsaverage``): a three-layer BEM forward
model for the montage's electrode positions, a fixed-orientation linear inverse (eLORETA by default, the
LORETA family the AIIMS protocol names) and the Desikan-Killiany atlas (``aparc``: 34 regions per hemisphere,
all of them cortex - surface atlases have no amygdala, thalamus or striatum). Each region's time course is the
sign-flipped mean of its sources (``mean_flip``).

Everything above is linear and data-independent (ad hoc diagonal noise covariance), so it collapses into ONE
matrix per montage: ``regions x channels``, applied to average-referenced epochs in µV and giving source
amplitude in nA·m. ``scripts/build_cortical_operator.py`` builds it once (needs the fsaverage template and
nibabel); the matrix is stored under ``configs/cortical/`` with its provenance and checked against the montage
on every load, so feature extraction and the served model need no anatomy, no network and no download.

Limits, stated wherever cortical nodes are shown: a template head instead of the subject's anatomy, a scalp
montage of a few dozen electrodes resolves regions only coarsely, and neighbouring regions share signal
(source leakage); the phase-lag connectivity measure (wPLI) is insensitive to the zero-lag part of that leakage.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from qeeg_pipeline.config.schema import CorticalConfig, FeaturesConfig
from qeeg_pipeline.montage import Montage
from qeeg_pipeline.paths import REPO_ROOT

logger = logging.getLogger(__name__)

OPERATOR_FORMAT = 1
# Desikan-Killiany regions grouped into lobes (FreeSurfer's lobar convention; cingulate and insula kept apart).
DK_LOBES: dict[str, tuple[str, ...]] = {
    "frontal": ("superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal", "parsopercularis",
                "parstriangularis", "parsorbitalis", "lateralorbitofrontal", "medialorbitofrontal", "precentral",
                "paracentral", "frontalpole"),
    "parietal": ("superiorparietal", "inferiorparietal", "supramarginal", "postcentral", "precuneus"),
    "temporal": ("superiortemporal", "middletemporal", "inferiortemporal", "bankssts", "fusiform",
                 "transversetemporal", "entorhinal", "temporalpole", "parahippocampal"),
    "occipital": ("lateraloccipital", "lingual", "cuneus", "pericalcarine"),
    "cingulate": ("rostralanteriorcingulate", "caudalanteriorcingulate", "posteriorcingulate", "isthmuscingulate"),
    "insula": ("insula",),
}


class CorticalError(RuntimeError):
    """The cortical operator is missing, stale or cannot be built here."""


def base_name(label: str) -> str:
    """``rostralmiddlefrontal-lh`` -> ``rostralmiddlefrontal``."""
    return label.rsplit("-", 1)[0] if label.endswith(("-lh", "-rh")) else label


@dataclass(frozen=True)
class CorticalOperator:
    montage: str
    channel_hash: str
    signal_hash: str
    atlas: str
    method: str
    snr: float
    channels: tuple[str, ...]
    labels: tuple[str, ...]
    matrix: np.ndarray                    # (labels, channels): average-referenced µV -> nA·m
    centroids_mm: np.ndarray              # (labels, 3) fsaverage (MNI) coordinates of each region's centre of mass
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_labels(self) -> int:
        return len(self.labels)

    @property
    def content_hash(self) -> str:
        h = hashlib.sha256(np.ascontiguousarray(self.matrix, np.float32).tobytes())
        h.update("|".join(self.labels).encode())
        return h.hexdigest()[:16]

    def project(self, epochs_uv: np.ndarray) -> np.ndarray:
        """(epochs, channels, times) µV -> (epochs, labels, times) nA·m. The input is re-referenced to the average
        first (a no-op for the pipeline's average-referenced epochs; the operator assumes it)."""
        if epochs_uv.ndim != 3 or epochs_uv.shape[1] != len(self.channels):
            raise CorticalError(f"expected (epochs, {len(self.channels)}, times) for montage '{self.montage}', "
                                f"got {epochs_uv.shape}")
        x = epochs_uv - epochs_uv.mean(axis=1, keepdims=True)
        return np.einsum("lc,ect->elt", self.matrix, x, optimize=True).astype(np.float32)

    def lobe_of(self, label: str) -> str | None:
        b = base_name(label)
        return next((lobe for lobe, names in DK_LOBES.items() if b in names), None) if self.atlas == "aparc" else None

    def node_montage(self) -> Montage:
        """The cortical regions as a montage-like node set: homologous pairs = left/right of the same region,
        regions = lobes (aparc) or hemispheres (other atlases). Feature code treats it like any montage."""
        labels = set(self.labels)
        pairs = tuple((f"{b}-lh", f"{b}-rh") for b in dict.fromkeys(base_name(lab) for lab in self.labels)
                      if f"{b}-lh" in labels and f"{b}-rh" in labels)
        if self.atlas == "aparc":
            regions = {lobe: tuple(lab for lab in self.labels if base_name(lab) in names) for lobe, names in DK_LOBES.items()}
            regions = {k: v for k, v in regions.items() if v}
        else:
            regions = {"left": tuple(lab for lab in self.labels if lab.endswith("-lh")),
                       "right": tuple(lab for lab in self.labels if lab.endswith("-rh"))}
        return Montage(name=f"{self.montage}~{self.atlas}", channels=self.labels, status="TEMPLATE",
                       description=f"{self.n_labels} cortical regions ({self.atlas}, fsaverage template, {self.method}) "
                                   f"from montage {self.montage}", homologous_pairs=pairs, regions=regions)

    def describe(self) -> dict[str, Any]:
        return {"atlas": self.atlas, "method": self.method, "snr": self.snr, "n_labels": self.n_labels,
                "montage": self.montage, "operator_hash": self.content_hash,
                "template": self.meta.get("template", "fsaverage"),
                "electrode_scalp_distance_mm": self.meta.get("electrode_scalp_distance_mm")}


# ---- files ---------------------------------------------------------------------------------------------
def operator_file(montage: Montage, cfg: CorticalConfig) -> Path:
    d = Path(cfg.operator_dir)
    d = d if d.is_absolute() else REPO_ROOT / d
    return d / f"{montage.name}__{cfg.atlas}__{cfg.method}.npz"


def save_operator(op: CorticalOperator, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"format": OPERATOR_FORMAT, "montage": op.montage, "channel_hash": op.channel_hash,
              "signal_hash": op.signal_hash, "atlas": op.atlas, "method": op.method, "snr": op.snr,
              "channels": list(op.channels), "labels": list(op.labels), "meta": op.meta}
    np.savez_compressed(path, header=json.dumps(header), matrix=op.matrix.astype(np.float32),
                        centroids_mm=op.centroids_mm.astype(np.float32))
    return path


def load_operator_file(path: Path) -> CorticalOperator:
    with np.load(path, allow_pickle=False) as z:
        h = json.loads(str(z["header"]))
        matrix, centroids = z["matrix"].astype(np.float32), z["centroids_mm"].astype(np.float32)
    if h.get("format") != OPERATOR_FORMAT:
        raise CorticalError(f"{path.name}: operator format {h.get('format')} != {OPERATOR_FORMAT}")
    return CorticalOperator(montage=h["montage"], channel_hash=h["channel_hash"], signal_hash=h["signal_hash"],
                            atlas=h["atlas"], method=h["method"], snr=float(h["snr"]), channels=tuple(h["channels"]),
                            labels=tuple(h["labels"]), matrix=matrix, centroids_mm=centroids, meta=h["meta"])


def _mismatch(op: CorticalOperator, montage: Montage, cfg: CorticalConfig) -> list[str]:
    out = []
    if op.channel_hash != montage.channel_hash or list(op.channels) != list(montage.channels):
        out.append(f"channels differ from montage '{montage.name}'")
    if op.signal_hash != montage.signal_hash:
        out.append("montage aliases/positions changed since the operator was built")
    if (op.atlas, op.method) != (cfg.atlas, cfg.method) or abs(op.snr - cfg.snr) > 1e-9:
        out.append(f"built with {op.atlas}/{op.method}/snr {op.snr}, config asks {cfg.atlas}/{cfg.method}/snr {cfg.snr}")
    if op.meta.get("position_template") != cfg.position_template:
        out.append("built with different electrode positions")
    if set(cfg.exclude_labels) != set(op.meta.get("exclude_labels", [])):
        out.append("built with a different exclude_labels list")
    return out


_CACHE: dict[tuple[str, str], CorticalOperator] = {}


def get_operator(montage: Montage, cfg: CorticalConfig, *, allow_build: bool | None = None) -> CorticalOperator:
    """The operator for ``montage``: loaded from ``configs/cortical`` and checked against the montage and config.
    Missing or stale -> built here if ``auto_build`` and the fsaverage template are available, else a CorticalError
    that says exactly what to run."""
    path = operator_file(montage, cfg)
    key = (str(path), montage.signal_hash)
    if key in _CACHE and not _mismatch(_CACHE[key], montage, cfg):
        return _CACHE[key]
    problems = ["no operator file"]
    if path.exists():
        op = load_operator_file(path)
        problems = _mismatch(op, montage, cfg)
        if not problems:
            _CACHE[key] = op
            return op
    build = cfg.auto_build if allow_build is None else allow_build
    if build and fsaverage_dir() is not None:
        logger.warning("cortical operator for '%s' (%s): %s; building it now (one-time, a few minutes)",
                       montage.name, path.name, "; ".join(problems))
        op = build_operator(montage, cfg)
        save_operator(op, path)
        _CACHE[key] = op
        return op
    raise CorticalError(f"cortical operator for montage '{montage.name}' unusable ({'; '.join(problems)}). Run "
                        f"`python scripts/build_cortical_operator.py --montage {montage.name}` once (it needs the MNE "
                        "fsaverage template: `python start.py --setup-anatomy`), or set features.node_definition "
                        "to electrode.")


def node_space(montage: Montage, fcfg: FeaturesConfig) -> Montage:
    """The node set the features live on: the montage itself, or its cortical regions (D-033)."""
    if fcfg.node_definition == "cortical":
        return get_operator(montage, fcfg.cortical).node_montage()
    return montage


# ---- building (needs the fsaverage template and nibabel) ------------------------------------------------
def fsaverage_dir(download: bool = False) -> Path | None:
    """``.../MNE-fsaverage-data/fsaverage`` if the template is on disk (or downloaded when ``download``)."""
    import mne

    if download:
        return Path(mne.datasets.fetch_fsaverage(verbose="ERROR"))
    base = Path(mne.get_config("MNE_DATA") or Path.home() / "mne_data") / "MNE-fsaverage-data" / "fsaverage"
    needed = [base / "bem" / "fsaverage-ico-5-src.fif", base / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif",
              base / "label" / "lh.aparc.annot", base / "label" / "rh.aparc.annot"]
    return base if all(p.exists() for p in needed) else None


def build_operator(montage: Montage, cfg: CorticalConfig, fs_dir: Path | None = None) -> CorticalOperator:
    """Forward model + inverse + atlas -> the (labels x channels) matrix. Deterministic for a given template."""
    import mne

    from qeeg_pipeline.montage import dig_montage

    fs = fs_dir or fsaverage_dir()
    if fs is None:
        raise CorticalError("the fsaverage template is not on disk; run `python start.py --setup-anatomy` "
                            "(one-time ~430 MB download from MNE's OSF mirror)")
    t0 = time.perf_counter()
    subjects_dir = fs.parent
    info = mne.create_info(list(montage.channels), 250.0, "eeg")
    info.set_montage(dig_montage(montage, cfg.position_template), verbose="ERROR")
    dist = mne.dig_mri_distances(info, "fsaverage", "fsaverage", subjects_dir=subjects_dir, verbose="ERROR")
    if float(np.median(dist)) > 0.010:
        raise CorticalError(f"electrodes of '{montage.name}' sit {np.median(dist) * 1e3:.1f} mm (median) from the "
                            "template scalp; check the montage's position names")
    src = mne.read_source_spaces(fs / "bem" / "fsaverage-ico-5-src.fif", verbose="ERROR")
    fwd = mne.make_forward_solution(info, trans="fsaverage", src=src,
                                    bem=fs / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif",
                                    eeg=True, meg=False, mindist=5.0, n_jobs=1, verbose="ERROR")
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose="ERROR")
    cov = mne.make_ad_hoc_cov(info, verbose="ERROR")
    depth = None if cfg.method in ("eLORETA", "sLORETA") else 0.8
    inv = mne.minimum_norm.make_inverse_operator(info, fwd, cov, loose=0.0, fixed=True, depth=depth, verbose="ERROR")
    unit = mne.io.RawArray(np.eye(len(montage.channels)) * 1e-6, info, verbose="ERROR")   # 1 µV on each channel
    unit.set_eeg_reference("average", projection=True, verbose="ERROR")
    stc = mne.minimum_norm.apply_inverse_raw(unit, inv, lambda2=1.0 / cfg.snr ** 2, method=cfg.method, verbose="ERROR")
    labels = [lab for lab in mne.read_labels_from_annot("fsaverage", cfg.atlas, subjects_dir=subjects_dir, verbose="ERROR")
              if not lab.name.startswith(tuple(cfg.exclude_labels))]
    if not labels:
        raise CorticalError(f"atlas '{cfg.atlas}' gave no cortical labels")
    tc = mne.extract_label_time_course(stc, labels, inv["src"], mode="mean_flip", verbose="ERROR")
    n = len(montage.channels)
    avg_ref = np.eye(n) - np.full((n, n), 1.0 / n)                 # fold the average reference in: W @ P
    matrix = (np.asarray(tc) @ avg_ref * 1e9).astype(np.float32)   # A·m per µV -> nA·m per µV
    centroids = []
    for lab in labels:
        vert = lab.center_of_mass("fsaverage", subjects_dir=subjects_dir)
        centroids.append(mne.vertex_to_mni([vert], 0 if lab.hemi == "lh" else 1, "fsaverage", subjects_dir=subjects_dir)[0])
    meta = {"template": "fsaverage", "source_space": "ico-5 (fixed orientation, normal to cortex)",
            "bem": "fsaverage 3-layer BEM (5120 triangles per surface)", "noise_cov": "ad hoc diagonal",
            "label_mode": "mean_flip", "position_template": cfg.position_template,
            "exclude_labels": list(cfg.exclude_labels), "units": "nA·m per µV (average-referenced input)",
            "n_sources": int(stc.data.shape[0]), "rank": int(np.linalg.matrix_rank(matrix)),
            "electrode_scalp_distance_mm": {"median": round(float(np.median(dist)) * 1e3, 2),
                                            "max": round(float(dist.max()) * 1e3, 2)},
            "mne_version": mne.__version__, "built_seconds": round(time.perf_counter() - t0, 1),
            "lobes": {lab.name: (next((lobe for lobe, names in DK_LOBES.items() if base_name(lab.name) in names), None)
                                 if cfg.atlas == "aparc" else None) for lab in labels}}
    op = CorticalOperator(montage=montage.name, channel_hash=montage.channel_hash, signal_hash=montage.signal_hash,
                          atlas=cfg.atlas, method=cfg.method, snr=cfg.snr, channels=tuple(montage.channels),
                          labels=tuple(lab.name for lab in labels), matrix=matrix,
                          centroids_mm=np.asarray(centroids, np.float32), meta=meta)
    logger.info("cortical operator %s: %d labels x %d channels (rank %d), %.0f s", montage.name, op.n_labels,
                len(montage.channels), meta["rank"], meta["built_seconds"])
    return op
