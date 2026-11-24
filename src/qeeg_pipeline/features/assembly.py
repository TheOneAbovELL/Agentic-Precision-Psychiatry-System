"""WU-15: assemble the feature families into the four artifacts the models need, per subject.

For one processed recording (``data/processed/<cohort>/<subject>.npz``) this produces:

(a) a flat per-epoch feature matrix (epochs, D) with names - averaged over epochs for the classical
    baselines (``subject_table``);
(b) node features (epochs, nodes, F) for the GCN: spectral per-node features, nonlinear
    per-node features and, optionally, per-node connectivity strength per band;
(c) adjacency tensors (epochs, bands, nodes, nodes) from the connectivity matrices with the
    configured sparsification (none / threshold / top-k), and
(d) the cleaned epoch arrays (channels, time) for the CNN and Transformer - NOT copied: the feature
    file records the processed path and ``load_epochs`` reads them on demand.

Nodes are the montage's electrodes, or - with ``features.node_definition: cortical`` (D-033, the protocol
default) - the cortical regions of ``qeeg_pipeline.cortical``: the epochs are projected onto the regions first
and EVERY feature family (spectral, asymmetry between homologous regions, lobe summaries, connectivity,
nonlinear) is computed on the regions. The CNN and Transformer keep the sensor epochs.

Every artifact stores the montage name and channel hash, the preprocessing config hash, the feature
config hash and the feature-set version; ``check_compatible`` refuses a mismatch. Standardisation is
a separate ``FeatureScaler`` that can only be fitted on an explicit list of training subjects.
"""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qeeg_pipeline.config.schema import FeaturesConfig, GraphConfig, ProjectConfig
from qeeg_pipeline.cortical import CorticalError, get_operator
from qeeg_pipeline.features.connectivity import compute_connectivity
from qeeg_pipeline.features.nonlinear import compute_nonlinear
from qeeg_pipeline.features.registry import FEATURE_SET_VERSION
from qeeg_pipeline.features.spectral import compute_spectral
from qeeg_pipeline.montage import Montage
from qeeg_pipeline.preprocessing.pipeline import load_processed

logger = logging.getLogger(__name__)

FEATURE_FILE_VERSION = 5   # v2: conn float16, adjacency rebuilt on load; v3: graph nodes (D-022); v4: cortical nodes;
#                            v5: connectivity stored as its upper triangle (symmetric), half the file


class FeatureArtifactError(RuntimeError):
    """A feature artifact does not match the montage / preprocessing / feature version in use."""


@dataclass
class SubjectFeatures:
    subject_id: str
    montage: str
    channel_hash: str
    preprocess_config_hash: str
    features_config_hash: str
    feature_set_version: str
    synthetic: bool
    sfreq: float
    epoch_length_s: float
    processed_path: str
    node: np.ndarray                      # (epochs, nodes, F); nodes = channels, or cortical regions (D-033)
    node_names: list[str]
    pairs: np.ndarray                     # (epochs, P)
    pair_names: list[str]
    regional: np.ndarray                  # (epochs, R)
    regional_names: list[str]
    conn: np.ndarray                      # (epochs, bands, ch, ch) or (epochs, 0, ch, ch)
    band_names: list[str]
    connectivity_measure: str | None
    adjacency: np.ndarray                 # (epochs, bands, ch, ch), sparsified
    flat: np.ndarray                      # (epochs, D)
    flat_names: list[str]
    families: list[str]
    info: dict[str, Any] = field(default_factory=dict)
    node_definition: str = "electrode"    # graph nodes: electrode | region (D-022) | cortical (D-033)
    graph_node_names: list[str] = field(default_factory=list)
    space_nodes: list[str] = field(default_factory=list)     # names along the node axis of ``node`` / ``conn``
    graph_node: np.ndarray | None = None          # (epochs, G, F): the GCN's node features (G = channels or regions)
    graph_adjacency: np.ndarray | None = None     # (epochs, bands, G, G), sparsified

    @property
    def n_epochs(self) -> int:
        return int(self.node.shape[0])

    def load_epochs(self) -> np.ndarray:
        """(epochs, channels, time) µV from the processed file (checked against this artifact)."""
        epochs, meta = load_processed(self.processed_path)
        if meta["channel_hash"] != self.channel_hash or epochs.shape[0] != self.n_epochs:
            raise FeatureArtifactError(f"{self.processed_path} no longer matches the feature artifact of {self.subject_id}")
        return epochs


# ---- adjacency ---------------------------------------------------------------------------------------
def build_adjacency(conn: np.ndarray, cfg: GraphConfig) -> np.ndarray:
    """Sparsify (epochs, bands, ch, ch) connectivity into adjacency weights; symmetric, non-negative."""
    adj = np.array(conn, dtype=np.float32, copy=True)
    n = adj.shape[-1]
    if cfg.sparsify == "none":
        pass
    elif cfg.sparsify == "threshold":
        adj[adj < cfg.threshold] = 0.0
    elif cfg.sparsify == "topk":
        k = min(cfg.top_k, max(n - 1, 1))
        # keep each node's k strongest edges, then symmetrise with max so the graph stays undirected
        thresh = -np.sort(-adj, axis=-1)[..., k - 1:k]           # k-th largest per row
        keep = adj >= np.maximum(thresh, 1e-12)
        kept = np.where(keep, adj, 0.0)
        adj = np.maximum(kept, np.swapaxes(kept, -1, -2))
    else:
        raise ValueError(f"unknown graph.sparsify '{cfg.sparsify}' (none | threshold | topk)")
    idx = np.arange(n)
    adj[..., idx, idx] = 1.0 if cfg.self_loops else 0.0
    return adj


def _aggregate(node: np.ndarray, conn: np.ndarray, members: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    g_node = np.stack([node[:, idx].mean(axis=1) for idx in members], axis=1).astype(np.float32)
    g_conn = np.zeros(conn.shape[:2] + (len(members), len(members)), np.float32)
    for i, a in enumerate(members):
        for j, b in enumerate(members):
            if i != j:
                g_conn[:, :, i, j] = conn[:, :, a][:, :, :, b].mean(axis=(-1, -2))
    return g_node, g_conn


def region_members(montage: Montage) -> dict[str, list[int]]:
    """Region -> electrode indices, for the regions that have at least one channel in this montage."""
    out = {}
    for region, chans in montage.regions.items():
        idx = [montage.index(c) for c in chans if c in montage.channels]
        if idx:
            out[region] = idx
    return out


def region_graph(node: np.ndarray, conn: np.ndarray, montage: Montage) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Electrode graph -> montage-region graph (D-022, a sensor-level proxy for cortical nodes).

    ``node`` (epochs, channels, F) -> (epochs, regions, F): mean over the region's electrodes.
    ``conn`` (epochs, bands, channels, channels) -> (epochs, bands, regions, regions): mean connectivity between the
    electrodes of two regions; the diagonal is 0 (the GCN layer adds its own self-loops). Channels in no region are
    ignored (logged); regions with no channel in this montage are skipped.
    """
    members = region_members(montage)
    if not members:
        raise FeatureArtifactError(f"montage '{montage.name}' defines no regions; node_definition=region is impossible")
    covered = {i for m in members.values() for i in m}
    if len(covered) < montage.n_channels:
        logger.warning("region graph: channels %s are in no region of montage '%s' and are ignored",
                       [c for i, c in enumerate(montage.channels) if i not in covered], montage.name)
    g_node, g_conn = _aggregate(node, conn, list(members.values()))
    return list(members), g_node, g_conn


def graph_inputs(node: np.ndarray, conn: np.ndarray, graph: GraphConfig, definition: str, channels: list[str],
                 members: dict[str, list[int]] | None) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Graph node names, node features and sparsified adjacency for the configured node definition."""
    if definition in ("electrode", "cortical"):            # the feature nodes ARE the graph nodes
        names, g_node, g_conn = list(channels), node, conn
    else:
        if not members:
            raise FeatureArtifactError("node_definition=region needs the region membership")
        names = list(members)
        g_node, g_conn = _aggregate(node, conn, list(members.values()))
    adj = build_adjacency(g_conn, graph) if g_conn.shape[1] else g_conn.copy()
    return names, np.asarray(g_node, np.float32), adj


# ---- extraction --------------------------------------------------------------------------------------
def extract_subject_features(processed_path: str | Path, cfg: ProjectConfig, montage: Montage) -> SubjectFeatures:
    epochs, meta = load_processed(processed_path)
    if meta["channel_hash"] != montage.channel_hash:
        raise FeatureArtifactError(f"{Path(processed_path).name}: processed with montage '{meta['montage']}' "
                                   f"(hash {meta['channel_hash']}), not '{montage.name}' ({montage.channel_hash})")
    if meta["channels"] != list(montage.channels):
        raise FeatureArtifactError(f"{Path(processed_path).name}: channel order differs from montage '{montage.name}'")
    fcfg: FeaturesConfig = cfg.features
    fams = list(fcfg.families_enabled)
    sfreq = meta["sfreq"]
    info: dict[str, Any] = {"timing_s": {}}
    space, sensor_epochs = montage, epochs
    if fcfg.node_definition == "cortical":                 # D-033: every feature lives on the cortical regions
        t0 = time.perf_counter()
        try:
            op = get_operator(montage, fcfg.cortical)
        except CorticalError as exc:
            raise FeatureArtifactError(str(exc)) from exc
        epochs, space = op.project(sensor_epochs), op.node_montage()
        info["cortical"] = op.describe()
        info["timing_s"]["cortical_projection"] = round(time.perf_counter() - t0, 3)
    n_ep, n_ch, _ = epochs.shape
    node_blocks: list[np.ndarray] = []
    node_names: list[str] = []
    flat_blocks: list[np.ndarray] = []
    flat_names: list[str] = []

    t0 = time.perf_counter()
    sp = compute_spectral(epochs, sfreq, space, fcfg) if "spectral" in fams else None
    info["timing_s"]["spectral"] = round(time.perf_counter() - t0, 3)
    if sp is not None:
        node_blocks.append(sp.per_channel)
        node_names.extend(sp.per_channel_names)
        info["spectral_notes"] = sp.notes
        pairs, pair_names, regional, regional_names = sp.pairs, sp.pair_names, sp.regional, sp.regional_names
    else:
        pairs, pair_names = np.zeros((n_ep, 0), np.float32), []
        regional, regional_names = np.zeros((n_ep, 0), np.float32), []

    t0 = time.perf_counter()
    if "nonlinear" in fams:
        nl, nl_names, nl_info = compute_nonlinear(epochs, fcfg.nonlinear)
        node_blocks.append(nl)
        node_names.extend(nl_names)
        info["nonlinear"] = nl_info
    info["timing_s"]["nonlinear"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    measure = None
    if "connectivity" in fams and fcfg.connectivity.measure:
        conn, band_names, cinfo = compute_connectivity(epochs, sfreq, space, fcfg.bands_hz, fcfg.connectivity)
        conn = conn.astype(np.float16).astype(np.float32)   # the on-disk precision, so adjacency is identical after reload
        measure = cinfo["measure"]
        info["connectivity"] = {k: v for k, v in cinfo.items() if k not in ("freqs_hz", "n_cycles")}
        if fcfg.node_connectivity_strength:
            offdiag = conn.sum(axis=-1) / max(n_ch - 1, 1)                       # (epochs, bands, ch)
            node_blocks.append(np.transpose(offdiag, (0, 2, 1)).astype(np.float32))
            node_names.extend(f"conn_strength_{measure}_{b}" for b in band_names)
        global_mean = np.array([conn[:, b][:, ~np.eye(n_ch, dtype=bool)].mean(axis=-1) for b in range(len(band_names))]).T
        flat_blocks.append(global_mean.astype(np.float32))
        flat_names.extend(f"conn_global_{measure}_{b}" for b in band_names)
    else:
        conn, band_names = np.zeros((n_ep, 0, n_ch, n_ch), np.float32), []
    adjacency = build_adjacency(conn, fcfg.graph) if conn.shape[1] else conn.copy()
    info["timing_s"]["connectivity"] = round(time.perf_counter() - t0, 3)
    info["graph"] = fcfg.graph.model_dump()

    node = np.concatenate(node_blocks, axis=-1) if node_blocks else np.zeros((n_ep, n_ch, 0), np.float32)
    flat_parts = [node.reshape(n_ep, -1)] + [pairs, regional] + flat_blocks
    flat = np.concatenate([p for p in flat_parts if p.shape[1]], axis=1).astype(np.float32) if any(p.shape[1] for p in flat_parts) \
        else np.zeros((n_ep, 0), np.float32)
    flat_names = [f"{ch}__{f}" for ch in space.channels for f in node_names] + pair_names + regional_names + flat_names
    if not np.isfinite(flat).all() or not np.isfinite(adjacency).all():
        raise FeatureArtifactError(f"{Path(processed_path).name}: non-finite feature values")
    node = node.astype(np.float32)
    members = region_members(montage) if fcfg.node_definition == "region" else None
    if fcfg.node_definition == "region" and not members:
        raise FeatureArtifactError(f"montage '{montage.name}' defines no regions; node_definition=region is impossible")
    g_names, g_node, g_adj = graph_inputs(node, conn, fcfg.graph, fcfg.node_definition, list(space.channels), members)
    info["graph_nodes"] = {"definition": fcfg.node_definition, "members": members}

    return SubjectFeatures(
        subject_id=meta["subject_id"], montage=montage.name, channel_hash=montage.channel_hash,
        preprocess_config_hash=meta["preprocess_config_hash"], features_config_hash=cfg.features_hash_for(montage),
        feature_set_version=FEATURE_SET_VERSION, synthetic=bool(meta["synthetic"]), sfreq=sfreq,
        epoch_length_s=meta["epoch_length_s"], processed_path=str(processed_path),
        node=node, node_names=node_names, pairs=pairs, pair_names=pair_names,
        regional=regional, regional_names=regional_names, conn=conn, band_names=band_names,
        connectivity_measure=measure, adjacency=adjacency, flat=flat, flat_names=flat_names, families=fams, info=info,
        node_definition=fcfg.node_definition, graph_node_names=g_names, graph_node=g_node, graph_adjacency=g_adj,
        space_nodes=list(space.channels))


# ---- persistence -------------------------------------------------------------------------------------
def save_subject_features(sf: SubjectFeatures, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = {k: getattr(sf, k) for k in ("subject_id", "montage", "channel_hash", "preprocess_config_hash",
                                           "features_config_hash", "feature_set_version", "synthetic", "sfreq",
                                           "epoch_length_s", "processed_path", "node_names", "pair_names",
                                           "regional_names", "band_names", "connectivity_measure", "flat_names",
                                           "families", "info", "node_definition", "graph_node_names", "space_nodes")}
    header["file_version"] = FEATURE_FILE_VERSION
    # connectivity is symmetric and in [0, 1]: its upper triangle as float16 (precision ~1e-3) is a quarter of the
    # float32 matrix; adjacency is rebuilt on load from the stored graph config, so it is not written at all.
    n = sf.conn.shape[-1]
    iu = np.triu_indices(n, k=1)
    np.savez(p, header=json.dumps(header, default=str), node=sf.node, pairs=sf.pairs, regional=sf.regional,
             conn_triu=sf.conn[..., iu[0], iu[1]].astype(np.float16), conn_n=np.int32(n), flat=sf.flat)
    return p


def _conn_from_triu(triu: np.ndarray, n: int, diagonal: float) -> np.ndarray:
    conn = np.zeros(triu.shape[:-1] + (n, n), np.float32)
    iu = np.triu_indices(n, k=1)
    conn[..., iu[0], iu[1]] = triu
    conn[..., iu[1], iu[0]] = triu
    idx = np.arange(n)
    conn[..., idx, idx] = diagonal
    return conn


def load_subject_features(path: str | Path) -> SubjectFeatures:
    with np.load(path, allow_pickle=False) as z:
        h = json.loads(str(z["header"]))
        if h.get("file_version") != FEATURE_FILE_VERSION:
            raise FeatureArtifactError(f"{Path(path).name}: feature file version {h.get('file_version')} != {FEATURE_FILE_VERSION}")
        arrays = {k: z[k] for k in ("node", "pairs", "regional", "flat")}
        diagonal = float((h["info"].get("connectivity") or {}).get("diagonal", 0.0))
        conn = _conn_from_triu(z["conn_triu"].astype(np.float32), int(z["conn_n"]), diagonal)
    h.pop("file_version", None)
    graph = GraphConfig.model_validate(h["info"]["graph"])
    adjacency = build_adjacency(conn, graph) if conn.shape[1] else conn.copy()
    if h["node_definition"] in ("electrode", "cortical"):
        g_node, g_adj = arrays["node"], adjacency
    else:
        _, g_node, g_adj = graph_inputs(arrays["node"], conn, graph, "region", [], h["info"]["graph_nodes"]["members"])
    return SubjectFeatures(**h, **arrays, conn=conn, adjacency=adjacency, graph_node=g_node, graph_adjacency=g_adj)


def check_compatible(sf: SubjectFeatures, montage: Montage, preprocess_config_hash: str | None = None,
                     feature_set_version: str = FEATURE_SET_VERSION, features_config_hash: str | None = None) -> None:
    problems = []
    if sf.channel_hash != montage.channel_hash:
        problems.append(f"montage hash {sf.channel_hash} ({sf.montage}) != {montage.channel_hash} ({montage.name})")
    if preprocess_config_hash and sf.preprocess_config_hash != preprocess_config_hash:
        problems.append(f"preprocess config hash {sf.preprocess_config_hash} != {preprocess_config_hash}")
    if sf.feature_set_version != feature_set_version:
        problems.append(f"feature set version {sf.feature_set_version} != {feature_set_version}")
    if features_config_hash and sf.features_config_hash != features_config_hash:
        problems.append(f"features config hash {sf.features_config_hash} != {features_config_hash}")
    if problems:
        raise FeatureArtifactError(f"feature artifact of {sf.subject_id} is incompatible: " + "; ".join(problems))


# ---- tables and scaling ------------------------------------------------------------------------------
def subject_table(features: Iterable[SubjectFeatures], groups: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per subject: mean over epochs of the flat features (for the classical baselines)."""
    rows, names = [], None
    for sf in features:
        if names is None:
            names = sf.flat_names
        elif names != sf.flat_names:
            raise FeatureArtifactError(f"{sf.subject_id}: flat feature names differ from the first subject")
        row = {"subject_id": sf.subject_id, "n_epochs": sf.n_epochs, "synthetic": sf.synthetic}
        if groups is not None:
            row["group"] = groups.get(sf.subject_id, "")
        row.update(dict(zip(names, sf.flat.mean(axis=0).tolist())))
        rows.append(row)
    return pd.DataFrame(rows)


@dataclass
class FeatureScaler:
    """Z-score standardiser that can only be fitted on an explicit set of training subjects."""
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    fitted_on_subjects: list[str] = field(default_factory=list)
    n_features: int = 0

    def fit(self, x: np.ndarray, subject_ids: list[str], train_subjects: Iterable[str]) -> FeatureScaler:
        allowed = set(train_subjects)
        offenders = sorted(set(subject_ids) - allowed)
        if offenders:
            raise FeatureArtifactError(f"scaler fit refused: subjects {offenders} are not in the training set "
                                       "(fitting on validation/test data is leakage)")
        if len(subject_ids) != x.shape[0]:
            raise ValueError("subject_ids must have one entry per row of x")
        self.mean = x.mean(axis=0)
        self.std = np.where(x.std(axis=0) > 1e-12, x.std(axis=0), 1.0)
        self.fitted_on_subjects = sorted(set(subject_ids))
        self.n_features = int(x.shape[-1])
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise FeatureArtifactError("scaler is not fitted")
        if x.shape[-1] != self.n_features:
            raise FeatureArtifactError(f"scaler expects {self.n_features} features, got {x.shape[-1]}")
        return ((x - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {"mean": None if self.mean is None else self.mean.tolist(),
                "std": None if self.std is None else self.std.tolist(),
                "fitted_on_subjects": self.fitted_on_subjects, "n_features": self.n_features}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FeatureScaler:
        return cls(mean=None if d["mean"] is None else np.asarray(d["mean"], np.float32),
                   std=None if d["std"] is None else np.asarray(d["std"], np.float32),
                   fitted_on_subjects=list(d["fitted_on_subjects"]), n_features=int(d["n_features"]))


# ---- cohort ------------------------------------------------------------------------------------------
def _features_current(fp: Path, processed: Path, features_hash: str) -> bool:
    """True if ``fp`` was extracted from ``processed`` (unchanged since) with this feature configuration."""
    try:
        if fp.stat().st_mtime < processed.stat().st_mtime:
            return False
        with np.load(fp, allow_pickle=False) as z:
            h = json.loads(str(z["header"]))
    except (OSError, ValueError, KeyError):
        return False
    return (h.get("file_version") == FEATURE_FILE_VERSION and h.get("features_config_hash") == features_hash
            and h.get("feature_set_version") == FEATURE_SET_VERSION and Path(h.get("processed_path", "")).name == processed.name)


def extract_cohort_features(processed_dir: str | Path, cfg: ProjectConfig, montage: Montage, out_dir: str | Path,
                            groups: dict[str, str] | None = None, *, resume: bool = False) -> pd.DataFrame:
    """Extract every ``*.npz`` in ``processed_dir``; write ``features/<sid>_features.npz`` and an index.
    ``resume``: a feature file newer than its processed file and made with this configuration is loaded, not redone."""
    pdir, out = Path(processed_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    feats: list[SubjectFeatures] = []
    fhash = cfg.features_hash_for(montage)
    for p in sorted(pdir.glob("*.npz")):
        t0 = time.perf_counter()
        cached = out / f"{p.stem}_features.npz"
        try:
            if resume and _features_current(cached, p, fhash):
                sf, fp = load_subject_features(cached), cached
            else:
                sf = extract_subject_features(p, cfg, montage)
                fp = save_subject_features(sf, out / f"{sf.subject_id}_features.npz")
        except FeatureArtifactError as exc:
            logger.error("skipping %s: %s", p.name, exc)
            rows.append({"subject_id": p.stem, "status": "failed", "reason": str(exc), "path": ""})
            continue
        feats.append(sf)
        rows.append({"subject_id": sf.subject_id, "status": "ok", "reason": "", "group": (groups or {}).get(sf.subject_id, ""),
                     "n_epochs": sf.n_epochs, "n_node_features": sf.node.shape[-1], "n_flat": sf.flat.shape[-1],
                     "n_bands": len(sf.band_names), "path": str(fp.relative_to(out)), "synthetic": sf.synthetic,
                     "seconds": round(time.perf_counter() - t0, 2)})
    index = pd.DataFrame(rows)
    index.to_csv(out / "features_index.csv", index=False)
    ok = index[index["status"] == "ok"]
    summary = {"n_subjects": int(len(index)), "n_ok": int(len(ok)), "n_failed": int((index["status"] != "ok").sum()),
               "families": list(cfg.features.families_enabled), "connectivity_measure": cfg.features.connectivity.measure,
               "graph": cfg.features.graph.model_dump(), "feature_set_version": FEATURE_SET_VERSION,
               "features_config_hash": cfg.features_hash_for(montage), "montage": montage.name,
               "channel_hash": montage.channel_hash,
               "node_names": feats[0].node_names if feats else [], "n_flat": int(ok["n_flat"].iloc[0]) if len(ok) else 0,
               "seconds_per_subject_mean": float(ok["seconds"].mean()) if len(ok) else 0.0,
               "total_time_s": round(time.perf_counter() - t_start, 1),
               "synthetic": bool(ok["synthetic"].all()) if len(ok) else None}
    (out / "features_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if feats:
        subject_table(feats, groups).to_csv(out / "subject_table.csv", index=False)
    logger.info("features: %d ok, %d failed, %.1f s (%.1f s/subject)", summary["n_ok"], summary["n_failed"],
                summary["total_time_s"], summary["seconds_per_subject_mean"])
    return index
