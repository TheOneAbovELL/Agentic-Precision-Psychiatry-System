"""WU-09: ICA artifact removal with an explicit, logged decision rule.

Plain-language note: ICA (independent component analysis) un-mixes the recording into components
that are as statistically independent as possible. Eye blinks, eye movements, heartbeat and muscle
tend to land in their own components, which can then be subtracted from the data. The danger is
removing brain activity by mistake, so here nothing is removed without a written reason, the number
removed is capped, and every component's verdict is logged.

The rule (all thresholds from ``preprocess.ica``):

1. ICA is **fitted** on a copy high-passed at ``fit_highpass_hz`` (~1 Hz; slow drifts ruin ICA) with
   ``n_components`` = data rank (rank = channels − interpolated channels − 1 for an average reference),
   and **applied** to the data we actually keep. For long recordings the fit uses every k-th sample, with k
   chosen so that at most ``max_fit_samples`` samples are used (``decim`` is the minimum k). ICA needs
   roughly 20-30 x components² samples (a common EEGLAB rule of thumb); 40 000 samples cover 32 channels
   with a margin, and the fit time no longer grows with recording length (WU-41 benchmark).
2. A component is flagged **eye** if |corr| between its time course and an EOG reference is
   ≥ ``eog_corr_threshold``. The reference is the **recorded EOG** when the file has it (``eog_source: auto``
   or ``recorded``; EOG channels or bipolar derivations such as VEOG = VPVA - VNVB, filtered like the EEG; the
   largest |corr| over them counts), otherwise a frontal proxy (mean of the ``Fp*`` channels, or
   ``eog_proxy_channels``). Which one was used is logged.
3. If ``mne-icalabel`` is importable and ``icalabel_reject_labels`` is set, ICLabel gives a second
   opinion: a component whose label is in that list with probability ≥ ``icalabel_min_probability``
   is flagged too. If ICLabel is unavailable this is logged loudly and the rule falls back to 2 only.
4. Flagged components are removed in order of evidence strength up to ``max_components_removed``;
   anything beyond the cap is logged as ``kept (cap)``.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import mne
import numpy as np

from qeeg_pipeline.config.schema import IcaConfig
from qeeg_pipeline.preprocessing.base import PreprocessingError, StepLog

logger = logging.getLogger(__name__)


@dataclass
class ComponentDecision:
    index: int
    eog_corr: float
    iclabel: str | None
    iclabel_prob: float | None
    explained_var_ratio: float
    flagged_by: list[str]
    removed: bool
    reason: str


@dataclass
class IcaDecisionLog:
    method: str
    n_components: int
    rank_estimate: int
    fit_highpass_hz: float
    eog_proxy: list[str]
    iclabel_available: bool
    decisions: list[ComponentDecision] = field(default_factory=list)
    eog_source: str = "proxy"            # recorded | proxy | none

    @property
    def removed(self) -> list[int]:
        return [d.index for d in self.decisions if d.removed]

    def to_dict(self) -> dict[str, Any]:
        return {**{k: v for k, v in asdict(self).items() if k != "decisions"},
                "removed": self.removed, "decisions": [asdict(d) for d in self.decisions]}


def estimate_rank(raw: mne.io.BaseRaw, n_interpolated: int, average_reference: bool) -> int:
    """Rank of the EEG data: numerical SVD rank, capped by the known linear dependencies."""
    x = raw.get_data(picks="eeg")
    x = x - x.mean(axis=1, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False)
    svd_rank = int((s > s[0] * 1e-6).sum())
    known = x.shape[0] - n_interpolated - (1 if average_reference else 0)
    return max(1, min(svd_rank, known))


def eog_proxy_names(raw: mne.io.BaseRaw, cfg: IcaConfig) -> list[str]:
    """Channels averaged into the EOG proxy; EMPTY (rule disabled, logged) if none exist."""
    if cfg.eog_proxy_channels:
        names = [c for c in cfg.eog_proxy_channels if c in raw.ch_names]
    else:
        names = [c for c in raw.ch_names if c.upper().startswith("FP")]
    if not names:
        logger.warning("no Fp/EOG proxy channel in this montage: the EOG-correlation rule is DISABLED "
                       "(set ica.eog_proxy_channels to use another channel)")
    return names


def _iclabel(raw_fit: mne.io.BaseRaw, ica: mne.preprocessing.ICA) -> tuple[list[str], np.ndarray] | None:
    try:
        from mne_icalabel import label_components
    except ImportError:
        logger.warning("mne-icalabel not installed: ICA decisions use the EOG-correlation rule only")
        return None
    try:
        res = label_components(raw_fit, ica, method="iclabel")
    except Exception as exc:  # noqa: BLE001 - optional dependency problems must be loud, not fatal
        logger.warning("ICLabel failed (%s): decisions use the EOG-correlation rule only", exc)
        return None
    return list(res["labels"]), np.asarray(res["y_pred_proba"])


def effective_decim(n_times: int, cfg: IcaConfig) -> int:
    """``decim``, raised if needed so the fit uses at most ``max_fit_samples`` samples."""
    k = int(cfg.decim or 1)
    if cfg.max_fit_samples:
        k = max(k, -(-n_times // int(cfg.max_fit_samples)))    # ceil division
    return k


def explained_variance_per_component(ica: mne.preprocessing.ICA, raw_fit: mne.io.BaseRaw, decim: int) -> list[float]:
    """Explained-variance ratio of each component, estimated on the fit samples (every ``decim``-th sample)
    instead of one full-length MNE call per component; same definition as MNE's
    ``get_explained_variance_ratio``."""
    if decim <= 1:
        sub = raw_fit
    else:
        data = raw_fit.get_data()[:, ::decim]
        info = mne.create_info(raw_fit.ch_names, raw_fit.info["sfreq"] / decim, ch_types="eeg")
        sub = mne.io.RawArray(data, info, verbose="ERROR")
    out = []
    for i in range(int(ica.n_components_)):
        try:
            out.append(float(ica.get_explained_variance_ratio(sub, components=[i], ch_type="eeg")["eeg"]))
        except Exception as exc:  # noqa: BLE001
            logger.warning("explained variance for component %d unavailable (%s)", i, exc)
            out.append(float("nan"))
    return out


def eog_reference(raw_fit: mne.io.BaseRaw, cfg: IcaConfig, eog: mne.io.BaseRaw | None,
                  ) -> tuple[str, list[str], np.ndarray | None]:
    """``(source, names, signals (k, times))`` the EOG rule correlates components with (rule 2 of the module)."""
    if eog is not None and cfg.eog_source in ("auto", "recorded"):
        if eog.n_times != raw_fit.n_times:
            raise PreprocessingError(f"recorded EOG has {eog.n_times} samples, EEG {raw_fit.n_times}")
        e = eog.copy().load_data()
        if cfg.fit_highpass_hz > 0:
            e.filter(cfg.fit_highpass_hz, None, verbose="ERROR")
        return "recorded", list(e.ch_names), e.get_data()
    if cfg.eog_source == "recorded":
        logger.warning("ica.eog_source=recorded but this recording has no recorded EOG: the EOG rule is DISABLED")
        return "none", [], None
    names = eog_proxy_names(raw_fit, cfg)
    if not names:
        return "none", [], None
    return "proxy", names, raw_fit.get_data(picks=names).mean(axis=0, keepdims=True)


def run_ica(raw: mne.io.BaseRaw, cfg: IcaConfig, *, seed: int, n_interpolated: int = 0,
            average_reference: bool = True, eog: mne.io.BaseRaw | None = None,
            ) -> tuple[mne.io.BaseRaw, StepLog, IcaDecisionLog | None]:
    """Fit ICA on a high-passed copy, decide per component with the logged rule, apply to ``raw``.

    ``eog``: recorded EOG on the same time base as ``raw`` (``data.loader.eog_signals`` after the same filtering)."""
    if not cfg.enabled:
        log = StepLog("ica", params={"enabled": False}, details={"skipped": True})
        return raw.copy(), log, None

    raw_fit = raw.copy().load_data()
    if cfg.fit_highpass_hz > 0:
        raw_fit.filter(cfg.fit_highpass_hz, None, verbose="ERROR")
    rank = estimate_rank(raw_fit, n_interpolated, average_reference)
    if cfg.n_components is None:
        n_comp: int | float = rank
    elif isinstance(cfg.n_components, int):
        n_comp = min(cfg.n_components, rank)
    else:
        n_comp = cfg.n_components  # fraction of variance
    # extended-infomax-equivalent decompositions are what ICLabel was trained on
    fit_params = {"extended": True} if cfg.method == "infomax" else (
        {"ortho": False, "extended": True} if cfg.method == "picard" else None)
    ica = mne.preprocessing.ICA(n_components=n_comp, method=cfg.method, random_state=seed,
                                max_iter=cfg.max_iter, fit_params=fit_params, verbose="ERROR")
    decim = effective_decim(raw_fit.n_times, cfg)
    try:
        ica.fit(raw_fit, decim=decim if decim > 1 else None, verbose="ERROR")
    except Exception as exc:  # noqa: BLE001
        raise PreprocessingError(f"ICA fit failed ({type(exc).__name__}: {exc})") from exc
    n_fitted = int(ica.n_components_)

    # evidence 1: correlation with the recorded EOG, or the frontal proxy
    eog_source, proxy_names, ref = eog_reference(raw_fit, cfg, eog)
    sources = ica.get_sources(raw_fit).get_data()
    if ref is not None:
        eog_corr = np.nan_to_num(np.array([max(abs(np.corrcoef(s, r)[0, 1]) for r in ref) for s in sources]))
    else:
        eog_corr = np.zeros(n_fitted)
    eog_rule_active = ref is not None and cfg.eog_corr_threshold is not None
    if not eog_rule_active and not cfg.icalabel_reject_labels:
        logger.warning("ICA has no active removal criterion (EOG rule inactive, no ICLabel labels): "
                       "components are fitted but nothing can be removed")

    # evidence 2: ICLabel (optional)
    labels: list[str | None] = [None] * n_fitted
    probs: list[float | None] = [None] * n_fitted
    icl = _iclabel(raw_fit, ica) if cfg.icalabel_reject_labels else None
    if icl is not None:
        labels, probs = list(icl[0]), [float(p) for p in icl[1]]

    # explained variance per component (for the log), estimated on the fit samples
    var = ica.get_explained_variance_ratio(raw_fit, components=list(range(n_fitted)), ch_type="eeg") \
        if n_fitted else {}
    per_comp = explained_variance_per_component(ica, raw_fit, decim)

    # the rule
    candidates: list[tuple[float, int, list[str]]] = []
    for i in range(n_fitted):
        flags: list[str] = []
        score = 0.0
        if eog_rule_active and cfg.eog_corr_threshold is not None and eog_corr[i] >= cfg.eog_corr_threshold:
            flags.append(f"eog_corr={eog_corr[i]:.2f}>={cfg.eog_corr_threshold}")
            score = max(score, eog_corr[i])
        p_i = probs[i]
        need = cfg.icalabel_class_min_probability.get(str(labels[i]), cfg.icalabel_min_probability or 0.0)
        if (icl is not None and labels[i] in (cfg.icalabel_reject_labels or [])
                and p_i is not None and p_i >= need):
            flags.append(f"iclabel={labels[i]}({p_i:.2f}>={need})")
            score = max(score, float(p_i))
        if flags:
            candidates.append((score, i, flags))
    candidates.sort(key=lambda t: (-t[0], t[1]))
    cap = cfg.max_components_removed if cfg.max_components_removed is not None else n_fitted
    remove = {i for _, i, _ in candidates[:cap]}
    capped = {i for _, i, _ in candidates[cap:]}
    flagged_by = {i: f for _, i, f in candidates}

    dec_log = IcaDecisionLog(method=cfg.method, n_components=n_fitted, rank_estimate=rank,
                             fit_highpass_hz=cfg.fit_highpass_hz, eog_proxy=proxy_names,
                             iclabel_available=icl is not None, eog_source=eog_source)
    for i in range(n_fitted):
        if i in remove:
            reason = "removed: " + "; ".join(flagged_by[i])
        elif i in capped:
            reason = "kept (cap max_components_removed reached): " + "; ".join(flagged_by[i])
        else:
            reason = "kept: no criterion met"
        dec_log.decisions.append(ComponentDecision(
            index=i, eog_corr=float(eog_corr[i]), iclabel=labels[i], iclabel_prob=probs[i],
            explained_var_ratio=per_comp[i], flagged_by=flagged_by.get(i, []), removed=i in remove, reason=reason))

    out = ica.apply(raw.copy().load_data(), exclude=sorted(remove), verbose="ERROR")
    log = StepLog(
        step="ica",
        params={"enabled": True, "method": cfg.method, "n_components_cfg": cfg.n_components,
                "fit_highpass_hz": cfg.fit_highpass_hz, "decim": cfg.decim, "max_fit_samples": cfg.max_fit_samples,
                "max_iter": cfg.max_iter,
                "eog_corr_threshold": cfg.eog_corr_threshold, "eog_source_cfg": cfg.eog_source,
                "icalabel_reject_labels": cfg.icalabel_reject_labels,
                "icalabel_min_probability": cfg.icalabel_min_probability,
                "icalabel_class_min_probability": cfg.icalabel_class_min_probability,
                "max_components_removed": cfg.max_components_removed, "seed": seed},
        details={"n_components_fitted": n_fitted, "rank_estimate": rank, "n_interpolated": n_interpolated,
                 "decim_effective": decim, "fit_samples": -(-raw_fit.n_times // decim), "n_iter": getattr(ica, "n_iter_", None),
                 "average_reference": average_reference, "removed": sorted(remove),
                 "n_removed": len(remove), "n_flagged": len(candidates), "iclabel_available": icl is not None,
                 "eog_proxy": proxy_names, "eog_source": eog_source,
                 "total_explained_var": float(var.get("eeg", float("nan"))) if var else None},
    )
    logger.info("ICA (%s, %d comps, rank %d): removed %s of %d flagged%s", cfg.method, n_fitted, rank,
                sorted(remove), len(candidates), "" if icl is not None else " [ICLabel unavailable]")
    return out, log, dec_log
