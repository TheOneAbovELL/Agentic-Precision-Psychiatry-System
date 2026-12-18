"""Simulators for testing the biotype machinery before any real data exists (gate G0 and the power analysis).

Two levels:

* ``simulate_region_epochs`` - region time courses with a PLANTED, lagged coupling between chosen regions in one band. Used to
  show that the circuit score actually recovers a known effect (a score that cannot find a planted effect cannot be trusted
  on real data).
* ``simulate_profile_cohort`` - circuit z-score profiles for patients of the six biotypes and healthy controls at several
  sites with site shifts, at the paper's relative prevalence. Used for the sample-size study and for testing the assignment,
  harmonisation and validation code. It assumes the biotypes look like their defining sign pattern; it says what sample sizes
  and noise levels can reveal such structure, not that real biotypes look like this.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from qeeg_pipeline.circuits.protocol import Protocol


def simulate_region_epochs(
    n_epochs: int,
    n_regions: int,
    sfreq: float,
    coupling: dict[tuple[int, int], float],
    band: tuple[float, float],
    *,
    epoch_s: float = 2.0,
    lag_ms: float = 12.0,
    seed: int = 0,
) -> np.ndarray:
    """``(epochs, regions, times)``. Each region has independent 1/f-like noise; for every pair in ``coupling`` a band-limited
    source drives region ``j`` with a ``lag_ms`` delay behind region ``i`` at the given strength (0 to 1). A non-zero lag is what
    phase-lag measures detect and zero-lag mixing is not."""
    rng = np.random.default_rng(seed)
    n_t = int(round(epoch_s * sfreq))
    pad = int(round(sfreq))  # extra samples to filter and shift without edge effects
    total = n_t + 2 * pad
    freqs = np.fft.rfftfreq(total, 1 / sfreq)
    amp = 1.0 / np.maximum(freqs, 1.0)
    out = np.empty((n_epochs, n_regions, n_t))
    sos = butter(4, list(band), btype="band", fs=sfreq, output="sos")
    lag = int(round(lag_ms / 1000 * sfreq))
    for e in range(n_epochs):
        base = np.fft.irfft(
            (rng.normal(size=(n_regions, len(freqs))) + 1j * rng.normal(size=(n_regions, len(freqs)))) * amp, total, axis=-1
        )
        base /= base.std(axis=-1, keepdims=True)
        x = base.copy()
        for (i, j), g in coupling.items():
            src = sosfiltfilt(sos, rng.normal(size=total))
            src /= src.std()
            x[i] += 1.5 * g * src
            x[j] += 1.5 * g * np.roll(src, lag)
        out[e] = x[:, pad : pad + n_t]
    return out


def simulate_profile_cohort(
    protocol: Protocol,
    n_patients: int = 400,
    n_controls: int = 60,
    sites: tuple[str, ...] = ("A", "B"),
    *,
    effect_sd: float = 0.9,
    noise_sd: float = 1.0,
    site_shift_sd: float = 0.4,
    site_scale_sd: float = 0.15,
    measured: tuple[str, ...] | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """A cohort of circuit raw scores. Columns: site, group (control/patient), true_biotype, then one raw score per measured
    circuit. Patients follow the paper's biotype proportions; a patient's defining circuits are shifted by +/- ``effect_sd``
    (in control-sd units), the rest are noise. Each site adds a shift and a scale to every circuit."""
    rng = np.random.default_rng(seed)
    circuits = list(measured) if measured is not None else [c for c, v in protocol.circuits.items() if v.evidence != "unmeasurable"]
    ids = list(protocol.biotypes)
    weights = np.array([protocol.biotypes[b].n_in_paper for b in ids], float)
    weights /= weights.sum()
    site_effect = {s: (rng.normal(0, site_shift_sd, len(circuits)), np.exp(rng.normal(0, site_scale_sd, len(circuits)))) for s in sites}
    rows = []
    for k in range(n_patients + n_controls):
        site = sites[k % len(sites)]
        control = k >= n_patients
        bid = "control" if control else str(rng.choice(ids, p=weights))
        z = rng.normal(0, noise_sd, len(circuits))
        if not control:
            for c, d in protocol.biotypes[bid].defining.items():
                if c in circuits:
                    z[circuits.index(c)] += d * effect_sd
        shift, scale = site_effect[site]
        rows.append(
            {
                "site": site,
                "group": "control" if control else "patient",
                "true_biotype": bid,
                **dict(zip(circuits, z * scale + shift, strict=True)),
            }
        )
    df = pd.DataFrame(rows)
    df.index = [f"S{i:04d}" for i in range(len(df))]
    return df
