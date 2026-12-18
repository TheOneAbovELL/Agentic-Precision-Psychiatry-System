"""The evidence table and the coverage of each dataset: what the protocol can say about each biotype.

``evidence_table`` is what the application, the report and the thesis show next to a biotype: which circuits define it, how
each is measured in EEG, the evidence level, and what is not measured. ``dataset_coverage`` states, for one dataset, which
circuits it can supply (resting EEG, the MODMA task blocks, nothing for Go/NoGo).
"""

from __future__ import annotations

from typing import Any

from qeeg_pipeline.circuits.protocol import Protocol

# what each dataset can supply, from the dataset papers (checked 2026-12-16 to 2026-12-18); verified again at intake
DATASET_CIRCUITS: dict[str, dict[str, Any]] = {
    "modma": {
        "resting": True,
        "task_blocks": ["fear", "sad", "happy"],
        "circuits": ["D", "S", "A", "NS", "NT", "P"],
        "note": "128-channel EGI net, 250 Hz, Cz reference; resting 5 min eyes closed; dot-probe in three emotion blocks",
    },
    "tdbrain": {
        "resting": True,
        "task_blocks": [],
        "circuits": ["D", "S", "A"],
        "note": "26 channels, 500 Hz, mastoid reference; resting eyes open and eyes closed; task EEG not in the public release",
    },
    "icmr": {
        "resting": True,
        "task_blocks": [],
        "circuits": ["D", "S", "A"],
        "note": "31 channels, 1000 Hz, Cz reference; resting only; no controls and no clinical scales",
    },
}


def circuit_table(protocol: Protocol) -> list[dict[str, Any]]:
    return [
        {
            "circuit": cid,
            "name": c.name,
            "kind": c.kind,
            "evidence": c.evidence,
            "n_fmri_measures": len(c.fmri_features),
            "fmri_regions": c.fmri_regions,
            "eeg_measure": c.measure or "resting network connectivity",
            "deviation": c.deviations or c.reason,
        }
        for cid, c in protocol.circuits.items()
    ]


def evidence_table(protocol: Protocol, dataset: str | None = None, *, use_proxy: bool = False) -> list[dict[str, Any]]:
    """One row per biotype. With ``dataset`` the row also says which defining circuits that dataset can measure."""
    available = set(DATASET_CIRCUITS[dataset]["circuits"]) if dataset else None
    rows = []
    for bid, b in protocol.biotypes.items():
        skip = set(protocol.assignment.get("intact_excludes", []))
        need = list(b.defining) or [c for c in protocol.circuit_ids if c not in skip]
        row = {
            "biotype": bid,
            "label": b.label,
            "n_in_paper": b.n_in_paper,
            "defining": b.defining,
            "evidence": protocol.biotype_evidence(bid, use_proxy=use_proxy),
            "circuit_evidence": {c: protocol.circuit_evidence(c, use_proxy=use_proxy) for c in need},
        }
        if available is not None:
            missing = [c for c in need if c not in available]
            row.update({"measurable_circuits": [c for c in need if c in available], "not_measured": missing, "identifiable": not missing})
        rows.append(row)
    return rows


def summary(protocol: Protocol) -> dict[str, Any]:
    """Everything the interface needs about the protocol in one JSON-able object."""
    return {
        "protocol_version": protocol.protocol_version,
        "protocol_sha": protocol.sha,
        "frozen_on": protocol.frozen_on,
        "claim_limits": protocol.claim_limits,
        "evidence_levels": protocol.evidence_levels,
        "threshold_sd": protocol.threshold,
        "circuits": circuit_table(protocol),
        "biotypes": evidence_table(protocol),
        "datasets": DATASET_CIRCUITS,
        "labels_of_result": protocol.labels_of_result,
    }
