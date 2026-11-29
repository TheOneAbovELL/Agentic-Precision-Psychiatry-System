"""Re-create the six-group (k = 6) solution of the ICMR subtype discovery for the thesis, with the project's own code.

Only group-level numbers are written (no participant identifiers). The development-set sizes are checked against the
sizes recorded by the original discovery run, so the thesis cannot report a different split from the one that was tested.
"""
import json

import numpy as np
import pandas as pd

from qeeg_pipeline.config import load_config
from qeeg_pipeline.paths import REPO_ROOT
from qeeg_pipeline.training.clustering import assign, centroids, ward_clusters, zscores
from qeeg_pipeline.training.subtypes import META_COLUMNS, describe_clusters, split_test

K = 6
cfg = load_config(profile="ds_icmr")
proc = cfg.resolve(cfg.data.processed_dir) / "ds_icmr"
table = pd.read_csv(proc / "features" / "subject_table.csv")
cols = [c for c in table.columns if c not in META_COLUMNS and pd.api.types.is_numeric_dtype(table[c])]
x = table[cols].replace([np.inf, -np.inf], np.nan)
keep = [c for c in cols if x[c].notna().all() and x[c].std() > 1e-12]
ids = table["subject_id"].astype(str).tolist()
dev, test = split_test(ids, cfg.train.split.test_fraction or 0.25, cfg.train.random_seed)

# development participants keep their own cluster from the tree (what the discovery run recorded); held-out participants,
# who took no part in the clustering, are assigned to the nearest development centroid
indexed = table.assign(subject_id=ids).set_index("subject_id")
z_fit, mu_fit, sd_fit = zscores(indexed.loc[dev, keep].to_numpy(float), indexed.loc[dev, keep].to_numpy(float))
tree_ids = ward_clusters(z_fit, K)
test_ids = assign((indexed.loc[test, keep].to_numpy(float) - mu_fit) / sd_fit, centroids(z_fit, tree_ids, K))
labels = pd.concat([pd.Series([f"cluster_{i}" for i in tree_ids], index=dev),
                    pd.Series([f"cluster_{i}" for i in test_ids], index=test)]).loc[ids]
dev_sizes = [int((labels.loc[dev] == f"cluster_{i}").sum()) for i in range(K)]
recorded = json.loads((proc / "subtypes" / "discovery.json").read_text(encoding="utf-8"))
sol = next(s for s in recorded["solutions"] if s["k"] == K)
assert dev_sizes == sol["cluster_sizes"], (dev_sizes, sol["cluster_sizes"])

t = table.assign(subject_id=ids).set_index("subject_id")
features = describe_clusters(table.assign(subject_id=ids), labels, keep, dev, top=3)

# mean relative band power per group (average over cortical regions)
bands = list(cfg.features.bands_hz)
band_means = {}
for i in range(K):
    members = labels[labels == f"cluster_{i}"].index
    band_means[i] = {b: float(t.loc[members, [c for c in keep if c.endswith(f"__rel_{b}")]].to_numpy().mean()) for b in bands}

# two-dimensional view (principal components of the development z-scores) for a scatter figure: coordinates only
z_dev, mu, sd = zscores(t.loc[dev, keep].to_numpy(float), t.loc[dev, keep].to_numpy(float))
z_all = (t.loc[ids, keep].to_numpy(float) - mu) / sd
_, s, vt = np.linalg.svd(z_dev, full_matrices=False)
xy = z_all @ vt[:2].T
explained = (s[:2] ** 2 / (s ** 2).sum()).tolist()

# recording-quality check per group
qc = pd.read_csv(proc / "qc_summary.csv").set_index("subject_id")
rej = {i: float((qc.loc[labels[labels == f"cluster_{i}"].index, "epochs_dropped"]
                 / qc.loc[labels[labels == f"cluster_{i}"].index, "epochs_total"]).median()) for i in range(K)}

out = {"k": K, "silhouette": sol["silhouette"], "null_mean": sol["silhouette_null_mean"], "p_null": sol["p_null"],
       "split_half_r": sol["split_half_r"], "n_dev": len(dev), "n_test": len(test), "n_features": len(keep),
       "dev_sizes": dev_sizes,
       "test_sizes": [int((labels.loc[test] == f"cluster_{i}").sum()) for i in range(K)],
       "all_sizes": [int((labels == f"cluster_{i}").sum()) for i in range(K)],
       "features": features, "band_means": band_means, "rejected_share_median": rej, "explained": explained,
       "points": [[round(float(a), 3), round(float(b), 3), int(labels.loc[i].split("_")[1]), i in set(test)]
                  for (a, b), i in zip(xy, ids, strict=True)]}
dest = REPO_ROOT / "thesis" / "data"
dest.mkdir(parents=True, exist_ok=True)
(dest / "six_groups.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print({k: out[k] for k in ("dev_sizes", "test_sizes", "all_sizes", "silhouette", "p_null", "split_half_r", "rejected_share_median", "explained")})
for key, v in features.items():
    print(key, v)
for k, v in band_means.items():
    print(k, {b: round(100 * x, 1) for b, x in v.items()})
