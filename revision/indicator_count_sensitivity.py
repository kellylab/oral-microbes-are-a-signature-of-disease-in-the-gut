"""Nested indicator panels ranked within direction using discovery data only."""
from external_validation import ROOT, fractions
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

out = ROOT / "revision/validation_results"
rank = pd.read_csv(ROOT / "figures/taxonomic_weighted/healthy-ultracore.csv", index_col=0).iloc[:, 0]
health = rank[rank > .5].sort_values(ascending=False, kind="stable")
disease = rank[rank < .5].sort_values(kind="stable")
train = pd.read_csv(out / "discovery_sample_manifest.csv", index_col=0)
discovery = pd.read_csv(ROOT / "datasets/all_taxonomic.zip", index_col=0).loc[rank.index, train.index]
cohorts = {}
for cohort, path, skip in [
    ("Graves", "scripts/graves/graves_merged_metaphlan_04282023.txt", 1),
    ("SCD", "scripts/sicklecell/annotations.txt", 0),
]:
    saved = pd.read_csv(out / f"{cohort.lower()}_predictions.csv", index_col=0)
    profile = pd.read_csv(ROOT / path, sep="\t", index_col=0, skiprows=skip)
    profile.columns = profile.columns.str.split(".").str[0]
    cohorts[cohort] = saved, profile.loc[:, saved.index]

rows = []
for total in [25, 50, 75, 100]:
    n = round(total * len(health) / len(rank))
    panel = {"health_fraction": health.index[:n], "disease_fraction": disease.index[:total-n]}
    model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(fractions(discovery, panel), train.case)
    for cohort, (saved, profile) in cohorts.items():
        score = model.predict_proba(fractions(profile, panel))[:, 1]
        if total == 100:
            np.testing.assert_allclose(score, saved.combined_model, atol=1e-6)
        rows.append((total, n, total-n, cohort, roc_auc_score(saved.case, score)))
results = pd.DataFrame(rows, columns=["total", "health", "disease", "cohort", "AUROC"])
results.to_csv(out / "indicator_count_sensitivity.csv", index=False)
fig, ax = plt.subplots(figsize=(5.6, 3.3), layout="constrained")
for cohort, group in results.groupby("cohort"):
    ax.plot(group.total, group.AUROC, marker="o", label=cohort)
ax.set(xlabel="Number of indicator taxa", ylabel="External validation AUROC",
       xticks=[25, 50, 75, 100], ylim=(.45, 1))
ax.axhline(.5, color="gray", linewidth=.8, linestyle="--")
ax.legend(frameon=False)
fig.savefig(ROOT / "manuscript/figures/indicator_count_sensitivity.pdf")
print(results.to_string(index=False))
