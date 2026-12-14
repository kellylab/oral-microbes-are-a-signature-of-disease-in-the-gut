"""Check release integrity and replay external validation from grouped counts."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

root = Path(__file__).resolve().parent
for line in (root/"SHA256SUMS").read_text().splitlines():
    expected, name = line.split("  ", 1)
    if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
        raise ValueError(name)
if "--inputs" in sys.argv:
    for name, expected in json.loads((root/"inputs.json").read_text()).items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
            raise ValueError(name)
ref = root/"reference"
models = json.loads((ref/"frozen_models.json").read_text())
totals = pd.read_csv(ref/"frozen_indicators.csv").indicator_group.value_counts()
metrics = pd.read_csv(ref/"external_validation_metrics.csv").set_index(["cohort","method"])
for cohort, data in pd.read_csv(ref/"counts.csv").groupby("cohort"):
    features = pd.DataFrame({"health_fraction": data.health / totals.health_fraction,
                             "disease_fraction": data.disease / totals.disease_fraction})
    scores = {"indicator_contrast": features.disease_fraction - features.health_fraction}
    for method, model in models.items():
        scores[method] = expit(features[model["features"]] @ model["coefficients"] + model["intercept"])
    for method, score in scores.items():
        expected = metrics.loc[cohort, method]
        value = roc_auc_score(data.case, score, sample_weight=data.frequency)
        np.testing.assert_allclose(value, expected.auroc, atol=1e-12, rtol=0)
        print(cohort, method, f"{value:.6f}")

from selection import summarize_aucs

studies = pd.read_csv(ref/"studies.csv")
metadata = pd.DataFrame({"study_name": studies.study.repeat(studies.cases + studies.controls)})
weighted = root/"figures/taxonomic_weighted"
scores = summarize_aucs(pd.read_csv(weighted/"auc_histogram.csv", index_col=0), metadata)
selected = scores.loc[scores.p_value < .01, "weighted_auc"]
saved = pd.read_csv(weighted/"healthy-ultracore.csv", index_col=0).iloc[:, 0]
pd.testing.assert_series_equal(selected.sort_index(), saved.sort_index(), check_names=False, atol=1e-10, rtol=0)
print("Reproduced", len(selected), "indicator taxa and weighted scores")
