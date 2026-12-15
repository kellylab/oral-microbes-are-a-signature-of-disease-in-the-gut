"""Validate a discovery-trained model on Graves and SCD without external refitting.

Uses Table 1 study identifiers and recovered discovery profiles; all results retain
input hashes and sample manifests. Does not reconstruct the original software
environment or assert that taxonomic profiler versions are harmonized.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]


def load_exclusions():
    exclusions = pd.read_csv(ROOT / "revision/validation_exclusions.csv", keep_default_na=False)
    if exclusions.duplicated(["cohort", "sample_id"]).any():
        raise ValueError("Duplicate validation exclusion")
    if not exclusions.cohort.isin(["SCD", "Graves"]).all():
        raise ValueError("Unknown exclusion cohort")
    return exclusions


def fractions(profiles, indicators):
    if profiles.index.has_duplicates or profiles.columns.has_duplicates:
        raise ValueError("Duplicate profile identifiers")
    if not np.isfinite(profiles.to_numpy()).all() or (profiles < 0).any().any():
        raise ValueError("Nonfinite or negative profile abundance")
    values = {}
    for label, taxa in indicators.items():
        # Taxa absent from a profile matrix are treated as not detected, as in
        # the historical score code; denominators remain frozen.
        values[label] = (profiles.reindex(taxa, fill_value=0) > 0).mean(axis=0)
    return pd.DataFrame(values)


def bootstrap(y, score, iterations, seed):
    rng = np.random.default_rng(seed)
    cases, controls = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    estimates = np.empty(iterations)
    for i in range(iterations):
        indices = np.concatenate((rng.choice(cases, len(cases)), rng.choice(controls, len(controls))))
        estimates[i] = roc_auc_score(y[indices], score[indices])
    return np.quantile(estimates, [.025, .975])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260928)
    args = parser.parse_args()
    if args.bootstrap_iterations < 100:
        raise ValueError("At least 100 bootstrap iterations required")
    out = ROOT / "revision/validation_results"
    out.mkdir(exist_ok=True)
    inputs = [ROOT / p for p in [
        "datasets/all_taxonomic.zip", "curatedmetagenomicdataloader3/assets/sampleMetadata.csv",
        "manuscript/tables/table1.tex", "figures/taxonomic_weighted/healthy-ultracore.csv",
        "scripts/graves/graves_merged_metaphlan_04282023.txt",
        "scripts/graves/graves_sequence_id_to_cohort.csv", "scripts/sicklecell/annotations.txt",
        "scripts/sicklecell/metadata.csv", "revision/external_validation.py",
        "revision/validation_exclusions.csv",
    ]]
    indicators_raw = pd.read_csv(inputs[3], index_col=0).iloc[:, 0]
    indicators = {"health_fraction": indicators_raw[indicators_raw > .5].index,
                  "disease_fraction": indicators_raw[indicators_raw < .5].index}
    assert tuple(map(len, indicators.values())) == (35, 65)
    pd.DataFrame([(t, label) for label, taxa in indicators.items() for t in taxa],
                 columns=["taxon", "indicator_group"]).to_csv(out / "frozen_indicators.csv", index=False)
    table = inputs[2].read_text().replace(r"\_", "_")
    table_counts = {}
    for line in table.splitlines():
        if "&" in line and re.search(r"_20\d\d", line):
            fields = re.sub(r"\\rev\{([^}]*)\}", r"\1", line).split("&")
            study = fields[0].strip()
            table_counts[study] = (int(fields[2]), int(fields[3]))
    assert len(table_counts) == 38
    metadata = pd.read_csv(inputs[1], keep_default_na=False, low_memory=False)
    metadata.index = metadata.study_name + "_" + metadata.sample_id
    if metadata.index.has_duplicates:
        raise ValueError("Duplicate discovery sample identifiers")
    discovery = pd.read_csv(inputs[0], index_col=0)
    selected = metadata.loc[(metadata.body_site == "stool") & metadata.study_name.isin(table_counts)].copy()
    if not selected.index.isin(discovery.columns).all():
        raise ValueError("Missing discovery samples")
    selected["case"] = (selected.study_condition != "control").astype(int)
    train = fractions(discovery.loc[:, selected.index], indicators)
    y_train = selected.case.to_numpy()
    assert (len(selected), int(y_train.sum()), int((y_train == 0).sum())) == (8204, 4643, 3561)
    selected[["study_name", "sample_id", "subject_id", "study_condition", "case"]].to_csv(out / "discovery_sample_manifest.csv")
    study_rows = []
    for study, group in selected.groupby("study_name"):
        controls, cases = int((group.case == 0).sum()), int(group.case.sum())
        assert len(group) > 10 and controls and cases
        study_rows.append({"study": study, "controls": controls, "cases": cases,
                           "table_controls": table_counts[study][0], "table_cases": table_counts[study][1]})
    pd.DataFrame(study_rows).to_csv(out / "discovery_study_audit.csv", index=False)
    feature_sets = {"combined_model": ["health_fraction", "disease_fraction"],
                    "health_model": ["health_fraction"], "disease_model": ["disease_fraction"]}
    models, saved_models = {}, {}
    for name, features in feature_sets.items():
        model = LogisticRegression(class_weight="balanced", solver="lbfgs", C=1., max_iter=1000,
                                   random_state=args.seed).fit(train[features], y_train)
        if model.n_iter_.max() >= model.max_iter:
            raise ValueError("Logistic regression did not converge")
        models[name] = model
        saved_models[name] = {"features": features, "coefficients": model.coef_[0].tolist(),
                              "intercept": float(model.intercept_[0]), "parameters": model.get_params()}
    (out / "frozen_models.json").write_text(json.dumps(saved_models, indent=2) + "\n")
    external = {}
    exclusions = load_exclusions()
    for cohort, profile_path, label_path, skiprows, case_label in [
        ("Graves", inputs[4], inputs[5], 1, "graves"), ("SCD", inputs[6], inputs[7], 0, "scd")]:
        profile = pd.read_csv(profile_path, sep="\t", index_col=0, skiprows=skiprows).drop(columns="NCBI_tax_id")
        profile.columns = profile.columns.str.split(".").str[0]
        labels = pd.read_csv(label_path, index_col=0).iloc[:, 0]
        if labels.index.has_duplicates or not labels.isin(["control", case_label]).all():
            raise ValueError("Invalid external labels")
        if not labels.index.isin(profile.columns).all():
            raise ValueError("Missing external samples")
        cohort_exclusions = exclusions.loc[exclusions.cohort == cohort]
        hashes = labels.index.map(lambda name: hashlib.sha256(name.encode()).hexdigest())
        if not cohort_exclusions.sample_id.isin(hashes).all():
            raise ValueError("Excluded sample missing from original labels")
        # Preserve archived inputs; apply the explicit revision exclusion manifest.
        original_labels = labels
        labels = labels.loc[~hashes.isin(cohort_exclusions.sample_id)]
        scores = fractions(profile.loc[:, labels.index], indicators)
        scores["case"] = (labels == case_label).astype(int)
        external[cohort] = (scores, {label: list(taxa.difference(profile.index)) for label, taxa in indicators.items()},
                            list(profile.columns.difference(original_labels.index)))
    results = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for cohort_index, (cohort, (scores, missing, unlabeled)) in enumerate(external.items()):
        y = scores.case.to_numpy()
        for name, model in models.items():
            scores[name] = model.predict_proba(scores[feature_sets[name]])[:, 1]
        scores["indicator_contrast"] = scores.disease_fraction - scores.health_fraction
        for method_index, method in enumerate([*models, "indicator_contrast"]):
            pred = scores[method].to_numpy()
            low, high = bootstrap(y, pred, args.bootstrap_iterations, args.seed + cohort_index * 10 + method_index)
            positive = pred >= (0 if method == "indicator_contrast" else .5)
            result = {"cohort": cohort, "method": method, "cases": int(y.sum()), "controls": int((y == 0).sum()),
                      "auroc": roc_auc_score(y, pred), "ci_lower": low, "ci_upper": high,
                      "threshold": 0 if method == "indicator_contrast" else .5,
                      "sensitivity": float(positive[y == 1].mean()), "specificity": float((~positive[y == 0]).mean())}
            results.append(result)
            if method in ["combined_model", "indicator_contrast"]:
                fpr, tpr, _ = roc_curve(y, pred)
                label = "Discovery-trained model" if method == "combined_model" else "Indicator contrast"
                axes[cohort_index].plot(fpr, tpr, label=f"{label}: {result['auroc']:.3f} ({low:.3f}–{high:.3f})")
        scores.to_csv(out / f"{cohort.lower()}_predictions.csv", index_label="sample_id")
        axes[cohort_index].plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
        axes[cohort_index].set(xlabel="False positive rate", ylabel="True positive rate",
                               title=f"{cohort}: {y.sum()} cases, {(y == 0).sum()} controls", xlim=(0, 1), ylim=(0, 1))
        axes[cohort_index].legend(loc="lower right", fontsize=8)
    frame = pd.DataFrame(results)
    frame.to_csv(out / "external_validation_metrics.csv", index=False)
    fig.savefig(out / "external_validation_roc.pdf")
    fig.savefig(out / "external_validation_roc.png", dpi=300)
    provenance = {"seed": args.seed, "bootstrap_iterations": args.bootstrap_iterations,
                  "resampling": "Within-case and within-control sample bootstrap; percentile 95% intervals",
                  "thresholds": "Fixed probability 0.5 for models; fixed zero for contrast; no external optimization",
                  "discovery": {"studies": 38, "samples": 8204, "controls": 3561, "cases": 4643},
                  "versions": {"python": platform.python_version(), "numpy": np.__version__,
                               "pandas": pd.__version__, "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__},
                  "sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                  "external_audit": {c: {"indicator_taxa_absent_from_matrix": m, "unlabeled_profile_columns_excluded": u}
                                     for c, (_, m, u) in external.items()},
                  "explicit_validation_exclusions": exclusions.to_dict("records"),
                  "limitations": ["Taxonomic profiler/database harmonization remains unverified.",
                                  "Participant independence cannot be verified from external labels alone.",
                                  "Uses archived indicator set; no indicator reselection.",
                                  "SCD labels were inspected previously; contrast is exploratory, not prospectively prespecified."]}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
