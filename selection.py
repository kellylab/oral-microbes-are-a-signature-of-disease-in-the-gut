import numpy as np
import pandas as pd
from scipy.stats import t

def summarize_aucs(histogram, metadata):
    weights = np.sqrt(metadata.study_name.value_counts().reindex(histogram.columns).to_numpy())
    pvalues = np.full(len(histogram), np.nan)
    means = np.full(len(histogram), np.nan)
    for i, row in enumerate(histogram.to_numpy()):
        valid = np.isfinite(row)
        if valid.sum() < 2:
            continue
        values = row[valid]
        w = weights[valid]
        means[i] = np.dot(values, w) / w.sum()
        ste = np.sqrt(np.cov(values, aweights=w) / len(values))
        if np.isfinite(ste) and ste > 0:
            pvalues[i] = t.cdf(-abs((means[i] - .5) / ste), df=len(values) - 1)
        elif ste == 0:
            pvalues[i] = 0 if means[i] != .5 else np.nan

    result = pd.DataFrame({"weighted_auc": means, "p_value": pvalues}, index=histogram.index)
    result.index.name = "taxon"
    result["indicator_group"] = np.where(result.weighted_auc > .5, "health", "disease")
    result.loc[result.p_value >= .01, "indicator_group"] = "not_selected"
    return result


