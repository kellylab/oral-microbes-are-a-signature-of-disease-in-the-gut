"""Recompute Graves clinical correlations using the frozen 100-indicator set.

Requires the public Zhu et al. Table S1 workbook and archived SRA metadata in
../scripts/graves, plus validation_results/graves_predictions.csv. Reads the
workbook directly as OOXML so the analysis does not depend on openpyxl.
"""
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GRAVES = ROOT / "scripts/graves"
OUT = HERE / "graves_clinical_reanalysis"
WORKBOOK = GRAVES / "Zhu_2021_Graves_data/41396_2021_1016_MOESM2_ESM.xlsx"
SRA = GRAVES / "Zhu_2021_Graves_data/sequencing_raw_sra_metadata.csv"
PREDICTIONS = HERE / "validation_results/graves_predictions.csv"
OLD_SCORES = GRAVES / "graves_invasibilitiy_scores_05182023.csv"
NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
METRICS = [
    ("Age", "Age"), ("BMI", "BMI"), ("WCB (10^9)", "WCB (10^9)"),
    ("NEU (10^9)", "NEU (10^9)"), ("DBIL (umol/L)", "DBIL (umol/L)"),
    ("ALT ( U/L)", "ALT (U/L)"), ("FT3 (pmol/l)", "FT3 (pmol/L)"),
    ("FT4 (pmol/l)", "FT4 (pmol/L)"), ("IL-17A", "IL-17A"),
    ("IL-23", "IL-23"), ("A", "Acetic acid"), ("P", "Propionic acid"),
    ("B", "Butyric acid"), ("V", "Valeric acid"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def column_index(address):
    index = 0
    for letter in address:
        if not letter.isalpha():
            break
        index = index * 26 + ord(letter) - ord("A") + 1
    return index - 1


def load_clinical_workbook(path):
    with ZipFile(path) as archive:
        shared = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        strings = ["".join(t.text or "" for t in item.findall(".//x:t", NS))
                   for item in shared.findall("x:si", NS)]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet2.xml"))
        rows = []
        for row in sheet.findall("x:sheetData/x:row", NS):
            cells = {}
            for cell in row.findall("x:c", NS):
                value_element = cell.find("x:v", NS)
                value = value_element.text if value_element is not None else None
                if cell.get("t") == "s" and value is not None:
                    value = strings[int(value)]
                elif cell.get("t") == "inlineStr":
                    value = "".join(t.text or "" for t in cell.findall(".//x:t", NS))
                elif value is not None:
                    try:
                        value = float(value)
                    except ValueError:
                        pass
                cells[column_index(cell.get("r"))] = value
            rows.append((int(row.get("r")), cells))
    header = next(cells for number, cells in rows if number == 2)
    names = [header.get(i, f"column_{i}") for i in range(max(header) + 1)]
    return pd.DataFrame([{names[i]: cells.get(i) for i in range(len(names))}
                         for number, cells in rows if number > 2])


def to_numeric_bound(value):
    if isinstance(value, str) and value.startswith(("<", ">")):
        return float(value[1:])
    return value


def benjamini_hochberg(pvalues):
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    sorted_q = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted[order] = np.minimum.accumulate(sorted_q[::-1])[::-1].clip(0, 1)
    return adjusted


def compute_correlations(cases, scores, name):
    rows = []
    for metric, label in METRICS:
        for score in scores:
            paired = cases[[metric, score]].dropna()
            rho, pvalue = spearmanr(paired[metric], paired[score])
            rows.append({"indicator_set": name, "clinical_variable": label,
                         "clinical_column": metric, "score": score,
                         "n": len(paired), "spearman_rho": float(rho),
                         "p_value": float(pvalue)})
    result = pd.DataFrame(rows)
    result["bh_q_value"] = benjamini_hochberg(result["p_value"])
    return result


def plot_heatmap(results, path, health_n=35, disease_n=65):
    matrix = results.pivot(index="clinical_variable", columns="score", values="spearman_rho")
    qvalues = results.pivot(index="clinical_variable", columns="score", values="bh_q_value")
    labels = [label for _, label in METRICS]
    columns = ["health_fraction", "disease_fraction"]
    values = matrix.loc[labels, columns].to_numpy()
    q = qvalues.loc[labels, columns].to_numpy()
    colors = plt.get_cmap("coolwarm_r").copy()
    colors.set_bad("#d9d9d9")
    shown = np.ma.masked_where(q >= .05, values)
    fig, ax = plt.subplots(figsize=(6.3, 8.7), constrained_layout=True)
    image = ax.imshow(shown, cmap=colors, norm=TwoSlopeNorm(vmin=-.6, vcenter=0, vmax=.6), aspect="auto")
    ax.set_xticks([0, 1], labels=[f"Health indicators ({health_n})", f"Disease indicators ({disease_n})"], rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xticks(np.arange(-.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.1)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", which="major", length=0, labelsize=10)
    for i in range(len(labels)):
        for j in range(2):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center",
                    color="white" if q[i, j] < .05 and abs(values[i, j]) >= .35 else "#202020",
                    fontsize=10)
    fig.colorbar(image, ax=ax, shrink=.85, label="Spearman correlation")
    ax.legend(handles=[Patch(facecolor="#d9d9d9", edgecolor="none", label="BH q ≥ 0.05")],
              loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    clinical = load_clinical_workbook(WORKBOOK)
    sequence = pd.read_csv(SRA)
    sequence["pt_id"] = sequence["Experiment Title"].str.split("_").str[1].str.replace("C", "CO", regex=False)
    sequence["graves_status"] = np.where(sequence["pt_id"].str.startswith("CO"), "control", "graves")
    joined = clinical.merge(sequence, how="inner", left_on="New sam ID", right_on="pt_id", validate="one_to_one")
    predictors = pd.read_csv(PREDICTIONS).rename(columns={"sample_id": "Experiment Accession"})
    joined = joined.merge(predictors, how="inner", on="Experiment Accession", validate="one_to_one")
    if len(joined) != 162 or (joined["graves_status"] == "graves").sum() != 100:
        raise ValueError("Unexpected Graves clinical/sequence join")

    archived = pd.read_csv(OLD_SCORES, index_col=0)
    archived["Experiment Accession"] = archived.index.str.split(".").str[0]
    joined = joined.merge(archived[["Experiment Accession", "healthy_ultracore",
                                    "unhealthy_ultracore", "healthy_core", "unhealthy_core"]],
                          how="inner", on="Experiment Accession", validate="one_to_one")
    for current, old in [("health_fraction", "healthy_ultracore"),
                         ("disease_fraction", "unhealthy_ultracore")]:
        if not np.allclose(joined[current], joined[old], rtol=0, atol=1e-12):
            raise ValueError(f"Saved {old} scores disagree with frozen-model {current} scores")

    # Match the original notebook: bound values become numeric limits, then
    # median ± 2 standard deviations is applied across all 162 joined samples
    # before restriction to Graves cases for Spearman correlations.
    for column, _ in METRICS:
        values = pd.to_numeric(joined[column].map(to_numeric_bound), errors="coerce")
        if values.isna().any():
            raise ValueError(f"Unexpected missing clinical values before outlier filtering: {column}")
        center = np.median(values)
        spread = np.std(values)
        joined[column] = values.where((values >= center - 2 * spread) &
                                      (values <= center + 2 * spread), np.nan)
    cases = joined[joined["graves_status"] == "graves"].copy()
    current = compute_correlations(cases, ["health_fraction", "disease_fraction"], "validation_100")
    historical = compute_correlations(cases, ["healthy_core", "unhealthy_core"], "historical_core_187")
    current.to_csv(OUT / "validation_100_correlations.csv", index=False)
    historical.to_csv(OUT / "historical_187_reproduction.csv", index=False)
    plot_heatmap(current, OUT / "graves_100_indicator_clinical_heatmap.pdf")
    print(f"Graves cases: {len(cases)}; matched validation samples: {len(joined)}")
    print(f"Current q<0.05: {(current.bh_q_value < .05).sum()}/{len(current)}")
    for label in ["FT3 (pmol/L)", "FT4 (pmol/L)", "IL-17A", "IL-23", "ALT (U/L)"]:
        selected = current[current.clinical_variable == label]
        print(label, [(row.score, round(row.spearman_rho, 3), round(row.bh_q_value, 4))
                      for row in selected.itertuples()])
    print("Input SHA-256:")
    for path in [WORKBOOK, SRA, PREDICTIONS, OLD_SCORES]:
        print(path.name, sha256(path))


if __name__ == "__main__":
    main()
