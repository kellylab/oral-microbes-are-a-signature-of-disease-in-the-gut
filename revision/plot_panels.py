from pathlib import Path


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
from sklearn.metrics import roc_curve


def letter_value(axis, values, position, color):
    depth = max(1, int(np.log2(len(values))) - 3)
    for level in range(depth, 0, -1):
        tail = 100 / 2 ** (level + 1)
        lower, upper = np.percentile(values, [tail, 100 - tail])
        width = .32 / 2 ** (level - 1)
        axis.add_patch(plt.Rectangle((position - width / 2, lower), width, upper - lower,
                                    facecolor=color, edgecolor="white", linewidth=.3, alpha=.65))
    median = np.median(values)
    axis.plot([position - .16, position + .16], [median, median], color="black", linewidth=.8)
    tail = 100 / 2 ** (depth + 1)
    lower, upper = np.percentile(values, [tail, 100 - tail])
    outside = values[(values < lower) | (values > upper)]
    axis.scatter(np.full(len(outside), position), outside, color=color, s=6, alpha=.6)




ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "manuscript/figures"
INPUTS = [
    "figures/taxonomic_weighted/healthy-ultracore.csv",
    "figures/taxonomic_weighted/auc_histogram.csv",
    "revision/validation_results/discovery_sample_manifest.csv",
    "datasets/all_taxonomic.zip",
    "revision/non_crc_27/comparison_crc.csv",
    "revision/non_crc_27/figure_2_annotations.csv",
    "supplemental_body_sites.csv",
    "revision/validation_results/graves_predictions.csv",
    "revision/validation_results/scd_predictions.csv",
    "revision/validation_results/external_validation_metrics.csv",
] + [f"manuscript/figures/figure_{number}.png" for number in range(1, 6)]
CRC = {
    "H_notCRC": ("Health: non-CRC only", "#228d43"),
    "H_both": ("Health: CRC + non-CRC", "#9dd18a"),
    "UH_notCRC": ("Disease: non-CRC only", "#db7094"),
    "UH_both": ("Disease: CRC + non-CRC", "#b12525"),
    "UH_CRC": ("Disease: CRC only", "#f5a560"),
    "H_CRC": ("Health: CRC only", "#64c7c2"),
}
BLUE, ORANGE, RED = "#1f77b4", "#ff7f0e", "#d62728"
GREEN, PURPLE = "#147139", "#b14d9d"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11,
                     "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False})
REPORT = {}


def species(taxon):
    return taxon.split("|")[-1].removeprefix("s__").replace("_", " ")


def rows(axis, taxa, names=False, size=9):
    axis.set_ylim(len(taxa) - .5, -.5)
    axis.set_yticks(range(len(taxa)), [species(taxon) for taxon in taxa] if names else [])
    axis.tick_params(axis="y", length=0, labelsize=size)


def save(figure, number):
    path = OUT / f"figure_{number}_single_page.pdf"
    figure.savefig(path, facecolor="white")
    REPORT[f"figure_{number}"] = {"size_inches": figure.get_size_inches().tolist()}
    plt.close(figure)


def figure_one():
    selected = pd.read_csv(ROOT / INPUTS[0], index_col=0).iloc[:, 0].sort_values()
    aucs = pd.read_csv(ROOT / INPUTS[1], index_col=0)
    manifest = pd.read_csv(ROOT / INPUTS[2], index_col=0, keep_default_na=False)
    profiles = pd.read_csv(ROOT / INPUTS[3], index_col=0).loc[selected.index, manifest.index]
    assert profiles.shape == (100, 8204)
    unknown = manifest.study_condition.eq("NA")
    assert unknown.sum() == 25 and manifest.loc[unknown, "case"].eq(1).all()
    REPORT["discovery"] = {"taxa": 100, "profiles": 8204, "unknown_assigned_case": 25,
                           "health": int(selected.gt(.5).sum()), "disease": int(selected.le(.5).sum())}
    taxa = selected.index
    colors = [sns.desaturate(color, .75) for color in sns.color_palette("husl", len(taxa))]
    figure, axes = plt.subplots(1, 4, figsize=(16, 20),
                               gridspec_kw={"width_ratios": [1.7, 3, 2, 1.8]})
    figure.subplots_adjust(left=.225, right=.98, top=.945, bottom=.12, wspace=.15)
    figure.suptitle("Figure 1 | Indicator taxa", x=.03, ha="left", fontsize=17)
    for axis, title in zip(axes, ["a  AUC by study", "b  Study association", "c  Abundance", "d  Prevalence"]):
        axis.set_title(title, loc="left", pad=14)
    for axis, values in [(axes[0], [aucs.loc[taxon].dropna().to_numpy() for taxon in taxa]),
                         (axes[2], [np.log10(profiles.loc[taxon][profiles.loc[taxon] > 0]).to_numpy() for taxon in taxa])]:
        boxes = axis.boxplot(values, orientation="horizontal", positions=range(100), widths=.65,
                             patch_artist=True, flierprops={"markersize": .65, "alpha": .3},
                             medianprops={"color": "#666666", "linewidth": .6},
                             whiskerprops={"color": "#999999", "linewidth": .5},
                             capprops={"color": "#999999", "linewidth": .5})
        for box, color in zip(boxes["boxes"], colors):
            box.set(facecolor=color, edgecolor="#888888", linewidth=.5)
    axes[0].axvline(.5, color="black", linestyle="--", linewidth=.7)
    axes[0].set(xlim=(0, 1), xticks=[0, .5, 1], xlabel="Health-association AUC")
    matrix = aucs.loc[taxa, sorted(aucs.columns)]
    direction = np.where(matrix.isna(), np.nan, np.where(matrix > .5, 2, np.where(matrix < .5, 0, 1)))
    cmap = ListedColormap(["#8e1b56", "#dddddd", "#296532"])
    cmap.set_bad("white")
    axes[1].imshow(direction, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    axes[1].set_xticks(range(len(matrix.columns)), matrix.columns, rotation=90, fontsize=7)
    axes[2].set_xlabel("log10(relative abundance [%])")
    prevalence = profiles.gt(0).mean(axis=1) * 100
    axes[3].barh(range(100), prevalence, color=colors, height=.7)
    for position, value in enumerate(prevalence):
        axes[3].text(value + 1, position, f"{value:.1f}", va="center", fontsize=7)
    axes[3].set(xlim=(0, 110), xticks=[0, 50, 100], xlabel="Detected (%)")
    for position, axis in enumerate(axes):
        rows(axis, taxa, position == 0)
    figure.legend(handles=[Patch(color="#296532", label="AUC > 0.5"), Patch(color="#8e1b56", label="AUC < 0.5"),
                           Patch(color="#dddddd", label="AUC = 0.5"), Patch(facecolor="white", edgecolor="gray", label="Unavailable")],
                  loc="lower center", bbox_to_anchor=(.60, .015), ncol=4, frameon=False)
    save(figure, 1)


def figure_three():
    body = pd.read_csv(ROOT / INPUTS[6], index_col=0).sort_values("auc", ascending=False, kind="stable")
    assert len(body) == 100
    sites, labels = ["stool", "oralcavity", "nasalcavity", "skin"], ["Gut", "Oral", "Nares", "Skin"]
    figure = plt.figure(figsize=(16, 20))
    heat = figure.add_axes([.235, .105, .285, .81])
    values = body[sites].to_numpy() * 100
    mesh = heat.imshow(values, aspect="auto", cmap=sns.color_palette("rocket", as_cmap=True), vmin=0, vmax=100)
    rows(heat, body.index, True, 8.5)
    heat.set_xticks(range(4), labels, fontsize=11, fontweight="bold")
    heat.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=9)
    heat.tick_params(axis="y", pad=5)
    figure.text(.235, .943, "a  Body-site prevalence", fontsize=15, fontweight="bold")
    for row, numbers in enumerate(values):
        for column, number in enumerate(numbers):
            heat.text(column, row, f"{number:.1f}", ha="center", va="center", fontsize=7,
                      color="white" if number < 65 else "#222222")
    score_axis = figure.add_axes([.53, .105, .045, .81])
    score = score_axis.imshow(body[["auc"]], aspect="auto", cmap="RdYlGn", norm=TwoSlopeNorm(vmin=.4, vcenter=.5, vmax=.6))
    rows(score_axis, body.index)
    score_axis.set_xticks([0], ["Mean\nAUC"], fontsize=10, fontweight="bold")
    score_axis.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=9)
    for row, value in enumerate(body.auc):
        score_axis.text(0, row, f"{value:.2f}", ha="center", va="center", fontsize=7)
    boundary = body.auc.gt(.5).sum() - .5
    for axis in [heat, score_axis]:
        axis.axhline(boundary, color="white", linestyle="--", linewidth=1)
    direction = figure.add_axes([.585, .105, .05, .81])
    direction.axis("off")
    direction.text(.5, 1, "Health", ha="center", va="bottom", fontsize=12, fontweight="bold", color=GREEN)
    direction.text(.5, 0, "Disease", ha="center", va="top", fontsize=12, fontweight="bold", color=PURPLE)
    direction.annotate("", xy=(.5, .035), xytext=(.5, .965),
                       arrowprops={"arrowstyle": "->", "color": "#555555", "linewidth": 1.2})
    figure.colorbar(mesh, cax=figure.add_axes([.235, .061, .19, .009]), orientation="horizontal", label="Prevalence (%)")
    figure.colorbar(score, cax=figure.add_axes([.455, .061, .12, .009]), orientation="horizontal", ticks=[.4, .5, .6], label="Mean AUC")
    box = figure.add_axes([.72, .705, .255, .21])
    for position, site in enumerate(sites):
        for offset, group, color in [(-.19, "healthy", GREEN), (.19, "disease", PURPLE)]:
            letter_value(box, body.loc[body.category.eq(group), site].to_numpy() * 100, position + offset, color)
    box.set(xticks=range(4), xticklabels=labels, ylabel="Prevalence (%)", ylim=(-3, 103))
    box.set_title("b  Prevalence by indicator group", loc="left", pad=16, fontsize=12)
    box.legend(handles=[Patch(color=GREEN, label=f"Health ({body.category.eq('healthy').sum()})"),
                        Patch(color=PURPLE, label=f"Disease ({body.category.eq('disease').sum()})")], frameon=False)
    for bottom, site, title in [(.405, "stool", "c  Gut"), (.105, "oralcavity", "d  Oral cavity")]:
        axis = figure.add_axes([.72, bottom, .255, .21])
        colors = np.where(body.category.eq("healthy"), GREEN, PURPLE).astype(object)
        if site == "stool":
            colors[body.index.str.contains("c__Clostridia") & body.category.eq("disease")] = RED
        axis.scatter(body[site] * 100, body.auc, c=colors, s=30, edgecolors="white", linewidth=.4)
        axis.axhline(.5, color="gray", linestyle="--", linewidth=.6)
        axis.grid(axis="x", linestyle=":", color="#aaaaaa", linewidth=.6)
        axis.set(xlabel="Prevalence (%)", ylabel="Mean health-association AUC\n(unweighted)", ylim=(.405, .62), xlim=(-3, 103))
        axis.set_title(title, loc="left", pad=16, fontsize=12)
        handles = [Patch(color=GREEN, label="Health"), Patch(color=PURPLE, label="Disease")]
        if site == "stool":
            handles.append(Patch(color=RED, label="Disease Clostridia"))
        axis.legend(handles=handles, frameon=False, fontsize=9, loc="upper right")
    figure.suptitle("Figure 3 | Body-site preferences", x=.035, y=.982, ha="left", fontsize=18)
    REPORT["body_site_values"] = "Archived unweighted auc and all-profile prevalences unchanged; taxa sorted descending by auc, health at top and disease at bottom"
    REPORT["figure_3_layout"] = "Portrait composition; vertical hero panel a on left; upright panels b-d stacked on right"
    save(figure, 3)


def figure_five():
    metrics = pd.read_csv(ROOT / INPUTS[9]).set_index(["cohort", "method"])
    figure, axes = plt.subplots(2, 2, figsize=(11, 9.5))
    figure.subplots_adjust(left=.09, right=.97, top=.90, bottom=.085, hspace=.33, wspace=.28)
    for column, (name, key, title) in enumerate([("graves", "Graves", "Graves' disease"), ("scd", "SCD", "Sickle cell disease")]):
        predictions = pd.read_csv(ROOT / f"revision/validation_results/{name}_predictions.csv")
        metric = metrics.loc[(key, "combined_model")]
        counts = predictions.case.value_counts()
        assert counts[1] == metric.cases and counts[0] == metric.controls
        REPORT[name] = {"cases": int(counts[1]), "controls": int(counts[0]),
                        "auroc": float(metric.auroc), "ci_lower": float(metric.ci_lower), "ci_upper": float(metric.ci_upper)}
        roc = axes[0, column]
        false_positive, true_positive, _ = roc_curve(predictions.case, predictions.combined_model)
        roc.plot(false_positive, true_positive, color="#7293cb", linewidth=2.2)
        roc.plot([0, 1], [0, 1], "--", color="gray", linewidth=.8)
        roc.text(.04, .96, f"AUROC {metric.auroc:.3f} (95% CI {metric.ci_lower:.3f}-{metric.ci_upper:.3f})",
                 transform=roc.transAxes, va="top", fontsize=10, bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})
        roc.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate", title=f"{'a' if column == 0 else 'b'}  {title}")
        scatter = axes[1, column]
        for case, label, color in [(0, "Control", BLUE), (1, "Case", ORANGE)]:
            group = predictions[predictions.case == case]
            scatter.scatter(group.health_fraction, group.disease_fraction, s=32, alpha=.78, color=color,
                            edgecolor="white", linewidth=.35, label=f"{label} (n={len(group)})")
        scatter.set(xlim=(0, 1), ylim=(0, 1), xlabel="Fraction of health indicators detected",
                    ylabel="Fraction of disease indicators detected", title=f"{'c' if column == 0 else 'd'}  {title}")
        scatter.legend(frameon=False, fontsize=10, loc="upper right")
    figure.suptitle("Figure 5 | External validation", x=.03, ha="left", fontsize=17)
    save(figure, 5)



if __name__ == "__main__":
    figure_one()
    figure_three()
    figure_five()
