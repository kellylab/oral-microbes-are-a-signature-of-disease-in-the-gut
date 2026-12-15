"""Create a review-only Figure 2 redesign from unchanged archived results."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgba
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision/figure2_redesign"
GROUPS = {
    "H_notCRC": ("Health: non-CRC only", "#228d43"),
    "H_both": ("Health: both", "#9dd18a"),
    "UH_notCRC": ("Disease: non-CRC only", "#db7094"),
    "UH_both": ("Disease: both", "#b12525"),
    "UH_CRC": ("Disease: CRC only", "#f5a560"),
    "H_CRC": ("Health: CRC only", "#64c7c2"),
}


def main():
    OUT.mkdir(exist_ok=True)
    updated = pd.read_csv(ROOT / "revision/non_crc_27/figure_2_annotations.csv", index_col=0)
    literature = pd.read_csv(OUT / "literature_signed_from_original.csv", index_col=0)
    evidence = pd.read_csv(ROOT / "revision/nr_literature_review/evidence.csv")
    verified = evidence[evidence.verification_status.str.startswith("verified_primary")].copy()
    additions = {}
    for name, rows in verified.groupby("taxon"):
        health = rows.loc[rows.count_health > 0, "doi"].nunique()
        disease = rows.loc[rows.count_disease > 0, "doi"].nunique()
        assert not (health and disease), "Opposing evidence must be shown separately, not netted"
        additions["s__" + name.replace(" ", "_")] = disease - health
    assert additions == {"s__Clostridium_sp_CAG_167": -1, "s__Clostridium_sp_CAG_253": -1,
                         "s__Firmicutes_bacterium_CAG_424": 1}
    names = list(literature.index)
    for taxon in additions:
        group = updated.at[taxon, "assignment"]
        position = next(index for index, name in enumerate(names) if updated.at[name, "assignment"] == group)
        while position < len(names) and updated.at[names[position], "assignment"] == group:
            position += 1
        names.insert(position, taxon)
    data = updated.loc[names].copy()
    signed = pd.concat([literature.signed_literature_count, pd.Series(additions)])
    data["signed_literature_count"] = signed.reindex(names)
    data["literature_source"] = ["Lee2023 Figure3C; evidence ledger" if name in additions else "original submitted Figure2" for name in names]
    assert len(data) == 105 and data.signed_literature_count.notna().all()
    assert [name for name in names if name not in additions] == list(literature.index)
    pd.testing.assert_series_equal(data.loc[literature.index, "signed_literature_count"], literature.signed_literature_count, check_names=False)
    data.to_csv(OUT / "figure_2_displayed_data.csv")
    palette = LinearSegmentedColormap.from_list(
        "disease_health", ["#9d0634", "#cf2446", "#ef6673", "#fffaf2", "#68bdab", "#148b73", "#00513f"]
    )
    palette.set_bad("#edf0f3")
    norm = TwoSlopeNorm(vmin=.35, vcenter=.5, vmax=.65)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    figure = plt.figure(figsize=(12, 22), facecolor="white")
    subset = data
    left = .37
    heat = figure.add_axes([left, .13, .32, .79])
    strip = figure.add_axes([left + .332, .13, .012, .79])
    bars = figure.add_axes([left + .365, .13, .22, .79])
    mesh = heat.imshow(subset[["CRC", "all", "not_CRC"]], cmap=palette, norm=norm, aspect="auto")
    heat.set_yticks(range(len(subset)), [name.removeprefix("s__").replace("_", " ") for name in subset.index], fontsize=9)
    heat.tick_params(axis="both", length=0, pad=6)
    heat.set_xticks([0, 1, 2], ["CRC\n11 datasets", "All\n38 datasets", "Non-CRC\n27 datasets"], fontsize=10)
    heat.xaxis.tick_top()
    heat.set_xticks([.5, 1.5], minor=True)
    heat.grid(which="minor", axis="x", color="white", linewidth=3)
    heat.tick_params(which="minor", length=0)
    strip.imshow(np.array([to_rgba(GROUPS[group][1]) for group in subset.assignment])[:, None, :], aspect="auto")
    strip.set_xticks([])
    strip.set_yticks([])
    strip.set_title("Category", fontsize=9, rotation=90, pad=10)
    bars.barh(np.arange(len(subset)), subset.signed_literature_count, color="#263b49", height=.65)
    bars.axvline(0, color="#263b49", linewidth=.9)
    bars.set(ylim=(len(subset)-.5, -.5), xlim=(-4, 15.6), xticks=[-3, 0, 5, 10, 15])
    bars.set_xlabel("Health (−)  |  Disease (+)", fontsize=9, labelpad=8)
    bars.set_yticks([])
    bars.set_title("Literature\nreports", fontsize=10, pad=12)
    bars.grid(axis="x", color="#e2e7eb", linewidth=.6)
    bars.set_axisbelow(True)
    bars.tick_params(length=0, labelsize=9)
    for axis in (heat, strip, bars):
        for spine in axis.spines.values():
            spine.set_visible(False)
    for position in range(1, len(subset)):
        if subset.assignment.iloc[position] != subset.assignment.iloc[position-1]:
            for axis in (heat, strip, bars):
                axis.axhline(position-.5, color="white", linewidth=1.4)
    color_axis = figure.add_axes([.37, .085, .58, .009])
    figure.colorbar(mesh, cax=color_axis, orientation="horizontal", ticks=[.35, .4, .45, .5, .55, .6, .65])
    color_axis.set_xlabel("Health-association AUC  |  disease-associated < 0.5 < health-associated", fontsize=9)
    handles = [Patch(color=color, label=label) for label, color in GROUPS.values()]
    handles.append(Patch(color="#edf0f3", label="Not selected in this analysis"))
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(.55, .025), ncol=3, frameon=False, fontsize=10,
                  title="Category strip: indicator association in CRC / non-CRC analyses", title_fontsize=10)
    figure.text(.035, .012, "CRC / all association scores: weighted; non-CRC association scores: unweighted.", fontsize=9, color="#52636d")
    figure.savefig(OUT / "figure_2_redesign.pdf", bbox_inches="tight", pad_inches=.12)
    figure.savefig(OUT / "figure_2_redesign.png", dpi=150, bbox_inches="tight", pad_inches=.12)
    plt.close(figure)
    (OUT / "design_notes.json").write_text(json.dumps({
        "status": "Original102 taxa plus three literature-verified additions; approved full27 non-CRC scores",
        "taxa": len(data), "auc_scale": [.35, .5, .65],
        "auc_observed_range": [float(data[["CRC", "all", "not_CRC"]].min().min()), float(data[["CRC", "all", "not_CRC"]].max().max())],
        "literature": "Original102 signed counts from submitted artwork, plus three Lee2023 figure-verified paper counts. No exhaustive-search claim for additions.",
        "added_signed_counts": additions,
        "remaining_excluded_NR_taxa": ["Butyrivibrio crossotus", "Lactobacillus gasseri", "Blautia sp CAG 257"],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
