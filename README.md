# Gut microbiome indicators and external validation

This release starts with the archived 35 health and 65 disease indicators. The discovery analysis used 8,204 stool profiles from 38 studies. The historical binary coding treated 25 unknown condition labels as cases. This is a limitation of the reported analysis. External samples did not enter model fitting.

## Replay the reported AUROCs

Use Python 3.14.5 in a fresh environment. Run from the extracted archive root.

    python -m pip install -r requirements.txt
    python verify.py

The verifier reconstructs the indicator list from archived study AUCs and study sizes, checks SHA-256 hashes and computes all eight Table S3 point estimates from grouped counts of detected taxa by cohort and case status. Each row has weight frequency. For each feature, divide the number detected by its frozen group size. Apply the stored coefficients in feature order, add the intercept, and take the logistic transform. The exploratory contrast is disease fraction minus health fraction. Expected combined AUROCs are 0.829355 in Graves’ disease and 0.727761 in sickle cell disease (SCD). Grouped counts support point estimates. Exact bootstrap replication uses the original sample order.

## Rerun from archived profiles

The files named in inputs.json are external dependencies. Supply them at the indicated paths. The original processed matrices, label files and clinical records are excluded from this archive. Public sources identify the underlying studies. Regenerating matrices from reads may yield different bytes or taxonomy versions.

* Discovery profiles come from curatedMetagenomicData. The archived metadata matches the [0.1.4 wrapper](https://pypi.org/project/curatedmetagenomicdata3/0.1.4/). The precise Bioconductor snapshot is unresolved.
* Graves’ disease uses Zhu et al. supplementary Table S1 and BioProjects PRJNA602729, PRJNA602731, PRJNA602732, PRJNA638403, PRJNA638404 and PRJNA638405.
* SCD uses PRJNA1320713. The exclusion manifest uses SHA-256 of the excluded sample identifier.

    python verify.py --inputs
    python revision/external_validation.py
    python revision/indicator_count_sensitivity.py
    python revision/reanalyse_graves_clinical.py
    python revision/plot_panels.py
    python revision/redesign_figure2.py
    python revision/redraw_functional_axes.py

The first analysis fits balanced logistic models on discovery profiles and writes predictions and 10,000 stratified bootstrap estimates (base seed 20260928) under revision/validation_results. Absent taxa count as undetected. The sensitivity script fits nested panels in discovery and generates Figure S6. Clinical analysis writes Graves’ correlations under revision/graves_clinical_reanalysis. The plotting scripts generate Figures 1, 3 and 5, Figure 2 under revision/figure2_redesign, and Figure 4 from archived artwork. To generate enlarged rows, copy revision/figure2_redesign/figure_2_redesign.pdf to manuscript/figures/figure_2_single_page.pdf and run python revision/print_taxon_panels.py.

This package covers revision analyses. It does not recompute the underlying study AUCs from raw profiles or the three-group pangenome analysis. The genome manifest and species-level KOfam matrix are unavailable.
