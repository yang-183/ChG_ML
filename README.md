# ChG_ML code

Code and generated results for the paper:

*Data-driven property prediction and composition design of chalcogenide glasses:
an explainable machine learning framework*

This package reproduces the modeling, model interpretation, external agreement
check, and candidate-composition screening reported in the manuscript. The
source data are the SciGlass database records provided under `data/`.

## Directory layout

- `config/`            — per-property settings (target column, filters, IQR, split).
- `data/`              — raw SciGlass exports and the processed train/test splits
                          that correspond to the tables in the manuscript.
  - `data/raw/`        — original per-property exports.
  - `data/processed/`  — final cleaned splits for each property
                          (`train.csv` / `test.csv`) and complete processed rows.
  - `data/generalization_test/` — curated external comparison inputs before deduplication (`Tg.xlsx`, `Density.xlsx`, `RefractiveIndex.xlsx`). The companion metadata workbook `External_Comparison_Dataset.xlsx` is provided in the Supporting Information and is not read by the scripts.
- `data_analysis/`     — dataset statistics, t-SNE projection, and histogram
                          visualizations of the cleaned data.
- `src/`               — preprocessing, XGBoost training, visualization, SHAP,
                          and third-order Shapley interaction (TreeSHAP-IQ) code.
- `scripts/`           — end-to-end workflow entry points and manuscript-figure
                          assembly scripts.
- `generalization_test/` — agreement check of the models against compiled
                          published literature data and commercial glass specifications.
- `candidate_formulation_screening_ntg/` — domain-supported screening of
                          candidate compositions in four ternary systems using
                          the refractive-index and glass-transition models.
- `outputs/`           — trained model files, per-property prediction and SHAP
                          plots, and the pairwise/third-order interaction
                          presence matrices used for the cross-property figure.

## Environment

Create the environment from the pinned specification:

```bash
conda env create -f environment.yml
conda activate ChG_ML
```

Run commands from this directory (the project root).

## End-to-end workflow

Train and evaluate all seven properties (Tg, CTE, E, G, H, n, density):

```bash
python scripts/run_all.py --property all
```

Individual stages are available:

```bash
python scripts/run_preprocess.py --property <Prop>
python scripts/run_train.py      --property <Prop>
python scripts/run_visualize.py  --property <Prop>
python scripts/run_shap.py       --property <Prop>
```

where `<Prop>` is one of `Tg`, `CTE`, `YM`, `ShearModulus`, `Microhardness`,
`RefractiveIndex`, `Density293K`.

## Post hoc agreement check against compiled literature and commercial glass data

```bash
python generalization_test/generalization_test_Density.py
python generalization_test/generalization_test_Tg.py
python generalization_test/generalization_test_nd.py
```

### External comparison inputs and deduplication

The three property scripts read their inputs from the original relative paths under
`data/generalization_test/` (`Tg.xlsx`, `Density.xlsx`, `RefractiveIndex.xlsx`).
`External_Comparison_Dataset.xlsx` is provided in the Supporting Information and is not read by the scripts.

Before normalization and prediction, each script now calls
`deduplicate_by_composition`: elemental fractions are rounded to three decimals,
identical rounded compositions are grouped, and the median target is retained.
The rule mirrors the training preprocessing (`dedup_by_formula`). The delivered
property workbooks are the pre-deduplication curated inputs (Tg 152, density 135,
refractive index 63). Running the three scripts applies the step and produces the
final model inputs with Tg 114, density 96, and refractive index 48 rows.

## Candidate screening

```bash
python candidate_formulation_screening_ntg/run_candidate_screening_ntg.py
```

## Manuscript figures

The final multi-panel figures are assembled by dedicated scripts in `scripts/`;
each reads only relative paths inside this package and writes to `figures/`.
`make_figure6_shap.py` also refreshes the per-property
`outputs/<Prop>/plots/shap/elements/combined.jpg` panels (which are inputs to
the Figure 1 thumbnail montage) before writing Figure 6. The assembly scripts
locate a bold Arial/DejaVu Sans font via platform-specific paths or the
`WINDIR` environment variable so they run on Windows, macOS and Linux.

```bash
python scripts/make_figures2_3_4_distributions.py       # Figures 2, 3, 4
python scripts/make_figure5_model_performance.py        # Figure 5
python scripts/make_figure6_shap.py                     # Figure 6
python scripts/make_figure9_interaction_matrices.py     # Figure 9
python scripts/make_figure10_external_comparison.py     # Figure 10
python scripts/make_figure1_workflow.py                 # Figure 1 (uses Figures 5/6/10 thumbnails)
```

Figure 9 is drawn from the two presence CSVs under
`outputs/interaction_presence_heatmaps/` (`pairwise_interaction_presence_matrix.csv`
and `triplet_shapiq_presence_matrix.csv`), which are generated by
`src/shap_analysis/interaction_presence_heatmaps.py` (pairwise top 10 and
three-element top 5 per model, recurrence >= 3; Selected / Not selected).
Figure 11 is produced by the candidate-screening command above, which writes
`candidate_formulation_screening_ntg/output/figures/screening_overview.jpg`;
a copy is also archived as `figures/Figure11_screening_overview_600dpi.jpg`.

## Notes on preprocessing (as described in the manuscript)

- Formulations containing O or F are removed manually before export.
- Records are kept only if they contain at least one of S, Se or Te,
  implemented as `S + Se + Te > 1e-12` (a numerical zero tolerance, not a
  minimum chalcogen fraction).
- Target values must be finite and positive; composition sums must lie in
  [0.99, 1.01]; elemental fractions are rounded to three decimals.
- Outlier fences use the IQR criterion (k = 3.0 in log10 space for Young's
  modulus and CTE; k = 1.5 in the original scale otherwise).
- Duplicate compositions are deduplicated and aggregated by the median.
- Rare elements occurring fewer than ten times are removed iteratively.
- Each property dataset is split at 80/20 with stratification.
