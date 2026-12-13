# Oxide Band-Gap ML: screening metal oxides for gas sensing

Predicting **experimental band gaps from chemical composition alone**, then using the model to screen
binary and ternary metal oxides for a band-gap window typical of chemiresistive gas-sensing materials.
The project is written as a learning exercise, so the emphasis is on honest evaluation:
what the model can and cannot tell us.

## Motivation
Air pollution is a major health problem in fast-growing cities, for example in Bangladesh, where dense
monitoring networks are expensive. Low-cost **chemiresistive gas sensors** are a practical complement to a
few reference stations. Most of them are built from **metal-oxide semiconductors** such as SnO₂, ZnO, WO₃
and In₂O₃: gas molecules react with oxygen adsorbed on the oxide surface, which changes its electrical
resistance.

The **band gap** is a first, necessary-but-not-sufficient filter for such materials. If it is too small,
the material conducts on its own and the surface effect is drowned out; if it is too large, the material
is too insulating to measure easily. Measuring band gaps is slow, so a fast composition-only model can
help decide which oxides are worth a closer look.

## Data
- **`matbench_expt_gap`** (Dunn et al., 2020), loaded with `matminer`: 4,604 compositions with experimentally
  measured band gaps, originally compiled by Zhuo, Mansouri Tehrani & Brgoch (2018).
- Range 0–11.7 eV. **53.2 % of entries are labelled 0 eV (metals)**, so the target is zero-inflated.
- 731 entries are strict oxides (oxygen plus metals or metalloids only); 63.1 % of those are labelled metallic.
- Data-quality issues found in [01_explore](notebooks/01_explore.ipynb):
  - all 451 fractional formulas (e.g. `Ag0.5Ge1Pb1.75S4`) are non-metals, a shortcut a model can learn
  - some 0 eV labels are doubtful (e.g. Na₂SO₄, YbPO₄)
  - a few hidden duplicates (e.g. `Cu9S5` vs `Cu1.8S1`)
  - many near-duplicate "families" that share the same elements
- Reference sensing oxides: SnO₂ (3.6 eV), In₂O₃ (2.8), TiO₂ (3.3) and NiO (4.0) are in the dataset;
  ZnO, WO₃ and CuO are not.

## Method
1. **Featurisation:** `StrToComposition` → `ElementProperty.from_preset("magpie")` (Ward et al., 2016):
   22 elemental properties × 6 statistics = **132 features** per composition. No crystal structure is used.
2. **Evaluation:**
   - 5-fold cross-validation with **GroupKFold by element set**, so that e.g. all Cu–In–Se compounds are in
     the same fold. Plain random K-fold lets near-duplicates leak between train and test.
   - Every model sees **identical folds**; seeds are fixed (42).
3. **Models** (scikit-learn):
   - mean-value dummy
   - Random Forest
   - HistGradientBoosting
   - a **two-step model**: an HGB classifier decides metal vs non-metal, then an HGB regressor trained
     only on non-metals predicts the gap
4. **Interpretation:** permutation importance (single features and grouped by elemental property);
   error analysis by gap range, chemical family and element.
5. **Screening:**
   - generate 77 binary oxides from 29 metals, plus charge-balanced AB₂O₄ and ABO₃ ternaries (581 candidates)
   - check oxidation states with `pymatgen`
   - predict gaps with an ensemble of the 5 fold models
   - keep 2–4 eV, then rank
   - test the pipeline by **rediscovering** seven known sensing oxides with their element sets removed
     from training

## Results
All numbers are from the executed notebooks (grouped 5-fold CV unless stated).

| Model | MAE (eV) | R² | Metal / non-metal accuracy |
|---|---|---|---|
| Dummy (mean) | 1.144 ± 0.039 | −0.002 | — |
| Random Forest | 0.462 ± 0.008 | 0.671 ± 0.034 | 77.1 % |
| HistGradientBoosting | 0.435 ± 0.007 | 0.698 ± 0.030 | 78.5 % |
| **Two-step (HGB)** | **0.355 ± 0.017** | 0.623 ± 0.072 | **91.4 %** |

- The two-step model has the lowest MAE in all 5 folds. Its lower R² comes from occasionally
  misclassifying a wide-gap compound as a metal, an error that costs several eV.
- Random K-fold looks slightly better than grouped (RF 0.444 vs 0.462; two-step 0.333 vs 0.355), so the
  leakage effect is real but small here.
- **Oxides are harder than average:** for non-metal strict oxides the MAE is 1.077 eV, and gaps are
  under-predicted on average by 0.649 eV.
  - Across all compounds, error grows with gap size (mean signed error −0.905 eV for 4–6 eV and −2.316 eV
    above 6 eV), a regression-to-the-mean effect.
- The most important property groups (permutation importance, MAE increase when shuffled): melting point
  0.099 eV, electronegativity 0.082, covalent radius 0.060, p-valence electrons 0.059.
- **Noise ceiling:** among the closest 10 % of nearest-neighbour pairs in feature space, 7.4 % differ by
  more than 1 eV. Some error is irreducible with composition-only features and these labels.

**Screening** ([04_oxide_screening](notebooks/04_oxide_screening.ipynb)):

| Step | Count |
|---|---|
| Candidates generated (37 already in the dataset) | 581 |
| Predicted gap in 2–4 eV | 404 (69.5 %) |
| New (not in dataset) and in window | 379 |
| …that also pass a stricter common-oxidation-state check | 186 |
| Ranked shortlist | [top 20](results/top20_candidates.csv) |

**Rediscovery test.** Each reference oxide was predicted with its element set removed from training:

| Oxide | Reference (eV) | Held-out prediction (eV) |
|---|---|---|
| SnO₂ | 3.6 | 3.39 |
| ZnO | ~3.3 (textbook) | 2.89 |
| WO₃ | ~2.6–2.8 (textbook) | 2.06 |
| In₂O₃ | 2.8 | 3.40 |
| TiO₂ | 3.3 | 2.92 |
| NiO | 4.0 | 2.30 |
| CuO | ~1.2–1.7 (textbook) | 2.01 |

- All 7 land in the 2–4 eV window. This is **weak evidence**: 69.5 % of all candidates land there, so
  7 random oxides would all pass 7.9 % of the time.
- The held-out MAE on the four references with dataset values is 0.722 eV, dominated by NiO
  (error 1.70 eV).
- ZnO, absent from the dataset, ranks **#10 of 186** in the screened list.

**Top candidate:**
- **In₂SnO₄** (predicted 3.04 eV) is the only top-20 entry chemically close to a known sensing oxide
  (In₂O₃). It belongs to the In–Sn–O system familiar from transparent conductors.
- The rest of the top 20 are 18 ternaries and 2 binaries (ZnO, PbO₂). 11 of them carry a warning flag:
  classifier says "metal", or toxic element.
- All 20 are predicted within 2.8–3.1 eV, well inside the model's own error. The order is therefore not
  meaningful as a ranking of materials quality.

## Figures
| | |
|---|---|
| ![](figures/gap_histogram.png) Gap distribution (zero-inflated) | ![](figures/parity_baseline.png) RF parity plot, random vs grouped CV |
| ![](figures/model_comparison.png) Model comparison on identical folds | ![](figures/permutation_importance_property.png) Permutation importance by property |
| ![](figures/error_by_gap_range.png) Error grows with gap size | ![](figures/reference_rediscovery.png) Rediscovery of reference oxides |
| ![](figures/top20_candidates.png) Top-20 screened candidates | ![](figures/error_by_family.png) Error by chemical family |

## Limitations
- **Composition only.** The model cannot distinguish polymorphs (rutile vs anatase TiO₂) and does not know
  whether a generated compound is thermodynamically stable or has ever been made.
- **Labels.** Many 0 eV labels look doubtful, and the fractional-formula entries are all non-metals, which
  a model can exploit (classifier accuracy 98.9 % on fractional vs 90.8 % on integer formulas).
- **Error vs window.** About 1 eV of error on oxides is half the width of the 2–4 eV window. Wide gaps
  are systematically under-predicted.
- **Uncertainty is not calibrated.** The spread between fold models (mean 0.275 eV) underestimates the real
  oxide error (1.077 eV) by about 3.9×.
- **p-type oxides fail.** NiO is under-predicted by 1.7 eV; CuO lands in the window only because of an
  over-prediction. Their transition-metal (d-electron) physics is poorly captured by averaged properties.
- **Band gap is not sensor performance.** Selectivity, response and recovery depend on surface chemistry,
  defects, grain size and operating temperature, none of which is modelled.
- **The 2–4 eV window is a guideline, not a law.** CuO and NiO are working sensor materials outside or at
  its edges.

## Next steps
1. **Structure-based features** (e.g. from crystal structures, or graph neural networks) to separate
   polymorphs and capture bonding.
2. **Materials Project DFT data:** check stability (energy above hull) of candidates and use DFT gaps as
   an additional feature or for transfer learning, correcting for DFT's known underestimation of gaps.
3. **Surface properties:** adsorption energies of O₂ and target gases, work function, and surface
   oxygen-vacancy formation energy, which are closer to what actually controls sensing.
4. **Better uncertainty** (e.g. quantile regression or conformal prediction) and cleaner labels.

## Repository layout
```
src/data.py        load and clean matbench_expt_gap, reference oxides, strict-oxide test
src/features.py    Magpie featurisation with a CSV cache
src/evaluate.py    CV splitters, run_cv, fixed folds, parity plots
src/models.py      TwoStepGap (classifier + non-metal regressor)
notebooks/         01_explore → 02_featurise_and_baseline → 03_model_comparison → 04_oxide_screening
figures/, results/ outputs written by the notebooks
data/              downloaded dataset and feature cache (git-ignored)
```

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/01_explore.ipynb
# ...then 02, 03 and 04 in order
```
Developed with Python 3.14 on Windows. The dataset is downloaded automatically on first run.

## References
- Dunn, A., Wang, Q., Ganose, A., Dopp, D., Jain, A. (2020). Benchmarking materials property prediction
  methods: the Matbench test set and Automatminer reference algorithm. *npj Computational Materials* 6, 138.
  doi:10.1038/s41524-020-00406-3
- Zhuo, Y., Mansouri Tehrani, A., Brgoch, J. (2018). Predicting the band gaps of inorganic solids by machine
  learning. *J. Phys. Chem. Lett.* 9(7), 1668–1673. doi:10.1021/acs.jpclett.8b00124
- Ward, L., Agrawal, A., Choudhary, A., Wolverton, C. (2016). A general-purpose machine learning framework
  for predicting properties of inorganic materials. *npj Computational Materials* 2, 16028.

## Author
Samira Kabir Rima · ORCID 0000-0003-1594-2554
