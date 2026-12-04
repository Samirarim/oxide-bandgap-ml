# Oxide Band-Gap ML: screening metal oxides for gas sensing

## Motivation
Low-cost chemiresistive gas sensors, widely used for air-quality monitoring, are typically built from
metal-oxide semiconductors (e.g. SnO₂, ZnO, WO₃). Band gap is a first-pass screening property for such
materials. This project trains machine-learning models to predict band gaps from chemical composition
alone, then uses them to rank candidate oxides for gas-sensing applications.

## Data
- `matbench_expt_gap` (~4,600 experimentally measured band gaps), loaded via `matminer`.

## Method
1. Composition featurisation (Magpie elemental-property features).
2. Baseline model: gradient boosting; comparison with a second model.
3. Evaluation: k-fold cross-validation, MAE.
4. Screening: predict band gaps for binary/ternary oxides; compare top candidates with known sensing oxides.

## Results
_In progress._

## Limitations
_To be added: e.g. composition-only features ignore crystal structure and polymorphs._

## Author
Samira Kabir Rima · ORCID 0000-0003-1594-2554
