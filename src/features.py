"""Magpie composition features, cached to data/ so they are computed only once."""
import pandas as pd
from matminer.featurizers.composition import ElementProperty
from matminer.featurizers.conversions import StrToComposition

from src.data import DATA_DIR

CACHE = DATA_DIR / "magpie_features.csv"


def magpie_featurizer() -> ElementProperty:
    """22 elemental properties x 6 statistics (min, max, range, mean, avg_dev, mode) = 132 features."""
    ep = ElementProperty.from_preset("magpie")
    ep.set_n_jobs(1)  # single process: avoids Windows multiprocessing issues in notebooks, still fast enough
    return ep


def featurize(formulas: pd.Series, use_cache: bool = True) -> pd.DataFrame:
    """Return a DataFrame of Magpie features, one row per formula (index = formula string).

    If data/magpie_features.csv exists and covers all requested formulas, it is reused.
    """
    formulas = pd.Series(formulas, name="formula").reset_index(drop=True)

    if use_cache and CACHE.exists():
        # round_trip = read floats back bit-for-bit, so cached and fresh features give identical results
        cached = pd.read_csv(CACHE, index_col="formula", float_precision="round_trip")
        if set(formulas).issubset(cached.index):
            return cached.loc[formulas]

    # 1) string -> pymatgen Composition, 2) Composition -> 132 numbers
    to_comp = StrToComposition(target_col_id="composition")
    to_comp.set_n_jobs(1)  # matminer uses multiprocessing by default; keep everything in one process
    df = to_comp.featurize_dataframe(formulas.to_frame(), "formula", pbar=False)
    df = magpie_featurizer().featurize_dataframe(df, "composition", pbar=False)

    X = df.drop(columns="composition").set_index("formula")
    X.columns = [c.replace("MagpieData ", "") for c in X.columns]  # shorter names, e.g. 'mean Electronegativity'
    if use_cache:
        DATA_DIR.mkdir(exist_ok=True)
        X.to_csv(CACHE)
    return X
