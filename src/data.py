"""Loading and light cleaning of the matbench_expt_gap dataset."""
from pathlib import Path

import pandas as pd
from matminer.datasets import load_dataset
from pymatgen.core import Composition, Element

# Repo root = one level above src/. Cached files go in <repo>/data/.
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Known metal-oxide gas-sensing materials we keep coming back to.
REFERENCE_OXIDES = ["SnO2", "ZnO", "WO3", "In2O3", "TiO2", "NiO", "CuO"]


def load_raw() -> pd.DataFrame:
    """Download (first time only) and return the raw dataset.

    Columns: 'composition' (formula string) and 'gap expt' (eV).
    matminer stores the downloaded .json.gz in data/ so it is not re-downloaded.
    """
    DATA_DIR.mkdir(exist_ok=True)
    return load_dataset("matbench_expt_gap", data_home=str(DATA_DIR))


def is_strict_oxide(comp: Composition) -> bool:
    """True if the compound has O and every other element is a metal or metalloid.

    SnO2, ZnFe2O4, SiO2 -> True.  Na2SO4 (S is a non-metal), CaCO3, LiOH (H) -> False.
    """
    others = [el for el in comp.elements if el.symbol != "O"]
    if Element("O") not in comp.elements or not others:
        return False
    return all(el.is_metal or el.is_metalloid for el in others)


def load_clean() -> pd.DataFrame:
    """Raw data plus helper columns used throughout the project.

    Added columns:
      formula      : the original string, renamed for readability
      gap          : experimental band gap in eV (renamed from 'gap expt')
      comp         : pymatgen Composition object
      reduced      : reduced formula (e.g. 'Fe4O6' -> 'Fe2O3'), for spotting duplicates
      n_elements   : number of distinct elements (2 = binary, 3 = ternary, ...)
      is_metal     : gap == 0
      contains_O   : oxygen present anywhere in the formula
      is_oxide     : strict oxide, see is_strict_oxide()
    """
    df = load_raw().rename(columns={"composition": "formula", "gap expt": "gap"})
    df["comp"] = df["formula"].apply(Composition)
    df["reduced"] = df["comp"].apply(lambda c: c.reduced_formula)
    df["n_elements"] = df["comp"].apply(lambda c: len(c.elements))
    df["is_metal"] = df["gap"] == 0
    df["contains_O"] = df["comp"].apply(lambda c: Element("O") in c.elements)
    df["is_oxide"] = df["comp"].apply(is_strict_oxide)
    return df
