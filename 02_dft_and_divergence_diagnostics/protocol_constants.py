"""Frozen periodic-table constants, cohort definitions, and pre-registered statistical thresholds.

Implements the exact definitions from Main Text Sections 2.1-2.3 and Supporting Information
Sections S2, S5, S7, S8, and S9 (amendment_029 / amendment_032 / amendment_033).
"""
from __future__ import annotations

ELEMENTS_118: tuple[str, ...] = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)

SYMBOL_TO_Z: dict[str, int] = {sym: idx + 1 for idx, sym in enumerate(ELEMENTS_118)}
Z_TO_SYMBOL: dict[int, str] = {idx + 1: sym for idx, sym in enumerate(ELEMENTS_118)}

# Metallic elements set (89 elements across Z=1..118) used uniformly across Layers (iii), fold 0, and JARVIS
METALS: frozenset[int] = frozenset(
    {
        3, 4, 11, 12, 13,
        *range(19, 32),
        *range(37, 51),
        *range(55, 85),
        *range(87, 117),
    }
)
METAL_SYMBOLS: frozenset[str] = frozenset(Z_TO_SYMBOL[z] for z in METALS)

# Eight common electronegative anions {N, O, F, S, Cl, Se, Br, I}
ANIONS: frozenset[int] = frozenset({7, 8, 9, 16, 17, 34, 35, 53})
ANION_SYMBOLS: frozenset[str] = frozenset(Z_TO_SYMBOL[z] for z in ANIONS)

# T1 (92D CGCNN / JARVIS-Tools) exact degenerate element groups
T1_ALIAS_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("La/Ce", ("La", "Ce")),
    ("Sm/Gd", ("Sm", "Gd")),
    ("Ho/Er", ("Ho", "Er")),
    ("Th/Np", ("Th", "Np")),
    ("Am/Cm", ("Am", "Cm")),
    ("Bk/Cf/Es/Fm", ("Bk", "Cf", "Es", "Fm")),
)

# 24 f-block elements covered in external database 3-layer summaries
TARGET_24_FBLOCK_ELEMENTS: tuple[str, ...] = (
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
)

# Pre-registered thresholds and RNG seeds
COVERAGE_MIN_N: int = 30
GAP_THRESHOLD_EV: float = 0.10
LAYER_I_ABS_DIFF_THRESHOLD: float = 0.10
LAYER_II_W1_THRESHOLD_EV: float = 0.50
LAYER_III_W1_THRESHOLD_EV: float = 0.50
SENSITIVITY_W1_THRESHOLD_EV: float = 0.25
SUPP_OQMD_DELTA_W1_THRESHOLD_EV: float = 0.30
PERM_P_ALPHA: float = 0.01
N_RESAMPLES: int = 10_000
RNG_SEED: int = 20261121
CLUSTER_BOOTSTRAP_SEED: int = 20261113

# Official ALIGNN 2021 split parameters (usnistgov/alignn v2021.11.16)
ALIGNN_SPLIT_SEED: int = 123
ALIGNN_VAL_RATIO: float = 0.10
ALIGNN_TEST_RATIO: float = 0.10


def parse_element_z(symbol: str) -> int:
    clean = symbol.strip()
    if clean not in SYMBOL_TO_Z:
        raise ValueError(f"Unknown chemical element symbol: {symbol!r}")
    return SYMBOL_TO_Z[clean]
