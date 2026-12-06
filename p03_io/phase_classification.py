"""Shared RegTPP phase aggregation helpers."""

import pandas as pd


PHASE_BUCKETS = {
    "glass": ["rt_glass", "quench_glass", "glass"],
    "olivine": ["rt_olivine", "olivine"],
    "pyroxene": [
        "rt_pyroxene",
        "orthopyroxene",
        "clinopyroxene",
        "pyroxene",
        "diopside",
        "pigeonite",
        "augite",
        "hedenbergite",
        "enstatite",
        "ferrosilite",
    ],
    "plagioclase": [
        "rt_plagioclase",
        "plagioclase",
        "anorthite",
        "albite",
        "labradorite",
        "bytownite",
    ],
    "k_feldspar": [
        "rt_k_feldspar",
        "rt_alkali_feldspar",
        "k_feldspar",
        "k feldspar",
        "k-feldspar",
        "alkali_feldspar",
        "alkali feldspar",
        "alkali-feldspar",
        "sanidine",
        "orthoclase",
        "microcline",
    ],
    "oxide_minerals": [
        "rt_oxide_minerals",
        "rt_rhm_oxide",
        "rhm_oxide",
        "oxide_minerals",
        "oxide minerals",
        "oxide-minerals",
        "oxide",
        "spinel",
        "chromite",
        "ulvospinel",
        "magnetite",
        "ilmenite",
        "hematite",
        "rutile",
        "pseudobrookite",
        "armalcolite",
    ],
    "liquid": ["liquid"],
}


def metadata_columns():
    """Columns that should not be treated as phase columns."""

    return [
        "T_C",
        "direction",
        "phase_source",
        "is_quenched",
        "cooling_regime",
        "T_aMelts_min_C",
        "T_quench_C",
        "index",
        "Pressure",
        "Temperature",
    ]


def get_phase_cols(df: pd.DataFrame, include_RT: bool = True) -> list:
    """Return phase columns, excluding metadata."""

    cols = [c for c in df.columns if c not in metadata_columns()]
    if not include_RT:
        cols = [c for c in cols if not c.startswith("RT_")]
    return cols


def get_liquid_cols(df: pd.DataFrame) -> list:
    """Return columns that represent liquid phases."""

    return [c for c in get_phase_cols(df) if "liquid" in c.lower()]


def simplify_phase_columns(
    phase_mass_df: pd.DataFrame,
    phase_buckets: dict = PHASE_BUCKETS,
    T_col: str = "T_C",
    direction_col: str = "direction",
) -> pd.DataFrame:
    """
    Group detailed RT/alphaMELTS phases into RegTPP's broad phase buckets.

    Unmatched alphaMELTS phases are retained as individual columns so that
    unexpected phases remain visible rather than being hidden in an ``other``
    category.
    """

    out = pd.DataFrame(index=phase_mass_df.index)

    for col in metadata_columns():
        if col == "is_quenched":
            continue
        if col in phase_mass_df.columns:
            out[col] = phase_mass_df[col]

    phase_cols = get_phase_cols(phase_mass_df, include_RT=True)
    used_cols = set()

    for bucket, patterns in phase_buckets.items():
        patterns_l = [p.lower() for p in patterns]
        matched_cols = [
            col
            for col in phase_cols
            if any(pattern in col.lower() for pattern in patterns_l)
        ]

        if matched_cols:
            out[bucket] = phase_mass_df[matched_cols].sum(
                axis=1,
                skipna=True,
                min_count=1,
            )
            used_cols.update(matched_cols)

    for col in phase_cols:
        if col not in used_cols:
            out[col] = phase_mass_df[col]

    return out
