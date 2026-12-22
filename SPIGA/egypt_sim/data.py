"""Loads data from the Excel files of the AnyLogic model.

Reads the same tables that AnyLogic imports into its Database:
  - parametros_zonas_anylogic.xlsx : zone_parameters, scalar_parameters, lookup_tables
  - escenarios_push_pull.xlsx      : factor_t0
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ZONES = ["RuralUpperEgypt", "RuralDelta", "GreaterCairo", "Alexandria", "SuezCanal"]
ZONE_LABELS = {
    "RuralUpperEgypt": "Upper Egypt",
    "RuralDelta": "Delta",
    "GreaterCairo": "Greater Cairo",
    "Alexandria": "Alexandria",
    "SuezCanal": "Suez Canal",
}
# 1 = rural zone (gets the "rural" sliders), 0 = urban. Same as IsRural in Conditions.
IS_RURAL = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
# Natural job growth by zone (JobsBase in Conditions).
JOBS_BASE = np.array([0.0155, 0.0154, 0.0116, 0.0092, 0.0116])

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ZONE_XLSX = DATA_DIR / "parametros_zonas_anylogic.xlsx"
SCEN_XLSX = DATA_DIR / "escenarios_push_pull.xlsx"

# Local copies may use abroad_* instead of emig_*. Both names are accepted.
_ALIASES = {
    "abroad_rate_rural": ["abroad_rate_rural", "emig_rate_rural"],
    "abroad_rate_urban": ["abroad_rate_urban", "emig_rate_urban"],
    "abroad_initial": ["abroad_initial", "emigrants_initial"],
}

DEST_COLS = ["dest_from_upper", "dest_from_delta", "dest_from_cairo", "dest_from_alex", "dest_from_suez"]


def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    for c in _ALIASES.get(name, [name]):
        if c in df.columns:
            return df[c].to_numpy(dtype=float)
    raise KeyError(f"Column '{name}' is missing in zone_parameters")


@dataclass
class ModelData:
    """All input data, as 5-zone arrays or scalars."""

    zone: dict[str, np.ndarray]          # zone_parameters columns
    scalar: dict[str, float]             # scalar_parameters
    lookups: dict[str, tuple[np.ndarray, np.ndarray]]
    factor_t0: dict[str, np.ndarray]     # factor_t0 (Conditions)
    dest: np.ndarray = field(default=None)  # dest[o, d] = share of those leaving o who go to d

    def copy(self) -> "ModelData":
        return ModelData(
            zone={k: v.copy() for k, v in self.zone.items()},
            scalar=dict(self.scalar),
            lookups={k: (x.copy(), y.copy()) for k, (x, y) in self.lookups.items()},
            factor_t0={k: v.copy() for k, v in self.factor_t0.items()},
            dest=self.dest.copy(),
        )


def read_tables(zone_xlsx=ZONE_XLSX, scen_xlsx=SCEN_XLSX) -> dict[str, pd.DataFrame]:
    """Reads the 4 input tables from the two Excel files (paths or uploaded files)."""
    return {
        "zone_parameters": pd.read_excel(zone_xlsx, sheet_name="zone_parameters"),
        "scalar_parameters": pd.read_excel(zone_xlsx, sheet_name="scalar_parameters"),
        "lookup_tables": pd.read_excel(zone_xlsx, sheet_name="lookup_tables"),
        "factor_t0": pd.read_excel(scen_xlsx, sheet_name="factor_t0"),
    }


def build_data(tables: dict[str, pd.DataFrame]) -> ModelData:
    """Turns the 4 tables into the arrays used by the engine."""
    zp = tables["zone_parameters"].set_index("zone_name").loc[ZONES]
    sp = tables["scalar_parameters"].set_index("param_name")["param_value"]
    lk = tables["lookup_tables"]
    f0 = tables["factor_t0"].set_index("zone_name").loc[ZONES]

    zone_cols = [
        "rural_initial", "urban_initial", "birth_rate_rural", "birth_rate_urban",
        "death_rate_rural", "death_rate_urban", "inter_out_rate_rural", "inter_out_rate_urban",
        "in_urban_share", "houses_initial", "abroad_rate_rural", "abroad_rate_urban",
        "abroad_initial", "return_rate", "return_rural_share",
    ]
    zone = {c: _col(zp, c) for c in zone_cols}
    # Column DestFromX[Zone] = destinations of people leaving X. dest[o, d].
    dest = np.vstack([zp[c].to_numpy(dtype=float) for c in DEST_COLS])

    lookups = {}
    for name, g in lk.groupby("table_name"):
        g = g.sort_values("x")
        lookups[name] = (g["x"].to_numpy(dtype=float), g["y"].to_numpy(dtype=float))

    factor_t0 = {c: f0[c].to_numpy(dtype=float) for c in
                 ["pop0", "unemp0", "wage0", "services0", "safe0", "natives_out0", "theta"]}
    return ModelData(zone=zone, scalar={k: float(v) for k, v in sp.items()},
                     lookups=lookups, factor_t0=factor_t0, dest=dest)


EMPTY_PREFIX = "Empty input cells:"


def check_tables(tables: dict[str, pd.DataFrame]) -> list[str]:
    """Simple checks on edited data. Returns a list of warnings (empty = OK)."""
    warn = []
    empty = []
    for name, df in tables.items():
        for c in df.columns:
            if c in ("unit", "agent", "meaning"):
                continue
            n = int(df[c].isna().sum())
            if n:
                empty.append(f"{name}.{c} ({n})")
    if empty:
        warn.append(EMPTY_PREFIX + " " + ", ".join(empty) + ". Fill them in the **AI data agent** tab or by hand; "
                    "until then the results use the last complete data.")
    zp = tables["zone_parameters"].set_index("zone_name")
    missing = [z for z in ZONES if z not in zp.index]
    if missing:
        return [f"zone_parameters is missing zones: {missing}"]
    for c in DEST_COLS:
        tot = zp.loc[ZONES, c].sum()
        if abs(tot - 1) > 0.01:
            warn.append(f"{c} sums to {tot:.3f} (should be 1): some migrants are lost or created.")
    for c in zp.columns:
        if c != "zone_index" and pd.api.types.is_numeric_dtype(zp[c]) and (zp.loc[ZONES, c] < 0).any():
            warn.append(f"{c} has negative values.")
    f0 = tables["factor_t0"].set_index("zone_name")
    for c in ["pop0", "wage0", "services0", "safe0", "natives_out0"]:
        if c in f0 and (f0.loc[ZONES, c] <= 0).any():
            warn.append(f"factor_t0.{c} must be > 0 (it is a divisor).")
    return warn


def load_data(zone_xlsx: str | Path = ZONE_XLSX, scen_xlsx: str | Path = SCEN_XLSX) -> ModelData:
    return build_data(read_tables(zone_xlsx, scen_xlsx))
