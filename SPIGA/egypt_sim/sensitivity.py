"""Sensitivity and uncertainty analysis.

- Monte Carlo: Latin hypercube sampling of the uncertain parameters, one model run per sample,
  giving ranges (percentile bands) for each output.
- Tornado: one parameter at a time at its low and high value, others at base.
- Importance: Spearman rank correlation between each sampled parameter and the final value of an output.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
import pandas as pd

from .data import ModelData
from .model import Settings, run


@dataclass
class UParam:
    key: str            # Settings field, or "x:<data item>" for a multiplier on input data
    label: str
    low: float
    high: float
    log: bool = False   # sample uniformly in log space (for wide multiplier ranges)
    note: str = ""


# Default uncertain parameters and ranges (editable in the app).
DEFAULT_PARAMS = [
    UParam("epsilon", "Epsilon (factor elasticity)", 0.2, 0.8, note="Padovano uses one common value; not estimated"),
    UParam("epsilon_net", "EpsilonNet (networks outside)", 0.0, 1.0, note="strength of the migration-chain loop"),
    UParam("theta_abroad", "ThetaAbroad", 0.7, 1.0, note="economic share of emigration abroad (assumption 0.9)"),
    UParam("ku", "KU (unemployment response)", 0.25, 1.0),
    UParam("beta", "Beta (destination size in Attr)", 0.0, 0.5),
    UParam("x:return_rate", "ReturnRate ×", 0.5, 4.0, log=True, note="ELMPS gives 0.03 vs 0.125 depending on method"),
    UParam("x:abroad_rate", "AbroadRate ×", 0.75, 1.5, note="ELMPS emigrant stock is a lower bound"),
    UParam("x:inter_out_rate", "InterOutRate ×", 0.75, 1.25, note="inter-zone moves 2013-2022"),
    UParam("x:migration_normal", "MigrationNormal RU/UR ×", 0.75, 1.25, note="rural↔urban within zones"),
    UParam("x:birth_rate", "BirthRate ×", 0.9, 1.1, note="CAPMAS 2023, same in all zones"),
    UParam("reclass_rate", "ReclassRate (1/yr)", 0.0009, 0.0027, note="calibrated 0.0018 to census urban-share trend 2006-2017"),
    UParam("birth_trend", "BirthTrend (%/yr)", -5.0, -1.6, note="CAPMAS 2023-25 fit −4.0; UN WPP slope −1.6"),
]


def params_table(params: list[UParam] = DEFAULT_PARAMS) -> pd.DataFrame:
    return pd.DataFrame([{"use": True, "key": p.key, "parameter": p.label, "low": p.low, "high": p.high,
                          "log": p.log, "note": p.note} for p in params])


def params_from_table(df: pd.DataFrame) -> list[UParam]:
    out = []
    for r in df.itertuples():
        if bool(r.use) and float(r.high) > float(r.low):
            out.append(UParam(r.key, r.parameter, float(r.low), float(r.high), bool(r.log), r.note))
    return out


def base_value(p: UParam, settings: Settings) -> float:
    return float(getattr(settings, p.key)) if not p.key.startswith("x:") else 1.0


def apply(settings: Settings, data: ModelData, values: dict[str, float]) -> tuple[Settings, ModelData]:
    """Returns a copy of settings and data with the sampled values applied."""
    s = replace(settings)
    d = None
    for key, v in values.items():
        if not key.startswith("x:"):
            setattr(s, key, float(v))
            continue
        if d is None:
            d = data.copy()
        item = key[2:]
        if item == "return_rate":
            d.zone["return_rate"] = d.zone["return_rate"] * v
        elif item == "abroad_rate":
            for c in ("abroad_rate_rural", "abroad_rate_urban"):
                d.zone[c] = d.zone[c] * v
        elif item == "inter_out_rate":
            for c in ("inter_out_rate_rural", "inter_out_rate_urban"):
                d.zone[c] = d.zone[c] * v
        elif item == "birth_rate":
            for c in ("birth_rate_rural", "birth_rate_urban"):
                d.zone[c] = d.zone[c] * v
        elif item == "migration_normal":
            for c in ("MigrationNormalRU", "MigrationNormalUR"):
                d.scalar[c] = d.scalar[c] * v
        else:
            raise KeyError(f"Unknown data multiplier: {key}")
    return s, (d if d is not None else data)


# ---------------------------------------------------------------- outputs
METRICS = {
    "Population (M)": "national population Rural + Urban, millions",
    "Urban share (%)": "Urban / (Rural + Urban)",
    "Abroad total (M)": "stock of Egyptians abroad, millions",
    "Prop Upper Egypt": "internal migration propensity, Upper Egypt",
    "PropAbroad Upper Egypt": "emigration propensity, Upper Egypt",
    "Net inter-zone Upper Egypt (k/yr)": "InterIn − InterOut, thousands per year",
    "Net inter-zone Greater Cairo (k/yr)": "InterIn − InterOut, thousands per year",
    "Urban Greater Cairo (M)": "Urban stock of Greater Cairo, millions",
}


def metrics(res: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Yearly series of each output metric."""
    nat = res["national"]
    z = res["zones"]
    yearly = (nat["time"] - nat["time"].round()).abs() < 1e-6
    nat = nat[yearly]
    times = nat["time"].to_numpy()
    zy = z[z["time"].isin(times)]
    up = zy[zy.zone == "RuralUpperEgypt"].set_index("time").loc[times]
    ca = zy[zy.zone == "GreaterCairo"].set_index("time").loc[times]
    out = {
        "Population (M)": nat["PopTotal"].to_numpy() / 1e6,
        "Urban share (%)": 100 * nat["UrbanShare"].to_numpy(),
        "Abroad total (M)": nat["Abroad"].to_numpy() / 1e6,
        "Prop Upper Egypt": up["Prop"].to_numpy(),
        "PropAbroad Upper Egypt": up["PropAbroad"].to_numpy(),
        "Net inter-zone Upper Egypt (k/yr)": (up["InterIn"] - up["InterOut"]).to_numpy() / 1e3,
        "Net inter-zone Greater Cairo (k/yr)": (ca["InterIn"] - ca["InterOut"]).to_numpy() / 1e3,
        "Urban Greater Cairo (M)": ca["Urban"].to_numpy() / 1e6,
    }
    return times, out


def _run_values(settings, data, values):
    s, d = apply(settings, data, values)
    return metrics(run(s, d, record_every=1.0))


# ---------------------------------------------------------------- sampling
def latin_hypercube(params: list[UParam], n: int, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = {}
    for p in params:
        u = (rng.permutation(n) + rng.random(n)) / n   # one point in each of n strata
        if p.log:
            lo, hi = np.log(p.low), np.log(p.high)
            cols[p.key] = np.exp(lo + u * (hi - lo))
        else:
            cols[p.key] = p.low + u * (p.high - p.low)
    return pd.DataFrame(cols)


def monte_carlo(settings: Settings, data: ModelData, params: list[UParam], n: int = 200, seed: int = 1,
                progress: Callable[[float], None] | None = None) -> dict:
    samples = latin_hypercube(params, n, seed)
    times, base = _run_values(settings, data, {})
    out = {m: np.empty((n, len(times))) for m in METRICS}
    for i, row in enumerate(samples.itertuples(index=False)):
        _, m = _run_values(settings, data, dict(zip(samples.columns, row)))
        for k in METRICS:
            out[k][i] = m[k]
        if progress:
            progress((i + 1) / n)
    return {"samples": samples, "times": times, "years": settings.start_year + times,
            "outputs": out, "base": base, "params": params}


def bands(mc: dict, metric: str) -> pd.DataFrame:
    a = mc["outputs"][metric]
    q = np.percentile(a, [5, 25, 50, 75, 95], axis=0)
    return pd.DataFrame({"year": mc["years"], "p5": q[0], "p25": q[1], "median": q[2], "p75": q[3],
                         "p95": q[4], "base": mc["base"][metric]})


def final_summary(mc: dict) -> pd.DataFrame:
    rows = []
    for m in METRICS:
        a = mc["outputs"][m][:, -1]
        rows.append({"output": m, "base": mc["base"][m][-1], "p5": np.percentile(a, 5),
                     "median": np.median(a), "p95": np.percentile(a, 95),
                     "range 90% (p95−p5)": np.percentile(a, 95) - np.percentile(a, 5)})
    return pd.DataFrame(rows)


def importance(mc: dict, metric: str) -> pd.DataFrame:
    """Spearman rank correlation of each parameter with the final value of the metric."""
    y = pd.Series(mc["outputs"][metric][:, -1]).rank()
    rows = []
    for p in mc["params"]:
        x = mc["samples"][p.key].rank()
        r = float(np.corrcoef(x, y)[0, 1]) if y.std() > 0 and x.std() > 0 else 0.0
        rows.append({"parameter": p.label, "spearman": r})
    return pd.DataFrame(rows).sort_values("spearman", key=np.abs, ascending=False)


def tornado(settings: Settings, data: ModelData, params: list[UParam],
            progress: Callable[[float], None] | None = None) -> dict:
    """One-at-a-time: final value of every metric with each parameter at low and at high."""
    _, base = _run_values(settings, data, {})
    rows = []
    for i, p in enumerate(params):
        _, lo = _run_values(settings, data, {p.key: p.low})
        _, hi = _run_values(settings, data, {p.key: p.high})
        for m in METRICS:
            rows.append({"parameter": p.label, "metric": m, "low value": p.low, "high value": p.high,
                         "base param": base_value(p, settings), "output at low": lo[m][-1],
                         "output at high": hi[m][-1], "base output": base[m][-1]})
        if progress:
            progress((i + 1) / len(params))
    return {"table": pd.DataFrame(rows)}
