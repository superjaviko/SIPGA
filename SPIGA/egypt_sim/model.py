"""Simulation engine: Python replica of the AnyLogic System Dynamics model
(EgyptEmigrationSDV2_6Flow11). Variable names follow AnyLogic.

Sectors
  Population    : MigrationFactor = GenderFactor * EducationFactor * EmploymentFactor
  Governorate   : stocks Rural[Zone], Urban[Zone], Abroad[Zone] and their flows
  HousingSector : stock Houses[Zone]
  Conditions    : push-pull factors (Padovano steps 6-13), stock NativesOut[Zone]

Integration: Euler, fixed step dt (AnyLogic: 0.01 years), time unit = years.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields

import numpy as np
import pandas as pd

from .data import IS_RURAL, JOBS_BASE, ZONES, ModelData, load_data


@dataclass
class Settings:
    """Values of the "Scenarios config" menu (sliders) + advanced parameters.

    Percentage sliders are in %/year, as in AnyLogic (divided by 100 inside).
    """

    # --- Economic factors (%/year) ---
    work_rural: float = 0.0      # jobs above/below natural growth
    work_urban: float = 0.0
    income_rural: float = 0.0    # real wage
    income_urban: float = 0.0
    price_rural: float = 0.0     # bread price (%/year); 0 = no change
    price_urban: float = 0.0
    land_rural: float = 0.0      # farm margin (rural zones only)
    housing_mult: float = 1.0    # multiplies construction (ConstructionMult)
    # --- Social factors (%/year) ---
    services_rural: float = 0.0
    services_urban: float = 0.0
    safety_rural: float = 0.0
    safety_urban: float = 0.0
    # --- Abroad (multipliers) ---
    abroad_pull: float = 1.0
    return_mult: float = 1.0
    abroad_attraction: float = 1.0
    # --- Advanced ---
    epsilon: float = 0.5
    epsilon_net: float = 0.5
    beta: float = 0.0
    ku: float = 0.5
    theta_abroad: float = 0.9
    # --- Demography (calibrated) ---
    reclass_rate: float = 0.0018 # 1/year, rural -> urban reclassification (ReclassRate), not affected by Prop/housing
    birth_trend: float = -4.0    # %/year change of BirthRateRural/Urban (BirthTrend), fitted to CAPMAS births 2023-2025
    # --- Simulation ---
    years: float = 5.0
    dt: float = 0.01
    start_year: int = 2023
    # --- Compatibility with the current .alp (see docs/technical_notes.md, "Differences") ---
    anylogic_urban_birth_bug: bool = False   # BirthRateUrban = zoneArray("birth_rate_rural")
    anylogic_abroad_plus_mf: bool = False    # RuralToAbroad = ... + MigrationFactor

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def field_names(cls) -> list[str]:
        return [f.name for f in fields(cls)]


# Values of buttons S1, S2, S3 (= AnyLogic function loadScenario).
SCENARIOS = {
    1: ("S1 Continuity", {}),
    2: ("S2 Rural Resilience", dict(work_rural=0.5, income_rural=2, land_rural=2,
                                     services_rural=2, safety_rural=0.5, return_mult=1.1)),
    3: ("S3 Problematic", dict(work_rural=-0.5, work_urban=-0.5, income_rural=-4, income_urban=-4,
                                housing_mult=0.8, land_rural=-3, safety_rural=-1, safety_urban=-1,
                                abroad_pull=1.2, return_mult=0.8)),
}


def scenario_settings(s: int, **overrides) -> Settings:
    base = Settings(**SCENARIOS[s][1])
    for k, v in overrides.items():
        setattr(base, k, v)
    return base


def migration_factor(sp: dict) -> dict:
    """Sector Population."""
    g = sp["ShareFemale"] * sp["IndexFemale"] + (1 - sp["ShareFemale"]) * sp["IndexMale"]
    e = (sp["ShareLowEdu"] * sp["IndexLowEdu"] + sp["ShareMidEdu"] * sp["IndexMidEdu"]
         + sp["ShareHighEdu"] * sp["IndexHighEdu"])
    m = sp["ShareUnemployed"] * sp["IndexUnemployed"] + (1 - sp["ShareUnemployed"]) * sp["IndexEmployed"]
    return dict(GenderFactor=g, EducationFactor=e, EmploymentFactor=m, MigrationFactor=g * e * m)


def _mix(rural_val: float, urban_val: float) -> np.ndarray:
    """Spreads one rural and one urban value over the 5 zones (IsRural)."""
    return IS_RURAL * rural_val + (1 - IS_RURAL) * urban_val


# Per-zone variables saved in the output.
ZONE_VARS = [
    "Rural", "Urban", "Abroad", "Houses", "NativesOut", "PopZone",
    "RuralBirths", "UrbanBirths", "RuralDeaths", "UrbanDeaths", "RuralToUrban", "UrbanToRural",
    "Reclassification", "InterOut", "InterIn", "RuralToAbroad", "UrbanToAbroad", "RuralReturn", "UrbanReturn",
    "ConstructionRate", "DemolitionRate", "HouseholdsToHousesRatio", "AttractionDueToHousing",
    "Unemp", "Wage", "PriceIndex", "Income", "Services", "Safety",
    "XWork", "XIncome", "XHousing", "XLand", "XServices", "XSafety", "XNetworks",
    "CEcon", "CSoc", "PushEcon", "PushSoc", "PushIndex", "PushIndexAbroad", "Retention", "Attr",
    "Prop", "PropAbroad",
]


def run(settings: Settings | None = None, data: ModelData | None = None,
        record_every: float = 1 / 12) -> dict:
    """Runs the model. Returns a dict with:
        zones    : long DataFrame (time, year, zone, variables...)
        national : DataFrame with national totals by date
        population : Population sector factors
    record_every: how often (years) a row is saved (1/12 = monthly, like AnyLogic charts).
    """
    s = settings or Settings()
    d = data or load_data()
    z, sp, f0 = d.zone, d.scalar, d.factor_t0
    pop = migration_factor(sp)
    MF = pop["MigrationFactor"]

    # ---- parameters ----
    birth_u = z["birth_rate_rural"] if s.anylogic_urban_birth_bug else z["birth_rate_urban"]
    birth_r, death_r, death_u = z["birth_rate_rural"], z["death_rate_rural"], z["death_rate_urban"]
    lx, ly = d.lookups["AttractionDueToHousing"]
    cx, cy = d.lookups["ConstructionMultiplier"]
    dest = d.dest  # dest[o, d]
    hh_size = sp["HouseholdSize"]

    work = _mix(s.work_rural, s.work_urban) / 100
    inc = _mix(s.income_rural, s.income_urban) / 100
    price = _mix(s.price_rural, s.price_urban) / 100
    serv = _mix(s.services_rural, s.services_urban) / 100
    safe = _mix(s.safety_rural, s.safety_urban) / 100
    land = IS_RURAL * s.land_rural / 100

    # ---- stocks iniciales ----
    Rural = z["rural_initial"].copy()
    Urban = z["urban_initial"].copy()
    Abroad = z["abroad_initial"].copy()
    Houses = z["houses_initial"].copy()
    NativesOut = f0["natives_out0"].copy()

    n = int(round(s.years / s.dt))
    # saved steps: the one closest to each multiple of record_every (e.g. each month)
    n_rec = int(round(s.years / record_every))
    rec_steps = {int(round(m * record_every / s.dt)) for m in range(n_rec + 1)} | {n}
    rows = []

    for k in range(n + 1):
        t = k * s.dt
        # ===== HousingSector / Governorate: vivienda =====
        HouseholdsToHousesRatio = Urban / (Houses * hh_size)
        AttractionDueToHousing = np.interp(HouseholdsToHousesRatio, lx, ly)
        ConstructionMultiplier = np.interp(HouseholdsToHousesRatio, cx, cy)
        ConstructionRate = Houses * sp["ConstructionNormal"] * ConstructionMultiplier * s.housing_mult
        DemolitionRate = Houses * sp["DemolitionNormal"]

        # ===== Conditions =====
        PopZone = Rural + Urban
        PopRatio = PopZone / f0["pop0"]
        JobsIndex = np.exp((JOBS_BASE + work) * t)
        Unemp = np.clip(f0["unemp0"] + s.ku * (PopRatio / JobsIndex - 1), 0.01, 0.6)
        Wage = f0["wage0"] * np.exp(inc * t)
        PriceIndex = np.exp(price * t)
        Income = Wage * (1 - Unemp) / PriceIndex
        Services = np.minimum(100, f0["services0"] * np.exp(serv * t))
        Safety = np.minimum(100, f0["safe0"] * np.exp(safe * t))

        XWork = (1 - Unemp) / (1 - f0["unemp0"])
        XIncome = Income / (f0["wage0"] * (1 - f0["unemp0"]))
        XHousing = 1 / HouseholdsToHousesRatio
        XLand = np.exp(land * t)
        XServices = Services / f0["services0"]
        XSafety = Safety / f0["safe0"]
        XNetworks = NativesOut / f0["natives_out0"]

        CEcon = (XWork * XIncome * XHousing) ** s.epsilon
        CSoc = (XServices * XSafety) ** s.epsilon
        PushEcon = 1 / (CEcon * XLand ** s.epsilon)
        PushSoc = XNetworks ** s.epsilon_net / CSoc
        th = f0["theta"]
        PushIndex = th * PushEcon + (1 - th) * PushSoc
        PushIndexAbroad = (s.theta_abroad * PushEcon + (1 - s.theta_abroad) * PushSoc) * s.abroad_pull
        Retention = 1 / PushIndex
        Attr = PopRatio ** s.beta * CEcon * CSoc

        # ===== Governorate =====
        Prop = MF * PushIndex
        PropAbroad = MF * PushIndexAbroad

        # Rates in the Excel are 2023 averages, so the trend is centred on mid-2023 (t = 0.5).
        BirthTrendFactor = np.exp(s.birth_trend / 100 * (t - 0.5))
        RuralBirths = Rural * birth_r * BirthTrendFactor
        UrbanBirths = Urban * birth_u * BirthTrendFactor
        RuralDeaths = Rural * death_r
        UrbanDeaths = Urban * death_u
        RuralToUrban = Rural * sp["MigrationNormalRU"] * AttractionDueToHousing * Prop
        Reclassification = Rural * s.reclass_rate   # villages that become urban; calibrated to census urban share
        UrbanToRural = Urban * sp["MigrationNormalUR"] / AttractionDueToHousing * Prop

        RuralOutInter = Rural * z["inter_out_rate_rural"] * Prop
        UrbanOutInter = Urban * z["inter_out_rate_urban"] * Prop
        InterOut = RuralOutInter + UrbanOutInter
        # Origin-constrained gravity (step 9): Den[o] = sum_d dest[o,d]*Attr[d]
        Den = dest @ Attr
        InterIn = Attr * ((InterOut / Den) @ dest)
        RuralInInter = InterIn * (1 - z["in_urban_share"])
        UrbanInInter = InterIn * z["in_urban_share"]

        RuralToAbroad = Rural * z["abroad_rate_rural"] * PropAbroad * s.abroad_attraction
        if s.anylogic_abroad_plus_mf:
            RuralToAbroad = RuralToAbroad + MF
        UrbanToAbroad = Urban * z["abroad_rate_urban"] * PropAbroad * s.abroad_attraction
        RuralReturn = Abroad * z["return_rate"] * z["return_rural_share"] * s.return_mult
        UrbanReturn = Abroad * z["return_rate"] * (1 - z["return_rural_share"]) * s.return_mult

        Departures = InterOut + RuralToAbroad + UrbanToAbroad
        NewOut = Departures

        if k in rec_steps:
            loc = locals()
            for i, zn in enumerate(ZONES):
                r = {"time": round(t, 6), "year": s.start_year + t, "zone": zn}
                for v in ZONE_VARS:
                    r[v] = float(loc[v][i])
                rows.append(r)
        if k == n:
            break

        # ===== Euler integration =====
        dRural = (RuralBirths - RuralDeaths - RuralToUrban - Reclassification + UrbanToRural - RuralOutInter
                  + RuralInInter - RuralToAbroad + RuralReturn)
        dUrban = (UrbanBirths - UrbanDeaths + RuralToUrban + Reclassification - UrbanToRural - UrbanOutInter
                  + UrbanInInter - UrbanToAbroad + UrbanReturn)
        dAbroad = RuralToAbroad + UrbanToAbroad - RuralReturn - UrbanReturn
        dHouses = ConstructionRate - DemolitionRate
        Rural = Rural + s.dt * dRural
        Urban = Urban + s.dt * dUrban
        Abroad = Abroad + s.dt * dAbroad
        Houses = Houses + s.dt * dHouses
        NativesOut = NativesOut + s.dt * NewOut

    zones = pd.DataFrame(rows)
    national = national_totals(zones)
    return {"zones": zones, "national": national, "population": pop, "settings": s}


def national_totals(zones: pd.DataFrame) -> pd.DataFrame:
    flows = ["Rural", "Urban", "Abroad", "Houses", "RuralBirths", "UrbanBirths", "RuralDeaths",
             "UrbanDeaths", "RuralToUrban", "Reclassification", "UrbanToRural", "InterOut", "RuralToAbroad",
             "UrbanToAbroad", "RuralReturn", "UrbanReturn"]
    g = zones.groupby(["time", "year"], as_index=False)[flows].sum()
    g["PopTotal"] = g["Rural"] + g["Urban"]
    g["PopWithAbroad"] = g["PopTotal"] + g["Abroad"]
    g["UrbanShare"] = g["Urban"] / g["PopTotal"]
    g["PopGrowthPct"] = 100 * (g["PopTotal"] / g["PopTotal"].iloc[0] - 1)
    return g


def summary_table(res: dict, at_time: float | None = None) -> pd.DataFrame:
    """Values by zone at one time (default: the end)."""
    z = res["zones"]
    t = z["time"].max() if at_time is None else z["time"].iloc[(z["time"] - at_time).abs().argmin()]
    snap = z[z["time"] == t].set_index("zone")
    cols = ["Rural", "Urban", "Abroad", "Houses", "Prop", "PropAbroad", "Attr", "Retention",
            "Unemp", "InterIn", "InterOut"]
    out = snap[cols].copy()
    out["NetInter"] = snap["InterIn"] - snap["InterOut"]
    return out
