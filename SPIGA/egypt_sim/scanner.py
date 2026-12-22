"""Fast data scanner: finds the model's input parameters in source files, without an LLM.

The model has a fixed list of inputs (PATTERNS). For each uploaded file the scanner:
  1. finds the header row and the layout of every table (governorates or zones as rows, zones as
     columns, or national data; long format with an indicator column, or wide with one column per indicator);
  2. looks for each parameter by its exact model name (RuralInitial, rural_initial, InterOutRateRural...)
     or by usual indicator codes and labels (POP_EST, UNEMP_RATE, SP.DYN.CBRT.IN, "crude birth rate"...);
  3. filters area (urban/rural/total) and year (2023 or the closest), converts units (%, per 1000) and
     turns governorates into the 5 zones (sum or population-weighted mean);
  4. keeps the best match for each parameter.

`scan()` returns one row per parameter (found / partial / missing, values, source, how it was matched),
`apply_scan()` writes the found values into the input tables, and `HINTS` says where to find the missing ones.
Runs in seconds; the LLM agent (agent.py) is only an optional extra for what is still missing.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .agent import Source, gov_to_zone
from .data import ZONES

TARGET_YEAR = 2023


def norm(x) -> str:
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


# ---------------------------------------------------------------- patterns
@dataclass
class Pattern:
    field: str            # "table:column" or "scalar_parameters:Name"
    label: str
    unit: str             # count | rate | frac | pct | money | size
    names: list[str]      # exact names (model column, AnyLogic parameter, ...), compared normalised
    keys: list[str] = field(default_factory=list)       # regex on indicator code/label/column name
    area: str | None = None                              # rural | urban | None (= total)
    agg: str = "wmean"    # sum (people, houses) or wmean (rates, shares)
    national_ok: bool = False   # a national value may be used for every zone
    compose: str = ""     # special rules: services (mean of 3), safe (100 - unsafe)
    flex: bool = False    # source quantity: zone values if the table has zones, else one national value
    hint: str = ""
    sex: str | None = None        # "female": take the women rows / label (default: both sexes)
    need: str = ""                # regex an AI-recognised label must match (e.g. it must be about the population)

    @property
    def table(self) -> str:
        return self.field.split(":")[0]

    @property
    def column(self) -> str:
        return self.field.split(":")[1]

    @property
    def is_zone(self) -> bool:
        return self.table in ("zone_parameters", "factor_t0")


_POP = [r"^pop_?est$", r"^population$", r"^pop$", r"estimated population", r"population.*(estimat|total)",
        r"^sp\.pop\.totl$", r"total population", r"^población$", r"^popolazione$"]
_BIRTH = [r"birth.?rate", r"\bcbr\b", r"crude birth", r"sp\.dyn\.cbrt", r"births? per 1,?000"]
_DEATH = [r"death.?rate", r"\bcdr\b", r"crude death", r"sp\.dyn\.cdrt", r"deaths? per 1,?000"]
_ELMPS = "ELMPS 2023 by governorate: elmps2023_governorates_long.csv or elmps2023_governorates.xlsx"
_CAPMAS_VITAL = "CAPMAS vital statistics (births/deaths per 1000 by urban/rural), or World Bank SP.DYN.CBRT.IN / SP.DYN.CDRT.IN"
_MIG = ("ELMPS migration module; in this project: anylogic/fuentes_tasas_migracion_elmps2023.xlsx "
        "(sheet Param_entre_zonas) or parametros_zonas_anylogic.xlsx")
_EDU = ("ELMPS educational attainment of adults; World Bank SE.SEC.CUAT.UP.ZS and SE.TER.CUAT.ST.ZS "
        "(population 25+ that completed at least upper secondary / tertiary). School completion rates are NOT valid")
_POPWORDS = r"pop|inhabit|resident|people|persons|habitant|poblaci|popolaz|total population"
_ABROAD = "ELMPS migration module (members abroad, returnees); in this project: parametros_zonas_anylogic.xlsx"

PATTERNS: list[Pattern] = [
    # ---- zone_parameters
    Pattern("zone_parameters:rural_initial", "Rural population 2023", "count",
            ["rural_initial", "RuralInitial", "init_pop_rural", "pop_rural", "Población rural 2023"],
            _POP, area="rural", agg="sum", hint=_ELMPS + " (POP_EST, Area = Rural); CAPMAS census"),
    Pattern("zone_parameters:urban_initial", "Urban population 2023", "count",
            ["urban_initial", "UrbanInitial", "init_pop_urban", "pop_urban", "Población urbana 2023"],
            _POP, area="urban", agg="sum", hint=_ELMPS + " (POP_EST, Area = Urban); CAPMAS census"),
    Pattern("zone_parameters:birth_rate_rural", "Birth rate, rural", "rate", ["birth_rate_rural", "BirthRateRural"],
            _BIRTH, area="rural", national_ok=True, hint=_CAPMAS_VITAL),
    Pattern("zone_parameters:birth_rate_urban", "Birth rate, urban", "rate", ["birth_rate_urban", "BirthRateUrban"],
            _BIRTH, area="urban", national_ok=True, hint=_CAPMAS_VITAL),
    Pattern("zone_parameters:death_rate_rural", "Death rate, rural", "rate", ["death_rate_rural", "DeathRateRural"],
            _DEATH, area="rural", national_ok=True, hint=_CAPMAS_VITAL),
    Pattern("zone_parameters:death_rate_urban", "Death rate, urban", "rate", ["death_rate_urban", "DeathRateUrban"],
            _DEATH, area="urban", national_ok=True, hint=_CAPMAS_VITAL),
    Pattern("zone_parameters:inter_out_rate_rural", "Inter-zone out-migration rate, rural", "rate",
            ["inter_out_rate_rural", "InterOutRateRural"], hint=_MIG),
    Pattern("zone_parameters:inter_out_rate_urban", "Inter-zone out-migration rate, urban", "rate",
            ["inter_out_rate_urban", "InterOutRateUrban"], hint=_MIG),
    Pattern("zone_parameters:in_urban_share", "Share of arrivals settling in cities", "frac",
            ["in_urban_share", "InUrbanShare", "InUrbanShare (usado en el modelo)"], hint=_MIG),
    Pattern("zone_parameters:houses_initial", "Urban houses 2023", "count",
            ["houses_initial", "HousesInitial", "urban_houses", "urban_households"], agg="sum",
            hint="Derived automatically = urban_initial ÷ HouseholdSize; or CAPMAS urban households"),
] + [
    Pattern(f"zone_parameters:{c}", f"Destinations of people leaving {z}", "frac", [c, a], hint=_MIG)
    for c, a, z in [("dest_from_upper", "DestFromUpper", "Upper Egypt"), ("dest_from_delta", "DestFromDelta", "Delta"),
                    ("dest_from_cairo", "DestFromCairo", "Greater Cairo"), ("dest_from_alex", "DestFromAlex", "Alexandria"),
                    ("dest_from_suez", "DestFromSuez", "Suez Canal")]
] + [
    Pattern("zone_parameters:abroad_rate_rural", "Emigration rate abroad, rural", "rate",
            ["abroad_rate_rural", "emig_rate_rural", "AbroadRateRural", "EmigRateRural"], hint=_ABROAD),
    Pattern("zone_parameters:abroad_rate_urban", "Emigration rate abroad, urban", "rate",
            ["abroad_rate_urban", "emig_rate_urban", "AbroadRateUrban", "EmigRateUrban"], hint=_ABROAD),
    Pattern("zone_parameters:abroad_initial", "Emigrants abroad 2023", "count",
            ["abroad_initial", "emigrants_initial", "AbroadInitial", "EmigrantsInitial"],
            [r"emigrants?.*(stock|abroad)", r"members? (living )?abroad.*(number|count|persons)"], agg="sum", hint=_ABROAD),
    Pattern("zone_parameters:return_rate", "Return rate of emigrants", "rate", ["return_rate", "ReturnRate"], hint=_ABROAD),
    Pattern("zone_parameters:return_rural_share", "Share of returnees settling in rural areas", "frac",
            ["return_rural_share", "ReturnRuralShare"], hint=_ABROAD),
    # ---- factor_t0 (push-pull factors in 2023)
    Pattern("factor_t0:pop0", "Total population 2023", "count", ["pop0"], hint="Derived automatically = rural + urban"),
    Pattern("factor_t0:unemp0", "Unemployment rate 15-64", "frac", ["unemp0", "unemp_rate", "UNEMP_RATE"],
            [r"^unemp_?rate$", r"unemployment rate(?!.*(youth|female|women|15-29|15-24))", r"sl\.uem\.totl"],
            hint=_ELMPS + " (UNEMP_RATE); CAPMAS labour force survey"),
    Pattern("factor_t0:wage0", "Mean monthly wage", "money", ["wage0", "wage_mean", "WAGE_MEAN"],
            [r"^wage_?mean$", r"mean (monthly )?wage"], hint=_ELMPS + " (WAGE_MEAN)"),
    Pattern("factor_t0:services0", "Services index (water, sewer, internet)", "pct", ["services0"],
            compose="services", hint=_ELMPS + " (TAP_WATER, SEWER, INTERNET)"),
    Pattern("factor_t0:safe0", "Feel safe at night", "pct", ["safe0"], compose="safe",
            hint=_ELMPS + " (UNSAFE_NIGHT)"),
    Pattern("factor_t0:family_near0", "Women with family nearby", "pct", ["family_near0", "family_nearby_w", "FAMILY_NEARBY_W"],
            [r"family.*(near|close)"], hint=_ELMPS + " (FAMILY_NEARBY_W)"),
    Pattern("factor_t0:natives_out0", "Natives living outside the zone", "count", ["natives_out0"], agg="sum",
            hint="ELMPS place of birth vs residence + emigrants abroad (computed in the project scripts)"),
    Pattern("factor_t0:theta", "Share of moves made for work", "frac", ["theta", "why_work", "WHY_WORK"],
            [r"^why_?work$", r"moved for work"], hint=_ELMPS + " (WHY_WORK)"),
    # ---- scalar_parameters
    Pattern("scalar_parameters:HouseholdSize", "Urban household size", "size", ["HouseholdSize", "hh_size_urban"],
            [r"^hh_?size$", r"household size"], area="urban", national_ok=True,
            hint="CAPMAS households (urban population ÷ urban households) or ELMPS HH_SIZE (Urban)"),
    Pattern("scalar_parameters:ShareFemale", "Share of women in the population", "frac", ["ShareFemale"],
            [r"sp\.pop\.totl\.fe\.zs", r"population, female \(%", r"(share|percent|%).*(women|female).*population",
             r"female.*(share|%).*population"], national_ok=True, need=_POPWORDS,
            hint="World Bank SP.POP.TOTL.FE.ZS; FAOSTAT Population (domain OA: Total Population - Female ÷ Both sexes); CAPMAS"),
    Pattern("scalar_parameters:ShareLowEdu", "Share of adults with low education (below upper secondary)", "frac",
            ["ShareLowEdu"], national_ok=True, hint=_EDU),
    Pattern("scalar_parameters:ShareMidEdu", "Share of adults with medium education (upper secondary, no tertiary)", "frac",
            ["ShareMidEdu"], national_ok=True, hint=_EDU),
    Pattern("scalar_parameters:ShareHighEdu", "Share of adults with tertiary education", "frac",
            ["ShareHighEdu"], national_ok=True, hint=_EDU),
    Pattern("scalar_parameters:ShareUnemployed", "Share of unemployed", "frac", ["ShareUnemployed"], national_ok=True,
            hint="ELMPS / CAPMAS labour force survey"),
    Pattern("scalar_parameters:MigrationNormalRU", "Rural→urban migration rate", "rate", ["MigrationNormalRU"],
            national_ok=True, hint=_MIG),
    Pattern("scalar_parameters:MigrationNormalUR", "Urban→rural migration rate", "rate", ["MigrationNormalUR"],
            national_ok=True, hint=_MIG),
    Pattern("scalar_parameters:ConstructionNormal", "House construction rate", "rate", ["ConstructionNormal"],
            national_ok=True, hint="CAPMAS housing statistics"),
    Pattern("scalar_parameters:DemolitionNormal", "House demolition rate", "rate", ["DemolitionNormal"],
            national_ok=True, hint="CAPMAS housing statistics"),
]
PATTERN_BY_FIELD = {p.field: p for p in PATTERNS}
HINTS = {p.field: p.hint for p in PATTERNS}

# ---------------------------------------------------------------- source quantities and derivation rules
# Things that are not model parameters themselves but let us compute them (e.g. rural = total - urban).
QUANTITIES: list[Pattern] = [
    Pattern("q:pop_total", "Total population", "count", ["pop_total", "total_population"],
            _POP, agg="sum", flex=True, need=_POPWORDS),
    Pattern("q:pop_urban", "Urban population (people)", "count", ["urban_population", "pop_urban", "Población urbana"],
            [r"^urban pop(ulation)?\s*$", r"^urban population(?!.*(%|share|percent|growth))", r"sp\.urb\.totl$",
             r"poblaci[oó]n urbana(?!.*%)", r"popolazione urbana(?!.*%)"], area="urban", agg="sum", flex=True),
    Pattern("q:pop_rural", "Rural population (people)", "count", ["rural_population", "pop_rural", "Población rural"],
            [r"^rural pop(ulation)?\s*$", r"^rural population(?!.*(%|share|percent|growth))", r"sp\.rur\.totl$",
             r"poblaci[oó]n rural(?!.*%)", r"popolazione rurale(?!.*%)"], area="rural", agg="sum", flex=True),
    Pattern("q:urban_share", "Urban share of the population", "frac", ["urban_pct", "urban_share", "Urban Pop %"],
            [r"urban pop(ulation)?\s*(%|\(%|share|percent)", r"^urban_?pct$", r"sp\.urb\.totl\.in\.zs",
             r"urbani[sz]ation rate", r"% urban", r"(share|percent).*urban"], area="urban", flex=True),
    Pattern("q:rural_share", "Rural share of the population", "frac", ["rural_pct", "rural_share", "Rural Pop %"],
            [r"rural pop(ulation)?\s*(%|\(%|share|percent)", r"sp\.rur\.totl\.zs", r"% rural"], area="rural", flex=True),
    Pattern("q:pop_female", "Female population (people)", "count", ["pop_female", "female_population"],
            [r"^sp\.pop\.totl\.fe\.in$", r"(total )?population.{0,4}female(?!.*(%|share|percent))",
             r"female population(?!.*(%|share|percent))", r"poblaci[oó]n (femenina|mujeres)(?!.*%)"] + _POP,
            agg="sum", flex=True, sex="female", need=_POPWORDS),
    Pattern("q:edu_upsec_plus", "Adults with at least upper secondary education (share)", "frac", [],
            [r"se\.sec\.cuat\.up\.zs", r"at least completed upper secondary"], flex=True),
    Pattern("q:edu_tertiary_plus", "Adults with at least tertiary education (share)", "frac", [],
            [r"se\.ter\.cuat\.st\.zs", r"at least completed short-cycle tertiary"], flex=True),
    Pattern("q:births", "Number of births", "count", ["births", "live_births"],
            [r"^(live )?births$", r"number of (live )?births", r"live births"], agg="sum", flex=True),
    Pattern("q:deaths", "Number of deaths", "count", ["deaths"], [r"^deaths$", r"number of deaths"], agg="sum", flex=True),
    Pattern("q:urban_households", "Urban households (number)", "count", ["urban_households"],
            [r"urban households?(?!.*(%|size|share))", r"households?.*urban(?!.*(%|size|share))"], area="urban",
            agg="sum", flex=True),
]
Q_BY_FIELD = {p.field: p for p in QUANTITIES}


@dataclass
class Rule:
    target: str
    inputs: list[str]
    formula: str                       # shown to the user
    fn: object                         # function of the input values (same order)
    conf: str = "high"                 # highest confidence the result can have


RULES: list[Rule] = [
    Rule("zone_parameters:rural_initial", ["q:pop_rural"], "rural population", lambda r: r),
    Rule("zone_parameters:rural_initial", ["q:pop_total", "q:pop_urban"], "total − urban", lambda t, u: t - u),
    Rule("zone_parameters:rural_initial", ["q:pop_total", "q:urban_share"], "total × (1 − urban %)", lambda t, s: t * (1 - s)),
    Rule("zone_parameters:rural_initial", ["q:pop_total", "q:rural_share"], "total × rural %", lambda t, s: t * s),
    Rule("zone_parameters:urban_initial", ["q:pop_urban"], "urban population", lambda u: u),
    Rule("zone_parameters:urban_initial", ["q:pop_total", "q:urban_share"], "total × urban %", lambda t, s: t * s),
    Rule("zone_parameters:urban_initial", ["q:pop_total", "q:pop_rural"], "total − rural", lambda t, r: t - r),
    Rule("zone_parameters:urban_initial", ["q:pop_total", "q:rural_share"], "total × (1 − rural %)", lambda t, s: t * (1 - s)),
    Rule("zone_parameters:birth_rate_rural", ["q:births", "q:pop_total"], "births ÷ population (not rural-specific)",
         lambda b, p: b / p),
    Rule("zone_parameters:birth_rate_urban", ["q:births", "q:pop_total"], "births ÷ population (not urban-specific)",
         lambda b, p: b / p),
    Rule("zone_parameters:death_rate_rural", ["q:deaths", "q:pop_total"], "deaths ÷ population (not rural-specific)",
         lambda d, p: d / p),
    Rule("zone_parameters:death_rate_urban", ["q:deaths", "q:pop_total"], "deaths ÷ population (not urban-specific)",
         lambda d, p: d / p),
    Rule("zone_parameters:houses_initial", ["q:urban_households"], "urban households", lambda h: h),
    Rule("scalar_parameters:HouseholdSize", ["q:pop_urban", "q:urban_households"], "urban population ÷ urban households",
         lambda u, h: u / h),
    Rule("scalar_parameters:HouseholdSize", ["zone_parameters:urban_initial", "q:urban_households"],
         "urban population ÷ urban households", lambda u, h: u / h),
    Rule("factor_t0:pop0", ["q:pop_total"], "total population", lambda t: t),
    Rule("scalar_parameters:ShareFemale", ["q:pop_female", "q:pop_total"], "female population ÷ total population",
         lambda f, t: f / t),
    Rule("scalar_parameters:ShareHighEdu", ["q:edu_tertiary_plus"], "share with at least tertiary", lambda h: h, conf="medium"),
    Rule("scalar_parameters:ShareMidEdu", ["q:edu_upsec_plus", "q:edu_tertiary_plus"],
         "at least upper secondary − at least tertiary", lambda u, h: u - h, conf="medium"),
    Rule("scalar_parameters:ShareLowEdu", ["q:edu_upsec_plus"], "1 − share with at least upper secondary",
         lambda u: 1 - u, conf="medium"),
]

# Semantic check of a label recognised by the AI (deterministic verifier): the label must contain one of the
# NEED words and none of the FORBID words. Fields without an entry cannot be taken from an AI suggestion.
_W_POP = r"pop|inhabit|resident|persons|habitant|poblaci|popolaz|abitanti"
_W_PCT = r"%|share|percent|proportion|rate|growth|ratio|index"
_SEM = {
    "zone_parameters:rural_initial": (_W_POP, _W_PCT + r"|household|age group|age ranges|breakdown"),
    "zone_parameters:urban_initial": (_W_POP, _W_PCT + r"|household|age group|age ranges|breakdown"),
    "factor_t0:pop0": (_W_POP, _W_PCT + r"|household|age ranges|breakdown"),
    "q:pop_total": (_W_POP, _W_PCT + r"|household|age ranges|breakdown"),
    "q:pop_urban": (_W_POP, _W_PCT + r"|household|age ranges|breakdown"),
    "q:pop_rural": (_W_POP, _W_PCT + r"|household|age ranges|breakdown"),
    "q:pop_female": (_W_POP, _W_PCT + r"|household|age ranges|breakdown"),
    "q:urban_share": (r"urban|urbano|urbana|hadar", r"growth|household|completion|literacy|employ"),
    "q:rural_share": (r"rural|rurale|reef", r"growth|household|completion|literacy|employ"),
    "q:births": (r"birth|natalit|nacimient|nascit", r"%|rate|per 1"),
    "q:deaths": (r"death|mortal|defunci|decess", r"%|rate|per 1|infant"),
    "q:urban_households": (r"household|dwelling|hogar|vivienda|famigli|abitazion|housing unit",
                           r"size|%|share|percent|member|person|pop"),
    "zone_parameters:houses_initial": (r"household|dwelling|hogar|vivienda|famigli|abitazion|housing unit|house",
                                       r"size|%|share|percent|member|person|pop"),
    "scalar_parameters:HouseholdSize": (r"household size|hh.?size|persons per (house|household)|members per|tamaño del hogar|dimensione",
                                        r"%|share"),
    "zone_parameters:birth_rate_rural": (r"birth|natalit|natalid|\bcbr\b|fertil", r"weight|low birth|attended"),
    "zone_parameters:birth_rate_urban": (r"birth|natalit|natalid|\bcbr\b|fertil", r"weight|low birth|attended"),
    "zone_parameters:death_rate_rural": (r"death|mortal|\bcdr\b", r"infant|child|under.?5|maternal|neonatal"),
    "zone_parameters:death_rate_urban": (r"death|mortal|\bcdr\b", r"infant|child|under.?5|maternal|neonatal"),
    "factor_t0:unemp0": (r"unemploy|jobless|desemple|desocup|disoccup|uem", r"youth|female|women|15-24|15-29"),
    "scalar_parameters:ShareUnemployed": (r"unemploy|jobless|desemple|desocup|disoccup|uem", r"youth|female|women"),
    "factor_t0:wage0": (r"wage|salar|earning|income|ingres|stipend|retribu",
                        r"usd|ppp|\$|hour|hora|gap|agricult|rural|urban"),
    "factor_t0:family_near0": (r"famil", r""),
    "factor_t0:theta": (r"work|job|employ|lavor|trabaj", r"share of employ|informal|formal|self-employ"),
    "factor_t0:natives_out0": (r"native|born|birthplace|place of birth|nativ", r"%|share"),
    "scalar_parameters:ShareFemale": (_W_POP, r"employ|worker|graduat|internet|phone|account|literacy|completion|anemia"),
    "scalar_parameters:ShareLowEdu": (r"attainment|completed|educational level|nivel educativo|titolo di studio",
                                      r"completion rate|graduat|enrol|literacy|programme|school age"),
    "scalar_parameters:ShareMidEdu": (r"attainment|completed|educational level|nivel educativo|titolo di studio",
                                      r"completion rate|graduat|enrol|literacy|programme|school age"),
    "scalar_parameters:ShareHighEdu": (r"attainment|completed|tertiary|university|educational level|nivel educativo",
                                       r"completion rate|graduat|enrol|literacy|programme|school age|agricultur"),
    "q:edu_upsec_plus": (r"attainment|at least completed", r"completion rate|graduat|enrol|literacy"),
    "q:edu_tertiary_plus": (r"attainment|at least completed", r"completion rate|graduat|enrol|literacy"),
    "zone_parameters:abroad_initial": (r"abroad|emigr|migrant|diaspor|estero|exterior", r"rate|%|share|remittance"),
    "scalar_parameters:ConstructionNormal": (r"construct|built|completion of dwell|building", r""),
    "scalar_parameters:DemolitionNormal": (r"demoli", r""),
}
_SEM_MIG = (r"migr|move|moving|destinat|arriv|leav|out-?flow|in-?flow|return|abroad|emigr", r"remittance")


def semantic_check(field_: str, label: str) -> str:
    """'' if an AI-recognised label can measure this parameter, else the reason it is rejected."""
    need, forbid = _SEM.get(field_, _SEM_MIG if re.search(r"migr|dest_from|inter_out|in_urban|abroad|return",
                                                          field_, re.I) else (None, None))
    t = str(label).lower()
    pat = PATTERN_BY_FIELD.get(field_) or Q_BY_FIELD.get(field_)
    if pat and norm(label) in {norm(x) for x in pat.names}:
        return ""                                    # the exact model name
    if need is None:
        return "this parameter is not taken from AI suggestions"
    if not re.search(need, t):
        return f"the label has no word for the concept (needs: {need.replace('|', ', ')[:80]})"
    if forbid and re.search(forbid, t):
        return f"the label measures something else ('{re.search(forbid, t).group(0)}')"
    return ""


# national totals (sum of the 5 zones, or the national value) must be in these ranges
_VALID_SUM = {
    "zone_parameters:rural_initial": (3e7, 9e7), "zone_parameters:urban_initial": (2.5e7, 7e7),
    "factor_t0:pop0": (9e7, 1.3e8), "zone_parameters:houses_initial": (5e6, 3e7),
    "zone_parameters:abroad_initial": (1e5, 1.2e7),
    "q:pop_total": (9e7, 1.3e8), "q:pop_rural": (3e7, 9e7), "q:pop_urban": (2.5e7, 7e7), "q:pop_female": (4e7, 6.5e7),
    "q:urban_households": (5e6, 3e7), "q:births": (1e6, 4e6), "q:deaths": (3e5, 1.5e6),
}


def _plausible_total(field_: str, vals: dict) -> str:
    rng = _VALID_SUM.get(field_)
    if not rng:
        return ""
    xs = [v for v in vals.values() if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not xs:
        return ""
    tot = xs[0] if "_" in vals else sum(xs)
    complete = "_" in vals or len(xs) == len(ZONES)
    lo, hi = rng
    if tot > hi or (complete and tot < lo):
        return f"total for Egypt {_fmt(tot)} outside the plausible range {_fmt(lo)}–{_fmt(hi)} (a typo, or units in thousands?)"
    return ""


# plausible values (after unit conversion). A candidate outside the range is rejected, not inserted.
_VALID = {
    "zone_parameters:birth_rate_rural": (0.005, 0.06), "zone_parameters:birth_rate_urban": (0.005, 0.06),
    "zone_parameters:death_rate_rural": (0.002, 0.03), "zone_parameters:death_rate_urban": (0.002, 0.03),
    "scalar_parameters:ShareFemale": (0.40, 0.60), "scalar_parameters:HouseholdSize": (2.0, 9.0),
    "factor_t0:unemp0": (0.0, 0.5), "scalar_parameters:ShareUnemployed": (0.0, 0.3),
    "q:urban_share": (0.05, 0.95), "q:rural_share": (0.05, 0.95),
}
_UNIT_RANGE = {"frac": (0.0, 1.0), "pct": (0.0, 100.0), "rate": (0.0, 0.2), "count": (0.0, 2e8)}


def _plausible(field_: str, unit: str, vals: dict) -> str:
    """'' if every value is plausible, else the reason."""
    lo, hi = _VALID.get(field_, _UNIT_RANGE.get(unit, (-math.inf, math.inf)))
    bad = [v for v in vals.values() if v is not None and not (isinstance(v, float) and math.isnan(v))
           and not (lo <= v <= hi)]
    if bad:
        return f"value {_fmt(bad[0])} outside the plausible range {_fmt(lo)}–{_fmt(hi)}"
    return _plausible_total(field_, vals)
# zone parameters that are counts: a national total can be split into zones with the current zone shares
_SPLITTABLE = {"zone_parameters:rural_initial", "zone_parameters:urban_initial", "zone_parameters:houses_initial",
               "factor_t0:pop0", "zone_parameters:abroad_initial"}


# ---------------------------------------------------------------- table profiling
_AREA = {"urban": "urban", "rural": "rural", "total": "total", "all": "total", "both": "total", "national": "total",
         "egypttotal": "total", "urbano": "urban", "rurale": "rural", "urbana": "urban", "totale": "total",
         "urbain": "urban", "urbanarea": "urban", "ruralarea": "rural", "hadar": "urban", "reef": "rural", "rif": "rural"}
_ZONE_NORM = {norm(z): z for z in ZONES}
_ZONE_NORM.update({"upperegypt": "RuralUpperEgypt", "delta": "RuralDelta", "cairo": "GreaterCairo",
                   "alex": "Alexandria", "suez": "SuezCanal"})


def _to_zone(x) -> str | None:
    n = norm(x)
    return _ZONE_NORM.get(n) or gov_to_zone(x)


def _fix_header(df: pd.DataFrame) -> pd.DataFrame:
    """If the real header is not the first row (title rows above), find it."""
    unnamed = sum(str(c).startswith("Unnamed") for c in df.columns)
    if unnamed < len(df.columns) / 2:
        return df
    best, best_score = None, 0
    for i in range(min(20, len(df))):
        row = df.iloc[i]
        strings = sum(isinstance(v, str) and v.strip() != "" for v in row)
        zones = sum(_ZONE_NORM.get(norm(v)) is not None for v in row if isinstance(v, str))
        score = strings + 3 * zones
        if strings >= max(2, len(df.columns) * 0.4) and score > best_score:
            best, best_score = i, score
    if best is None:
        return df
    new = df.iloc[best + 1:].copy()
    new.columns = [str(v).strip() if not (isinstance(v, float) and math.isnan(v)) else f"col{j}"
                   for j, v in enumerate(df.iloc[best])]
    return new.reset_index(drop=True)


@dataclass
class Profile:
    df: pd.DataFrame
    name: str              # "file › sheet"
    geo_col: str | None    # governorate or zone names in rows
    zone_cols: dict        # zone -> column, when zones are columns
    area_col: str | None
    area_cols: dict        # urban/rural/total -> column (national tables like by_zone_urban_rural)
    year_col: str | None
    text_cols: list
    value_col: str | None
    year_value_cols: dict  # year -> column (World Bank wide: "2023 [YR2023]")


def _year_of(col) -> int | None:
    m = re.match(r"^\s*((19|20)\d\d)(\s*\[yr\d{4}\])?\s*$", str(col).lower())
    return int(m.group(1)) if m else None


def profile(df: pd.DataFrame, name: str) -> Profile:
    df = _fix_header(df)
    df = df.dropna(how="all").dropna(axis=1, how="all")
    df.columns = [str(c) for c in df.columns]
    geo_col, best = None, 0
    text_cols = [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]
    for c in text_cols:
        vals = df[c].dropna().astype(str).unique()[:300]
        hits = sum(_to_zone(v) is not None for v in vals)
        if hits >= 3 and hits > best:
            geo_col, best = c, hits
    zone_cols = {}
    for c in df.columns:
        z = _ZONE_NORM.get(norm(c))
        if z and z not in zone_cols:
            zone_cols[z] = c
    if len(zone_cols) < 3:
        zone_cols = {}
    area_col = None
    for c in text_cols:
        if c == geo_col:
            continue
        vals = {_AREA.get(norm(v), norm(v)) for v in df[c].dropna().astype(str).unique()[:50]}
        if {"urban", "rural"} & vals and vals <= {"urban", "rural", "total"} | {norm(v) for v in []} \
                or {"urban", "rural"} <= vals:
            area_col = c
            break
    area_cols = {}
    for c in df.columns:
        a = _AREA.get(norm(c))
        if a and pd.api.types.is_numeric_dtype(df[c]):
            area_cols.setdefault(a, c)
    year_col = None
    for c in df.columns:
        if norm(c) in ("year", "anno", "año", "ano", "time", "period"):
            year_col = c
            break
    year_value_cols = {}
    for c in df.columns:
        y = _year_of(c)
        if y:
            year_value_cols[y] = c
    value_col = None
    for c in df.columns:
        if norm(c) in ("value", "obsvalue", "valore", "valor", "paramvalue") and \
                pd.to_numeric(df[c], errors="coerce").notna().any():
            value_col = c
            break
    text_cols = [c for c in text_cols if c not in (geo_col, area_col)]
    return Profile(df, name, geo_col, zone_cols, area_col, area_cols, year_col, text_cols, value_col, year_value_cols)


def profiles_from_source(src: Source) -> list[Profile]:
    if src.kind != "table":
        return []
    out = []
    for sh, df in src.frames.items():
        try:
            out.append(profile(df, f"{src.name} › {sh}" if len(src.frames) > 1 else src.name))
        except Exception:  # noqa: BLE001 - a strange sheet must not stop the scan
            continue
    return out


# ---------------------------------------------------------------- matching
@dataclass
class Match:
    values: dict          # zone -> value, or {"_": value} for scalars
    source: str
    how: str
    confidence: str       # high / medium / low
    score: float
    exact: bool = False   # matched by the exact model name (the model's own tables)
    label: str = ""       # column name or indicator label used (what the user can confirm or reject)
    inputs: list = field(default_factory=list)   # derived values: [(quantity field, label), ...]


def _match_name(text, p: Pattern, use_keys: bool = True) -> float:
    """Match quality: 100 = exact parameter name, 50 - i = indicator key number i, 0 = no match."""
    n = norm(text)
    if n and n in {norm(x) for x in p.names}:
        return 100
    if use_keys:
        t = str(text).lower().strip()
        for i, k in enumerate(p.keys):
            if re.search(k, t):
                return 50 - i
    return 0


def _pick_year(d: pd.DataFrame, year_col: str | None) -> tuple[pd.DataFrame, str]:
    if not year_col or d.empty:
        return d, ""
    yrs = pd.to_numeric(d[year_col], errors="coerce")
    if yrs.notna().sum() == 0:
        return d, ""
    avail = sorted(set(yrs.dropna().astype(int)))
    past = [y for y in avail if y <= TARGET_YEAR]
    y = max(past) if past else min(avail, key=lambda v: abs(v - TARGET_YEAR))
    return d[yrs == y], f", year {y}"


def _filter_area(d: pd.DataFrame, area_col: str | None, want: str | None) -> tuple[pd.DataFrame | None, str]:
    if not area_col:
        return d, ""
    a = d[area_col].astype(str).map(lambda v: _AREA.get(norm(v), norm(v)))
    target = want or "total"
    sub = d[a == target]
    if sub.empty and target == "total":
        return None, ""
    return sub, f", {area_col} = {target.title()}"


_TOTAL_RX = re.compile(r"^(total|_t|t|y_t|both sexes|both|all|all ages|all age.*|.*no breakdown.*|totale|ambos sexos)$")
_SEX_F = re.compile(r"^(f|female|females|women|woman|mujeres|femenino|donne)$")
_SEX_ANY = re.compile(r"^(m|f|male|female|males|females|men|women|hombres|mujeres)$")


def _filter_dims(d: pd.DataFrame, cols: list, sex: str | None) -> tuple[pd.DataFrame | None, str, bool]:
    """Long tables with more dimensions (Sex, Age group, Activity...): keep the total category of each one,
    or the women rows when sex == 'female'. Returns (rows, how, sex_column_used)."""
    how, used_sex = "", False
    for c in cols:
        if c not in d.columns:
            continue
        vals = d[c].dropna().astype(str)
        uniq = vals.unique()
        if len(uniq) < 2:
            continue
        low = {u: u.strip().lower() for u in uniq}
        is_sex = sum(bool(_SEX_ANY.match(v)) for v in low.values()) >= 2
        if is_sex and sex == "female":
            keep = [u for u, v in low.items() if _SEX_F.match(v)]
            if not keep:
                return None, "", False
            d = d[d[c].astype(str).isin(keep)]
            how += f", {c} = {keep[0]}"
            used_sex = True
            continue
        tot = [u for u, v in low.items() if _TOTAL_RX.match(v)]
        if tot:
            d = d[d[c].astype(str).isin(tot)]
            how += f", {c} = {tot[0]}"
        elif is_sex:
            return None, "", False        # only men / women rows: no value for both sexes
    return d, how, used_sex


def _unit_factor(d: pd.DataFrame, label: str = "") -> tuple[float, str]:
    """'1000 No', 'thousands', '(000)' in a Unit column or in the label → × 1000; 'million' → × 1e6."""
    texts = [label]
    for c in d.columns:
        if norm(c) in ("unit", "units", "unidad", "unita", "unitofmeasure", "unitmeasure"):
            texts += list(d[c].dropna().astype(str).unique()[:3])
    t = " ".join(texts).lower()
    if re.search(r"\b1000 ?(no|persons|people|inhabitants)\b|thousand|\(000\)|miles de|migliaia", t):
        return 1000.0, " (× 1000: unit is thousands)"
    if re.search(r"\bmillions?\b|\bmn\b", t):
        return 1e6, " (× 1,000,000: unit is millions)"
    return 1.0, ""


def _convert(vals: dict, unit: str) -> tuple[dict, str]:
    """Unit conversion by the size of the numbers."""
    xs = [v for v in vals.values() if v is not None and not math.isnan(v)]
    if not xs:
        return vals, ""
    mx = max(abs(v) for v in xs)
    if unit == "frac" and mx > 1.0:
        return {k: (None if v is None else v / 100) for k, v in vals.items()}, " (% → fraction)"
    if unit == "rate" and mx > 0.2:
        return {k: (None if v is None else v / 1000) for k, v in vals.items()}, " (per 1000 → per person)"
    if unit == "pct" and mx <= 1.0:
        return {k: (None if v is None else v * 100) for k, v in vals.items()}, " (fraction → %)"
    return vals, ""


def _num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _zone_values(d: pd.DataFrame, pr: Profile, vcol: str, agg: str, weights: dict | None,
                 all_rows: pd.DataFrame) -> tuple[dict, str]:
    """Governorate/zone rows → 5 zone values."""
    z = d[pr.geo_col].map(_to_zone)
    v = _num(d[vcol])
    g = pd.DataFrame({"zone": z, "gov": d[pr.geo_col].astype(str), "v": v}).dropna(subset=["zone", "v"])
    present = set(all_rows[pr.geo_col].map(_to_zone).dropna())
    out, note = {}, ""
    for zn in ZONES:
        gz = g[g.zone == zn].groupby("gov")["v"].mean()     # one value per governorate
        if gz.empty:
            out[zn] = 0.0 if (agg == "sum" and zn in present) else None
            continue
        if agg == "sum":
            out[zn] = float(gz.sum())
        else:
            w = pd.Series({k: (weights or {}).get(k, np.nan) for k in gz.index})
            if w.notna().all() and w.sum() > 0:
                out[zn] = float((gz * w).sum() / w.sum())
            else:
                out[zn] = float(gz.mean())
                if len(gz) > 1:
                    note = ", simple mean of governorates (no population found to weight)"
    if agg == "wmean" and not note and len(set(g.zone)) and any(len(g[g.zone == zn].gov.unique()) > 1 for zn in ZONES):
        note = ", population-weighted mean of governorates"
    return out, note


def _gov_weights(pr: Profile, area: str | None) -> dict:
    """Population of each governorate in the same table (for weighted means)."""
    df = pr.df
    pop_p = PATTERN_BY_FIELD["zone_parameters:rural_initial"]
    # long format: rows with POP_EST
    for c in pr.text_cols:
        m = df[c].astype(str).map(lambda t: _match_name(t, pop_p) > 0 and bool(re.search(r"pop", t.lower())))
        if m.any() and pr.value_col:
            d = df[m]
            d2, _ = _filter_area(d, pr.area_col, area)
            if d2 is None or d2.empty:
                continue
            return {str(k): float(v) for k, v in d2.groupby(d2[pr.geo_col].astype(str))[pr.value_col]
                    .apply(lambda s: _num(s).mean()).items()}
    # wide format: a population column
    for c in pr.df.columns:
        if re.fullmatch(r"(pop_?est|population|pop|habitantes|poblaci[oó]n|abitanti|popolazione|inhabitants|residents)",
                        str(c).lower().strip()):
            d2, _ = _filter_area(df, pr.area_col, area)
            if d2 is not None and not d2.empty:
                return {str(k): float(v) for k, v in d2.groupby(d2[pr.geo_col].astype(str))[c]
                        .apply(lambda s: _num(s).mean()).items()}
    return {}


def _series_match(pr: Profile, p: Pattern, keys_override: list[str] | None = None):
    """Finds where the parameter is in one table. Returns (kind, selector, level) or None.
    kind: 'rows' (indicator in a text column) or 'col' (indicator is a column)."""
    pp = p if keys_override is None else Pattern(p.field, p.label, p.unit, [], keys_override, sex=p.sex)
    best = None
    for c in pr.df.columns:
        if c in (pr.geo_col, pr.area_col, pr.year_col) or c in pr.year_value_cols.values():
            continue
        lvl = _match_name(c, pp)
        if lvl and pd.api.types.is_numeric_dtype(_num(pr.df[c])) and _num(pr.df[c]).notna().any():
            if best is None or lvl > best[2]:
                best = ("col", c, lvl)
    for c in pr.text_cols:
        if re.fullmatch(r"(agent|unit|units|unidad|flag|note|notes|sector)", str(c).strip().lower()):
            continue
        vals = pr.df[c].dropna().astype(str)
        uniq = vals.unique()[:2000]
        lv = {u: _match_name(u, pp) for u in uniq}
        top = max(lv.values(), default=0)
        if top and (best is None or top > best[2] or (top == best[2] and best[0] == "rows")):
            hit = [u for u, l in lv.items() if l == top]
            # prefer the shortest label (e.g. "Unemployment rate 15-64" over longer variants)
            fem = re.compile(r"\b(female|females|women|fe)\b|\.fe\b|\bmale\b|\bmales\b|\bmen\b")
            if getattr(p, "sex", None) == "female":
                hit.sort(key=lambda u: (not re.search(r"female|women|\.fe\b|femen|mujer", u.lower()), len(u)))
            else:
                hit.sort(key=lambda u: (bool(fem.search(u.lower())), len(u)))
            best = ("rows", (c, hit[0]), top)
    return best


def _extract(pr: Profile, p: Pattern, keys_override: list[str] | None = None) -> Match | None:
    m = _extract0(pr, p, keys_override)
    if m is not None:
        sm = _series_match(pr, p, keys_override)
        if sm:
            m.label = str(sm[1][1] if sm[0] == "rows" else sm[1])
        if keys_override is None:
            m.exact = bool(sm and sm[2] == 100)
    return m


def _extract0(pr: Profile, p: Pattern, keys_override: list[str] | None = None) -> Match | None:
    sm = _series_match(pr, p, keys_override)
    if sm is None:
        return None
    kind, sel, lvl = sm
    df = pr.df
    conf = "high"
    how = ""
    # -- zones as columns (e.g. Param_entre_zonas: one row per parameter, one column per zone)
    if pr.zone_cols and kind == "rows":
        col, lab = sel
        row = df[df[col].astype(str) == lab].iloc[0]
        vals = {z: float(_num(pd.Series([row[c]])).iloc[0]) for z, c in pr.zone_cols.items()}
        for z in ZONES:
            vals.setdefault(z, None)
        return Match(vals, pr.name, f"row '{lab}'", conf, 0)
    if kind == "rows":
        col, lab = sel
        d = df[df[col].astype(str) == lab]
        how = f"{col} = '{lab}'"
        # the value: value column, area columns, or year columns
        vcol = pr.value_col
        if vcol is None and pr.area_cols:
            want = p.area or "total"
            vcol = pr.area_cols.get(want)
            if vcol is None:
                return None
            how += f", column {vcol}"
        if vcol is None and pr.year_value_cols:
            ys = [y for y in pr.year_value_cols if _num(d[pr.year_value_cols[y]]).notna().any()]
            if not ys:
                return None
            past = [y for y in ys if y <= TARGET_YEAR]
            y = max(past) if past else min(ys, key=lambda v: abs(v - TARGET_YEAR))
            vcol = pr.year_value_cols[y]
            how += f", year {y}"
        if vcol is None:
            nums = [c for c in df.columns if c not in (col, pr.geo_col, pr.area_col, pr.year_col)
                    and _num(d[c]).notna().any() and not re.search(r"(^n_|unweighted|code|index|weight)", c.lower())]
            if not nums:
                return None
            vcol = nums[0]
    else:
        vcol = sel
        d = df
        how = f"column '{sel}'"
    # area and year
    d2, a_how = _filter_area(d, pr.area_col, p.area)
    if d2 is None or d2.empty:
        if p.area and pr.area_col:
            return None
        d2, a_how = d, ""
    lab_txt = sel[1] if kind == "rows" else str(sel)
    ind_col = sel[0] if kind == "rows" else None
    dims = [c for c in pr.text_cols if c != ind_col and not re.search(r"code|flag|note|unit|domain|element code", c.lower())]
    d2, dim_how, used_sex = _filter_dims(d2, dims, p.sex)
    if d2 is None or d2.empty:
        return None
    if p.sex == "female" and not used_sex and not re.search(r"female|women|\.fe\b|femen|mujer", lab_txt.lower()):
        return None                      # no women-specific value: the total population is not the female one
    d2, y_how = _pick_year(d2, pr.year_col)
    how += a_how + dim_how + y_how
    fac, fac_how = (_unit_factor(d2, lab_txt) if p.unit == "count" else (1.0, ""))
    if fac != 1.0:
        d2 = d2.copy()
        d2[vcol] = _num(d2[vcol]) * fac
        how += fac_how
    area_specific = bool(a_how) or (p.area and p.area in str(sel).lower()) or kind == "rows" and pr.area_cols
    if pr.geo_col and not p.is_zone and not p.flex:
        # scalar: use the national row (e.g. "Egypt (national)"), if any
        nat = d2[d2[pr.geo_col].map(_to_zone).isna()]
        nat = nat[nat[pr.geo_col].astype(str).str.contains("egypt|national|total", case=False, na=False)]
        v = _num(nat[vcol]).dropna()
        if v.empty:
            return None
        how += f", {nat[pr.geo_col].iloc[0]}"
        conf = "high" if (not p.area or area_specific) else "medium"
        return Match({"_": float(v.iloc[0])}, pr.name, how, conf, 0)
    if pr.geo_col:
        w = _gov_weights(pr, p.area) if p.agg == "wmean" else None
        vals, note = _zone_values(d2, pr, vcol, p.agg, w, df)
        how += note
        if p.area and not area_specific:
            if p.agg == "sum":
                return None          # total population is not rural population
            conf = "medium"
            how += f" (not {p.area}-specific)"
        return Match(vals, pr.name, how, conf, 0)
    # national value
    v = _num(d2[vcol]).dropna()
    if v.empty:
        return None
    if pr.df is not None and "country" in " ".join(c.lower() for c in df.columns):
        cc = [c for c in df.columns if "country" in c.lower()]
        eg = d2[d2[cc[0]].astype(str).str.contains("egypt", case=False, na=False)] if cc else d2
        if not eg.empty:
            v = _num(eg[vcol]).dropna()
            how += ", Egypt"
            if v.empty:
                return None
    val = float(v.iloc[0])
    if p.is_zone:
        if not p.national_ok:
            return None
        conf = "medium"
        how += " (national value used for every zone)"
        if p.area and not area_specific:
            conf = "low"
            how += f" (not {p.area}-specific)"
        return Match({z: val for z in ZONES}, pr.name, how, conf, 0)
    if p.area and not area_specific:
        conf = "medium"
        how += f" (not {p.area}-specific)"
    return Match({"_": val}, pr.name, how, conf, 0)


def _compose(pr: Profile, p: Pattern) -> Match | None:
    if p.compose == "services":
        parts = [_extract(pr, p, k) for k in ([r"^tap_?water$", r"piped water"], [r"^sewer", r"sewerage"],
                                              [r"^internet", r"internet at home"])]
        if any(m is None for m in parts):
            return None
        vals = {}
        for z in ZONES:
            xs = [m.values.get(z) for m in parts]
            vals[z] = None if any(x is None for x in xs) else float(np.mean(xs))
        return Match(vals, pr.name, "mean of TAP_WATER, SEWER, INTERNET (" + parts[0].how + ")", "high", 0)
    if p.compose == "safe":
        m = _extract(pr, p, [r"^unsafe_?night$", r"not feel safe", r"unsafe"])
        if m is None:
            return None
        vals = {z: (None if v is None else (100 - v if v > 1 else 1 - v)) for z, v in m.values.items()}
        return Match(vals, pr.name, "100 − UNSAFE_NIGHT (" + m.how + ")", m.confidence, 0)
    return None


def _score(m: Match) -> float:
    n = sum(v is not None and not (isinstance(v, float) and math.isnan(v)) for v in m.values.values())
    return n * 10 + {"high": 3, "medium": 2, "low": 1}[m.confidence]


_PDF_RX = {
    "rate": r"(?:{k})[^0-9\n]{{0,60}}(\d{{1,2}}[.,]\d{{1,2}})",
}


def _pdf_match(src: Source, p: Pattern) -> Match | None:
    """National rates in PDF text, e.g. 'crude birth rate ... 21.9'."""
    if src.kind not in ("pdf", "text") or not p.keys or p.unit not in ("rate", "frac", "size"):
        return None
    if p.is_zone and not p.national_ok:
        return None
    if p.agg == "sum":
        return None
    for i, txt in enumerate(src.pages, 1):
        low = txt.lower()
        for k in p.keys:
            if k.startswith("^"):
                continue
            m = re.search(rf"(?:{k})[^0-9\n]{{0,60}}(\d{{1,3}}[.,]\d{{1,3}})", low)
            if m:
                val = float(m.group(1).replace(",", "."))
                vals = {z: val for z in ZONES} if p.is_zone else {"_": val}
                return Match(vals, src.name, f"page {i}: “…{txt[max(0, m.start()-20):m.end()+5].strip()}…”", "low", 0)
    return None


# ---------------------------------------------------------------- scan
def _candidates(p: Pattern, profs: list[Profile], by_name: dict, sources: list[Source], ai_map: dict | None,
                rejected: list | None = None, memory: dict | None = None) -> list:
    from . import learning
    cands = _raw_candidates(p, profs, by_name, sources, ai_map, rejected)
    # what the user taught: confirmed labels first, rejected labels never
    for e in learning.confirmed_labels(memory, p.field):
        for pr in profs:
            q = Pattern(p.field, p.label, p.unit, [e["label"]], [], p.area, p.agg, p.national_ok, flex=p.flex, sex=p.sex)
            try:
                m = _extract(pr, q)
            except Exception:  # noqa: BLE001
                m = None
            if m and m.exact:
                m.values, conv = _convert(m.values, p.unit)
                m.how = f"LEARNED (you confirmed '{e['label']}' {e.get('times', 1)}×): " + m.how + conv
                m.label = e["label"]
                m.score = _score(m) + 2
                cands.append(m)
    ok = []
    for m in cands:
        if m.label and learning.is_rejected(memory, p.field, m.label):
            if rejected is not None:
                rejected.append(f"'{m.label}' ({m.source}) was marked wrong by you for this parameter")
            continue
        why = _plausible(p.field, p.unit, m.values)
        if why and (m.exact and not p.field.startswith("q:") or m.how.startswith("LEARNED")):
            # the model's own table: never rejected, but the odd value is flagged
            m.how += f" ⚠ CHECK THIS VALUE: {why}"
            m.confidence = min(m.confidence, "medium", key=_CONF.index)
            ok.append(m)
            continue
        if why:
            if rejected is not None:
                rejected.append(f"{m.source}: {m.how.split(':')[0] if m.how.startswith('AI') else m.how} → {why}")
        else:
            ok.append(m)
    return ok


def _raw_candidates(p: Pattern, profs: list[Profile], by_name: dict, sources: list[Source], ai_map: dict | None,
                    rejected: list | None) -> list:
    cands = []
    for pr in profs:
        try:
            m = None
            if p.compose:          # the model's own column (services0, safe0) first, else compose from ELMPS
                q = Pattern(p.field, p.label, p.unit, p.names, [], p.area, p.agg, p.national_ok)
                m = _extract(pr, q) or _compose(pr, p)
            else:
                m = _extract(pr, p)
        except Exception:  # noqa: BLE001
            m = None
        if m:
            m.values, conv = _convert(m.values, p.unit)
            m.how += conv
            m.score = _score(m)
            cands.append(m)
    for item in (ai_map or {}).get(p.field, []):
        pr = by_name.get(item["profile"])
        if pr is None:
            continue
        why = semantic_check(p.field, item["label"])
        if why:
            if rejected is not None:
                rejected.append(f"AI suggested '{item['label']}' → rejected by the check: {why}")
            continue
        q = Pattern(p.field, p.label, p.unit, [item["label"]], [], p.area, p.agg, p.national_ok, flex=p.flex, sex=p.sex)
        try:
            m = _extract(pr, q)
        except Exception:  # noqa: BLE001
            m = None
        if m:
            m.values, conv = _convert(m.values, p.unit)
            m.how = f"AI recognised '{item['label']}' ({item['reason']}): " + m.how + conv
            m.label = item["label"]
            m.confidence = min(m.confidence, item["confidence"], "medium", key=["low", "medium", "high"].index)
            m.score = _score(m) - 0.5
            cands.append(m)
    if not p.flex:
        for s in sources:
            m = _pdf_match(s, p)
            if m:
                m.values, conv = _convert(m.values, p.unit)
                m.how += conv
                m.score = _score(m) - 5
                cands.append(m)
    return cands


_CONF = ["low", "medium", "high"]


def _derive(rule: Rule, known: dict, target: Pattern, share_tables: dict | None) -> Match | None:
    m = _derive0(rule, known, target, share_tables)
    if m is not None:
        m.inputs = [(i, known[i].label) for i in rule.inputs if known.get(i) is not None and known[i].label]
    return m


def _derive0(rule: Rule, known: dict, target: Pattern, share_tables: dict | None) -> Match | None:
    ms = [known.get(i) for i in rule.inputs]
    if any(m is None for m in ms):
        return None
    zone_level = [m for m in ms if "_" not in m.values]
    conf = min([m.confidence for m in ms] + [rule.conf], key=_CONF.index)
    labels = [(Q_BY_FIELD.get(i) or PATTERN_BY_FIELD[i]).label for i in rule.inputs]
    parts = []
    for lab, m in zip(labels, ms):
        val = m.values.get("_") if "_" in m.values else sum(v for v in m.values.values() if v is not None)
        parts.append(f"{lab} = {_fmt(val)}{' (sum of zones)' if '_' not in m.values else ''} [{m.source}: {m.how}]")
    how = f"DERIVED {rule.formula}. Inputs: " + "; ".join(parts)
    src = ", ".join(dict.fromkeys(m.source for m in ms))

    def calc(args):
        try:
            if any(a is None for a in args):
                return None
            v = float(rule.fn(*args))
            return v if math.isfinite(v) else None
        except ZeroDivisionError:
            return None

    if zone_level:
        if len(zone_level) < len(ms):
            conf = "low"
            how += " (national input applied to every zone)"
        vals = {z: calc([m.values.get(z, m.values.get("_")) for m in ms]) for z in ZONES}
        if not target.is_zone:
            return None
        return Match(vals, src, how, conf, 0)
    v = calc([m.values["_"] for m in ms])
    if v is None:
        return None
    if not target.is_zone:
        return Match({"_": v}, src, how, conf, 0)
    if target.field in _SPLITTABLE and share_tables is not None:
        df = share_tables[target.table].set_index("zone_name")
        col = target.column if target.column in df.columns else {"abroad_initial": "emigrants_initial"}.get(target.column)
        cur = pd.to_numeric(df[col], errors="coerce").reindex(ZONES) if col in df.columns else None
        if cur is None or cur.isna().any() or cur.sum() <= 0:
            return None
        sh = cur / cur.sum()
        how += (f" → national value {_fmt(v)} split into the 5 zones with the current model shares of {target.column} "
                f"({', '.join(f'{z[:6]} {sh[z]:.1%}' for z in ZONES)}). Add zone or governorate data for a real split.")
        return Match({z: v * float(sh[z]) for z in ZONES}, src, how, "low", 0)
    if target.national_ok:
        how += " → national value used for every zone"
        return Match({z: v for z in ZONES}, src, how, min(conf, "medium", key=_CONF.index), 0)
    return None


def scan(sources: list[Source], fields: list[str] | None = None, ai_map: dict | None = None,
         profs: list[Profile] | None = None, share_tables: dict | None = None,
         memory: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Looks for every parameter in every source, directly or derived with RULES from source quantities.
    Returns (summary table, best matches by field). ai_map (from ai_recognise) adds the labels an AI model
    recognised for each parameter or quantity. share_tables: data whose zone shares split national totals."""
    profs = profs if profs is not None else [pr for s in sources for pr in profiles_from_source(s)]
    by_name = {pr.name: pr for pr in profs}
    if share_tables is None:
        from .data import read_tables
        share_tables = read_tables()
    known: dict[str, Match] = {}
    rejected: dict[str, list] = {}
    for q in QUANTITIES:
        cq = _candidates(q, profs, by_name, sources, ai_map, rejected.setdefault(q.field, []), memory)
        if cq:
            known[q.field] = max(cq, key=lambda m: m.score)
    best: dict[str, Match] = {}
    alts: dict[str, int] = {}
    direct: dict[str, list] = {}
    for p in PATTERNS:
        if fields and p.field not in fields:
            continue
        direct[p.field] = _candidates(p, profs, by_name, sources, ai_map, rejected.setdefault(p.field, []), memory)
        if direct[p.field]:
            known.setdefault(p.field, max(direct[p.field], key=lambda m: m.score))
    for p in PATTERNS:
        if fields and p.field not in fields:
            continue
        cands = list(direct[p.field])
        for r in RULES:
            if r.target != p.field or p.field in r.inputs:
                continue
            m = _derive(r, known, p, share_tables)
            if m:
                m.values, conv = _convert(m.values, p.unit) if p.unit in ("rate", "frac") and \
                    max((abs(v) for v in m.values.values() if v is not None), default=0) > 1 else (m.values, "")
                m.how += conv
                why = _plausible(p.field, p.unit, m.values)
                if why:
                    rejected.setdefault(p.field, []).append(f"{m.how[:120]} → {why}")
                    continue
                m.score = _score(m) - 1
                cands.append(m)
        if cands:
            cands.sort(key=lambda m: -m.score)
            best[p.field] = cands[0]
            alts[p.field] = len(cands) - 1
    # consistency: pop0 of each zone = rural + urban of the same zone
    r_, u_, p0 = (best.get(f) for f in ("zone_parameters:rural_initial", "zone_parameters:urban_initial",
                                        "factor_t0:pop0"))
    if r_ and u_ and p0 and not p0.how.startswith("DERIVED"):
        diff = [z for z in ZONES if None not in (r_.values.get(z), u_.values.get(z), p0.values.get(z))
                and abs(r_.values[z] + u_.values[z] - p0.values[z]) > 0.02 * max(p0.values[z], 1)]
        if diff:
            p0.how += (" ⚠ pop0 differs from rural_initial + urban_initial in " + ", ".join(diff)
                       + " (" + "; ".join(f"{z}: {_fmt(p0.values[z])} vs {_fmt(r_.values[z] + u_.values[z])}"
                                          for z in diff) + ")")
            p0.confidence = min(p0.confidence, "medium", key=_CONF.index)
    # consistency: rural + urban must agree with a total population found in the files
    tot = known.get("q:pop_total")
    r_, u_ = best.get("zone_parameters:rural_initial"), best.get("zone_parameters:urban_initial")
    if tot and r_ and u_:
        T = tot.values.get("_") if "_" in tot.values else sum(v for v in tot.values.values() if v)
        ru = sum(v for v in list(r_.values.values()) + list(u_.values.values()) if v)
        if T and abs(ru - T) / T > 0.05:
            for m in (r_, u_):
                m.confidence = "medium" if m.exact else "low"
                m.how += f" ⚠ rural + urban = {_fmt(ru)} differs from the total population {_fmt(T)} in the files by more than 5 %"
    rows = []
    for p in PATTERNS:
        if fields and p.field not in fields:
            continue
        m = best.get(p.field)
        if m is None:
            rej = list(rejected.get(p.field) or [])
            for r in RULES:
                if r.target == p.field:
                    for i in r.inputs:
                        if i.startswith("q:"):
                            rej += [f"[{Q_BY_FIELD[i].label}] {x}" for x in rejected.get(i, [])]
            rows.append({"parameter": p.field, "meaning": p.label,
                         "status": "rejected" if rejected.get(p.field) else "missing",
                         "values": "", "label used": "", "source": "",
                         "how": ("Not inserted: " + " | ".join(dict.fromkeys(rej))[:400]) if rej else "",
                         "confidence": "", "other matches": 0, "where to find it": p.hint})
            continue
        n_ok = sum(v is not None for v in m.values.values())
        n_all = 5 if p.is_zone else 1
        if p.is_zone:
            txt = " · ".join(f"{z.replace('Rural', '')[:6]} {_fmt(m.values.get(z))}" for z in ZONES)
        else:
            txt = _fmt(m.values["_"])
        st_ = "found" if n_ok == n_all else f"partial ({n_ok}/{n_all})"
        if m.how.startswith("DERIVED"):
            st_ = st_.replace("found", "derived")
        lab = m.label or " + ".join(f"'{l}'" for _, l in m.inputs)
        rows.append({"parameter": p.field, "meaning": p.label, "status": st_,
                     "values": txt, "label used": lab, "source": m.source, "how": m.how, "confidence": m.confidence,
                     "other matches": alts.get(p.field, 0),
                     "where to find it": "" if n_ok == n_all else p.hint})
    return pd.DataFrame(rows), best


def _fmt(v) -> str:
    if v is None:
        return "—"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.4g}"


def apply_scan(tables: dict[str, pd.DataFrame], best: dict, only_empty: bool = False,
               derive: bool = True, min_conf: str = "medium") -> tuple[dict[str, pd.DataFrame], int, list[str]]:
    """Writes the found values into a copy of the tables. Returns (new tables, cells written, derived fields).
    Only matches with confidence >= min_conf are written (default: medium; low ones are shown, not inserted)."""
    best = {f: m for f, m in best.items() if _CONF.index(m.confidence) >= _CONF.index(min_conf)}
    new = {k: v.copy() for k, v in tables.items()}
    n = 0
    derived = []

    def put(table, column, zone_or_param, value):
        nonlocal n
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return
        df = new[table]
        if table == "scalar_parameters":
            mask = df["param_name"] == zone_or_param
            col = "param_value"
        else:
            mask = df["zone_name"] == zone_or_param
            col = column
            if col not in df.columns:
                alias = {"abroad_rate_rural": "emig_rate_rural", "abroad_rate_urban": "emig_rate_urban",
                         "abroad_initial": "emigrants_initial"}.get(col)
                if alias in df.columns:
                    col = alias
                else:
                    return
        if not mask.any():
            return
        if only_empty and df.loc[mask, col].notna().all():
            return
        if not pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].astype(float)
        df.loc[mask, col] = float(value)
        n += int(mask.sum())

    for fld, m in best.items():
        p = PATTERN_BY_FIELD[fld]
        if p.is_zone:
            for z, v in m.values.items():
                put(p.table, p.column, z, v)
        else:
            put("scalar_parameters", None, p.column, m.values.get("_"))
    if derive:
        zp, f0 = new["zone_parameters"], new["factor_t0"]
        if ("zone_parameters:rural_initial" in best or "zone_parameters:urban_initial" in best) \
                and "factor_t0:pop0" not in best:
            pop = (zp.set_index("zone_name")["rural_initial"] + zp.set_index("zone_name")["urban_initial"])
            for z, v in pop.items():
                put("factor_t0", "pop0", z, v)
            derived.append("factor_t0:pop0")
        if ("zone_parameters:urban_initial" in best or "scalar_parameters:HouseholdSize" in best) \
                and "zone_parameters:houses_initial" not in best:
            hs = new["scalar_parameters"].set_index("param_name")["param_value"].get("HouseholdSize")
            if hs and not math.isnan(hs):
                for z, v in zp.set_index("zone_name")["urban_initial"].items():
                    put("zone_parameters", "houses_initial", z, round(v / hs))
                derived.append("zone_parameters:houses_initial")
    return new, n, derived


def mark_derived(summary: pd.DataFrame, derived: list[str]) -> pd.DataFrame:
    s = summary.copy()
    m = s["parameter"].isin(derived) & (s["status"] == "missing")
    s.loc[m, "status"] = "derived"
    s.loc[m, "how"] = s.loc[m, "parameter"].map({"factor_t0:pop0": "rural_initial + urban_initial",
                                                 "zone_parameters:houses_initial": "urban_initial ÷ HouseholdSize"})
    s.loc[m, "where to find it"] = ""
    return s


def recommendations(summary: pd.DataFrame) -> list[str]:
    """Which files to add, grouped by suggested source."""
    miss = summary[~summary["status"].isin(["found", "derived"])]
    groups: dict[str, list[str]] = {}
    for _, r in miss.iterrows():
        groups.setdefault(r["where to find it"], []).append(r["parameter"].split(":")[1])
    out = [f"**{', '.join(v)}** → {k}" for k, v in groups.items()]
    split = summary[summary["how"].astype(str).str.contains("split into the 5 zones", regex=False)]
    if len(split):
        out.append(f"**{', '.join(x.split(':')[1] for x in split['parameter'])}** were estimated from national totals "
                   "split with the current zone shares (low confidence) → add data by zone or governorate "
                   "(e.g. elmps2023_governorates_long.csv or a CAPMAS census table) for a real split")
    return out


# ---------------------------------------------------------------- AI recognition of labels
_NOT_INDICATOR = re.compile(r"flag|note|unit|domain|source|area|country|sex|gender|age|activity|level|status|"
                            r"description|footnote|reporter|partner|currency|frequency")
_INDICATOR = re.compile(r"item|element|indicator|series|variable|parameter|label|measure|concept|name|description")


def _indicator_cols(pr: Profile) -> list:
    """Text columns that name what is measured (Item, Element, Indicator, Series...), not dimensions such as
    Sex, Age group, Geographic level, Flag or Note: a dimension category is never a parameter."""
    cols = [c for c in pr.text_cols if not _NOT_INDICATOR.search(c.lower()) or _INDICATOR.search(c.lower())
            and not re.search(r"flag|note|sex|age|activity|unit", c.lower())]
    out = []
    for c in cols:
        low = {str(v).strip().lower() for v in pr.df[c].dropna().unique()[:50]}
        if sum(bool(_TOTAL_RX.match(v) or _SEX_ANY.match(v)) for v in low) >= 1 and len(low) <= 6:
            continue                     # a dimension: few categories, one of them "Total"/"Male"...
        out.append(c)
    return out


def collect_labels(profs: list[Profile], max_labels: int = 1500) -> list[dict]:
    """Every column name and indicator label that could hold a parameter, with an example value."""
    out = []
    for pr in profs:
        df = pr.df
        skip = {pr.geo_col, pr.area_col, pr.year_col, *pr.year_value_cols.values(), *pr.zone_cols.values()}
        for c in df.columns:
            if c in skip:
                continue
            v = _num(df[c]).dropna()
            if len(v):
                out.append({"profile": pr.name, "label": c, "kind": "column", "example": float(v.iloc[0])})
        for c in _indicator_cols(pr):
            vals = df[c].dropna().astype(str)
            if vals.nunique() > 400 or vals.nunique() < 2:
                continue
            ucol = next((u for u in df.columns if norm(u) in ("unit", "units", "unidad", "unita")), None)
            vcol = pr.value_col or next(iter(pr.area_cols.values()), None) or \
                (pr.year_value_cols[max(pr.year_value_cols)] if pr.year_value_cols else None) or \
                (next(iter(pr.zone_cols.values()), None))
            for lab in vals.unique():
                ex = None
                if vcol is not None:
                    xs = _num(df.loc[df[c].astype(str) == lab, vcol]).dropna()
                    ex = float(xs.iloc[0]) if len(xs) else None
                if ex is None:
                    continue
                unit = ""
                if ucol is not None:
                    us = df.loc[df[c].astype(str) == lab, ucol].dropna().astype(str).unique()
                    unit = us[0] if len(us) else ""
                out.append({"profile": pr.name, "label": lab, "kind": f"value of column {c}", "example": ex,
                            "unit": unit})
    # one entry per (profile, label)
    seen, uniq = set(), []
    for o in out:
        k = (o["profile"], o["label"])
        if k not in seen:
            seen.add(k)
            uniq.append(o)
    return uniq[:max_labels]


AI_SCHEMA = {
    "type": "object",
    "properties": {
        "matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "parameter": {"type": "string"},
                    "label_id": {"type": "integer"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "reason": {"type": "string"},
                },
                "required": ["parameter", "label_id", "confidence", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["matches"],
    "additionalProperties": False,
}

AI_PROMPT = """You match data labels to the input parameters of a migration simulation model for Egypt (5 zones, 2023).

Below are (A) the parameters the model needs and (B) the column names and indicator labels found in the user's files \
(any language: English, Spanish, Italian, Arabic transliteration; codes like UNEMP_RATE or SP.DYN.CBRT.IN).

(A) also lists source quantities (names starting with q:) that the program combines into parameters with fixed \
formulas, e.g. rural population = total population − urban population, urban population = total × urban %, \
birth rate = births ÷ population. Match them too: a file with "Population" and "Urban Population" gives both rural and \
urban population this way.

For each parameter or quantity in (A), choose the label in (B) whose data measure the SAME concept, or skip it if none does.
Rules:
- Same concept, not just a similar word: "Urban population %" is a share, not a number of people; youth or female \
unemployment is not the unemployment rate; median wage is acceptable for mean wage only with confidence "low". \
A share of women among workers, employees, graduates, internet users or any other group is NOT the share of women \
in the population (ShareFemale). School completion rates and literacy rates are NOT the education shares of adults. \
Employment in one sector (e.g. agriculture or agrifood) is not total employment or unemployment.
- Urban/rural is often given by a separate column (Area = Urban/Rural) or by separate columns: a general label such as \
"Estimated population" is a valid match for rural_initial and urban_initial when the table has an urban/rural split.
- Units are converted automatically (%, per 1000), so do not reject a label because of its unit.
- Use the example value to check plausibility (a birth rate is about 20 per 1000; a population of a zone is millions).
- Values of dimension columns (Sex, Age group, Geographic level, "All age ranges", "Total") are never a match.
- A count of people is never a number of households or houses, and a percentage is never a count.
- The reason must quote the words of the label (and its unit) that prove the concept, e.g. "'Rural population', \
1000 No". Never just repeat the parameter name; if you cannot quote such words, skip the parameter.
- Most files hold only a few of these parameters; returning nothing is normal.
- Return only real matches, each with label_id from (B), confidence and a short reason (max 20 words).

(A) Parameters
{params}

(B) Labels: id | file › sheet | label | where | example value | unit
{labels}"""


def _params_text(patterns: list[Pattern]) -> str:
    from .agent import FIELD_INFO
    rows = []
    for p in patterns:
        unit, meaning, src = FIELD_INFO.get(p.column, ("", p.label, ""))
        rows.append(f"{p.field} | {p.label}; {meaning} | unit {unit or p.unit}")
    return "\n".join(rows)


def _labels_text(labels: list[dict]) -> str:
    return "\n".join(f"{i} | {l['profile']} | {l['label']} | {l['kind']} | {l['example']:.6g} | {l.get('unit', '')}"
                     for i, l in enumerate(labels))


def ai_recognise(profs: list[Profile], fields: list[str], *, engine: str = "ollama", model: str = "qwen3.5:9b",
                 url: str = "http://localhost:11434", client=None, chat=None,
                 memory: dict | None = None) -> tuple[dict, str]:
    """One call to an LLM that maps file labels to parameters. Returns (ai_map, log text).
    engine 'ollama' (local, free) or 'claude' (Anthropic API)."""
    import json
    pats = [PATTERN_BY_FIELD[f] for f in fields if f in PATTERN_BY_FIELD and not PATTERN_BY_FIELD[f].compose] \
        + QUANTITIES
    labels = collect_labels(profs)
    if not pats or not labels:
        return {}, "Nothing to match."
    prompt = AI_PROMPT.format(params=_params_text(pats), labels=_labels_text(labels))
    from . import learning
    ex = learning.examples_text(memory)
    if ex:
        prompt += ("\n\n(C) Decisions of the user on earlier files (follow them; the same label means the same thing):\n"
                   + ex)
    if engine == "ollama":
        from .agent import _ollama_chat
        chat = chat or _ollama_chat
        resp = chat(url, {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                          "format": AI_SCHEMA, "think": False, "options": {"num_ctx": 32768, "temperature": 0}})
        text = resp.get("message", {}).get("content", "")
    else:
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"} \
            if model in ("claude-opus-5-5", "claude-sonnet-5-5") else {}
        resp = client.beta.messages.create(
            model=model, max_tokens=16000, messages=[{"role": "user", "content": prompt}],
            output_config={"format": {"type": "json_schema", "schema": AI_SCHEMA}, "effort": "medium"}, **extra)
        if resp.stop_reason == "refusal":
            return {}, "The model declined the request."
        text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        data = json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, re.S)
        data = json.loads(m.group(0)) if m else {"matches": []}
    ai_map, lines = {}, []
    valid = {p.field for p in pats}
    for mt in data.get("matches", []):
        f, i = mt.get("parameter"), mt.get("label_id")
        if f not in valid or not isinstance(i, int) or not 0 <= i < len(labels):
            continue
        lab = labels[i]
        if learning.is_rejected(memory, f, lab["label"]):
            lines.append(f"{f} ← '{lab['label']}': ignored (you marked it wrong before)")
            continue
        reason = str(mt.get("reason", ""))
        conf = mt.get("confidence", "medium")
        # verifier: the reason must quote words of the label, not just the parameter name
        pdesc = next((x for x in pats if x.field == f), None)
        pwords = set(re.findall(r"[a-záéíóúñ]{4,}", (pdesc.label + " " + " ".join(pdesc.names)).lower())) if pdesc else set()
        words = {w for w in re.findall(r"[a-záéíóúñ]{4,}", str(lab["label"]).lower())} - pwords - {"share", "rate"}
        if not words & set(re.findall(r"[a-záéíóúñ]{4,}", reason.lower())):
            conf = "low"
            reason = "(reason does not quote the label) " + reason
        ai_map.setdefault(f, []).append({"profile": lab["profile"], "label": lab["label"],
                                         "confidence": conf,
                                         "reason": reason[:160]})
        lines.append(f"{f} ← '{lab['label']}' ({lab['profile']}, {mt.get('confidence')}): {mt.get('reason', '')}")
    return ai_map, f"{len(labels)} labels read, {len(ai_map)} parameters recognised.\n" + "\n".join(lines)


# ---------------------------------------------------------------- per-file verdict and update report
def file_verdict(src: Source, memory: dict | None = None, share_tables: dict | None = None,
                 ai_map: dict | None = None) -> dict:
    """Is this file relevant for the model? Scans it alone.
    Returns {verdict: relevant | weak | not relevant, reason, found: [(parameter, values, confidence, how)],
             rejected: [text], topics: [labels]}."""
    profs = profiles_from_source(src)
    summ, best = scan([src], ai_map=ai_map, profs=profs, share_tables=share_tables, memory=memory)
    ok = summ[summ.status.isin(["found", "derived"]) | summ.status.str.startswith("partial")]
    strong = ok[ok.confidence.isin(["high", "medium"])]
    weak = ok[ok.confidence == "low"]
    rej = summ[summ.status == "rejected"]
    labels = [l_["label"] for l_ in collect_labels(profs, max_labels=400) if l_["kind"] != "column"] or \
        [str(c) for pr in profs for c in pr.df.columns]
    if src.kind == "pdf":
        topics = [f"{len(src.pages)} pages of text"]
    else:
        topics = ([t for t in labels if " " in str(t)] + [t for t in labels if " " not in str(t)])[:6]
    found = [(r.parameter, r.values, r.confidence, r.how) for r in ok.itertuples()]
    if len(strong):
        verdict = "relevant"
        reason = f"It contains {len(strong)} of the {len(summ)} model inputs" + \
            (f" (and {len(weak)} more with low confidence)" if len(weak) else "") + "."
    elif len(weak):
        verdict = "weak"
        reason = (f"Only low-confidence data for {len(weak)} inputs (for example national totals that would have to be "
                  "split by zone). They are shown but not inserted unless you tick 'Also insert low-confidence values'.")
    else:
        verdict = "not relevant"
        what = ("Its contents: " + "; ".join(f"'{t}'" for t in topics[:4]) + (" …" if len(topics) > 4 else "") + ". ") \
            if topics else ""
        reason = (f"No column or indicator measures any of the {len(summ)} model inputs. " + what
                  + (f"{len(rej)} possible matches were rejected by the checks (wrong concept or implausible values)."
                     if len(rej) else ""))
    return {"verdict": verdict, "reason": reason, "found": found,
            "rejected": [f"{r.parameter.split(':')[1]}: {r.how}" for r in rej.itertuples()], "topics": topics}


def table_changes(old: dict[str, pd.DataFrame], new: dict[str, pd.DataFrame], summary: pd.DataFrame | None = None
                  ) -> pd.DataFrame:
    """Every input cell that the scan wrote: parameter, zone, before, after, new or changed, and from which file."""
    src_of = {}
    if summary is not None:
        src_of = dict(zip(summary["parameter"], summary["source"]))
    rows = []

    def val(v):
        try:
            v = float(v)
            return None if math.isnan(v) else v
        except (TypeError, ValueError):
            return None

    for t in ("zone_parameters", "factor_t0"):
        o, n = old[t].set_index("zone_name"), new[t].set_index("zone_name")
        for c in n.columns:
            if c in ("zone_index",) or c not in o.columns:
                continue
            for z in n.index:
                a, b = val(o.at[z, c]), val(n.at[z, c])
                if b is None or (a is not None and abs(a - b) <= 1e-9 * max(1, abs(a))):
                    continue
                fld = f"{t}:{c}"
                fld = {"zone_parameters:emig_rate_rural": "zone_parameters:abroad_rate_rural",
                       "zone_parameters:emig_rate_urban": "zone_parameters:abroad_rate_urban",
                       "zone_parameters:emigrants_initial": "zone_parameters:abroad_initial"}.get(fld, fld)
                rows.append({"parameter": c, "zone": z, "before": a, "after": b,
                             "change": "new" if a is None else "changed", "file": src_of.get(fld, "")})
    o, n = old["scalar_parameters"].set_index("param_name"), new["scalar_parameters"].set_index("param_name")
    for pn in n.index:
        a, b = val(o["param_value"].get(pn)), val(n.at[pn, "param_value"])
        if b is None or (a is not None and abs(a - b) <= 1e-9 * max(1, abs(a))):
            continue
        rows.append({"parameter": pn, "zone": "—", "before": a, "after": b,
                     "change": "new" if a is None else "changed",
                     "file": src_of.get(f"scalar_parameters:{pn}", "")})
    return pd.DataFrame(rows, columns=["parameter", "zone", "before", "after", "change", "file"])
