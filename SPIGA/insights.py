"""Key results and plain-language insights computed from simulation results.

Nothing here changes the model: these functions only read the output of `run()`
(and of the uncertainty analysis) and summarise it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import ZONE_LABELS, ZONES, ModelData

UPPER = "RuralUpperEgypt"


@dataclass
class Insight:
    kind: str    # topic tag shown on the card: Population, Cities, Abroad, Internal, Drivers, Scenarios, Housing, Uncertainty
    title: str   # one short headline
    text: str    # one or two plain-language sentences


# ---------------------------------------------------------------- small helpers
def fmt_people(x: float, signed: bool = False) -> str:
    """1 234 567 -> '1.23 M', 45 300 -> '45 k'."""
    s = "+" if signed and x > 0 else ("−" if x < 0 else "")
    a = abs(x)
    if a >= 1e6:
        return f"{s}{a/1e6:.2f} M"
    if a >= 1e3:
        return f"{s}{a/1e3:,.0f} k"
    return f"{s}{a:,.0f}"


def _pct(x: float, signed: bool = True, nd: int = 1) -> str:
    return f"{x:+.{nd}f} %" if signed else f"{x:.{nd}f} %"


def _end(res: dict) -> pd.DataFrame:
    z = res["zones"]
    return z[z.time == z.time.max()].set_index("zone").loc[ZONES]


def _start(res: dict) -> pd.DataFrame:
    z = res["zones"]
    return z[z.time == z.time.min()].set_index("zone").loc[ZONES]


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2)


# ---------------------------------------------------------------- headline numbers
def headline(res: dict) -> dict:
    """Start and end values of the headline indicators."""
    n = res["national"]
    f, l = n.iloc[0], n.iloc[-1]
    s0, s1 = _start(res), _end(res)
    return {
        "year0": int(round(f.year)), "year1": int(round(l.year)),
        "pop0": f.PopTotal, "pop1": l.PopTotal,
        "urban0": f.UrbanShare, "urban1": l.UrbanShare,
        "abroad0": f.Abroad, "abroad1": l.Abroad,
        "prop_up0": s0.loc[UPPER, "Prop"], "prop_up1": s1.loc[UPPER, "Prop"],
        "propab_up0": s0.loc[UPPER, "PropAbroad"], "propab_up1": s1.loc[UPPER, "PropAbroad"],
        "rural0": f.Rural, "rural1": l.Rural, "urbanpop0": f.Urban, "urbanpop1": l.Urban,
    }


def population_balance(res: dict) -> dict:
    """Where the population change comes from, summed over the whole horizon.

    births: integral of births. net_abroad: change of the Abroad stock (= departures − returns, exactly).
    deaths: the remainder, so that births − deaths − net_abroad = change in resident population.
    Also returns the departures and returns abroad (integrals).
    """
    n = res["national"]
    t = n["time"].to_numpy()
    births = _trapz((n.RuralBirths + n.UrbanBirths).to_numpy(), t)
    out_ab = _trapz((n.RuralToAbroad + n.UrbanToAbroad).to_numpy(), t)
    ret_ab = _trapz((n.RuralReturn + n.UrbanReturn).to_numpy(), t)
    d_pop = float(n.PopTotal.iloc[-1] - n.PopTotal.iloc[0])
    net_abroad = float(n.Abroad.iloc[-1] - n.Abroad.iloc[0])
    deaths = births - net_abroad - d_pop
    return {"births": births, "deaths": deaths, "net_abroad": net_abroad, "change": d_pop,
            "departures_abroad": out_ab, "returns_abroad": ret_ab,
            "start": float(n.PopTotal.iloc[0]), "end": float(n.PopTotal.iloc[-1])}


def zone_changes(res: dict) -> pd.DataFrame:
    """Per zone: population start/end, growth %, net inter-zone migration (cumulative), abroad change."""
    z = res["zones"]
    rows = []
    for zn in ZONES:
        g = z[z.zone == zn].sort_values("time")
        t = g.time.to_numpy()
        net = _trapz((g.InterIn - g.InterOut).to_numpy(), t)
        rows.append({"zone": zn, "Zone": ZONE_LABELS[zn],
                     "pop0": g.PopZone.iloc[0], "pop1": g.PopZone.iloc[-1],
                     "growth_pct": 100 * (g.PopZone.iloc[-1] / g.PopZone.iloc[0] - 1),
                     "net_internal": net,
                     "abroad_change": g.Abroad.iloc[-1] - g.Abroad.iloc[0],
                     "hh_per_house0": g.HouseholdsToHousesRatio.iloc[0],
                     "hh_per_house1": g.HouseholdsToHousesRatio.iloc[-1]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- drivers of Prop
DRIVERS = [  # (column, label, group)
    ("XWork", "Jobs", "econ"),
    ("XIncome", "Real income", "econ"),
    ("XHousing", "Housing", "econ"),
    ("XLand", "Farm land", "econ"),
    ("XServices", "Services", "soc"),
    ("XSafety", "Safety", "soc"),
    ("XNetworks", "Migrant networks", "soc"),
]


def _logmean(a: float, b: float) -> float:
    return a if abs(b - a) < 1e-12 else (b - a) / (np.log(b) - np.log(a))


def push_drivers(res: dict, data: ModelData, zone: str = UPPER, target: str = "Prop") -> pd.DataFrame:
    """Splits the change of Prop (or PropAbroad) of one zone between start and end into the push-pull factors.

    PushIndex = θ·PushEcon + (1−θ)·PushSoc, each a product of powers of the X factors, so
    ΔPushEcon = L(PushEcon0, PushEcon1) · Δln PushEcon exactly (L = logarithmic mean), and Δln is a sum
    of one term per factor. The contributions therefore add up exactly to ΔProp.
    Positive = pushes more people to leave the zone; negative = keeps people in the zone.
    """
    s = res["settings"]
    i = ZONES.index(zone)
    a, b = _start(res).loc[zone], _end(res).loc[zone]
    if target == "Prop":
        theta, scale = float(data.factor_t0["theta"][i]), float(res["population"]["MigrationFactor"])
    else:
        theta, scale = float(s.theta_abroad), float(res["population"]["MigrationFactor"]) * float(s.abroad_pull)
    w = {"econ": theta, "soc": 1 - theta}
    L = {"econ": _logmean(a.PushEcon, b.PushEcon), "soc": _logmean(a.PushSoc, b.PushSoc)}
    rows = []
    for col, label, grp in DRIVERS:
        dln = float(np.log(b[col] / a[col]))
        # PushEcon = Π X^(−ε); PushSoc = XNetworks^εNet · Π X^(−ε)
        elas = s.epsilon_net if col == "XNetworks" else -s.epsilon
        rows.append({"factor": label, "group": "Economic" if grp == "econ" else "Social",
                     "contribution": scale * w[grp] * L[grp] * elas * dln,
                     "x_start": float(a[col]), "x_end": float(b[col])})
    out = pd.DataFrame(rows)
    out.attrs["start"], out.attrs["end"] = float(a[target]), float(b[target])
    return out


# ---------------------------------------------------------------- scenario comparison
def scenario_table(runs: dict[str, dict]) -> pd.DataFrame:
    """One row per run with the end-of-horizon key results."""
    rows = []
    for name, r in runs.items():
        h = headline(r)
        e = _end(r)
        bal = population_balance(r)
        rows.append({
            "Scenario": name,
            "Population (M)": h["pop1"] / 1e6,
            "Urban share (%)": 100 * h["urban1"],
            "Abroad stock (M)": h["abroad1"] / 1e6,
            "Net emigration (k, total)": bal["net_abroad"] / 1e3,
            "Prop Upper Egypt": h["prop_up1"],
            "PropAbroad Upper Egypt": h["propab_up1"],
            "Unemployment Upper Egypt (%)": 100 * e.loc[UPPER, "Unemp"],
            "Net inter-zone Greater Cairo (k/yr)": (e.loc["GreaterCairo", "InterIn"] - e.loc["GreaterCairo", "InterOut"]) / 1e3,
        })
    return pd.DataFrame(rows).set_index("Scenario")


# ---------------------------------------------------------------- insight generators
def run_insights(res: dict, data: ModelData) -> list[Insight]:
    """Plain-language findings of one run."""
    h = headline(res)
    bal = population_balance(res)
    zc = zone_changes(res)
    y0, y1 = h["year0"], h["year1"]
    yrs = max(y1 - y0, 1)
    out: list[Insight] = []

    # 1. Population
    g = 100 * (h["pop1"] / h["pop0"] - 1)
    cagr = 100 * ((h["pop1"] / h["pop0"]) ** (1 / yrs) - 1)
    out.append(Insight(
        "Population", f"Population reaches {h['pop1']/1e6:.1f} M by {y1} ({_pct(g)})",
        f"Residents in Egypt grow from {h['pop0']/1e6:.1f} M ({y0}) to {h['pop1']/1e6:.1f} M, about {cagr:.1f} % a year. "
        f"Births add {fmt_people(bal['births'])}, deaths remove {fmt_people(bal['deaths'])} and net emigration "
        f"removes {fmt_people(bal['net_abroad'])}: natural growth drives the change, emigration trims "
        f"{100*bal['net_abroad']/max(bal['births']-bal['deaths'],1):.0f} % of it."))

    # 2. Urbanisation
    gr = 100 * (h["rural1"] / h["rural0"] - 1)
    gu = 100 * (h["urbanpop1"] / h["urbanpop0"] - 1)
    dpp = 100 * (h["urban1"] - h["urban0"])
    if abs(dpp) < 0.1:
        verdict = "stays almost unchanged"
    elif dpp < 0:
        verdict = f"falls by {abs(dpp):.1f} points"
    else:
        verdict = f"rises by {dpp:.1f} points"
    why = ("rural areas grow faster than cities (higher rural birth rates are not offset by rural→urban moves)"
           if gr > gu else "cities grow faster than rural areas")
    out.append(Insight(
        "Cities", f"Urban share {verdict} ({100*h['urban0']:.1f} % → {100*h['urban1']:.1f} %)",
        f"Rural population {_pct(gr)}, urban population {_pct(gu)}: {why}."))

    # 3. Abroad
    ga = 100 * (h["abroad1"] / h["abroad0"] - 1)
    n = res["national"].iloc[-1]
    out.append(Insight(
        "Abroad", f"Egyptians abroad: {h['abroad0']/1e6:.2f} M → {h['abroad1']/1e6:.2f} M ({_pct(ga, nd=0)})",
        f"Over the period {fmt_people(bal['departures_abroad'])} leave and {fmt_people(bal['returns_abroad'])} return. "
        f"In {y1} about {fmt_people(n.RuralToAbroad + n.UrbanToAbroad)} leave per year and "
        f"{fmt_people(n.RuralReturn + n.UrbanReturn)} come back."))

    # 4. Internal migration winners / losers
    zs = zc.sort_values("net_internal")
    lose, win = zs.iloc[0], zs.iloc[-1]
    out.append(Insight(
        "Internal", f"{win.Zone} gains most from moves between zones; {lose.Zone} loses most",
        f"Net inter-zone migration over the period: {win.Zone} {fmt_people(win.net_internal, True)}, "
        f"{lose.Zone} {fmt_people(lose.net_internal, True)}. Fastest-growing zone: "
        f"{zc.loc[zc.growth_pct.idxmax(), 'Zone']} ({_pct(zc.growth_pct.max())})."))

    # 5. Drivers of Prop in Upper Egypt
    d = push_drivers(res, data, UPPER, "Prop")
    p0, p1 = d.attrs["start"], d.attrs["end"]
    dd = d.reindex(d.contribution.abs().sort_values(ascending=False).index)
    top = dd.iloc[0]
    second = dd.iloc[1] if len(dd) > 1 and abs(dd.iloc[1].contribution) > 0.002 else None
    verb = lambda c: "pushes people out" if c > 0 else "keeps people in"  # noqa: E731
    txt = (f"Upper Egypt's internal-migration propensity goes from {p0:.3f} to {p1:.3f} "
           f"({_pct(100*(p1/p0-1))} leavers per resident vs {y0}). Main driver: **{top.factor}** "
           f"({top.contribution:+.3f}, {verb(top.contribution)})")
    if second is not None:
        txt += f", then **{second.factor}** ({second.contribution:+.3f})"
    out.append(Insight("Drivers", "What drives migration out of Upper Egypt", txt + "."))

    # 6. Housing pressure in the most crowded zone
    zc["hh_change"] = zc.hh_per_house1 - zc.hh_per_house0
    hz = zc.loc[zc.hh_per_house1.idxmax()]
    trend = "more crowded" if hz.hh_change > 0.005 else ("less crowded" if hz.hh_change < -0.005 else "stable")
    out.append(Insight(
        "Housing", f"Housing is tightest in {hz.Zone} ({hz.hh_per_house1:.2f} households per house)",
        f"It was {hz.hh_per_house0:.2f} in {y0}: {trend}. Above 1 means more urban households than houses, "
        f"which in the model raises the housing push and slows moves into the cities."))
    return out


def scenario_insights(runs: dict[str, dict], data: ModelData) -> list[Insight]:
    """Compares S1/S2/S3 (the first run is the reference)."""
    if len(runs) < 2:
        return []
    tbl = scenario_table(runs)
    names = list(tbl.index)
    ref = names[0]
    out = []
    ab = tbl["Abroad stock (M)"]
    hi, lo = ab.idxmax(), ab.idxmin()
    out.append(Insight(
        "Scenarios", f"Emigration is where scenarios differ most: {hi} has {fmt_people(1e6*(ab[hi]-ab[lo]))} more abroad than {lo}",
        f"Abroad stock at the end: " + ", ".join(f"{n} {ab[n]:.2f} M" for n in names) + "."))
    pr = tbl["Prop Upper Egypt"]
    def _move(n):
        ch = 100 * (pr[n] / pr[ref] - 1)
        return f"{n} {'raises' if ch > 0 else 'lowers'} it by {abs(ch):.1f} %"
    out.append(Insight(
        "Scenarios", "Rural policies change the push out of Upper Egypt",
        f"Share of residents leaving Upper Egypt (Prop) at the end: "
        + ", ".join(f"{n} {pr[n]:.3f}" for n in names) + f". Compared with {ref}, "
        + "; ".join(_move(n) for n in names[1:]) + "."))
    pop = tbl["Population (M)"]
    spread = (pop.max() - pop.min()) * 1e6
    out.append(Insight(
        "Scenarios", f"Total population is almost the same in all scenarios (spread {fmt_people(spread)})",
        "The scenarios change *where* people live and *how many emigrate*, not the size of the population: "
        "births and deaths dominate the total over this horizon."))
    return out


def uncertainty_insights(mc: dict, tor: pd.DataFrame, metric: str) -> list[Insight]:
    """Plain-language reading of the Monte Carlo + tornado results for one output."""
    from .sensitivity import importance  # local import: sensitivity imports model

    a = mc["outputs"][metric][:, -1]
    base = float(mc["base"][metric][-1])
    p5, p50, p95 = np.percentile(a, [5, 50, 95])
    year = int(round(mc["years"][-1]))
    imp = importance(mc, metric)
    out = [Insight(
        "Uncertainty", f"{metric} in {year}: 90 % of runs between {p5:,.3f} and {p95:,.3f}",
        f"The base run gives {base:,.3f} (median of all runs {p50:,.3f}). The range is "
        f"{100*(p95-p5)/abs(base):.0f} % of the base value"
        + (", so this result is robust." if (p95 - p5) / abs(base) < 0.05 else ", so read it as an order of magnitude, not an exact number."))]
    if len(imp):
        top = imp.iloc[0]
        strong = imp[imp.spearman.abs() >= 0.3]
        weak = imp[imp.spearman.abs() < 0.1]
        txt = (f"**{top.parameter}** explains most of the spread (rank correlation {top.spearman:+.2f}: "
               f"{'higher input → higher output' if top.spearman > 0 else 'higher input → lower output'}).")
        if len(strong) > 1:
            txt += " Also important: " + ", ".join(strong.parameter.iloc[1:4]) + "."
        if len(weak):
            txt += f" Little influence: {', '.join(weak.parameter.iloc[:4])}."
        out.append(Insight("Uncertainty", "Which uncertain input matters most", txt))
    t = tor[tor.metric == metric].copy()
    if len(t):
        t["swing"] = (t["output at high"] - t["output at low"]).abs()
        r = t.sort_values("swing").iloc[-1]
        out.append(Insight(
            "Uncertainty", f"Largest one-at-a-time effect: {r.parameter}",
            f"Moving it from {r['low value']:g} to {r['high value']:g} (others at base) moves {metric} "
            f"from {r['output at low']:,.3f} to {r['output at high']:,.3f}. Better data on this input would "
            f"narrow the range the most."))
    return out
