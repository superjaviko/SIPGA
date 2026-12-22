"""Checks that the Python simulator reproduces the AnyLogic results.

Usage:  python validate.py
Reference: values read in AnyLogic (EgyptEmigrationSDV2_6Flow11), Upper Egypt at end of 2027 (t = 5).
"""
from pathlib import Path

from egypt_sim import run, scenario_settings
from egypt_sim.data import load_data

# Data exactly as imported in the current .alp (before the December 2026 calibration).
REF = Path(__file__).resolve().parent / "data" / "alp_reference"

ANYLOGIC = {  # scenario: (Prop RuralUpperEgypt, Abroad RuralUpperEgypt)
    1: (1.093, 947_000),
    2: (1.018, 920_000),
    3: (1.164, 1_065_000),
}


def main() -> None:
    ok = True
    print(f"{'Scenario':<24}{'Prop AnyLogic':>14}{'Prop Python':>13}{'Abroad AnyLogic':>17}{'Abroad Python':>15}")
    for s, (prop_ref, abroad_ref) in ANYLOGIC.items():
        # anylogic_urban_birth_bug=True reproduces the .alp as it is today (see docs/technical_notes.md).
        st = scenario_settings(s, anylogic_urban_birth_bug=True, birth_trend=0.0, reclass_rate=0.0)  # .alp has no calibration yet
        r = run(st, load_data(REF / "zone_parameters_anylogic.xlsx", REF / "scenarios_push_pull.xlsx"))
        z = r["zones"]
        u = z[(z.zone == "RuralUpperEgypt") & (z.time == z.time.max())].iloc[0]
        dp = abs(u.Prop - prop_ref)
        da = abs(u.Abroad - abroad_ref) / abroad_ref
        good = dp <= 0.002 and da <= 0.005
        ok &= good
        name = {1: "S1 Continuity", 2: "S2 Rural Resilience", 3: "S3 Problematic"}[s]
        print(f"{name:<24}{prop_ref:>14.3f}{u.Prop:>13.3f}{abroad_ref:>17,.0f}{u.Abroad:>15,.0f}  {'OK' if good else 'DIFFERENT'}")
    print("\nResult:", "matches AnyLogic" if ok else "there are differences")


if __name__ == "__main__":
    main()
