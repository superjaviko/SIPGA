# SPIGA technical notes

For people who maintain the model. To use the simulator, read the [user manual](../README.md).

SPIGA is a Python replica of the AnyLogic System Dynamics model **EgyptEmigrationSDV2_6Flow11**:

- Same 4 sectors: **Population**, **Governorate**, **HousingSector** and **Conditions** (push-pull).
- Same integration: Euler, dt = 0.01 years, 5 zones, stocks Rural, Urban, Abroad, Houses and NativesOut.
- All equations are in `egypt_sim/model.py`, in the function `run`, with the same names as in AnyLogic.
- In the data files, the column names `abroad_*` and `emig_*` are both accepted.

## Validation against AnyLogic

Upper Egypt, end of 2027 (t = 5):

| Scenario | Prop AnyLogic | Prop Python | Abroad AnyLogic | Abroad Python |
|---|---|---|---|---|
| S1 Continuity | 1.093 | 1.094 | 947,000 | 947,008 |
| S2 Rural Resilience | 1.018 | 1.019 | 920,000 | 919,592 |
| S3 Problematic | 1.164 | 1.165 | 1,065,000 | 1,064,843 |

Total population at the end of 2027: 112.1 M in both. To repeat the check: `python validate.py` in the `SPIGA` folder.

## Calibration against CAPMAS (December 2026)

- **BirthTrend = −4.0 %/yr** (setting `birth_trend`): birth rates × exp(trend × (t − 0.5)), fitted to CAPMAS births 2023-2025.
- **ReclassRate = 0.0018 /yr** (setting `reclass_rate`): rural → urban reclassification, not affected by Prop or housing. It is fitted to the census urban-share trend 2006-2017 (−0.055 pp/yr).
- **Death rates × 1.0326** (0.00454 rural, 0.00743 urban): fitted to CAPMAS deaths 2024-2025.
- **HouseholdSize 3.735** (was 3.571) and houses_initial = urban_initial ÷ 3.735: fitted to 11.8 M CAPMAS urban households (1-Jan-2025).

`data/zone_parameters_anylogic.xlsx` holds the calibrated values. `data/alp_reference/` keeps the data of the current .alp, used by `validate.py`. Do not keep −4 %/yr to 2050. The AnyLogic steps are in the project guide `guia_calibracion_modelo.md` (not in this repository).

## Differences from the current .alp (please read)

1. **BirthRateUrban reads the rural column.** In Governorate, the parameter `BirthRateUrban` has the value `zoneArray("birth_rate_rural")` (0.0219 instead of 0.0164). This adds about 240,000 urban births per year, and the 2027 population comes out at 112.1 M instead of 110.9 M.
   - Python uses the correct urban rate by default.
   - To get exactly the AnyLogic numbers, tick **Advanced → Replicate current .alp** in the app.
   - Fix in AnyLogic: in Governorate → BirthRateUrban, change the value to `zoneArray("birth_rate_urban")`.
2. **RuralToAbroad adds `+ MigrationFactor`** at the end of the formula (≈ 1 person per year). It changes nothing visible, but it is not needed. Python does not add it (the code has an option `anylogic_abroad_plus_mf` to replicate it).
3. **PriceR and PriceU** are 1 in the Simulation experiment (= +1 %/year bread price inflation in S1). In Python the bread price sliders start at 0. Buttons S1–S3 do not change them, like `loadScenario`.

## Using it from Python (no interface)

```python
from egypt_sim import run, scenario_settings

r = run(scenario_settings(3, years=27))      # S3 to 2050
r["national"].to_excel("s3_2050.xlsx")       # national totals by month
r["zones"].query("zone == 'GreaterCairo'")   # all variables for Cairo
```

## Logos and credits (About tab)

The logos and the credits are not in the code: they are in the `branding` and `img` folders next to `app.py`.

- `img/`: put the logo images here (PNG with transparent background works best, JPG and SVG also work). They appear in a white band at the top of the page and in the **About** tab, left to right in alphabetical order (name them `1_cerere.png`, `2_university.png`... to choose the order; the number is needed, because the screenshots of this README are in the same folder).
- `branding/credits.json`: developer(s), institutions, funding, data sources, version, year, contact. Values written as `[like this]` are placeholders and are not shown. The developer and project also appear at the bottom of the side menu and in the footer.
- The `"logos"` list in `credits.json` sets the order and the small label under each logo (now CERERE and PRIMA, without labels; the brain logo is only in the About us card; write `\n` in a label to break the line). If the list is empty, every numbered image in `img/` is shown.
- The `"about_us"` block sets the **About us** card at the top of the About tab (logo, name and website).
- `"footer_logo"` is the logo shown centred just above the footer text (now the Human Systems Symbiosis Lab brain, linked to its website).
- To show one logo at the top of the side menu too, write its file name in `"main_logo"`.

After a change, reload the page in the browser (no need to restart).
