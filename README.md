# SPIGA

**Simulator Platform for Intelligent Grain Allocation**

SPIGA is an interactive simulator of how the population of Egypt grows and moves: between villages and cities, between five zones of the country, and abroad. It starts in 2023, runs for up to 30 years and lets you compare what happens when jobs, income, housing, services or safety change.

It is developed by the [Human Systems Symbiosis Lab](https://www.uss-lab.it/) for **CERERE** (*CEreals REsiliency REvolution for agile supply chain management in the Mediterranean*), a project funded by **PRIMA**, the Partnership for Research and Innovation in the Mediterranean Area.

![SPIGA overview](SPIGA/img/dashboard_overview.png)

> **Want to use it?** Go to the [user manual](SPIGA/README.md): installation, first run and every tab, step by step.

## What it is for

Where people live shapes where grain is needed. SPIGA helps researchers and planners to:

- project the rural, urban and emigrant population of each zone;
- compare scenarios side by side;
- see which factors push people to leave a zone, and which make them stay;
- measure how uncertain the results are, and which inputs matter most;
- load new data from Excel, CSV, PDF or Stata files.

**Current scope.** This version covers population and migration. It does not calculate grain demand or grain allocation yet. In the app, the simulator appears under the name *Egypt Migration Simulator*.

## How the model works

SPIGA is a **system dynamics** model: it follows stocks (rural residents, urban residents, emigrants, houses) and the flows that change them (births, deaths, moves, returns, construction). It reproduces in Python a model first built in AnyLogic.

| Sector | What it represents |
|---|---|
| Population | How gender, education and employment affect the tendency to migrate |
| Governorate | Births, deaths, rural-urban moves, moves between zones, emigration and returns |
| Housing | Urban houses, construction, demolition and housing shortage |
| Conditions | Push-pull factors: jobs, real income, housing, land, services, safety and migrant networks |

The five zones are **Upper Egypt**, **Delta**, **Greater Cairo**, **Alexandria** and **Suez Canal**.

## Scenarios

| Scenario | Idea |
|---|---|
| **S1 Continuity** | Current trends continue |
| **S2 Rural Resilience** | Rural jobs, income, land, services and safety improve, and more emigrants return |
| **S3 Problematic** | Jobs, income, land and safety get worse, fewer houses are built, and emigration abroad is more attractive |

Results with the data included in this repository, from 2023 to the start of 2028:

| Indicator | 2023 | S1 | S2 | S3 |
|---|---|---|---|---|
| Population in Egypt (million) | 103.7 | 109.9 | 110.0 | 109.7 |
| Egyptians abroad (million) | 1.58 | 1.98 | 1.93 | 2.22 |
| Tendency to leave Upper Egypt for another zone (about 1 = 2023 level) | 0.99 | 1.09 | 1.02 | 1.16 |

These are scenario results, not forecasts. The scenario values are assumptions that you can change in the app.

## Main features

- **Dashboard** with key findings written automatically, charts by zone and a scenario comparison.
- **Data agent** that reads your files, finds the 38 inputs the model needs and says what is missing. AI is optional.
- **Uncertainty analysis** with up to 1,000 runs, ranges for each result and a ranking of the inputs.
- **Excel download** of the findings, settings and results.

## Data and validation

The included data come mainly from **ELMPS 2023** (Egypt Labor Market Panel Survey) and are calibrated with **CAPMAS** statistics. With the original AnyLogic data and settings, SPIGA matches the AnyLogic model in the three scenarios. See the [technical notes](SPIGA/docs/technical_notes.md).

## Quick start

You need Python 3.11 or newer.

```
git clone https://github.com/superjaviko/SIPGA.git
cd SIPGA/SPIGA
pip install -r requirements.txt
streamlit run app.py
```

The simulator opens without data. The [user manual](SPIGA/README.md#3-your-first-simulation) shows how to load it and run the first simulation.

## Repository structure

```
README.md                 this general description
SPIGA/
├── README.md             user manual
├── app.py                the interface (Streamlit)
├── validate.py           comparison with AnyLogic
├── requirements.txt      Python libraries
├── egypt_sim/            the model, uncertainty analysis and data agent
├── data/                 input data, reference data and sample files
├── docs/                 technical notes, data agent details and online use
├── img/                  logos and screenshots
├── branding/             credits shown in the app
└── tunnel/               optional: use the AI on your own PC from the online app
```
