# SPIGA user manual

This manual explains how to install SPIGA, run a simulation and read the results. You do not need to know how to program. For a general description of the project, see the [main README](../README.md).

1. [Install SPIGA](#1-install-spiga)
2. [Open and close it](#2-open-and-close-it)
3. [Your first simulation](#3-your-first-simulation)
4. [Choose and change a scenario](#4-choose-and-change-a-scenario)
5. [Read the results](#5-read-the-results)
6. [Use your own data](#6-use-your-own-data)
7. [Edit the data by hand](#7-edit-the-data-by-hand)
8. [Measure the uncertainty](#8-measure-the-uncertainty)
9. [Download the results](#9-download-the-results)
10. [Solve common problems](#10-solve-common-problems)
11. [More information](#11-more-information)

## 1. Install SPIGA

You only do this once. The commands are for Windows.

1. Install **Python 3.11 or newer** from [python.org](https://www.python.org/downloads/). In the installer, tick **Add python.exe to PATH**.
2. On the [GitHub page](https://github.com/superjaviko/SIPGA), press **Code → Download ZIP** and extract it. If you use Git, clone the repository instead.
3. Open the extracted folder, then the `SPIGA` folder inside it (the one that contains `app.py`). Right-click an empty area and choose **Open in Terminal**.
4. Type these lines one at a time:

   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

On Mac or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate` for the first two lines.

**Optional check:** `python validate.py` should end with `Result: matches AnyLogic`.

## 2. Open and close it

Open a terminal in the `SPIGA` folder and type:

```
.venv\Scripts\activate
streamlit run app.py
```

The browser opens at `http://localhost:8501`. If Streamlit asks for an email the first time, leave it empty and press Enter.

To close SPIGA, go back to the terminal and press `Ctrl + C`.

## 3. Your first simulation

SPIGA opens **without data**, so the results are empty at first.

![SPIGA when it opens](img/manual_start.png)

1. In the **🤖 Data agent** tab, press **📦 Add the model's own data files (ELMPS 2023 / CAPMAS)**.
2. Press **🔎 Scan files**. After a few seconds you should see **38 found**.
3. Press **▶ Run simulation** at the top of the left sidebar.
4. Open the **Overview** tab to read the results.

**Shortcut:** in the **Input data** tab, press **Load the model's original data**. The model then runs by itself the first time.

![Results in the Overview tab](img/dashboard_overview.png)

## 4. Choose and change a scenario

Everything is in the left sidebar.

1. Press **S1**, **S2** or **S3**. The sliders move to the values of that scenario.
2. If you want, move any slider. The scenario name then shows *(modified)*.
3. Press **▶ Run simulation**. Results do not change until you press it.

| Button | Scenario | What changes |
|---|---|---|
| S1 | Continuity | Nothing: current trends continue |
| S2 | Rural Resilience | More rural jobs, income, land and services, safer villages, 10 % more returns |
| S3 | Problematic | Fewer jobs, −4 %/year real income, less house building, worse land and safety, 20 % more pull abroad, 20 % fewer returns |

**The sliders**

| Group | Sliders | How to read them |
|---|---|---|
| Economic factors | Work, Real income, Bread price, Land | Change per year; 0 = no change beyond the natural trend |
| Economic factors | Housing | Multiplies house building; 1 = as today |
| Social factors | Services, Safety | Change per year; 0 = no change |
| Abroad | Emigration pull, Returns | Multipliers; 1 = as today |

**Other controls**

- **↺ Reset sliders to scenario** goes back to the values of the chosen scenario.
- **Auto-run when inputs change** updates the results at once, without pressing Run.
- **Animate the results when running** and **⟲ Replay the animation** control the short animation.
- **Compare S1, S2 and S3 in the charts** draws the three scenarios together in the chart tabs. Press Run after you turn it on.
- **Advanced** contains the **Horizon** (1 to 30 years from 2023; 5 by default), the time step and the model assumptions. Keep the default assumptions unless you know the model.

> **Long horizons:** by default, birth rates keep falling 4 % a year. This fits recent years but is not realistic up to 2050. For long runs, move **BirthTrend** in *Advanced* closer to 0.

## 5. Read the results

The cards at the top show the main figures at the end of the run and the change since 2023.

| Tab | What you find |
|---|---|
| **Overview** | Key findings, comparison of S1, S2 and S3, and a glossary |
| **Drivers** | Why the population changes, what pushes people to leave each zone, and which zones gain or lose people |
| **Population** | Total, rural and urban population by zone |
| **Push-pull** | Tendency to leave, attraction, retention and unemployment by zone |
| **Migration** | Moves between zones, and between villages and cities |
| **Abroad** | Egyptians abroad, departures and returns |
| **Housing** | Urban houses and households per house |
| **Uncertainty** | How sure the results are ([section 8](#8-measure-the-uncertainty)) |
| **Table** | Values by zone for the year you choose |
| **About** | Credits, funding and data sources |

**Four words you will see often**

| Word | Meaning |
|---|---|
| **Prop** | Tendency to move to another zone. 1 = the 2023 rate; 1.10 = 10 % more people leave |
| **PropAbroad** | The same for emigration abroad |
| **Attr** | How attractive a zone is as a destination |
| **Retention** | Above 1, people are more likely to stay than in 2023; below 1, more likely to leave |

Results are scenarios, not forecasts: they show what would happen under the chosen assumptions.

## 6. Use your own data

The **🤖 Data agent** looks in your files for the 38 inputs the model needs. It accepts Excel, CSV, TSV, PDF, Parquet, Stata (`.dta`), JSON and text files, for example from CAPMAS, FAOSTAT, the World Bank or ELMPS.

1. **Drop your files** in the first box. Nothing changes yet.
2. Choose how to insert values under **⚙ Options**: *Replace with the values found* or *Fill only empty cells*.
3. Press **🔎 Scan files**.
4. Read the **📋 Agent report**: whether each file is useful, what changed and what is still missing.
5. **Review** the values found. Mark rows **✓ correct** or **✗ wrong** and press **🎓 Teach the agent**, so that it does better next time.
6. Press **▶ Run simulation with these data**.

![Review of the values found](img/manual_review.png)

- **↶ Undo the scan** restores the previous data.
- Low-confidence values are shown but not inserted, unless you tick *Also insert low-confidence values*.
- The model runs only when every input has a value. If something is missing, add another file or fill the cell in **Input data**.

**Using AI (optional).** The scan works without AI. Turn on **🧠 Also recognise parameters by meaning (AI)** if your files use unusual names. You can choose:

- **Ollama**: free, and it runs on your PC. Install it from [ollama.com](https://ollama.com) and run `ollama pull qwen3.5:9b` once.
- **Claude API**: paid, and it needs an API key.

Always review what the AI proposes. Setup, costs and all the checks are in [Data agent, AI engines and online use](docs/data_agent_and_online.md).

> **Keep your keys safe:** never write an API key in a file that you upload to GitHub.

## 7. Edit the data by hand

1. Open the **Input data** tab and double-click a cell.
2. Correct any warning that appears under the tables.
3. Press **▶ Run simulation**.

You can also upload your own `zone_parameters_anylogic.xlsx` and `scenarios_push_pull.xlsx` (with the same sheet names) and press **Load uploaded files**.

Your changes last until you close or reload the page. To keep them, use the **Download edited…** buttons at the bottom of the tab and upload those files next time.

## 8. Measure the uncertainty

Some inputs are assumptions or uncertain data. The **Uncertainty** tab runs the model many times with different values and shows the range of possible results.

1. Choose a scenario and press **▶ Run simulation**. That run is the base.
2. In the **Uncertainty** tab, check the low and high value of each input. Untick the ones you want to keep fixed.
3. Choose the number of runs. 200 is a good start.
4. Press **▶ Run uncertainty analysis**.
5. Choose an **Output** and read the charts:
   - **Fan chart**: the most likely range over time. A wider band means more uncertainty.
   - **Tornado**: how much each input changes the final result by itself.
   - **Importance**: which inputs matter most when all of them change together.

**Download uncertainty results (Excel)** saves everything.

## 9. Download the results

In the **Download** tab, press **Download Excel**. The file contains the key findings, the scenario comparison, the settings, the national totals and all the variables by zone.

To get the detailed results of the three scenarios in one file, turn on **Compare S1, S2 and S3 in the charts** and press Run first.

## 10. Solve common problems

| Problem | What to do |
|---|---|
| The results show "—" or *No results yet* | Load the data first ([section 3](#3-your-first-simulation)) |
| I moved a slider and nothing changed | Press **▶ Run simulation**, or tick **Auto-run when inputs change** |
| *Some input cells are empty* | Fill them in **Input data**, or add another file in **Data agent** |
| Windows says it cannot run scripts | Type `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y` and activate again |
| `streamlit` is not recognised | Activate the environment first: `.venv\Scripts\activate` |
| An old `.xls` file cannot be read | Run `pip install -r requirements.txt` again, or save the file as `.xlsx` |
| A very large file fails in the online app | Use a summary table by governorate or zone, or run SPIGA on your PC |
| Ollama does not answer | Open Ollama and press **🔌 Test Ollama** in *Data agent → ⚙ Options*, or turn the AI off |

## 11. More information

- [Main README](../README.md): what SPIGA is and how the model works.
- [Data agent, AI engines and online use](docs/data_agent_and_online.md): how the scan works, Ollama, Claude and Streamlit Cloud.
- [Technical notes](docs/technical_notes.md): validation, calibration, differences from AnyLogic, use from Python, logos and credits.
