# Egypt Migration Simulator (Python)

Python replica of the AnyLogic System Dynamics model **EgyptEmigrationSDV2_6Flow11**, with a graphical interface in the browser (Streamlit).

- Same 4 sectors: **Population**, **Governorate**, **HousingSector** and **Conditions** (push-pull).
- Same data: reads `zone_parameters_anylogic.xlsx` and `scenarios_push_pull.xlsx` (folder `data/`).
- Same integration: Euler, dt = 0.01 years, 5 zones, stocks Rural, Urban, Abroad, Houses and NativesOut.
- Same menu: buttons S1, S2, S3, rural and urban sliders, Reset, and Epsilon/EpsilonNet under "Advanced".


**Start without data.** The simulator opens with all 38 data inputs empty and no results. Load data in the **🤖 Data agent** tab (drop files, or press *📦 Add the model's own data files* and *Scan files*) or in **Input data** (*Load the model's original data*). As soon as every input has a value the model runs, and the headline numbers and the population of each zone are animated through the simulated years (turn it off, or replay it, in the sidebar). The behavioural assumptions of the model (Index* weights, lookup tables, scenarios) are not data inputs and stay loaded.

## Validation against AnyLogic

Upper Egypt, end of 2027 (t = 5):

| Scenario | Prop AnyLogic | Prop Python | Abroad AnyLogic | Abroad Python |
|---|---|---|---|---|
| S1 Continuity | 1.093 | 1.094 | 947,000 | 947,008 |
| S2 Rural Resilience | 1.018 | 1.019 | 920,000 | 919,592 |
| S3 Problematic | 1.164 | 1.165 | 1,065,000 | 1,064,843 |

Total population at the end of 2027: 112.1 M in both. To repeat the check: `python validate.py`.

## Calibration against CAPMAS (December 2026)

- **BirthTrend = −4.0 %/yr** (setting `birth_trend`): birth rates × exp(trend × (t − 0.5)), fitted to CAPMAS births 2023-2025.
- **ReclassRate = 0.0018 /yr** (setting `reclass_rate`): rural → urban reclassification, not affected by Prop or housing. It is fitted to the census urban-share trend 2006-2017 (−0.055 pp/yr).
- **Death rates × 1.0326** (0.00454 rural, 0.00743 urban): fitted to CAPMAS deaths 2024-2025.
- **HouseholdSize 3.735** (was 3.571) and houses_initial = urban_initial ÷ 3.735: fitted to 11.8 M CAPMAS urban households (1-Jan-2025).

`data/zone_parameters_anylogic.xlsx` holds the calibrated values. `data/alp_reference/` keeps the data of the current .alp, used by `validate.py`. Do not keep −4 %/yr to 2050. The AnyLogic steps are in `anylogic/guia_calibracion_modelo.md`.

## Differences from the current .alp (please read)

1. **BirthRateUrban reads the rural column.** In Governorate, the parameter `BirthRateUrban` has the value `zoneArray("birth_rate_rural")` (0.0219 instead of 0.0164). This adds about 240,000 urban births per year, and the 2027 population comes out at 112.1 M instead of 110.9 M.
   - Python uses the correct urban rate by default.
   - To get exactly the AnyLogic numbers, tick **Advanced → Replicate current .alp** in the app.
   - Fix in AnyLogic: in Governorate → BirthRateUrban, change the value to `zoneArray("birth_rate_urban")`.
2. **RuralToAbroad adds `+ MigrationFactor`** at the end of the formula (≈ 1 person per year). It changes nothing visible, but it is not needed. Python does not add it (the code has an option `anylogic_abroad_plus_mf` to replicate it).
3. **PriceR and PriceU** are 1 in the Simulation experiment (= +1 %/year bread price inflation in S1). In Python the bread price sliders start at 0. Buttons S1–S3 do not change them, like `loadScenario`.

## Step by step in VS Code (Windows)

### 1. Install (once)

1. Install **Python 3.11 or newer (3.13 works)** from python.org. In the installer, tick **"Add python.exe to PATH"**.
2. Install **VS Code** (code.visualstudio.com).
3. Open VS Code → Extensions icon (squares on the left) → search **Python** (by Microsoft) → Install.

### 2. Open the simulator folder

1. Download `python_simulator.zip` from the project, right-click → **Extract All…** → for example into `C:\Users\jerne\Models`.
2. In VS Code: **File → Open Folder…** → choose `C:\Users\jerne\Models\python_simulator`.
3. On the left you will see:

| File | What it is |
|---|---|
| `app.py` | the graphical interface |
| `validate.py` | comparison with AnyLogic |
| `requirements.txt` | required libraries |
| `data/` | the two Excel files (`alp_reference/`: reference data for `validate.py`; `test/`: sample CSV files) |
| `img/` | logos and screenshots |
| `egypt_sim/data.py` | reads the Excel files |
| `egypt_sim/model.py` | the equations (the engine) |
| `egypt_sim/sensitivity.py` | uncertainty analysis (Monte Carlo, tornado) |
| `egypt_sim/agent.py` | Data agent: reads source files and proposes input values (Claude API) |
| `egypt_sim/insights.py` | key findings and drivers, computed from the results |
| `egypt_sim/theme.py` | colours, chart style and card layout |
| `.streamlit/config.toml` | the app theme (light, blue accent) |

### 3. Create the environment and install the libraries (once)

Open the terminal (**Terminal → New Terminal**) and type only these command lines, one at a time:

```
cd C:\Users\jerne\Models\python_simulator
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If PowerShell says it cannot run scripts, first type `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, and repeat the activate line.

### 4. Check it matches AnyLogic

```
python validate.py
```

It should end with `Result: matches AnyLogic`.

### 5. Open the interface

```
streamlit run app.py
```

The first time, Streamlit asks for an email: leave it empty and press Enter. The browser opens at `http://localhost:8501`. To close it, go back to the terminal and press `Ctrl + C`.

Next time you only need:

```
cd C:\Users\jerne\Models\python_simulator
.venv\Scripts\activate
streamlit run app.py
```

## Updating an existing copy (December 2026 dashboard)

If you already have the simulator in `C:\Users\jerne\Models\python_simulator`, extract the new zip over it (or copy these files): `app.py`, `README.md`, `requirements.txt`, `egypt_sim\insights.py` (new), `egypt_sim\theme.py` (new), `.streamlit\config.toml` (new folder) and `img\dashboard_*.png`. The model, data and `validate.py` did not change. Then, once:

```
.venv\Scripts\activate
pip install -r requirements.txt --upgrade
```

(the dashboard needs Streamlit 1.50 or newer).

## Dashboard (what you see first)

![Overview](img/dashboard_overview.png)

- **Header and KPI cards** (always visible): population, urban share, Egyptians abroad, and the two Upper Egypt propensities, each with its change since 2023.
- **Overview tab**: *Key findings* written automatically from the run (population, cities, abroad, internal migration, drivers, housing), the **S1 / S2 / S3 comparison** (findings, table with differences vs S1, four small charts) and, after you run the Uncertainty tab, a short robustness check. A glossary explains Prop, PropAbroad, Attr and Retention.
- **Drivers tab**: where the population change comes from (births, deaths, net emigration), which push-pull factor drives Prop or PropAbroad in each zone (the bars add up exactly to the change), and which zones gain or lose people.
- Every chart has a one-line explanation under it; sliders have a ⓘ tooltip.
- The findings only read the results: the model equations are unchanged and `python validate.py` still matches AnyLogic.

## Logos and credits (About tab)

The logos and the credits are not in the code: they are in the `branding` and `img` folders next to `app.py`.

- `img/`: put the logo images here (PNG with transparent background works best, JPG and SVG also work). They appear in a white band at the top of the page and in the **About** tab, left to right in alphabetical order (name them `1_cerere.png`, `2_university.png`... to choose the order; the number is needed, because the screenshots of this README are in the same folder).
- `branding/credits.json`: developer(s), institutions, funding, data sources, version, year, contact. Values written as `[like this]` are placeholders and are not shown. The developer and project also appear at the bottom of the side menu and in the footer.
- The `"logos"` list in `credits.json` sets the order and the small label under each logo (now CERERE and PRIMA, without labels; the brain logo is only in the About us card; write `\n` in a label to break the line). If the list is empty, every numbered image in `img/` is shown.
- The `"about_us"` block sets the **About us** card at the top of the About tab (logo, name and website).
- `"footer_logo"` is the logo shown centred just above the footer text (now the Human Systems Symbiosis Lab brain, linked to its website).
- To show one logo at the top of the side menu too, write its file name in `"main_logo"`.

After a change, reload the page in the browser (no need to restart).

## Using the interface

- **▶ Run simulation** (top of the sidebar): runs the model with the current sliders and input data, like the Run button in AnyLogic. When you change something, a blue note reminds you to press Run. Tick **Auto-run when inputs change** if you prefer the results to update at once.
- **Left sidebar**: click S1, S2 or S3 and the sliders jump to the scenario values. Move any slider: the title says "(modified)". **Reset** goes back to the chosen scenario.
- **Advanced**: Epsilon, EpsilonNet, Beta, KU, ThetaAbroad, horizon (up to 30 years, e.g. 2050), time step dt, and the checkbox to replicate the current .alp.
- **Compare S1, S2 and S3 in the charts**: draws the three scenarios on the same charts in every tab (the Overview always compares them).
- **Tabs**: Overview, Drivers, Population, Push-pull (Prop, PropAbroad, Attr, Retention, unemployment), Migration (between zones and rural↔urban), Abroad, Housing, Uncertainty, Table (values by zone for the year you choose), Download, Data agent, Input data.
- **Input data**: the 4 tables that AnyLogic imports into its Database (zone_parameters, scalar_parameters, lookup_tables, factor_t0). Double-click a cell to edit it, then press Run. You can also upload your own Excel files (same sheet names), restore the original data, and download the edited tables as Excel files ready to re-import into AnyLogic. A warning appears if, for example, a dest_from_* column no longer sums to 1.
- **Download**: an Excel file with the key findings, the S1/S2/S3 comparison, the settings, national totals and all variables by zone (yearly and monthly).

## Uncertainty tab (sensitivity analysis)

Many inputs are assumptions (Epsilon, EpsilonNet, ThetaAbroad, KU, Beta) or uncertain data (ReturnRate, AbroadRate, inter-zone and rural↔urban rates, birth rate). The **Uncertainty** tab:

1. Takes the scenario currently shown (sidebar + Run) as the base.
2. Lists the uncertain inputs with a low and high value. Edit the ranges, untick the ones to keep fixed. "×" inputs multiply the data (1 = data as it is); "log scale" samples wide ranges evenly (ReturnRate × 0.5–4 covers 0.03 vs 0.125).
3. **▶ Run uncertainty analysis** runs the model 50–1000 times (Latin hypercube sampling; 200 runs ≈ 10 s for 5 years).
4. Shows, for the output you choose:
   - **Fan chart**: median, 50 % and 90 % ranges, and the base run.
   - **Tornado**: how much the final value moves when one input goes to its low or high value (others at base).
   - **Importance**: rank (Spearman) correlation between each input and the output when all inputs vary together.
   - **Table** of all 8 outputs in the final year (base, p5, median, p95).
5. **Download uncertainty results (Excel)**: inputs, every run, bands for each output, tornado and importance.

The same functions can be used from Python: `from egypt_sim.sensitivity import monte_carlo, tornado, DEFAULT_PARAMS`.

## Running it online (Streamlit Community Cloud)

The app runs on share.streamlit.io from your GitHub repository (main file `app.py`). Everything works online except the local engine Ollama: Ollama only exists on your PC, so online the AI uses the **Claude API**. When Ollama does not answer, the *Engine* switch starts on "Claude API" by itself.

**Add the Claude key as a secret (never in GitHub):**

1. Get an API key: sign in at console.anthropic.com (a Claude Console account, separate from claude.ai) → *Settings → Billing*: add some credit (a few US$ is enough to start) → *API keys → Create key*. Copy it (it starts with `sk-ant-api03-`). A key with 0 credit fails with a "credit balance" message.
2. On share.streamlit.io, open your app's menu **⋮ → Settings → Secrets** (or, in the running app, **Manage app → ⋮ → Settings → Secrets**).
3. Paste this line, with your key between the quotes, and press **Save**:

   ```toml
   ANTHROPIC_API_KEY = "sk-ant-api03-..."
   ```

4. The app restarts in about a minute. In *Data agent → ⚙ Options* you should see "✓ Claude API key found".

The key is stored by Streamlit, not in the repository. `.gitignore` excludes `.streamlit/secrets.toml`, and `.streamlit/secrets.toml.example` shows the format. To use the same secrets file on your PC, copy it to `.streamlit/secrets.toml` and put your key there (an environment variable `ANTHROPIC_API_KEY` or `ant auth login` also work).

**Cost.** AI recognition is one short call per scan. Choose `claude-haiku-5-5` in *⚙ Options → Claude model* for the lowest cost, `claude-sonnet-5-5` for a middle option; `claude-opus-5-5` is the most accurate. Anyone who opens a public app can use your key and credit, so keep the app private (Settings → Sharing) or set a monthly spend limit in the Console.

### Using Ollama online (free): a tunnel to your PC

Streamlit Cloud cannot run Ollama, but it can use the Ollama of **your PC** through a tunnel. The model then runs on your computer: free, but it works only while the PC is on, Ollama is open and the tunnel window is running. The labels of the scanned files travel from Streamlit Cloud to your PC through the tunnel (HTTPS).

Steps with ngrok (free account; your address stays the same every time; protected by a secret token). In PowerShell on the PC:

1. Make sure Ollama works locally: `ollama run qwen3.5:9b "hola"`.
2. Create a free account at ngrok.com, then install and connect ngrok (once):
   ```
   winget install ngrok.ngrok
   ngrok config add-authtoken <the authtoken shown in the ngrok dashboard>
   ```
   In the ngrok dashboard, *Domains* shows your free address, e.g. `your-name.ngrok-free.dev`.
3. Make a secret token (once) and keep it:
   ```
   [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")
   ```
4. Open `tunnel\ollama_ngrok.yaml`, replace `PUT_YOUR_TOKEN_HERE` with the token, save.
5. Start the tunnel (leave this window open while you use the app):
   ```
   cd C:\Users\jerne\Models\python_simulator\tunnel
   ngrok http 11434 --host-header=localhost:11434 --traffic-policy-file ollama_ngrok.yaml
   ```
6. In share.streamlit.io → your app → **Settings → Secrets** add (simple lines first, the `[OLLAMA_HEADERS]` block at the end):
   ```toml
   OLLAMA_URL = "https://your-name.ngrok-free.dev"

   [OLLAMA_HEADERS]
   Authorization = "Bearer <your token>"
   ```
7. After the restart, *Data agent → ⚙ Options* starts on "Ollama"; press **🔌 Test Ollama**.

Notes: without the token, anybody who finds the address could use your PC's Ollama (Ollama has no password of its own); never put the token in GitHub. `OLLAMA_ORIGINS` and `OLLAMA_HOST` do not need to change (the tunnel talks to Ollama as `localhost`). If the PC is off, the app says so and you can switch to Claude or turn the AI off. Alternative without an account: `cloudflared tunnel --url http://localhost:11434 --http-host-header localhost:11434` gives a `https://….trycloudflare.com` address, but it changes every time and has no password, so use it only for short tests. `https://user:password@host` addresses (ngrok basic auth) are also accepted in `OLLAMA_URL`.

**Without a key** the app still works: leave the 🧠 AI switch off and the keyword scan fills the parameters it recognises.

## Data agent tab (fill the input data from source files)

Loads your source files, finds in them the data the model needs, inserts it, and tells you what is still missing.

```
FAOSTAT ─┐
DataBank ─┤      Scan files (seconds, no AI)          values found → input tables → ▶ Run simulation
CAPMAS  ──┼──►   pattern of the 38 model inputs  ──►  table: found / missing, source, how it was matched
ELMPS   ──┘                                            missing → which files to add  (optional: ask an AI)
```

1. **Sources**: upload files (Excel, CSV, PDF, Parquet, Stata .dta, TXT, JSON) or type a folder on your PC.
2. **Scan files** (`egypt_sim/scanner.py`): dropping a file only reads it (the table shows *not scanned yet*); nothing is analysed or changed until you press **🔎 Scan files**. The model has a fixed list of 38 inputs (zone parameters, push-pull factors, scalars). Each one is searched in every sheet by its exact model name (`rural_initial`, `RuralInitial`, `InterOutRateRural`…) and by the usual indicator codes and labels (`POP_EST`, `UNEMP_RATE`, `WAGE_MEAN`, `SP.DYN.CBRT.IN`, "crude birth rate"…). The scanner finds the header row, the governorate/zone, urban/rural and year columns by itself, takes 2023 (or the closest year), converts units (% → fraction, per 1000 → per person), adds governorates into the 5 zones (sum for people, population-weighted mean for rates) and keeps the best match. `pop0` and `houses_initial` are derived (rural + urban, urban ÷ HouseholdSize). It takes a few seconds.
   - The values found are **inserted** at once (choose *Replace* or *Fill only empty cells*); **Undo** restores the previous data.
   - The table shows each parameter: found / partial / missing / derived, the values by zone, the file, how it was matched and the confidence ("national value used for every zone" is medium, values read from PDF text are low).
   - For what is missing it says which data to add (e.g. "birth and death rates → CAPMAS vital statistics or World Bank SP.DYN.CBRT.IN"). Parameters not found keep their current value.
   - **Run simulation with these data** runs the model at once.
   - **Derivations**: when a parameter is not in the files as such, it is computed from related quantities with fixed formulas: rural = total − urban, urban = total × urban %, rural = total × (1 − urban %), birth/death rate = births/deaths ÷ population, HouseholdSize = urban population ÷ urban households, houses_initial = urban households (or urban_initial ÷ HouseholdSize), pop0 = total. The table shows status *derived* and the formula with every input and where it came from.
   - **National-only files** (e.g. a Worldometer or World Bank table for all Egypt): totals such as rural or urban population are split into the 5 zones with the current zone shares of the model data, with confidence *low* and a note asking for zone or governorate data. Rates (birth, death) are used as one national value for every zone (*medium*).
   - **🧠 AI recognition (optional switch)**: names in your files do not need to match. One quick call to an AI model (Ollama local or Claude) reads only the column names and indicator labels of your files (with one example value each, not the data) and says which label is which parameter, e.g. "Tasa natalidad (x1000)" = birth rate, "Habitantes" with a column Ámbito = Urbano/Rural = urban and rural population. The scanner then extracts, converts and aggregates the values exactly as for keyword matches; *What the AI recognised* lists each match with its reason. It is a single call, so it should take about a minute or less with qwen3.5:9b (not yet measured on a real PC).
3. **Optional: ask an AI model** for what the scan did not find (useful for PDFs or unusual layouts). It is slower (minutes), only proposes values, and you review and apply them.

**Checks against wrong values.** Every label the AI recognises is verified by fixed rules before it is used: it must contain a word for the concept (population, household, unemployment, attainment…) and none of the words of a different concept (completion rate, graduates, %, age group…); the AI's reason must quote the label, otherwise the match becomes low confidence. Values of dimension columns (Sex, Age group, "All age ranges") are never sent to the AI. Population totals must be plausible for Egypt (total 90–130 M, rural 30–90 M, urban 25–70 M) and rural + urban must agree with a total population found in the files. **Only medium and high confidence values are inserted**; low ones are shown with `inserted = no (low confidence)` unless you tick *Also insert low-confidence values*. A value is only inserted if it is plausible (for example ShareFemale 0.40–0.60, birth rate 5–60 per 1000, shares 0–1); otherwise the row says `rejected` and why. In long tables with more dimensions (Sex, Age group, Activity…) the scanner takes the Total / Both sexes rows, and units such as `1000 No` are multiplied by 1000. ShareFemale needs the female and total population (World Bank SP.POP.TOTL.FE.ZS, or FAOSTAT domain *Annual population* (OA)); a share of women among workers or internet users is not accepted. ShareLowEdu/MidEdu/HighEdu are derived from World Bank SE.SEC.CUAT.UP.ZS and SE.TER.CUAT.ST.ZS (adults 25+, confidence medium because the ELMPS categories may differ); school completion rates are not used. Format examples: `data/test/prueba_formato_faostat_poblacion_OA.csv` and `data/test/prueba_formato_worldbank_educacion.csv` (illustrative numbers, not official data).

### Is this file useful? What did it change?

Every file you drop (or read from a folder) is checked at once on its own: the file list shows **✅ yes / ⚠ weak / ❌ no**, and the **📋 Agent report** says why (which inputs it contains, or what it contains instead and why possible matches were rejected). Then all files are scanned again and the report lists every input cell that was filled for the first time or changed (before → after, and from which file), and how many inputs are still missing.

For each new file the report also shows **📄 What is in this file**, a summary in plain language (`egypt_sim/summary.py`): what the file is (format, size, what one row is, which survey), what it talks about (topics found in the column names, variable labels and indicator names, with an example), where and when (governorates/zones, urban/rural split, years), whether it is **useful for the simulation** (✔ inputs found, ✖ inputs its topics relate to but that cannot be taken from it, and why, ○ topics the model does not use) and **what to do**. It is written by fixed rules, without AI, in milliseconds. When *recognise parameters by meaning (AI)* is on, the same AI engine (Claude or Ollama) rewrites it from the same facts: only names, labels and counts are sent, never the data rows.

### The agent learns from you

In **3 · Review** every row has a **your check** column: choose **✓ correct** or **✗ wrong** and press **🎓 Teach the agent**. The decision is saved in `data/agent_memory.json` (created on first use, plain JSON):

- ✓ correct: the same column name or indicator label (in any file) is used first for that parameter next time;
- ✗ wrong: that label is never used again for that parameter, neither by the keyword search nor by the AI, and the scan is redone at once. For a derived value (e.g. rural = total − urban) the decision applies to the labels it was computed from.

**✍ Teach a mapping by hand** links a parameter (or a source quantity such as total population) to any column or indicator of your files. **🎓 What the agent has learned** lists every decision; you can forget rows, export the file, import a colleague's file, or reset it. The AI recognition step also receives these decisions as examples. Nothing is trained or sent anywhere: the agent gets more accurate because it reuses your decisions.


If a file cannot be added, a red message under **Add sources** says why. Old Excel 97-2003 `.xls` files (FAOSTAT and other portals) need `xlrd`: run `pip install -r requirements.txt` once with the `.venv` active. Many portal `.xls` downloads are really HTML or CSV, and these are read too.

Example with the project files: `elmps2023_governorates_long.csv` + `fuentes_tasas_migracion_elmps2023.xlsx` fill 19 of 38 inputs (populations, push-pull factors, inter-zone rates and destinations) with the same values as the model data.

**Free engine: Ollama (local, recommended to start).** The tab has an *Engine* switch. "Ollama (free, local)" runs an open model on your PC: no cost, no limits, and the ELMPS data never leave the computer. It is less accurate than Claude, so review the proposals carefully. Set it up once:

1. Install Ollama from ollama.com (Windows installer). It runs in the background.
2. In a terminal download a model: `ollama pull qwen3.5:9b` (about 6 GB; needs ~8 GB of free RAM or GPU memory). With a strong PC (≥ 24 GB) `qwen3.5:35b-a3b` is more accurate. You can type any other Ollama model name in the *Local model* box.
3. In the tab choose *Ollama (free, local)*, the model, and press **Run agent**. A run can take several minutes on a laptop.

Local models cannot read PDF files directly: they search and read the extracted text of the pages. The local agent works one field at a time (e.g. `rural_initial` for the 5 zones) with short conversations, and is reminded once if it stops without recording a value. For governorate tables both engines use the `zone_aggregate` tool, which recognises the usual spellings of the 27 governorates (Kalyoubia, Alex., Fayoum…) and sums or averages them into the 5 zones.

Tip for local models: choose few fields per run and write in *Extra instructions* where the data are, e.g. "rural_initial = POP_EST, Area == Rural, sum by zone".

**Claude API key (only for the paid engine).** The agent needs access to the Claude API (a Claude Console account, separate from claude.ai):

- Easiest: install the `ant` CLI and run `ant auth login` (browser sign-in, no key to copy), or
- create a key at console.anthropic.com and set it before starting the app: in PowerShell `$env:ANTHROPIC_API_KEY = "sk-ant-..."`, then `streamlit run app.py`. You can also paste the key in the tab (kept only for the session).

**Model and cost.** Default `claude-opus-5-5` (most accurate); `claude-sonnet-5-5` is cheaper and faster, `claude-haiku-5-5` the cheapest. The tab shows the tokens used and an approximate cost after each run (with a few small files a run usually costs from a few cents to about 1 US$ with Opus at "high" effort; long PDFs cost more). Refused requests are retried automatically on a fallback model (Opus/Sonnet only).

## Changing data

- With the **Data agent** tab (see above), from your source files.
- Easiest: change values in the **Input data** tab and press Run. Those edits last until you close the app; use the download buttons to keep them.
- Permanent: the data are in `data/`. If you change a value in an Excel file, save it and restart the app (`Ctrl + C`, then `streamlit run app.py`).
- Column names `abroad_*` and `emig_*` are both accepted.
- All equations are in `egypt_sim/model.py`, in the function `run`, with the same names as in AnyLogic.

## Using it from Python (no interface)

```python
from egypt_sim import run, scenario_settings

r = run(scenario_settings(3, years=27))      # S3 to 2050
r["national"].to_excel("s3_2050.xlsx")       # national totals by month
r["zones"].query("zone == 'GreaterCairo'")   # all variables for Cairo
```
