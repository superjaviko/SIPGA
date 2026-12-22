# Data agent, AI engines and online use

Details behind the **🤖 Data agent** tab, and how to run SPIGA online. For everyday use, read the [user manual](../README.md).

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

## Running it online (Streamlit Community Cloud)

The app runs on share.streamlit.io from your GitHub repository (main file `SPIGA/app.py`). Everything works online except the local engine Ollama: Ollama only exists on your PC, so online the AI uses the **Claude API**. When Ollama does not answer, the *Engine* switch starts on "Claude API" by itself.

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
   cd SPIGA\tunnel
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
