"""AI data agent: reads source files and proposes values for the model's input tables.

Flow (the agent never changes the tables by itself):
  1. The user gives source files (FAOSTAT, World Bank DataBank, CAPMAS, ELMPS...) as
     CSV, Excel, Parquet, Stata (.dta), PDF, TXT or JSON.
  2. `target_cells()` lists the cells to fill: the empty ones, or the fields the user picks.
  3. `run_agent()` lets Claude explore the files with small tools (preview, filter/aggregate,
     PDF search) and record each value with `propose_values` (value, source, location,
     method, confidence).
  4. The GUI shows the proposals; the user accepts or edits them, and `apply_proposals()`
     writes the accepted ones into the tables.

Needs the `anthropic` package and an API key (ANTHROPIC_API_KEY) or an `ant auth login` profile.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from .data import ZONES

DEFAULT_MODEL = "claude-opus-5-5"
MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
# Server-side refusal fallback: supported on Opus 5.5 and Sonnet 5.5, not on Haiku 5.5.
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
MAX_RESULT_CHARS = 15_000
PDF_INLINE_MAX_PAGES = 100
PDF_INLINE_MAX_BYTES = 20_000_000

# ---------------------------------------------------------------- what the model needs
ZONE_GOVERNORATES = {
    "RuralUpperEgypt": "Beni Suef, Faiyum, Minya, Asyut, Sohag, Qena, Aswan, Luxor, Red Sea, New Valley",
    "RuralDelta": "Damietta, Dakahlia, Sharqia, Kafr El Sheikh, Gharbia, Monufia, Beheira",
    "GreaterCairo": "Cairo, Giza, Qalyubia",
    "Alexandria": "Alexandria, Matrouh",
    "SuezCanal": "Port Said, Suez, Ismailia, North Sinai, South Sinai",
}

# Spellings found in CAPMAS, ELMPS, World Bank and FAOSTAT files -> canonical governorate name.
_GOV_ALIASES = {
    "Cairo": ["cairo", "alqahira", "qahira"],
    "Giza": ["giza", "gizeh", "aljiza", "jiza"],
    "Qalyubia": ["qalyubia", "qalyubiya", "kalyoubia", "kalyubia", "qaliubiya", "qalubia", "kaliobeya"],
    "Alexandria": ["alexandria", "alex", "iskandariya", "alexandrie"],
    "Matrouh": ["matrouh", "matruh", "marsamatrouh", "matrooh"],
    "Port Said": ["portsaid", "bursaid"],
    "Suez": ["suez", "alsuways", "suways"],
    "Ismailia": ["ismailia", "ismailiya", "ismailiyah"],
    "North Sinai": ["northsinai", "shamalsina"],
    "South Sinai": ["southsinai", "janubsina"],
    "Damietta": ["damietta", "dumyat", "domiat"],
    "Dakahlia": ["dakahlia", "dakahlya", "daqahliya", "dakahleya", "daqahlia"],
    "Sharqia": ["sharqia", "sharkia", "sharqiya", "sharkeya", "sharqiyah"],
    "Kafr El Sheikh": ["kafrelsheikh", "kafrsheikh", "kafralsheikh", "kafrelshiekh", "kafrashshaykh"],
    "Gharbia": ["gharbia", "gharbiya", "gharbeya", "gharbiyah"],
    "Monufia": ["monufia", "menoufia", "minufiya", "menofia", "monofeya", "menoufiya"],
    "Beheira": ["beheira", "behera", "buhayra", "beheirah", "bohaira"],
    "Beni Suef": ["benisuef", "banisuwayf", "benisweif", "banisuef"],
    "Faiyum": ["faiyum", "fayoum", "fayyum", "fayum", "faiyoum"],
    "Minya": ["minya", "menia", "minia", "almenia"],
    "Asyut": ["asyut", "assiut", "assyut", "asiut"],
    "Sohag": ["sohag", "suhag", "sawhaj"],
    "Qena": ["qena", "qina", "kena"],
    "Luxor": ["luxor", "aluqsur", "uqsur"],
    "Aswan": ["aswan"],
    "Red Sea": ["redsea", "bahrahmar", "albahralahmar"],
    "New Valley": ["newvalley", "wadigedid", "alwadialjadid", "wadialjadid"],
}


def _norm_gov(name) -> str:
    t = re.sub(r"[^a-z]", "", str(name).lower())
    for pre in ("governorate", "gov"):
        t = t.replace(pre, "")
    if t.startswith(("el", "al")) and t[2:] in {a for v in _GOV_ALIASES.values() for a in v}:
        t = t[2:]
    return t


_ALIAS_TO_GOV = {a: g for g, v in _GOV_ALIASES.items() for a in v}
GOV_TO_ZONE = {g.strip(): z for z, gs in ZONE_GOVERNORATES.items() for g in gs.split(",")}


def gov_to_zone(name) -> str | None:
    g = _ALIAS_TO_GOV.get(_norm_gov(name))
    return GOV_TO_ZONE.get(g) if g else None

# field -> (unit, meaning, usual source)
FIELD_INFO: dict[str, tuple[str, str, str]] = {
    # zone_parameters
    "rural_initial": ("people", "rural population of the zone at the start (2023)", "ELMPS 2023 weighted, CAPMAS census/estimates"),
    "urban_initial": ("people", "urban population of the zone at the start (2023)", "ELMPS 2023 weighted, CAPMAS"),
    "birth_rate_rural": ("1/year per person", "crude birth rate, rural areas (births per person per year, NOT per 1000)", "CAPMAS vital statistics"),
    "birth_rate_urban": ("1/year per person", "crude birth rate, urban areas (per person, NOT per 1000)", "CAPMAS vital statistics"),
    "death_rate_rural": ("1/year per person", "crude death rate, rural areas (per person, NOT per 1000)", "CAPMAS vital statistics"),
    "death_rate_urban": ("1/year per person", "crude death rate, urban areas (per person, NOT per 1000)", "CAPMAS vital statistics"),
    "inter_out_rate_rural": ("1/year", "share of the zone's rural residents who move to another zone each year", "ELMPS 2023 moves 2013-2022 / 10"),
    "inter_out_rate_urban": ("1/year", "share of the zone's urban residents who move to another zone each year", "ELMPS 2023 moves 2013-2022 / 10"),
    "in_urban_share": ("fraction 0-1", "share of people arriving in the zone who settle in urban areas", "ELMPS 2023"),
    "houses_initial": ("houses", "urban dwellings at the start = urban_initial / HouseholdSize", "CAPMAS households"),
    "dest_from_upper": ("fraction 0-1", "of people leaving Upper Egypt, share going to the row's zone (column sums to 1, own zone = 0)", "ELMPS OD matrix"),
    "dest_from_delta": ("fraction 0-1", "same, leaving the Delta", "ELMPS OD matrix"),
    "dest_from_cairo": ("fraction 0-1", "same, leaving Greater Cairo", "ELMPS OD matrix"),
    "dest_from_alex": ("fraction 0-1", "same, leaving Alexandria", "ELMPS OD matrix"),
    "dest_from_suez": ("fraction 0-1", "same, leaving Suez Canal", "ELMPS OD matrix"),
    "emig_rate_rural": ("1/year", "share of the zone's rural residents who emigrate abroad each year", "ELMPS 2023 migration module"),
    "emig_rate_urban": ("1/year", "share of the zone's urban residents who emigrate abroad each year", "ELMPS 2023 migration module"),
    "abroad_rate_rural": ("1/year", "share of the zone's rural residents who emigrate abroad each year", "ELMPS 2023 migration module"),
    "abroad_rate_urban": ("1/year", "share of the zone's urban residents who emigrate abroad each year", "ELMPS 2023 migration module"),
    "emigrants_initial": ("people", "emigrants from the zone living abroad in 2023", "ELMPS 2023 q14101-q14111, World Bank/UN migrant stock"),
    "abroad_initial": ("people", "emigrants from the zone living abroad in 2023", "ELMPS 2023, World Bank/UN migrant stock"),
    "return_rate": ("1/year", "share of the zone's emigrants who return each year", "ELMPS 2023 returns / emigrant stock"),
    "return_rural_share": ("fraction 0-1", "share of returnees who settle in rural areas", "ELMPS 2023"),
    # factor_t0
    "pop0": ("people", "total population of the zone at t0 (rural + urban)", "same as rural_initial + urban_initial"),
    "unemp0": ("fraction 0-1", "unemployment rate age 15-64 (0.08 = 8 %)", "ELMPS, CAPMAS labour force survey, World Bank"),
    "wage0": ("EGP/month", "mean monthly wage of employees", "ELMPS, CAPMAS"),
    "services0": ("percent 0-100", "mean of % households with tap water, sewerage and internet", "ELMPS, CAPMAS census"),
    "safe0": ("percent 0-100", "% of people 15+ who feel safe at night", "ELMPS q12318"),
    "family_near0": ("percent 0-100", "% of women with family less than a day away", "ELMPS"),
    "natives_out0": ("people", "people born in the zone living in another zone or abroad", "ELMPS place of birth"),
    "theta": ("fraction 0-1", "share of moves made for work reasons", "ELMPS"),
    # scalar_parameters
    "MigrationNormalRU": ("1/year", "normal rural->urban migration rate within a zone", "ELMPS"),
    "MigrationNormalUR": ("1/year", "normal urban->rural migration rate within a zone", "ELMPS"),
    "HouseholdSize": ("people/house", "mean urban household size", "CAPMAS"),
    "ConstructionNormal": ("1/year", "normal yearly construction of houses as share of stock", "CAPMAS housing statistics"),
    "DemolitionNormal": ("1/year", "yearly demolition as share of stock", "CAPMAS housing statistics"),
    "ShareFemale": ("fraction 0-1", "share of women in the population", "CAPMAS, World Bank"),
    "ShareLowEdu": ("fraction 0-1", "share with low education", "ELMPS, CAPMAS"),
    "ShareMidEdu": ("fraction 0-1", "share with medium education", "ELMPS, CAPMAS"),
    "ShareHighEdu": ("fraction 0-1", "share with high education", "ELMPS, CAPMAS"),
    "ShareUnemployed": ("fraction 0-1", "share of unemployed in the population", "ELMPS, CAPMAS"),
}

ROW_KEY = {"zone_parameters": "zone_name", "factor_t0": "zone_name", "scalar_parameters": "param_name"}
_SKIP_COLS = {"zone_name", "zone_index", "param_name", "unit", "agent", "table_name", "x"}


def _num_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in _SKIP_COLS]


def all_fields(tables: dict[str, pd.DataFrame]) -> list[str]:
    """Field ids the user can choose: 'table:column', 'scalar_parameters:Name' or 'lookup_tables:Name'."""
    out = []
    for t in ("zone_parameters", "factor_t0"):
        out += [f"{t}:{c}" for c in _num_cols(tables[t])]
    out += [f"scalar_parameters:{p}" for p in tables["scalar_parameters"]["param_name"]]
    out += [f"lookup_tables:{n}" for n in tables["lookup_tables"]["table_name"].unique()]
    return out


def _is_empty(v) -> bool:
    try:
        return v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v)
    except (TypeError, ValueError):
        return False


def target_cells(tables: dict[str, pd.DataFrame], fields: list[str] | None = None,
                 only_empty: bool = True) -> list[dict]:
    """Cells the agent must fill. fields=None means every field. only_empty keeps only empty cells."""
    wanted = set(fields) if fields else set(all_fields(tables))
    cells = []

    def add(table, row, column, value, info_key):
        if only_empty and not _is_empty(value):
            return
        unit, meaning, src = FIELD_INFO.get(info_key, ("", "", ""))
        cells.append({"table": table, "row": str(row), "column": column,
                      "current": None if _is_empty(value) else float(value),
                      "unit": unit, "meaning": meaning, "usual_source": src})

    for t in ("zone_parameters", "factor_t0"):
        df = tables[t]
        for c in _num_cols(df):
            if f"{t}:{c}" in wanted:
                for _, r in df.iterrows():
                    add(t, r["zone_name"], c, r[c], c)
    for _, r in tables["scalar_parameters"].iterrows():
        if f"scalar_parameters:{r['param_name']}" in wanted:
            add("scalar_parameters", r["param_name"], "param_value", r["param_value"], r["param_name"])
    for _, r in tables["lookup_tables"].iterrows():
        if f"lookup_tables:{r['table_name']}" in wanted:
            add("lookup_tables", f"{r['table_name']}@x={r['x']:g}", "y", r["y"], r["table_name"])
    return cells


def count_empty(tables: dict[str, pd.DataFrame]) -> int:
    return len(target_cells(tables, None, only_empty=True))


def blank_tables(tables: dict[str, pd.DataFrame], fields: list[str]) -> dict[str, pd.DataFrame]:
    """Copy of the tables with the chosen fields emptied (to test the agent, or to rebuild data)."""
    new = {k: v.copy() for k, v in tables.items()}
    for f in fields:
        t, name = f.split(":", 1)
        df = new[t]
        if t in ("zone_parameters", "factor_t0"):
            df[name] = df[name].astype(float)
            df[name] = float("nan")
        elif t == "scalar_parameters":
            df.loc[df["param_name"] == name, "param_value"] = float("nan")
        else:
            df["y"] = df["y"].astype(float)
            df.loc[df["table_name"] == name, "y"] = float("nan")
    return new


# ---------------------------------------------------------------- source files
@dataclass
class Source:
    name: str
    kind: str                                   # "table", "pdf" or "text"
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    pages: list[str] = field(default_factory=list)   # PDF or text pages
    pdf_bytes: bytes | None = None
    note: str = ""
    info: dict = field(default_factory=dict)        # facts on the whole file (rows, variables, labels), for summaries


# ---- memory guard: Streamlit Community Cloud gives an app about 1 GB of RAM in total, and a big
# microdata file (e.g. the ELMPS .dta: 70,636 people x 4,464 variables, about 2.5 GB once in memory)
# would crash the whole app ("Oh no. Error running app"). Tables are therefore read with a memory
# budget: when the whole table would not fit, only the columns that can matter for the model are read.
# Set the environment variable SIM_MAX_TABLE_MB to raise or lower the budget (e.g. 2000 on a 32 GB PC).
MAX_TABLE_MB = float(os.environ.get("SIM_MAX_TABLE_MB", "80"))
MAX_EXCEL_MB = 40          # .xlsx files are unzipped in memory: about 10-30x their size on disk

# Columns always kept (geography, area, time, sex/age, survey weights) and columns whose name or label
# speaks about something the model uses. Compared with the lower-case name and label.
_KEEP_COLS = re.compile(
    r"gov|governorate|province|region|zone|district|markaz|urban|rural|area|locality|\burb|\brur|"
    r"year|anno|\baño|round|period|sex|gender|\bage\b|^age|weight|expan|wgt|\bwt\b|"
    r"hh_?size|house|dwell|pop|birth|death|fertil|mortal|migr|move|abroad|emig|return|"
    r"unemp|employ|labou?r|educ|school|literac|income|wage|poverty|services|water|sanit|electric|"
    r"crop|land|agri|farm", re.I)


def _pick_columns(names: list[str], labels: dict[str, str], bytes_per_col: float, budget_mb: float) -> list[str]:
    """The columns to read when a table does not fit in the budget: kept/topic columns first, in file order."""
    max_cols = max(5, int(budget_mb * 1e6 // max(bytes_per_col, 1)))
    hits = [c for c in names if _KEEP_COLS.search(str(c)) or _KEEP_COLS.search(str(labels.get(c, "")))][:max_cols]
    if len(hits) < max_cols:                      # room left: the other columns, in file order
        keep = set(hits) | set([c for c in names if c not in hits][:max_cols - len(hits)])
        hits = [c for c in names if c in keep]
    return hits


def _sniff_sep(data: bytes, encoding: str) -> str:
    import csv
    sample = data[:65536].decode(encoding, "replace")
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _read_csv(data: bytes, budget_mb: float | None = None) -> pd.DataFrame:
    """CSV/TSV with the fast C parser (the python parser used ~1 GB for an 80 MB file). Big files: only
    the useful columns (see _pick_columns)."""
    budget = MAX_TABLE_MB if budget_mb is None else budget_mb
    for enc in ("utf-8-sig", "latin-1"):
        try:
            sep = _sniff_sep(data, enc)
            head = pd.read_csv(io.BytesIO(data), sep=sep, encoding=enc, nrows=200)
            usecols = None
            est_mb = len(data) / 1e6 * 3             # text -> pandas objects, roughly
            if est_mb > budget and len(head.columns) > 5:
                per_col = est_mb * 1e6 / len(head.columns)
                usecols = _pick_columns(list(head.columns), {}, per_col, budget)
            with warnings.catch_warnings():       # mixed-type id columns: harmless here
                warnings.simplefilter("ignore", pd.errors.DtypeWarning)
                df = pd.read_csv(io.BytesIO(data), sep=sep, encoding=enc, usecols=usecols, low_memory=True)
            df.attrs["file_info"] = {"format": "CSV text", "rows": len(df), "columns": len(head.columns),
                                     "labels": {str(c): "" for c in head.columns}}
            if usecols is not None:
                df.attrs["note"] = (f"Big file: only {len(usecols)} of {len(head.columns)} columns were read "
                                    f"(geography, area, year, weights and model topics) to stay within "
                                    f"{budget:.0f} MB of memory.")
            return df
        except UnicodeDecodeError:
            continue
        except pd.errors.ParserError:
            break
    return pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding="latin-1", on_bad_lines="skip")


def _stata_reader(data: bytes):
    """pandas StataReader that does not stop on badly encoded text (the ELMPS .dta has some: pandas 3
    raises 'utf-8 codec can't decode byte 0xd8'). Bad bytes become '?'."""
    from pandas.io.stata import StataReader

    class _Tolerant(StataReader):
        def _decode(self, s: bytes) -> str:
            s = s.partition(b"\0")[0]
            try:
                return s.decode(self._encoding)
            except UnicodeDecodeError:
                return s.decode(self._encoding or "utf-8", "replace")

        def _read_strls(self) -> None:
            enc = self._encoding
            try:
                super()._read_strls()
            except UnicodeDecodeError:          # read them again, replacing bad bytes
                import codecs
                name = "sim_utf8_replace"
                try:
                    codecs.lookup(name)
                except LookupError:
                    u = codecs.lookup("utf-8")
                    codecs.register(lambda n: codecs.CodecInfo(
                        u.encode, lambda b, errors="strict": codecs.utf_8_decode(b, "replace", True), name=name)
                        if n == name else None)
                self._encoding = name
                try:
                    super()._read_strls()
                finally:
                    self._encoding = enc

    return _Tolerant(io.BytesIO(data), convert_categoricals=False)


def _read_dta(name: str, data: bytes, budget_mb: float | None = None) -> pd.DataFrame:
    """Stata .dta in chunks, within the memory budget, with value labels applied where they are unique."""
    budget = MAX_TABLE_MB if budget_mb is None else budget_mb
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with _stata_reader(data) as rd:
            labels = rd.variable_labels()            # opens the file and reads the header
            names = list(rd._varlist)
            nobs = int(rd._nobs)
            lab_of = dict(zip(names, getattr(rd, "_lbllist", []) or []))   # variable -> value-label set
            full_mb = nobs * len(names) * 8 / 1e6
            cols = None
            if full_mb > budget:
                cols = _pick_columns(names, labels, nobs * 8, budget)
            # each chunk holds every column of the file before the selection: keep a chunk under ~40 MB
            chunk = max(500, int(40e6 // max(1, len(names) * 8)))
            parts = []
            while True:
                try:
                    part = rd.read(nrows=chunk, columns=cols)
                except StopIteration:
                    break
                if part.empty:
                    break
                parts.append(part)
                if sum(len(p) for p in parts) >= nobs:
                    break
            df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols or names)
            del parts
            try:
                vl = rd.value_labels()
                for c in df.columns:
                    if lab_of.get(c) not in vl:
                        continue
                    m = vl[lab_of[c]]
                    if len(set(m.values())) == len(m) and df[c].notna().any():
                        df[c] = df[c].map(lambda v, m=m: m.get(v, v)).astype("category")
            except Exception:  # noqa: BLE001 - labels are a convenience
                pass
    df.attrs["labels"] = {c: labels.get(c, "") for c in df.columns}
    # facts on the whole file (also the variables not read), used by the plain-language summary
    df.attrs["file_info"] = {"format": "Stata (.dta)", "rows": nobs, "columns": len(names),
                             "labels": {n: labels.get(n, "") for n in names}}
    if cols is not None:
        df.attrs["note"] = (f"Big Stata file ({nobs:,} rows × {len(names):,} variables, about {full_mb:,.0f} MB in "
                            f"memory): only {len(cols)} variables were read (geography, area, year, weights and "
                            f"model topics) to stay within {budget:.0f} MB. Person-level microdata gives few model "
                            "inputs: the aggregated files in elmps2023/ (e.g. elmps2023_governorates_long.csv) "
                            "work better.")
    return df


def _read_parquet(data: bytes, budget_mb: float | None = None) -> pd.DataFrame:
    budget = MAX_TABLE_MB if budget_mb is None else budget_mb
    cols = None
    try:
        import pyarrow.parquet as pq
        md = pq.ParquetFile(io.BytesIO(data)).metadata
        names = [md.schema.column(i).name for i in range(md.num_columns)]
        if md.num_rows * len(names) * 8 / 1e6 > budget:
            cols = _pick_columns(names, {}, md.num_rows * 8, budget)
    except Exception:  # noqa: BLE001 - no pyarrow metadata: read all
        names = []
    df = pd.read_parquet(io.BytesIO(data), columns=cols)
    if names:
        df.attrs["file_info"] = {"format": "Parquet", "rows": len(df), "columns": len(names),
                                 "labels": {str(n): "" for n in names}}
    if cols is not None:
        df.attrs["note"] = (f"Big file: only {len(cols)} of {len(names)} columns were read to stay within "
                            f"{budget:.0f} MB of memory.")
    return df


def _read_excel_any(name: str, data: bytes) -> dict[str, pd.DataFrame]:
    """Excel files, including the many ".xls" downloads that are really HTML or CSV/TSV text
    (FAOSTAT, World Bank and other portals often do this)."""
    if len(data) > MAX_EXCEL_MB * 1e6:
        raise ValueError(f"{name} is {len(data) / 1e6:.0f} MB: Excel files this big do not fit in the memory of the "
                         "online app. Save the sheet you need as CSV, or keep only the needed sheets/columns.")
    head = data[:2048].lstrip().lower()
    if data[:4] == b"PK\x03\x04":                      # real .xlsx / .xlsm (zip)
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, engine="openpyxl")
    elif data[:4] == b"\xd0\xcf\x11\xe0":                # real old .xls (Excel 97-2003)
        try:
            import xlrd  # noqa: F401
        except ImportError as e:
            raise ValueError(f"{name} is an old Excel 97-2003 file: run 'pip install xlrd' once in the terminal "
                             "(with the .venv active) and restart the app, or save it as .xlsx in Excel.") from e
        try:
            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, engine="xlrd")
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"the file looks damaged ({e}). If it opens in Excel, save it as .xlsx and add it again.") from e
    elif head.startswith((b"<", b"\xef\xbb\xbf<")):        # HTML table saved as .xls
        tables = pd.read_html(io.StringIO(data.decode("utf-8", "replace")))
        sheets = {f"table{i + 1}": t for i, t in enumerate(tables)}
    else:                                                # CSV/TSV text saved as .xls
        sheets = {"data": _read_csv(data)}
    sheets = {str(k): v for k, v in sheets.items() if not v.empty}
    if not sheets:
        raise ValueError(f"{name}: no table with data was found in the file.")
    return sheets


def load_source(name: str, data: bytes) -> Source:
    """Reads one file (bytes) into a Source. Unknown formats are read as text."""
    ext = Path(name).suffix.lower()
    if ext in (".csv", ".tsv", ".parquet", ".dta"):
        df = (_read_csv(data) if ext in (".csv", ".tsv") else _read_parquet(data) if ext == ".parquet"
              else _read_dta(name, data))
        info = df.attrs.pop("file_info", {})          # popped: pandas copies attrs on every operation
        return Source(name, "table", {"data": df}, note=df.attrs.get("note", ""), info=info)
    if ext in (".xlsx", ".xlsm", ".xls"):
        return Source(name, "table", _read_excel_any(name, data))
    if ext == ".json":
        try:
            obj = json.loads(data.decode("utf-8", "replace"))
            return Source(name, "table", {"data": pd.json_normalize(obj)})
        except (ValueError, TypeError):
            pass
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        pages = [(p.extract_text() or "") for p in reader.pages]
        return Source(name, "pdf", pages=pages, pdf_bytes=data)
    text = data.decode("utf-8", "replace")
    return Source(name, "text", pages=[text[i:i + 4000] for i in range(0, len(text), 4000)] or [""])


def load_folder(folder: str | Path, max_mb: float = 600) -> list[Source]:
    """Reads every supported file in a folder (not recursive)."""
    out = []
    for p in sorted(Path(folder).iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED and p.stat().st_size <= max_mb * 1e6:
            out.append(load_source(p.name, p.read_bytes()))
    return out


SUPPORTED = (".csv", ".tsv", ".xlsx", ".xlsm", ".xls", ".parquet", ".dta", ".json", ".pdf", ".txt", ".md")


def _pdf_inline(s: Source) -> bool:
    return (s.kind == "pdf" and s.pdf_bytes is not None and len(s.pages) <= PDF_INLINE_MAX_PAGES
            and len(s.pdf_bytes) <= PDF_INLINE_MAX_BYTES)


def describe_sources(sources: list[Source], inline_pdfs: bool = True) -> str:
    """Short overview of every file: sheets, size, columns and first rows."""
    parts = []
    for s in sources:
        if s.kind == "table":
            for sh, df in s.frames.items():
                cols = ", ".join(f"{c} ({df[c].dtype})" for c in list(df.columns)[:80])
                more = f" ... and {len(df.columns) - 80} more columns" if len(df.columns) > 80 else ""
                head = df.head(4).to_csv(index=False)[:2500]
                parts.append(f"### source={s.name!r} sheet={sh!r}: {len(df):,} rows x {len(df.columns)} columns\n"
                             f"Columns: {cols}{more}\nFirst rows:\n{head}")
        elif s.kind == "pdf":
            how = "attached below as a document" if inline_pdfs and _pdf_inline(s) else "too large to attach: use pdf_search / pdf_pages"
            parts.append(f"### source={s.name!r}: PDF, {len(s.pages)} pages ({how})")
        else:
            parts.append(f"### source={s.name!r}: text, {len(s.pages)} chunks of 4000 characters; "
                         f"start:\n{s.pages[0][:1500]}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- tools
TOOLS = [
    {
        "name": "table_preview",
        "description": "Shows rows of a table source (CSV/Excel sheet/Parquet/Stata). Use it to see the layout "
                       "and codes. Returns CSV text, at most 60 rows.",
        "input_schema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "File name as listed."},
                "sheet": {"type": "string", "description": "Sheet name as listed ('data' for CSV/Parquet/Stata)."},
                "offset": {"type": "integer", "description": "First row (0-based)."},
                "limit": {"type": "integer", "description": "Number of rows, max 60."},
                "columns": {"type": "array", "items": {"type": "string"},
                            "description": "Columns to show; empty list = all."},
            },
            "required": ["source", "sheet", "offset", "limit", "columns"],
        },
    },
    {
        "name": "column_values",
        "description": "Distinct values of one column with their row counts (most frequent first, max 200). "
                       "Use it to find the exact spelling of countries, governorates, items, years or codes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"}, "sheet": {"type": "string"}, "column": {"type": "string"},
            },
            "required": ["source", "sheet", "column"],
        },
    },
    {
        "name": "table_query",
        "description": "Filters a table and optionally groups and aggregates it. Use it to compute values "
                       "(e.g. weighted shares from survey microdata, or a country-year value from FAOSTAT/World Bank). "
                       "Filters are combined with AND. agg 'none' returns the filtered rows (max 200). "
                       "'weighted_mean' and 'weighted_sum' need weight_column (e.g. a survey expansion factor).",
        "input_schema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "sheet": {"type": "string"},
                "filters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "column": {"type": "string"},
                            "op": {"type": "string", "enum": ["==", "!=", ">", ">=", "<", "<=", "in", "contains", "isnull", "notnull"]},
                            "value": {"type": "string", "description": "Value as text; for 'in' a JSON list like [\"a\", \"b\"]."},
                        },
                        "required": ["column", "op", "value"],
                    },
                },
                "group_by": {"type": "array", "items": {"type": "string"}},
                "value_columns": {"type": "array", "items": {"type": "string"}},
                "agg": {"type": "string", "enum": ["none", "count", "sum", "mean", "median", "min", "max",
                                                   "weighted_mean", "weighted_sum"]},
                "weight_column": {"type": "string", "description": "Empty string if not used."},
            },
            "required": ["source", "sheet", "filters", "group_by", "value_columns", "agg", "weight_column"],
        },
    },
    {
        "name": "pdf_search",
        "description": "Searches the text of a PDF or text source for words (case-insensitive). Returns page "
                       "numbers with short snippets. Useful for long reports (e.g. CAPMAS yearbooks).",
        "input_schema": {
            "type": "object",
            "properties": {"source": {"type": "string"}, "query": {"type": "string"}},
            "required": ["source", "query"],
        },
    },
    {
        "name": "pdf_pages",
        "description": "Returns the extracted text of PDF/text pages, e.g. '12' or '12-14' (max 5 pages). "
                       "Table layout may be lost in extracted text: read numbers carefully.",
        "input_schema": {
            "type": "object",
            "properties": {"source": {"type": "string"}, "pages": {"type": "string"}},
            "required": ["source", "pages"],
        },
    },
    {
        "name": "zone_aggregate",
        "description": "Turns governorate-level data into the 5 model zones in one step. It filters the table, maps "
                       "each governorate name (any usual spelling) to its zone, and sums (people, houses) or takes the "
                       "weighted mean (rates, shares; weight e.g. a population column) per zone. Use it whenever "
                       "the source has one row per governorate. The result lists the value for each zone and any "
                       "rows whose governorate could not be mapped.",
        "input_schema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "sheet": {"type": "string"},
                "filters": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"column": {"type": "string"}, "op": {"type": "string"}, "value": {"type": "string"}},
                    "required": ["column", "op", "value"]}},
                "governorate_column": {"type": "string"},
                "value_column": {"type": "string"},
                "agg": {"type": "string", "enum": ["sum", "mean", "weighted_mean"]},
                "weight_column": {"type": "string", "description": "Only for weighted_mean; empty string otherwise."},
            },
            "required": ["source", "sheet", "filters", "governorate_column", "value_column", "agg", "weight_column"],
        },
    },
    {
        "name": "propose_values",
        "description": "Records values for target cells. Call it as soon as you have values (you can call it "
                       "several times; a later proposal for the same cell replaces the earlier one). The value must "
                       "already be in the unit of the target cell. Only propose values you derived from the sources.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "proposals": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "table": {"type": "string", "enum": ["zone_parameters", "scalar_parameters",
                                                                 "lookup_tables", "factor_t0"]},
                            "row": {"type": "string", "description": "Exactly as in the target list."},
                            "column": {"type": "string", "description": "Exactly as in the target list."},
                            "value": {"type": "number"},
                            "source": {"type": "string", "description": "File name."},
                            "location": {"type": "string", "description": "Sheet/page/rows/filters used."},
                            "method": {"type": "string", "description": "How the value was derived, incl. unit conversion."},
                            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                            "note": {"type": "string", "description": "Caveats (year, proxy used...). Empty if none."},
                        },
                        "required": ["table", "row", "column", "value", "source", "location", "method",
                                     "confidence", "note"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["proposals"],
            "additionalProperties": False,
        },
    },
]


class ToolError(Exception):
    pass


def _cut(text: str) -> str:
    if len(text) > MAX_RESULT_CHARS:
        return text[:MAX_RESULT_CHARS] + f"\n... [cut: {len(text):,} characters in total, narrow the request]"
    return text


class Workspace:
    """Runs the tools on the loaded sources and keeps the proposals."""

    def __init__(self, sources: list[Source], targets: list[dict]):
        self.sources = {s.name: s for s in sources}
        self.targets = {(t["table"], t["row"], t["column"]): t for t in targets}
        self.proposals: dict[tuple, dict] = {}

    # -- helpers
    def _frame(self, source: str, sheet: str) -> pd.DataFrame:
        s = self.sources.get(source)
        if s is None:
            raise ToolError(f"Unknown source {source!r}. Sources: {list(self.sources)}")
        if s.kind != "table":
            raise ToolError(f"{source!r} is not a table; use pdf_search / pdf_pages.")
        if sheet not in s.frames:
            if len(s.frames) == 1:
                return next(iter(s.frames.values()))
            raise ToolError(f"Unknown sheet {sheet!r}. Sheets: {list(s.frames)}")
        return s.frames[sheet]

    @staticmethod
    def _check_cols(df: pd.DataFrame, cols: list[str]) -> None:
        bad = [c for c in cols if c not in df.columns]
        if bad:
            raise ToolError(f"Unknown columns {bad}. Use the exact names listed.")

    @staticmethod
    def _coerce(series: pd.Series, value: str):
        if pd.api.types.is_numeric_dtype(series):
            try:
                return float(value)
            except ValueError:
                return value
        return value

    def _filtered(self, df: pd.DataFrame, filters) -> pd.DataFrame:
        self._check_cols(df, [f["column"] for f in filters])
        mask = pd.Series(True, index=df.index)
        for f in filters:
            col, op, val = df[f["column"]], f["op"], f.get("value", "")
            if op == "isnull":
                m = col.isna()
            elif op == "notnull":
                m = col.notna()
            elif op == "in":
                try:
                    vals = json.loads(val)
                except ValueError:
                    vals = [v.strip() for v in val.split(",")]
                vals = [self._coerce(col, str(v)) for v in vals]
                m = col.isin(vals) | col.astype(str).isin([str(v) for v in vals])
            elif op == "contains":
                m = col.astype(str).str.contains(val, case=False, regex=False, na=False)
            else:
                v = self._coerce(col, val)
                if isinstance(v, str) and op in ("==", "!="):
                    m = col.astype(str).str.strip().str.lower() == v.strip().lower()
                    m = m if op == "==" else ~m
                else:
                    ops = {"==": col.__eq__, "!=": col.__ne__, ">": col.__gt__, ">=": col.__ge__,
                           "<": col.__lt__, "<=": col.__le__}
                    m = ops[op](v)
            mask &= m.fillna(False).astype(bool)
        return df[mask]

    # -- tools
    def table_preview(self, source, sheet, offset=0, limit=20, columns=()):
        df = self._frame(source, sheet)
        cols = list(columns) or list(df.columns)
        self._check_cols(df, cols)
        limit = max(1, min(int(limit), 60))
        return _cut(df[cols].iloc[int(offset):int(offset) + limit].to_csv())

    def column_values(self, source, sheet, column):
        df = self._frame(source, sheet)
        self._check_cols(df, [column])
        vc = df[column].value_counts(dropna=False).head(200)
        return _cut(f"{df[column].nunique(dropna=True)} distinct values\n" + vc.to_csv())

    def table_query(self, source, sheet, filters=(), group_by=(), value_columns=(), agg="none", weight_column=""):
        df = self._frame(source, sheet)
        self._check_cols(df, [f["column"] for f in filters] + list(group_by) + list(value_columns)
                         + ([weight_column] if weight_column else []))
        d = self._filtered(df, filters)
        head = f"{len(d):,} rows match.\n"
        if agg == "none":
            cols = list(group_by) + list(value_columns) or list(d.columns)
            return _cut(head + d[cols].head(200).to_csv())
        if agg == "count":
            res = d.groupby(list(group_by), dropna=False).size() if group_by else pd.Series({"count": len(d)})
            return _cut(head + res.to_csv())
        if not value_columns:
            raise ToolError("value_columns is empty.")
        vals = d[list(value_columns)].apply(pd.to_numeric, errors="coerce")
        if agg in ("weighted_mean", "weighted_sum"):
            if not weight_column:
                raise ToolError("weight_column is needed for weighted aggregations.")
            w = pd.to_numeric(d[weight_column], errors="coerce").fillna(0)
            tmp = vals.mul(w, axis=0)
            tmp["__w"] = w.where(vals.notna().any(axis=1), 0)
            keys = [d[g] for g in group_by]
            s = tmp.groupby(keys, dropna=False).sum() if group_by else tmp.sum().to_frame().T
            if agg == "weighted_mean":
                for c in value_columns:
                    s[c] = s[c] / s["__w"]
            s = s.rename(columns={"__w": "sum_of_weights"})
            return _cut(head + s.to_csv())
        keys = [d[g] for g in group_by]
        res = vals.groupby(keys, dropna=False).agg(agg) if group_by else vals.agg(agg).to_frame().T
        return _cut(head + res.to_csv())

    def _text_source(self, source) -> Source:
        s = self.sources.get(source)
        if s is None:
            raise ToolError(f"Unknown source {source!r}. Sources: {list(self.sources)}")
        if s.kind == "table":
            raise ToolError(f"{source!r} is a table; use table_preview / table_query.")
        return s

    def pdf_search(self, source, query):
        s = self._text_source(source)
        words = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 1]
        if not words:
            raise ToolError("Empty query.")
        hits = []
        for i, txt in enumerate(s.pages, 1):
            low = txt.lower()
            score = sum(w in low for w in words)
            if score:
                pos = min((low.find(w) for w in words if w in low))
                hits.append((score, i, txt[max(0, pos - 150):pos + 250].replace("\n", " ")))
        hits.sort(key=lambda h: (-h[0], h[1]))
        if not hits:
            return "No page contains these words."
        return _cut("\n".join(f"page {i} ({sc}/{len(words)} words): …{snip}…" for sc, i, snip in hits[:25]))

    def pdf_pages(self, source, pages):
        s = self._text_source(source)
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", str(pages))
        if not m:
            raise ToolError("pages must look like '12' or '12-14'.")
        a = int(m.group(1))
        b = min(int(m.group(2) or a), a + 4, len(s.pages))
        if a < 1 or a > len(s.pages):
            raise ToolError(f"The source has {len(s.pages)} pages.")
        return _cut("\n\n".join(f"--- page {i} ---\n{s.pages[i - 1]}" for i in range(a, b + 1)))

    def zone_aggregate(self, source, sheet, filters=(), governorate_column="", value_column="", agg="sum",
                       weight_column=""):
        df = self._frame(source, sheet)
        self._check_cols(df, [governorate_column, value_column] + ([weight_column] if weight_column else []))
        d = self._filtered(df, filters)
        zone = d[governorate_column].map(gov_to_zone)
        unmapped = sorted(set(d.loc[zone.isna(), governorate_column].astype(str)))
        v = pd.to_numeric(d[value_column], errors="coerce")
        out = pd.DataFrame({"zone": zone, "gov": d[governorate_column].astype(str), "v": v})
        if agg == "weighted_mean":
            if not weight_column:
                raise ToolError("weight_column is needed for weighted_mean.")
            out["w"] = pd.to_numeric(d[weight_column], errors="coerce")
        out = out.dropna(subset=["zone", "v"])
        lines = [f"{len(d):,} rows after filters; {len(out):,} mapped to zones."]
        for z in ZONES:
            g = out[out.zone == z]
            if g.empty:
                lines.append(f"{z}: no rows (for a sum this usually means 0, e.g. a zone with no rural area; "
                             "check that the source covers the zone)")
                continue
            if agg == "sum":
                val = g.v.sum()
            elif agg == "mean":
                val = g.v.mean()
            else:
                val = (g.v * g.w).sum() / g.w.sum()
            lines.append(f"{z}: {val:.6g}  (from {g.gov.nunique()} governorates: {', '.join(sorted(g.gov.unique()))})")
        if unmapped:
            lines.append(f"Not mapped (national totals or unknown names, ignored): {unmapped[:30]}")
        dup = out.groupby("gov").size()
        if (dup > 1).any():
            lines.append("Warning: some governorates appear in several rows; add filters (year, area, indicator) "
                         f"if that is not intended: {dict(dup[dup > 1].head(10))}")
        return _cut("\n".join(lines))

    def propose_values(self, proposals):
        ok, errors = 0, []
        for p in proposals:
            key = (p["table"], str(p["row"]), p["column"])
            if key not in self.targets:
                errors.append(f"{key} is not a target cell (check table/row/column spelling).")
                continue
            try:
                v = float(p["value"])
            except (TypeError, ValueError):
                errors.append(f"{key}: value is not a number.")
                continue
            if not math.isfinite(v):
                errors.append(f"{key}: value is not finite.")
                continue
            self.proposals[key] = {**p, "row": str(p["row"]), "value": v}
            ok += 1
        left = len(self.targets) - len(self.proposals)
        msg = f"Recorded {ok} values. {len(self.proposals)} of {len(self.targets)} target cells have a value, {left} left."
        if errors:
            msg += "\nErrors:\n" + "\n".join(errors)
        return msg

    def call(self, name: str, args: dict) -> str:
        fn = {"table_preview": self.table_preview, "column_values": self.column_values,
              "table_query": self.table_query,
              "zone_aggregate": self.zone_aggregate, "pdf_search": self.pdf_search,
              "pdf_pages": self.pdf_pages, "propose_values": self.propose_values}.get(name)
        if fn is None:
            raise ToolError(f"Unknown tool {name!r}.")
        try:
            return fn(**args)
        except ToolError:
            raise
        except TypeError as e:
            raise ToolError(f"Bad arguments: {e}") from e
        except Exception as e:  # noqa: BLE001 - pandas errors go back to the model
            raise ToolError(f"{type(e).__name__}: {e}") from e


# ---------------------------------------------------------------- prompt
SYSTEM = """You are a data agent inside a System Dynamics simulator of migration in Egypt (5 zones, start year 2023).
Your job: fill the model's input cells from the source files the user gave (for example FAOSTAT, World Bank \
DataBank, CAPMAS, ELMPS 2023 microdata), and record every value with the propose_values tool.

How to work:
- Look at the sources first (the overview below, then table_preview / column_values / table_query / pdf_search / pdf_pages).
- Derive each value only from the sources. If no source supports a cell, leave it empty and say so at the end; \
do not invent values and do not fill cells from general knowledge.
- Convert to the target unit. Rates are per person per year (a crude birth rate of 21.9 per 1000 is 0.0219). \
Percent fields marked "percent 0-100" stay in percent; "fraction 0-1" fields are fractions.
- Zones are groups of governorates:
{zones}
  A zone value from governorate data is the population-weighted mean (rates, shares) or the sum (people, houses).
  Use the zone_aggregate tool for this: it knows the governorate spellings and the zones.
- Survey microdata (ELMPS) must be weighted with the expansion factor (e.g. expan_indiv for persons, expan_hh \
for households) when it exists.
- Prefer data for 2023; otherwise use the closest year and say which year in the note.
- National-only data (e.g. one national birth rate) may be used for every zone, with confidence "medium" and a note.
- Confidence: "high" = read directly or computed exactly for the right zone, year and definition; "medium" = small \
adjustment, proxy year or national value; "low" = rough proxy.
- Each dest_from_* column must sum to 1 over the 5 zones, with 0 for the zone itself.
- Record values with propose_values as you go, in batches. When you are done, answer with a short summary in \
English: what you filled, from which source, and which cells you could not fill and why."""


def _targets_text(targets: list[dict]) -> str:
    rows = ["table | row | column | unit | meaning | current value | usual source"]
    for t in targets:
        cur = "" if t["current"] is None else f"{t['current']:g}"
        rows.append(f"{t['table']} | {t['row']} | {t['column']} | {t['unit']} | {t['meaning']} | {cur} | {t['usual_source']}")
    return "\n".join(rows)


def _first_text(sources: list[Source], targets: list[dict], instructions: str, inline_pdfs: bool) -> str:
    text = (f"## Sources\n{describe_sources(sources, inline_pdfs)}\n\n"
            f"## Target cells ({len(targets)})\nCells with a current value are to be re-estimated from the sources; "
            f"keep the current value (do not propose) if the sources do not support a better one.\n"
            f"{_targets_text(targets)}")
    if instructions.strip():
        text += f"\n\n## Extra instructions from the user\n{instructions.strip()}"
    return text


def build_first_message(sources: list[Source], targets: list[dict], instructions: str = "") -> list[dict]:
    content: list[dict] = []
    for s in sources:
        if _pdf_inline(s):
            import base64
            content.append({"type": "document", "title": s.name,
                            "source": {"type": "base64", "media_type": "application/pdf",
                                       "data": base64.standard_b64encode(s.pdf_bytes).decode()}})
    content.append({"type": "text", "text": _first_text(sources, targets, instructions, True)})
    return [{"role": "user", "content": content}]


# ---------------------------------------------------------------- loop
@dataclass
class AgentResult:
    proposals: pd.DataFrame
    summary: str
    log: list[str]
    usage: dict
    stopped: str          # "done", "max_turns", "refusal", "max_tokens" or "error"


def proposals_frame(ws: Workspace) -> pd.DataFrame:
    cols = ["accept", "table", "row", "column", "current", "value", "unit", "confidence", "source",
            "location", "method", "note"]
    rows = []
    for key, p in ws.proposals.items():
        t = ws.targets[key]
        rows.append({"accept": p["confidence"] != "low", "table": key[0], "row": key[1], "column": key[2],
                     "current": t["current"], "value": p["value"], "unit": t["unit"],
                     "confidence": p["confidence"], "source": p["source"], "location": p["location"],
                     "method": p["method"], "note": p["note"]})
    df = pd.DataFrame(rows, columns=cols)
    df["current"] = pd.to_numeric(df["current"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["accept"] = df["accept"].astype(bool)
    return df


def _system_text() -> str:
    zones = "\n".join(f"  - {z}: {g}" for z, g in ZONE_GOVERNORATES.items())
    return SYSTEM.format(zones=zones)


def run_agent(sources: list[Source], targets: list[dict], *, model: str = DEFAULT_MODEL, effort: str = "high",
              max_turns: int = 30, instructions: str = "", client=None,
              on_event: Callable[[str], None] | None = None) -> AgentResult:
    """Runs the tool loop until Claude stops or max_turns is reached."""
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    log: list[str] = []

    def emit(msg: str) -> None:
        log.append(msg)
        if on_event:
            on_event(msg)

    ws = Workspace(sources, targets)
    messages = build_first_message(sources, targets, instructions)
    usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"} if model in _FALLBACK_MODELS else {}
    summary, stopped = "", "max_turns"

    for turn in range(1, max_turns + 1):
        emit(f"Turn {turn}: asking {model}…")
        resp = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=_system_text(),
            tools=TOOLS,
            messages=messages,
            output_config={"effort": effort},
            cache_control={"type": "ephemeral"},
            **extra,
        )
        u = resp.usage
        usage["input"] += u.input_tokens or 0
        usage["output"] += u.output_tokens or 0
        usage["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
        usage["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0

        if resp.stop_reason == "refusal":
            emit("The model declined the request.")
            stopped = "refusal"
            break
        messages.append({"role": "assistant", "content": resp.content})
        texts = [b.text for b in resp.content if b.type == "text" and b.text.strip()]
        for t in texts:
            emit("Claude: " + t[:400])
        calls = [b for b in resp.content if b.type == "tool_use"]
        if resp.stop_reason == "max_tokens" and not calls:
            emit("Reply cut by max_tokens.")
            stopped = "max_tokens"
            summary = "\n".join(texts)
            break
        if not calls:
            summary = "\n".join(texts)
            stopped = "done"
            break
        results = []
        for b in calls:
            args = b.input if isinstance(b.input, dict) else {}
            short = ", ".join(f"{k}={str(v)[:60]}" for k, v in args.items() if k != "proposals")
            if b.name == "propose_values":
                short = f"{len(args.get('proposals', []))} values"
            try:
                out = ws.call(b.name, args)
                emit(f"  • {b.name}({short})")
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
            except ToolError as e:
                emit(f"  • {b.name}({short}) → error: {e}")
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": f"Error: {e}",
                                "is_error": True})
        messages.append({"role": "user", "content": results})
    else:
        emit(f"Stopped after {max_turns} turns.")

    emit(f"Done: {len(ws.proposals)} of {len(ws.targets)} cells have a proposed value.")
    return AgentResult(proposals_frame(ws), summary, log, usage, stopped)


# ---------------------------------------------------------------- apply
def _parse_lookup_row(row: str) -> tuple[str, float]:
    name, x = row.split("@x=")
    return name, float(x)


def apply_proposals(tables: dict[str, pd.DataFrame], proposals: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Writes the accepted proposals into a copy of the tables."""
    new = {k: v.copy() for k, v in tables.items()}
    for _, p in proposals[proposals["accept"].astype(bool)].iterrows():
        t, row, col, val = p["table"], str(p["row"]), p["column"], float(p["value"])
        df = new[t]
        if t == "lookup_tables":
            name, x = _parse_lookup_row(row)
            mask = (df["table_name"] == name) & (df["x"].astype(float).round(9) == round(x, 9))
        else:
            mask = df[ROW_KEY[t]].astype(str) == row
        if col in df.columns and not pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].astype(float)
        df.loc[mask, col] = val
    return new


def usage_cost(usage: dict, model: str) -> float:
    """Approximate cost in USD (list prices per million tokens, December 2026)."""
    price = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
    pin, pout = price.get(model, (4.0, 20.0))
    return (usage["input"] * pin + usage["cache_write"] * pin * 1.25 + usage["cache_read"] * pin * 0.1
            + usage["output"] * pout) / 1e6


# ---------------------------------------------------------------- free local alternative: Ollama
OLLAMA_URL = "http://localhost:11434"
OLLAMA_HEADERS: dict[str, str] = {}     # extra HTTP headers for a remote Ollama (tunnel), see configure_ollama


def configure_ollama(secrets=None) -> str:
    """Ollama address and extra headers from Streamlit secrets or the environment.

    OLLAMA_URL      e.g. "https://abc.trycloudflare.com" (a tunnel to the Ollama of your PC). Default localhost.
                    "https://user:password@host" sends HTTP basic auth (ngrok --basic-auth).
    OLLAMA_HEADERS  optional table of headers, e.g. Cloudflare Access service-token headers
                    (secrets: [OLLAMA_HEADERS] ...; environment: a JSON object).
    """
    import os
    url, headers = "", {}
    if secrets is not None:
        try:
            url = str(secrets.get("OLLAMA_URL", "") or "")
            headers = dict(secrets.get("OLLAMA_HEADERS", {}) or {})
        except Exception:  # noqa: BLE001  (no secrets.toml on a local PC)
            url, headers = "", {}
    url = url.strip() or os.environ.get("OLLAMA_URL", "").strip() or OLLAMA_URL
    if not headers and os.environ.get("OLLAMA_HEADERS"):
        try:
            headers = dict(json.loads(os.environ["OLLAMA_HEADERS"]))
        except ValueError:
            headers = {}
    OLLAMA_HEADERS.clear()
    OLLAMA_HEADERS.update({str(k): str(v) for k, v in headers.items()})
    return url


def _ollama_request(url: str, path: str, data: bytes | None = None):
    """urllib Request for Ollama: strips user:password from the URL into a basic-auth header and adds the
    configured headers (and the header that skips ngrok's browser warning page)."""
    import base64
    import urllib.request
    from urllib.parse import urlsplit, urlunsplit
    u = urlsplit(url.strip())
    headers = {"Content-Type": "application/json", "ngrok-skip-browser-warning": "1", **OLLAMA_HEADERS}
    if u.username:
        cred = f"{u.username}:{u.password or ''}".encode()
        headers["Authorization"] = "Basic " + base64.b64encode(cred).decode()
        host = u.hostname + (f":{u.port}" if u.port else "")
        u = u._replace(netloc=host)
    clean = urlunsplit(u).rstrip("/")
    return urllib.request.Request(clean + path, data=data, headers=headers)


def public_url(url: str) -> str:
    """The address without user:password, for showing on screen."""
    from urllib.parse import urlsplit, urlunsplit
    u = urlsplit(url.strip())
    if u.username:
        u = u._replace(netloc=u.hostname + (f":{u.port}" if u.port else ""))
    return urlunsplit(u)


def is_local_url(url: str) -> bool:
    from urllib.parse import urlsplit
    return (urlsplit(url).hostname or "localhost") in ("localhost", "127.0.0.1", "::1")
OLLAMA_MODELS = ["qwen3.5:9b", "qwen3.5:35b-a3b", "llama3.1:8b"]


def _ollama_tools() -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in TOOLS]


def _ollama_chat(url: str, payload: dict, timeout: float = 1800) -> dict:
    """POST /api/chat. Thinking is switched off (Qwen 3.5 otherwise writes long hidden reasoning, very slow on a
    laptop) and the model stays loaded for 30 minutes between calls."""
    import urllib.error
    import urllib.request
    body = {"keep_alive": "30m", "think": False, **payload}

    def post(b):
        req = _ollama_request(url, "/api/chat", json.dumps(b).encode())
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    try:
        return post(body)
    except urllib.error.HTTPError as e:
        if e.code == 400 and "think" in e.read().decode(errors="replace").lower():
            body.pop("think", None)       # model without a thinking switch
            return post(body)
        raise


def ollama_ping(url: str = OLLAMA_URL, model: str = "qwen3.5:9b") -> tuple[float, str]:
    """Small test: is Ollama running, is the model downloaded, how fast does it answer?"""
    import time
    t = time.time()
    r = _ollama_chat(url, {"model": model, "stream": False, "options": {"num_predict": 20},
                           "messages": [{"role": "user", "content": "Reply with exactly: OK, ready."}]}, timeout=600)
    return time.time() - t, (r.get("message", {}).get("content") or "").strip()


def ollama_error_text(e: Exception, url: str, model: str) -> str:
    """Plain explanation of an Ollama failure."""
    import socket
    import urllib.error
    remote = not is_local_url(url)
    url = public_url(url)
    if isinstance(e, urllib.error.HTTPError):
        if remote and e.code in (401, 403):
            return (f"The tunnel at {url} refused access (error {e.code}): check the user/password in OLLAMA_URL "
                    "or the OLLAMA_HEADERS in the app's Secrets.")
        if remote and (e.code in (502, 503, 504, 520, 521, 522, 523, 530) or
                       (e.code == 404 and "ngrok" in (e.headers.get("ngrok-error-code", "") + str(e.headers)).lower())):
            return (f"The tunnel at {url} answers but your PC does not (error {e.code}). Check that the PC is on, "
                    "the Ollama app is running, the tunnel window (cloudflared / ngrok) is still open, and that the "
                    "address in Secrets is the current one (a quick tunnel gets a new address each time it starts).")
        if e.code == 404:
            return f"The model {model} is not downloaded. In a terminal run: ollama pull {model}"
        return f"Ollama answered with error {e.code}."
    reason = getattr(e, "reason", e)
    if isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(e):
        return ("Ollama is running but the model took too long to answer. Close heavy programs, try a smaller "
                "model, or check in a terminal: ollama run " + model + " \"hola\"")
    cloud_hint = ("If this app runs online (e.g. Streamlit Community Cloud) there is no Ollama there: choose the "
                  "engine 'Claude API' and add ANTHROPIC_API_KEY in the app's Settings → Secrets, or turn the AI "
                  "switch off (the keyword scan works without AI).")
    if remote:
        return (f"Could not reach the Ollama tunnel at {url}: {reason}. Check that the PC is on, Ollama and the "
                "tunnel (cloudflared / ngrok) are running, and that OLLAMA_URL in Secrets is the current address.")
    if getattr(reason, "errno", None) == 99 or "cannot assign requested address" in str(e).lower():
        return f"Could not reach Ollama at {url}. {cloud_hint}"
    if isinstance(reason, ConnectionRefusedError) or "refused" in str(e).lower():
        return (f"Ollama is not running at {url}. On your PC: start the Ollama app (or run 'ollama serve' in a "
                f"terminal). {cloud_hint}")
    return f"Could not reach Ollama at {url}: {e}. {cloud_hint}"


def ollama_available(url: str = OLLAMA_URL, timeout: float | None = None) -> bool:
    """True if Ollama answers at url (GET /api/version; quick, no model call). Works through a tunnel too."""
    import urllib.request
    if timeout is None:
        timeout = 0.7 if is_local_url(url) else 5
    try:
        with urllib.request.urlopen(_ollama_request(url, "/api/version"), timeout=timeout) as r:
            return "version" in r.read().decode(errors="replace")
    except Exception:  # noqa: BLE001
        return False


def claude_key(secrets=None) -> str:
    """Anthropic API key from Streamlit secrets (Streamlit Community Cloud: Settings → Secrets) or the
    environment. When found in secrets it is also put in the environment, so anthropic.Anthropic() sees it."""
    import os
    key = ""
    if secrets is not None:
        try:
            key = str(secrets.get("ANTHROPIC_API_KEY", "") or "")
        except Exception:  # noqa: BLE001  (no secrets.toml on a local PC)
            key = ""
    key = key.strip() or os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        os.environ["ANTHROPIC_API_KEY"] = key
    return key


def claude_credentials_available(pasted_key: str = "") -> bool:
    """A key (pasted, secrets/env) or an `ant auth login` profile on this computer."""
    import os
    from pathlib import Path
    if pasted_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").exists()


NO_CLAUDE_KEY_TEXT = (
    "No Claude API key found. Online (Streamlit Community Cloud): open the app's ⋮ menu or share.streamlit.io → "
    "your app → Settings → Secrets, paste the line  ANTHROPIC_API_KEY = \"sk-ant-...\"  and save. On your PC: set "
    "the environment variable ANTHROPIC_API_KEY or run `ant auth login`. You can also paste a key in the box above "
    "(kept only for this session). Without a key, turn the AI switch off: the keyword scan still works.")


def claude_error_text(e: Exception) -> str:
    """Plain explanation of a Claude API failure."""
    try:
        import anthropic
    except ImportError:
        return "The 'anthropic' package is missing: add it to requirements.txt (it is already listed) and redeploy."
    if isinstance(e, anthropic.AuthenticationError):
        return ("Claude rejected the API key (wrong, revoked, or copied with spaces or without the quotes). Create a "
                "new key in console.anthropic.com → API keys and replace it in the app's Settings → Secrets "
                "(online) or in ANTHROPIC_API_KEY (PC). The line must be:  ANTHROPIC_API_KEY = \"sk-ant-...\"")
    if isinstance(e, anthropic.PermissionDeniedError):
        return "This API key has no permission for that model or workspace. Check the key in console.anthropic.com."
    if isinstance(e, anthropic.RateLimitError):
        return "Rate limit reached after retries. Wait a minute and try again."
    if isinstance(e, anthropic.APIStatusError):
        msg = str(getattr(e, "message", e))
        if "credit" in msg.lower() or "billing" in msg.lower():
            return ("Your Anthropic account has no credit. Add credit in console.anthropic.com → Settings → "
                    "Billing, then try again.")
        return f"Claude API error {e.status_code}: {msg}"
    if isinstance(e, anthropic.APIConnectionError):
        return "Could not reach the Claude API. Check the internet connection."
    if isinstance(e, TypeError) and "auth" in str(e).lower():
        return NO_CLAUDE_KEY_TEXT
    return f"{type(e).__name__}: {e}"


def _field_of(t: dict) -> str:
    return f"{t['table']}:{t['column'] if t['table'] in ('zone_parameters', 'factor_t0') else t['row'].split('@')[0]}"


LOCAL_RESULT_CHARS = 6000
NUDGE = ("You have not recorded any value yet. If the sources contain the data for these cells, compute it now "
         "(zone_aggregate is the quickest way for governorate data) and call propose_values. If the sources do not "
         "contain it, answer with one sentence: 'Not available: <reason>'.")


def run_agent_ollama(sources: list[Source], targets: list[dict], *, model: str = OLLAMA_MODELS[0],
                     url: str = OLLAMA_URL, max_turns: int = 12, instructions: str = "",
                     on_event: Callable[[str], None] | None = None, chat=_ollama_chat) -> AgentResult:
    """Same idea as run_agent, with a local model served by Ollama (free, the data stay on the PC).

    Small local models lose track in long conversations, so the work is split: one short conversation
    per field (e.g. zone_parameters:rural_initial, 5 cells), max_turns steps each, old tool results are
    shortened, and the model is reminded once if it stops without proposing anything.
    PDFs are read only through pdf_search / pdf_pages (local models cannot read PDF files directly)."""
    global MAX_RESULT_CHARS
    log: list[str] = []

    def emit(msg: str) -> None:
        log.append(msg)
        if on_event:
            on_event(msg)

    ws = Workspace(sources, targets)
    usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    groups: dict[str, list[dict]] = {}
    for t in targets:
        groups.setdefault(_field_of(t), []).append(t)
    notes, stopped = [], "done"
    saved_cap, MAX_RESULT_CHARS = MAX_RESULT_CHARS, LOCAL_RESULT_CHARS
    try:
        for gi, (fld, cells) in enumerate(groups.items(), 1):
            emit(f"Field {gi}/{len(groups)}: {fld} ({len(cells)} cells)")
            messages = [{"role": "system", "content": _system_text()},
                        {"role": "user", "content": _first_text(sources, cells, instructions, False)}]
            before = len(ws.proposals)
            nudged, answer = False, ""
            for turn in range(1, max_turns + 1):
                # keep the context short: shorten tool results older than the last 3
                tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
                for i in tool_idx[:-3]:
                    if len(messages[i]["content"]) > 400:
                        messages[i] = {**messages[i], "content": messages[i]["content"][:400] + " …[shortened]"}
                emit(f"  step {turn}: asking {model} (local)…")
                resp = chat(url, {"model": model, "messages": messages, "tools": _ollama_tools(), "stream": False,
                                  "options": {"num_ctx": 32768, "temperature": 0.2}})
                usage["input"] += resp.get("prompt_eval_count", 0) or 0
                usage["output"] += resp.get("eval_count", 0) or 0
                msg = resp.get("message", {})
                messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
                answer = (msg.get("content") or "").strip()
                if answer:
                    emit(f"  {model}: " + answer[:300])
                calls = msg.get("tool_calls") or []
                if not calls:
                    if len(ws.proposals) == before and not nudged:
                        nudged = True
                        messages.append({"role": "user", "content": NUDGE})
                        emit("  (reminder sent: no value recorded yet)")
                        continue
                    break
                for c in calls:
                    fn = c.get("function", {})
                    name, args = fn.get("name", ""), fn.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    try:
                        out = ws.call(name, args)
                        emit(f"    • {name}")
                    except ToolError as e:
                        out = f"Error: {e}"
                        emit(f"    • {name} → error: {e}")
                    messages.append({"role": "tool", "tool_name": name, "content": out})
            got = len(ws.proposals) - before
            emit(f"  → {got} values recorded for {fld}")
            if got == 0:
                notes.append(f"- {fld}: no value. {answer[:300]}")
    finally:
        MAX_RESULT_CHARS = saved_cap
    filled = len(ws.proposals)
    emit(f"Done: {filled} of {len(ws.targets)} cells have a proposed value.")
    summary = f"Filled {filled} of {len(ws.targets)} cells ({len(groups)} fields)."
    if notes:
        summary += "\n\nNot filled:\n" + "\n".join(notes)
    return AgentResult(proposals_frame(ws), summary, log, usage, stopped)
