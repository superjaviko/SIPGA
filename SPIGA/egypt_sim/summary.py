"""Plain-language summary of a scanned file: what it is, what it talks about, where and when, and whether
it holds data the simulation can use (which inputs it could feed and which not), with a recommendation.

Two levels:
  * `facts()` + `rule_summary()`: fixed rules on the scanner's profiling (column names, variable labels,
    indicator labels, geography, years). No AI, runs in milliseconds.
  * `ai_summary()`: optional, an LLM (Ollama or Claude) rewrites the summary from the same facts. Only names,
    labels and a few statistics are sent, never the data rows.
"""
from __future__ import annotations

import json
import re

import pandas as pd

from .agent import FIELD_INFO, Source

# ---------------------------------------------------------------- topics
# (key, plain name, regex on "name label" in lower case, model inputs it relates to)
TOPICS: list[tuple[str, str, str, list[str]]] = [
    ("population", "population, sex and age",
     r"popul|household size|hh_?size|number of (persons|people|members|individuals)|\bsex\b|gender|\bage\b|agegrp",
     ["rural_initial", "urban_initial", "pop0", "ShareFemale", "HouseholdSize"]),
    ("births", "births and fertility",
     r"(?<!year of )(?<!month of )(?<!date of )(?<!place of )birth(?!.*(year|month|place|date))|fertil|pregnan|"
     r"children ever born|\bcbr\b|natalid|nascit|natalit",
     ["birth_rate_rural", "birth_rate_urban"]),
    ("deaths", "deaths and mortality", r"death|mortal|died|decease|\bcdr\b|defunc|mortalid",
     ["death_rate_rural", "death_rate_urban"]),
    ("abroad", "people abroad, emigration and returns",
     r"abroad|emigr|travell?er|outside egypt|foreign countr|return(ed|ee|ing)? (from|to egypt|migr)|remittan|"
     r"overseas|gulf|migrant stock|international migr",
     ["abroad_initial", "abroad_rate_rural", "abroad_rate_urban", "return_rate", "return_rural_share"]),
    ("internal_migration", "moves inside Egypt (internal migration)",
     r"internal migr|migra(?!.*abroad)|moved|move[sd]? to|previous (residence|governorate)|place of birth|born in|"
     r"\borigin\b|destination|relocat|residence (before|5 years)|lived before",
     ["inter_out_rate_rural", "inter_out_rate_urban", "in_urban_share", "dest_from_*", "MigrationNormalRU",
      "MigrationNormalUR", "natives_out0", "theta"]),
    ("work", "work, jobs and unemployment",
     r"unemp|employ|labou?r|\bjobs?\b|\bwork|occupation|economic activ|disoccup|desemple|lavoro",
     ["unemp0", "ShareUnemployed"]),
    ("income", "wages, income and wealth",
     r"wage|salar|income|earning|wealth|expenditure|consumption|poverty|salari|reddit",
     ["wage0"]),
    ("education", "education", r"educ|school|literac|certif|degree|universit|diploma|istruz|escolar",
     ["ShareLowEdu", "ShareMidEdu", "ShareHighEdu"]),
    ("housing", "housing and dwellings",
     r"dwelling|\bhous(e|es|ing)\b|\brooms?\b|apartment|tenure|vivienda|abitaz|construction of (houses|dwellings)|"
     r"housing units|rent(ed)? (of|for)? ?(the )?(dwelling|house|apartment)",
     ["houses_initial", "HouseholdSize", "ConstructionNormal", "DemolitionNormal"]),
    ("services", "water, sanitation, electricity and internet",
     r"drinking water|tap water|piped|water (source|supply|network|connection)|sewer|sanit|toilet|electric|"
     r"internet|garbage", ["services0"]),
    ("safety", "safety and crime", r"\bsafe(ty)?\b|crime|violen|harass|feel (secure|insecure)|insecurity", ["safe0"]),
    ("family", "family, marriage and relatives", r"famil|relative|marri|spouse|\bkin\b|divorc", ["family_near0"]),
    ("agriculture", "agriculture, land and crops",
     r"crop|agri|farm|agricultural land|feddan|livestock|harvest|irrigat|yield|cereal|wheat|maize|\brice\b|"
     r"fertili[sz]er|tonnes", []),
    ("health", "health and disability", r"health|disease|illness|hospital|disab|medic|vaccin", []),
    ("time_use", "time use and daily activities", r"hours per|minutes per|time use|hours (a|per) (day|week)", []),
    ("enterprise", "businesses and enterprises", r"enterpris|business|firm|establishment|project", []),
]
_TOPIC = {k: (name, re.compile(rx), fields) for k, name, rx, fields in TOPICS}
# matches that look like a topic but are not (date of birth is not fertility)
_EXCLUDE = {"births": re.compile(r"(year|month|date|place|day|mnth|yr|country)\W?(of\W?)?(birth|brth)|"
                                 r"birth\W?(year|month|date|place|order)|brthyr|brthmth")}

_ID = re.compile(r"^(hh)?id$|hhid|indid|pers_?id|pid$|indiv_?id|^pnum$|person.?id|member.?id|hh_?id")
_WEIGHT = re.compile(r"weight|expan|\bwgt|\bwt\b|pondera|peso")
_YEARISH = re.compile(r"^(round|year|anno|año|ano|time|period|visit_y|survey_?year|wave)$")
_COUNTRY = re.compile(r"^(area|country|country name|reference area|ref_area|paese|país|pais)$", re.I)


def _short(field_: str) -> str:
    return field_.split(":")[-1]


def _meaning(field_: str) -> str:
    f = _short(field_)
    if f.startswith("dest_from_"):
        return "where people go when they leave a zone (origin-destination shares)"
    return FIELD_INFO.get(f, ("", f, ""))[1]


def _texts(src: Source, profs: list) -> list[tuple[str, str]]:
    """(name, label) of every variable of the file (also those not read) and every indicator label."""
    out: list[tuple[str, str]] = []
    labels = src.info.get("labels") or {}
    if labels:
        out += [(str(n), str(l or "")) for n, l in labels.items()]
    for sh, df in src.frames.items():
        lab = df.attrs.get("labels", {})
        if not labels:
            out += [(str(c), str(lab.get(c, ""))) for c in df.columns]
    from .scanner import _indicator_cols
    for pr in profs:
        for c in _indicator_cols(pr):
            vals = pr.df[c].dropna().astype(str)
            if 2 <= vals.nunique() <= 400:
                out += [("", v) for v in vals.unique()[:400]]
    return out


def _clean_label(n: str, l: str) -> str:
    t = l or n
    t = re.sub(r"^\s*\d+[_a-z0-9]*\.\s*", "", t)          # "14105. What's the gender..." -> question text
    t = re.sub(r"\s*-\s*\d*\s*$", "", t).strip()            # "...?- 1" (repeated per person)
    if len(l) >= 79 or len(t) > 70:                      # Stata cuts labels at 80 characters
        t = t[:70].rsplit(" ", 1)[0].rstrip(" ,;-") + " …"
    return t


def facts(src: Source, verdict: dict | None = None, profs: list | None = None) -> dict:
    """Everything the summary says, as plain data (also what is sent to the AI)."""
    from .scanner import profiles_from_source, _to_zone, _year_of
    from .data import ZONES
    verdict = verdict or {}
    f: dict = {"file": src.name, "kind": src.kind}
    if src.kind != "table":
        text = " ".join(src.pages)
        f.update({"pages": len(src.pages), "words": len(text.split()),
                  "first_line": next((ln.strip()[:120] for ln in text.splitlines() if len(ln.strip()) > 15), "")})
        low = text.lower()
        tops = []
        for k, (name, rx, flds) in _TOPIC.items():
            n = len(rx.findall(low))
            if n >= 3:
                tops.append({"key": k, "topic": name, "variables": n, "examples": [], "model_inputs": flds})
        f["topics"] = sorted(tops, key=lambda t: -t["variables"])
        years = sorted({int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-4]\d)\b", text)})
        f["years"] = [years[0], years[-1]] if years else []
        f["unit"] = "text document"
        f["geography"] = ("mentions governorates or zones of Egypt" if any(_to_zone(w) for w in
                          re.findall(r"[A-Z][a-z]{3,}", text[:200000])[:3000]) else "no Egyptian geography found")
    else:
        profs = profs if profs is not None else profiles_from_source(src)
        sheets = [{"sheet": sh, "rows": len(df), "columns": len(df.columns)} for sh, df in src.frames.items()]
        f["format"] = src.info.get("format") or ("Excel" if src.name.lower().endswith(("xlsx", "xls", "xlsm"))
                                                 else "table")
        f["sheets"] = sheets
        f["rows"] = src.info.get("rows") or sum(s["rows"] for s in sheets)
        f["columns_total"] = src.info.get("columns") or sum(s["columns"] for s in sheets)
        f["columns_read"] = sum(s["columns"] for s in sheets)
        texts = _texts(src, profs)
        # topics
        tops = []
        for k, (name, rx, flds) in _TOPIC.items():
            seen, ex = set(), []
            for n, l in texts:
                low = f"{n} {l}".lower()
                if rx.search(low) and not (k in _EXCLUDE and _EXCLUDE[k].search(low)) and \
                        not (k == "population" and any(r2.search(low) for k2, (_, r2, _) in _TOPIC.items()
                                                       if k2 != "population")):
                    c = _clean_label(n, l)
                    seen.add(c or n)              # the same question asked for person 1, 2, 3... counts once
                    if c and c not in ex and len(ex) < 3:
                        ex.append(c)
            hits = len(seen)
            if hits:
                tops.append({"key": k, "topic": name, "variables": hits, "examples": ex, "model_inputs": flds})
        f["topics"] = sorted(tops, key=lambda t: -t["variables"])
        # geography
        all_cols = [c for df in src.frames.values() for c in df.columns]
        geo = next((p.geo_col for p in profs if p.geo_col), None)
        zone_cols = next((p.zone_cols for p in profs if p.zone_cols), {})
        area = next((p.area_col for p in profs if p.area_col), None) or \
            next((list(p.area_cols) for p in profs if p.area_cols), None)
        if geo is not None:
            df_ = next(p.df for p in profs if p.geo_col == geo)
            vals = df_[geo].dropna().astype(str).unique()
            zs = {_to_zone(v) for v in vals} - {None}
            is_zone = sum(str(v).replace(" ", "") in [z for z in ZONES] for v in vals) >= 3
            f["geography"] = (f"the 5 model zones (column '{geo}')" if is_zone else
                              f"{len(vals)} governorates or regions (column '{geo}'), covering {len(zs)} of the 5 zones")
        elif zone_cols:
            f["geography"] = "the model zones as columns"
        else:
            ctry = None
            for df in src.frames.values():
                c = next((c for c in df.columns if _COUNTRY.match(str(c).strip())), None)
                if c is not None:
                    u = df[c].dropna().astype(str).unique()
                    ctry = ", ".join(u[:3]) + (" …" if len(u) > 3 else "")
                    break
            egypt = "egypt" in src.name.lower() or any("egypt" in f"{n} {l}".lower() for n, l in texts[:3000])
            f["geography"] = (f"national figures ({ctry})" if ctry else "national figures for Egypt as a whole"
                              if egypt else "none: no governorate, zone or country column")
        f["urban_rural"] = bool(area)
        # years
        years: set[int] = set()
        for p in profs:
            years |= set(p.year_value_cols)
            for c in p.df.columns:
                if _YEARISH.match(str(c).strip().lower()) or c == p.year_col:
                    v = pd.to_numeric(p.df[c], errors="coerce").dropna()
                    years |= {int(x) for x in v.unique()[:200] if 1900 <= x <= 2100}
            for c in p.df.columns:
                y = _year_of(c)
                if y:
                    years.add(y)
        f["years"] = [min(years), max(years)] if years else []
        # unit of observation
        ids = [c for c in all_cols if _ID.search(str(c).lower())]
        has_w = any(_WEIGHT.search(f"{n} {l}".lower()) for n, l in texts[:6000])
        indiv = any(re.search(r"indiv|person|pers|pid|indid", str(c).lower()) for c in ids) or \
            any(re.search(r"expan_indiv|\bage\b", str(c).lower()) for c in all_cols)
        if ids and f["rows"] > 1000:
            if not indiv:                      # many rows with the same household id: rows are people
                for df in src.frames.values():
                    c = next((c for c in ids if c in df.columns), None)
                    if c is not None and df[c].nunique() < 0.9 * len(df):
                        indiv = True
                        break
            f["unit"] = ("one row per person (survey answers)" if indiv
                         else "one row per household (survey answers)")
            f["microdata"] = True
            if f["geography"].startswith("national figures for Egypt"):
                f["geography"] = "none: no governorate, zone or country column"
            gcol = next((c for c in all_cols if re.match(r"^(gov|governorate|region|zone|muhafaza)", str(c).lower())),
                        None)
            if geo is None and gcol is not None:
                f["geography"] = f"governorate or region codes (column '{gcol}')"
        elif geo is not None or zone_cols:
            f["unit"] = "aggregated figures by governorate or zone"
        elif f["years"] and f["rows"] <= 5000:
            f["unit"] = "aggregated indicators (tables or time series)"
        else:
            f["unit"] = "a table of records"
        f["survey_weights"] = has_w and bool(ids)
        f["id_columns"] = ids[:3]
        f["elmps"] = "elmps" in src.name.lower() or any(str(c).lower() in ("expan_indiv", "expan_hh") for c in all_cols)
    # result of the scan
    f["verdict"] = verdict.get("verdict", "")
    f["found"] = [{"input": _short(p), "meaning": _meaning(p), "confidence": c} for p, _, c, _ in verdict.get("found", [])]
    f["rejected"] = list(verdict.get("rejected", []))[:5]
    f["note"] = src.note
    return f


# ---------------------------------------------------------------- rule-based text
def _n(x) -> str:
    return f"{x:,}"


def _list(xs: list[str], k: int = 4) -> str:
    xs = list(dict.fromkeys(xs))
    if not xs:
        return ""
    if len(xs) == 1:
        return xs[0]
    if len(xs) > k:
        return ", ".join(xs[:k]) + f" and {len(xs) - k} more"
    return ", ".join(xs[:-1]) + " and " + xs[-1]


def headline(f: dict) -> tuple[str, str]:
    """('yes'|'partly'|'no', one sentence)."""
    v = f.get("verdict")
    if v == "relevant":
        n = sum(1 for x in f["found"] if x["confidence"] != "low")
        return "yes", f"Yes: it gives values for {n} model input{'s' if n != 1 else ''}."
    if v == "weak":
        return "partly", "Partly: only rough (low-confidence) values, e.g. national totals that must be split by zone."
    return "no", "No: nothing in it can be used directly as a model input."


def rule_summary(f: dict) -> str:
    """Markdown, in plain English."""
    lines = []
    # 1. what it is
    if f["kind"] != "table":
        what = (f"A {'PDF' if f['kind'] == 'pdf' else 'text'} document of {_n(f['pages'])} page"
                f"{'s' if f['pages'] != 1 else ''} (about {_n(f['words'])} words)")
        if f.get("first_line"):
            what += f" that starts with “{f['first_line']}”"
        lines.append(f"**What it is:** {what}.")
    else:
        what = f"{'An' if f['format'][0] in 'AEIOU' else 'A'} {f['format']} file with {_n(f['rows'])} rows and {_n(f['columns_total'])} columns"
        if len(f["sheets"]) > 1:
            what += f" in {len(f['sheets'])} sheets"
        if f["columns_read"] < f["columns_total"]:
            what += (f" (only {_n(f['columns_read'])} of them were loaded to save memory; the summary below uses the "
                     "names and labels of all of them)")
        what += "."
        unit = f["unit"]
        what += f" Each row is {unit.replace('one row per', 'one').replace('aggregated', 'an aggregated')}" \
            if unit.startswith("one row") else f" It holds {unit}"
        if f.get("elmps"):
            what += ", from the ELMPS 2023 survey (Egypt Labor Market Panel Survey)"
        if f.get("survey_weights"):
            what += ", with survey weights to scale answers up to the whole population"
        lines.append(f"**What it is:** {what}.")
    # 2. what it talks about
    tops = f.get("topics", [])
    if tops:
        parts = []
        for t in tops[:5]:
            ex = "; ".join(f"“{e}”" for e in t["examples"][:1])
            word = "question" if f.get("microdata") else "item"
            parts.append(f"{t['topic']} ({_n(t['variables'])} {word}{'s' if t['variables'] != 1 else ''}"
                         + (f", e.g. {ex}" if ex else "") + ")")
        lines.append("**What it talks about:** " + "; ".join(parts) + ("; and more." if len(tops) > 5 else "."))
    else:
        lines.append("**What it talks about:** no recognisable topic (column names are codes without labels).")
    # 3. where and when
    if f["kind"] == "table" and f["geography"].startswith("none"):
        geo = "no geography: the file has no governorate, zone, country or urban/rural column"
    elif f["kind"] == "table":
        geo = f["geography"] + ("; split into urban and rural" if f.get("urban_rural") else "; no urban/rural split")
    else:
        geo = f["geography"]
    yrs = f.get("years") or []
    when = ("year " + str(yrs[0]) if yrs and yrs[0] == yrs[1] else f"years {yrs[0]}–{yrs[1]}" if yrs
            else "no year found")
    lines.append(f"**Where and when:** {geo}; {when}.")
    # 4. useful for the simulation?
    key, head = headline(f)
    lines.append(f"**Useful for the simulation?** {head}")
    if f["found"]:
        for x in f["found"][:12]:
            lines.append(f"- ✔ **{x['input']}**: {x['meaning']}" + (" *(low confidence)*" if x["confidence"] == "low"
                                                                     else ""))
    found = {x["input"] for x in f["found"]}
    related = [t for t in tops if t["model_inputs"] and not (set(t["model_inputs"]) & found)]
    unused = [t["topic"] for t in tops if not t["model_inputs"]]
    if related:
        why = _why_not(f)
        names = _list([t["topic"] for t in related], 4)
        inputs = _list([i for t in related[:3] for i in t["model_inputs"][:2]], 5)
        lines.append(f"- ✖ It talks about {names}, topics the model uses (e.g. {inputs}), but {why}")
    if unused:
        lines.append(f"- ○ {_list(unused, 5).capitalize()}: not used by the model.")
    # 5. recommendation
    lines.append("**What to do:** " + _advice(f, key, related))
    return _join(lines)


def _join(lines: list[str]) -> str:
    """Paragraphs separated by a blank line; bullets stay right under the paragraph before them."""
    blocks: list[str] = []
    for l in lines:
        if l.startswith("- ") and blocks:
            blocks[-1] += "\n" + l
        else:
            blocks.append(l)
    return "\n\n".join(blocks)


def _why_not(f: dict) -> str:
    if f["kind"] != "table":
        return ("in a document the numbers are in running text or printed tables; the scanner only picks up numbers "
                "next to clear labels, and none of them matched.")
    reasons = []
    if f.get("microdata"):
        reasons.append("they are raw survey answers, one row per " +
                       ("person" if "person" in f["unit"] else "household") +
                       ", while the model needs totals or rates per zone (they must first be weighted and added up)")
    if f["geography"].startswith("none"):
        reasons.append("the file has no governorate, zone or urban/rural column, so the answers cannot be placed in "
                       "the 5 zones")
    elif f["geography"].startswith("national"):
        reasons.append("the figures are national only, not by zone")
    if f["columns_read"] < f["columns_total"] and not reasons:
        reasons.append("only part of the columns could be loaded")
    if not reasons:
        reasons.append("none of its columns or indicators measures exactly the concept the model needs, or the values "
                       "failed the plausibility checks")
    return "; ".join(reasons) + "."


def _advice(f: dict, key: str, related: list) -> str:
    if key == "yes":
        miss = "" if len(f["found"]) > 8 else " The inputs it does not cover stay as they were; see **Still missing**."
        return ("The values were checked and inserted (with Replace or Fill mode). Review them in step 3 and in "
                "**Updates**; use **Undo** if something looks wrong." + miss)
    if key == "partly":
        return ("Keep it only as a fallback: tick **Also insert low-confidence values** in Options to use it, or better "
                "add the same data by governorate or zone (e.g. elmps2023_governorates_long.csv or a CAPMAS table).")
    if f["kind"] == "table" and f.get("microdata"):
        extra = (" It also lacks the governorate and urban/rural variables: if it is one part of a split file, the "
                 "part with *gov* and *urban* is needed to place answers in zones." if f["geography"].startswith("none")
                 else "")
        return ("Do not use raw survey files here. Use the aggregated tables already made from ELMPS 2023, in the "
                "project's elmps2023/ folder: elmps2023_governorates_long.csv (population, rates and shares per "
                "governorate, urban/rural), elmps2023_by_zone_urban_rural.csv and "
                "elmps2023_migration_origin_destination.csv (moves between zones). Or press **Add the model's own "
                "data files**." + extra)
    if related:
        return ("Look for a table of totals or rates by governorate or zone on these topics (CAPMAS, ELMPS aggregates, "
                "World Bank by region), or turn on **recognise parameters by meaning (AI)** if the labels are in "
                "another language or use unusual names.")
    return "You can remove this file: it does not cover what the simulation needs."


# ---------------------------------------------------------------- AI text
AI_SUMMARY_PROMPT = """You explain data files to a migration researcher who is not a programmer.

A simulation model of internal and international migration in Egypt (5 zones: Rural Upper Egypt, Rural Delta, \
Greater Cairo, Alexandria, Suez Canal; rural and urban areas; start year 2023) needs these inputs:
{inputs}

A program scanned the file below. Here are the facts it found (column names, labels, statistics; not the data):
{facts}

Some names and labels from the file:
{labels}

A draft written by fixed rules from the same facts (improve its wording; keep its facts and its recommendation unless \
they are clearly wrong):
{draft}

Write a short summary in plain English, in Markdown, with exactly these bold headings, each followed by 1-3 sentences:
**What it is:** (type of file, size, who/what each row is, which survey or source if clear)
**What it talks about:** (main topics in everyday words, with 1-2 examples of questions or indicators)
**Where and when:** (geography and urban/rural split, years)
**Useful for the simulation?** (start with Yes, Partly or No, as given by the scan verdict "{verdict}"; then a bullet \
list: ✔ inputs found, in plain words; ✖ model inputs the topics relate to but that cannot be taken from this file, and \
why; ○ topics the model does not use)
**What to do:** (one concrete recommendation)

Rules: do not contradict the scan verdict or invent values; never claim an input was found if it is not in "found"; \
no technical jargon (say "survey answers, one row per person", not "microdata"); at most 220 words."""


def _inputs_text() -> str:
    rows, seen = [], set()
    for k, (u, m, _) in FIELD_INFO.items():
        if k.startswith("emig") or k == "emigrants_initial" or m in seen:
            continue
        seen.add(m)
        rows.append(f"- {k}: {m}")
    return "\n".join(rows)


def _labels_sample(src: Source, k: int = 120) -> str:
    labels = src.info.get("labels") or {}
    if not labels:
        for df in src.frames.values():
            lab = df.attrs.get("labels", {})
            labels.update({str(c): str(lab.get(c, "")) for c in df.columns})
    items = list(labels.items())
    if len(items) > k:                       # spread over the whole file
        step = len(items) / k
        items = [items[int(i * step)] for i in range(k)]
    if src.kind != "table":
        return "\n".join(src.pages[0][:3000].splitlines()[:60]) if src.pages else ""
    out = [f"{n}: {l}"[:120] for n, l in items]
    from .scanner import collect_labels, profiles_from_source
    try:                                     # indicator names of long tables (Series Name, Item, Indicator...)
        ind = [x["label"] for x in collect_labels(profiles_from_source(src), max_labels=300) if x["kind"] != "column"]
        out += [f"indicator: {x}"[:120] for x in list(dict.fromkeys(ind))[:40]]
    except Exception:  # noqa: BLE001
        pass
    return "\n".join(out)


def ai_summary(src: Source, f: dict, *, engine: str = "ollama", model: str = "qwen3.5:9b",
               url: str = "http://localhost:11434", client=None, chat=None) -> str:
    """The same summary, written by an LLM from facts and labels only. Raises on failure (caller falls back)."""
    small = {k: v for k, v in f.items() if k not in ("note",)}
    prompt = AI_SUMMARY_PROMPT.format(inputs=_inputs_text(), facts=json.dumps(small, ensure_ascii=False, default=str),
                                      labels=_labels_sample(src), draft=rule_summary(f),
                                      verdict=f.get("verdict") or "not relevant")
    if engine == "ollama":
        from .agent import _ollama_chat
        chat = chat or _ollama_chat
        resp = chat(url, {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                          "think": False, "options": {"num_ctx": 16384, "temperature": 0.2}})
        text = resp.get("message", {}).get("content", "")
    else:
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        kw = {"model": model, "max_tokens": 2000, "messages": [{"role": "user", "content": prompt}]}
        try:
            resp = client.messages.create(**kw, output_config={"effort": "low"})
        except Exception as e:  # noqa: BLE001 - a model without the effort setting: ask again without it
            if "effort" not in str(e).lower():
                raise
            resp = client.messages.create(**kw)
        if resp.stop_reason == "refusal":
            raise ValueError("the model declined")
        text = next((b.text for b in resp.content if b.type == "text"), "")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if "**What it is" not in text:
        raise ValueError("unexpected answer")
    return text
