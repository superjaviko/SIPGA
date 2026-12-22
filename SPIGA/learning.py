"""What the data agent has learned from the user (offline, no model training).

Every time the user marks a scan result as correct or wrong, or teaches a mapping by hand, the pair
(parameter or source quantity, label in the file) is stored in data/agent_memory.json:

  confirmed: the label measures this parameter → next scans use it first (like an exact name)
  rejected:  the label does NOT measure this parameter → never used again for it, by keywords or by the AI

Labels are compared normalised (case, spaces and punctuation ignored), so a mapping learned from one file
works for any other file that uses the same column name or indicator label. The AI recognition step also
receives these examples. The file is plain JSON: it can be exported, shared with colleagues, imported or reset.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path

import pandas as pd

PATH = Path(os.environ.get("EGYPT_AGENT_MEMORY") or Path(__file__).resolve().parent.parent / "data" / "agent_memory.json")


def norm(x) -> str:
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def empty() -> dict:
    return {"version": 1, "confirmed": [], "rejected": []}


def load(path: Path | str = PATH) -> dict:
    try:
        mem = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(mem, dict):
            return empty()
        mem.setdefault("confirmed", [])
        mem.setdefault("rejected", [])
        return mem
    except (OSError, ValueError):
        return empty()


def save(mem: dict, path: Path | str = PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(mem, ensure_ascii=False, indent=1), encoding="utf-8")


def loads(text: str | bytes) -> dict:
    mem = json.loads(text)
    if not isinstance(mem, dict) or not isinstance(mem.get("confirmed", []), list):
        raise ValueError("not an agent memory file")
    mem.setdefault("confirmed", [])
    mem.setdefault("rejected", [])
    return mem


def remember(mem: dict, field: str, label: str, ok: bool, file: str = "", note: str = "") -> None:
    """Stores one decision. A new decision on the same pair replaces the opposite one."""
    keep, drop = ("confirmed", "rejected") if ok else ("rejected", "confirmed")
    mem[drop] = [e for e in mem[drop] if not (e["field"] == field and norm(e["label"]) == norm(label))]
    for e in mem[keep]:
        if e["field"] == field and norm(e["label"]) == norm(label):
            e["times"] = e.get("times", 1) + 1
            e["last"] = str(date.today())
            if file and file not in e.get("files", []):
                e.setdefault("files", []).append(file)
            if note:
                e["note"] = note
            return
    mem[keep].append({"field": field, "label": str(label), "times": 1, "last": str(date.today()),
                      "files": [file] if file else [], "note": note})


def forget(mem: dict, kind: str, field: str, label: str) -> None:
    mem[kind] = [e for e in mem[kind] if not (e["field"] == field and norm(e["label"]) == norm(label))]


def confirmed_labels(mem: dict | None, field: str) -> list[dict]:
    return [e for e in (mem or {}).get("confirmed", []) if e["field"] == field]


def is_rejected(mem: dict | None, field: str, label) -> bool:
    n = norm(label)
    return bool(n) and any(e["field"] == field and norm(e["label"]) == n for e in (mem or {}).get("rejected", []))


def frame(mem: dict) -> pd.DataFrame:
    rows = [{"decision": "✓ correct" if k == "confirmed" else "✗ wrong", "parameter": e["field"],
             "label in the files": e["label"], "times": e.get("times", 1), "last": e.get("last", ""),
             "files": ", ".join(e.get("files", [])), "note": e.get("note", "")}
            for k in ("confirmed", "rejected") for e in mem.get(k, [])]
    return pd.DataFrame(rows, columns=["decision", "parameter", "label in the files", "times", "last", "files", "note"])


def examples_text(mem: dict | None, limit: int = 40) -> str:
    """Learned examples for the AI prompt."""
    if not mem:
        return ""
    ok = [f"'{e['label']}' IS {e['field']}" for e in mem.get("confirmed", [])[-limit:]]
    no = [f"'{e['label']}' is NOT {e['field']}" + (f" ({e['note']})" if e.get("note") else "")
          for e in mem.get("rejected", [])[-limit:]]
    return "\n".join(ok + no)
