"""Logos and credits of the simulator (header strip, footer, sidebar and About tab).

Everything is read from two folders next to app.py, so it can be changed without touching code:
  branding/credits.json   names, institutions, funding, version...
  img/                    logo images (1_name.png, 2_name.png...), next to the screenshots
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

BRANDING_DIR = Path(__file__).resolve().parent.parent / "branding"
LOGO_DIR = BRANDING_DIR.parent / "img"
LOGO_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml",
              ".webp": "image/webp", ".gif": "image/gif"}

DEFAULTS = {"app_name": "Egypt Migration Simulator", "project": "", "project_full_name": "", "tagline": "",
            "version": "", "year": "", "developers": [], "contributors": [], "institutions": [], "funding": "",
            "data_sources": [], "logos": [], "about_us": {}, "footer_logo": "", "contact": "", "website": "", "license": "", "main_logo": "", "logo_height_px": 56}


def _esc(s) -> str:
    return html.escape(str(s or ""))


def _filled(s) -> bool:
    """False for empty values and for the [placeholders] of the template."""
    s = str(s or "").strip()
    return bool(s) and not (s.startswith("[") and s.endswith("]"))


def load_credits() -> dict:
    c = dict(DEFAULTS)
    try:
        c.update(json.loads((BRANDING_DIR / "credits.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return c


def logo_files() -> list[Path]:
    """Numbered images of img/ (1_name.png, 2_name.png...); the screenshots there have no number."""
    if not LOGO_DIR.is_dir():
        return []
    return sorted((p for p in LOGO_DIR.iterdir() if p.suffix.lower() in LOGO_TYPES and p.name[0].isdigit()), key=lambda p: p.name.lower())


def logo_entries(c: dict) -> list[tuple[Path, str]]:
    """(file, label) pairs: the "logos" list of credits.json if given, otherwise every numbered image in img/."""
    out = []
    for e in c.get("logos") or []:
        p = LOGO_DIR / str(e.get("file", ""))
        if p.is_file() and p.suffix.lower() in LOGO_TYPES:
            out.append((p, str(e.get("label") or "")))
    return out or [(p, "") for p in logo_files()]


def _data_uri(p: Path) -> str:
    return f"data:{LOGO_TYPES[p.suffix.lower()]};base64,{base64.b64encode(p.read_bytes()).decode()}"


def main_logo(c: dict) -> Path | None:
    p = LOGO_DIR / c.get("main_logo", "") if c.get("main_logo") else None
    return p if p and p.is_file() else None


def logo_strip_html(c: dict, height: int | None = None) -> str:
    """A white band with every logo, or '' when there are none yet."""
    entries = logo_entries(c)
    if not entries:
        return ""
    h = int(height or c.get("logo_height_px") or 56)
    imgs = "".join(f'<figure><img src="{_data_uri(p)}" alt="{_esc(lbl or p.stem)}" style="height:{h}px">'
                   + (f"<figcaption>{_esc(lbl).replace(chr(10), '<br>')}</figcaption>" if lbl else "") + "</figure>"
                   for p, lbl in entries)
    return f'<div class="logo-strip">{imgs}</div>'


def developer_line(c: dict) -> str:
    names = [d.get("name") for d in c.get("developers", []) if _filled(d.get("name"))]
    return ", ".join(names)


def footer_html(c: dict) -> str:
    parts = []
    if _filled(c.get("project")):
        parts.append(f"<b>{_esc(c['project'])}</b>")
    dev = developer_line(c)
    if dev:
        parts.append(f"Developed by {_esc(dev)}")
    inst = [i for i in c.get("institutions", []) if _filled(i)]
    if inst:
        parts.append(_esc(" · ".join(inst)))
    if _filled(c.get("version")):
        parts.append(f"v{_esc(c['version'])}")
    if _filled(c.get("year")):
        parts.append(f"© {_esc(c['year'])}")
    if not parts:
        return ""
    logo = ""
    p = LOGO_DIR / str(c.get("footer_logo") or "")
    if c.get("footer_logo") and p.is_file() and p.suffix.lower() in LOGO_TYPES:
        logo = f'<img src="{_data_uri(p)}" alt="{_esc(dev or p.stem)}">'
        web = (c.get("about_us") or {}).get("website", "")
        if _filled(web):
            logo = f'<a href="{_esc(web)}" target="_blank" rel="noopener">{logo}</a>'
        logo = f'<div class="app-footer-logo">{logo}</div>'
    return (f'<div class="app-footer">{logo}'
            f'{" &nbsp;|&nbsp; ".join(parts)} &nbsp;|&nbsp; see the <b>About</b> tab</div>')


def about_us_html(c: dict) -> str:
    """Card with the developer's logo, name and website (the "about_us" block of credits.json)."""
    a = c.get("about_us") or {}
    if not _filled(a.get("name")):
        return ""
    p = LOGO_DIR / str(a.get("logo", ""))
    img = f'<img src="{_data_uri(p)}" alt="{_esc(a["name"])}">' if p.is_file() and p.suffix.lower() in LOGO_TYPES else ""
    web = a.get("website", "")
    link = (f'<a href="{_esc(web)}" target="_blank" rel="noopener">{_esc(web.replace("https://", "").rstrip("/"))}</a>'
            if _filled(web) else "")
    lead = f'<div class="about-us-lead">{_esc(a.get("text"))}</div>' if _filled(a.get("text")) else ""
    return (f'<div class="about-us">{img}<div>{lead}<div class="about-us-name">{_esc(a["name"])}</div>'
            f'{link}</div></div>')


def render_about(st, c: dict) -> None:
    """Content of the About / credits tab."""
    card = about_us_html(c)
    if card:
        st.markdown("#### About us")
        st.markdown(card, unsafe_allow_html=True)
        st.divider()
    strip = logo_strip_html(c, height=72)
    if strip:
        st.markdown(strip, unsafe_allow_html=True)
    title = c.get("app_name") or "Egypt Migration Simulator"
    st.markdown(f"### {_esc(title)}")
    if _filled(c.get("tagline")):
        st.markdown(f"*{_esc(c['tagline'])}*")
    meta = []
    if _filled(c.get("project")):
        full = f" ({_esc(c['project_full_name'])})" if _filled(c.get("project_full_name")) else ""
        meta.append(f"**Project:** {_esc(c['project'])}{full}")
    if _filled(c.get("version")):
        meta.append(f"**Version:** {_esc(c['version'])}")
    if _filled(c.get("year")):
        meta.append(f"**Year:** {_esc(c['year'])}")
    if meta:
        st.markdown(" &nbsp;·&nbsp; ".join(meta))

    devs = [d for d in c.get("developers", []) if _filled(d.get("name"))]
    if devs:
        st.markdown("#### Developed by")
        for d in devs:
            extra = " · ".join(_esc(d[k]) for k in ("role", "affiliation") if _filled(d.get(k)))
            mail = f" · {_esc(d['email'])}" if _filled(d.get("email")) else ""
            mail += f" · [{_esc(d['website'])}]({_esc(d['website'])})" if _filled(d.get("website")) else ""
            st.markdown(f"- **{_esc(d['name'])}**" + (f" — {extra}" if extra else "") + mail)
    contr = [d for d in c.get("contributors", []) if _filled(d.get("name") if isinstance(d, dict) else d)]
    if contr:
        st.markdown("#### Contributors")
        for d in contr:
            if isinstance(d, dict):
                extra = " · ".join(_esc(d[k]) for k in ("role", "affiliation") if _filled(d.get(k)))
                st.markdown(f"- **{_esc(d['name'])}**" + (f" — {extra}" if extra else ""))
            else:
                st.markdown(f"- {_esc(d)}")
    inst = [i for i in c.get("institutions", []) if _filled(i)]
    if inst:
        st.markdown("#### Institutions")
        for i in inst:
            st.markdown(f"- {_esc(i)}")
    if _filled(c.get("funding")):
        st.markdown("#### Funding")
        st.markdown(_esc(c["funding"]))
    src = [s for s in c.get("data_sources", []) if _filled(s)]
    if src:
        st.markdown("#### Data sources")
        for s in src:
            st.markdown(f"- {_esc(s)}")
    links = []
    if _filled(c.get("contact")):
        links.append(f"**Contact:** {_esc(c['contact'])}")
    if _filled(c.get("website")):
        links.append(f"**Website:** {_esc(c['website'])}")
    if _filled(c.get("license")):
        links.append(f"**License:** {_esc(c['license'])}")
    if links:
        st.markdown("  \n".join(links))
    if not devs or not strip:
        st.caption("To change this page, edit `branding/credits.json` and put the logos in `img/` "
                   "(next to app.py), then reload the page.")
