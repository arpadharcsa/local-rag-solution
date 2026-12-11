"""HTML render helpers for the themed components (classes styled by ``theme.css()``).

Each helper returns an HTML fragment; the page renders it with
``st.markdown(html, unsafe_allow_html=True)``. Every value is HTML-escaped, and every
status carries an icon plus a word, never colour alone.
"""

from __future__ import annotations

from html import escape

_VERDICTS = {"pass": ("✓", "PASS"), "fail": ("✕", "FAIL")}

# doc_type (chunk metadata) -> (icon, label)
_DOC_TYPES = {"adr": ("📐", "ADR"), "runbook": ("🧰", "Runbook"), "policy": ("📜", "Policy")}

_CALLOUT_ICONS = {"warning": "⚠", "danger": "✕", "info": "ℹ", "success": "✓"}


def _icon(glyph: str) -> str:
    return f'<span class="ga-icon" aria-hidden="true">{glyph}</span>'


def verdict_badge(status: str) -> str:
    """The PASS/FAIL pill of a compliance result (``status`` is ``pass`` or ``fail``)."""
    key = str(status).lower()
    if key not in _VERDICTS:
        raise ValueError(f"status must be one of {sorted(_VERDICTS)}, got {status!r}")
    glyph, label = _VERDICTS[key]
    return f'<span class="ga-badge ga-badge--{key}">{_icon(glyph)}{label}</span>'


def source_chip(source: str, section: str, doc_type: str) -> str:
    """A source pill: doc-type icon and label, file name and section, tinted by doc type."""
    key = str(doc_type).lower()
    glyph, label = _DOC_TYPES.get(key, ("📄", escape(str(doc_type)) or "Document"))
    tint = f" ga-chip--{key}" if key in _DOC_TYPES else ""
    return (
        f'<span class="ga-chip{tint}" title="{escape(source)}">'
        f"{_icon(glyph)}"
        f'<span class="ga-chip__type">{label}</span>'
        f'<code class="ga-chip__file">{escape(source)}</code>'
        f'<span class="ga-chip__section">{escape(section)}</span>'
        "</span>"
    )


def callout(kind: str, text: str) -> str:
    """An inline banner: ``warning``, ``danger``, ``info`` or ``success``."""
    if kind not in _CALLOUT_ICONS:
        raise ValueError(f"kind must be one of {sorted(_CALLOUT_ICONS)}, got {kind!r}")
    role = "alert" if kind == "danger" else "note"
    return (
        f'<div class="ga-callout ga-callout--{kind}" role="{role}">'
        f"{_icon(_CALLOUT_ICONS[kind])}<span>{escape(text)}</span></div>"
    )
