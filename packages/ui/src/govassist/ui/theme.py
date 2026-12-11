"""The UI design tokens as Python constants, and the one CSS block the page injects.

Source: ``UI-TOKENS-AGENTIC-RAG-GOVERNANCE-ASSISTANT.json`` (W3C DTCG) from the UI design.
Token references (``{color.neutral.50}``) are resolved here; key names keep the token
names, so ``SURFACE["sidebarRaised"]`` is ``color.surface.sidebarRaised``. Streamlit's
own widgets take their colours from ``.streamlit/config.toml [theme]``, which maps the
same tokens; ``inject_css()`` covers what the config cannot: the sidebar width, the hero
band, cards, callouts, source chips, verdict badges, step-timeline rows, the user bubble,
the chat-input focus ring and the main column width.

Fonts are system fallbacks only. Nothing here fetches a web font or any other URL.
"""

from __future__ import annotations

import streamlit as st

# --- colour --------------------------------------------------------------------------

BRAND = {
    "primary": "#4F46E5",
    "primaryHover": "#4338CA",
    "secondary": "#0F172A",
    "accent": "#14B8A6",
    "accentText": "#0F766E",
}

NEUTRAL = {
    "0": "#FFFFFF",
    "50": "#F7F8FC",
    "100": "#EEF0F7",
    "200": "#E2E5EF",
    "300": "#CBD0DF",
    "400": "#94A0B8",
    "500": "#64718A",
    "600": "#475569",
    "700": "#334155",
    "800": "#1E293B",
    "900": "#0F172A",
}

SEMANTIC = {
    "success": "#15803D",
    "successSubtle": "#DCFCE7",
    "warning": "#B45309",
    "warningSubtle": "#FEF3C7",
    "danger": "#B91C1C",
    "dangerSubtle": "#FEE2E2",
    "info": "#1D4ED8",
    "infoSubtle": "#DBEAFE",
}

SURFACE = {
    "page": NEUTRAL["50"],
    "card": NEUTRAL["0"],
    "muted": NEUTRAL["100"],
    "sidebar": BRAND["secondary"],
    "sidebarRaised": NEUTRAL["800"],
    "userBubble": BRAND["primary"],
    "hero": BRAND["secondary"],
}

TEXT = {
    "primary": NEUTRAL["900"],
    "secondary": NEUTRAL["600"],
    "muted": NEUTRAL["500"],
    "onPrimary": "#FFFFFF",
    "onSidebar": "#E2E8F0",
    "onSidebarMuted": "#A8B3C7",
    "link": BRAND["primary"],
    "onSuccessSubtle": "#14532D",
    "onWarningSubtle": "#78350F",
    "onDangerSubtle": "#7F1D1D",
    "onInfoSubtle": "#1E3A8A",
}

BORDER = {
    "default": NEUTRAL["200"],
    "strong": NEUTRAL["300"],
    "focus": BRAND["primary"],
    "onSidebar": "#26334D",
}

GRADIENT_HERO_STOPS: tuple[tuple[str, float], ...] = (
    ("#0F172A", 0),
    ("#312E81", 0.6),
    ("#4F46E5", 1),
)
GRADIENT_HERO = "linear-gradient(135deg, {})".format(
    ", ".join(f"{color} {round(position * 100)}%" for color, position in GRADIENT_HERO_STOPS)
)

# --- typography ----------------------------------------------------------------------

FONT_FAMILY = {
    "heading": ("Plus Jakarta Sans", "Inter", "system-ui", "-apple-system", "Segoe UI", "sans-serif"),
    "body": ("Inter", "system-ui", "-apple-system", "Segoe UI", "sans-serif"),
    "mono": ("JetBrains Mono", "ui-monospace", "SFMono-Regular", "Menlo", "monospace"),
}

FONT_SIZE = {
    "xs": "12px",
    "sm": "14px",
    "md": "16px",
    "lg": "18px",
    "xl": "22px",
    "2xl": "28px",
    "3xl": "40px",
}

FONT_WEIGHT = {"regular": 400, "medium": 500, "semibold": 600, "bold": 700}

LINE_HEIGHT = {"tight": 1.15, "snug": 1.3, "normal": 1.55}


def _type(family: str, size: str, weight: str, line: str, spacing: str) -> dict:
    return {
        "fontFamily": FONT_FAMILY[family],
        "fontSize": FONT_SIZE[size],
        "fontWeight": FONT_WEIGHT[weight],
        "lineHeight": LINE_HEIGHT[line],
        "letterSpacing": spacing,
    }


TYPOGRAPHY = {
    "display": _type("heading", "3xl", "bold", "tight", "-0.02em"),
    "h1": _type("heading", "2xl", "bold", "tight", "-0.01em"),
    "h2": _type("heading", "xl", "semibold", "snug", "0em"),
    "h3": _type("heading", "lg", "semibold", "snug", "0em"),
    "body": _type("body", "md", "regular", "normal", "0em"),
    "bodySmall": _type("body", "sm", "regular", "normal", "0em"),
    "caption": _type("body", "xs", "medium", "snug", "0.04em"),
    "code": _type("mono", "sm", "regular", "normal", "0em"),
}

# --- spacing, layout, shape, motion --------------------------------------------------

SPACING = {
    "1": "4px",
    "2": "8px",
    "3": "12px",
    "4": "16px",
    "5": "20px",
    "6": "24px",
    "8": "32px",
    "10": "40px",
    "12": "48px",
}

LAYOUT = {"contentMaxWidth": "920px", "sidebarWidth": "320px"}

RADIUS = {"sm": "6px", "md": "10px", "lg": "16px", "pill": "999px"}

# CSS box-shadow values: offsetX offsetY blur spread color.
SHADOW = {
    "card": "0px 2px 8px 0px #0F172A14",
    "raised": "0px 8px 24px -4px #0F172A26",
    "glow": "0px 0px 0px 3px #4F46E559",
}

DURATION = {"fast": "120ms", "base": "200ms"}

BREAKPOINT = {"sm": "640px", "md": "768px", "lg": "1024px", "xl": "1280px"}


def font_stack(names: tuple[str, ...]) -> str:
    """A CSS font-family value; names containing a space are quoted."""
    return ", ".join(f'"{name}"' if " " in name else name for name in names)


def _font(name: str) -> str:
    """CSS declarations for one typography composite (``TYPOGRAPHY[name]``)."""
    t = TYPOGRAPHY[name]
    return (
        f"font-family: {font_stack(t['fontFamily'])}; font-size: {t['fontSize']}; "
        f"font-weight: {t['fontWeight']}; line-height: {t['lineHeight']}; "
        f"letter-spacing: {t['letterSpacing']};"
    )


def _tint(kind: str) -> str:
    """Background and text of a semantic ``*Subtle`` / ``text.on*Subtle`` pair."""
    return f"background: {SEMANTIC[kind + 'Subtle']}; color: {TEXT['on' + kind.capitalize() + 'Subtle']};"


def css() -> str:
    """The page's CSS, built from the constants above."""
    sidebar = 'section[data-testid="stSidebar"]'
    main = '[data-testid="stMainBlockContainer"]'
    user_msg = '[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])'
    chat_input = '[data-testid="stChatInput"]'
    return f"""
/* Sidebar: ink navy, 320px */
{sidebar} {{ background: {SURFACE["sidebar"]}; color: {TEXT["onSidebar"]}; }}
{sidebar}[aria-expanded="true"] {{ width: {LAYOUT["sidebarWidth"]} !important; min-width: {LAYOUT["sidebarWidth"]}; }}
{sidebar} .stButton > button {{ background: transparent; color: {TEXT["onSidebar"]}; border: 1px solid {BORDER["onSidebar"]}; border-radius: {RADIUS["md"]}; text-align: left; transition: background {DURATION["fast"]}; }}
{sidebar} .stButton > button:hover {{ background: {SURFACE["sidebarRaised"]}; }}

/* Main column */
{main} {{ max-width: {LAYOUT["contentMaxWidth"]}; padding-left: {SPACING["6"]}; padding-right: {SPACING["6"]}; }}

/* Hero band */
.ga-hero {{ background: {GRADIENT_HERO}; border-radius: {RADIUS["lg"]}; color: {TEXT["onSidebar"]}; padding: {SPACING["8"]} {SPACING["6"]}; min-height: 160px; margin-bottom: {SPACING["6"]}; }}
.ga-hero__title {{ {_font("display")} color: {TEXT["onPrimary"]}; margin: 0 0 {SPACING["2"]}; }}
.ga-hero__subtitle {{ {_font("body")} color: {TEXT["onSidebar"]}; margin: 0 0 {SPACING["4"]}; }}
.ga-hero--slim {{ min-height: 0; padding: {SPACING["3"]} {SPACING["6"]}; }}
.ga-hero--slim .ga-hero__subtitle {{ margin: 0; }}
.ga-hero__pill {{ {_font("caption")} display: inline-block; border: 1px solid {BORDER["onSidebar"]}; border-radius: {RADIUS["pill"]}; padding: {SPACING["1"]} {SPACING["3"]}; margin-right: {SPACING["2"]}; }}

/* Sidebar brand, LLM status card and its status dot, demo pill */
.ga-brand .ga-icon {{ color: {BRAND["accent"]}; }}
.ga-brand__name {{ font-size: {FONT_SIZE["xl"]}; font-weight: {FONT_WEIGHT["bold"]}; }}
.ga-brand__tagline {{ {_font("caption")} color: {TEXT["onSidebarMuted"]}; }}
.ga-mode-card {{ background: {SURFACE["sidebarRaised"]}; border: 1px solid {BORDER["onSidebar"]}; border-radius: {RADIUS["md"]}; padding: {SPACING["3"]}; margin-bottom: {SPACING["4"]}; }}
.ga-dot--success {{ color: {SEMANTIC["success"]}; }}
.ga-dot--warning {{ color: {SEMANTIC["warning"]}; }}
.ga-dot--danger {{ color: {SEMANTIC["danger"]}; }}
.ga-demo-pill {{ {_font("caption")} font-weight: {FONT_WEIGHT["semibold"]}; background: {BRAND["accent"]}; color: {BRAND["secondary"]}; border-radius: {RADIUS["pill"]}; padding: 0 {SPACING["2"]}; }}

/* Icon glyph shared by badges, chips, callouts and step rows */
.ga-icon {{ display: inline-block; min-width: 1em; text-align: center; line-height: 1; }}

/* Card */
.ga-card {{ background: {SURFACE["card"]}; border: 1px solid {BORDER["default"]}; border-radius: {RADIUS["lg"]}; box-shadow: {SHADOW["card"]}; padding: {SPACING["5"]}; }}

/* Callout */
.ga-callout {{ {_font("bodySmall")} display: flex; gap: {SPACING["2"]}; align-items: flex-start; border-radius: {RADIUS["md"]}; padding: {SPACING["3"]} {SPACING["4"]}; margin: {SPACING["2"]} 0; }}
.ga-callout--warning {{ {_tint("warning")} }}
.ga-callout--danger {{ {_tint("danger")} }}
.ga-callout--info {{ {_tint("info")} }}
.ga-callout--success {{ {_tint("success")} }}

/* Source chip */
.ga-chip {{ display: inline-flex; align-items: center; gap: {SPACING["2"]}; background: {SURFACE["muted"]}; color: {TEXT["primary"]}; border: 1px solid {BORDER["default"]}; border-radius: {RADIUS["pill"]}; padding: {SPACING["1"]} {SPACING["3"]}; margin: 0 {SPACING["2"]} {SPACING["2"]} 0; transition: box-shadow {DURATION["fast"]}, border-color {DURATION["fast"]}; }}
.ga-chip:hover {{ box-shadow: {SHADOW["card"]}; border-color: {BORDER["strong"]}; }}
.ga-chip--adr {{ {_tint("info")} }}
.ga-chip--runbook {{ {_tint("warning")} }}
.ga-chip--policy {{ {_tint("success")} }}
.ga-chip__type {{ {_font("caption")} text-transform: uppercase; }}
.ga-chip__file {{ {_font("code")} background: transparent; color: inherit; padding: 0; }}
.ga-chip__section {{ {_font("caption")} }}

/* Verdict badge: icon plus text, never colour alone */
.ga-badge {{ {_font("caption")} display: inline-flex; align-items: center; gap: {SPACING["1"]}; text-transform: uppercase; border: 1px solid transparent; border-radius: {RADIUS["pill"]}; padding: {SPACING["1"]} {SPACING["3"]}; }}
.ga-badge--pass {{ {_tint("success")} border-color: {SEMANTIC["success"]}; }}
.ga-badge--fail {{ {_tint("danger")} border-color: {SEMANTIC["danger"]}; }}

/* Step timeline */
.ga-step {{ display: grid; grid-template-columns: {SPACING["6"]} 1fr auto; gap: {SPACING["2"]}; align-items: baseline; padding: {SPACING["1"]} 0; animation: ga-fade-in {DURATION["base"]} ease-out; }}
.ga-step .ga-icon {{ color: var(--ga-step-color); }}
.ga-step__name {{ font-weight: {FONT_WEIGHT["semibold"]}; color: {TEXT["primary"]}; }}
.ga-step__detail {{ {_font("bodySmall")} color: {TEXT["secondary"]}; }}
.ga-step__duration {{ {_font("caption")} color: {TEXT["muted"]}; text-align: right; }}
.ga-step--pending {{ --ga-step-color: {NEUTRAL["400"]}; }}
.ga-step--running {{ --ga-step-color: {BRAND["accent"]}; }}
.ga-step--done {{ --ga-step-color: {SEMANTIC["success"]}; }}
.ga-step--retry {{ --ga-step-color: {SEMANTIC["warning"]}; }}
.ga-step--failed {{ --ga-step-color: {SEMANTIC["danger"]}; }}
.ga-step--failed .ga-step__name {{ color: {SEMANTIC["danger"]}; }}
.ga-pulse {{ display: inline-block; width: {SPACING["2"]}; height: {SPACING["2"]}; border-radius: {RADIUS["pill"]}; background: {BRAND["accent"]}; animation: ga-pulse 1.2s ease-in-out infinite; }}
@keyframes ga-pulse {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.3; }} }}
@keyframes ga-fade-in {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}

/* User bubble: right-aligned, indigo */
{user_msg} {{ flex-direction: row-reverse; background: {SURFACE["userBubble"]}; color: {TEXT["onPrimary"]}; border-radius: {RADIUS["lg"]}; max-width: 80%; margin-left: auto; }}
{user_msg} [data-testid="stChatMessageContent"] * {{ color: {TEXT["onPrimary"]}; }}

/* Chat input focus */
{chat_input} {{ border-radius: {RADIUS["lg"]}; }}
{chat_input}:focus-within {{ border-color: {BORDER["focus"]}; box-shadow: {SHADOW["glow"]}; }}

@media (prefers-reduced-motion: reduce) {{
  .ga-pulse, .ga-step, .ga-chip {{ animation: none; transition: none; }}
}}
""".strip()


def inject_css() -> None:
    """Emit the theme CSS as one ``<style>`` block; call once per page run."""
    st.markdown(f"<style>{css()}</style>", unsafe_allow_html=True)
