"""EPIC-002#5: the UI design tokens applied as the Streamlit theme.

The token file is ``UI-TOKENS-AGENTIC-RAG-GOVERNANCE-ASSISTANT.json`` from the software
factory's UI designer. It is not part of the repository, so a verbatim copy is kept below
and every theme constant is checked against it.
"""

import json
import re
import tomllib

import pytest

from tests.support.helpers import ROOT

CONFIG_TOML = ROOT / ".streamlit" / "config.toml"

TOKENS_JSON = r"""
{
  "color": {
    "brand": {
      "primary": { "$value": "#4F46E5", "$type": "color" },
      "primaryHover": { "$value": "#4338CA", "$type": "color" },
      "secondary": { "$value": "#0F172A", "$type": "color" },
      "accent": { "$value": "#14B8A6", "$type": "color" },
      "accentText": { "$value": "#0F766E", "$type": "color" }
    },
    "neutral": {
      "0": { "$value": "#FFFFFF", "$type": "color" },
      "50": { "$value": "#F7F8FC", "$type": "color" },
      "100": { "$value": "#EEF0F7", "$type": "color" },
      "200": { "$value": "#E2E5EF", "$type": "color" },
      "300": { "$value": "#CBD0DF", "$type": "color" },
      "400": { "$value": "#94A0B8", "$type": "color" },
      "500": { "$value": "#64718A", "$type": "color" },
      "600": { "$value": "#475569", "$type": "color" },
      "700": { "$value": "#334155", "$type": "color" },
      "800": { "$value": "#1E293B", "$type": "color" },
      "900": { "$value": "#0F172A", "$type": "color" }
    },
    "semantic": {
      "success": { "$value": "#15803D", "$type": "color" },
      "successSubtle": { "$value": "#DCFCE7", "$type": "color" },
      "warning": { "$value": "#B45309", "$type": "color" },
      "warningSubtle": { "$value": "#FEF3C7", "$type": "color" },
      "danger": { "$value": "#B91C1C", "$type": "color" },
      "dangerSubtle": { "$value": "#FEE2E2", "$type": "color" },
      "info": { "$value": "#1D4ED8", "$type": "color" },
      "infoSubtle": { "$value": "#DBEAFE", "$type": "color" }
    },
    "surface": {
      "page": { "$value": "{color.neutral.50}", "$type": "color" },
      "card": { "$value": "{color.neutral.0}", "$type": "color" },
      "muted": { "$value": "{color.neutral.100}", "$type": "color" },
      "sidebar": { "$value": "{color.brand.secondary}", "$type": "color" },
      "sidebarRaised": { "$value": "{color.neutral.800}", "$type": "color" },
      "userBubble": { "$value": "{color.brand.primary}", "$type": "color" },
      "hero": { "$value": "{color.brand.secondary}", "$type": "color" }
    },
    "text": {
      "primary": { "$value": "{color.neutral.900}", "$type": "color" },
      "secondary": { "$value": "{color.neutral.600}", "$type": "color" },
      "muted": { "$value": "{color.neutral.500}", "$type": "color" },
      "onPrimary": { "$value": "#FFFFFF", "$type": "color" },
      "onSidebar": { "$value": "#E2E8F0", "$type": "color" },
      "onSidebarMuted": { "$value": "#A8B3C7", "$type": "color" },
      "link": { "$value": "{color.brand.primary}", "$type": "color" },
      "onSuccessSubtle": { "$value": "#14532D", "$type": "color" },
      "onWarningSubtle": { "$value": "#78350F", "$type": "color" },
      "onDangerSubtle": { "$value": "#7F1D1D", "$type": "color" },
      "onInfoSubtle": { "$value": "#1E3A8A", "$type": "color" }
    },
    "border": {
      "default": { "$value": "{color.neutral.200}", "$type": "color" },
      "strong": { "$value": "{color.neutral.300}", "$type": "color" },
      "focus": { "$value": "{color.brand.primary}", "$type": "color" },
      "onSidebar": { "$value": "#26334D", "$type": "color" }
    }
  },
  "gradient": {
    "hero": {
      "$type": "gradient",
      "$value": [
        { "color": "#0F172A", "position": 0 },
        { "color": "#312E81", "position": 0.6 },
        { "color": "#4F46E5", "position": 1 }
      ]
    }
  },
  "typography": {
    "fontFamily": {
      "heading": { "$value": ["Plus Jakarta Sans", "Inter", "system-ui", "-apple-system", "Segoe UI", "sans-serif"], "$type": "fontFamily" },
      "body": { "$value": ["Inter", "system-ui", "-apple-system", "Segoe UI", "sans-serif"], "$type": "fontFamily" },
      "mono": { "$value": ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "Menlo", "monospace"], "$type": "fontFamily" }
    },
    "fontSize": {
      "xs": { "$value": "12px", "$type": "dimension" },
      "sm": { "$value": "14px", "$type": "dimension" },
      "md": { "$value": "16px", "$type": "dimension" },
      "lg": { "$value": "18px", "$type": "dimension" },
      "xl": { "$value": "22px", "$type": "dimension" },
      "2xl": { "$value": "28px", "$type": "dimension" },
      "3xl": { "$value": "40px", "$type": "dimension" }
    },
    "fontWeight": {
      "regular": { "$value": 400, "$type": "fontWeight" },
      "medium": { "$value": 500, "$type": "fontWeight" },
      "semibold": { "$value": 600, "$type": "fontWeight" },
      "bold": { "$value": 700, "$type": "fontWeight" }
    },
    "lineHeight": {
      "tight": { "$value": 1.15, "$type": "number" },
      "snug": { "$value": 1.3, "$type": "number" },
      "normal": { "$value": 1.55, "$type": "number" }
    },
    "display": {
      "$type": "typography",
      "$value": { "fontFamily": "{typography.fontFamily.heading}", "fontSize": "{typography.fontSize.3xl}", "fontWeight": "{typography.fontWeight.bold}", "lineHeight": "{typography.lineHeight.tight}", "letterSpacing": "-0.02em" }
    },
    "h1": {
      "$type": "typography",
      "$value": { "fontFamily": "{typography.fontFamily.heading}", "fontSize": "{typography.fontSize.2xl}", "fontWeight": "{typography.fontWeight.bold}", "lineHeight": "{typography.lineHeight.tight}", "letterSpacing": "-0.01em" }
    },
    "h2": {
      "$type": "typography",
      "$value": { "fontFamily": "{typography.fontFamily.heading}", "fontSize": "{typography.fontSize.xl}", "fontWeight": "{typography.fontWeight.semibold}", "lineHeight": "{typography.lineHeight.snug}", "letterSpacing": "0em" }
    },
    "h3": {
      "$type": "typography",
      "$value": { "fontFamily": "{typography.fontFamily.heading}", "fontSize": "{typography.fontSize.lg}", "fontWeight": "{typography.fontWeight.semibold}", "lineHeight": "{typography.lineHeight.snug}", "letterSpacing": "0em" }
    },
    "body": {
      "$type": "typography",
      "$value": { "fontFamily": "{typography.fontFamily.body}", "fontSize": "{typography.fontSize.md}", "fontWeight": "{typography.fontWeight.regular}", "lineHeight": "{typography.lineHeight.normal}", "letterSpacing": "0em" }
    },
    "bodySmall": {
      "$type": "typography",
      "$value": { "fontFamily": "{typography.fontFamily.body}", "fontSize": "{typography.fontSize.sm}", "fontWeight": "{typography.fontWeight.regular}", "lineHeight": "{typography.lineHeight.normal}", "letterSpacing": "0em" }
    },
    "caption": {
      "$type": "typography",
      "$value": { "fontFamily": "{typography.fontFamily.body}", "fontSize": "{typography.fontSize.xs}", "fontWeight": "{typography.fontWeight.medium}", "lineHeight": "{typography.lineHeight.snug}", "letterSpacing": "0.04em" }
    },
    "code": {
      "$type": "typography",
      "$value": { "fontFamily": "{typography.fontFamily.mono}", "fontSize": "{typography.fontSize.sm}", "fontWeight": "{typography.fontWeight.regular}", "lineHeight": "{typography.lineHeight.normal}", "letterSpacing": "0em" }
    }
  },
  "spacing": {
    "1": { "$value": "4px", "$type": "dimension" },
    "2": { "$value": "8px", "$type": "dimension" },
    "3": { "$value": "12px", "$type": "dimension" },
    "4": { "$value": "16px", "$type": "dimension" },
    "5": { "$value": "20px", "$type": "dimension" },
    "6": { "$value": "24px", "$type": "dimension" },
    "8": { "$value": "32px", "$type": "dimension" },
    "10": { "$value": "40px", "$type": "dimension" },
    "12": { "$value": "48px", "$type": "dimension" }
  },
  "layout": {
    "contentMaxWidth": { "$value": "920px", "$type": "dimension" },
    "sidebarWidth": { "$value": "320px", "$type": "dimension" }
  },
  "radius": {
    "sm": { "$value": "6px", "$type": "dimension" },
    "md": { "$value": "10px", "$type": "dimension" },
    "lg": { "$value": "16px", "$type": "dimension" },
    "pill": { "$value": "999px", "$type": "dimension" }
  },
  "shadow": {
    "card": {
      "$type": "shadow",
      "$value": { "color": "#0F172A14", "offsetX": "0px", "offsetY": "2px", "blur": "8px", "spread": "0px" }
    },
    "raised": {
      "$type": "shadow",
      "$value": { "color": "#0F172A26", "offsetX": "0px", "offsetY": "8px", "blur": "24px", "spread": "-4px" }
    },
    "glow": {
      "$type": "shadow",
      "$value": { "color": "#4F46E559", "offsetX": "0px", "offsetY": "0px", "blur": "0px", "spread": "3px" }
    }
  },
  "duration": {
    "fast": { "$value": "120ms", "$type": "duration" },
    "base": { "$value": "200ms", "$type": "duration" }
  },
  "breakpoint": {
    "sm": { "$value": "640px", "$type": "dimension" },
    "md": { "$value": "768px", "$type": "dimension" },
    "lg": { "$value": "1024px", "$type": "dimension" },
    "xl": { "$value": "1280px", "$type": "dimension" }
  }
}
"""

TOKENS = json.loads(TOKENS_JSON)
_REF = re.compile(r"^\{([^}]+)\}$")


def _lookup(path: str):
    node = TOKENS
    for part in path.split("."):
        node = node[part]
    return node["$value"]


def _resolve(value):
    """Resolve ``{a.b.c}`` references; JSON lists become tuples (as the constants)."""
    if isinstance(value, str):
        match = _REF.match(value)
        return _resolve(_lookup(match.group(1))) if match else value
    if isinstance(value, list):
        return tuple(_resolve(v) for v in value)
    if isinstance(value, dict):
        return {k: _resolve(v) for k, v in value.items()}
    return value


def _group(path: str) -> dict:
    node = TOKENS
    for part in path.split("."):
        node = node[part]
    return {key: _resolve(token["$value"]) for key, token in node.items()}


def _shadow_css(token: dict) -> str:
    return " ".join(token[k] for k in ("offsetX", "offsetY", "blur", "spread", "color"))


@pytest.fixture
def theme():
    from govassist.ui import theme

    return theme


@pytest.fixture
def components():
    from govassist.ui import components

    return components


# --- (a) every token group the UI spec uses is exposed --------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "BRAND",
        "NEUTRAL",
        "SURFACE",
        "TEXT",
        "SEMANTIC",
        "BORDER",
        "GRADIENT_HERO",
        "GRADIENT_HERO_STOPS",
        "RADIUS",
        "SHADOW",
        "SPACING",
        "LAYOUT",
        "FONT_FAMILY",
        "FONT_SIZE",
        "FONT_WEIGHT",
        "LINE_HEIGHT",
        "TYPOGRAPHY",
        "DURATION",
        "BREAKPOINT",
    ],
)
def test_theme_exposes_token_group(theme, name):
    assert getattr(theme, name)


@pytest.mark.parametrize("kind", ["success", "warning", "danger", "info"])
def test_semantic_subtle_and_on_subtle_pairs(theme, kind):
    on_key = f"on{kind.capitalize()}Subtle"
    assert theme.SEMANTIC[f"{kind}Subtle"] == _resolve(TOKENS["color"]["semantic"][f"{kind}Subtle"]["$value"])
    assert theme.TEXT[on_key] == _resolve(TOKENS["color"]["text"][on_key]["$value"])


# --- (b) each constant matches the tokens JSON ----------------------------------------


@pytest.mark.parametrize(
    "path, attr",
    [
        ("color.brand", "BRAND"),
        ("color.neutral", "NEUTRAL"),
        ("color.semantic", "SEMANTIC"),
        ("color.surface", "SURFACE"),
        ("color.text", "TEXT"),
        ("color.border", "BORDER"),
        ("typography.fontFamily", "FONT_FAMILY"),
        ("typography.fontSize", "FONT_SIZE"),
        ("typography.fontWeight", "FONT_WEIGHT"),
        ("typography.lineHeight", "LINE_HEIGHT"),
        ("spacing", "SPACING"),
        ("layout", "LAYOUT"),
        ("radius", "RADIUS"),
        ("duration", "DURATION"),
        ("breakpoint", "BREAKPOINT"),
    ],
)
def test_constants_match_tokens(theme, path, attr):
    assert getattr(theme, attr) == _group(path)


def test_typography_composites_match_tokens(theme):
    expected = {
        name: _resolve(TOKENS["typography"][name]["$value"])
        for name in ("display", "h1", "h2", "h3", "body", "bodySmall", "caption", "code")
    }
    assert expected == theme.TYPOGRAPHY


def test_shadows_are_css_from_tokens(theme):
    expected = {name: _shadow_css(token["$value"]) for name, token in TOKENS["shadow"].items()}
    assert expected == theme.SHADOW


def test_hero_gradient_from_tokens(theme):
    stops = [(s["color"], s["position"]) for s in TOKENS["gradient"]["hero"]["$value"]]
    assert list(theme.GRADIENT_HERO_STOPS) == stops
    assert theme.GRADIENT_HERO.startswith("linear-gradient(")
    for color, position in stops:
        assert f"{color} {round(position * 100)}%" in theme.GRADIENT_HERO


def test_font_stack_quotes_names_with_spaces(theme):
    stack = theme.font_stack(("Plus Jakarta Sans", "system-ui", "sans-serif"))
    assert stack == '"Plus Jakarta Sans", system-ui, sans-serif'


# --- (c) config.toml parses and maps the tokens ---------------------------------------


def _config_theme() -> dict:
    with CONFIG_TOML.open("rb") as fh:
        return tomllib.load(fh)["theme"]


def test_config_toml_primary_color_is_brand_primary():
    assert _config_theme()["primaryColor"] == _lookup("color.brand.primary")


def test_config_toml_maps_surface_and_text_tokens():
    cfg = _config_theme()
    assert cfg["base"] == "light"
    assert cfg["backgroundColor"] == _resolve("{color.surface.page}")
    assert cfg["secondaryBackgroundColor"] == _resolve("{color.surface.muted}")
    assert cfg["textColor"] == _resolve("{color.text.primary}")


def test_config_toml_fonts_are_system_fallbacks_without_urls():
    cfg = _config_theme()
    for key in ("font", "headingFont", "codeFont"):
        assert "http" not in cfg[key]
        assert ":" not in cfg[key]  # "<name>:<url>" is how Streamlit fetches a web font
    assert cfg["font"].endswith("sans-serif")
    assert cfg["headingFont"].endswith("sans-serif")
    assert cfg["codeFont"].endswith("monospace")


def test_config_toml_sidebar_uses_sidebar_tokens():
    sidebar = _config_theme()["sidebar"]
    assert sidebar["backgroundColor"] == _resolve("{color.surface.sidebar}")
    assert sidebar["secondaryBackgroundColor"] == _resolve("{color.surface.sidebarRaised}")
    assert sidebar["textColor"] == _resolve("{color.text.onSidebar}")
    assert sidebar["borderColor"] == _resolve("{color.border.onSidebar}")


# --- (d) the injected CSS: one block, every styled part, no external URL --------------


def test_css_has_no_external_url_or_import(theme):
    css = theme.css()
    assert "http" not in css
    assert "@import" not in css
    assert "url(" not in css
    assert "@font-face" not in css


def test_css_styles_sidebar_and_layout(theme):
    css = theme.css()
    assert 'section[data-testid="stSidebar"]' in css
    assert theme.SURFACE["sidebar"] in css
    assert theme.TEXT["onSidebar"] in css
    assert theme.LAYOUT["sidebarWidth"] in css
    assert theme.LAYOUT["contentMaxWidth"] in css


def test_css_styles_hero_card_and_user_bubble(theme):
    css = theme.css()
    assert ".ga-hero" in css and theme.GRADIENT_HERO in css and theme.RADIUS["lg"] in css
    assert ".ga-card" in css and theme.SHADOW["card"] in css
    assert "stChatMessageAvatarUser" in css and theme.SURFACE["userBubble"] in css


def test_css_chat_input_focus_uses_focus_border_and_glow(theme):
    css = theme.css()
    focus_rule = re.search(r'\[data-testid="stChatInput"\][^{]*:focus-within\s*\{([^}]*)\}', css)
    assert focus_rule, "chat input focus rule missing"
    assert theme.BORDER["focus"] in focus_rule.group(1)
    assert theme.SHADOW["glow"] in focus_rule.group(1)


@pytest.mark.parametrize("kind", ["warning", "danger", "info", "success"])
def test_css_callout_variants_use_subtle_pairs(theme, kind):
    css = theme.css()
    rule = re.search(rf"\.ga-callout--{kind}\s*\{{([^}}]*)\}}", css)
    assert rule, f"callout {kind} rule missing"
    assert theme.SEMANTIC[f"{kind}Subtle"] in rule.group(1)
    assert theme.TEXT[f"on{kind.capitalize()}Subtle"] in rule.group(1)


@pytest.mark.parametrize("doc_type, kind", [("adr", "info"), ("runbook", "warning"), ("policy", "success")])
def test_css_source_chip_tints_by_doc_type(theme, doc_type, kind):
    css = theme.css()
    rule = re.search(rf"\.ga-chip--{doc_type}\s*\{{([^}}]*)\}}", css)
    assert rule, f"chip {doc_type} rule missing"
    assert theme.SEMANTIC[f"{kind}Subtle"] in rule.group(1)
    assert theme.TEXT[f"on{kind.capitalize()}Subtle"] in rule.group(1)


@pytest.mark.parametrize("status, kind", [("pass", "success"), ("fail", "danger")])
def test_css_verdict_badges(theme, status, kind):
    css = theme.css()
    rule = re.search(rf"\.ga-badge--{status}\s*\{{([^}}]*)\}}", css)
    assert rule, f"badge {status} rule missing"
    assert theme.SEMANTIC[f"{kind}Subtle"] in rule.group(1)
    assert theme.TEXT[f"on{kind.capitalize()}Subtle"] in rule.group(1)


@pytest.mark.parametrize(
    "state, color_path",
    [
        ("pending", "color.neutral.400"),
        ("running", "color.brand.accent"),
        ("done", "color.semantic.success"),
        ("retry", "color.semantic.warning"),
        ("failed", "color.semantic.danger"),
    ],
)
def test_css_step_timeline_row_states(theme, state, color_path):
    css = theme.css()
    rule = re.search(rf"\.ga-step--{state}\s*\{{([^}}]*)\}}", css)
    assert rule, f"step {state} rule missing"
    assert _lookup(color_path) in rule.group(1)


def test_css_reduced_motion_disables_pulse(theme):
    css = theme.css()
    block = re.search(r"@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{(.*?)\}\s*\}", css, re.S)
    assert block, "prefers-reduced-motion block missing"
    assert ".ga-pulse" in block.group(1)
    assert "animation: none" in block.group(1)


def test_inject_css_emits_one_unsafe_markdown_block(theme, monkeypatch):
    calls = []
    monkeypatch.setattr(theme.st, "markdown", lambda body, **kw: calls.append((body, kw)))
    theme.inject_css()
    assert len(calls) == 1
    body, kwargs = calls[0]
    assert kwargs.get("unsafe_allow_html") is True
    assert body.startswith("<style>") and body.endswith("</style>")
    assert theme.css() in body


# --- (e) render helpers: icon plus text, never colour alone ---------------------------


@pytest.mark.parametrize("status, label, icon", [("fail", "FAIL", "✕"), ("pass", "PASS", "✓")])
def test_verdict_badge_has_icon_text_and_class(components, status, label, icon):
    html = components.verdict_badge(status)
    assert f"ga-badge--{status}" in html
    assert label in html
    assert icon in html
    assert 'class="ga-icon"' in html


def test_verdict_badge_accepts_any_case(components):
    assert components.verdict_badge("FAIL") == components.verdict_badge("fail")


def test_verdict_badge_rejects_unknown_status(components):
    with pytest.raises(ValueError, match="status"):
        components.verdict_badge("maybe")


@pytest.mark.parametrize("doc_type, label", [("adr", "ADR"), ("runbook", "Runbook"), ("policy", "Policy")])
def test_source_chip_shows_file_section_type_and_tint(components, doc_type, label):
    html = components.source_chip("data-residency-policy.md", "3. Customer data", doc_type)
    assert f"ga-chip--{doc_type}" in html
    assert "data-residency-policy.md" in html
    assert "3. Customer data" in html
    assert label in html
    assert 'class="ga-icon"' in html
    assert 'title="data-residency-policy.md"' in html


def test_source_chip_unknown_doc_type_is_untinted(components):
    html = components.source_chip("notes.md", "Intro", "other")
    assert "ga-chip--" not in html
    assert "notes.md" in html and "Intro" in html


def test_source_chip_escapes_html(components):
    html = components.source_chip("a<b>.md", "<script>x</script>", "policy")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "a&lt;b&gt;.md" in html


@pytest.mark.parametrize("kind", ["warning", "danger", "info", "success"])
def test_callout_has_icon_text_and_class(components, kind):
    html = components.callout(kind, "Could not answer: sub-task 2")
    assert f"ga-callout--{kind}" in html
    assert "Could not answer: sub-task 2" in html
    assert 'class="ga-icon"' in html


def test_callout_escapes_text(components):
    html = components.callout("danger", "<b>boom</b>")
    assert "<b>" not in html and "&lt;b&gt;boom&lt;/b&gt;" in html


def test_callout_rejects_unknown_kind(components):
    with pytest.raises(ValueError, match="kind"):
        components.callout("loud", "text")


def test_every_helper_class_is_styled(theme, components):
    css = theme.css()
    html = "".join(
        [components.verdict_badge("pass"), components.verdict_badge("fail")]
        + [components.source_chip("f.md", "s", d) for d in ("adr", "runbook", "policy")]
        + [components.callout(k, "t") for k in ("warning", "danger", "info", "success")]
    )
    for cls in sorted(set(re.findall(r'class="([^"]+)"', html))):
        for name in cls.split():
            assert f".{name}" in css, f"class {name} is not styled"
