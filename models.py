"""Exact native model IDs and optional CLI effort flags for Antigravity."""

from __future__ import annotations

import os

# Compatibility exports used by client.py; neither invents account models.
_FALLBACK_MODELS: tuple[str, ...] = ()
_MODEL_ALIASES: dict[str, str] = {}

# Official agy --effort vocabulary, not a model availability table.
_CLI_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def model_effort(model: str | None) -> str | None:
    """Recognize a native effort suffix without changing the inference ID."""
    suffix = (model or "").rpartition("-")[2]
    return suffix if suffix in _CLI_EFFORTS else None


def supports_effort_flag(model: str | None) -> bool:
    """Only manual suffixless Gemini requests accept the separate CLI flag."""
    return bool(model and model.startswith("gemini-") and not model_effort(model))


def variant_families() -> tuple[str, ...]:
    """Opt-in model families shown as ONE model whose effort picks the native variant.

    ``ANTIGRAVITY_VARIANT_FAMILIES=gemini-4-hydrogen`` (comma-separated) makes the picker list
    ``gemini-4-hydrogen`` instead of its ``-low/-medium/-high/-xhigh`` variants, and the reasoning
    effort selector chooses which native variant is called. Unset = upstream behaviour.
    """
    raw = os.environ.get("ANTIGRAVITY_VARIANT_FAMILIES", "")
    return tuple(f.strip() for f in raw.split(",") if f.strip())


# Efforts a collapsed family offers; agy's "max" has no native variant and maps to xhigh.
_FAMILY_EFFORTS = ("low", "medium", "high", "xhigh")
_FAMILY_DEFAULT_EFFORT = "medium"


def is_variant_family(model: str | None) -> bool:
    return bool(model) and model in variant_families()


def family_variant(model: str, effort: str | None) -> str:
    """``gemini-4-hydrogen`` + ``high`` -> ``gemini-4-hydrogen-high``."""
    value = _normalize_effort(effort) or _FAMILY_DEFAULT_EFFORT
    if value == "max":
        value = "xhigh"
    return f"{model}-{value}"


def collapse_variants(models: list[str]) -> list[str]:
    """Replace each opted-in family's native variants with the single family ID (first position)."""
    families = variant_families()
    if not families:
        return models
    out: list[str] = []
    for m in models:
        base, _, suffix = m.rpartition("-")
        if base in families and suffix in _CLI_EFFORTS:
            if base not in out:
                out.append(base)
        elif m not in out:
            out.append(m)
    return out


def _normalize_effort(effort: str | None) -> str | None:
    if not effort:
        return None
    value = str(effort).strip().lower()
    if value in ("none", "off", "minimal"):
        return "low"
    return value if value in _CLI_EFFORTS else None


def resolve_model_and_effort(
    model: str | None,
    reasoning_effort: str | None = None,
) -> tuple[str, str | None]:
    """Pass selected IDs verbatim; native variants own their effort.

    Manual suffixless Gemini requests may use agy's --effort vocabulary.
    No generated IDs, aliases, inherited config or implicit model/effort defaults.
    An omitted model lets the official CLI choose its own default.
    """
    selected = model or ""
    if is_variant_family(selected):
        # Opted-in family: the effort picks the native variant; no separate --effort flag.
        return family_variant(selected, reasoning_effort), None
    effort = _normalize_effort(reasoning_effort) if supports_effort_flag(selected) else None
    return selected, effort
