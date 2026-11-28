"""The assistant's model table: providers, models, reasoning effort, processing tiers.

The table itself is aei-models' models.toml (AEILabs/aei-models, pinned in
backend/requirements.txt), the one file AGUI and the seven platforms read, with the reasons
for each entry beside it: change a model there, not here. This module adds the env
overrides and the validation; /api/assistant/meta serves it to the panel and the chat
endpoint validates a request against it.
"""

from __future__ import annotations

import logging
from typing import Any, NamedTuple

import aei_models

from .. import config

log = logging.getLogger("infrarisk.assistant")

# In display order. The default is aei-models' `platform` role unless an env override
# (config.ASSISTANT_MODEL_ENV) names another model of the same list. A model that is not
# in the list (an old ID in an env file or a saved choice) is never used.
PROVIDERS: dict[str, dict[str, Any]] = {
    pid: {"label": p["label"], "models": p["models"], "default": p["roles"]["platform"]}
    for pid, p in aei_models.providers().items()
}

# The reasoning levels a request may pick, by provider ("*") with per-model exceptions ([]
# means no effort control); what a model runs at when no level is sent (the vendor's API
# default); the processing tiers (flex is half price, best-effort and slower). All from
# aei-models.
EFFORT_LEVELS: dict[str, dict[str, list[str]]] = aei_models.effort_levels()
EFFORT_API_DEFAULT: dict[str, str] = aei_models.effort_api_default()
SERVICE_TIERS: dict[str, list[str]] = aei_models.service_tiers()
# Models whose default level is SENT when the request picks none: aei-models' `platform`
# effort (GPT-6 Luna at high). For every other model "Default" sends nothing.
EFFORT_SENT: dict[str, str] = {
    m: roles["platform"] for m, roles in aei_models.effort().items() if "platform" in roles
}


def keys() -> dict[str, bool]:
    """Which providers are usable: an API key is set (Gemini: what its backend needs,
    config.gemini_configured()). Availability only, never a key."""
    return {
        "anthropic": bool(config.ANTHROPIC_API_KEY),
        "gemini": config.gemini_configured(),
        "openai": bool(config.OPENAI_API_KEY),
    }


def default_provider() -> str | None:
    """ASSISTANT_DEFAULT_PROVIDER if keyed, else the first keyed of anthropic, gemini, openai."""
    avail = [pid for pid in PROVIDERS if keys().get(pid)]
    if config.ASSISTANT_DEFAULT_PROVIDER in avail:
        return config.ASSISTANT_DEFAULT_PROVIDER
    return avail[0] if avail else None


_MODEL_VAR = {"anthropic": "ANTHROPIC_MODEL", "gemini": "GEMINI_MODEL", "openai": "OPENAI_MODEL"}
_warned: set[tuple[str, str]] = set()


def default_model(provider: str) -> str:
    """The model a provider opens on: its *_MODEL variable if that names one of the
    provider's models in the table, else the table's default. Any other value is ignored,
    with one logged warning per (variable, value)."""
    spec = PROVIDERS[provider]
    override = config.ASSISTANT_MODEL_ENV.get(provider, "")
    if not override:
        return spec["default"]
    if override in spec["models"]:
        return override
    var = _MODEL_VAR[provider]
    if (var, override) not in _warned:
        _warned.add((var, override))
        log.warning(
            "%s=%r is not one of %s's models (%s); using %s",
            var, override, spec["label"], ", ".join(spec["models"]), spec["default"],
        )
    return spec["default"]


def effort_levels(provider: str, model: str) -> list[str]:
    """The levels `model` of `provider` takes ([] for none)."""
    spec = EFFORT_LEVELS.get(provider, {})
    return list(spec.get(model, spec.get("*", [])))


def effort_default(provider: str, model: str) -> str | None:
    """The level shown as "Default (x)"; None when the model has no effort control."""
    if not effort_levels(provider, model):
        return None
    return (
        EFFORT_SENT.get(model)
        or EFFORT_API_DEFAULT.get(model)
        or EFFORT_API_DEFAULT.get(provider)
    )


def service_tiers(provider: str) -> list[str]:
    return list(SERVICE_TIERS.get(provider, ["standard"]))


def meta() -> dict[str, Any]:
    """The table for the panel (availability booleans only, never the keys)."""
    avail = keys()
    providers = [
        {
            "id": pid,
            "label": spec["label"],
            "available": avail.get(pid, False),
            "models": list(spec["models"]),
            "default_model": default_model(pid),
            "efforts": {m: effort_levels(pid, m) for m in spec["models"]},
            "effort_default": {m: effort_default(pid, m) for m in spec["models"]},
            "tiers": service_tiers(pid),
        }
        for pid, spec in PROVIDERS.items()
    ]
    return {
        "available": any(p["available"] for p in providers),
        "default_provider": default_provider(),
        "providers": providers,
    }


class Choice(NamedTuple):
    provider: str
    model: str
    effort: str | None  # the level to SEND; None sends nothing (the model's own default)
    service_tier: str  # "standard" | "flex"


def choose(
    provider: str | None,
    model: str | None,
    effort: str | None = None,
    service_tier: str | None = None,
) -> Choice:
    """Validate a request's choice against the table. A model the provider does not
    offer runs at the provider's default model, a level the model does not take is
    dropped (its default applies), flex on a provider without it runs standard. Raises
    ValueError for a missing or unavailable provider."""
    provider = provider or default_provider()
    if not provider:
        raise ValueError("no assistant provider configured")
    if provider not in PROVIDERS or not keys().get(provider):
        raise ValueError(f"provider {provider!r} is not available")
    if model not in PROVIDERS[provider]["models"]:
        fallback = default_model(provider)
        if model:  # a model that was named but is not on offer; none named is the normal case
            log.warning("chat: model %r is not offered for %s; using %s", model, provider, fallback)
        model = fallback
    level = effort if effort in effort_levels(provider, model) else None
    flex = service_tier == "flex" and "flex" in service_tiers(provider)
    return Choice(provider, model, level or EFFORT_SENT.get(model), "flex" if flex else "standard")
