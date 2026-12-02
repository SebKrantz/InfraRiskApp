"""The assistant's model table, /api/assistant/meta, request validation and the adapters'
effort / flex / backoff behaviour. No network: the SDK clients are replaced by fakes.

Run from backend/ with the repo's venv:  python -m unittest discover -s tests
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import aei_models  # noqa: E402
import httpx2  # noqa: E402  (the openai SDK's HTTP layer)
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from google.genai import errors as genai_errors  # noqa: E402
from google.genai import types  # noqa: E402
from openai import RateLimitError  # noqa: E402

from app import config  # noqa: E402
from app.api import assistant_api  # noqa: E402
from app.assistant import loop, models, schema  # noqa: E402
from app.assistant.providers import anthropic as anthropic_provider  # noqa: E402
from app.assistant.providers import gemini as gemini_provider  # noqa: E402
from app.assistant.providers import openai as openai_provider  # noqa: E402

ALL_KEYS = {"ANTHROPIC_API_KEY": "a", "GEMINI_API_KEY": "g", "OPENAI_API_KEY": "o"}


def with_keys(**keys: str):
    """Patch the three API keys (unnamed ones become empty). Gemini is pinned to its Developer
    API backend, where GEMINI_API_KEY decides, whatever backend/.env sets."""
    return mock.patch.multiple(
        config, **{k: keys.get(k, "") for k in ALL_KEYS}, GEMINI_BACKEND="developer",
        ASSISTANT_DEFAULT_PROVIDER="",
        ASSISTANT_MODEL_ENV={"anthropic": "", "gemini": "", "openai": ""},
    )


# The table is aei-models' models.toml: the tests take their models, levels and tiers from
# it, by role or property, and never write them out, so a change of the table breaks none.
TABLE = aei_models.providers()
TIERS = aei_models.service_tiers()
_LEVELS = aei_models.effort_levels()
_API_DEFAULT = aei_models.effort_api_default()
_SENT = {m: roles["platform"] for m, roles in aei_models.effort().items() if "platform" in roles}


def default(provider: str) -> str:
    """The model a provider opens on: aei-models' `platform` role."""
    return TABLE[provider]["roles"]["platform"]


def levels(provider: str, model: str) -> list[str]:
    """The levels aei-models gives `model`: its own entry, else its provider's "*"."""
    return _LEVELS[provider].get(model, _LEVELS[provider]["*"])


def sent(model: str) -> str | None:
    """What a Default sends for `model`: aei-models' `platform` effort, else nothing."""
    return _SENT.get(model)


def others(provider: str) -> list[str]:
    """The other providers' defaults: models `provider` never offers."""
    return [default(p) for p in TABLE if p != provider]


class ModelTable(unittest.TestCase):
    def test_models_defaults_and_order(self):
        """aei-models' providers in its order, each opening on its `platform` role."""
        self.assertEqual(list(models.PROVIDERS), list(TABLE))
        for pid, p in TABLE.items():
            self.assertEqual(models.PROVIDERS[pid],
                             {"label": p["label"], "models": p["models"], "default": default(pid)})

    def test_effort_levels_and_defaults(self):
        """A model's levels are its own entry, else its provider's "*". Its Default is the
        level sent for the `platform` role, else the API default (the model's own, else its
        provider's); a model without levels has none."""
        for provider, p in TABLE.items():
            for model in p["models"]:
                takes = levels(provider, model)
                api = _API_DEFAULT.get(model, _API_DEFAULT[provider])
                with self.subTest(model=model):
                    self.assertEqual(models.effort_levels(provider, model), takes)
                    self.assertEqual(models.effort_default(provider, model),
                                     (sent(model) or api) if takes else None)

    def test_tiers(self):
        for provider, tiers in TIERS.items():
            self.assertEqual(models.service_tiers(provider), tiers)

    def test_default_provider(self):
        with with_keys(**ALL_KEYS):
            self.assertEqual(models.default_provider(), "anthropic")
        with with_keys(GEMINI_API_KEY="g", OPENAI_API_KEY="o"):
            self.assertEqual(models.default_provider(), "gemini")
        with with_keys(OPENAI_API_KEY="o"):
            self.assertEqual(models.default_provider(), "openai")
        with with_keys():
            self.assertIsNone(models.default_provider())
        with with_keys(**ALL_KEYS), mock.patch.object(config, "ASSISTANT_DEFAULT_PROVIDER", "openai"):
            self.assertEqual(models.default_provider(), "openai")
        # an env default naming an unkeyed provider falls back to the first keyed one
        with with_keys(GEMINI_API_KEY="g"), mock.patch.object(
            config, "ASSISTANT_DEFAULT_PROVIDER", "openai"
        ):
            self.assertEqual(models.default_provider(), "gemini")

    def test_model_env_override_counts_only_inside_the_table(self):
        other = next((m for m in TABLE["gemini"]["models"] if m != default("gemini")), None)
        if other is None:
            self.skipTest("the table offers one Gemini model only")
        # another provider's model is ignored; another of the provider's own is honoured
        with mock.patch.object(
            config, "ASSISTANT_MODEL_ENV",
            {"anthropic": others("anthropic")[0], "gemini": other, "openai": others("openai")[0]},
        ):
            self.assertEqual(models.default_model("anthropic"), default("anthropic"))
            self.assertEqual(models.default_model("gemini"), other)
            self.assertEqual(models.default_model("openai"), default("openai"))

    def test_ignored_model_override_warns_once_per_variable_and_value(self):
        gemini = TABLE["gemini"]
        stray, another = others("gemini")[:2]   # other providers' models
        env = {"anthropic": "", "gemini": stray, "openai": ""}
        models._warned.clear()
        with mock.patch.object(config, "ASSISTANT_MODEL_ENV", env):
            with self.assertLogs("infrarisk.assistant", level="WARNING") as cm:
                for _ in range(3):  # /meta asks on every request: still one line
                    self.assertEqual(models.default_model("gemini"), default("gemini"))
            self.assertEqual(len(cm.records), 1)
            msg = cm.records[0].getMessage()
            self.assertIn(f"GEMINI_MODEL={stray!r} is not one of {gemini['label']}'s models", msg)
            self.assertIn(", ".join(gemini["models"]), msg)
            self.assertTrue(msg.endswith(f"using {default('gemini')}"))
            # another value is another line; a valid or empty override is silent
            env["gemini"] = another
            with self.assertLogs("infrarisk.assistant", level="WARNING") as cm:
                models.default_model("gemini")
            self.assertEqual(len(cm.records), 1)
            env["gemini"] = gemini["models"][-1]
            with self.assertNoLogs("infrarisk.assistant", level="WARNING"):
                self.assertEqual(models.default_model("gemini"), gemini["models"][-1])
                self.assertEqual(models.default_model("openai"), default("openai"))

    def test_choose_validates(self):
        with with_keys(**ALL_KEYS):
            # nothing asked: default provider and model, and the model's Default
            first = default("anthropic")
            self.assertEqual(models.choose(None, None),
                             ("anthropic", first, sent(first), "standard"))
            for provider, p in TABLE.items():
                flex = "flex" if "flex" in TIERS[provider] else "standard"
                for model in p["models"]:
                    with self.subTest(model=model):
                        # a level the model takes goes as chosen, with flex where the
                        # provider has it ...
                        for level in levels(provider, model):
                            self.assertEqual(models.choose(provider, model, level, "flex"),
                                             (provider, model, level, flex))
                        # ... a level it does not take (or an unknown one) is
                        # dropped: the model's Default is sent, or nothing
                        for level in ("minimal", "xhigh", "bogus", None):
                            if level not in levels(provider, model):
                                self.assertEqual(models.choose(provider, model, level),
                                                 (provider, model, sent(model), "standard"))
                # a model the provider does not offer (an old ID; here another provider's) runs at
                # the provider's default, with the level asked for if that one takes it
                d = default(provider)
                for stray in others(provider):
                    for level in ("high", None):
                        self.assertEqual(
                            models.choose(provider, stray, level),
                            (provider, d, level if level in levels(provider, d) else sent(d),
                             "standard"),
                        )
        with with_keys(**ALL_KEYS):
            # C: a named model outside the table: the default, with ONE warning line ...
            stray = others("gemini")[0]
            with self.assertLogs("infrarisk.assistant", level="WARNING") as cm:
                models.choose("gemini", stray)
            self.assertEqual(
                [r.getMessage() for r in cm.records],
                [f"chat: model {stray!r} is not offered for gemini; using {default('gemini')}"],
            )
            # ... and none when no model was named, or a listed one
            with self.assertNoLogs("infrarisk.assistant", level="WARNING"):
                models.choose("gemini", None)
                models.choose("gemini", "")
                for model in TABLE["gemini"]["models"]:
                    models.choose("gemini", model)
        with with_keys(GEMINI_API_KEY="g"):
            with self.assertRaises(ValueError):
                models.choose("anthropic", None)
            with self.assertRaises(ValueError):
                models.choose("nope", None)
        with with_keys():
            with self.assertRaises(ValueError):
                models.choose(None, None)


class MetaEndpoint(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(assistant_api.router, prefix="/api")
        self.client = TestClient(app)

    def test_meta_shape(self):
        with with_keys(ANTHROPIC_API_KEY="a", OPENAI_API_KEY="o"):
            data = self.client.get("/api/assistant/meta").json()
        self.assertTrue(data["available"])
        self.assertEqual(data["default_provider"], "anthropic")
        self.assertEqual([p["id"] for p in data["providers"]], ["anthropic", "gemini", "openai"])
        self.assertEqual(
            [p["available"] for p in data["providers"]], [True, False, True]
        )
        by_id = {p["id"]: p for p in data["providers"]}
        for pid, p in by_id.items():
            self.assertEqual(
                set(p), {"id", "label", "available", "models", "default_model", "efforts",
                         "effort_default", "tiers"},
            )
            self.assertEqual(set(p["efforts"]), set(p["models"]))
            self.assertEqual(set(p["effort_default"]), set(p["models"]))
            # aei-models' table, as served
            table = TABLE[pid]
            self.assertEqual((p["label"], p["models"], p["default_model"], p["tiers"]),
                             (table["label"], table["models"], default(pid), TIERS[pid]))
            self.assertEqual(p["efforts"], {m: levels(pid, m) for m in table["models"]})
            self.assertEqual(p["effort_default"],
                             {m: models.effort_default(pid, m) for m in table["models"]})
        self.assertNotIn('"a"', str(data))  # availability booleans only, never a key

    def test_no_key_hides_the_assistant(self):
        with with_keys():
            data = self.client.get("/api/assistant/meta").json()
        self.assertFalse(data["available"])
        self.assertIsNone(data["default_provider"])

    def test_chat_passes_the_validated_choice_to_the_loop(self):
        seen = {}

        def fake_run(conv, provider, model, **kw):
            seen.update(provider=provider, model=model, **kw)
            yield schema.sse("done", {"reason": "end_turn"})

        model = TABLE["openai"]["models"][-1]
        level = (levels("openai", model) or [None])[-1]
        tier = "flex" if "flex" in TIERS["openai"] else "standard"
        with with_keys(**ALL_KEYS), mock.patch.object(loop, "run", fake_run):
            res = self.client.post(
                "/api/assistant/chat",
                json={"message": "hi", "provider": "openai", "model": model,
                      "effort": level, "service_tier": "flex"},
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(
                (seen["provider"], seen["model"], seen["effort"], seen["service_tier"]),
                ("openai", model, level or sent(model), tier),
            )
            self.client.post("/api/assistant/chat", json={"message": "hi"})
            first = default("anthropic")
            self.assertEqual(
                (seen["provider"], seen["model"], seen["effort"], seen["service_tier"]),
                ("anthropic", first, sent(first), "standard"),
            )
            # an unkeyed provider is refused; so is a chat with no key at all
            gem = self.client.post(
                "/api/assistant/chat", json={"message": "hi", "provider": "unknown"}
            )
            self.assertEqual(gem.status_code, 422)
        with with_keys(ANTHROPIC_API_KEY="a"), mock.patch.object(loop, "run", fake_run):
            res = self.client.post("/api/assistant/chat", json={"message": "hi", "provider": "gemini"})
            self.assertEqual(res.status_code, 422)
        with with_keys():
            res = self.client.post("/api/assistant/chat", json={"message": "hi"})
            self.assertEqual(res.status_code, 503)


class AnthropicAdapter(unittest.TestCase):
    def _kwargs(self, **opts):
        captured = {}

        class Stream:
            def __enter__(self_inner):
                return self_inner

            def __exit__(self_inner, *a):
                return False

            def __iter__(self_inner):
                return iter(())

            def get_final_message(self_inner):
                return SimpleNamespace(
                    content=[], stop_reason="end_turn",
                    usage=SimpleNamespace(input_tokens=1, output_tokens=1),
                )

        def stream(**kw):
            captured.update(kw)
            return Stream()

        with mock.patch.object(config, "ANTHROPIC_API_KEY", "a"):
            prov = anthropic_provider.AnthropicProvider()
        prov.client = SimpleNamespace(messages=SimpleNamespace(stream=stream))
        list(prov.stream_turn("claude-opus-5-5", "sys", [], [], **opts))
        return captured

    def test_output_cap_is_agui_s(self):
        self.assertEqual(anthropic_provider.MAX_TOKENS, 32_000)
        self.assertEqual(self._kwargs()["max_tokens"], 32_000)

    def test_effort_goes_to_output_config(self):
        self.assertEqual(self._kwargs(effort="xhigh")["output_config"], {"effort": "xhigh"})

    def test_default_sends_nothing_and_flex_is_ignored(self):
        kw = self._kwargs(service_tier="flex")
        self.assertNotIn("output_config", kw)
        self.assertNotIn("service_tier", kw)


def _openai_event(kind, **kw):
    return SimpleNamespace(type=kind, **kw)


def _openai_final():
    return SimpleNamespace(
        output=[], usage=SimpleNamespace(input_tokens=3, output_tokens=4), incomplete_details=None
    )


class _OpenAIStream:
    def __init__(self, events):
        self.events = events

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter(self.events)


def _rate_limit(message="Resource Unavailable", body=None):
    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    return RateLimitError(
        message, response=httpx2.Response(429, request=request), body=body or {}
    )


class OpenAIAdapter(unittest.TestCase):
    def _provider(self, create):
        with mock.patch.object(config, "OPENAI_API_KEY", "o"):
            prov = openai_provider.OpenAIProvider()
        prov.client = SimpleNamespace(responses=SimpleNamespace(create=create))
        return prov

    def _run(self, create, **opts):
        """A turn of an OpenAI model with flex (not in aei-models' `no_flex`)."""
        model = next((m for m in TABLE["openai"]["models"]
                      if m not in aei_models.openai_no_flex()), None)
        if model is None:
            self.skipTest("the table has no OpenAI model with flex")
        prov = self._provider(create)
        slept: list[float] = []
        with mock.patch.object(openai_provider, "_sleep", slept.append):
            events = list(prov.stream_turn(model, "sys", [], [], **opts))
        return events, slept

    def _ok_stream(self):
        item = SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text")],
                               model_dump=lambda **kw: {"type": "message"})
        return _OpenAIStream([
            _openai_event("response.output_text.delta", delta="Hi"),
            _openai_event("response.output_item.done", output_index=0, item=item),
            _openai_event("response.completed", response=_openai_final()),
        ])

    def test_effort_and_standard_request(self):
        calls = []

        def create(**kw):
            calls.append(kw)
            return self._ok_stream()

        events, slept = self._run(create, effort="xhigh", service_tier="standard")
        kw = calls[0]
        self.assertEqual(kw["reasoning"], {"summary": "auto", "effort": "xhigh"})
        self.assertEqual(kw["max_output_tokens"], 64_000)
        self.assertNotIn("service_tier", kw)
        self.assertNotIn("timeout", kw)
        self.assertEqual(slept, [])
        self.assertIsInstance(events[0], schema.TextDelta)
        self.assertIsInstance(events[-1], schema.TurnEnd)

    def test_default_effort_sends_none(self):
        calls = []
        self._run(lambda **kw: calls.append(kw) or self._ok_stream())
        self.assertEqual(calls[0]["reasoning"], {"summary": "auto"})
        self.assertEqual(calls[0]["max_output_tokens"], 32_000)

    def test_flex_request(self):
        calls = []
        self._run(lambda **kw: calls.append(kw) or self._ok_stream(), service_tier="flex")
        self.assertEqual(calls[0]["service_tier"], "flex")
        self.assertEqual(calls[0]["timeout"], 900.0)

    def test_a_model_without_flex_is_sent_at_standard(self):
        """A model in aei-models' `no_flex` (OpenAI answers its service_tier=flex with a 400):
        a flex chat sends it at the standard tier."""
        no_flex = sorted(aei_models.openai_no_flex())
        if not no_flex:
            self.skipTest("the table has no OpenAI model without flex")
        for model in no_flex:
            calls = []
            prov = self._provider(lambda **kw: calls.append(kw) or self._ok_stream())
            with self.subTest(model=model), \
                    self.assertLogs("infrarisk.assistant", level="WARNING") as cm:
                list(prov.stream_turn(model, "sys", [], [], service_tier="flex"))
            self.assertEqual(calls[0]["model"], model)
            self.assertNotIn("service_tier", calls[0])
            self.assertNotIn("timeout", calls[0])
            self.assertIn("standard tier", cm.output[0])

    def test_flex_capacity_backs_off_then_succeeds_at_flex(self):
        calls = []

        def create(**kw):
            calls.append(kw)
            if len(calls) <= 2:
                raise _rate_limit()
            return self._ok_stream()

        _, slept = self._run(create, service_tier="flex")
        self.assertEqual(slept, [2.0, 4.0])
        self.assertEqual(calls[-1]["service_tier"], "flex")

    def test_flex_capacity_exhausted_falls_back_to_standard(self):
        calls = []

        def create(**kw):
            calls.append(kw)
            if "service_tier" in kw:
                raise _rate_limit()
            return self._ok_stream()

        _, slept = self._run(create, service_tier="flex")
        self.assertEqual(slept, [2.0, 4.0, 8.0, 16.0])
        self.assertEqual(len(calls), 6)  # 5 flex attempts, one standard
        self.assertNotIn("service_tier", calls[-1])
        self.assertNotIn("timeout", calls[-1])

    def test_quota_and_rate_waits_are_not_flex_capacity(self):
        quota = _rate_limit("You exceeded your current quota",
                            {"type": "insufficient_quota", "code": "insufficient_quota"})
        wait = _rate_limit("Rate limit reached. Please try again in 20s.")
        for exc in (quota, wait):
            calls = []

            def create(exc=exc, calls=calls, **kw):
                calls.append(kw)
                raise exc

            with self.assertRaises(RateLimitError):
                self._run(create, service_tier="flex")
            self.assertEqual(len(calls), 1)

    def test_standard_request_never_backs_off(self):
        def create(**kw):
            raise _rate_limit()

        with self.assertRaises(RateLimitError):
            self._run(create)

    def test_input_items_and_tool_defs(self):
        history = [
            {"role": "user", "parts": [{"type": "text", "text": "q"}]},
            {"role": "assistant", "parts": [
                {"type": "text", "text": "a"},
                {"type": "tool_call", "id": "c1", "name": "t", "args": {"x": 1}}]},
            {"role": "user", "parts": [
                {"type": "tool_result", "id": "c1", "name": "t", "ok": False, "content": {"e": 1}}]},
        ]
        items = openai_provider._input(history)
        self.assertEqual(items[0], {"role": "user", "content": [{"type": "input_text", "text": "q"}]})
        self.assertEqual(items[1], {"role": "assistant", "content": "a"})
        self.assertEqual(items[2]["type"], "function_call")
        self.assertEqual(items[2]["arguments"], '{"x": 1}')
        self.assertEqual(items[3]["output"], '[tool error] {"e": 1}')


class GeminiAdapter(unittest.TestCase):
    def _provider(self, generate):
        with mock.patch.multiple(config, GEMINI_API_KEY="g", GEMINI_BACKEND="developer"):
            prov = gemini_provider.GeminiProvider()
        prov.client = SimpleNamespace(models=SimpleNamespace(generate_content_stream=generate))
        return prov

    def _chunk(self):
        return SimpleNamespace(
            usage_metadata=None,
            candidates=[SimpleNamespace(
                finish_reason=None,
                content=SimpleNamespace(parts=[SimpleNamespace(
                    text="Hi", thought=False, function_call=None)]),
            )],
        )

    def _run(self, generate, **opts):
        prov = self._provider(generate)
        slept: list[float] = []
        with mock.patch.object(gemini_provider, "_sleep", slept.append), \
                mock.patch.object(config, "GEMINI_BACKEND", "developer"):
            events = list(prov.stream_turn("gemini-3.8-flash", "sys", [], [], **opts))
        return events, slept

    def test_effort_is_a_thinking_level_and_default_sends_none(self):
        cfgs = []

        def generate(model, contents, config):
            cfgs.append(config)
            return iter([self._chunk()])

        self._run(generate, effort="minimal")
        self.assertEqual(cfgs[0].thinking_config.thinking_level, types.ThinkingLevel.MINIMAL)
        self.assertIsNone(cfgs[0].service_tier)
        self.assertIsNone(cfgs[0].http_options)
        self._run(generate)
        self.assertIsNone(cfgs[1].thinking_config)

    def test_the_default_model_thinks_only_at_the_level_chosen_and_never_returns_thoughts(self):
        cfgs = []

        def generate(model, contents, config):
            cfgs.append(config)
            return iter([self._chunk()])

        prov = self._provider(generate)
        with mock.patch.object(config, "GEMINI_BACKEND", "developer"):
            list(prov.stream_turn(default("gemini"), "sys", [], []))
            list(prov.stream_turn(default("gemini"), "sys", [], [], effort="medium"))
        self.assertIsNone(cfgs[0].thinking_config)   # nothing sent: the model's own default
        self.assertEqual(cfgs[1].thinking_config.thinking_level, types.ThinkingLevel.MEDIUM)
        self.assertIsNone(cfgs[1].thinking_config.include_thoughts)

    def test_flex_config(self):
        cfgs = []

        def generate(model, contents, config):
            cfgs.append(config)
            return iter([self._chunk()])

        events, slept = self._run(generate, service_tier="flex")
        self.assertEqual(cfgs[0].service_tier, types.ServiceTier.FLEX)
        self.assertEqual(cfgs[0].http_options.timeout, 900_000)
        self.assertEqual(slept, [])
        self.assertIsInstance(events[0], schema.TextDelta)

    def _refusing(self, code):
        def stream():
            raise genai_errors.APIError(code, {"error": {"message": "overloaded"}})
            yield  # pragma: no cover

        return stream()

    def test_flex_capacity_backs_off_then_falls_back_to_standard(self):
        for code in (503, 429):
            cfgs = []

            def generate(model, contents, config, code=code, cfgs=cfgs):
                cfgs.append(config)
                if config.service_tier == types.ServiceTier.FLEX:
                    return self._refusing(code)
                return iter([self._chunk()])

            events, slept = self._run(generate, service_tier="flex")
            self.assertEqual(slept, [2.0, 4.0, 8.0, 16.0])
            self.assertEqual(len(cfgs), 6)
            self.assertIsNone(cfgs[-1].service_tier)
            self.assertIsNone(cfgs[-1].http_options)
            self.assertIsInstance(events[0], schema.TextDelta)

    def test_standard_errors_and_other_codes_are_raised(self):
        def standard(model, contents, config):
            return self._refusing(503)

        with self.assertRaises(genai_errors.APIError):
            self._run(standard)

        def flex_bad_request(model, contents, config):
            return self._refusing(400)

        with self.assertRaises(genai_errors.APIError):
            self._run(flex_bad_request, service_tier="flex")


class LoopHandsOverTheChoice(unittest.TestCase):
    def test_stream_turn_receives_effort_and_tier(self):
        seen = {}

        class Fake:
            def stream_turn(self, model, system, messages, tools, effort=None, service_tier=None):
                seen.update(model=model, effort=effort, service_tier=service_tier)
                yield schema.TextDelta("ok")
                yield schema.TurnEnd(stop_reason="end_turn")

        conv = SimpleNamespace(
            id="c", messages=[], pending_calls=[], buffered_results=[], events=[], provider=None,
            model=None,
        )
        with mock.patch.object(loop, "get_provider", lambda name: Fake()):
            out = "".join(loop.run(conv, "gemini", "gemini-3.8-flash", user_message="hi",
                                   effort="low", service_tier="flex"))
        self.assertEqual(seen, {"model": "gemini-3.8-flash", "effort": "low", "service_tier": "flex"})
        self.assertIn('"effort": "low"', out)
        self.assertIn('"service_tier": "flex"', out)

    def test_exhausted_quota_is_not_retried(self):
        self.assertFalse(loop._is_transient(RuntimeError("Error code: 429 - insufficient_quota")))
        self.assertTrue(loop._is_transient(RuntimeError("Error code: 429 - rate limit")))


class KeepAlive(unittest.TestCase):
    """F: the SSE stream is not silent while the provider is (flex backoff, long thinking)."""

    def _run(self, provider):
        conv = SimpleNamespace(
            id="c", messages=[], pending_calls=[], buffered_results=[], events=[], provider=None,
            model=None,
        )
        with mock.patch.object(loop, "PING_EVERY", 0.05), mock.patch.object(
            loop, "get_provider", lambda name: provider
        ), mock.patch.object(loop, "RETRY_BACKOFF_S", (0.0,)):
            return list(loop.run(conv, "openai", "gpt-6-luna", user_message="hi"))

    def test_ping_comes_before_a_slow_first_event(self):
        class Slow:
            def stream_turn(self, **kw):
                time.sleep(0.4)  # a flex request still waiting for its first byte
                yield schema.TextDelta("ok")
                yield schema.TurnEnd(stop_reason="end_turn")

        out = self._run(Slow())
        first_text = next(i for i, c in enumerate(out) if c.startswith("event: text"))
        self.assertIn(schema.SSE_PING, out[:first_text])
        self.assertGreaterEqual(out[:first_text].count(schema.SSE_PING), 2)
        self.assertEqual(out[-1], schema.sse("done", {"reason": "end_turn"}))

    def test_a_quick_provider_adds_no_ping(self):
        class Quick:
            def stream_turn(self, **kw):
                yield schema.TextDelta("ok")
                yield schema.TurnEnd(stop_reason="end_turn")

        with mock.patch.object(loop, "PING_EVERY", 5.0):
            out = self._run(Quick())
        self.assertNotIn(schema.SSE_PING, out)

    def test_a_provider_error_still_reaches_the_loops_error_handling(self):
        class Boom:
            def stream_turn(self, **kw):
                time.sleep(0.15)
                raise RuntimeError("boom")
                yield  # pragma: no cover

        out = self._run(Boom())
        self.assertIn(schema.SSE_PING, out)
        self.assertEqual(out[-2:], [schema.sse("error", {"message": "openai: boom"}),
                                    schema.sse("done", {"reason": "error"})])

    def test_a_transient_error_is_still_retried(self):
        attempts = []

        class Flaky:
            def stream_turn(self, **kw):
                attempts.append(1)
                if len(attempts) == 1:
                    raise RuntimeError("503 unavailable")
                yield schema.TextDelta("ok")
                yield schema.TurnEnd(stop_reason="end_turn")

        out = self._run(Flaky())
        self.assertEqual(len(attempts), 2)
        self.assertTrue(any(c.startswith("event: notice") for c in out))
        self.assertEqual(out[-1], schema.sse("done", {"reason": "end_turn"}))

    def test_the_pump_stops_when_the_consumer_leaves(self):
        closed = []

        def source():
            try:
                for i in range(1000):
                    time.sleep(0.01)
                    yield i
            finally:
                closed.append(True)

        gen = loop._provider_with_pings(source())
        self.assertEqual(next(gen), 0)
        gen.close()  # the client left
        time.sleep(0.2)
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
