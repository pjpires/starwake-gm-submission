"""The model boundary for PII: every request bound for a model passes one pseudonymiser, and the model's replies are
mapped back to raw values before any tool, validator or the world sees them.

Masking the whole request at the model covers every source at once: the trigger, tool and MCP results, retry
prompts, and later memory recall and messages between agents. Tools and the MCP server keep returning raw values.
Tokens are HMAC-SHA256 under a fixed built-in key, since player data is synthetic, so the same value gets the same
token and linkage survives masking.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelResponse
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

KEY = b"starwake-synthetic-players"
TOKEN_HEX = 8
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
KINDS = (("email", EMAIL), ("ip", IPV4))
TOKEN = re.compile(rf"\b(?:email|ip)#[0-9a-f]{{{TOKEN_HEX}}}\b")


class PseudonymCollision(Exception):
    """Two raw values got one token; the run fails rather than invent a link between them."""


@dataclass
class Pseudonymiser:
    """Maps emails and IPv4 addresses to stable tokens like `email#3fa2c91d`, and back, for one run."""

    raw: dict[str, str] = field(default_factory=dict)  # token -> raw value

    def token(self, kind: str, value: str) -> str:
        digest = hmac.new(KEY, value.encode(), hashlib.sha256).hexdigest()[:TOKEN_HEX]
        token = f"{kind}#{digest}"
        known = self.raw.setdefault(token, value)
        if known != value:
            raise PseudonymCollision(f"{token} stands for both {kind} values; the run cannot tell them apart")
        return token

    def mask(self, text: str) -> str:
        for kind, pattern in KINDS:
            text = pattern.sub(lambda m, kind=kind: self.token(kind, m.group(0)), text)
        return text

    def unmask(self, text: str) -> str:
        return TOKEN.sub(lambda m: self.raw.get(m.group(0), m.group(0)), text)

    def mask_messages(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        return _map_messages(messages, self.mask)

    def unmask_messages(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        return _map_messages(messages, self.unmask, json_args=True)


@dataclass(init=False)
class Boundary(WrapperModel):
    """The one place model input is pseudonymised: requests are masked, the reply's tool calls unmasked."""

    def __init__(self, wrapped: Any, pseudonymiser: Pseudonymiser) -> None:
        super().__init__(wrapped)
        self.pseudonymiser = pseudonymiser
        # The last history handed to the wrapped model, then its reply before unmasking: the run's record.
        self.sent: list[ModelMessage] = []

    async def request(
        self, messages: list[ModelMessage], model_settings: ModelSettings | None, params: ModelRequestParameters
    ) -> ModelResponse:
        masked = self.pseudonymiser.mask_messages(messages)
        self.sent = list(masked)
        response = await super().request(masked, model_settings, params)
        self.sent.append(response)
        (unmasked,) = self.pseudonymiser.unmask_messages([response])
        assert isinstance(unmasked, ModelResponse)
        return unmasked


def _map_messages(
    messages: list[ModelMessage], fn: Callable[[str], str], json_args: bool = False
) -> list[ModelMessage]:
    dumped = ModelMessagesTypeAdapter.dump_python(messages, mode="json")
    if json_args:
        for part in (p for m in dumped for p in m["parts"] if p.get("part_kind") == "tool-call"):
            part["args"] = _map_json_args(part["args"], fn)
    return ModelMessagesTypeAdapter.validate_python(_map(dumped, fn))


def _map_json_args(args: Any, fn: Callable[[str], str]) -> Any:
    """Maps the values inside JSON-string args, where a token may be escaped (`ip\\u0023…`) and so never match."""
    if not isinstance(args, str):
        return args
    try:
        decoded = json.loads(args)
    except ValueError:
        return args  # left to the args validation and its retry
    return json.dumps(_map(decoded, fn))


def _map(value: Any, fn: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, dict):
        return {fn(k) if isinstance(k, str) else k: _map(v, fn) for k, v in value.items()}
    if isinstance(value, list):
        return [_map(v, fn) for v in value]
    return value
