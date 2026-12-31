"""Google Gemini provider (Google AI Studio, free tier).

Calls the Gemini API (generativelanguage.googleapis.com) with the API key
read from the ``GEMINI_API_KEY`` environment variable. Free tier only:
no billing and no card are needed for CompanyOS runs.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from ..config import ProviderConfig
from ..models import Usage
from . import Completion, Message, Provider, ToolCall, ToolSpec
from ._http import post_json, require_key


class GeminiProvider(Provider):
    """Gemini provider backed by the Google AI Studio REST API."""

    name = "gemini"
    default_model = "gemini-3.5-flash-lite"

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.base_url = (
            config.base_url or "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")
        self.api_key_env = config.api_key_env or "GEMINI_API_KEY"

    def preflight(self) -> None:
        require_key(self.api_key_env, self.name)

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        purpose: str = "",
        context: Mapping[str, Any] | None = None,
    ) -> Completion:
        api_key = require_key(self.api_key_env, self.name)
        contents: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "tool":
                role, part = "function", {
                    "functionResponse": {
                        "name": message.tool_call_id or "",
                        "response": {"result": message.content},
                    }
                }
            elif message.role == "assistant":
                role, part = "model", {"text": message.content}
            else:
                role, part = "user", {"text": message.content}
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].append(part)
            else:
                contents.append({"role": role, "parts": [part]})
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens or self.config.max_tokens,
                "temperature": self.config.temperature
                if temperature is None
                else temperature,
            },
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": dict(tool.parameters)
                            or {"type": "object", "properties": {}},
                        }
                        for tool in tools
                    ]
                }
            ]
        payload.update(self.config.extra)
        data = await post_json(
            f"{self.base_url}/models/{self.model}:generateContent?key={api_key}",
            payload,
            {},
        )
        return self._parse(data)

    def _parse(self, data: dict) -> Completion:
        candidates = data.get("candidates") or []
        candidate = candidates[0] if candidates else {}
        content = candidate.get("content") or {}
        texts: list[str] = []
        tool_calls: list[ToolCall] = []
        for part in content.get("parts") or []:
            if "text" in part:
                texts.append(str(part["text"]))
            call = part.get("functionCall") or {}
            if call:
                arguments = call.get("args") or {}
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {"_raw": arguments}
                tool_calls.append(
                    ToolCall(
                        id=call.get("name", ""),
                        name=call.get("name", ""),
                        arguments=arguments,
                    )
                )
        usage = data.get("usageMetadata") or {}
        return Completion(
            text="\n".join(texts).strip(),
            tool_calls=tool_calls,
            usage=Usage(
                input_tokens=int(usage.get("promptTokenCount", 0)),
                output_tokens=int(usage.get("candidatesTokenCount", 0)),
            ),
            provider=self.name,
            model=self.model,
            stop_reason=candidate.get("finishReason", ""),
            raw=data,
        )
