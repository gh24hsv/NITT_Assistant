"""Groq chat-completions clients: prose (``GroqProse``) and structured query
understanding (``GroqStructured``).

* Every attempt takes one call from the request's ``RequestBudget`` before it is sent, and
  is charged with the provider's reported token usage afterwards.
* No provider-side tools are sent (I8, I12); the request carries only model, messages,
  temperature, reasoning effort and an output-token cap from ``config.llm``.
* System and user messages are redacted (``core.redact``) immediately before the request
  is built, on every attempt: this is the last point before text leaves the machine (I14).
* The API key is read from settings and only ever placed in the Authorization header; it
  never appears in exceptions, logs or traces.

``python -m workers.llm --check`` lists the account's models and reports whether the
configured model ids are available, without printing the key.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import httpx

from config.llm import LLMRole, LLMSettings, get_llm_settings
from core.budget import RequestBudget, estimate_tokens
from core.planner.prose import ProseUnavailableError
from core.redact import redact


class GroqProse:
    def __init__(
        self,
        settings: LLMSettings | None = None,
        role: LLMRole = LLMRole.ANSWER,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_llm_settings()
        if self.settings.api_key is None:
            raise ProseUnavailableError("no Groq API key configured (NITT_GROQ_API_KEY)")
        self.role = role
        self.model = self.settings.model_for(role)
        self.model_id = self.model.model_id
        self._client = client or httpx.Client(base_url=self.settings.base_url)

    def _headers(self) -> dict[str, str]:
        key = self.settings.api_key
        assert key is not None
        return {"Authorization": f"Bearer {key.get_secret_value()}"}

    def generate(self, system: str, user: str, budget: RequestBudget) -> str:
        return self._call(system, user, budget, self.settings.request_timeout_s, None)

    def _call(
        self,
        system: str,
        user: str,
        budget: RequestBudget,
        timeout_s: float,
        response_format: dict[str, Any] | None,
    ) -> str:
        messages = [
            {"role": "system", "content": redact(system).text},
            {"role": "user", "content": redact(user).text},
        ]
        # Checked before the call is acquired: a call that cannot fit is never sent.
        output_cap = budget.output_cap(
            "".join(m["content"] for m in messages), self.model.max_output_tokens
        )
        record = budget.acquire(self.role)
        payload: dict[str, Any] = {
            "model": self.model.model_id,
            "messages": messages,
            "temperature": self.model.temperature,
            "max_completion_tokens": output_cap,
        }
        if self.model.reasoning_effort:
            payload["reasoning_effort"] = self.model.reasoning_effort
        if response_format is not None:
            payload["response_format"] = response_format
        # Never longer than what is left of the request deadline (acquire refused <= 0).
        timeout = min(timeout_s, budget.remaining_s)
        try:
            response = self._client.post(
                "/chat/completions", headers=self._headers(), json=payload, timeout=timeout
            )
        except httpx.HTTPError as exc:
            raise ProseUnavailableError(f"request failed: {type(exc).__name__}") from None
        if response.status_code != 200:
            raise ProseUnavailableError(f"provider returned HTTP {response.status_code}")
        data = response.json()
        usage = data.get("usage") or {}
        # Without reported usage, charge the estimate and the full output cap.
        budget.charge(
            record,
            int(usage.get("prompt_tokens", estimate_tokens(system + user))),
            int(usage.get("completion_tokens", output_cap)),
        )
        content = data["choices"][0]["message"].get("content") or ""
        return str(content)


class GroqStructured(GroqProse):
    """Schema-constrained JSON for the query-understanding role (``openai/gpt-oss-20b`` by
    default). Uses Groq's strict ``json_schema`` response format, so the provider decodes
    against the schema; the caller still validates the result in full."""

    def __init__(
        self,
        settings: LLMSettings | None = None,
        role: LLMRole = LLMRole.QUERY_CONTRACT,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(settings, role, client)
        if not self.model.structured_output:
            raise ProseUnavailableError(f"structured output is not enabled for {role.value}")

    def complete_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        budget: RequestBudget,
        timeout_s: float,
    ) -> str:
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "query_contract", "strict": True, "schema": schema},
        }
        return self._call(system, user, budget, timeout_s, response_format)


def check(settings: LLMSettings | None = None) -> dict[str, Any]:
    """Which configured model ids the account can use. Never includes the key."""
    settings = settings or get_llm_settings()
    if settings.api_key is None:
        return {"key_configured": False}
    with httpx.Client(base_url=settings.base_url, timeout=settings.request_timeout_s) as client:
        response = client.get(
            "/models",
            headers={"Authorization": f"Bearer {settings.api_key.get_secret_value()}"},
        )
    if response.status_code != 200:
        return {"key_configured": True, "status": response.status_code}
    available = {m["id"] for m in response.json().get("data", [])}
    return {
        "key_configured": True,
        "status": 200,
        "models": {
            role.value: {"model_id": m.model_id, "available": m.model_id in available}
            for role, m in settings.models.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m workers.llm")
    ap.add_argument("--check", action="store_true", help="verify the configured models")
    args = ap.parse_args(argv)
    if args.check:
        print(json.dumps(check(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
