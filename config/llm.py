"""LLM provider, models and request budget.

All model identifiers, reasoning effort, token limits and quotas live here and nowhere else.
Provider-side tools (browser search, code execution) are never enabled: there is no setting
for them, and the client must send none (I8, I12).

Availability and structured-output support of the models below are NOT yet verified on the
account: ``verified_on_account`` stays False until the check has run.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMRole(StrEnum):
    QUERY_CONTRACT = "query_contract"  # query understanding, schema-constrained (5.2)
    METADATA = "metadata"  # metadata gap filling at ingest (4.3)
    ANSWER = "answer"  # connecting prose with placeholders (5.7)
    LEGACY_BASELINE = "legacy_baseline"  # controlled legacy baseline generation


class ModelSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    reasoning_effort: Literal["low", "medium", "high"] | None  # bounded where supported
    max_output_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0, le=2)
    structured_output: bool  # JSON-schema constrained response required


DEFAULT_MODELS: dict[LLMRole, ModelSettings] = {
    LLMRole.QUERY_CONTRACT: ModelSettings(
        model_id="openai/gpt-oss-20b",
        reasoning_effort="low",
        max_output_tokens=1024,
        temperature=0.0,
        structured_output=True,
    ),
    LLMRole.METADATA: ModelSettings(
        model_id="openai/gpt-oss-20b",
        reasoning_effort="low",
        max_output_tokens=1024,
        temperature=0.0,
        structured_output=True,
    ),
    LLMRole.ANSWER: ModelSettings(
        model_id="openai/gpt-oss-120b",
        reasoning_effort="low",
        max_output_tokens=1200,
        temperature=0.0,
        structured_output=False,
    ),
    LLMRole.LEGACY_BASELINE: ModelSettings(
        model_id="openai/gpt-oss-120b",
        reasoning_effort="low",
        max_output_tokens=1200,
        temperature=0.0,
        structured_output=False,
    ),
}


class BudgetSettings(BaseModel):
    """Per-request limits. Verification is never skipped to save budget."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_llm_calls: int = Field(default=3, ge=1, le=3)  # retries included; hard cap of three
    max_total_tokens: int = Field(default=12_000, gt=0)  # input + output over all calls
    # Checked against a conservative estimate before each call is sent (core.budget).
    max_input_tokens_per_call: int = Field(default=8_000, gt=0)
    min_output_tokens: int = Field(default=256, gt=0)  # a call that cannot get this is not sent


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NITT_LLM_",
        env_nested_delimiter="__",  # e.g. NITT_LLM_BUDGET__MAX_TOTAL_TOKENS
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    provider: Literal["groq"] = "groq"
    base_url: str = "https://api.groq.com/openai/v1"
    api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("NITT_GROQ_API_KEY", "GROQ_API_KEY")
    )
    models: dict[LLMRole, ModelSettings] = Field(default_factory=lambda: dict(DEFAULT_MODELS))
    budget: BudgetSettings = Field(default_factory=BudgetSettings)
    request_timeout_s: float = Field(default=20.0, gt=0)
    # TODO(quota model): requests and tokens per minute per model from the
    # provider's published limits for this account; unknown until the key is verified.
    requests_per_minute: dict[str, int] | None = None
    tokens_per_minute: dict[str, int] | None = None
    # Set to True only by the account verification check, never by hand-editing code.
    verified_on_account: bool = False

    def model_for(self, role: LLMRole) -> ModelSettings:
        return self.models[role]


@lru_cache(maxsize=1)
def get_llm_settings() -> LLMSettings:
    return LLMSettings()
