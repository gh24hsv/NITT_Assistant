"""Shared per-request budget: LLM calls, tokens and the request deadline.

One ``RequestBudget`` is created per request and passed to every component that may call an
LLM. Each attempt, including a retry, takes one call from it before the request is sent. Its
input tokens are estimated before sending (``output_cap``), so a call that cannot fit the
remaining token budget is never sent; the provider's reported usage is charged afterwards.
Exhaustion is an explicit exception, so callers fall back to a template answer or abstain;
mandatory verification never consumes this budget's absence as a reason to skip.

The deadline is enforced at the points this process controls (see ``request_deadline``):
stages check ``remaining_s`` before starting, waits for shared models are bounded by it, and
the HTTP call's timeout never exceeds it. A model forward pass or a single SQL statement
already running is not interrupted from here; the database statement timeout and the API's
response timeout bound those (docs/architecture.md, "Request budget").
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from config.llm import BudgetSettings, LLMRole


class BudgetExhaustedError(RuntimeError):
    """No LLM call, token or time budget left for this request."""


class DeadlineExceededError(BudgetExhaustedError):
    """The request deadline passed, or would pass, before a stage could run."""


def estimate_tokens(text: str) -> int:
    """A deliberately high estimate of a text's tokens for an unknown provider tokenizer:
    one token per three UTF-8 bytes (English averages about four characters per token)."""
    return math.ceil(len(text.encode()) / 3)


@dataclass
class CallRecord:
    role: LLMRole
    attempt: int
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class RequestBudget:
    limits: BudgetSettings
    deadline_s: float
    clock: Callable[[], float] = time.monotonic
    started: float = field(init=False)
    calls: list[CallRecord] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.started = self.clock()

    @property
    def tokens_used(self) -> int:
        return sum(c.input_tokens + c.output_tokens for c in self.calls)

    @property
    def remaining_s(self) -> float:
        return self.deadline_s - (self.clock() - self.started)

    @property
    def calls_left(self) -> int:
        return self.limits.max_llm_calls - len(self.calls)

    def acquire(self, role: LLMRole) -> CallRecord:
        """Reserve one call (first attempt or retry) before sending it."""
        if self.calls_left <= 0:
            raise BudgetExhaustedError(f"{self.limits.max_llm_calls} LLM calls already used")
        if self.tokens_used >= self.limits.max_total_tokens:
            raise BudgetExhaustedError("token budget exhausted")
        if self.remaining_s <= 0:
            raise BudgetExhaustedError("request deadline passed")
        record = CallRecord(role=role, attempt=sum(c.role is role for c in self.calls) + 1)
        self.calls.append(record)
        return record

    def charge(self, record: CallRecord, input_tokens: int, output_tokens: int) -> None:
        if record not in self.calls:
            raise ValueError("charge only a call acquired from this budget")
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("token counts are non-negative")
        record.input_tokens, record.output_tokens = input_tokens, output_tokens

    def output_cap(self, input_text: str, requested: int) -> int:
        """Check, before a call is acquired and sent, that its estimated input fits the
        per-call and per-request limits; return the output-token cap for it."""
        estimated = estimate_tokens(input_text)
        if estimated > self.limits.max_input_tokens_per_call:
            raise BudgetExhaustedError(
                f"estimated input of {estimated} tokens exceeds the per-call limit"
            )
        left = self.limits.max_total_tokens - self.tokens_used - estimated
        if left < self.limits.min_output_tokens:
            raise BudgetExhaustedError("token budget too small for this call")
        return min(requested, left)

    def max_output_tokens(self, requested: int) -> int:
        """Clamp a call's output tokens to what remains of the request's token budget."""
        left = self.limits.max_total_tokens - self.tokens_used
        if left <= 0:
            raise BudgetExhaustedError("token budget exhausted")
        return min(requested, left)


_CURRENT: ContextVar[RequestBudget | None] = ContextVar("request_budget", default=None)


@contextmanager
def request_deadline(budget: RequestBudget) -> Iterator[RequestBudget]:
    """Make ``budget`` the current request's budget for code that has no handle on it,
    such as the wrappers that serialise access to shared models."""
    token = _CURRENT.set(budget)
    try:
        yield budget
    finally:
        _CURRENT.reset(token)


def seconds_left() -> float | None:
    """Seconds left before the current request's deadline; None outside a request."""
    budget = _CURRENT.get()
    return None if budget is None else budget.remaining_s


def acquire_within_deadline(lock: threading.Lock) -> None:
    """Acquire ``lock``, waiting no longer than the current request's deadline allows."""
    left = seconds_left()
    if left is None:
        lock.acquire()
        return
    if left <= 0 or not lock.acquire(timeout=left):
        raise DeadlineExceededError("request deadline passed while waiting for a shared model")


def check_deadline(stage: str) -> None:
    """Raise when the current request's deadline has passed before ``stage`` starts."""
    left = seconds_left()
    if left is not None and left <= 0:
        raise DeadlineExceededError(f"request deadline passed before {stage}")
