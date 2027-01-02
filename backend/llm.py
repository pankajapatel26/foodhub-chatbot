"""Groq models with a shared per-minute token budget."""
import logging
import os
import re
import threading
import time
from functools import lru_cache
from typing import Any, List

from langchain_groq import ChatGroq

# A lighter alternative is openai/gpt-oss-20b
MODEL_NAME = os.getenv("MODEL_NAME", "openai/gpt-oss-120b")

# Groq rate limit, in tokens per minute. Raise TPM_LIMIT if your Groq plan allows more.
TPM_LIMIT = int(os.getenv("TPM_LIMIT", "8000"))
TPM_SAFETY = 0.80           # use only 80% of it, because token counts are estimates
RATE_RETRIES = 6            # attempts when Groq answers "too many requests"
MAX_RETRY_WAIT = 90         # give up instead of making a customer wait longer than this (seconds)

LLM_MAX_TOKENS = 2000       # reply cap for the SQL agent and the Order Query Tool
CHAT_MAX_TOKENS = 800       # smaller cap for the conversational steps

logger = logging.getLogger(__name__)


class TokenBudget:
    """Rolling 60-second token budget, shared by every chat because they all use one API key."""

    def __init__(self, tpm_limit: int, safety: float):
        self.limit = int(tpm_limit * safety)
        self.events: List[List[float]] = []     # [timestamp, tokens]
        self.lock = threading.Lock()

    def reserve(self, tokens: int) -> List[float]:
        """Wait until the tokens fit in the window, then record them and return the record."""
        tokens = min(tokens, self.limit)
        while True:
            with self.lock:
                now = time.time()
                self.events = [e for e in self.events if e[0] > now - 60]
                if sum(e[1] for e in self.events) + tokens <= self.limit:
                    event = [now, tokens]
                    self.events.append(event)
                    return event
                wait = max(61 - (now - self.events[0][0]), 1.0)
            logger.info("Token budget used up for this minute, waiting %.0fs", wait)
            time.sleep(wait)


BUDGET = TokenBudget(TPM_LIMIT, TPM_SAFETY)


def estimate_messages_tokens(messages: List[Any]) -> int:
    """Conservative estimate: about 3 characters per token, plus overhead per message."""
    total = 0
    for m in messages:
        total += len(str(m.content)) // 3 + 4
        for tc in getattr(m, "tool_calls", None) or []:
            total += len(str(tc)) // 3
    return total


def parse_retry_after(error_text: str, default: float = 20.0) -> float:
    """Read the wait from Groq messages such as 'try again in 3.5s', '500ms' or '1h2m30s'."""
    m = re.search(r"try again in ((?:[\d.]+(?:ms|h|m|s))+)", error_text, re.I)
    if not m:
        return default
    seconds = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    parts = re.findall(r"([\d.]+)(ms|h|m|s)", m.group(1).lower())
    return sum(float(n) * seconds[unit] for n, unit in parts) + 2.0


def is_rate_limit(err: Exception) -> bool:
    msg = str(err).lower()
    return any(k in msg for k in ["rate limit", "rate_limit", "429", "too many requests"])


class RateLimitedChatGroq(ChatGroq):
    """ChatGroq that waits for the token budget and retries when Groq says to slow down."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        estimated = estimate_messages_tokens(messages) + (self.max_tokens or 512)
        for attempt in range(1, RATE_RETRIES + 1):
            event = BUDGET.reserve(estimated)
            try:
                result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            except Exception as e:
                event[1] = 0                    # a failed call uses no tokens
                wait = parse_retry_after(str(e))
                if not is_rate_limit(e) or attempt == RATE_RETRIES or wait > MAX_RETRY_WAIT:
                    raise
                logger.warning("Rate limited by Groq, waiting %.1fs (attempt %d)", wait, attempt)
                time.sleep(wait)
                continue
            actual = ((result.llm_output or {}).get("token_usage") or {}).get("total_tokens")
            if actual:
                event[1] = min(actual, BUDGET.limit)
            return result


# Built on first use, so importing this file does not need the API key.
@lru_cache(maxsize=1)
def get_llm() -> RateLimitedChatGroq:
    """For the SQL agent and the Order Query Tool."""
    return RateLimitedChatGroq(model=MODEL_NAME, temperature=0, max_tokens=LLM_MAX_TOKENS, max_retries=0)


@lru_cache(maxsize=1)
def get_chat_llm() -> RateLimitedChatGroq:
    """For the conversational steps. The smaller cap reserves less of the budget."""
    return RateLimitedChatGroq(model=MODEL_NAME, temperature=0, max_tokens=CHAT_MAX_TOKENS,
                               reasoning_effort="low", max_retries=0)
