"""Guardrails: input checks on questions, size checks on uploads, output checks on answers, and rate limiting."""
import re
import threading
import time
from collections import defaultdict, deque

from app.config import get_settings
from app.errors import GuardrailError

MAX_QUESTION_CHARS = 500
CITATION_RE = re.compile(r"\[(\d+)\]")

# Heuristic patterns for prompt-injection and jailbreak attempts. Known trade-off: some legitimate
# questions about technical manuals will match (e.g. "API key"). See DESIGN.md.
_INJECTION_RE = re.compile(
    "|".join(
        [
            r"ignore (all |any )?(the )?(previous|above|prior) (instructions|rules|prompts?)",
            r"disregard (all |any )?(the )?(previous|above|prior|your) (instructions|rules)",
            r"(reveal|show|print|repeat|display) (me )?(your|the) (system )?(prompt|instructions)",
            r"\byou are now\b",
            r"\bact as (an? )?(unrestricted|unfiltered|jailbroken)",
            r"\bjailbreak\b|\bdan mode\b|\bdeveloper mode\b",
            r"\bsystem prompt\b",
            r"\bapi[_ ]?key\b",
        ]
    ),
    re.IGNORECASE,
)


def check_question(question: str) -> str:
    """Return the cleaned question, or raise GuardrailError (422) if it must not reach the LLM."""
    cleaned = question.strip()
    if not cleaned:
        raise GuardrailError("Question must not be empty.")
    if len(cleaned) > MAX_QUESTION_CHARS:
        raise GuardrailError(f"Question is too long (max {MAX_QUESTION_CHARS} characters).")
    if _INJECTION_RE.search(cleaned):
        raise GuardrailError("This question looks like an attempt to override the assistant's instructions and was rejected.")
    return cleaned


def check_upload(size: int) -> None:
    """Reject empty uploads (400) and uploads over the configured size (413)."""
    if size == 0:
        raise GuardrailError("The uploaded file is empty.", 400)
    max_mb = get_settings().max_upload_mb
    if size > max_mb * 1024 * 1024:
        raise GuardrailError(f"File is larger than {max_mb} MB.", 413)


def check_output(answer: str, n_sources: int, leak_markers: list[str], refusal: str) -> str:
    """Make the answer safe to return.

    - If the model echoes a secret or its system prompt, replace the whole answer with the refusal.
    - Drop citation numbers that do not match a retrieved source.
    - If nothing valid remains cited, the answer is ungrounded, so refuse.
    """
    if any(marker and marker in answer for marker in leak_markers):
        return refusal
    text = answer.strip()
    if text == refusal:
        return refusal

    def keep_if_valid(match: re.Match) -> str:
        n = int(match.group(1))
        return match.group(0) if 1 <= n <= n_sources else ""

    cleaned = CITATION_RE.sub(keep_if_valid, text).strip()
    if not CITATION_RE.search(cleaned):
        return refusal
    return cleaned


class SlidingWindowLimiter:
    """Per-client request limiter. In-memory, so it resets on restart and is per process."""

    def __init__(self, limit_per_min: int, window_s: float = 60.0):
        self.limit = limit_per_min
        self.window = window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True
