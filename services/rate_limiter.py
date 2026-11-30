"""Per-session rate limiting helper for live LLM usage protection.

Note:
    Per-session request limits provide basic demonstration quota protection
    within an individual browser session. They are not a substitute for
    enterprise authentication or global IP/user rate limiting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import MutableMapping, Tuple


@dataclass
class SessionRateLimiter:
    """Tracks live LLM requests consumed within a single user session."""

    limit: int = 15
    used: int = 0

    def is_enforced(self) -> bool:
        return int(self.limit) > 0

    def remaining(self) -> int:
        if not self.is_enforced():
            return 999999
        return max(0, int(self.limit) - int(self.used))

    def can_make_request(self, cost: int = 1) -> bool:
        if not self.is_enforced():
            return True
        return (int(self.used) + int(cost)) <= int(self.limit)

    def consume(self, cost: int = 1) -> Tuple[bool, str]:
        """Attempt to reserve `cost` live requests; returns (allowed, message)."""
        if not self.can_make_request(cost=cost):
            return False, self.limit_message()
        self.used += int(cost)
        return True, "OK"

    def limit_message(self) -> str:
        return (
            f"Per-session live AI request limit reached ({self.used}/{self.limit}). "
            "This limit protects demonstration API quota. Start a new browser session "
            "or run EduPilot AI locally with your own API key for higher limits."
        )


def get_session_rate_limiter(
    session_state: MutableMapping[str, object],
    limit: int,
) -> SessionRateLimiter:
    """Return or initialise the per-session rate limiter stored in session_state."""
    key = "session_rate_limiter"
    limiter = session_state.get(key)
    if not isinstance(limiter, SessionRateLimiter):
        limiter = SessionRateLimiter(limit=int(limit))
        session_state[key] = limiter
    elif limiter.limit != int(limit):
        limiter.limit = int(limit)
    return limiter
