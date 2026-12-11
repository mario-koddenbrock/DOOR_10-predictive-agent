"""Stand-in for the LLM call. No test in this suite makes a real model call."""

from __future__ import annotations


class FakeAsk:
    """Returns scripted replies in order and records each call."""

    def __init__(self, *replies: str):
        self._replies = list(replies)
        self.calls: list[dict] = []

    def __call__(self, system: str, user: str, max_tokens: int = 1024, json_mode: bool = False):
        self.calls.append(
            {"system": system, "user": user, "max_tokens": max_tokens, "json_mode": json_mode}
        )
        if not self._replies:
            raise AssertionError("FakeAsk ran out of scripted replies")
        return self._replies.pop(0)
