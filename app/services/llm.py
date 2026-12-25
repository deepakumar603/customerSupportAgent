"""One LLM client. It reads LLM_MODEL from .env. Priority and draft are separate calls."""

import json
import os
import re

from dotenv import load_dotenv

from app.config import ENV_PATH
from app.models import Category, DraftReading, LLMReading, Priority

PRIORITY_PROMPT = """\
You classify one support ticket and set its priority. Reply with one JSON object and nothing else:
{"category": "billing|technical|general|critical", "priority": "critical|high|medium|low", "reason": "short"}

channel: {channel}
subject: {subject}
keyword_hint: {category}

Decide the category from the subject:
- critical: production is completely down, security breach, or data loss
- billing: refund, invoice, or a charge
- technical: webhook, SSO, SAML, two-factor, API failures, and HTTP 500 errors
- general: password help, how-to questions, adding users, or cancellation
Adding users or cancellation is still general. The team split is handled later.

Set priority from impact, not from the category name:
- critical: full outage, suspected breach, API 500s, or data-loss risk
- high: a broken workflow that blocks the customer, or a failed payment
- medium: a product or billing issue that is not blocking the whole account
- low: how-to questions, password help, adding users, cancellation, and other requests that are not blocking

Do not return a confidence number. Do not return a draft.
"""


DRAFT_PROMPT = """\
Write the first customer reply. Reply with one JSON object and nothing else:
{"draft": "short customer reply"}

subject: {subject}
category: {category}
priority: {priority}
team: {team}
disposition: {disposition}
"""


class MissingModelError(Exception):
    """LLM_MODEL is not set. The API turns this into HTTP 500."""


class LLMTransportError(Exception):
    """The model timed out, errored, or returned empty content. That call falls back."""


class LLMClient:
    def __init__(self) -> None:
        load_dotenv(ENV_PATH)
        self.model = os.environ.get("LLM_MODEL", "").strip()

    def require_model(self) -> None:
        load_dotenv(ENV_PATH)
        self.model = os.environ.get("LLM_MODEL", "").strip()
        if not self.model:
            raise MissingModelError("LLM_MODEL is not set")

    def complete(self, prompt: str) -> str:
        load_dotenv(ENV_PATH)
        self.model = os.environ.get("LLM_MODEL", "").strip()
        if not self.model:
            raise MissingModelError("LLM_MODEL is not set")
        try:
            from ollama import Client

            llm = Client(timeout=60)
            response = llm.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            raise LLMTransportError(str(exc)) from exc

        message = getattr(response, "message", None)
        if message is None and isinstance(response, dict):
            message = response.get("message")
        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")
        if content is None or not str(content).strip():
            raise LLMTransportError("empty content")
        return str(content)


def build_priority_prompt(channel: str, subject: str, category: str | None) -> str:
    return (
        PRIORITY_PROMPT.replace("{channel}", channel)
        .replace("{subject}", subject)
        .replace("{category}", category or "unknown")
    )


def build_draft_prompt(
    subject: str,
    category: str | None,
    priority: str | None,
    team: str | None,
    disposition: str | None,
) -> str:
    return (
        DRAFT_PROMPT.replace("{subject}", subject)
        .replace("{category}", category or "unknown")
        .replace("{priority}", priority or "medium")
        .replace("{team}", team or "unassigned")
        .replace("{disposition}", disposition or "assigned")
    )


def parse_priority(text: str) -> LLMReading:
    """Bad JSON or an illegal priority falls back to medium. The category is unchanged."""
    payload = _load_json_object(text)
    if payload is None:
        return LLMReading(priority=Priority.medium, reason="")
    raw_priority = payload.get("priority")
    reason = payload.get("reason", "")
    if not isinstance(reason, str):
        reason = ""
    try:
        priority = Priority(str(raw_priority).strip().lower())
    except (ValueError, AttributeError):
        priority = Priority.medium
    category = _parse_category(payload.get("category"))
    return LLMReading(priority=priority, category=category, reason=reason.strip())


def _parse_category(value: object) -> Category | None:
    if not isinstance(value, str):
        return None
    try:
        return Category(value.strip().lower())
    except ValueError:
        return None


def parse_draft(text: str) -> DraftReading:
    payload = _load_json_object(text)
    if payload is None:
        return DraftReading(draft=None)
    draft = payload.get("draft")
    if not isinstance(draft, str) or not draft.strip():
        return DraftReading(draft=None)
    return DraftReading(draft=draft.strip())


def _load_json_object(text: str) -> dict | None:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(value, dict):
        return None
    return value
