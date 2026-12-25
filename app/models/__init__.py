from enum import Enum

from pydantic import BaseModel, Field


class Channel(str, Enum):
    email = "email"
    chat = "chat"
    portal = "portal"


class Category(str, Enum):
    billing = "billing"
    technical = "technical"
    general = "general"
    critical = "critical"


class Team(str, Enum):
    billing = "billing"
    technical = "technical"
    general = "general"
    account = "account"


class Priority(str, Enum):
    critical = "critical"
    high = "high"
    medium = "medium"
    low = "low"


class Complexity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class Disposition(str, Enum):
    auto_resolve = "auto_resolve"
    escalate = "escalate"
    assigned = "assigned"


class TicketIn(BaseModel):
    ticket_id: str | None = None
    channel: Channel
    subject: str = Field(min_length=1)


class KeywordRule(BaseModel):
    category: Category
    phrases: list[str]


class KeywordMatch(BaseModel):
    category: Category | None
    confidence: float
    matched_groups: list[Category]


class AgentRecord(BaseModel):
    agent_id: str
    team: Team
    avg_csat: float
    escalation_rate: float
    open_tickets: int = 0


class AgentGroup(BaseModel):
    category: Category
    team: Team
    agents: list[AgentRecord]


class LLMReading(BaseModel):
    priority: Priority | None
    reason: str
    category: Category | None = None


class DraftReading(BaseModel):
    draft: str | None


class FeedbackCorrection(BaseModel):
    category: Category | None = None
    correct_team: Team | None = None


class FeedbackOutcome(BaseModel):
    resolved: bool
    resolution_hours: float
    csat_score: float
    escalated: bool


class FeedbackEvent(BaseModel):
    ticket_id: str
    correction: FeedbackCorrection | None = None
    outcome: FeedbackOutcome | None = None

    def public(self) -> dict:
        return {
            "ticket_id": self.ticket_id,
            "correction": (
                self.correction.model_dump(exclude_none=True) if self.correction else None
            ),
            "outcome": self.outcome.model_dump() if self.outcome else None,
        }


class TriageRow(BaseModel):
    ticket_id: str | None
    channel: Channel
    subject: str
    category: Category | None
    confidence: float
    complexity: Complexity | None
    correct_team: Team | None
    assign_team: Team | None
    assigned_agent: str | None
    misrouted: bool
    priority: Priority
    disposition: Disposition | None
    draft: str | None
    reason: str = ""

    def public(self) -> dict:
        return {
            "ticket_id": self.ticket_id,
            "channel": self.channel.value,
            "subject": self.subject,
            "category": self.category.value if self.category else None,
            "confidence": self.confidence,
            "complexity": self.complexity.value if self.complexity else None,
            "correct_team": self.correct_team.value if self.correct_team else None,
            "assign_team": self.assign_team.value if self.assign_team else None,
            "assigned_agent": self.assigned_agent,
            "misrouted": self.misrouted,
            "priority": self.priority.value,
            "disposition": self.disposition.value if self.disposition else None,
            "draft": self.draft,
        }
