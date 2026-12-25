"""One LangGraph per ticket. Human review is the only interrupt."""

import uuid
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.config import AGENT_CSV, AUTO_RESOLVE_CONFIDENCE, CONFIDENCE_GATE
from app.models import (
    Category,
    Channel,
    Complexity,
    Disposition,
    FeedbackCorrection,
    FeedbackEvent,
    FeedbackOutcome,
    Priority,
    Team,
    TicketIn,
    TriageRow,
)
from app.services.agents import TEAM_BY_CATEGORY, AgentStore
from app.services.keywords import HIGH_COMPLEXITY_PHRASES, ACCOUNT_PHRASES, KeywordBook
from app.services.llm import (
    LLMClient,
    LLMTransportError,
    MissingModelError,
    build_draft_prompt,
    build_priority_prompt,
    parse_draft,
    parse_priority,
)


class TicketState(TypedDict, total=False):
    mode: str
    ticket_id: str | None
    channel: str
    subject: str
    category: str | None
    confidence: float
    complexity: str | None
    priority: str | None
    reason: str
    correct_team: str | None
    assign_team: str | None
    assigned_agent: str | None
    disposition: str | None
    draft: str | None
    misrouted: bool
    use_template: bool
    feedback_correction: dict | None
    feedback_outcome: dict | None


class NotWaiting(Exception):
    """Resume was called for a ticket that is not paused for a person."""


class FeedbackError(Exception):
    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


TEAM_FOR_CORRECTION = {
    "billing": Category.billing,
    "technical": Category.technical,
    "general": Category.general,
    "account": Category.general,
}


class TriageService:
    def __init__(self, llm: LLMClient, agent_csv: Path | None = None) -> None:
        self.llm = llm
        self.agents = AgentStore(agent_csv or AGENT_CSV)
        self.keywords = KeywordBook()
        self.rows: list[TriageRow] = []
        self.feedback_events: list[FeedbackEvent] = []
        self.feedback_broken = False
        self._threads: dict[str, str] = {}
        self._correction_counts: dict[tuple[str, str, str], int] = {}
        self.graph = self._compile()

    def triage_many(self, tickets: list[TicketIn]) -> list[TriageRow]:
        self.llm.require_model()
        created: list[TriageRow] = []
        for ticket in tickets:
            thread_id = str(uuid.uuid4())
            if ticket.ticket_id:
                self._threads[ticket.ticket_id] = thread_id
            self.graph.invoke(self._initial(ticket), self._config(thread_id))
            row = self._row_from_state(self.graph.get_state(self._config(thread_id)).values)
            self.rows.append(row)
            created.append(row)
        return created

    def resume(self, ticket_id: str, category: Category) -> TriageRow:
        self.llm.require_model()
        thread_id = self._threads.get(ticket_id)
        if thread_id is None:
            raise KeyError(ticket_id)
        config = self._config(thread_id)
        if not self.graph.get_state(config).next:
            raise NotWaiting(ticket_id)
        self.graph.invoke(Command(resume=category.value), config)
        row = self._row_from_state(self.graph.get_state(config).values)
        self._replace_row(ticket_id, row)
        return row

    def feedback(
        self,
        ticket_id: str,
        correction: FeedbackCorrection | None,
        outcome: FeedbackOutcome | None,
    ) -> FeedbackEvent:
        row = self._find_row(ticket_id)
        if row is None:
            raise KeyError(ticket_id)
        if outcome is not None and not row.assigned_agent:
            raise FeedbackError("ticket has no assigned agent")
        event = FeedbackEvent(ticket_id=ticket_id, correction=correction, outcome=outcome)
        self.graph.invoke(
            {
                "mode": "feedback",
                "ticket_id": ticket_id,
                "subject": row.subject,
                "assigned_agent": row.assigned_agent,
                "feedback_correction": (
                    correction.model_dump(mode="json", exclude_none=True) if correction else None
                ),
                "feedback_outcome": outcome.model_dump(mode="json") if outcome else None,
            },
            self._config(f"feedback-{uuid.uuid4()}"),
        )
        self.feedback_events.append(event)
        return event

    def _compile(self):
        graph = StateGraph(TicketState)
        graph.add_node("ingest", self._ingest)
        graph.add_node("keywords", self._keywords)
        graph.add_node("complexity", self._complexity)
        graph.add_node("priority", self._priority)
        graph.add_node("team", self._team)
        graph.add_node("human", self._human)
        graph.add_node("assign", self._assign)
        graph.add_node("draft", self._draft)
        graph.add_node("resolve", self._keep)
        graph.add_node("escalate", self._escalate)
        graph.add_node("queue", self._keep)
        graph.add_node("row", self._keep)
        graph.add_node("feedback", self._feedback)

        graph.add_conditional_edges(
            START,
            self._route_start,
            {"feedback": "feedback", "ingest": "ingest"},
        )
        graph.add_edge("feedback", END)
        graph.add_edge("ingest", "keywords")
        graph.add_edge("keywords", "complexity")
        graph.add_conditional_edges(
            "complexity",
            self._route_critical,
            {"team": "team", "priority": "priority"},
        )
        graph.add_edge("priority", "team")
        graph.add_conditional_edges(
            "team",
            self._route_gate,
            {"human": "human", "assign": "assign"},
        )
        graph.add_edge("human", "team")
        graph.add_edge("assign", "draft")
        graph.add_conditional_edges(
            "draft",
            self._route_disposition,
            {"resolve": "resolve", "escalate": "escalate", "queue": "queue"},
        )
        graph.add_edge("resolve", "row")
        graph.add_edge("escalate", "row")
        graph.add_edge("queue", "row")
        graph.add_edge("row", END)
        return graph.compile(checkpointer=MemorySaver())

    def _initial(self, ticket: TicketIn) -> TicketState:
        return {
            "mode": "triage",
            "ticket_id": ticket.ticket_id,
            "channel": ticket.channel.value,
            "subject": ticket.subject,
            "category": None,
            "confidence": 0.0,
            "complexity": None,
            "priority": None,
            "reason": "",
            "correct_team": None,
            "assign_team": None,
            "assigned_agent": None,
            "disposition": None,
            "draft": None,
            "misrouted": False,
            "use_template": False,
        }

    def _ingest(self, state: TicketState) -> dict:
        return {"channel": str(state["channel"]).strip().lower()}

    def _keywords(self, state: TicketState) -> dict:
        match = self.keywords.match(state["subject"])
        update: dict = {
            "category": match.category.value if match.category else None,
            "confidence": match.confidence,
        }
        if match.category is Category.critical:
            update["priority"] = Priority.critical.value
            update["reason"] = "critical keywords"
        return update

    def _complexity(self, state: TicketState) -> dict:
        return {
            "complexity": score_complexity(
                state.get("category"),
                float(state.get("confidence") or 0),
                state["subject"],
            )
        }

    def _priority(self, state: TicketState) -> dict:
        prompt = build_priority_prompt(
            state["channel"],
            state["subject"],
            state.get("category"),
        )
        try:
            text = self.llm.complete(prompt)
        except MissingModelError:
            raise
        except LLMTransportError:
            return {"priority": Priority.medium.value, "reason": ""}
        reading = parse_priority(text)
        update = {
            "priority": (reading.priority or Priority.medium).value,
            "reason": reading.reason,
        }
        if reading.category is not None:
            update["category"] = reading.category.value
            update["confidence"] = 1.0
            update["complexity"] = score_complexity(
                reading.category.value,
                1.0,
                state["subject"],
            )
        return update

    def _team(self, state: TicketState) -> dict:
        category = _as_category(state.get("category"))
        team = correct_team_for(category, state["subject"], self.keywords)
        return {"correct_team": team.value if team else None}

    def _human(self, state: TicketState) -> dict:
        category = interrupt(
            {"ticket_id": state.get("ticket_id"), "subject": state.get("subject")}
        )
        return {"category": str(category), "confidence": 1.0}

    def _assign(self, state: TicketState) -> dict:
        disposition = disposition_for(state)
        correct = state.get("correct_team")
        category = state.get("category")
        if not self.agents.available:
            team = parked_team(category, disposition)
            return {
                "assign_team": team,
                "assigned_agent": None,
                "disposition": disposition,
                "use_template": True,
                "misrouted": teams_differ(correct, team),
            }
        team = correct
        if disposition == Disposition.escalate.value:
            team = Team.technical.value
        agent = self.agents.pick(Team(team)) if team else None
        if agent is not None:
            self.agents.claim(agent)
        return {
            "assign_team": team,
            "assigned_agent": agent.agent_id if agent else None,
            "disposition": disposition,
            "use_template": False,
            "misrouted": teams_differ(correct, team),
        }

    def _draft(self, state: TicketState) -> dict:
        disposition = state.get("disposition") or disposition_for(state)
        category = state.get("category")
        subject = state["subject"]
        if state.get("use_template") or not self.agents.available:
            return {"draft": category_template(category, subject), "disposition": disposition}
        prompt = build_draft_prompt(
            subject,
            category,
            state.get("priority"),
            state.get("assign_team"),
            disposition,
        )
        try:
            text = self.llm.complete(prompt)
        except MissingModelError:
            raise
        except LLMTransportError:
            text = ""
        reading = parse_draft(text) if text else None
        draft = reading.draft if reading and reading.draft else category_template(category, subject)
        return {"draft": draft, "disposition": disposition}

    def _escalate(self, state: TicketState) -> dict:
        if state.get("assign_team") == Team.technical.value:
            return {}
        previous = state.get("assigned_agent")
        if previous:
            self.agents.release(previous)
        agent = self.agents.pick(Team.technical)
        if agent is not None:
            self.agents.claim(agent)
        team = Team.technical.value
        return {
            "assign_team": team,
            "assigned_agent": agent.agent_id if agent else None,
            "misrouted": teams_differ(state.get("correct_team"), team),
        }

    def _keep(self, state: TicketState) -> dict:
        return {}

    def _feedback(self, state: TicketState) -> dict:
        try:
            if self.feedback_broken:
                raise OSError("feedback store unavailable")
            correction = state.get("feedback_correction") or None
            outcome = state.get("feedback_outcome") or None
            if correction:
                self._learn(state["subject"], correction)
            if outcome and state.get("assigned_agent"):
                self._apply_outcome(state["assigned_agent"], outcome)
        except OSError:
            return {}
        return {}

    def _learn(self, subject: str, correction: dict) -> None:
        phrase = subject.strip().lower()
        correct_team = _plain(correction.get("correct_team"))
        category_name = _plain(correction.get("category"))
        target = _as_category(category_name) if category_name else None
        if target is None and correct_team:
            target = TEAM_FOR_CORRECTION[correct_team]
        if target is None or not phrase:
            return
        key = (phrase, target.value, correct_team or "")
        self._correction_counts[key] = self._correction_counts.get(key, 0) + 1
        if self._correction_counts[key] == 3:
            self.keywords.add_phrase(target, phrase)
            if correct_team == Team.account.value:
                self.keywords.add_account_phrase(phrase)

    def _apply_outcome(self, agent_id: str, outcome: dict) -> None:
        for agent in self.agents.agents:
            if agent.agent_id == agent_id:
                agent.avg_csat = float(outcome["csat_score"])
                agent.escalation_rate = 1.0 if outcome["escalated"] else 0.0
                return

    def _route_start(self, state: TicketState) -> str:
        if state.get("mode") == "feedback":
            return "feedback"
        return "ingest"

    def _route_critical(self, state: TicketState) -> str:
        if state.get("category") == Category.critical.value:
            return "team"
        return "priority"

    def _route_gate(self, state: TicketState) -> str:
        if float(state.get("confidence") or 0) < CONFIDENCE_GATE:
            return "human"
        return "assign"

    def _route_disposition(self, state: TicketState) -> str:
        disposition = state.get("disposition")
        if disposition == Disposition.auto_resolve.value:
            return "resolve"
        if disposition == Disposition.escalate.value:
            return "escalate"
        return "queue"

    def _row_from_state(self, values: dict) -> TriageRow:
        priority = _as_priority(values.get("priority")) or Priority.medium
        return TriageRow(
            ticket_id=values.get("ticket_id"),
            channel=Channel(values["channel"]),
            subject=values["subject"],
            category=_as_category(values.get("category")),
            confidence=float(values.get("confidence") or 0),
            complexity=_as_complexity(values.get("complexity")),
            correct_team=_as_team(values.get("correct_team")),
            assign_team=_as_team(values.get("assign_team")),
            assigned_agent=values.get("assigned_agent"),
            misrouted=bool(values.get("misrouted")),
            priority=priority,
            disposition=_as_disposition(values.get("disposition")),
            draft=values.get("draft"),
            reason=values.get("reason") or "",
        )

    def _replace_row(self, ticket_id: str, row: TriageRow) -> None:
        for index in range(len(self.rows) - 1, -1, -1):
            if self.rows[index].ticket_id == ticket_id:
                self.rows[index] = row
                return

    def _find_row(self, ticket_id: str) -> TriageRow | None:
        found = None
        for row in self.rows:
            if row.ticket_id == ticket_id:
                found = row
        return found

    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}


def score_complexity(category: str | None, confidence: float, subject: str) -> str | None:
    lowered = subject.lower()
    if category == Category.critical.value or any(phrase in lowered for phrase in HIGH_COMPLEXITY_PHRASES):
        return Complexity.high.value
    low_subject = category == Category.general.value and confidence >= 1 and not any(
        phrase in lowered for phrase in ACCOUNT_PHRASES
    )
    if low_subject:
        return Complexity.low.value
    if confidence >= CONFIDENCE_GATE:
        return Complexity.medium.value
    return None


def disposition_for(state: TicketState) -> str | None:
    confidence = float(state.get("confidence") or 0)
    if confidence < CONFIDENCE_GATE:
        return None
    if state.get("complexity") == Complexity.low.value and confidence >= AUTO_RESOLVE_CONFIDENCE:
        return Disposition.auto_resolve.value
    if state.get("complexity") == Complexity.high.value or state.get("category") == Category.critical.value:
        return Disposition.escalate.value
    return Disposition.assigned.value


def correct_team_for(category: Category | None, subject: str, keywords: KeywordBook) -> Team | None:
    if category is None:
        return None
    if category is Category.general and keywords.belongs_on_account(subject):
        return Team.account
    return TEAM_BY_CATEGORY[category]


def parked_team(category: str | None, disposition: str | None) -> str:
    if category == Category.critical.value or disposition == Disposition.escalate.value:
        return Team.technical.value
    return Team.general.value


def teams_differ(correct: str | None, assigned: str | None) -> bool:
    return bool(correct and assigned and correct != assigned)


def category_template(category: str | None, subject: str) -> str:
    lowered = subject.lower()
    if category == Category.general.value and "password" in lowered:
        return "Use Forgot password on the login page. The reset link arrives by email."
    if category == Category.general.value and "add more users" in lowered:
        return "Open the account page, choose Add users, and send the invite."
    if category == Category.general.value and "cancel" in lowered:
        return "Open the account page and choose Cancel subscription. Access stays through the paid period."
    if category == Category.critical.value:
        return "We see a critical incident and the technical team is taking it now."
    if category == Category.billing.value:
        return "We have your billing request and the billing team will follow up."
    if category == Category.technical.value:
        return "We have your technical issue and the technical team will follow up."
    if category == Category.general.value:
        return "We have your request and will send the next step."
    return "We have your request and a support teammate will follow up."


def _plain(value: object) -> str | None:
    if value is None or value == "":
        return None
    raw = getattr(value, "value", value)
    return str(raw)


def _as_category(value: str | None) -> Category | None:
    if not value:
        return None
    return Category(value)


def _as_team(value: str | None) -> Team | None:
    if not value:
        return None
    return Team(value)


def _as_priority(value: str | None) -> Priority | None:
    if not value:
        return None
    return Priority(value)


def _as_complexity(value: str | None) -> Complexity | None:
    if not value:
        return None
    return Complexity(value)


def _as_disposition(value: str | None) -> Disposition | None:
    if not value:
        return None
    return Disposition(value)
