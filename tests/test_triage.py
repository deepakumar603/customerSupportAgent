from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import build_app
from app.models import AgentRecord, Team
from app.services.agents import AgentStore
from app.services.keywords import match_keywords
from app.services.llm import (
    LLMTransportError,
    MissingModelError,
    build_draft_prompt,
    build_priority_prompt,
    parse_draft,
    parse_priority,
)
from app.services.triage import TriageService

ROOT = Path(__file__).resolve().parents[1]
AGENT_CSV = ROOT / "dataset" / "agent_performance.csv"

PASSWORD_DRAFT = "Use Forgot password on the login page. The reset link arrives by email."


class FakeLLM:
    def __init__(self, text='{"priority": "low", "reason": "how-to"}', replies=None):
        self.text = text
        self.replies = list(replies) if replies is not None else None
        self.calls = 0
        self.prompts: list[str] = []

    def require_model(self) -> None:
        return None

    def complete(self, prompt: str) -> str:
        self.calls += 1
        self.prompts.append(prompt)
        if self.replies is not None:
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        if isinstance(self.text, Exception):
            raise self.text
        if callable(self.text):
            return self.text(prompt)
        if "short customer reply" in prompt:
            if "password" in prompt.lower():
                return '{"draft": "%s"}' % PASSWORD_DRAFT
            return '{"draft": "We are looking into this now."}'
        return self.text


class NoModel(FakeLLM):
    def require_model(self) -> None:
        raise MissingModelError("LLM_MODEL is not set")


def client_for(llm=None, agent_csv: Path | None = AGENT_CSV) -> TestClient:
    service = TriageService(llm=llm or FakeLLM(), agent_csv=agent_csv)
    return TestClient(build_app(service))


def test_keyword_groups_follow_the_design():
    password = match_keywords("How do I reset my password?")
    assert password.category == "general"
    assert password.confidence == 1

    users = match_keywords("Can I add more users to my plan?")
    assert users.category == "general"
    assert users.confidence == 1

    outage = match_keywords("Production is completely down")
    assert outage.category == "critical"
    assert outage.confidence == 1

    mixed = match_keywords("Need refund for cancelled features")
    assert mixed.category is None
    assert mixed.confidence == 0.5
    assert mixed.matched_groups == ["billing", "general"]

    none = match_keywords("Where is the status page?")
    assert none.category is None
    assert none.confidence == 0


def test_password_ticket_matches_the_sample_row():
    llm = FakeLLM()
    client = client_for(llm)
    response = client.post(
        "/api/tickets",
        json={"channel": "email", "subject": "How do I reset my password?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["ticket_id"].startswith("TKT-")
    assert len(body["ticket_id"]) == 12
    body["ticket_id"] = "TKT-TEST"
    assert body == {
        "ticket_id": "TKT-TEST",
        "channel": "email",
        "subject": "How do I reset my password?",
        "category": "general",
        "confidence": 1,
        "complexity": "low",
        "correct_team": "general",
        "assign_team": "general",
        "assigned_agent": "AGT-11",
        "misrouted": False,
        "priority": "low",
        "disposition": "auto_resolve",
        "draft": PASSWORD_DRAFT,
    }
    assert llm.calls == 2
    assert "short customer reply" not in llm.prompts[0]
    assert "disposition" in llm.prompts[1]


def test_account_subjects_stay_general_and_route_to_account():
    client = client_for()
    first = client.post(
        "/api/tickets",
        json={"channel": "portal", "subject": "Can I add more users to my plan?"},
    ).json()
    second = client.post(
        "/api/tickets",
        json={"ticket_id": "T-9", "channel": "email", "subject": "How to cancel my subscription?"},
    ).json()
    assert first["category"] == "general"
    assert first["complexity"] == "medium"
    assert first["correct_team"] == "account"
    assert first["assign_team"] == "account"
    assert first["assigned_agent"] == "AGT-08"
    assert first["disposition"] == "assigned"
    assert first["draft"]
    assert first["misrouted"] is False
    assert second["ticket_id"] == "T-9"
    assert second["correct_team"] == "account"
    assert second["assigned_agent"] == "AGT-09"
    assert second["complexity"] == "medium"


def test_critical_keywords_skip_priority_and_still_draft():
    llm = FakeLLM()
    client = client_for(llm)
    response = client.post(
        "/api/tickets",
        json={
            "ticket_id": "INC-1",
            "channel": "chat",
            "subject": "Security breach: production is completely down",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "critical"
    assert body["priority"] == "critical"
    assert body["complexity"] == "high"
    assert body["correct_team"] == "technical"
    assert body["assign_team"] == "technical"
    assert body["assigned_agent"] == "AGT-04"
    assert body["disposition"] == "escalate"
    assert body["draft"] == "We are looking into this now."
    assert body["misrouted"] is False
    assert llm.calls == 1
    assert "short customer reply" in llm.prompts[0]


def test_sso_is_high_complexity_and_escalates_on_technical():
    client = client_for()
    body = client.post(
        "/api/tickets",
        json={"channel": "email", "subject": "SSO login loop"},
    ).json()
    assert body["category"] == "technical"
    assert body["complexity"] == "high"
    assert body["disposition"] == "escalate"
    assert body["assign_team"] == "technical"
    assert body["assigned_agent"] == "AGT-04"

    webhook = client.post(
        "/api/tickets",
        json={"channel": "chat", "subject": "webhook retries are failing"},
    ).json()
    assert webhook["complexity"] == "medium"
    assert webhook["disposition"] == "assigned"
    assert webhook["assigned_agent"] == "AGT-05"


def test_two_groups_wait_and_resume_assigns_without_another_priority_call():
    llm = FakeLLM('{"priority": "high", "reason": "refund"}')
    client = client_for(llm)
    created = client.post(
        "/api/tickets",
        json=[
            {"channel": "email", "subject": "How do I reset my password?"},
            {"ticket_id": "B-1", "channel": "chat", "subject": "Need refund for cancelled features"},
        ],
    )
    assert created.status_code == 200
    rows = created.json()
    assert rows[0]["disposition"] == "auto_resolve"
    assert rows[1]["category"] is None
    assert rows[1]["confidence"] == 0.5
    assert rows[1]["complexity"] is None
    assert rows[1]["correct_team"] is None
    assert rows[1]["assign_team"] is None
    assert rows[1]["assigned_agent"] is None
    assert rows[1]["draft"] is None
    assert rows[1]["disposition"] is None
    assert rows[1]["misrouted"] is False
    assert rows[1]["priority"] == "high"
    assert llm.calls == 3

    reviewed = client.post("/api/tickets/B-1/resume", json={"category": "billing"})
    assert reviewed.status_code == 200
    body = reviewed.json()
    assert body["category"] == "billing"
    assert body["confidence"] == 1
    assert body["correct_team"] == "billing"
    assert body["assign_team"] == "billing"
    assert body["assigned_agent"] == "AGT-02"
    assert body["priority"] == "high"
    assert body["disposition"] == "assigned"
    assert body["draft"] == "We are looking into this now."
    assert llm.calls == 4
    assert client.get("/api/tickets").json()[1]["assigned_agent"] == "AGT-02"


def test_high_complexity_resume_escalates_onto_technical():
    client = client_for()
    waiting = client.post(
        "/api/tickets",
        json={"ticket_id": "S-1", "channel": "email", "subject": "Need a refund for the sso outage"},
    ).json()
    assert waiting["confidence"] == 0.5
    assert waiting["complexity"] == "high"
    assert waiting["assign_team"] is None

    resumed = client.post("/api/tickets/S-1/resume", json={"category": "billing"}).json()
    assert resumed["correct_team"] == "billing"
    assert resumed["assign_team"] == "technical"
    assert resumed["assigned_agent"] == "AGT-04"
    assert resumed["disposition"] == "escalate"
    assert resumed["misrouted"] is True


def test_resume_requires_a_waiting_ticket():
    client = client_for()
    client.post(
        "/api/tickets",
        json={"ticket_id": "G-1", "channel": "email", "subject": "How do I reset my password?"},
    )
    again = client.post("/api/tickets/G-1/resume", json={"category": "general"})
    assert again.status_code == 409
    missing = client.post("/api/tickets/nope/resume", json={"category": "billing"})
    assert missing.status_code == 404
    assert client.post("/api/tickets/G-1/resume", json={}).status_code == 400


def test_agent_store_down_parks_and_uses_the_template(tmp_path):
    llm = FakeLLM()
    client = client_for(llm, agent_csv=tmp_path / "missing.csv")
    assert client.get("/api/health").json() == {"status": "ok", "agent_store": "down"}

    critical = client.post(
        "/api/tickets",
        json={"channel": "email", "subject": "Possible data loss after the export"},
    ).json()
    billing = client.post(
        "/api/tickets",
        json={"channel": "email", "subject": "Please send the invoice again"},
    ).json()
    assert critical["assign_team"] == "technical"
    assert critical["assigned_agent"] is None
    assert critical["disposition"] == "escalate"
    assert critical["draft"] == "We see a critical incident and the technical team is taking it now."
    assert critical["misrouted"] is False
    assert billing["correct_team"] == "billing"
    assert billing["assign_team"] == "general"
    assert billing["assigned_agent"] is None
    assert billing["disposition"] == "assigned"
    assert billing["draft"] == "We have your billing request and the billing team will follow up."
    assert billing["misrouted"] is True
    assert llm.calls == 1


def test_bad_llm_output_keeps_the_ticket_moving():
    llm = FakeLLM(replies=["not json", "not json"])
    client = client_for(llm)
    row = client.post(
        "/api/tickets",
        json={"channel": "email", "subject": "How do I reset my password?"},
    )
    assert row.status_code == 200
    body = row.json()
    assert body["priority"] == "medium"
    assert body["category"] == "general"
    assert body["draft"] == PASSWORD_DRAFT
    assert body["disposition"] == "auto_resolve"
    assert body["assigned_agent"] == "AGT-11"

    timed_out = client_for(FakeLLM(replies=[LLMTransportError("timeout"), '{"draft": "Still here."}']))
    recovered = timed_out.post(
        "/api/tickets",
        json={"channel": "chat", "subject": "How do I reset my password?"},
    )
    assert recovered.status_code == 200
    assert recovered.json()["priority"] == "medium"
    assert recovered.json()["draft"] == "Still here."


def test_missing_model_is_500_and_does_not_store_the_ticket():
    client = client_for(NoModel())
    response = client.post(
        "/api/tickets",
        json={"channel": "chat", "subject": "webhook deliveries are failing"},
    )
    assert response.status_code == 500
    assert client.get("/api/tickets").json() == []


def test_invalid_ticket_rejects_the_whole_request():
    llm = FakeLLM()
    client = client_for(llm)
    response = client.post(
        "/api/tickets",
        json=[
            {"channel": "email", "subject": "How do I reset my password?"},
            {"channel": "sms", "subject": "Hello"},
        ],
    )
    assert response.status_code == 400
    assert llm.calls == 0
    missing = client.post("/api/tickets", json={"channel": "email", "subject": "   "})
    assert missing.status_code == 400
    assert client.post("/api/tickets", json={"subject": "Hello"}).status_code == 400


def test_csv_upload_uses_channel_subject_and_ticket_id():
    client = client_for()
    body = "ticket_id,Channel,Subject\nT-3,Portal,How do I reset my password?\n"
    response = client.post("/api/tickets", content=body, headers={"content-type": "text/csv"})
    assert response.status_code == 200
    row = response.json()[0]
    assert row["ticket_id"] == "T-3"
    assert row["channel"] == "portal"
    assert row["assigned_agent"] == "AGT-11"
    assert row["disposition"] == "auto_resolve"

    bad = "Channel,Subject\nphone,hello\n"
    assert client.post("/api/tickets", content=bad, headers={"content-type": "text/csv"}).status_code == 400


def test_prompts_ask_for_priority_and_draft_separately():
    prompt = build_priority_prompt("email", "How do I reset my password?", "general")
    assert "How do I reset my password?" in prompt
    assert "email" in prompt
    assert "general" in prompt
    assert '"category"' in prompt
    assert "do not return a draft" in prompt.lower()
    draft = build_draft_prompt(
        "How do I reset my password?",
        "general",
        "low",
        "general",
        "auto_resolve",
    )
    assert "auto_resolve" in draft
    assert "general" in draft
    assert parse_priority('```json\n{"priority": "low", "reason": "how-to"}\n```').priority == "low"
    assert parse_priority('{"priority": "urgent"}').priority == "medium"
    assert parse_priority("no json here").priority == "medium"
    assert parse_draft('{"draft": "Hello"}').draft == "Hello"
    assert parse_draft("nope").draft is None
    classified = parse_priority(
        '{"category": "technical", "priority": "critical", "reason": "api 500"}'
    )
    assert classified.category == "technical"
    assert classified.priority == "critical"
    assert parse_priority('{"category": "nope", "priority": "low"}').category is None


def test_llm_category_routes_a_subject_with_no_keyword():
    llm = FakeLLM(
        replies=[
            '{"category": "technical", "priority": "critical", "reason": "api 500"}',
            '{"draft": "We are looking at the 500s now."}',
        ]
    )
    client = client_for(llm)
    response = client.post(
        "/api/tickets",
        json={"channel": "email", "subject": "What to do for 500 error?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "technical"
    assert body["confidence"] == 1
    assert body["complexity"] == "medium"
    assert body["priority"] == "critical"
    assert body["correct_team"] == "technical"
    assert body["assign_team"] == "technical"
    assert body["assigned_agent"] == "AGT-04"
    assert body["disposition"] == "assigned"
    assert body["draft"] == "We are looking at the 500s now."
    assert llm.calls == 2


def test_repeated_correction_appends_a_keyword_for_the_next_ticket():
    client = client_for()
    for index in range(3):
        created = client.post(
            "/api/tickets",
            json={"ticket_id": f"C-{index}", "channel": "email", "subject": "kitten photo"},
        )
        assert created.json()["category"] is None
        recorded = client.post(
            f"/api/tickets/C-{index}/feedback",
            json={"correction": {"correct_team": "billing"}},
        )
        assert recorded.status_code == 200
        assert recorded.json()["correction"] == {"correct_team": "billing"}
        assert recorded.json()["outcome"] is None

    assert client.get("/api/tickets").json()[0]["category"] is None
    learned = client.post(
        "/api/tickets",
        json={"ticket_id": "C-9", "channel": "portal", "subject": "kitten photo"},
    ).json()
    assert learned["category"] == "billing"
    assert learned["confidence"] == 1
    assert learned["correct_team"] == "billing"
    assert learned["assigned_agent"] == "AGT-02"


def test_account_correction_is_learned_after_three_repeats():
    client = client_for()
    for index in range(2):
        client.post(
            "/api/tickets",
            json={"ticket_id": f"A-{index}", "channel": "chat", "subject": "move my workspace"},
        )
        client.post(
            f"/api/tickets/A-{index}/feedback",
            json={"correction": {"correct_team": "account"}},
        )
    not_yet = client.post(
        "/api/tickets",
        json={"ticket_id": "A-early", "channel": "email", "subject": "move my workspace"},
    ).json()
    assert not_yet["category"] is None

    client.post(
        "/api/tickets",
        json={"ticket_id": "A-2", "channel": "email", "subject": "move my workspace"},
    )
    client.post(
        "/api/tickets/A-2/feedback",
        json={"correction": {"correct_team": "account"}},
    )
    learned = client.post(
        "/api/tickets",
        json={"ticket_id": "A-3", "channel": "email", "subject": "move my workspace"},
    ).json()
    assert learned["category"] == "general"
    assert learned["correct_team"] == "account"
    assert learned["assign_team"] == "account"


def test_outcome_replaces_csat_and_escalation_for_the_next_assignment():
    client = client_for()
    subjects = ["invoice copy", "send the invoice", "where is the invoice", "invoice again"]
    ids = []
    for index, subject in enumerate(subjects[:1]):
        body = client.post(
            "/api/tickets",
            json={"ticket_id": f"O-{index}", "channel": "email", "subject": subject},
        ).json()
        ids.append(body["assigned_agent"])
    assert ids[0] == "AGT-02"
    outcome = client.post(
        "/api/tickets/O-0/feedback",
        json={
            "outcome": {
                "resolved": True,
                "resolution_hours": 4.1,
                "csat_score": 1,
                "escalated": True,
            }
        },
    )
    assert outcome.status_code == 200
    assert outcome.json()["outcome"]["csat_score"] == 1
    assert client.get("/api/tickets").json()[0]["assigned_agent"] == "AGT-02"

    later = []
    for index, subject in enumerate(subjects[1:], start=1):
        body = client.post(
            "/api/tickets",
            json={"ticket_id": f"O-{index}", "channel": "email", "subject": subject},
        ).json()
        later.append(body["assigned_agent"])
    assert later == ["AGT-03", "AGT-01", "AGT-03"]


def test_feedback_store_failure_leaves_rules_unchanged():
    client = client_for()
    client.app.state.triage.feedback_broken = True
    client.post(
        "/api/tickets",
        json={"ticket_id": "F-1", "channel": "email", "subject": "kitten photo"},
    )
    recorded = client.post(
        "/api/tickets/F-1/feedback",
        json={"correction": {"correct_team": "billing"}},
    )
    assert recorded.status_code == 200
    client.app.state.triage.feedback_broken = False
    for index in range(2):
        client.post(
            "/api/tickets",
            json={"ticket_id": f"F-ok-{index}", "channel": "email", "subject": "kitten photo"},
        )
        client.post(
            f"/api/tickets/F-ok-{index}/feedback",
            json={"correction": {"correct_team": "billing"}},
        )
    still = client.post(
        "/api/tickets",
        json={"ticket_id": "F-next", "channel": "email", "subject": "kitten photo"},
    ).json()
    assert still["category"] is None


def test_agent_tie_break_uses_open_tickets_then_csat_then_escalation():
    store = AgentStore(AGENT_CSV)
    store.agents = [
        AgentRecord(agent_id="A", team=Team.billing, avg_csat=4.5, escalation_rate=0.2, open_tickets=1),
        AgentRecord(agent_id="B", team=Team.billing, avg_csat=4.5, escalation_rate=0.2, open_tickets=0),
        AgentRecord(agent_id="C", team=Team.billing, avg_csat=4.9, escalation_rate=0.4, open_tickets=0),
        AgentRecord(agent_id="D", team=Team.billing, avg_csat=4.9, escalation_rate=0.1, open_tickets=0),
    ]
    assert store.pick(Team.billing).agent_id == "D"


def test_real_client_reports_missing_model(monkeypatch, tmp_path):
    from app.services import llm as llm_module

    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setattr(llm_module, "ENV_PATH", tmp_path / "missing.env")
    client = llm_module.LLMClient()
    with pytest.raises(MissingModelError):
        client.require_model()


def test_loaded_agents_match_the_design_groups():
    store = AgentStore(AGENT_CSV)
    by_team = {}
    for agent in store.agents:
        by_team.setdefault(agent.team.value, []).append(agent.agent_id)
    assert by_team == {
        "billing": ["AGT-01", "AGT-02", "AGT-03"],
        "technical": ["AGT-04", "AGT-05", "AGT-06", "AGT-07"],
        "account": ["AGT-08", "AGT-09", "AGT-10"],
        "general": ["AGT-11", "AGT-12"],
    }
    assert all(agent.open_tickets == 0 for agent in store.agents)


def test_dashboard_lists_rows_in_order():
    client = client_for()
    client.post(
        "/api/tickets",
        json=[
            {"ticket_id": "1", "channel": "Email", "subject": "invoice copy"},
            {"ticket_id": "2", "channel": "chat", "subject": "SSO login loop"},
        ],
    )
    listed = client.get("/api/tickets").json()
    assert [row["ticket_id"] for row in listed] == ["1", "2"]
    assert listed[0]["channel"] == "email"
    assert listed[0]["category"] == "billing"
    assert listed[0]["complexity"] == "medium"
    assert listed[1]["category"] == "technical"
    assert listed[1]["disposition"] == "escalate"
    assert listed[1]["assign_team"] == "technical"
