"""Agents loaded from dataset/agent_performance.csv. open_tickets starts at 0."""

import csv
from pathlib import Path

from app.models import AgentRecord, Category, Team

TEAM_BY_CATEGORY: dict[Category, Team] = {
    Category.billing: Team.billing,
    Category.technical: Team.technical,
    Category.critical: Team.technical,
    Category.general: Team.general,
}


class AgentStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.available = False
        self.agents: list[AgentRecord] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            self.available = False
            self.agents = []
            return
        try:
            with self.path.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None:
                    raise ValueError("agent csv has no header")
                fields = {(name or "").strip().lower() for name in reader.fieldnames}
                required = {"agent_id", "team", "avg_csat", "escalation_rate"}
                if not required.issubset(fields):
                    raise ValueError("agent csv is missing required columns")
                agents: list[AgentRecord] = []
                for raw in reader:
                    row = {(key or "").strip().lower(): (value or "").strip() for key, value in raw.items()}
                    if not row.get("agent_id"):
                        continue
                    agents.append(
                        AgentRecord(
                            agent_id=row["agent_id"],
                            team=Team(row["team"].lower()),
                            avg_csat=float(row["avg_csat"]),
                            escalation_rate=float(row["escalation_rate"]),
                            open_tickets=0,
                        )
                    )
        except (OSError, ValueError, KeyError):
            self.available = False
            self.agents = []
            return
        if not agents:
            self.available = False
            self.agents = []
            return
        self.agents = agents
        self.available = True

    def for_team(self, team: Team) -> list[AgentRecord]:
        return [agent for agent in self.agents if agent.team is team]

    def pick(self, team: Team) -> AgentRecord | None:
        """Lowest open_tickets, then higher avg_csat, then lower escalation_rate."""
        if not self.available:
            return None
        candidates = self.for_team(team)
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda agent: (agent.open_tickets, -agent.avg_csat, agent.escalation_rate),
        )

    def claim(self, agent: AgentRecord) -> None:
        agent.open_tickets += 1

    def release(self, agent_id: str) -> None:
        for agent in self.agents:
            if agent.agent_id == agent_id and agent.open_tickets > 0:
                agent.open_tickets -= 1
                return
