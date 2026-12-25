"""Request parsing for JSON tickets and the Channel/Subject CSV."""

import csv
import io
import json
import uuid

from app.models import Channel, TicketIn

CHANNELS = {item.value for item in Channel}


class BadRequest(Exception):
    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


def parse_json_body(raw: bytes) -> tuple[list[TicketIn], bool]:
    if not raw or not raw.strip():
        raise BadRequest("request body is required")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BadRequest("request body must be JSON") from exc
    if isinstance(payload, dict):
        return [parse_ticket(payload)], False
    if isinstance(payload, list):
        if not payload:
            return [], True
        tickets = []
        for index, item in enumerate(payload):
            try:
                tickets.append(parse_ticket(item, index))
            except BadRequest:
                raise
        return tickets, True
    raise BadRequest("request body must be a ticket object or a list of tickets")


def parse_csv_text(text: str) -> list[TicketIn]:
    if not text.strip():
        raise BadRequest("CSV is empty")
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise BadRequest("CSV must include Channel and Subject columns")
    fields = {_header_key(name): name for name in reader.fieldnames if name}
    if "channel" not in fields or "subject" not in fields:
        raise BadRequest("CSV must include Channel and Subject columns")
    tickets: list[TicketIn] = []
    for index, raw in enumerate(reader):
        normalized = {_header_key(key): value for key, value in raw.items() if key}
        ticket_id = normalized.get("ticket_id")
        data = {
            "channel": normalized.get("channel"),
            "subject": normalized.get("subject"),
        }
        if ticket_id is not None and str(ticket_id).strip():
            data["ticket_id"] = str(ticket_id).strip()
        try:
            tickets.append(parse_ticket(data))
        except BadRequest as exc:
            raise BadRequest(f"row {index + 1}: {exc.detail}") from exc
    return tickets


def parse_ticket(data: object, index: int | None = None) -> TicketIn:
    prefix = f"ticket at index {index}: " if index is not None else ""
    if not isinstance(data, dict):
        raise BadRequest(prefix + "ticket must be an object")
    if "channel" not in data or data["channel"] is None or data["channel"] == "":
        raise BadRequest(prefix + "channel is required")
    if "subject" not in data or data["subject"] is None:
        raise BadRequest(prefix + "subject is required")
    channel = data["channel"]
    if not isinstance(channel, str):
        raise BadRequest(prefix + "channel must be email, chat, or portal")
    channel = channel.strip().lower()
    if channel not in CHANNELS:
        raise BadRequest(prefix + "channel must be email, chat, or portal")
    subject = data["subject"]
    if not isinstance(subject, str):
        raise BadRequest(prefix + "subject must be a non-empty string")
    if not subject.strip():
        raise BadRequest(prefix + "subject must be a non-empty string")
    ticket_id = data.get("ticket_id")
    if ticket_id is not None and not isinstance(ticket_id, str):
        ticket_id = str(ticket_id)
    if isinstance(ticket_id, str):
        ticket_id = ticket_id.strip() or None
    if ticket_id is None:
        ticket_id = new_ticket_id()
    return TicketIn(ticket_id=ticket_id, channel=Channel(channel), subject=subject)


def new_ticket_id() -> str:
    return "TKT-" + uuid.uuid4().hex[:8].upper()


def _header_key(name: str) -> str:
    return name.strip().lower().replace(" ", "_")
