from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import JSONResponse

from app.models import Category, FeedbackCorrection, FeedbackOutcome, Team
from app.services.ingest import BadRequest, parse_csv_text, parse_json_body
from app.services.llm import LLMTransportError, MissingModelError
from app.services.triage import FeedbackError, NotWaiting, TriageService

router = APIRouter(prefix="/api")


def _service(request: Request) -> TriageService:
    return request.app.state.triage


def _error(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": detail})


@router.get("/health")
def health(request: Request) -> dict:
    store = "up" if _service(request).agents.available else "down"
    return {"status": "ok", "agent_store": store}


@router.get("/tickets")
def list_tickets(request: Request) -> list[dict]:
    return [row.public() for row in _service(request).rows]


@router.post("/tickets")
async def create_tickets(request: Request):
    content_type = request.headers.get("content-type", "")
    try:
        if "text/csv" in content_type:
            text = (await request.body()).decode("utf-8-sig")
            tickets = parse_csv_text(text)
            many = True
        else:
            tickets, many = parse_json_body(await request.body())
    except BadRequest as exc:
        return _error(400, exc.detail)
    except UnicodeDecodeError:
        return _error(400, "CSV must be UTF-8")

    try:
        rows = _service(request).triage_many(tickets)
    except MissingModelError:
        return _error(500, "LLM_MODEL is not set")
    except LLMTransportError:
        return _error(502, "LLM request failed")

    public = [row.public() for row in rows]
    if many:
        return public
    return public[0]


@router.post("/tickets/csv")
async def create_tickets_from_csv(
    request: Request,
    file: UploadFile | None = File(default=None),
):
    try:
        if file is not None:
            raw = await file.read()
            text = raw.decode("utf-8-sig")
        else:
            text = (await request.body()).decode("utf-8-sig")
        tickets = parse_csv_text(text)
    except BadRequest as exc:
        return _error(400, exc.detail)
    except UnicodeDecodeError:
        return _error(400, "CSV must be UTF-8")

    try:
        rows = _service(request).triage_many(tickets)
    except MissingModelError:
        return _error(500, "LLM_MODEL is not set")
    except LLMTransportError:
        return _error(502, "LLM request failed")
    return [row.public() for row in rows]


@router.post("/tickets/{ticket_id}/resume")
async def resume_ticket(ticket_id: str, request: Request):
    try:
        payload = await request.json()
    except Exception:
        return _error(400, "request body must be JSON")
    if not isinstance(payload, dict):
        return _error(400, "request body must be an object")
    raw_category = payload.get("category")
    if not isinstance(raw_category, str) or not raw_category.strip():
        return _error(400, "category is required")
    try:
        category = Category(raw_category.strip().lower())
    except ValueError:
        return _error(400, "category must be billing, technical, general, or critical")
    try:
        row = _service(request).resume(ticket_id, category)
    except MissingModelError:
        return _error(500, "LLM_MODEL is not set")
    except KeyError:
        return _error(404, "ticket not found")
    except NotWaiting:
        return _error(409, "ticket is not waiting for review")
    except LLMTransportError:
        return _error(502, "LLM request failed")
    return row.public()


@router.post("/tickets/{ticket_id}/feedback")
async def record_feedback(ticket_id: str, request: Request):
    try:
        payload = await request.json()
    except Exception:
        return _error(400, "request body must be JSON")
    if not isinstance(payload, dict):
        return _error(400, "request body must be an object")
    if "correction" not in payload and "outcome" not in payload:
        return _error(400, "correction or outcome is required")
    try:
        correction = _parse_correction(payload.get("correction"))
        outcome = _parse_outcome(payload.get("outcome"))
    except BadRequest as exc:
        return _error(400, exc.detail)
    if correction is None and outcome is None:
        return _error(400, "correction or outcome is required")
    try:
        event = _service(request).feedback(ticket_id, correction, outcome)
    except KeyError:
        return _error(404, "ticket not found")
    except FeedbackError as exc:
        return _error(400, exc.detail)
    return event.public()


def _parse_correction(raw: object) -> FeedbackCorrection | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise BadRequest("correction must be an object")
    category = None
    correct_team = None
    if raw.get("category") not in (None, ""):
        try:
            category = Category(str(raw["category"]).strip().lower())
        except ValueError as exc:
            raise BadRequest("category must be billing, technical, general, or critical") from exc
    if raw.get("correct_team") not in (None, ""):
        try:
            correct_team = Team(str(raw["correct_team"]).strip().lower())
        except ValueError as exc:
            raise BadRequest("correct_team must be billing, technical, general, or account") from exc
    if category is None and correct_team is None:
        raise BadRequest("correction needs correct_team or category")
    return FeedbackCorrection(category=category, correct_team=correct_team)


def _parse_outcome(raw: object) -> FeedbackOutcome | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise BadRequest("outcome must be an object")
    missing = [key for key in ("resolved", "resolution_hours", "csat_score", "escalated") if key not in raw]
    if missing:
        raise BadRequest("outcome is missing " + ", ".join(missing))
    if not isinstance(raw["resolved"], bool) or not isinstance(raw["escalated"], bool):
        raise BadRequest("resolved and escalated must be booleans")
    try:
        hours = float(raw["resolution_hours"])
        csat = float(raw["csat_score"])
    except (TypeError, ValueError) as exc:
        raise BadRequest("resolution_hours and csat_score must be numbers") from exc
    return FeedbackOutcome(
        resolved=raw["resolved"],
        resolution_hours=hours,
        csat_score=csat,
        escalated=raw["escalated"],
    )
