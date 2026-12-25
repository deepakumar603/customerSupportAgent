# Customer Support Triage

A FastAPI service that classifies customer-support tickets, assigns them to a team and agent, estimates priority, drafts a reply, and selects a disposition. Tickets can be submitted as JSON or CSV. Results are available from the API as dashboard-ready rows.

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/) running locally
- An Ollama model available locally (the example below uses `llama3.2`)

## Setup

From the project root:

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Install Ollama if needed, then download a model:

   ```bash
   ollama pull llama3.2
   ```

   Make sure the Ollama service is running. On macOS, launching the Ollama app normally starts it. If it is not running, start it in a separate terminal with `ollama serve`.

4. Create the local environment file if you do not already have one, then set the model name to match the model you pulled:

   ```bash
   cp .env.example .env
   ```

   Set the value in `.env`:

   ```env
   LLM_MODEL=llama3.2
   ```

   The application reads this setting from the project-root `.env` file. Critical-keyword tickets skip the priority model call; assigned tickets still use the model to draft a reply.

## Run the API

With the virtual environment active and Ollama running, start the development server:

```bash
uvicorn app.main:app --reload
```

The service listens at `http://127.0.0.1:8000`. Interactive API documentation is at `http://127.0.0.1:8000/docs`.

Check that the service and agent data are available:

```bash
curl http://127.0.0.1:8000/api/health
```

A healthy response looks like:

```json
{"status":"ok","agent_store":"up"}
```

## Submit tickets

### One ticket (JSON)

```bash
curl -X POST http://127.0.0.1:8000/api/tickets \
  -H 'Content-Type: application/json' \
  -d '{"channel":"email","subject":"How do I reset my password?"}'
```

### Multiple tickets (JSON)

```bash
curl -X POST http://127.0.0.1:8000/api/tickets \
  -H 'Content-Type: application/json' \
  -d '[{"channel":"email","subject":"How do I reset my password?"},{"channel":"chat","subject":"Need a refund for an invoice"}]'
```

Each ticket requires a `channel` (`email`, `chat`, or `portal`) and a non-empty `subject`. `ticket_id` is optional; the service creates one when it is omitted.

### Tickets from CSV

CSV input must contain `Channel` and `Subject` columns. A `ticket_id` column is optional. For example:

```csv
ticket_id,Channel,Subject
T-101,email,How do I reset my password?
T-102,chat,Need a refund for an invoice
```

Upload a CSV file:

```bash
curl -X POST http://127.0.0.1:8000/api/tickets/csv \
  -F 'file=@tickets.csv'
```

Alternatively, send the CSV as the raw request body to `/api/tickets` or `/api/tickets/csv` with `Content-Type: text/csv`.

The supplied `dataset/agent_performance.csv` contains the agent roster and performance scores used for assignments. Provide your ticket CSV separately; the repository does not include the historical ticket CSV described in the design notes.

## Other endpoints

- `GET /api/tickets` — list ticket results created since the service started.
- `POST /api/tickets/{ticket_id}/resume` — submit a human-reviewed category for a ticket waiting for review. JSON body: `{"category":"billing"}` (valid categories: `billing`, `technical`, `general`, `critical`).
- `POST /api/tickets/{ticket_id}/feedback` — record a routing correction or agent outcome. See `/docs` for the request fields and validation.

Tickets with low classification confidence wait for review; resume them using their returned `ticket_id`. The in-memory ticket list and feedback state reset when the process restarts.

## Run tests

```bash
pytest
```

The test suite uses a fake LLM, so it does not require Ollama to be running.
