from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.services.llm import LLMClient
from app.services.triage import TriageService


def build_app(service: TriageService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "triage", None) is None:
            app.state.triage = service if service is not None else TriageService(llm=LLMClient())
        yield

    app = FastAPI(title="Customer Support Triage", version="1.0.0", lifespan=lifespan)
    app.state.triage = service if service is not None else TriageService(llm=LLMClient())
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = build_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
