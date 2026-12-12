import asyncio
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .config import Settings
from .providers import Providers
from .review import router


class Health(BaseModel):
    status: str
    providers_configured: bool
    transcription_enabled: bool


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=10)) as http:
            app.state.providers = Providers(config, http)
            app.state.review_lock = asyncio.Lock()
            yield

    app = FastAPI(title="AI Episode Reviewer", version="0.1.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.include_router(router)

    @app.get("/health")
    async def health() -> Health:
        """Configuration presence only. Never calls or bills a provider."""
        return Health(
            status="ok",
            providers_configured=config.configured,
            transcription_enabled=config.transcription_enabled,
        )

    return app


app = create_app()
