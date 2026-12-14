import asyncio
import os
from collections import deque
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .config import Settings
from .providers import Providers
from .review import PUBLIC_DAILY_REVIEW_LIMIT, router


class Health(BaseModel):
    status: str
    providers_configured: bool
    transcription_enabled: bool
    public_review_limit_per_24h_per_instance: int | None


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if os.getenv("FASTAPICLOUD_DEPLOYMENT_ID"):
            from .weights import install

            await asyncio.to_thread(install)
        async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=10)) as http:
            app.state.providers = Providers(config, http)
            app.state.review_lock = asyncio.Lock()
            app.state.review_starts = deque()
            app.state.review_jobs = {}
            app.state.review_tasks = set()
            try:
                yield
            finally:
                tasks = tuple(app.state.review_tasks)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    app = FastAPI(title="AI Episode Reviewer", version="0.1.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"]
        + ([config.frontend_origin] if config.frontend_origin else []),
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
            public_review_limit_per_24h_per_instance=(
                PUBLIC_DAILY_REVIEW_LIMIT
                if config.frontend_origin or os.getenv("FASTAPICLOUD_DEPLOYMENT_ID")
                else None
            ),
        )

    return app


app = create_app()
