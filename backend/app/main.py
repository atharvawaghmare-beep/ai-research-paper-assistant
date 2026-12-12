import logging
from contextlib import asynccontextmanager

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.config.settings import get_settings
from app.rate_limit import limiter
from app.services.notification_service import run_alert_job
from app.routers import analytics_router, auth_router, comparisons_router, chat_router, health_router, notifications_router, papers_router, users_router

# Schema management lives in Alembic now (see backend/alembic/), not here.
# Run `alembic upgrade head` before starting the app.

# Uvicorn configures its own loggers but leaves everything else at the default
# WARNING level, which would silently swallow app.llm's per-request latency/token
# logs — bump just this app's namespace to INFO rather than every third-party
# library's (avoids drowning the console in httpx/sqlalchemy chatter).
logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("app").setLevel(logging.INFO)

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    scheduler = BackgroundScheduler(timezone="UTC")
    scheduler.add_job(
        run_alert_job,
        "interval",
        hours=settings.notification_check_interval_hours,
        id="paper-alert-scan",
        replace_existing=True,
    )
    scheduler.start()
    if settings.warmup_on_startup:
        # Loads the models in the background (WARMUP_ON_STARTUP=false = load on first use, as before).
        from app.services.warmup_service import start_warmup_thread

        start_warmup_thread()
    try:
        yield
    finally:
        scheduler.shutdown(wait=False)

app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(health_router, prefix=settings.api_prefix, tags=["health"])
app.include_router(auth_router, prefix=settings.api_prefix, tags=["auth"])
app.include_router(papers_router, prefix=settings.api_prefix, tags=["papers"])
app.include_router(chat_router, prefix=settings.api_prefix, tags=["chat"])
app.include_router(users_router, prefix=settings.api_prefix, tags=["users"])
app.include_router(analytics_router, prefix=settings.api_prefix, tags=["analytics"])
app.include_router(notifications_router, prefix=settings.api_prefix, tags=["notifications"])
app.include_router(comparisons_router, prefix=settings.api_prefix, tags=["comparisons"])


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Full-stack starter API"}