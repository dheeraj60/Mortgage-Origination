from fastapi import FastAPI
from config.settings import settings
from api.routes import api_router

app = FastAPI(
    title="LangGraph Agents API",
    version="1.0.0",
    description="Minimal FastAPI setup for modular LangGraph agents."
)

app.include_router(api_router, prefix="/api")


@app.get("/")
async def root() -> dict:
    return {
        "message": "LangGraph Agents API is running",
        "deployment_name": settings.DEPLOYMENT_NAME or "not-configured",
        "api_version": settings.API_VERSION or "not-configured",
    }


@app.get("/health")
async def health_check() -> dict:
    return {
        "status": "ok",
        "endpoint_configured": bool(settings.ENDPOINT),
        "api_key_configured": bool(settings.API_KEY),
    }