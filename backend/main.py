import logging
from pathlib import Path

from fastapi import FastAPI, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi import Request, HTTPException
from fastapi.responses import HTMLResponse

from backend.api.routes import router as api_router
from backend.config import settings


# Logging Configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# FastAPI App Initialization
app = FastAPI(
    title=settings.APP_NAME,
    description="RAG API",
    version="0.1.0",
)


# CORS Setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# API Routing
app.include_router(api_router, prefix="/api")


# Static Files and Frontend
static_dir = Path("frontend").absolute()
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/")
async def read_root(request: Request) -> HTMLResponse:
    index_path = static_dir / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read(), status_code=200)


# Startup Event
@app.on_event("startup")
async def startup_event():
    logger.info("App starting...")
    # try:
    #     # Check connection to Ollama or any required model service
    #     # Example: requests.get(settings.OLLAMA_BASE_URL) # Requires installing requests
    #     pass
    # except Exception as e:
    #     logger.warning(f"Failed to connect to Ollama: {e}")
    # if not settings.EMBEDDING_MODEL:
    #     logger.warning("Embedding model is missing.")


# Shutdown Event
@app.on_event("shutdown")
async def shutdown_event():
    logger.info("App shutting down...")


# Uvicorn Launcher
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.HOST, port=settings.PORT, reload=True)
