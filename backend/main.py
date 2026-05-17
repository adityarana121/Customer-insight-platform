import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from database import init_db
from config import settings
from routers import tickets, insights

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("main")


def _validate_config() -> None:
    """
    Fail fast on missing required configuration.
    Raises RuntimeError so the server refuses to start rather than
    silently producing fallback results for every ticket.
    """
    missing = []
    if not settings.groq_api_key:
        missing.append("GROQ_API_KEY")
    if missing:
        raise RuntimeError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Add them to your .env file and restart."
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Replaces the deprecated @app.on_event('startup') pattern."""
    logger.info("Starting up — validating configuration...")
    _validate_config()
    logger.info("Configuration OK.")

    logger.info("Initialising database...")
    init_db()
    logger.info("Database ready.")

    yield  # Application runs here

    logger.info("Shutting down.")


app = FastAPI(
    title="Customer Support Insight Platform",
    description="AI-powered support ticket analysis with Groq LLM + ChromaDB RAG",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(tickets.router)
app.include_router(insights.router)

@app.get("/health/groq")
def groq_health():
    """Ping Groq with a minimal request to verify connectivity + model."""
    import ai_pipeline
    try:
        reply = ai_pipeline._call_groq(
            messages=[{"role": "user", "content": "Reply with only the word OK."}],
            max_tokens=5,
        )
        return {
            "status": "ok",
            "model": settings.groq_model,
            "response": reply,
        }
    except Exception as exc:
        return {
            "status": "error",
            "model": settings.groq_model,
            "error": str(exc),
        }

@app.get("/")
def health():
    return {"status": "ok", "service": "Customer Support Insight Platform"}