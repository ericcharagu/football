
import asyncio
from contextlib import asynccontextmanager
from concurrent.futures import ProcessPoolExecutor

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from loguru import logger
from middleware.auth_middleware import auth_middleware
from config import settings
from routers import (
    auth,
    analysis,

    webhooks,
    internal,
    dashboard,
)  # Import all your routers
MAX_WORKERS=6

# =============================================================================
# LIFESPAN MANAGER
# =============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manages application-wide startup and shutdown events."""
    try:
        logger.info("Application starting up...")

        # Initialize and assign the process pool for YOLO tasks
        process_pool = ProcessPoolExecutor(max_workers=MAX_WORKERS)
        app.state.process_pool = process_pool  # Store on app state
        logger.info(f"Process pool initialized with {MAX_WORKERS} workers.")

        # Yield control to the application
        yield {
            "process_pool": process_pool
        }

    finally:
        # Shutdown cleanup
        logger.info("Application shutting down...")
        process_pool.shutdown(wait=True)
        logger.info("Process pool shutdown complete.")
    # Start background tasks for camera processing


# =============================================================================
# FASTAPI APP INITIALIZATION AND ASSEMBLY
# =============================================================================

# Initialize the FastAPI app with the lifespan manager
app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)

# 1. Add Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Auth Middleware
app.middleware("http")(auth_middleware)

# 2. Mount Static Files and Templates
#app.mount("/static", StaticFiles(directory="./static"), name="static")
templates = Jinja2Templates(directory="templates")

# 3. Include Routers
# This is where you connect all your endpoint logic.
app.include_router(auth.router)
app.include_router(analysis.router)
app.include_router(webhooks.router)
app.include_router(internal.router)
app.include_router(dashboard.router)


# 4. Add a simple root endpoint for a basic health check
@app.get("/")
async def root(request: Request):
    """Root endpoint to confirm the API is running."""
    return {
        "message": "Welcome to the Football Analytics API",
        "docs_url": request.url_for("swagger_ui_html"),
    }