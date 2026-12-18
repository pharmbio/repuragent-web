'''Entry point: one FastAPI app serves the API, the pages and their assets.

There is no separate frontend service. The pages are static HTML, CSS and JavaScript in
`app/web/static/`, mounted by the same process that runs the agents, so the whole
product ships as one image and talks to Postgres through `DATABASE_URL`.
'''

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from app.auth_routes import AUTH_ROUTER
from app.config import APP_TITLE, SERVER_HOST, SERVER_PORT, SUPERVISOR_MODEL, logger
from app.web import case_studies
from app.web.api import API
from app.web.security import AUTH_SERVICE, optional_user
from backend.db import (
    close_async_pool,
    close_postgres_checkpointer,
    get_async_pool,
    get_postgres_checkpointer,
)
from backend.utils.chat_models import check_llm_connectivity
from backend.utils.retention import retention_worker

STATIC_ROOT = Path(__file__).resolve().parent / "static"

# Page name -> file. `/workspace` is the only one that needs a session.
PAGES = {
    "login": "login.html",
    "workspace": "workspace.html",
    "case-study": "case-study.html",
    "documentation": "documentation.html",
}


@asynccontextmanager
async def _lifespan(_: FastAPI):
    '''Open the database, verify the schema, reach the LLM, start the retention worker.

    Doing this at startup rather than lazily means a misconfigured `DATABASE_URL`
    fails on boot with one clear error, instead of surfacing as a broken sign-in later.
    The LLM check is the same idea and deliberately not fatal: the service being
    briefly unreachable should not stop the app from serving its pages.

    Parameters:
    ---------
    _ (FastAPI): the app, which this hook does not need.

    Returns:
    ----------
    lifespan (async generator): yields once the pool is open, the schema applied and the retention worker started.
    '''

    await get_async_pool()
    await AUTH_SERVICE.repo.ensure_schema()
    await get_postgres_checkpointer()
    await check_llm_connectivity(SUPERVISOR_MODEL)
    await retention_worker.start()
    logger.info("%s ready on %s:%s", APP_TITLE, SERVER_HOST, SERVER_PORT)
    try:
        yield
    finally:
        await retention_worker.stop()
        await close_postgres_checkpointer()
        await close_async_pool()


def _page(name: str) -> FileResponse:
    # Pages are small and change with deploys; the assets they load are cached.
    return FileResponse(STATIC_ROOT / PAGES[name], headers={"Cache-Control": "no-cache"})


def create_fastapi_app() -> FastAPI:
    application = FastAPI(title=APP_TITLE, lifespan=_lifespan, docs_url=None, redoc_url=None)
    # Email verification and password reset arrive as plain page loads from a link.
    application.include_router(AUTH_ROUTER)
    application.include_router(API)
    application.include_router(case_studies.ROUTER)

    @application.get("/", include_in_schema=False)
    async def root(request: Request) -> Response:
        user = await optional_user(request)
        return RedirectResponse("/workspace" if user else "/login", status_code=302)

    @application.get("/login", include_in_schema=False)
    async def login_page(request: Request) -> Response:
        if await optional_user(request):
            return RedirectResponse("/workspace", status_code=302)
        return _page("login")

    @application.get("/workspace", include_in_schema=False)
    async def workspace_page(request: Request) -> Response:
        if not await optional_user(request):
            return RedirectResponse("/login", status_code=302)
        return _page("workspace")

    @application.get("/case-study", include_in_schema=False)
    async def case_study_page() -> Response:
        return _page("case-study")

    @application.get("/documentation", include_in_schema=False)
    async def documentation_page() -> Response:
        return _page("documentation")

    @application.get("/resources", include_in_schema=False)
    async def resources_redirect() -> Response:
        # The page used to live here; keep old links working.
        return RedirectResponse("/documentation", status_code=301)

    @application.get("/health", include_in_schema=False)
    async def health() -> dict:
        return {"status": "ok"}

    case_studies.mount_files(application)
    application.mount("/static", StaticFiles(directory=STATIC_ROOT), name="static")
    return application


def launch() -> None:
    uvicorn.run(create_fastapi_app(), host=SERVER_HOST, port=SERVER_PORT, log_level="info")


__all__ = ["create_fastapi_app", "launch"]
