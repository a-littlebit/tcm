from fastapi import Request, HTTPException, FastAPI
from fastapi.responses import JSONResponse
from app.api.v1.endpoints.common import error

def handle_exception(app: FastAPI):
    """
    Register exception handlers for the FastAPI application.
    """
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content=error(message=exc.detail, status=exc.status_code).dict()
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        return JSONResponse(
            status_code=500,
            content=error(message=str(exc), status=500).dict()
        )