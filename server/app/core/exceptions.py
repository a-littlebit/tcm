from fastapi import Request, HTTPException, FastAPI
from fastapi.responses import JSONResponse
from app.api.v1.endpoints.common import error

import logging
import traceback

logger = logging.getLogger(__name__)

def handle_exception(app: FastAPI):
    """
    Register exception handlers for the FastAPI application.
    """
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        # 记录详细堆栈到日志
        logger.error(
            f"捕获HTTP异常: {type(exc).__name__}",
            exc_info=(type(exc), exc, exc.__traceback__),  # 关键参数
            extra={"request": request}
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=error(message=exc.detail, status=exc.status_code).dict()
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        # 记录详细堆栈到日志
        logger.error(
            f"捕获未处理异常: {type(exc).__name__}",
            exc_info=(type(exc), exc, exc.__traceback__),  # 关键参数
            extra={"request": request}
        )
        return JSONResponse(
            status_code=500,
            content=error(message=str(exc), status=500).dict()
        )