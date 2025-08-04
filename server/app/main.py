import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.core.exceptions import handle_exception
from app.api.v1.api import api_router
from app.core.config import settings

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="中医症状与方剂知识图谱API服务",
    version="1.0.0",
    openapi_url=f"{settings.API_V1_STR}/openapi.json"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载API路由
app.include_router(api_router, prefix=settings.API_V1_STR)


handle_exception(app)

@app.get("/")
async def root():
    return {
        "message": "中医症状与方剂知识图谱API服务",
        "version": "1.0.0",
        "api_docs": f"{settings.API_V1_STR}/docs"
    }