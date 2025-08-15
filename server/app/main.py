import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from app.core.exceptions import handle_exception
from app.api.v1.api import api_router
from app.core.config import settings
from pathlib import Path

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

static_dir = Path(os.path.join(os.path.dirname(__file__), '../../webstatic'))

# # 挂载静态文件目录（处理CSS、JS、图片等资源）
# app.mount(
#     "/", 
#     StaticFiles(
#         directory=static_dir,
#         html=True
#     ), 
#     name="static"
# )


# 处理所有前端路由（支持Web History模式）
@app.get("/{full_path:path}")
async def serve_spa(full_path: str):
    # 构建请求的文件路径
    file_path = static_dir / full_path

    print(file_path)
    print(static_dir)
    
    # 情况1：如果请求的是具体文件且存在，则直接返回该文件
    if file_path.exists() and file_path.is_file():
        return FileResponse(file_path)
    
    # 情况2：如果请求的是目录且存在index.html，则返回该目录下的index.html
    if file_path.is_dir() and (file_path / "index.html").exists():
        return FileResponse(file_path / "index.html")
    
    # 情况3：所有其他情况都返回根目录的index.html，由前端路由处理
    return FileResponse(static_dir / "index.html")