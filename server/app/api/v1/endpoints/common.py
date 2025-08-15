from fastapi import APIRouter
from fastapi import File, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Generic, TypeVar, Any

import os
from os import path
import shutil
import uuid

def temppath(suffix: str):
    # endpoint(dirname) -> api -> app -> server -> tcm -> temp
    return path.join(path.dirname(path.abspath(__file__)), '../../../../temp', suffix)


T = TypeVar('T')

class ResponseModel(BaseModel, Generic[T]):
    status: int
    message: str
    data: T | None = None

    @classmethod
    def success(cls, data: T | None = None, message: str = "Success"):
        return cls(status=200, message=message, data=data)
    
    @classmethod
    def error(cls, message: str = "Error", status: int = 500):
        return cls(status=status, message=message, data=None)


def success(data: T | None = None, message: str = "Success") -> ResponseModel[T]:
    """
    Helper function to create a success response.
    """
    return ResponseModel.success(data, message)

def error(message: str = "Error", status: int = 500) -> ResponseModel[None]:
    """
    Helper function to create an error response.
    """
    return ResponseModel.error(message, status)


router = APIRouter()


@router.post("/upload", response_model=ResponseModel[str], summary="上传文件")
async def upload_file(file: UploadFile = File(...)):
    upload_dir = temppath('upload')
    os.makedirs(upload_dir, exist_ok=True)
    
    # 生成UUID文件名并保留原始扩展名
    original_extension = str(file.filename).split('.')[-1]
    new_filename = f"{uuid.uuid4()}.{original_extension}"
    
    file_location = os.path.join(upload_dir, new_filename)
    with open(file_location, "wb+") as file_object:
        shutil.copyfileobj(file.file, file_object)
    file_url = f"/upload/{new_filename}"
    return ResponseModel.success(data=file_url)

@router.get("/upload/{file_path:path}")
async def download_file(file_path: str):
    upload_dir = temppath('upload')
    file_location = os.path.join(upload_dir, file_path)
    
    # 防止路径遍历攻击
    if not os.path.abspath(file_location).startswith(os.path.abspath(upload_dir)):
        return ResponseModel.error(message="Invalid file path", status=403)
    
    if not os.path.exists(file_location) or not os.path.isfile(file_location):
        return ResponseModel.error(message="File not found", status=404)
    
    return FileResponse(file_location)