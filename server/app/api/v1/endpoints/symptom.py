from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Body
from typing import List, Dict, Any
import io
from py2neo import Graph
from pydantic import BaseModel, RootModel
from app.core.db import get_db
from graphapi.symptom import get_symptom_types, get_symptoms_by_type, count_symptoms_by_type
from rag.symtom_match import get_matched_symptoms
from rag.tongue import predict_image_labels as predict_tongue_labels, get_symptoms_by_tongue_labels
from .common import ResponseModel, success, error

from app.util.symptom_search import get_similar_symptoms
from app.util.audio_transcribe import transcribe_audio

router = APIRouter()


class SymptomTypeResponse(BaseModel):
    name: str
    id: int


class SymptomTypeGroupResponse(RootModel):
    root: Dict[str, List[SymptomTypeResponse]]


class SymptomResponse(BaseModel):
    name: str
    id: int
    aliases: List[str]


@router.get("/types", response_model=ResponseModel[SymptomTypeGroupResponse], summary="获取所有症状类型")
def read_symptom_types(db: Graph = Depends(get_db)):
    """
    获取所有症状类型及其层级结构
    - 一级分类为键，二级分类列表为值
    - 每个二级分类包含名称和ID
    """

    return success(get_symptom_types(db))


@router.get("/types/{symptom_type_id}", response_model=ResponseModel[List[SymptomResponse]], summary="获取指定类型下的症状列表")
def read_symptoms_by_type_id(
    symptom_type_id: int,
    db: Graph = Depends(get_db)
):
    """
    根据症状类型ID获取该类型下的症状列表
    - 参数: symptom_type_id - 症状类型ID
    - 参数: skip - 分页起始位置
    - 参数: limit - 每页数量
    - 返回: 症状列表，包含名称、ID和别名
    """

    return success(get_symptoms_by_type(db, symptom_type_id))


@router.get("/search", response_model=ResponseModel[List[SymptomResponse]], summary="根据症状名称搜索症状")
def search_symptoms(
    name: str
):
    """
    根据症状名称搜索症状
    - 参数: name - 症状名称
    - 返回: 症状列表，包含名称、ID和别名
    """
    return success(get_similar_symptoms(name))


@router.post("/tongue/recognize", response_model=ResponseModel[List[SymptomResponse]], summary="舌象识别症状")
async def recognize_symptoms_tongue(
    graph: Graph = Depends(get_db),
    file: UploadFile = File(...)
):
    """
    舌象识别症状
    - 参数: file - 舌象图片文件
    - 返回: 症状列表
    """
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="请上传图片文件")
    content = await file.read()
    buffer = io.BytesIO(content)
    labels = predict_tongue_labels(buffer)
    symptoms = get_symptoms_by_tongue_labels(graph, labels)

    return success(symptoms)


@router.post('/match', response_model=ResponseModel[List[SymptomResponse]], summary="匹配症状")
async def match_endpoint(
    inputs: List[str] = Body(...)
):
    return success(get_matched_symptoms(inputs))


@router.post("/transcribe", response_model=ResponseModel[str], summary="语音转文字")
async def transcribe_audio_endpoint(audio: UploadFile = File(...)):
    text = await transcribe_audio(audio)
    return success(text)
    