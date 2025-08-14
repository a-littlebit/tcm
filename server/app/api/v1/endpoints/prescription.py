from fastapi import APIRouter, Depends, HTTPException, Body, Form, File, UploadFile
from fastapi.responses import StreamingResponse
import io
import threading
from typing import List, Dict, Any
from py2neo import Graph
from pydantic import BaseModel, RootModel
from app.core.db import get_db
from rag.prescription_recommend import recommend_prescriptions
from rag.tongue import predict_image_labels as predict_tongue_labels
from rag.symtom_match import get_matched_symptoms
from rag.chat2 import health_model_generate, MODE_CHAT, MODE_HEALTH_SUGGEST, MODE_MED_RECORD
from graphapi import get_symptoms_by_ids
from .common import ResponseModel, success, error

router = APIRouter()

class PrescriptionResponse(BaseModel):
    id: str
    name: str
    function: str
    usage: str
    source: str
    ingredient: str


class PrescriptionRecommendItemResponse(BaseModel):
    prescription: PrescriptionResponse
    match_ratio: float
    is_taboo: bool


class PrescriptionRecommendResponse(RootModel):
    root: List[PrescriptionRecommendItemResponse]


class PrescriptionRecommendRequest(BaseModel):
    symptom_ids: List[int]
    input_str: str | None = None
    k: int = 5

@router.post("/recommend", response_model=ResponseModel[PrescriptionRecommendResponse], summary="根据症状推荐处方")
def recommend_prescriptions_endpoint(
    request: PrescriptionRecommendRequest = Body(...),
    db: Graph = Depends(get_db)
):
    """
    根据症状ID和输入字符串推荐处方
    - 请求体: symptom_ids - 症状ID列表
    - 请求体: input_str - 输入字符串，用于匹配处方
    - 请求体: k - 返回的推荐处方数量，默认5
    """
    try:
        recommendations = recommend_prescriptions(db, request.symptom_ids, request.input_str, request.k)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    
    return success(recommendations)


class HealthSuggestRequest(BaseModel):
    user_input: str
    user_symptoms: List[int]
    prescription_ids: List[str]


@router.post("/health-suggest", summary="根据推荐结果获取健康建议")
def health_suggest_endpoint(
    db: Graph = Depends(get_db),
    body: HealthSuggestRequest = Body(...)
):
    user_symptoms = [
        name for symptom in get_symptoms_by_ids(db, body.user_symptoms)
        if isinstance(name := symptom['name'], str)
    ]
    return health_model_generate(
        MODE_HEALTH_SUGGEST,
        None,
        body.user_input,
        user_symptoms,
        body.prescription_ids
    )


class ChatRequest(BaseModel):
    user_desc: str
    user_symptoms: list[str]
    prescription_ids: list[str]
    context: list[dict[str, Any]]
    query: str


@router.post("/chat", summary="聊天接口")
def chat_endpoint(
    body: ChatRequest = Body(...)
) -> StreamingResponse:
    return health_model_generate(
        MODE_CHAT,
        body.context,
        body.query,
        body.user_symptoms,
        body.prescription_ids,
        body.user_desc
    )


class FillRecordRequest(BaseModel):
    user_input: str
    user_symptoms: list[str]


@router.post('/record/fill', summary="填写病历")
def fill_record_endpoint(
    body: FillRecordRequest = Body(...)
):
    return success(health_model_generate(
        MODE_MED_RECORD,
        None,
        body.user_input,
        body.user_symptoms
    ))


test_lock = threading.Lock()

@router.post("/qa", summary="问答接口(测试用)", include_in_schema=True)
async def qa_endpoint(
    db: Graph = Depends(get_db),
    question: str = Form(...),
    tongue: UploadFile = File(None)
):
    global test_lock
    
    # 限制同时只允许一个测试请求
    if not test_lock.acquire(blocking=False):
        raise HTTPException(status_code=400, detail="接口正在处理其它测试请求，请稍后再试")
    # 限制图片大小不超过5MB
    if tongue and (not tongue.size or tongue.size > 5 * 1024 * 1024):
        raise HTTPException(status_code=400, detail="图片大小不能超过5MB")

    try:
        if tongue:
            if not tongue.content_type or not tongue.content_type.startswith('image/'):
                raise HTTPException(status_code=400, detail="请上传图片文件")
            content = await tongue.read()
            buffer = io.BytesIO(content)
            labels = predict_tongue_labels(buffer)
            symptoms = get_matched_symptoms(labels)
            symptom_names = [symptom['name'] for symptom in symptoms]
        else:
            symptom_names = []

        recommand_pres = recommend_prescriptions(db, symptom_names, question)
        pres_ids = [res['id'] for res in recommand_pres]

        return health_model_generate(MODE_HEALTH_SUGGEST, None, question, symptom_names, pres_ids)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail='发送未知错误，请稍后重试。')
    finally:
        test_lock.release()
    