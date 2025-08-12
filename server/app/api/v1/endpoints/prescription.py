from fastapi import APIRouter, Depends, HTTPException, Body
from typing import List, Dict, Any
from py2neo import Graph
from pydantic import BaseModel, RootModel
from app.core.db import get_db
from rag.prescription_recommend import recommend_prescriptions
from rag.chat2 import health_suggest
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
    return health_suggest(body.user_input, user_symptoms, body.prescription_ids)


class QaRequest(BaseModel):
    question: str


@router.post("/qa", summary="问答接口(测试用)")
def qa_endpoint(
    db: Graph = Depends(get_db),
    body: QaRequest = Body(...)
):
    try:
        recommand_pres, symptom_ids = recommend_prescriptions(db, [], body.question, return_symptom_ids=True)
        pres_ids = [res['id'] for res in recommand_pres]
        symptoms = get_symptoms_by_ids(db, symptom_ids)
        symptom_names = [item['name'] for item in symptoms if 'name' in item]
        return health_suggest(body.question, symptom_names, pres_ids)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    