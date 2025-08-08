from fastapi import APIRouter, Depends, HTTPException, Body
from typing import List, Dict, Any
from py2neo import Graph
from pydantic import BaseModel, RootModel
from app.core.db import get_db
from rag.prescription_recommend import recommend_prescriptions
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
    input_str: str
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
    if not request.symptom_ids or not request.input_str:
        raise HTTPException(status_code=400, detail="症状ID和输入字符串不能为空")
    
    recommendations = recommend_prescriptions(db, request.symptom_ids, request.input_str, request.k)
    
    return success(recommendations)