from fastapi import APIRouter, Depends, HTTPException
from typing import List, Dict, Any
from py2neo import Graph
from pydantic import BaseModel, RootModel
from app.core.db import get_db
from graphapi.symptom import get_symptom_types, get_symptoms_by_type, count_symptoms_by_type
from .common import ResponseModel, success, error

from ....util.symptom_search import get_similar_symptoms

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

