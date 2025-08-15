from fastapi import APIRouter, Depends
from py2neo import Graph, Node, Relationship
from pydantic import BaseModel

from typing import List, Dict, Any

from .common import success, error, ResponseModel
from app.core.db import get_db
from app.util.vis_format import vis_format
from app.util.graph_explorer import KnowledgeGraphExplorer

router = APIRouter()

class GraphResponse(BaseModel):
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]


@router.get("/view", response_model=ResponseModel[GraphResponse], summary="获取知识图谱预览数据")
def view_graph(db: Graph = Depends(get_db)):
    explorer = KnowledgeGraphExplorer(db)
    nodes, relationships = explorer.get_subgraph(depth=3, max_nodes=15)
    nodes = list(set(nodes))
    relationships = list(set(relationships))
    
    # 转换为vis.js格式
    result = vis_format(
        nodes=[node for node in nodes if isinstance(node, Node)],
        relationships=[rel for rel in relationships if isinstance(rel, Relationship)],
        label_display_fields={
            "Symptom": "name",
            "SymptomType": "name",
            "Prescription": "name",
            "PrescriptionItem": "id",
            "Herb": "name",
            "SymptomAlias": "name"
        },
        predefined_label_colors={
            "Symptom": "#5CB85C",
            "SymptomType": "#757575",
            "Prescription": "#00D1B2",
            "PrescriptionItem": "#4A90E2",
            "Herb": "#9013FE",
            "SymptomAlias": "#F5A623"
        }
    )

    return success(result)