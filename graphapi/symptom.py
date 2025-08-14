from py2neo import Graph, Node, Relationship, NodeMatcher, RelationshipMatcher
from typing import List, Dict, Any, cast

_symptom_types = None

def get_symptom_types(graph: Graph) -> Dict[str, List[Dict[str, Any]]]:
    """
    获取所有症状类型及其对应的症状名称列表。
    
    :param graph: 连接到 Neo4j 的 Graph 对象。
    :return: 包含症状一级类型和对应二级症状类型名称及 ID 的字典。
    例如:
    {
        "基础问诊": [
            {"name": "整体观察", "id": "4:5e1d2a6a-81e1-490b-a046-93c85b8bda2c:68037"},
            ...
        ],
        ...
    }
    """
    global _symptom_types
    if _symptom_types is None:
        matcher = NodeMatcher(graph)
        symptom_types = matcher.match("SymptomType")
        
        result = {}
        for symptom_type in symptom_types:
            type_name = symptom_type["name"]
            name_parts = type_name.split(".")
            primary_type = name_parts[0]
            secondary_type = name_parts[1] if len(name_parts) > 1 else primary_type
            if primary_type not in result:
                result[primary_type] = []
            result[primary_type].append({
                "name": secondary_type,
                "id": symptom_type.identity
            })
        _symptom_types = result
    
    return _symptom_types


def get_symptoms_by_type(
    graph: Graph,
    symptom_type_id: int,
    skip: int | None = None,
    limit: int | None = None
) -> List[Dict[str, Any]]:
    """
    根据症状类型获取对应的症状列表，返回前 limit 个结果。
    
    :param graph: 连接到 Neo4j 的 Graph 对象。
    :param symptom_type: 症状类型名称。
    :return: 包含症状名称，别名和 ID 的字典列表。
    """

    query = """
        MATCH (s:Symptom)<-[:INCLUDE_SYMPTOM]-(t:SymptomType)
        WHERE id(t) = $symptom_type_id
        RETURN s.name AS name, s.id AS id, s.aliases AS aliases
        ORDER BY s.name
    """
    if skip is not None:
        query += " SKIP $skip"
    if limit is not None:
        query += " LIMIT $limit"
    results = graph.run(query, symptom_type_id=symptom_type_id, skip=skip, limit=limit).data()
    return results


def count_symptoms_by_type(
    graph: Graph,
    symptom_type_id: int
) -> int:
    """
    计算指定症状类型下的症状数量。
    
    :param graph: 连接到 Neo4j 的 Graph 对象。
    :param symptom_type_id: 症状类型 ID。
    :return: 症状数量。
    """
    result = graph.run("""
        MATCH (s:Symptom)<-[:INCLUDE_SYMPTOM]-(t:SymptomType)
        WHERE id(t) = $symptom_type_id
        RETURN count(s) AS count
    """, symptom_type_id=symptom_type_id).data()
    
    return cast(int, result[0]["count"]) if result else 0


def get_symptoms_by_ids(
    graph: Graph,
    symptom_ids: List[int]
) -> List[Dict[str, Any]]:
    """
    根据症状 ID 列表获取症状详细信息。
    
    :param graph: 连接到 Neo4j 的 Graph 对象。
    :param symptom_ids: 症状 ID 列表。
    :return: 包含症状名称，别名和 ID 的字典列表。
    """
    query = """
        MATCH (s:Symptom)
        WHERE s.id IN $symptom_ids
        RETURN s.name AS name, id(s) AS id, s.aliases AS aliases
    """
    results = graph.run(query, symptom_ids=symptom_ids).data()
    return results


def get_symptoms_by_names(
    graph: Graph,
    symptom_names: List[str]
) -> List[Dict[str, Any]]:
    """
    根据症状名称列表获取症状详细信息。
    
    :param graph: 连接到 Neo4j 的 Graph 对象。
    :param symptom_names: 症状名称列表。
    :return: 包含症状名称，别名和 ID 的字典列表。
    """
    query = """
        MATCH (s:Symptom)
        WHERE s.name IN $symptom_names
        RETURN s.name AS name, id(s) AS id, s.aliases AS aliases
    """
    results = graph.run(query, symptom_names=symptom_names).data()
    return results
