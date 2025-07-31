from py2neo import Graph, Node, Relationship, NodeMatcher, RelationshipMatcher
from typing import List

_symptom_types = None

def get_symtom_types(graph: Graph) -> dict[str, List[dict[str, str]]]:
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
    symptom_type_id: str,
    skip: int = 0,
    limit: int = 10
) -> List[dict]:
    """
    根据症状类型获取对应的症状列表，返回前 limit 个结果。
    
    :param graph: 连接到 Neo4j 的 Graph 对象。
    :param symptom_type: 症状类型名称。
    :return: 包含症状名称，别名和 ID 的字典列表。
    """
    results = graph.run("""
        MATCH (s:Symptom)<-[:INCLUDE_SYMPTOM]-(t:SymptomType)
        WHERE id(t) = $symptom_type_id
        RETURN s.name AS name, id(s) AS id, s.aliases AS aliases
        ORDER BY s.name
        SKIP $skip LIMIT $limit
    """, symptom_type_id=symptom_type_id, skip=skip, limit=limit).data()
    return results


def get_prescription_scores_by_symptoms(
    graph: Graph,
    symptoms: List[str],
    skip: int = 0,
    limit: int = 10
) -> List[dict]:
    """
    根据症状列表获取对应的处方及其匹配分数
    
    :param graph: 连接到 Neo4j 的 Graph 对象。
    :param symptoms: 症状 ID 列表。
    :param skip: 跳过的结果数量。
    :param limit: 返回的最大结果数量。
    :return: 包含处方名称、匹配分数和 ID 的字典列表。
    """
    results = graph.run("""
        MATCH (p:PrescriptionItem)-[:FUNCTIONS]->(s:Symptom)
        WHERE id(s) IN $symptoms
        WITH p, collect(id(s)) AS symptom_ids, count(s) AS match_score
        RETURN p AS prescription, symptom_ids, match_score
        ORDER BY match_score DESC
        SKIP $skip LIMIT $limit
    """, symptoms=symptoms, skip=skip, limit=limit).data()
    return [
        {
            "prescription": dict(record["prescription"]),
            "symptom_ids": record["symptom_ids"],
            "match_score": record["match_score"],
            "match_ratio": record["match_score"] / len(symptoms) if len(symptoms) > 0 else None
        }
        for record in results
    ]
        
    

if __name__ == "__main__":
    from common import connect
    import json

    graph = connect()

    symptom_types = get_symtom_types(graph)
    # print(symptom_types)

    symptoms_0 = get_symptoms_by_type(graph, symptom_types["基础问诊"][0]["id"])
    # print(symptoms_0)

    prescription_scores = get_prescription_scores_by_symptoms(graph, [s["id"] for s in symptoms_0])
    print(json.dumps(prescription_scores, indent=2, ensure_ascii=False))