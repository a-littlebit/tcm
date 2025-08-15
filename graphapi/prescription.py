from typing import List, Dict, Any
from py2neo import Graph, Node, Relationship, NodeMatcher, RelationshipMatcher


def get_prescription_scores_by_symptoms(
    graph: Graph,
    symptoms: List[int],
    skip: int = 0,
    limit: int = 10
) -> List[Dict]:
    """
    根据症状列表获取对应的处方及其匹配分数
    
    :param graph: 连接到 Neo4j 的 Graph 对象。
    :param symptoms: 症状 ID 列表。
    :param skip: 跳过的结果数量。
    :param limit: 返回的最大结果数量。
    :return: 包含处方名称、匹配分数和 ID 的字典列表。
    """
    if not symptoms:
        return []

    query = """
        MATCH (pi:PrescriptionItem)-[:FUNCTIONS]->(s:Symptom)
        WHERE id(s) IN $symptoms
        WITH pi, collect(s.id) AS symptom_ids, count(s) AS match_score,
            EXISTS {
                MATCH (pi)-[:CONSIST_OF_HERB]->(h:Herb)<-[:TABOO_WITH]-(otherSymptom:Symptom)
                WHERE id(otherSymptom) IN $symptoms
            } AS is_taboo
        RETURN pi.id AS prescription_id, symptom_ids, match_score, is_taboo
        ORDER BY match_score DESC
    """

    params: Dict[str, Any] = {"symptoms": symptoms}
    if skip is not None:
        query += " SKIP $skip"
        params["skip"] = skip
    if limit is not None:
        query += " LIMIT $limit"
        params["limit"] = limit

    results = graph.run(query, **params).data()
    return [
        {
            "prescription_id": record["prescription_id"],
            "symptom_ids": record["symptom_ids"],
            "match_score": match_score,
            "match_ratio": match_score / len(symptoms),
            "is_taboo": record["is_taboo"]
        }
        for record in results
        if isinstance((match_score := record["match_score"]), int)
    ]


def get_prescription_symptoms(
    graph: Graph,
    prescription_ids: List[str],
    skip: int | None = None,
    limit: int | None = None
):
    """
    根据处方ID获取对应的症状列表，返回前 limit 个结果。
    
    :param graph: 连接到 Neo4j 的 Graph 对象。
    :param prescription_id: 处方ID。
    :return: 包含症状名称，别名和 ID 的字典列表。
    """

    query = """
        MATCH (s:Symptom)<-[:FUNCTIONS]-(pi:PrescriptionItem)
        WHERE pi.id in $prescription_ids
        WITH DISTINCT s
        RETURN s.name AS name, s.id AS id, s.aliases AS aliases
        ORDER BY s.name
    """
    if skip is not None:
        query += " SKIP $skip"
    if limit is not None:
        query += " LIMIT $limit"
    results = graph.run(query, prescription_ids=prescription_ids, skip=skip, limit=limit).data()
    return results
        