from typing import List, Dict, Any
from py2neo import Graph, Node, Relationship, NodeMatcher, RelationshipMatcher


def get_prescription_scores_by_symptoms(
    graph: Graph,
    symptoms: List[str],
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
    query = """
        MATCH (p:Prescription)-[:HAS_ITEM]->(pi:PrescriptionItem)-[:FUNCTIONS]->(s:Symptom)
        WHERE id(s) IN $symptoms
        WITH pi, p.name as prescription_name, collect(id(s)) AS symptom_ids, count(s) AS match_score,
            EXISTS {
                MATCH (pi)-[:CONSIST_OF_HERB]->(h:Herb)<-[:TABOO_WITH]-(otherSymptom:Symptom)
                WHERE id(otherSymptom) IN $symptoms
            } AS is_taboo
        RETURN pi AS prescription, prescription_name, symptom_ids, match_score,is_taboo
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
            "prescription": dict(prescription_node, name=record["prescription_name"]),
            "symptom_ids": record["symptom_ids"],
            "match_score": match_score,
            "match_ratio": match_score / len(symptoms) if len(symptoms) > 0 else None,
            "is_taboo": record["is_taboo"]

        }
        for record in results
        if isinstance((prescription_node := record["prescription"]), Node)
        if isinstance((match_score := record["match_score"]), int)
    ]
        