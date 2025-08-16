import sys
import os
from typing import List
import math


import torch
import json
from py2neo import Node, Graph

sys.path.append(os.path.dirname(__file__))
if __name__ == '__main__':
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from graphapi import get_symptoms_by_ids, get_prescription_scores_by_symptoms, connect
from common import device, calc_similarities, get_embedding
from symtom_match import match_symptoms

def datapath(path):
    return os.path.join(os.path.dirname(__file__), '../data', path)

embedding_ratio = 0.5
graph_ratio = 1 - embedding_ratio
graph_ratio_k = 10
def graph_ratio_transform(x: float) -> float:
    raw_result = (1 - math.exp(-graph_ratio_k * x))
    normalize_factor = (1 - math.exp(-graph_ratio_k))
    return raw_result / normalize_factor if normalize_factor != 0 else raw_result


print("Loading prescription function embeddings...")
# with open(datapath('rag/embeddings.json'), 'r') as f:
#     id_embedding = {k: torch.tensor(v, dtype=torch.float16, device=device) for k, v in json.load(f).items()}
print("加载id_embedding")
with open(datapath('rag/embeddings.pt'), 'rb') as f:
    id_embedding = torch.load(f, map_location=device)
print("加载id_embedding完毕")
print(f"Loaded {len(id_embedding)} prescription function embeddings.")

g = connect()
print("id_prescription")
res = g.query("""
    MATCH (p:Prescription)-[:HAS_ITEM]->(pi:PrescriptionItem)
    RETURN pi as prescription, p.name as name, pi.name as item_name
""").data()
id_prescription = {
    pres_node['id']: dict(pres_node, name=item['name'])
    for item in res if (pres_node := item['prescription'])
}
print("加载id_prescription完毕")
def recommend_prescriptions(
    graph: Graph,
    symptom_ids: List[int],
    input_str: str, k: int=5
):
    # 检查输入是否为空
    if not symptom_ids and (not input_str or input_str.strip() == ""):
        raise ValueError("请描述或选择至少一个症状")


    raw_input_str = input_str or ''

    # 获取症状相关的处方分数并构建输入字符串
    if symptom_ids:
        symptoms = get_symptoms_by_ids(graph, symptom_ids)
        input_str = raw_input_str + '\n' + ', '.join(([item['name'] for item in symptoms if 'name' in item]))
    else:
        input_str = raw_input_str

    # 获取与输入字符串最相似的症状ID
    if raw_input_str.strip() != '':
        matched_symptoms = match_symptoms(raw_input_str)
        matched_symptom_ids = matched_symptoms.keys()
        symptom_ids = list(set(symptom_ids) | set(matched_symptom_ids))

    if symptom_ids:
        prescriptions = get_prescription_scores_by_symptoms(graph, symptom_ids)
        prescriptions = {item['prescription_id']: item for item in prescriptions}
    else:
        prescriptions = {}
    
    # 获取与输入字符串最相似的k个处方ID
    top_prescription_ids = calc_similarities(
        id_embedding, get_embedding(input_str)
    )
    
    # 合并两部分结果
    result = []
    for pres_id, sim_score in top_prescription_ids:
        if pres_id in prescriptions:
            pres = prescriptions[pres_id]
            graph_score = pres['match_ratio'] if pres['match_ratio'] is not None else 0
            taboo = pres['is_taboo']
        else:
            graph_score = 0
            taboo = False

        result.append({
            'id': pres_id,
            'prescription': id_prescription[pres_id],
            'match_ratio':  get_mix_score(sim_score, graph_score),
            'is_taboo': taboo,
            'graph_score':graph_score,
            'embedding_score': sim_score 
        })


    result_all = sorted(result, key=lambda x: x['embedding_score'], reverse=True)
    result_all_top_k = result_all[:k]
    gap = result_all_top_k[0]['embedding_score'] - result_all_top_k[-1]['embedding_score']

    if gap < 0.15: gap = 0.15 
    elif gap > 0.2: gap = 0.2
        
    score_dom = result_all_top_k[0]['embedding_score'] - gap
    worth_result = []
    for i in result_all:
        if i['embedding_score'] > score_dom:
            worth_result.append(i)
        else: break
    for i in worth_result:
        if i['graph_score'] != 0:
            i['match_ratio'] = get_mix_score(i['embedding_score'], i['graph_score'])
        else:
            i['match_ratio'] = i['embedding_score']
    result_ = sorted(worth_result, key=lambda x: x['match_ratio'], reverse=True)
    return result_[:k]


def get_mix_score(a, b):
    bonus = (1 - a) * b * 0.45   
    score = a + bonus
    return min(score, 0.99)



if __name__ == '__main__':
    from graphapi import get_symptom_types, get_symptoms_by_type
    import time

    g = connect()
    symptom_types = get_symptom_types(g)
    symptoms_0 = get_symptoms_by_type(g, symptom_types['基础问诊'][0]['id'], limit=10)
    symptom_ids = [item['id'] for item in symptoms_0]
    start_time = time.time()
    res = recommend_prescriptions(g, symptom_ids, "头痛，发烧", k=5)
    end_time = time.time()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"查询耗时: {end_time - start_time:.4f} 秒")