import sys
import os
from typing import List

import numpy as np
import json
import torch
from modelscope import AutoTokenizer, AutoModel
from py2neo import Node, Graph

if __name__ == '__main__':
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from graphapi import get_symptoms_by_ids, get_prescription_scores_by_symptoms, connect

device = 'cuda:1'

embedding_ratio = 2/3
graph_ratio = 1 - embedding_ratio

model_name = '/home/tx/hit/embedding/qwenembedding'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16).to(device)


print("Loading embeddings...")
file_dir = os.path.dirname(__file__)
with open(os.path.join(file_dir, 'embeddings.json'), 'r') as f:
    id_embedding = {k: torch.tensor(v, dtype=torch.float16, device=device) for k, v in json.load(f).items()}

print("Embeddings loaded.")


g = connect()
res = g.query("""
    MATCH (p:Prescription)-[:HAS_ITEM]->(pi:PrescriptionItem)
    RETURN pi as prescription, p.name as name, pi.name as item_name
""").data()
id_prescription = {
    pres_node['id']: dict(pres_node, name=item['name'])
    for item in res if (pres_node := item['prescription'])
}


def calc_similarities(embeddings_dict, query_embedding):
    ids = list(embeddings_dict.keys())
    
    # 堆叠所有embedding到一个张量 (num_values, 4096)
    embeddings = torch.stack(list(embeddings_dict.values()), dim=0)
    if isinstance(query_embedding, list):
        query_embedding = torch.stack(query_embedding, dim=-1).to(device)
        single = False
    else:
        single = True

    def normalize(x):
        return x / torch.norm(x, dim=-1, keepdim=True)

    embeddings_norm = normalize(embeddings)  # (num_values, 4096)
    query_norm = normalize(query_embedding)  # (4096, num_queries)
    
    # 计算相似度: (num_values, 4096) @ (4096, num_queries) -> (num_values, num_queries)
    similarities = torch.matmul(embeddings_norm, query_norm)

    if single:
        similarities = similarities.unsqueeze(-1)  # (num_values,)
    
    return list(zip(ids, similarities.cpu().numpy()))


def get_embedding(input_str):
    input_tokenized = tokenizer(input_str,return_tensors='pt')
    out = model(**input_tokenized.to(device))
    lens = input_tokenized['attention_mask'].squeeze().shape[0]
    emb = out.last_hidden_state.sum(dim=1) / lens
    return emb.squeeze().detach()



def recommend_prescriptions(graph: Graph, symptom_ids: List[int], input_str: str, k: int=5):
    # 检查输入是否为空
    if not symptom_ids and (not input_str or input_str.strip() == ""):
        raise ValueError("请描述或选择至少一个症状")

    # 获取症状相关的处方分数并构建输入字符串
    if symptom_ids:
        prescriptions = get_prescription_scores_by_symptoms(graph, symptom_ids)
        prescriptions = {item['prescription_id']: item for item in prescriptions}
        symptoms = get_symptoms_by_ids(graph, symptom_ids)
        input_str = (input_str or '') + ', '.join(([item['name'] for item in symptoms if 'name' in item]))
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
            'match_ratio': sim_score * embedding_ratio + graph_score * graph_ratio,
            'is_taboo': taboo
        })


    result = sorted(result, key=lambda x: x['match_ratio'], reverse=True)[:k]
    
    return result


if __name__ == '__main__':
    from graphapi import get_symptom_types, get_symptoms_by_type

    g = connect()
    symptom_types = get_symptom_types(g)
    symptoms_0 = get_symptoms_by_type(g, symptom_types['基础问诊'][0]['id'], limit=10)
    symptom_ids = [item['id'] for item in symptoms_0]
    res = recommend_prescriptions(g, symptom_ids, "头痛，发烧", k=5)
    print(json.dumps(res, ensure_ascii=False, indent=2))