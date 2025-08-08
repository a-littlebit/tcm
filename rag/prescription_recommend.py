if __name__ == '__main__':
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
from modelscope import AutoTokenizer, AutoModel
from graphapi import get_prescription_scores_by_symptoms

device = 'cuda:1'

model_name = '/home/tx/hit/embedding/qwenembedding'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16).to(device)

def get_topk_similar_ids(embeddings_dict, query_embedding, k=5):

    ids = list(embeddings_dict.keys())
    embeddings = np.array(list(embeddings_dict.values()), dtype=np.float16)  # shape: (N, 4096)

    query = np.array(query_embedding, dtype=np.float16)

    def normalize(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    embeddings_norm = normalize(embeddings)
    query_norm = normalize(query)
    # print(embeddings_norm.shape,query_norm.shape)

    similarities = embeddings_norm @ query_norm

    # 取topk
    topk_idx = np.argsort(similarities)[-k:][::-1]  # 降序
    topk_ids = [ids[i] for i in topk_idx]
    topk_scores = similarities[topk_idx]

    return list(zip(topk_ids, topk_scores))


def get_embedding(input_str):
    input_tokenized = tokenizer(input_str,return_tensors='pt')
    out = model(**input_tokenized.to(device))
    lens = input_tokenized['attention_mask'].squeeze().shape[0]
    emb = out.last_hidden_state.sum(dim=1) / lens
    return emb.squeeze().detach().cpu()



def recommend_prescriptions(graph, symptom_ids, input_str, k=5):
    # 获取症状相关的处方分数
    prescriptions = get_prescription_scores_by_symptoms(graph, symptom_ids, limit=100)
    
    # 提取处方ID和对应的嵌入向量
    id_embedding = {
        item['prescription']['id']: item['prescription']['embedding'] 
        for item in prescriptions
    }
    
    # 获取与输入字符串最相似的k个处方ID
    top_prescription_ids = get_topk_similar_ids(
        id_embedding, get_embedding(input_str), k
    )
    
    # 处理处方数据，移除嵌入向量
    prescriptions_without_embeddings = {}
    for item in prescriptions:
        prescription_data = {}
        prescription_id = None
        
        for key, value in item.items():
            if key == 'prescription':
                # 提取处方ID并排除嵌入向量
                prescription_id = value['id']
                filtered_prescription = {
                    subkey: subvalue 
                    for subkey, subvalue in value.items() 
                    if subkey != 'embedding'
                }
                prescription_data[key] = filtered_prescription
            else:
                prescription_data[key] = value
        
        if prescription_id:
            prescriptions_without_embeddings[prescription_id] = prescription_data
    
    # 整理最终结果，添加匹配度
    result = []
    for prescription_id, similarity_score in top_prescription_ids:
        prescription_info = prescriptions_without_embeddings.get(prescription_id)
        if prescription_info:
            prescription_info['match_ratio'] = float(similarity_score)
            result.append(prescription_info)
    
    return result


if __name__ == '__main__':
    from graphapi import get_symptom_types, get_symptoms_by_type, connect
    import json

    g = connect()
    symptom_types = get_symptom_types(g)
    symptoms_0 = get_symptoms_by_type(g, symptom_types['基础问诊'][0]['id'], limit=10)
    symptom_ids = [item['id'] for item in symptoms_0]
    res = recommend_prescriptions(g, symptom_ids, "头痛，发烧", k=5)
    print(json.dumps(res, ensure_ascii=False, indent=2))

