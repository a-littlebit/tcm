import os
import sys
import json

sys.path.append(os.path.dirname(__file__))
if __name__ == '__main__':
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
    
import torch
from tqdm import tqdm
from common import get_embedding, calc_similarities, device
from graphapi import connect, get_symptoms_by_ids

def datapath(path):
    return os.path.join(os.path.dirname(__file__), '../data', path)


regenerate_embeddings = False


g = connect()


def get_all_symptom_aliases():
    res = g.query("""
        MATCH (s:Symptom)<-[:ALIAS_FOR_SYMPTOM]-(a:SymptomAlias)
        RETURN (toString(s.id) + '@' + a.name) as id, a.name as name, s.id as symptom_id, s.name as primary_name
    """).data()
    return {
        item['id']: dict(item)
        for item in res
    }

all_aliases = get_all_symptom_aliases()

def generate_embeddings():
    id_embedding = {}
    for alias_id, alias_info in tqdm(all_aliases.items(), desc="Generating embeddings for symptom aliases"):
        id_embedding[alias_id] = get_embedding(str(alias_info['name']))#.cpu().tolist()
    return id_embedding


# embedding_path = os.path.abspath(datapath('rag/symptom_aliases_embeddings.json'))
embedding_path = os.path.abspath(datapath('rag/symptom_aliases_embeddings.pt'))
if regenerate_embeddings:
    id_embedding = generate_embeddings()
    # with open(embedding_path, 'w') as f:
    #     json.dump(id_embedding, f, indent=2, ensure_ascii=False)
    with open(embedding_path, 'wb') as f:
        torch.save(id_embedding, f)
else:
    print(f"Loading symptom alias embeddings from '{embedding_path}'")
    # with open(embedding_path, 'r') as f:
    #     id_embedding = json.load(f)
    # 
    # id_embedding = {int(k): torch.tensor(v, device=device, dtype=torch.float16) for k, v in id_embedding.items()}
    with open(embedding_path, 'rb') as f:
        id_embedding = torch.load(f, map_location=device)
    print(f"Loaded {len(id_embedding)} symptom alias embeddings")

def match_symptoms(user_input: str, threshold: float | None = 0.70) -> dict[int, float]:
    input_embedding = get_embedding(user_input)
    similar_ids = calc_similarities(id_embedding, input_embedding)

    id_similarities = dict()

    for alias_id, sim_score in similar_ids:
        if type(sim_score) != float or (threshold is not None and sim_score < threshold):
            continue

        symptom_id = all_aliases[alias_id]['symptom_id']
        if symptom_id not in id_similarities or sim_score > id_similarities[symptom_id]:
            id_similarities[symptom_id] = sim_score

    return id_similarities


def get_matched_symptoms(inputs: list[str] | str, threshold: float = 0.90) -> list[dict]:
    if isinstance(inputs, str):
        inputs = [inputs]
    
    if inputs is None or len(inputs) == 0:
        return []

    input_embeddings = [get_embedding(x) for x in inputs]
    similar_ids = calc_similarities(id_embedding, input_embeddings)

    matched_ids = set()

    for alias_id, sim_score_list in similar_ids:
        if type(sim_score_list) != list or any(not isinstance(x, float) for x in sim_score_list):
            continue

        if any(sim_score >= threshold for sim_score in sim_score_list):
            symptom_id = all_aliases[alias_id]['symptom_id']
            matched_ids.add(symptom_id)

    return get_symptoms_by_ids(g, list(matched_ids))
            


if __name__ == '__main__':
    from graphapi import get_symptoms_by_ids
    import time

    test_input = '我感觉我的头很晕，嗓子不舒服，很干，一直咳嗽'
    start_time = time.time()
    matched_symptom_ids = match_symptoms(test_input, threshold=0.60)
    end_time = time.time()
    matched_symptoms = get_symptoms_by_ids(g, list(matched_symptom_ids.keys()))
    for symptom in matched_symptoms:
        symptom['similarity'] = matched_symptom_ids[symptom['id']]
    matched_symptoms = sorted(matched_symptoms, key=lambda x: x['similarity'])
    print(f"Input: {test_input}")
    print(f"Matched Symptoms:\n{json.dumps(matched_symptoms, indent=2, ensure_ascii=False)}")
    print(f"匹配耗时: {end_time - start_time:.4f} 秒")
