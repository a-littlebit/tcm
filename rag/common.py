import os
import sys
from typing import Any

import torch
from modelscope import AutoTokenizer, AutoModel

model_name = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../model/embedding/qwenembedding')
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
device = model.device

def calc_similarities(
    embeddings_dict: dict[Any, torch.Tensor],
    query_embedding: torch.Tensor | list[torch.Tensor]
) -> list[tuple[Any, float | list[float]]]:
    
    ids = list(embeddings_dict.keys())
    
    # 堆叠所有embedding到一个张量 (num_values, 4096)
    embeddings = torch.stack(list(embeddings_dict.values()), dim=0)
    if isinstance(query_embedding, list):
        query_embedding = torch.stack(query_embedding, dim=-1).to(device)

    def normalize(x):
        return x / torch.norm(x, dim=-1, keepdim=True)

    embeddings_norm = normalize(embeddings)  # (num_values, 4096)
    query_norm = normalize(query_embedding)  # (4096, num_queries)
    
    # 计算相似度: (num_values, 4096) @ (4096, num_queries) -> (num_values, num_queries)
    similarities = torch.matmul(embeddings_norm, query_norm)
    
    return list(zip(ids, similarities.cpu().numpy().tolist()))


def get_embedding(input_str: str) -> torch.Tensor:
    input_tokenized = tokenizer(input_str,return_tensors='pt')
    out = model(**input_tokenized.to(device))
    lens = input_tokenized['attention_mask'].squeeze().shape[0]
    emb = out.last_hidden_state.sum(dim=1) / lens
    return emb.squeeze().detach()