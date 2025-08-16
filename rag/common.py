import os
import sys
from typing import Any

import torch
from transformers import AutoTokenizer, AutoModel


def dispatch_gpu(reason: str) -> torch.device:
    """
    选择当前剩余显存最大的GPU设备
    
    返回:
        torch.device: 剩余显存最大的GPU设备，如果没有GPU则返回CPU设备
    """
    # 检查是否有可用GPU
    if not torch.cuda.is_available():
        return torch.device("cpu")
    
    # 获取所有可用GPU的索引
    gpu_count = torch.cuda.device_count()
    gpu_indices = list(range(gpu_count))
    
    # 存储每个GPU的剩余显存（MB）
    gpu_memory = []
    
    for idx in gpu_indices:
        # 设置当前要查询的GPU
        torch.cuda.set_device(idx)
        # 获取该GPU的总显存和已使用显存
        total_memory = torch.cuda.get_device_properties(idx).total_memory
        allocated_memory = torch.cuda.memory_allocated(idx)
        # 计算剩余显存（转换为MB）
        free_memory = (total_memory - allocated_memory) / (1024 **2)
        gpu_memory.append((idx, free_memory))
        # 重置设备，避免影响后续操作
        torch.cuda.set_device(gpu_indices[0])
    
    # 按照剩余显存排序，选择最大的那个
    gpu_memory.sort(key=lambda x: x[1], reverse=True)
    best_gpu_idx = gpu_memory[0][0]
    
    # 创建并返回最佳GPU设备
    best_device = torch.device(f"cuda:{best_gpu_idx}")
    print(f"为'{reason}'分配了GPU {best_gpu_idx}，剩余显存: {gpu_memory[0][1]:.2f} MB")
    
    return best_device

print("加载embedding model")
model_name = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../model/embedding/qwenembedding')
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
device = model.device
print("embedding model加载完毕")
def calc_similarities(
    embeddings_dict: dict[Any, torch.Tensor],
    query_embedding: torch.Tensor | list[torch.Tensor]
) -> list[tuple[Any, float | list[float]]]:
    
    ids = list(embeddings_dict.keys())
    
    # 堆叠所有embedding到一个张量 (num_values, 4096)
    embeddings = torch.stack(list(embeddings_dict.values()), dim=0)
    if isinstance(query_embedding, list):
        query_embedding = torch.stack(query_embedding, dim=-1).to(device)

    def normalize(x, dim):
        return x / torch.norm(x, dim=dim, keepdim=True)

    embeddings_norm = normalize(embeddings, dim=-1)  # (num_values, 4096)
    query_norm = normalize(query_embedding, dim=0)  # (4096, num_queries)
    
    # 计算相似度: (num_values, 4096) @ (4096, num_queries) -> (num_values, num_queries)
    similarities = torch.matmul(embeddings_norm, query_norm)
    
    return list(zip(ids, similarities.cpu().numpy().tolist()))


def get_embedding(input_str: str) -> torch.Tensor:
    input_tokenized = tokenizer(input_str,return_tensors='pt')
    out = model(**input_tokenized.to(device))
    lens = input_tokenized['attention_mask'].squeeze().shape[0]
    emb = out.last_hidden_state.sum(dim=1) / lens
    return emb.squeeze().detach()
