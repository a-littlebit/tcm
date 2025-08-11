import time
import random
import string
from typing import List, Callable, Tuple
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.common import get_embedding, calc_similarities, device

from tqdm import tqdm
import torch
from Levenshtein import distance as levenshtein_distance
from pylcs import lcs


def gen_random_embedding(length: int = 4096) -> torch.Tensor:
    """生成随机的嵌入向量"""
    return torch.randn(length, device=device).half()


class CachedAlgorithm:
    def __init__(self, pending: List[str]):
        raise NotImplementedError("CachedAlgorithm is not implemented in this benchmark.")
    
    def get_topk(self, query: str, k: int) -> List[str]:
        raise NotImplementedError("get_topk is not implemented in this benchmark.")
    

class EmbeddingAlgorithm(CachedAlgorithm):
    def __init__(self, pending: List[str]):
        """使用预训练的嵌入模型初始化算法"""
        self.pending = pending
        self.embeddings = {i: gen_random_embedding() for i in tqdm(range(len(pending)), desc="随机生成嵌入向量")}  # 由于生成真实嵌入需要时间，这里使用随机向量代替

    def get_topk(self, query: str, k: int) -> List[str]:
        """获取与查询字符串最相似的k个字符串"""
        query_embedding = get_embedding(query)
        id_similar = calc_similarities(self.embeddings, query_embedding)
        similar_topk = sorted(id_similar, key=lambda x: x[1], reverse=True)[:k]
        return [self.pending[i] for i, _ in similar_topk]


# ------------------------------
# 1. 测试数据生成
# ------------------------------
def generate_random_strings(
    count: int, 
    min_len: int = 2, 
    max_len: int = 10
) -> List[str]:
    """生成指定数量的随机字符串（由字母和数字组成）"""
    chars = string.ascii_letters + string.digits
    return [
        ''.join(random.choices(chars, k=random.randint(min_len, max_len)))
        for _ in range(count)
    ]


# ------------------------------
# 2. 相似度算法实现
# ------------------------------
def levenshtein_similarity(s1: str, s2: str) -> float:
    """使用Levenshtein距离计算字符串相似度"""
    if not s1 or not s2:
        return 0.0
    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 1.0
    lev_distance = levenshtein_distance(s1, s2)
    return 1 - lev_distance / max_len  # 返回相似度分数


def lcs_similarity(s1: str, s2: str) -> float:
    """使用LCS（最长公共子序列）计算字符串相似度"""
    if not s1 or not s2:
        return 0.0
    lcs_length = lcs(s1, s2)
    max_len = max(len(s1), len(s2))
    return lcs_length / max_len if max_len > 0 else 0.0  # 返回相似度分数


class BKTreeNode:
    def __init__(self, term: str):
        self.term = term
        self.children = {}  # distance -> BKTreeNode

class BKTree:
    def __init__(self, distance_func):
        self.distance_func = distance_func
        self.root = None

    def add(self, term: str):
        if self.root is None:
            self.root = BKTreeNode(term)
            return

        node = self.root
        while True:
            dist = self.distance_func(term, node.term)
            if dist in node.children:
                node = node.children[dist]
            else:
                node.children[dist] = BKTreeNode(term)
                break

    def search(self, term: str, max_dist: int) -> List[Tuple[str, int]]:
        """返回所有与 term 编辑距离 <= max_dist 的 (字符串, 距离)"""
        if self.root is None:
            return []
        candidates = [self.root]
        results = []
        while candidates:
            node = candidates.pop()
            dist = self.distance_func(term, node.term)
            if dist <= max_dist:
                results.append((node.term, dist))
            low, high = dist - max_dist, dist + max_dist
            for d in range(low, high + 1):
                child = node.children.get(d)
                if child:
                    candidates.append(child)
        return results

# --------------------
# BKTree 编辑距离算法实现
# --------------------
class BKTreeAlgorithm(CachedAlgorithm):
    def __init__(self, pending: List[str], max_dist: int = 2):
        """
        :param pending: 待匹配的字符串列表
        :param max_dist: BKTree 搜索时的最大编辑距离
        """
        self.pending = pending
        self.max_dist = max_dist
        self.tree = BKTree(levenshtein_distance)  # 用 C 实现的编辑距离
        for s in tqdm(pending, desc="添加到BKTree"):
            self.tree.add(s)

    def get_topk(self, query: str, k: int) -> List[str]:
        candidates = self.tree.search(query, self.max_dist)
        # 按编辑距离升序排序，如果距离相同则按字符串排序
        candidates.sort(key=lambda x: (x[1], x[0]))
        return [term for term, _ in candidates[:k]]



# ------------------------------
# 3. 排序函数（统一接口）
# ------------------------------
def sort_by_similarity(
    query: str, 
    pending: List[str], 
    sim_func: Callable[[str, str], float]
) -> List[str]:
    """使用指定的LCS函数对字符串排序"""
    # 计算相似度并附加到字符串
    with_sim = [(s, sim_func(query, s)) for s in pending]
    # 排序：先按LCS降序，再按字符串长度升序
    with_sim.sort(key=lambda x: (-x[1], len(x[0])))
    return [s for s, _ in with_sim]


# ------------------------------
# 4. 性能测试主函数
# ------------------------------
def run_benchmark():
    # 测试配置
    TEST_SIZE = 100000  # 十万级字符串
    QUERY_LEN = random.randint(2, 10)
    EXPECT_COUNT = 2
    random.seed(42)  # 固定随机种子，保证测试公平性

    # 生成测试数据
    print(f"生成{TEST_SIZE}个随机字符串（长度2-10）...")
    pending_strings = generate_random_strings(TEST_SIZE)
    query = generate_random_strings(1, QUERY_LEN, QUERY_LEN)[0]  # 随机query
    print(f"测试query: {query}（长度{len(query)}）")

    # 算法列表（名称+函数）
    algorithms = [
        ("编辑距离", levenshtein_similarity),
        ("LCS", lcs_similarity),
        ("Embedding", EmbeddingAlgorithm(pending_strings)),
        ("BKTree(编辑距离)", BKTreeAlgorithm(pending_strings)),
    ]

    # 执行测试
    print("\n开始性能测试（耗时越短越好）：")
    for name, sim_func in algorithms:
        print(f"\n测试{name}...")
        start_time = time.perf_counter()
        # 执行排序（包含LCS计算）
        if isinstance(sim_func, CachedAlgorithm):
            # 如果是嵌入算法，使用其get_topk方法
            result = sim_func.get_topk(query, EXPECT_COUNT)
        else:
            result = sort_by_similarity(query, pending_strings, sim_func)
        end_time = time.perf_counter()
        print(f"耗时: {end_time - start_time:.2f}秒")
        print(f"前{EXPECT_COUNT}个结果: {result[:EXPECT_COUNT]}")


if __name__ == "__main__":
    run_benchmark()