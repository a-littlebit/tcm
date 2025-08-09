from Levenshtein import distance as levenshtein_distance
from typing import List, Tuple, Dict, Any
from tqdm import tqdm

if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))

from graphapi import connect, Node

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

    def search(self, term: str, max_dist: int | None) -> List[Tuple[str, int]]:
        """返回所有与 term 编辑距离 <= max_dist 的 (字符串, 距离)"""
        if self.root is None:
            return []
        candidates = [self.root]
        results = []
        while candidates:
            node = candidates.pop()
            dist = self.distance_func(term, node.term)
            if dist <= (max_dist or max(len(node.term), len(term)) - 1):
                results.append((node.term, dist))
            low, high = dist - (max_dist or len(term)), dist + (max_dist or len(term))
            for d in range(low, high + 1):
                child = node.children.get(d)
                if child:
                    candidates.append(child)
        return results
    

class BKTreeSimilarity:
    def __init__(self, pending: List[str], name: str = "Unamed BKTree"):
        """
        :param pending: 待匹配的字符串列表
        :param max_dist: BKTree 搜索时的最大编辑距离
        """
        self.pending = pending
        self.tree = BKTree(levenshtein_distance)  # 用 C 实现的编辑距离
        for s in tqdm(pending, desc=f"添加数据到 BKTree '{name}'"):
            self.tree.add(s)

    def get_topk(self, query: str, k: int, max_dist: int | None = None) -> List[str]:
        candidates = self.tree.search(query, max_dist)
        # 按编辑距离升序排序，如果距离相同则按字符串排序
        candidates.sort(key=lambda x: (x[1], x[0]))
        return [term for term, _ in candidates[:k]]
    

graph = connect()

print('Loading all symptoms from Neo4j...')
symptoms_result = graph.run("MATCH (st:SymptomType)-[:INCLUDE_SYMPTOM]->(s:Symptom) RETURN s, id(s) as id, st.name as type").data()
print(f"Found {len(symptoms_result)} symptoms.")
symptoms = {
    str(node['name']): dict(node, type=symptom['type'], id=symptom['id'])
    for symptom in symptoms_result if isinstance(node := symptom['s'], Node)
}
similarity = BKTreeSimilarity(list(symptoms.keys()), name="Symptom BKTree")

def get_similar_symptoms(query: str, k: int = 5) -> List[Dict[str, Any]]:
    """
    获取与查询字符串相似的症状名称列表。
    
    :param query: 查询字符串。
    :param k: 返回的结果数量。
    :return: 相似症状列表。
    """
    return [symptoms[name] for name in similarity.get_topk(query, k)]


if __name__ == "__main__":
    import time
    import json

    start_time = time.time()
    print(json.dumps(get_similar_symptoms("咳嗽"), ensure_ascii=False, indent=2))
    end_time = time.time()
    print(f"查询耗时: {end_time - start_time:.4f} 秒")


