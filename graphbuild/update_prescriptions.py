from py2neo import Graph, Node, Relationship, NodeMatcher
import json
import os
from typing import List
from tqdm import tqdm

tqdm_config = {
    "mininterval": 10,
    "leave": True,
    "bar_format": "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]\n"
}

def batch_push_subgraph(
    graph: Graph,
    nodes: List[Node] | None = None,
    relationships: List[Relationship] | None = None,
    batch_size: int = 1000
) -> None:
    """
    高效批量更新子图，分别接收节点和关系列表
    
    参数:
    graph: 连接到Neo4j的Graph对象
    nodes: 包含Node对象的列表
    relationships: 包含Relationship对象的列表
    batch_size: 每批处理的实体数量，默认为1000
    
    返回:
    None
    """
    nodes = nodes or []
    relationships = relationships or []
    
    # 使用事务分批处理节点
    if nodes:
        print(f"正在更新 {len(nodes)} 个节点...")
        tx = graph.begin()
        for i, node in enumerate(tqdm(nodes, total=len(nodes), **tqdm_config)):
            if i > 0 and i % batch_size == 0:
                graph.commit(tx)
                tx = graph.begin()
            tx.push(node)
        graph.commit(tx)
    
    # 使用事务分批处理关系
    if relationships:
        print(f"正在更新 {len(relationships)} 个关系...")
        tx = graph.begin()
        for i, rel in enumerate(tqdm(relationships, total=len(relationships), **tqdm_config)):
            if i > 0 and i % batch_size == 0:
                graph.commit(tx)
                tx = graph.begin()
            tx.push(rel)
        graph.commit(tx)


update_prescriptions = False
update_prescription_items = True


if not update_prescriptions and not update_prescription_items:
    print("No updates to perform.")
    exit(0)


username = 'neo4j'
password = os.getenv('NEO4J_PASSWORD', 'neo4j-123456')
graph = Graph("bolt://localhost:7687", auth=(username, password))


matcher = NodeMatcher(graph)

if update_prescriptions:
    prescription_nodes = { node['hid']: node for node in matcher.match("Prescription").all() }
else:
    prescription_nodes = {}
if update_prescription_items:
    prescription_item_nodes = { node['id']: node for node in matcher.match("PrescriptionItem").all() }
else:
    prescription_item_nodes = {}


nodes_to_update = []


print('Collecting nodes to update...')

with open('prescriptions.json', 'r', encoding='utf-8') as f:
    prescription_embeddings = json.load(f)

for hid, embedding in prescription_embeddings.items():
    node = prescription_item_nodes.get(hid)
    if not node:
        print(f"PrescriptionItem with id {hid} not found in database.")
        continue
    node['embedding'] = embedding
    nodes_to_update.append(node)

if not nodes_to_update:
    print("No nodes to update.")
    exit(0)

print(f"Collected {len(nodes_to_update)} nodes to update.")
batch_push_subgraph(graph, nodes=nodes_to_update)

print('Nodes updated successfully.')